import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from google.genai.errors import APIError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import client as c

# Modellerna läses ur nivåkonfigurationen, så att testerna prövar mekaniken och inte ett visst modellval.
D1 = c.PROFILES["djup"].primary_model            # djup: förstahandsmodell (tung)
D2 = c.PROFILES["djup"].allowed_fallbacks[0]     # djup: första reserv
D3 = c.PROFILES["djup"].allowed_fallbacks[-1]    # djup: sista reserv
SN = c.PROFILES["snabb"].primary_model
ST = c.PROFILES["standard"].primary_model


class FakeModels:
    def __init__(self, names, outcomes):
        self._names = names
        self._outcomes = outcomes
        self.calls = []

    def list(self):
        return [SimpleNamespace(name=f"models/{n}", supported_actions=["generateContent"]) for n in self._names]

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        outcome = self._outcomes[model]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def generate_content_stream(self, model, contents, config):
        # samma utfall som ett vanligt anrop, levererat som en enda del
        self.streamed = getattr(self, "streamed", []) + [model]
        yield self.generate_content(model, contents, config)


class FakeClient:
    def __init__(self, names, outcomes):
        self.models = FakeModels(names, outcomes)


def ok_response(text="Rapport", finish="STOP"):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=f"FinishReason.{finish}", grounding_metadata=None)],
    )


def api_error(code):
    return APIError(code, {"error": {"message": "SECRET-RAW-TEXT", "status": "X"}})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    for v in ("GCP_SA_KEY", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GEMINI_ENABLE_GROUNDING"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(c.time, "sleep", lambda s: None)


def install(monkeypatch, names, outcomes):
    fake = FakeClient(names, outcomes)
    monkeypatch.setattr(c, "get_gemini_client", lambda **kw: fake)
    return fake


def run(profile="deep_investigation"):
    return c.run_resilient_generation("p", "sys", role_source="default", profile_name=profile)


def test_profile_model_selection(monkeypatch):
    fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: ok_response() for m in c.ALL_APPROVED_MODELS})
    assert run("deep_investigation").chosen_model == D1
    assert run("standard_review").chosen_model == SN


def test_deep_investigation_never_falls_back_to_flash():
    assert not any("flash" in m for m in (c.PROFILES["deep_investigation"].primary_model, *c.PROFILES["deep_investigation"].allowed_fallbacks))


def test_pinned_model_must_be_approved(monkeypatch):
    install(monkeypatch, ["gemini-2.5-flash"], {})
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    result = run()
    assert not result.success
    assert "ej godkänd" in result.audit_md


def test_pinned_model_must_be_available(monkeypatch):
    fake = install(monkeypatch, ["gemini-2.5-pro"], {})
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-argon")
    result = run()
    assert not result.success
    assert fake.models.calls == []
    assert "inte tillgänglig" in result.audit_md


@pytest.mark.parametrize("code", [401, 403])
def test_non_retryable_errors_stop_without_fallback(monkeypatch, code):
    fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: api_error(code) for m in c.ALL_APPROVED_MODELS})
    result = run()
    assert not result.success
    assert fake.models.calls == ["gemini-4-carbon"]
    assert "SECRET-RAW-TEXT" not in result.audit_md
    assert str(code) in result.audit_md


def test_429_triggers_allowed_fallback_with_sanitized_reason(monkeypatch):
    outcomes = {
        D1: api_error(429),
        D2: ok_response(),
    }
    fake = install(monkeypatch, list(outcomes), outcomes)
    result = run()
    assert result.success
    assert result.chosen_model == D2
    assert "`ja`" in result.audit_md
    assert "429 – kapacitetsbegränsning" in result.audit_md
    assert "SECRET-RAW-TEXT" not in result.audit_md


def test_network_error_is_retryable():
    assert c.classify_error(httpx.ReadTimeout("x")) == (True, "nätverkstimeout (ReadTimeout)")
    assert c.classify_error(httpx.ConnectError("x")) == (True, "tillfälligt nätverksfel (ConnectError)")
    assert c.classify_error(httpx.RemoteProtocolError("x")) == \
        (True, "tillfälligt nätverksfel (RemoteProtocolError)")


@pytest.mark.parametrize(
    "resp",
    [
        SimpleNamespace(text="x", candidates=[]),
        ok_response(text="  ", finish="MAX_TOKENS"),
        ok_response(finish="SAFETY"),
        ok_response(text="   "),
    ],
)
def test_incomplete_or_empty_responses_rejected(resp):
    assert c.validate_response(resp)[0] is False


def test_valid_response_accepted():
    assert c.validate_response(ok_response()) == (True, "")


def test_audit_block_always_created(monkeypatch):
    install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: ok_response() for m in c.ALL_APPROVED_MODELS})
    success = run()
    install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: api_error(401) for m in c.ALL_APPROVED_MODELS})
    failure = run()
    for r in (success, failure):
        for label in ("Modell", "Begärd modell", "Resonemang", "Fallback", "Rollkälla"):
            assert f"**{label}:**" in r.audit_md
    assert not failure.success and failure.text == ""


def test_missing_api_key_returns_failure(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = run()
    assert not result.success
    assert "GEMINI_API_KEY" in result.audit_md


def test_load_system_role_sources(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_SYSTEM_ROLE", raising=False)
    assert c.load_system_role("d") == ("d", "default")
    monkeypatch.setenv("GEMINI_SYSTEM_ROLE", "envrole")
    assert c.load_system_role("d") == ("envrole", "env:GEMINI_SYSTEM_ROLE")
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "gemini_role.md").write_text("filrole")
    assert c.load_system_role("d") == ("filrole", ".github/gemini_role.md")


def test_400_without_grounding_still_aborts(monkeypatch):
    fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: api_error(400) for m in c.ALL_APPROVED_MODELS})
    result = run()
    assert not result.success
    assert fake.models.calls == ["gemini-4-carbon", "gemini-4-carbon"]  # med och utan grounding
    assert "avaktiverad" in result.audit_md


def test_404_falls_back_to_next_model(monkeypatch):
    outcomes = {
        D1: api_error(404),
        D2: ok_response(),
    }
    install(monkeypatch, list(outcomes), outcomes)
    result = run()
    assert result.success and result.chosen_model == D2
    assert "404 – modellen ej anropbar" in result.audit_md


def test_grounding_dropped_on_429_then_succeeds(monkeypatch):
    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            self.calls.append((model, bool(getattr(config, "tools", None))))
            if getattr(config, "tools", None):
                raise api_error(429)
            return ok_response()

    fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {})
    fake.models = Models(list(c.ALL_APPROVED_MODELS), {})
    result = run()
    assert result.success and result.chosen_model == "gemini-4-carbon"
    assert fake.models.calls == [("gemini-4-carbon", True), ("gemini-4-carbon", False)]
    assert "Grounding:** `avaktiverad (kvot/stöd saknas)`" in result.audit_md


def test_store_is_opt_in(monkeypatch):
    monkeypatch.delenv("GEMINI_OPT_OUT_STORAGE", raising=False)
    cfg, _ = c.build_generation_config("gemini-4-argon", "s", 0.1, "high")
    assert getattr(cfg, "store", None) is None


def test_standard_review_never_sends_google_search(monkeypatch):
    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            self.calls.append(bool(getattr(config, "tools", None)))
            return ok_response()

    fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {})
    fake.models = Models(list(c.ALL_APPROVED_MODELS), {})
    result = run("standard_review")
    assert result.success and fake.models.calls == [False]
    assert "Grounding:** `av (profil)`" in result.audit_md


def test_deep_investigation_keeps_grounding(monkeypatch):
    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            self.calls.append(bool(getattr(config, "tools", None)))
            return ok_response()

    fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {})
    fake.models = Models(list(c.ALL_APPROVED_MODELS), {})
    result = run("deep_investigation")
    assert result.success and fake.models.calls == [True]
    assert "Grounding:** `aktiv`" in result.audit_md


# --- Vertex AI -----------------------------------------------------------------------------------

SA_JSON = '{"type": "service_account", "project_id": "proj-from-key", "client_email": "x@y", "private_key": "SECRET"}'


def _capture_vertex(monkeypatch):
    seen = {}

    def fake_creds(info, scopes=None):
        seen["info"], seen["scopes"] = info, scopes
        return "CREDS"

    class FakeGenaiClient:
        def __init__(self, **kw):
            seen["client_kwargs"] = kw

    monkeypatch.setattr(c.service_account.Credentials, "from_service_account_info", staticmethod(fake_creds))
    monkeypatch.setattr(c.genai, "Client", FakeGenaiClient)
    return seen


def test_vertex_client_from_service_account(monkeypatch):
    seen = _capture_vertex(monkeypatch)
    monkeypatch.setenv("GCP_SA_KEY", SA_JSON)
    monkeypatch.setenv("GEMINI_API_KEY", "should-not-be-used")
    c.get_gemini_client()
    assert seen["scopes"] == ["https://www.googleapis.com/auth/cloud-platform"]
    assert seen["client_kwargs"] == {"vertexai": True, "project": "proj-from-key", "location": "global",
                                     "credentials": "CREDS"}
    assert c.active_platform() == "Vertex AI (global)"


def test_vertex_project_and_location_overrides(monkeypatch):
    seen = _capture_vertex(monkeypatch)
    monkeypatch.setenv("GCP_SA_KEY", SA_JSON)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-override")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west1")
    c.get_gemini_client()
    assert (seen["client_kwargs"]["project"], seen["client_kwargs"]["location"]) == ("proj-override", "europe-west1")


def test_invalid_service_account_key_never_leaks(monkeypatch):
    _capture_vertex(monkeypatch)
    monkeypatch.setenv("GCP_SA_KEY", '{"private_key": "SECRET"')          # broken JSON
    result = c.run_resilient_generation("p", "sys")
    assert not result.success
    assert "SECRET" not in result.audit_md
    assert "GCP_SA_KEY" in result.audit_md
    assert "Vertex AI" in result.audit_md


def test_ai_studio_fallback_without_service_account(monkeypatch):
    seen = _capture_vertex(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    c.get_gemini_client()
    assert seen["client_kwargs"] == {"api_key": "k"}
    assert c.active_platform() == "AI Studio"


def test_vertex_model_names_are_normalised(monkeypatch):
    class M:
        def __init__(self, name):
            self.name, self.supported_actions = name, None

    class L:
        class models:
            @staticmethod
            def list():
                return [M("publishers/google/models/gemini-3.1-pro-preview"),
                        M("projects/p/locations/global/models/gemini-4-argon"),
                        M("models/gemini-2.5-pro")]
    assert c.fetch_available_models(L()) == {"gemini-3.1-pro-preview", "gemini-4-argon", "gemini-2.5-pro"}


def test_standard_review_has_no_search_by_default():
    assert c.PROFILES["standard_review"].enable_grounding is False
    assert c.PROFILES["deep_investigation"].enable_grounding is True
    on, desc = c.grounding_enabled(c.PROFILES["standard_review"])
    assert (on, desc) == (False, "av (profil)")


def test_grounding_override_by_env(monkeypatch):
    monkeypatch.setenv("GEMINI_ENABLE_GROUNDING", "true")
    assert c.grounding_enabled(c.PROFILES["standard_review"]) == (True, "aktiv (GEMINI_ENABLE_GROUNDING)")
    monkeypatch.setenv("GEMINI_ENABLE_GROUNDING", "false")
    assert c.grounding_enabled(c.PROFILES["deep_investigation"]) == (False, "av (GEMINI_ENABLE_GROUNDING)")


def test_audit_shows_platform(monkeypatch):
    install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: ok_response() for m in c.ALL_APPROVED_MODELS})
    monkeypatch.setenv("GCP_SA_KEY", SA_JSON)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west1")
    assert "Plattform:** `Vertex AI (europe-west1)`" in run().audit_md


def test_max_tokens_with_text_is_accepted_as_truncated():
    assert c.validate_response(ok_response(finish="MAX_TOKENS")) == (True, "MAX_TOKENS")


def test_tier_limits_reach_the_config():
    cfg, _ = c.build_generation_config(SN, "s", 0.1, "low", grounding=False, max_output_tokens=c.PROFILES["snabb"].max_output_tokens)
    assert cfg.max_output_tokens == c.PROFILES["snabb"].max_output_tokens
    assert D1.startswith("gemini-4-")
    assert "flash" not in " ".join(c.PROFILES["djup"].allowed_fallbacks)


def test_audit_reports_tier_tokens_and_cost(monkeypatch):
    resp = ok_response()
    resp.usage_metadata = SimpleNamespace(prompt_token_count=1000, candidates_token_count=500,
                                          thoughts_token_count=1500, tool_use_prompt_token_count=0)
    install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: resp for m in c.ALL_APPROVED_MODELS})
    r = c.run_resilient_generation("p", "sys", profile_name="snabb", tier_source="label")
    assert "Nivå:** `snabb (label)`" in r.audit_md
    assert "Resonemang:** `low`" in r.audit_md         # minimal stöds inte av Flash
    assert "Tokens:** in 1000 · ut 500 · varav thinking 1500" in r.audit_md
    assert "Uppskattad kostnad:** `" in r.audit_md and "uppskattning" in r.audit_md
    assert r.usage == {"input": 1000, "output": 500, "thinking": 1500}


def test_request_timeout_reaches_the_client(monkeypatch):
    seen = _capture_vertex(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    c.get_gemini_client(timeout_s=180)
    assert seen["client_kwargs"]["http_options"].timeout == 180000


def test_run_budget_stops_before_the_job_timeout(monkeypatch):
    install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: api_error(503) for m in c.ALL_APPROVED_MODELS})
    clock = {"t": 0.0}
    monkeypatch.setattr(c.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(c.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + 200))
    r = c.run_resilient_generation("p", "sys", profile_name="snabb")
    assert not r.success
    assert "tidsbudget" in r.audit_md


def test_progress_is_logged(monkeypatch, capsys):
    install(monkeypatch, list(c.ALL_APPROVED_MODELS), {m: ok_response() for m in c.ALL_APPROVED_MODELS})
    c.run_resilient_generation("p", "sys", profile_name="snabb")
    out = capsys.readouterr().out
    assert "start: nivå snabb" in out and f"anrop 1/3 till {SN}" in out and "klart med" in out


def test_no_grounding_forbids_invented_sources(monkeypatch):
    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            self.calls.append((bool(getattr(config, "tools", None)), config.system_instruction))
            return ok_response()

    for profile, grounded in (("standard_review", False), ("deep_investigation", True)):
        fake = install(monkeypatch, list(c.ALL_APPROVED_MODELS), {})
        fake.models = Models(list(c.ALL_APPROVED_MODELS), {})
        assert run(profile).success
        tools_on, instruction = fake.models.calls[0]
        assert tools_on is grounded
        assert (c.NO_GROUNDING_NOTE in instruction) is (not grounded)


def test_budget_check_failure_never_blocks(monkeypatch):
    from core import tiers

    class Repo:
        def get_issues_comments(self, since):
            raise RuntimeError("nät")

    assert c.repo_budget_note(Repo(), tiers.load_config()) == ""


def test_budget_counts_only_bot_comments_this_month(monkeypatch, capsys):
    from datetime import timedelta
    from core import tiers
    start = tiers.month_start()
    cost = "- **Uppskattad kostnad:** `15.00 kr` (x)"
    comments = [SimpleNamespace(body=cost, user=SimpleNamespace(type="Bot"), created_at=start + timedelta(hours=1)),
                SimpleNamespace(body=cost, user=SimpleNamespace(type="Bot"), created_at=start + timedelta(hours=2)),
                SimpleNamespace(body=cost, user=SimpleNamespace(type="User"), created_at=start + timedelta(hours=3))]

    class Repo:
        def get_issues_comments(self, since):
            return comments

    assert c.repo_spend_this_month(Repo()) == 30.0
    note = c.repo_budget_note(Repo(), tiers.load_config())
    assert "30.00 kr" in note and "Bara en notis" in note
    assert "::warning title=Gemini månadsbudget::" in capsys.readouterr().out



# --- tung modell: timeout, omförsök och reserv -----------------------------------------------------

class RecordingModels(FakeModels):
    """Spelar upp en lista utfall per modell och sparar config för varje anrop."""
    def __init__(self, names, script, clock=None, durations=None):
        super().__init__(names, {})
        self.script = {m: list(v) for m, v in script.items()}
        self.configs = []
        self.clock = clock
        self.durations = durations or {}

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        self.configs.append((model, config))
        if self.clock is not None:
            self.clock["t"] += self.durations.get(model, 1)
        outcome = self.script[model].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def install_script(monkeypatch, script, durations=None):
    clock = {"t": 0.0}
    monkeypatch.setattr(c.time, "monotonic", lambda: clock["t"])
    fake = FakeClient(list(c.ALL_APPROVED_MODELS), {})
    fake.models = RecordingModels(list(c.ALL_APPROVED_MODELS), script, clock, durations)
    monkeypatch.setattr(c, "get_gemini_client", lambda **kw: fake)
    return fake


def expected_timeout_ms(tier, model):
    pol = c.tiers.model_policy(c.tiers.load_config(), model, c.PROFILES[tier].request_timeout_s)
    return min(pol.request_timeout_s, c.PROFILES[tier].request_timeout_s) * 1000


def test_primary_gets_its_own_request_timeout(monkeypatch):
    fake = install_script(monkeypatch, {D1: [ok_response()]})
    assert c.run_resilient_generation("p", "sys", profile_name="djup").success
    _, cfg = fake.models.configs[0]
    assert cfg.http_options.timeout == expected_timeout_ms("djup", D1)
    assert expected_timeout_ms("djup", "gemini-4-carbon") == 1_200_000   # tystnadsgräns för carbon i djup
    assert expected_timeout_ms("standard", "gemini-4-neon") == 360_000   # standards gräns begränsar neon


def test_every_model_gets_its_timeout_in_milliseconds(monkeypatch):
    fake = install_script(monkeypatch, {D1: [api_error(404)],
                                        D2: [ok_response()]})
    assert c.run_resilient_generation("p", "sys", profile_name="djup").success
    fake2 = install_script(monkeypatch, {SN: [ok_response()]})
    assert c.run_resilient_generation("p", "sys", profile_name="snabb").success
    assert [cfg.http_options.timeout for _, cfg in fake.models.configs + fake2.models.configs] == \
        [expected_timeout_ms("djup", D1), expected_timeout_ms("djup", D2), expected_timeout_ms("snabb", SN)]
    assert expected_timeout_ms("snabb", SN) == 180_000   # snabbs gräns per anrop


def test_djup_primary_retried_three_times_with_lower_thinking_then_reserve(monkeypatch):
    fake = install_script(monkeypatch, {
        D1: [httpx.ReadTimeout("x")] * 3,
        D2: [ok_response()],
    }, durations={D1: 900})
    r = c.run_resilient_generation("p", "sys", profile_name="djup")
    assert r.success and r.chosen_model == D2
    assert fake.models.calls == [D1, D1, D1, D2]
    levels = [str(cfg.thinking_config.thinking_level).lower() for m, cfg in fake.models.configs if m == D1]
    assert "high" in levels[0] and "medium" in levels[1] and "medium" in levels[2]
    assert "nätverkstimeout (ReadTimeout)" in r.audit_md


def test_djup_retries_a_slow_failure_instead_of_falling_back(monkeypatch):
    # djup får ta tid: ett långt avbrott på carbon ger ett nytt carbon-försök, inte reserven
    fake = install_script(monkeypatch, {D1: [httpx.RemoteProtocolError("x"), ok_response()]},
                          durations={D1: 1100})
    r = c.run_resilient_generation("p", "sys", profile_name="djup")
    assert r.success and r.chosen_model == D1 and fake.models.calls == [D1, D1]


def test_worst_case_djup_still_reaches_the_reserve(monkeypatch):
    # tre fulla försök på carbon (tystnadsgränsen varje gång) lämnar ändå tid åt reserven
    install_script(monkeypatch, {D1: [httpx.ReadTimeout("x")] * 3, D2: [ok_response()]},
                   durations={D1: 1200})
    r = c.run_resilient_generation("p", "sys", profile_name="djup")
    assert r.success and r.chosen_model == D2
    djup = c.PROFILES["djup"]
    cfg = c.tiers.load_config()
    p1 = c._call_cap_s(c.tiers.model_policy(cfg, D1, djup.request_timeout_s), djup)
    p2 = c._call_cap_s(c.tiers.model_policy(cfg, D2, djup.request_timeout_s), djup)
    assert 3 * p1 + 5 + 10 + p2 <= djup.run_budget_s


def test_other_models_keep_three_attempts(monkeypatch):
    fake = install_script(monkeypatch, {SN: [httpx.ReadTimeout("x"), httpx.ReadTimeout("x"),
                                                             ok_response()]})
    assert c.run_resilient_generation("p", "sys", profile_name="snabb").success
    assert fake.models.calls == [SN] * 3



# --- strömning ------------------------------------------------------------------------------------

def chunk(text=None, finish=None, grounding=None, usage=None, raise_text=False):
    class C:
        candidates = [SimpleNamespace(finish_reason=finish, grounding_metadata=grounding)]
        usage_metadata = usage

        @property
        def text(self):
            if raise_text:
                raise ValueError("inga textdelar")
            return text
    return C()


def test_merge_stream_joins_text_and_keeps_last_metadata():
    g = SimpleNamespace(grounding_chunks=[])
    u = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=7,
                        tool_use_prompt_token_count=0)
    r = c.merge_stream([chunk(None), chunk(raise_text=True), chunk("Hej "), chunk("världen", grounding=g),
                        chunk(None, finish="FinishReason.STOP", usage=u)])
    assert r.text == "Hej världen"
    assert r.candidates[0].finish_reason == "FinishReason.STOP" and r.candidates[0].grounding_metadata is g
    assert c.validate_response(r)[0] and c.extract_usage(r)["thinking"] == 7


def test_empty_stream_is_an_interruption_not_an_empty_answer():
    with pytest.raises(c.StreamIncomplete):
        c.merge_stream([])
    assert c.classify_error(c.StreamIncomplete("x"))[0] is True


def test_all_levels_are_streamed_with_thought_summaries(monkeypatch):
    for tier, model in (("djup", D1), ("standard", ST),
                        ("snabb", SN)):
        fake = install_script(monkeypatch, {model: [ok_response()]})
        assert c.run_resilient_generation("p", "sys", profile_name=tier).success
        assert fake.models.streamed == [model]
        _, cfg = fake.models.configs[0]
        assert cfg.thinking_config.include_thoughts is True


def test_client_without_streaming_uses_a_plain_call():
    class Plain:
        def generate_content(self, model, contents, config):
            return ok_response("vanligt")
    r = c.generate(SimpleNamespace(models=Plain()), "gemini-3.8-flash", "p", SimpleNamespace(thinking_config=None))
    assert r.text == "vanligt"


def test_merge_stream_over_many_chunks_keeps_text_finish_and_sources():
    web = SimpleNamespace(web=SimpleNamespace(uri="https://example.org/a", title="Källa A"))
    g = SimpleNamespace(grounding_chunks=[web])
    r = c.merge_stream([chunk("Del 1. "), chunk(None, finish=None), chunk("Del 2. "),
                        chunk("Del 3.", finish="FinishReason.STOP"), chunk(None, grounding=g)])
    assert r.text == "Del 1. Del 2. Del 3."
    assert r.candidates[0].finish_reason == "FinishReason.STOP"
    assert c.validate_response(r)[0] is True
    assert "[example.org/a](https://example.org/a)" in c._extract_sources(r)


def test_snabb_timeout_after_more_than_120_s_goes_straight_to_the_next_model(monkeypatch):
    nxt = c.PROFILES["snabb"].allowed_fallbacks[0]
    fake = install_script(monkeypatch, {SN: [httpx.ReadTimeout("x"), ok_response()], nxt: [ok_response()]},
                          durations={SN: 121})
    r = c.run_resilient_generation("p", "sys", profile_name="snabb")
    assert r.success and fake.models.calls == [SN, nxt]
    assert "nätverkstimeout (ReadTimeout) efter 121 s" in r.audit_md


def test_error_inside_the_stream_is_handled_like_a_call_error(monkeypatch):
    fake = install_script(monkeypatch, {D1: [httpx.RemoteProtocolError("x"), ok_response()]},
                          durations={D1: 300})
    r = c.run_resilient_generation("p", "sys", profile_name="djup")
    assert r.success and r.chosen_model == D1 and fake.models.calls == [D1, D1]


def test_stream_longer_than_its_cap_is_a_timeout(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(c.time, "monotonic", lambda: clock["t"])

    def endless():
        while True:
            clock["t"] += 100
            yield chunk("x")

    class M:
        def generate_content_stream(self, model, contents, config):
            return endless()

    with pytest.raises(httpx.ReadTimeout):
        c.generate(SimpleNamespace(models=M()), "gemini-4-argon", "p", SimpleNamespace(thinking_config=None),
                   stream=True, max_total_s=600)


def test_no_retry_when_it_would_starve_the_reserve(monkeypatch):
    # snabb: 100 s in ryms inte ett nytt försök (180 s) plus reservens 180 s i 420 s
    nxt = c.PROFILES["snabb"].allowed_fallbacks[0]
    fake = install_script(monkeypatch, {SN: [httpx.ConnectError("x"), ok_response()], nxt: [ok_response()]},
                          durations={SN: 100})
    r = c.run_resilient_generation("p", "sys", profile_name="snabb")
    assert r.success and fake.models.calls == [SN, nxt]
    assert "inget omförsök" in r.audit_md


# --- källor: grounding-omdirigeringar löses upp ---------------------------------------------------

REDIR = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQabc"


class FakeHttp:
    def __init__(self, answers):
        self.answers = answers          # (metod, url) -> (status, location) eller Exception
        self.calls = []

    def request(self, method, url, follow_redirects, timeout):
        assert follow_redirects is False and timeout <= 10
        self.calls.append(method)
        a = self.answers.get((method, url), (404, ""))
        if isinstance(a, Exception):
            raise a
        return SimpleNamespace(status_code=a[0], headers={"location": a[1]} if a[1] else {})


def grounded(*uris_titles):
    chunks = [SimpleNamespace(web=SimpleNamespace(uri=u, title=t)) for u, t in uris_titles]
    return SimpleNamespace(candidates=[SimpleNamespace(grounding_metadata=SimpleNamespace(grounding_chunks=chunks))])


def test_redirect_is_resolved_to_the_real_address_without_following_it():
    http = FakeHttp({("HEAD", REDIR): (302, "https://developer.example.com/docs/ocpp?x=1")})
    assert c.resolve_source_url(REDIR, http) == "https://developer.example.com/docs/ocpp?x=1"
    assert http.calls == ["HEAD"]


def test_head_not_allowed_falls_back_to_get():
    http = FakeHttp({("HEAD", REDIR): (405, ""), ("GET", REDIR): (301, "https://a.example/b")})
    assert c.resolve_source_url(REDIR, http) == "https://a.example/b"


@pytest.mark.parametrize("answer", [httpx.ConnectError("x"), (200, ""), (302, "javascript:alert(1)"), (302, "/relativ")])
def test_unresolvable_redirect_gives_none(answer):
    assert c.resolve_source_url(REDIR, FakeHttp({("HEAD", REDIR): answer})) is None


def test_ordinary_links_are_left_untouched():
    http = FakeHttp({})
    assert c.resolve_source_url("https://example.org/a", http) == "https://example.org/a" and http.calls == []


def test_sources_show_real_urls_dedupe_and_mark_unresolved():
    other = REDIR + "def"
    dead = REDIR + "dead"
    resolved = {REDIR: "https://developer.example.com/docs/ocpp", other: "https://developer.example.com/docs/ocpp",
                dead: None}
    md = c._extract_sources(grounded((REDIR, "example.com"), (other, "example.com"), (dead, "easee.com")),
                            resolver=resolved.get)
    assert md.count("developer.example.com/docs/ocpp](https://developer.example.com/docs/ocpp)") == 1
    assert "[easee.com](" + dead + ") *(omdirigering, ej upplöst" in md


def test_source_resolution_failure_never_breaks_the_report():
    def boom(uri):
        raise RuntimeError("x")
    assert c._extract_sources(grounded((REDIR, "a")), resolver=boom) == ""



# --- strömmar som tar slut utan slutsignal, blockering och startfel -------------------------------

def thought_chunk():
    part = SimpleNamespace(thought=True, text="tänker")
    cand = SimpleNamespace(finish_reason=None, grounding_metadata=None, content=SimpleNamespace(parts=[part]))
    return SimpleNamespace(text=None, candidates=[cand], usage_metadata=None, prompt_feedback=None)


def test_stream_of_only_thoughts_without_finish_is_an_interruption_with_counts():
    with pytest.raises(c.StreamIncomplete) as e:
        c.merge_stream([thought_chunk(), thought_chunk(), thought_chunk()])
    assert "3 delsvar, varav 3 resonemang, 0 med text" in str(e.value)
    ok, reason = c.classify_error(e.value)
    assert ok and reason.startswith("strömmen slutade utan slutsignal")


def test_partial_text_without_finish_is_also_an_interruption():
    with pytest.raises(c.StreamIncomplete):
        c.merge_stream([chunk("Del 1, "), chunk("del 2")])


def test_blocked_prompt_is_not_retried():
    blocked = SimpleNamespace(text=None, candidates=[], usage_metadata=None,
                              prompt_feedback=SimpleNamespace(block_reason="BlockedReason.SAFETY"))
    with pytest.raises(c.StreamBlocked) as e:
        c.merge_stream([blocked])
    ok, reason = c.classify_error(e.value)
    assert not ok and "blockerad" in reason


def test_interrupted_stream_goes_to_the_reserve_with_a_clear_reason(monkeypatch):
    nxt = c.PROFILES["snabb"].allowed_fallbacks[0]
    fake = install_script(monkeypatch, {SN: [c.StreamIncomplete("12 delsvar, varav 12 resonemang, 0 med text")],
                                        nxt: [ok_response()]},
                          durations={SN: 150})
    r = c.run_resilient_generation("p", "sys", profile_name="snabb")
    assert r.success and fake.models.calls == [SN, nxt]
    assert "strömmen slutade utan slutsignal (12 delsvar, varav 12 resonemang, 0 med text) efter 150 s" in r.audit_md


def test_start_failure_is_logged(monkeypatch, capsys):
    def boom(**kw):
        raise c.RunConfigError("varken GCP_SA_KEY eller GEMINI_API_KEY finns")
    monkeypatch.setattr(c, "get_gemini_client", boom)
    r = c.run_resilient_generation("p", "sys", profile_name="snabb")
    assert not r.success
    assert "fel vid start, ingen modell anropad: varken GCP_SA_KEY" in capsys.readouterr().out


def test_djup_output_limit_is_65536():
    assert c.PROFILES["djup"].max_output_tokens == 65536


def test_error_detail_shows_the_underlying_api_error_without_the_key():
    try:
        try:
            raise APIError(400, {"error": {"message": "API key not valid: AIzaSyFAKEFAKEFAKEFAKE12345", "status": "INVALID_ARGUMENT"}})
        except APIError as inner:
            raise c.RunConfigError("kunde inte verifiera modellutbud mot Gemini API") from inner
    except c.RunConfigError as err:
        detail = c.api_error_detail(err)
    assert detail.startswith("RunConfigError <- 400 INVALID_ARGUMENT: API key not valid")
    assert "AIza" not in detail and "[borttaget]" in detail


@pytest.mark.parametrize("raw", ["AIzaFAKEKEY123\n", "  AIzaFAKEKEY123  ", '"AIzaFAKEKEY123"', "AIzaFAKEKEY123\r\n"])
def test_api_key_is_trimmed(monkeypatch, raw):
    seen = {}
    monkeypatch.setenv("GEMINI_API_KEY", raw)
    monkeypatch.setattr(c.genai, "Client", lambda **kw: seen.update(kw) or "client")
    c.get_gemini_client()
    assert seen["api_key"] == "AIzaFAKEKEY123"


@pytest.mark.parametrize("raw", ["AIza FAKE", "AIza\nFAKE", "AIzaFÅKE"])
def test_api_key_with_inner_junk_gives_a_clear_error_without_the_key(monkeypatch, raw):
    monkeypatch.setenv("GEMINI_API_KEY", raw)
    with pytest.raises(c.RunConfigError) as e:
        c.get_gemini_client()
    assert "otillåtna tecken" in str(e.value) and "FAKE" not in str(e.value) and "FÅKE" not in str(e.value)


@pytest.mark.parametrize("tier", ["snabb", "standard", "djup"])
def test_every_tier_leaves_room_for_its_reserve(tier):
    # ett misslyckat förstahandsanrop + väntan + reservens hela anrop ska rymmas i nivåns budget
    prof = c.PROFILES[tier]
    cfg = c.tiers.load_config()
    models = [prof.primary_model, *prof.allowed_fallbacks]
    caps = [c._call_cap_s(c.tiers.model_policy(cfg, m, prof.request_timeout_s), prof) for m in models]
    if len(models) > 1:
        assert caps[0] + 5 + caps[1] <= prof.run_budget_s, (tier, caps, prof.run_budget_s)
    assert all(m in c.ALL_APPROVED_MODELS for m in models)
    assert all(m in cfg["pricing"]["models"] for m in models), "varje nivåmodell ska ha ett pris i pristabellen"


def test_progress_callback_sees_every_attempt_and_cannot_break_the_run(monkeypatch):
    install_script(monkeypatch, {D1: [httpx.ReadTimeout("x"), ok_response()]}, durations={D1: 60})
    seen = []

    def cb(ev):
        seen.append((ev["model"], ev["attempt"], ev["max_attempts"]))
        raise RuntimeError("statusfel")
    r = c.run_resilient_generation("p", "sys", profile_name="djup", on_progress=cb)
    assert r.success and seen == [(D1, 1, 3), (D1, 2, 3)]
