"""Röktest: ett minimalt anrop per nivå och modell med exakt nivåns konfiguration.

Kör innan en PR med ändrad nivåkonfiguration mergas. Skriver API:ts felmeddelande vid fel och,
vid 400, provar varianter utan en parameter i taget för att visa vilken parameter modellen
avvisar. Avslutar med kod 1 om någon nivås förstahandsmodell inte svarar.
Loggar aldrig nyckel eller prompt utöver den fasta testfrågan.
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from core import tiers
from core.client import (ALL_APPROVED_MODELS, active_platform, api_error_detail, build_generation_config,
                         error_code, fetch_available_models, generate, get_gemini_client, log)

PROMPT = "Svara bara med ordet OK."


def call(client, model, stream=False, **kw):
    cfg, applied = build_generation_config(model_name=model, system_instruction="Röktest.", temperature=0.0, **kw)
    t0 = time.monotonic()
    try:
        r = generate(client, model, PROMPT, cfg, stream=stream)
        u = getattr(r, "usage_metadata", None)
        toks = f"in {getattr(u, 'prompt_token_count', '?')} ut {getattr(u, 'candidates_token_count', '?')} " \
               f"thinking {getattr(u, 'thoughts_token_count', '?')}" if u else "usage saknas"
        return True, f"200 OK på {time.monotonic() - t0:.1f} s, resonemang {applied}{', strömmat' if stream else ''}, {toks}"
    except Exception as err:
        return False, api_error_detail(err), error_code(err)


CANDIDATE_PREFIXES = ("gemini-4-",)


def model_info(client, model: str) -> str:
    """Plattformens egna uppgifter om modellen (namn, beskrivning, gränser, version)."""
    try:
        m = client.models.get(model=model)
    except Exception as err:
        return f"ingen modellinfo ({api_error_detail(err)})"
    parts = []
    for field, label in (("display_name", "namn"), ("version", "version"), ("input_token_limit", "in max"),
                         ("output_token_limit", "ut max"), ("thinking", "thinking")):
        v = getattr(m, field, None)
        if v not in (None, ""):
            parts.append(f"{label} {v}")
    desc = " ".join(str(getattr(m, "description", "") or "").split())
    if desc:
        parts.append(f"beskrivning: {desc[:300]}")
    return "; ".join(parts) or "inga uppgifter"


def probe_candidates(cfg) -> None:
    """Kandidater till djup (alla gemini-4-* hos plattformen): modellinfo och ett anrop med djup-nivåns
    exakta inställningar. Påverkar inte röktestets utfall."""
    t = tiers.get_tier(cfg, "djup")
    client = get_gemini_client(timeout_s=t.request_timeout_s)
    try:
        offered = sorted(fetch_available_models(client))
    except Exception as err:
        log(f"kandidater: kunde inte lista modeller ({api_error_detail(err)})")
        return
    for model in [m for m in offered if m.startswith(CANDIDATE_PREFIXES)] + ["gemini-3.1-pro-preview"]:
        log(f"kandidat {model}: {model_info(client, model)}")
        full = dict(thinking_level="high", grounding=True, max_output_tokens=t.max_output_tokens,
                    request_timeout_s=300, stream=True)
        res = call(client, model, **full)
        log(f"kandidat {model} med djup-inställningar: {'OK' if res[0] else 'FEL'} – {res[1]}")
        if not res[0] and len(res) > 2 and res[2] == 400:
            for label, variant in (("thinking low", dict(full, thinking_level="low")),
                                   ("utan thinking", dict(full, thinking_level="")),
                                   ("utan max_output_tokens", dict(full, max_output_tokens=None)),
                                   ("utan grounding", dict(full, grounding=False))):
                v = call(client, model, **variant)
                log(f"  diagnos {label}: {'OK' if v[0] else 'FEL'} – {v[1]}")


def main() -> int:
    cfg = tiers.load_config()
    log(f"röktest, plattform {active_platform()}")
    try:
        offered = sorted(m for m in fetch_available_models(get_gemini_client()) if m.startswith("gemini"))
        new = [m for m in offered if m not in ALL_APPROVED_MODELS]
        log(f"Gemini-modeller hos plattformen: {', '.join(offered) or 'inga'}")
        log(f"ej godkända i gemini-tools (används aldrig): {', '.join(new) or 'inga'}")
    except Exception as err:
        log(f"kunde inte lista modeller: {api_error_detail(err)}")
    failures = 0
    for name in tiers.TIER_NAMES:
        t = tiers.get_tier(cfg, name)
        client = get_gemini_client(timeout_s=t.request_timeout_s)
        for i, model in enumerate(t.models):
            level = tiers.supported_thinking_level(cfg, model, t.thinking_level)
            policy = tiers.model_policy(cfg, model, t.request_timeout_s)
            full = dict(thinking_level=level, grounding=t.grounding, max_output_tokens=t.max_output_tokens,
                        request_timeout_s=policy.request_timeout_s, stream=policy.stream)
            res = call(client, model, **full)
            log(f"{name}/{model}: {'OK' if res[0] else 'FEL'} – {res[1]}")
            if res[0]:
                continue
            if i == 0:
                failures += 1
            if len(res) > 2 and res[2] == 400:
                for label, variant in (("utan thinking", dict(full, thinking_level="")),
                                       ("thinking low", dict(full, thinking_level="low")),
                                       ("utan max_output_tokens", dict(full, max_output_tokens=None)),
                                       ("utan grounding", dict(full, grounding=False))):
                    v = call(client, model, **variant)
                    log(f"  diagnos {label}: {'OK' if v[0] else 'FEL'} – {v[1]}")
    probe_candidates(cfg)
    log(f"röktest klart: {failures} nivå(er) där förstahandsmodellen inte svarar")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
