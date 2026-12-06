import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import investigate as inv


def res(success=True, truncated=False, reasons=()):
    return SimpleNamespace(success=success, truncated=truncated, reasons=reasons, text="", audit_md="")


def test_split_is_proposed_for_truncated_djup_answers():
    assert "kapades" in inv.needs_split(res(truncated=True), "djup")


def test_split_is_proposed_when_djup_fails_for_time_reasons():
    for reason in ("gemini-4-carbon: nätverkstimeout (ReadTimeout) efter 1200 s",
                   "gemini-4-neon: tidsbudget 18000 s räcker inte för ett nytt anrop",
                   "gemini-4-carbon: strömmen slutade utan slutsignal (3 delsvar)",
                   "gemini-4-carbon: 504 – timeout mot upstream"):
        assert inv.needs_split(res(success=False, reasons=(reason,)), "djup"), reason


def test_no_split_for_other_failures_other_tiers_or_complete_answers():
    assert inv.needs_split(res(success=False, reasons=("gemini-4-carbon: 403 – åtkomst nekad",)), "djup") == ""
    assert inv.needs_split(res(truncated=True), "standard") == ""
    assert inv.needs_split(res(), "djup") == ""


def test_split_proposal_uses_standard_without_grounding_and_marks_the_section(monkeypatch):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return SimpleNamespace(success=True, text="1. Del A\n2. Del B", audit_md="- **Nivå:** `standard`")
    monkeypatch.setattr(inv, "run_resilient_generation", fake)
    md = inv.split_proposal("uppdraget", "svaret kapades vid nivåns utdatagräns")
    assert seen["profile_name"] == "standard" and seen["system_instruction"] == inv.SPLIT_ROLE
    assert inv.SPLIT_HEADER in md and "Del B" in md and "kapades" in md


def test_failed_split_proposal_gives_nothing(monkeypatch):
    monkeypatch.setattr(inv, "run_resilient_generation",
                        lambda **kw: SimpleNamespace(success=False, text="", audit_md=""))
    assert inv.split_proposal("uppdraget", "x") == ""


class FakeComment:
    def __init__(self, body):
        self.body, self.edits, self.deleted = body, 0, False

    def edit(self, body):
        self.body, self.edits = body, self.edits + 1

    def delete(self):
        self.deleted = True


class FakeIssue:
    def __init__(self):
        self.comments = []

    def create_comment(self, body):
        self.comments.append(FakeComment(body))
        return self.comments[-1]


def test_progress_comment_is_posted_updated_and_removed():
    issue = FakeIssue()
    p = inv.ProgressComment(issue, "djup", ["gemini-4-carbon", "gemini-4-neon"], 18000, now=lambda: 1765036800.0)
    c = issue.comments[0]
    assert c.body.startswith(inv.PROGRESS_HEADER) and "`gemini-4-carbon` → `gemini-4-neon`" in c.body
    p.update({"model": "gemini-4-carbon", "attempt": 2, "max_attempts": 3, "thinking": "medium",
              "elapsed_s": 1200, "previous": "gemini-4-carbon: 504 – timeout mot upstream efter 1199 s"})
    assert c.edits == 1 and "försök 2 av 3" in c.body and "20 min in" in c.body and "504" in c.body
    assert "- **Nivå:** `" not in c.body and "📋" not in c.body   # räknas inte som rapport eller djup-körning
    p.remove()
    assert c.deleted and len(issue.comments) == 1


def test_progress_comment_failures_never_raise():
    class Broken:
        def create_comment(self, body):
            raise RuntimeError("nät")
    p = inv.ProgressComment(Broken(), "djup", ["m"], 60)
    p.update({"model": "m", "attempt": 1, "max_attempts": 1, "thinking": "high", "elapsed_s": 0, "previous": ""})
    p.remove()
