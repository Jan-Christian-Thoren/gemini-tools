import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import compare_models as cm


class Issue:
    def __init__(self):
        self.title, self.body, self.comments = "Fråga", "Beskrivning utan filer", []

    def create_comment(self, body):
        self.comments.append(body)


def test_each_model_runs_locked_and_gets_its_own_comment_plus_summary(monkeypatch):
    issue = Issue()
    monkeypatch.setattr(cm, "get_github_context", lambda: (None, SimpleNamespace(get_issue=lambda number: issue)))
    seen = []

    def fake_run(**kw):
        seen.append((os.environ.get("GEMINI_MODEL"), kw["profile_name"]))
        trunc = os.environ["GEMINI_MODEL"] == "gemini-4-neon"
        return SimpleNamespace(success=True, truncated=trunc, text="Svar", sources_md="\n- [a](https://a)",
                               audit_md="- **Nivå:** `djup`", usage={"input": 10, "output": 20, "thinking": 5})
    monkeypatch.setattr(cm, "run_resilient_generation", fake_run)
    monkeypatch.setenv("ISSUE_NUMBER", "41")
    monkeypatch.setenv("COMPARE_MODELS", "gemini-4-argon, gemini-4-neon")
    assert cm.main() == 0
    assert seen == [("gemini-4-argon", "djup"), ("gemini-4-neon", "djup")]
    assert "GEMINI_MODEL" not in os.environ
    assert len(issue.comments) == 3 and issue.comments[0].startswith(cm.COMPARE_HEADER + " – gemini-4-argon")
    summary = issue.comments[-1]
    assert "| `gemini-4-neon` | kapat |" in summary and "| `gemini-4-argon` | klart |" in summary


def test_unapproved_model_is_refused(monkeypatch):
    monkeypatch.setenv("ISSUE_NUMBER", "1")
    monkeypatch.setenv("COMPARE_MODELS", "gemini-9-unknown")
    assert cm.main() == 1
