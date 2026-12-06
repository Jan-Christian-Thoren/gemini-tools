"""Modelljämförelse: samma utredning körs på flera modeller med en nivås inställningar.

Bygger exakt samma fråga som tools/investigate.py för ett issue och kör den en gång per modell,
låst till just den modellen (GEMINI_MODEL, ingen reservmodell). Varje svar postas som en egen
kommentar, och sist en sammanställning: tid, tokens, om svaret kapades, längd och antal källor.

Miljö: ISSUE_NUMBER, REPOSITORY, GITHUB_TOKEN, GCP_SA_KEY eller GEMINI_API_KEY,
COMPARE_MODELS (kommaseparerad lista), COMPARE_TIER (standard: djup).
Startas manuellt (workflow_dispatch); påverkar inte vanliga utredningar.
"""
import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from core import tiers
from core.client import ALL_APPROVED_MODELS, get_github_context, load_system_role, log, run_resilient_generation
from tools.investigate import DEFAULT_ROLE, build_prompt

COMPARE_HEADER = "## 🧪 Gemini modelljämförelse"


def main() -> int:
    issue_number = int(os.environ["ISSUE_NUMBER"])
    tier = os.environ.get("COMPARE_TIER", "djup").strip() or "djup"
    models = [m.strip() for m in os.environ.get("COMPARE_MODELS", "").split(",") if m.strip()]
    unknown = [m for m in models if m not in ALL_APPROVED_MODELS]
    if not models or unknown:
        print(f"::error::COMPARE_MODELS saknas eller innehåller ej godkända modeller: {', '.join(unknown) or '(tom)'}")
        return 1

    cfg = tiers.load_config()
    _, repo = get_github_context()
    issue = repo.get_issue(number=issue_number)
    prompt, attached, _ = build_prompt(issue, issue_number, cfg)
    role_text, role_source = load_system_role(DEFAULT_ROLE)
    log(f"jämförelse på #{issue_number}, nivå {tier}, modeller: {', '.join(models)}")

    rows = []
    for model in models:
        os.environ["GEMINI_MODEL"] = model
        t0 = time.monotonic()
        r = run_resilient_generation(prompt=prompt, system_instruction=role_text, role_source=role_source,
                                     profile_name=tier, tier_source=f"jämförelse, låst till {model}")
        secs = int(time.monotonic() - t0)
        u = r.usage or {}
        sources = r.sources_md.count("\n- [") if r.sources_md else 0
        status = "kapat" if r.truncated else ("klart" if r.success else "misslyckades")
        rows.append((model, status, secs, u.get("input", 0), u.get("output", 0), u.get("thinking", 0),
                     len(r.text or ""), sources))
        body = (f"{COMPARE_HEADER} – {model} ({tier})\n\n{r.text or '*Inget svar.*'}\n{r.sources_md}\n\n---\n"
                f"{r.audit_md}")
        issue.create_comment(body[:65000])
        log(f"{model}: {status} efter {secs} s")
    os.environ.pop("GEMINI_MODEL", None)

    table = ["| Modell | Utfall | Tid | Tokens in | ut | varav resonemang | Svar (tecken) | Källor |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, st, s, i, o, th, n, src in rows:
        table.append(f"| `{m}` | {st} | {s} s | {i} | {o} | {th} | {n} | {src} |")
    issue.create_comment(
        f"{COMPARE_HEADER} – sammanställning ({tier})\n\nSamma fråga som utredningen, en modell i taget, "
        f"utan reservmodell. Bifogade repofiler: {len(attached)}. Kvaliteten bedöms genom att läsa svaren ovan.\n\n"
        + "\n".join(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
