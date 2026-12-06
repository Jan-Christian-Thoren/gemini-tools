import os
import re
import sys
from pathlib import Path

# Lägg till repots rot så att core/ kan importeras oavsett var skriptet körs ifrån
sys.path.append(str(Path(__file__).resolve().parent.parent))
from core import tiers
from core.client import repo_budget_note, get_github_context, load_system_role, run_resilient_generation

DEFAULT_ROLE = (
    "Du är en teknisk utredare och senior mjukvaruarkitekt. "
    "Ditt uppdrag är att analysera frågeställningen i detta ärende, "
    "granska eventuellt bifogade filer och föreslå robusta åtgärder."
)

REPORT_HEADER = "## 📋 Gemini Utredningsrapport"
SPLIT_HEADER = "### ✂️ Förslag: dela upp utredningen"
PROGRESS_HEADER = "## ⏳ Gemini Utredning – pågår"
LOCAL_TZ = "Europe/Stockholm"

# Orsaker där en mindre fråga hjälper: tid, avbrott och serverfel. Behörighet och konfiguration gör det inte.
TIME_MARKERS = ("tidsbudget", "timeout", "nätverksfel", "utan slutsignal", "504", "500", "serverfel")

SPLIT_ROLE = (
    "Du hjälper till att planera utredningar. Ett utredningsuppdrag kunde inte slutföras i en körning "
    "(för stort eller för tidskrävande). Föreslå hur det kan delas upp i 2–6 deluppdrag som vart och ett "
    "kan utredas för sig. Svara på svenska i Markdown och utför inte själva utredningen. För varje deluppdrag: "
    "en rubrik med förslag på issuetitel, vilka av uppdragets frågor eller delar det täcker, en kort "
    "avgränsning, och vilka andra deluppdrag det bygger på. Avsluta med en rekommenderad ordning. "
    "Varje deluppdrag ska vara så avgränsat att det rimligen kan besvaras i ett svar."
)
STATUS_FAILURE_HEADER = "## ⚠️ Gemini Utredning – Körning avbruten"
STATUS_SKIPPED_HEADER = "## ⏸️ Gemini Utredning – ingen körning"

def _local(ts: float) -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.fromtimestamp(ts, ZoneInfo(LOCAL_TZ)).strftime("%H:%M")


class ProgressComment:
    """Statuskommentar i issuet medan en djup-utredning pågår. Postas vid start, uppdateras vid varje
    nytt modellanrop och tas bort när rapporten är postad. Fel här stoppar aldrig utredningen."""

    def __init__(self, issue, tier: str, models: list[str], budget_s: int, now=None):
        import time as _t
        self.issue, self.tier, self.models, self.budget_s = issue, tier, models, budget_s
        self.now = now or _t.time
        self.started = self.now()
        self.comment = None
        self._post(["Startar."])

    def body(self, lines: list[str]) -> str:
        return (f"{PROGRESS_HEADER}\n\nNivå: **{self.tier}** · startad {_local(self.started)} · "
                f"modellordning: {' → '.join(f'`{m}`' for m in self.models)} · längsta tid cirka "
                f"{round(self.budget_s / 3600, 1)} h.\n\n" + "\n".join(f"- {l}" for l in lines) +
                "\n\n*Kommentaren uppdateras vid varje nytt försök och tas bort när rapporten är postad. "
                "Ligger den kvar länge utan rapport: se körningen under Actions.*")

    def _post(self, lines):
        try:
            if self.comment is None:
                self.comment = self.issue.create_comment(self.body(lines))
            else:
                self.comment.edit(self.body(lines))
        except Exception as err:
            print(f"Statuskommentaren kunde inte uppdateras ({type(err).__name__})")

    def update(self, ev: dict):
        lines = [f"Nu: `{ev['model']}`, försök {ev['attempt']} av {ev['max_attempts']}, resonemang "
                 f"{ev['thinking']}, startat {_local(self.now())} ({ev['elapsed_s'] // 60} min in i körningen)."]
        if ev.get("previous"):
            lines.append(f"Tidigare: {ev['previous'][:300]}")
        self._post(lines)

    def remove(self):
        try:
            if self.comment is not None:
                self.comment.delete()
        except Exception as err:
            print(f"Statuskommentaren kunde inte tas bort ({type(err).__name__})")


def needs_split(result, tier: str) -> str:
    """Orsak att föreslå uppdelning (tom sträng = ingen). Bara för djup: kapat svar, eller misslyckande av
    tidsskäl efter alla försök."""
    if tier != "djup":
        return ""
    if result.success and result.truncated:
        return "svaret kapades vid nivåns utdatagräns"
    if not result.success:
        hits = [r for r in (result.reasons or ()) if any(m in r for m in TIME_MARKERS)]
        if hits:
            return "utredningen kunde inte slutföras i tid (" + "; ".join(hits)[:300] + ")"
    return ""


def split_proposal(prompt: str, reason: str) -> str:
    """Förslag på uppdelning i deluppdrag, med ett kortare anrop på standard-nivån (utan webbsökning).
    Tom sträng om förslaget inte gick att ta fram."""
    print(f"Tar fram förslag på uppdelning: {reason}")
    r = run_resilient_generation(prompt=prompt, system_instruction=SPLIT_ROLE, role_source="uppdelning",
                                 profile_name="standard", tier_source="förslag på uppdelning")
    if not r.success or not r.text.strip():
        return ""
    return (f"\n\n---\n{SPLIT_HEADER}\n\n*Orsak: {reason}. Förslaget bygger bara på uppdragstexten; "
            f"skapa deluppdragen som egna issues och sätt `utredning` på var och en.*\n\n{r.text.strip()}\n\n"
            f"<details><summary>Modellinformation för förslaget</summary>\n\n{r.audit_md}\n</details>")


def build_prompt(issue, issue_number: int, cfg: dict, extra: str = "") -> tuple[str, list, list]:
    """Utredningens fråga: titel, beskrivning och repofiler som nämns med sökväg i beskrivningen,
    inom max_input_bytes. Returnerar (prompt, bifogade filer, filer över gränsen)."""
    body_text = issue.body if issue.body else ""
    raw_matches = re.findall(
        r"`([a-zA-Z0-9_\-./]+\.[a-zA-Z0-9]+)`|(?:\s|^)([a-zA-Z0-9_\-./]+\.[a-zA-Z0-9]+)",
        body_text,
    )
    candidate_paths = {m[0] or m[1] for m in raw_matches}

    attached_files = []
    budget = int(cfg["max_input_bytes"])
    skipped = []
    for file_str in sorted(candidate_paths):
        path = Path(file_str.strip("./"))
        if not path.is_file() or str(path).startswith(".git/"):
            continue
        try:
            size = path.stat().st_size
            if size > budget:
                skipped.append(str(path))
                continue
            content = path.read_text(encoding="utf-8", errors="replace")
            budget -= size
            attached_files.append(f"### Fil: `{path}`\n```\n{content}\n```\n")
            print(f"Bifogade fil: {path}")
        except Exception as e:
            print(f"Kunde inte läsa {path}: {type(e).__name__}")

    context_block = ("\n---\n### Källkodsfiler från repot\n" + "\n".join(attached_files)) if attached_files else ""
    if skipped:
        context_block += f"\n*(Ej bifogade, över gränsen {cfg['max_input_bytes']} byte: {', '.join(skipped)})*\n"

    prompt = f"""
### Uppdragsbeskrivning (GitHub Issue #{issue_number})
**Titel:** {issue.title}

**Beskrivning:**
{body_text if body_text else 'Ingen beskrivning angiven.'}
{context_block}
{extra}
---
Vänligen leverera en utredningsrapport formaterad i ren Markdown.
"""
    return prompt, attached_files, skipped


def main():
    issue_number = int(os.environ["ISSUE_NUMBER"])
    _, repo = get_github_context()
    cfg = tiers.load_config()
    event_name, event = tiers.load_github_event()
    tiers.settle(cfg, event_name, event)
    issue = repo.get_issue(number=issue_number)  # läses efter väntan: aktuell text och aktuella etiketter
    event = tiers.with_fresh_labels(event, [l.name for l in issue.labels])
    choice = tiers.select_tier(cfg, event_name, event)

    print(f"Hanterar Issue #{issue_number}: {issue.title} (händelse {event_name or 'okänd'})")

    comments = list(issue.get_comments())
    has_previous = any(REPORT_HEADER in (c.body or "") for c in comments)
    recent_djup = tiers.djup_recently_used([(c.body, c.created_at) for c in comments], cfg)
    run, note = tiers.should_run(event_name, event, choice, has_previous, recent_djup)
    if not run:
        if note:
            issue.create_comment(f"{STATUS_SKIPPED_HEADER}\n\n{note}. Ingen modell anropades.")
        print(f"Ingen körning: {note or 'redan utredd eller inget val'}")
        sys.exit(0)

    extra = f"\n---\n### Extra fråga från {event['comment']['user']['login']}\n{choice.extra_prompt}\n" \
        if choice.extra_prompt else ""
    prompt, attached_files, skipped = build_prompt(issue, issue_number, cfg, extra)

    budget_md = repo_budget_note(repo, cfg)
    role_text, role_source = load_system_role(DEFAULT_ROLE)
    print(f"Rollkälla: {role_source}, nivå: {choice.tier} ({choice.source})")
    progress = None
    if choice.tier == "djup":
        t = tiers.get_tier(cfg, choice.tier)
        progress = ProgressComment(issue, choice.tier, list(t.models), t.run_budget_s)
    result = run_resilient_generation(
        prompt=prompt,
        system_instruction=role_text,
        role_source=role_source,
        profile_name=choice.tier,
        tier_source=choice.source,
        on_progress=progress.update if progress else None,
    )
    skipped_note = f"\n*Filer över storleksgränsen bifogades inte: {', '.join(skipped)}.*" if skipped else ""

    budget_block = f"\n\n{budget_md}" if budget_md else ""

    reason = needs_split(result, choice.tier)
    split_md = split_proposal(prompt, reason) if reason else ""

    if not result.success:
        issue.create_comment(f"""{STATUS_FAILURE_HEADER}

Utredningen kunde inte genomföras med godkänd analysmodell. Inget tekniskt resultat har genererats.

{result.audit_md}{skipped_note}{budget_block}{split_md}
""")
        if progress:
            progress.remove()
        print("Körning avbruten; statusrapport postad.")
        sys.exit(1)

    attached_summary = f"\n*Bifogade källkodsfiler: {len(attached_files)} st.*" if attached_files else ""
    final_comment = f"""{REPORT_HEADER} ({result.chosen_model})

{result.text}
{result.sources_md}

---
{result.audit_md}{skipped_note}{budget_block}
*Automatiserad rapport genererad via Gemini API.{attached_summary}*{split_md}"""

    issue.create_comment(final_comment)
    if progress:
        progress.remove()
    print(f"Rapport postad med {result.chosen_model}.")


if __name__ == "__main__":
    main()
