# gemini-tools

Delade skript för Gemini i GitHub Actions: kodgranskning av PR:er (`tools/code_review.py`) och utredningar av issues (`tools/investigate.py`). Workflows i de anslutna repona checkar ut det här repot och kör skripten.

## Välja AI-nivå

Alla anrop körs på en av tre nivåer. Modeller, resonemang, utdatagränser, tidsgränser och pristabell står **bara** i [`config/gemini-tiers.yml`](config/gemini-tiers.yml).

| Nivå | Används för | Modell (enligt konfigurationen) | Resonemang | Max utdata |
| --- | --- | --- | --- | --- |
| `snabb` | standard: PR-sammanfattning, lint-förklaring, statusrapport | Flash-Lite (reserv Hydrogen) | låg | ~4 000 tokens |
| `standard` | vanlig kodgranskning | Neon (reserv Hydrogen) | låg | ~16 000 tokens |
| `djup` | arkitektur, svår felsökning, säkerhet, utredningar | Carbon (reserv Neon, sedan 3.1 Pro) | hög | ~65 000 tokens (resonemanget räknas in) |

**Så väljs nivån** (högst prioritet först):

1. **Kommentar** i PR:en eller issuet: `/gemini snabb|standard|djup [fri fråga]`. Den fria texten skickas med som extra fråga. Kommandot får användas av repots medlemmar; `djup` bara av kontona i `djup_command_users` (ägarens personkonto; organisationen själv kan inte kommentera).
2. **Label:** `ai:snabb`, `ai:standard` eller `ai:djup`. Att sätta labeln startar en körning. Har en PR flera ai-labels gäller den billigaste.
3. **Default:** `standard` (neon) för kodgranskning av PR (`review_default_tier`), `snabb` för utredningar på issues (`default_tier`).

Ingenting eskalerar av sig självt: en modell som inte svarar ersätts bara av samma eller en billigare modell inom nivån.

**När körs det?**
- PR öppnas: en granskning. Nya pushar körs bara om PR:en inte redan har en granskning, och en ny push avbryter en pågående körning.
- En ai-label sätts eller ett `/gemini`-kommando skrivs: alltid en ny körning.
- Issues: etiketten `utredning` startar en utredning; `/gemini …` i en kommentar kör om den.
- `djup` körs högst en gång per PR eller issue och timme.

**Starta en utredning i rätt ordning.** Annars kan flera workflows starta samtidigt, med halvfärdig text eller fel nivå:
1. Skapa issuet **utan etiketter** och skriv klart titel och beskrivning: frågan, sammanhanget och filer som ska bifogas (sökväg i backticks, t.ex. `` `docs/EV.md` ``).
2. Sätt en eventuell nivåetikett (`ai:standard` eller `ai:djup`). Utan `utredning` startar den ingenting.
3. Sätt `utredning` **sist**, som ett eget steg.

Skapa aldrig issuet med etiketterna direkt (`gh issue create --label utredning,ai:djup` eller `labels` i API-anropet). GitHub skickar då en händelse per etikett, och två körningar startar. Har beskrivningen ändrats efter starten: kör om med `/gemini <nivå>`. Att ta bort och sätta tillbaka `utredning` startar ingen ny körning.

**Djup är en bakgrundsutredning och får ta tid** (beslut 2026-12-06). Budgeten är 5 timmar och jobbet får gå i 355 minuter (GitHub Actions avbryter efter 360). Carbon och Neon har inget eget tak för ett helt svar och en tystnadsgräns på 1 200 s; Vertex avslutar ett enskilt svar efter cirka 20 minuter. Carbon försöker upp till tre gånger innan Neon tar över, och ett långt avbrott ger ett nytt försök i stället för ett byte till reserven. Vanliga frågor hör hemma i vanliga AI-dialoger, inte här. Medan en djup-utredning pågår finns en statuskommentar i issuet (*⏳ Gemini Utredning – pågår*) med modell, försök och starttid i svensk tid. Den uppdateras vid varje nytt försök och tas bort när rapporten är postad; ligger den kvar utan rapport har jobbet avbrutits utifrån. Blir en djup-utredning ändå för stor – svaret kapas vid utdatagränsen, eller den misslyckas av tidsskäl efter alla försök – avslutas kommentaren med *Förslag: dela upp utredningen*: 2–6 deluppdrag med titel, frågor, avgränsning och ordning, framtagna med ett kortare anrop på standard-nivån utan webbsökning. Fel som inte har med tid att göra (behörighet, konfiguration) ger inget sådant förslag. Snabb och standard behåller sina korta gränser, och nivåns gräns per anrop begränsar alltid modellens.

 diff eller bilagor över 200 kB trunkeras och det står i rapporten. Alla anrop är strömmade (`generate_content_stream`) med resonemangssammanfattningar, enligt Google Clouds rekommendation för långa svar, så att förbindelsen aldrig är tyst under ett långt resonemang. Utan strömning stängdes den efter ~320 s. Reglerna står under `model_defaults` och kan ändras per modell under `model_params`: tidsgräns 300 s per anrop (gäller tystnad mellan delsvar), högst 600 s för ett helt svar, och ett nätverksfel efter mer än 120 s görs inte om, utan nästa modell tar över. Ett omförsök görs bara om reservmodellen ändå hinner få hela sin tid. `gemini-4-argon` får högst ett omförsök, med resonemang `medium`. Orsaken i sidfoten anger felklassen, t.ex. `nätverkstimeout (ReadTimeout)` eller `tillfälligt nätverksfel (RemoteProtocolError)`. Varje nivå har en tidsgräns per anrop och en total tidsbudget, så att en statusrapport hinner postas innan jobbet når sin egen tidsgräns. Loggen visar löpande vad som händer, med ett livstecken varje minut under långa anrop.

**Flera etiketter på en gång** ger ändå bara en körning. Vid etikett- och öppna-händelser väntar körningen `settle_s` (20 s) innan modellen anropas. Kommer en till händelse under tiden avbryts den första körningen (workflowens concurrency), och den sista läser issuet eller PR:en på nytt: aktuell text och aktuella etiketter. Ordningen ovan gäller ändå, så att texten är klar när körningen startar.

**Månadsbudget per repo (bara larm):** botens sidfötter sedan den 1:a summeras. Över `budget.monthly_sek_per_repo` körs vald nivå ändå, men rapporten får en varningsrad (`⚠️ Månadsbudget: …`) och Actions-loggen en varning. Gränsen räknas på uppskattningarna, inte på fakturan. Det verkliga kostnadstaket (spend cap) sätts på Google Cloud-kontot.

**Källor:** utan webbsökning (snabb och standard) instrueras modellen att inte hänvisa till källor som inte finns i underlaget. Riktiga länkar finns bara när grounding är på, under "Referenser & Källor". Vertex ger källorna som tidsbegränsade omdirigeringar (`vertexaisearch.cloud.google.com/grounding-api-redirect/…`) med bara domännamnet som titel. De löses upp till den verkliga adressen när rapporten skapas (ett steg, målsidan hämtas aldrig); en länk som inte går att lösa upp märks "ej upplöst".

**Sidfoten i varje bot-kommentar** visar plattform (Vertex AI eller AI Studio), nivå och hur den valdes, modell, tokens (in, ut och varav thinking) och en uppskattad kostnad i kronor från pristabellen i konfigurationen. Priserna där är uppskattningar och ska stämmas av mot fakturan.

**Runner:** snabb och standard körs på `ubuntu-slim` (en kärna, 0,002 USD per minut mot 0,006 för `ubuntu-latest`, jobbgräns 15 min) med `timeout-minutes: 14`. Nivåernas tidsbudget ryms där, och ett test vaktar det. Djup körs på `ubuntu-latest` med 355 min. Workflowen väljer runner med samma villkor som för tidsgränsen.

## Plattform

`GCP_SA_KEY` (service account-JSON) ger Vertex AI; utan den används `GEMINI_API_KEY` mot AI Studio. Nyckelns innehåll loggas aldrig.
