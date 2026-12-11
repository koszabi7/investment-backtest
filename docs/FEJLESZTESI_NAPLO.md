# Fejlesztési napló – TDK Investment Simulation

Ez a dokumentum a projekt fejlődését dokumentálja **időrendben, a kezdetektől**,
minden jelentősebb változás mögötti **döntéssel és indoklással**. Célja, hogy
a dokumentumot végigolvasva megérthető legyen nemcsak az, hogy *mi* épült fel,
hanem az is, *miért* néz ki így, és hogyan kapcsolódnak egymáshoz a modulok.

A jelenlegi állapot **leíró** (nem történeti) összefoglalóját a
[`project_context.md`](project_context.md) tartalmazza – ha csak azt akarod
tudni, "hogyan működik most a rendszer", azt olvasd. Ez a napló azt mondja el,
**hogyan jutottunk el idáig**, és miért nem úgy néz ki a rendszer, ahogy egy
nulláról induló tervezés alapján kinézhetne.

A fázisok dátumai a git történetből (1–2. fázis) és a fejlesztői
munkamenetek sorrendjéből (3–8. fázis) származnak.

---

## 0. fázis – Kezdeti architektúra (2026-09-19 – 09-20)

**Kontextus.** A projekt egy viselkedési pénzügyi (behavioral finance) és
LLM-alapú kutatás első, "Aider"-rel (AI páros-programozó eszközzel) épített
verziója volt. A cél: bizonyítani, hogy egy kontextustudatos LLM-asszisztens
dinamikus kockázatkezeléssel javíthatja egy portfólió kockázattal korrigált
hozamát.

**Architektúra.** Havi ciklusú szimuláció, 4 versengő profillal:

| Modul | Szerepe |
|---|---|
| `config.py` | `DEV_MODE` kapcsoló (Mock First elv), szimulációs időtáv, **modellszekvencia** (`MODEL_SEQUENCE`: melyik OpenAI-modellt kell használni egy adott dátumtól, hogy a szimuláció ne "lásson előre") |
| `simulation/profiles.py` | 4 profil: Baseline (100% ETF), Kísérlet 1 (Core-Satellite, 80/20 ETF/részvény, teljes időzítés), Kísérlet 2 (ugyanaz, időzítés nélkül), Kísérlet 3 (teljes szabadság az ETF/részvény arányban) |
| `simulation/data_manager.py` | `yfinance` árfolyam-letöltés + mock (statikus szöveg) havi hír |
| `simulation/portfolio_math.py` | `Portfolio` osztály (készpénz/eszköz-könyvelés) + hozam/Sharpe/MDD metrikák |
| `llm/client.py` + `llm/schemas.py` + `llm/prompts.py` | Egylépéses LLM-hívás: a modell egyszerre látja a hírt, a portfóliót, és dönt az ETF/részvény/készpénz arányról (`PortfolioDecision` séma) |
| `main.py` + `reporting/reporter.py` | Havi Time Loop, CSV-mentés |

**Kulcsdöntések ekkor:**
- **Mock First elv**: `DEV_MODE=True` esetén az `llm/client.py` hálózati hívás
  nélkül, szimulált válasszal tér vissza – a szimulációs időhurok ingyenesen
  tesztelhető, mielőtt valódi API-hívásokba kerülne pénz.
- **Modellszekvencia** a look-ahead bias ellen: mivel egy 2021–2026-os
  visszatesztet 2026-ban futtatunk, a "jelenlegi" (2026-os) GPT-modell már
  "ismeri" a 2022-es medvepiac kimenetét. A `MODEL_SEQUENCE` ezért mindig azt
  a modellt választja, amelyik a szimulált dátum pillanatában valóban
  elérhető volt.
- **Core-Satellite elnevezés**: itt még *valóban* eszközosztályokat jelentett
  (80% ETF "core" + 20% aktív részvény "satellite").

Ez az architektúra az **1. fázisig (ld. lentebb) élt**, amikor egy teljes
koncepcióváltás felváltotta.

---

## 1. fázis – Teljes újratervezés: kizárólag piaci időzítésre fókuszálás

**A döntés kiváltó oka.** A felhasználó egy részletes scope-váltási
specifikációt adott: a kutatás **kizárólag piaci időzítésre** fókuszáljon,
ne eszközallokációra. Az indoklás (a felhasználó szavaival): az
eszközválasztás (melyik részvényt/ETF-et vegyük) egy külön, nehezen
kontrollálható változó, amely elfedi a valódi kutatási kérdést – hogy egy
LLM *időzítésben* (mikor fektessünk be, mikor várjunk) tud-e segíteni.

Ez a legnagyobb egyszeri architektúraváltás a projekt történetében: **minden
modul újraíródott**, a `project_context.md` is ekkor született meg (a
korábbi, kódba nem került `Projekt Inicializálási Dokumentum` helyett).

### 1.1. Modellek: modellszekvencia → egyetlen rögzített Llama-3

**Döntés:** a `MODEL_SEQUENCE` (OpenAI GPT-modellek cserélése dátum szerint)
megszűnt. Helyette **egyetlen, rögzített, nyílt súlyú Llama-3-modell** fut a
teljes szimuláción, két profillal:
- `test`: `Meta-Llama-3-8B-Instruct`, lokálisan (Ollama).
- `simulation`: `Meta-Llama-3-70B-Instruct`, felhőben (Groq).

**Indoklás:** a nagy nyílt súlyú Llama-modellek közül a Llama 3 70B-nek a
legkorábbi a kiadása (2024.04.18.), tudásbázisa 2023 decemberében zárul –
ez adja a leghosszabb, look-ahead bias-től mentes szimulációs ablakot. A
Llama 3.1/3.3-nak ugyanez a tudásbázis-lezárása, de később adták ki, így
azoknál később kellene kezdeni a szimulációt (kevesebb hasznos ablak).

**Következmény:** `config.SIMULATION_START_DATE` a modell **kiadási**
dátumához (nem a tudásbázis-lezáráshoz) igazodik, mert a finomhangolás/RLHF
a kiadásig tarthatott – `config.validate_simulation_window()` figyelmeztet,
ha ezt megsértjük.

### 1.2. Döntési frekvencia: havi → heti

**Döntés:** `config.DECISION_FREQUENCY_DAYS = 7`. **Indoklás:** finomabb
felbontás, közelebb áll a valós kereskedési/befizetési gyakorisághoz.

### 1.3. Terminológia: "core-satellite" jelentésváltása

Ez a legfontosabb fogalmi váltás, és forrása sok későbbi félreértésnek, ha
valaki a régi kódot nézi: a **"core-satellite" innentől NEM eszközosztályt**
jelent, hanem azt, hogy a heti befektetési keret **melyik részéről dönthet
a stratégia**:

- **Nem diszkrecionális (mechanikus DCA-) komponens**: a keret rögzített
  hányada, minden ciklusban automatikusan befektetve.
- **Diszkrecionális (taktikai) komponens**: a keret maradék hányada + a
  belőle felhalmozott készpénz – ERRŐL dönt a stratégia (szabályalapú vagy
  LLM): most fektesse be, vagy tartsa vissza.

Ez a `timing.CycleAllocator` osztályban él (`simulation/timing.py` teljes újraírása),
és **egységesen** szolgálja ki a szabályalapú és az LLM-profilt, hogy a
kettő közvetlenül összehasonlítható legyen.

### 1.4. Profilok: 4 → 3, más felosztással

| Régi (0. fázis) | Új (1. fázis) | Miért |
|---|---|---|
| Baseline (100% ETF) | Baseline (passzív DCA) | Változatlan koncepció |
| Kísérlet 1 (Core-Satellite, teljes időzítés) | **Szabályalapú időzítés** (mozgóátlag, LLM nélkül) | Az LLM-profil **kontrollcsoportja** legyen egy tisztán matematikai szabály, nem egy másik ETF/részvény-arány |
| Kísérlet 2 (Core-Satellite, nincs időzítés) | *(összevonva a 3. profillal, a diszkrecionális arány paraméterén keresztül reprodukálható)* | Egyetlen paraméterezhető LLM-profil egyszerűbb, mint kettő |
| Kísérlet 3 (teljes szabadság) | **LLM-vezérelt időzítés** | ld. fent |

### 1.5. Döntéshozatal: egy LLM → két, elszeparált ügynök

**Döntés:** az "Elemző" ügynök *csak* a heti híreket látja és piaci
hangulatot/kockázatot értékel (`AnalystAssessment`); a "Döntéshozó" ügynök az
árfolyamot/portfóliót/korábbi döntéseket látja, de **a hírek szövegét nem**,
csak az Elemző strukturált értékelését (`TimingDecision`).

**Indoklás:** ez egy explicit **megerősítési torzítás elleni védelem** – a
döntéshozó nem tudja a saját hírinterpretációját közvetlenül "igazolni" a
nyers szövegből, csak egy már objektivizált (számszerűsített) értékelésen
keresztül dönt.

### 1.6. Kiértékelés: naiv metrikák → pénzáramlás-alapúak

A régi `simulation/portfolio_math.py` egyszerű (végérték/kezdőérték) CAGR-t és a
befizetésekkel "szennyezett" Sharpe-rátát számolt (minden befizetés
hozamnak számított). Az új verzió:
- **XIRR-szerű évesített hozam** (bisekciós pénzáramlás-modell).
- **Befizetéstől megtisztított ciklusonkénti hozamok** a Sharpe/Sortino-hoz.
- Új mutatók: **Sortino**, **Calmar**, **Timing Alpha** (hozamtöbblet a
  baseline-hoz képest), **Cash Drag** (a készpénztartás becsült
  hozamvesztesége).
- A **HHI** (koncentrációs index) törölve – egyetlen eszköznél nincs
  értelme (a régi rendszer többeszközös volt).

### 1.7. Ekkor érintett/újraírt fájlok

`config.py`, `simulation/profiles.py`, `llm/schemas.py`, `llm/prompts.py`, `llm/client.py`,
`simulation/data_manager.py`, `simulation/timing.py` (új), `simulation/portfolio_math.py`, `reporting/reporter.py`,
`main.py`, `project_context.md` (új).

---

## 2. fázis – Lokális Ollama-modell bekötése

**Kontextus.** Az 1. fázis után a `llm/client.py` még a régi, egyedi
Groq-specifikus (`GROQ_API_KEY`, hardcoded `base_url`) kódot használta a
tényleges hívásokhoz. A felhasználó egy már létező, helyi Ollama-modellt
(`llama3-8b-sim`, egy llm/Modelfile-lal rögzített determinizmussal:
`temperature=0`, `seed=42`, `num_ctx=8192`) akart bekötni a `test` profilhoz.

**Döntések:**
- **Generikus env-változó séma** (`LLM_PROFILE`, `LLM_BASE_URL`,
  `LLM_API_KEY`, `LLM_MODEL`) a profilonként elnevezett változók
  (`GROQ_API_KEY`, `ACTIVE_MODEL_PROFILE` stb.) helyett – **indoklás**: a
  `test` (lokális Ollama) és `simulation` (felhős) profil között váltás
  ezután csak a `.env` négy sorának átírását igényli, ugyanaz a kliens-kód
  szolgálja ki mindkettőt.
- **Strukturált kimenet**: kézi `json.loads()` + `Pydantic(**dict)` helyett
  az OpenAI SDK `beta.chat.completions.parse()` hívása
  (`response_format=schema_cls`) – a válasz már validáltan érkezik, és a
  `.content` mezőben megmarad a nyers szöveg is (ez később, a 3. fázisban
  vált fontossá).
- **`scripts/check_llm.py`** smoke teszt: ellenőrzi a szerver elérhetőségét
  (`client.models.list()`) és egy valódi Elemző-hívást, `raise_on_error=True`
  módban (a hiba ne a biztonságos fallback mögé rejtve jelenjen meg).
- **Biztonsági észrevétel útközben**: az `api_key` mezőt a `ModelProfile`
  dataclass-on `field(repr=False)`-lá tettük, hogy egy naplózott/kiírt
  objektum sose szivárogtassa ki a kulcsot.

**Érintett fájlok:** `config.py` (`ModelProfile`, `get_model_profile()`),
`llm/client.py` (`_call_llm_structured`), `scripts/check_llm.py` (új).

---

## 3. fázis – Heti drill-down HTML riport

**Kontextus.** A felhasználó azt kérte: futás közben (illetve utána)
láthassa **hetente lebontva**, mi ment be és mi jött ki az LLM-ből –
beleértve a tényleges promptokat és a nyers válaszokat, nem csak a
végeredményt.

**Döntés:** a CSV-kimenetek (kvantitatív adat) mellett egy **különálló**
HTML-riport készül, mert a promptok/nyers válaszok szövegesek, nagyok, és
más célt szolgálnak (emberi átnézés, nem statisztikai elemzés). Ebből
következik egy tiszta rétegződés:

- **`reporting/report_records.py`** (új): `LLMCallLog` (egy LLM-hívás promptja +
  nyers válasza + feldolgozott válasza) és `CycleRecord` (egy ciklus egy
  profilra vonatkozó teljes bemenete/kimenete) – **kizárólag adatstruktúra**,
  logika nélkül.
- **`reporting/html_report.py`** (új): a `CycleRecord`-okból épít egy önálló, offline
  (JS-függőség nélküli, natív `<details>`-alapú) HTML fájlt, hetenkénti
  lenyitható elemekkel.
- **`llm/client.py` módosítása**: a `get_analyst_assessment`/
  `get_timing_decision` egy opcionális `debug_log` listát tölt fel – ez
  **DEV_MODE-ban is** megtörténik (a promptot akkor is összeállítjuk, csak
  nem küldjük el), hogy a riport mock futásnál is informatív legyen.

**Miért nem a CSV-be került ez az adat?** Mert a CSV-sorok mennyiségi
elemzésre (pandas, grafikonok) szolgálnak; egy több kilobájtos prompt-szöveg
minden sorban ezt akadályozná. A két kimenet (CSV + HTML) tudatosan
független egymástól.

---

## 4. fázis – Futás közbeni folyamatjelző, és két, tesztelés közben talált hiba

**Kontextus.** A felhasználó DEV_MODE=False-ra állította a valós futáshoz,
és megkérdezte: futás közben látható-e, melyik hét fut, és hány LLM-hívás
készült el/van még hátra.

**Döntés:** `tqdm` progress bar profilonként, `desc="[i/N] Profilnév"`,
`postfix={"hét": dátum, "LLM hívások": "x/y"}` – az `y` (várt összes hívás)
előre kiszámítható, mert egy LLM-profil ciklusa mindig pontosan 2 hívást
(Elemző + Döntéshozó) tesz. Ehhez a korábbi, minden ciklusban `print()`-elő
kód `logger.debug`-ra süllyedt, hogy ne törje meg a progress bar sorát.

**Két, ez közben talált és javított hiba** (ezek NEM a progress bar részei,
hanem a tesztelés melléktermékei):

1. **GDELT DOC API rate limit (HTTP 429)** minden hívásnál. **Javítás**:
   minimális várakozás hívások között + exponenciális backoff 429-re.
2. **Súlyosabb, rejtett hiba**: egy sikertelen hírlekérdezés eredménye
   (üres lista) **véglegesen gyorsítótárazódott** "nincs hír" eredményként –
   egy átmeneti kimaradás így örökre hamis adatot "égetett volna bele" a
   cache-be. **Javítás**: hiba esetén a `get_weekly_news` korán visszatér,
   a cache-fájlt NEM írja ki, így a következő futás újra próbálja.

Ez a 2. hiba **közvetlenül motiválta az 5. fázis architektúráját**: ha egy
hírforrás megbízhatatlan, a hibakezelésnek explicit, látható döntésnek kell
lennie, nem csendes degradációnak.

---

## 5. fázis – A hírbeszerzés teljes újraépítése: GDELT DOC API → BigQuery + Wayback Machine

**A döntés kiváltó oka.** A GDELT DOC 2.0 API két okból alkalmatlan egy
több éves visszateszthez: (a) rate limitelt (ld. 4. fázis), (b) csak az
utolsó kb. 3 hónapot fedi le megbízhatóan. A felhasználó egy részletes
specifikációt adott az áttéréshez.

### 5.1. Alapelv: a hírbeszerzés különválik a szimulációtól

**Döntés:** a hírbeszerzés egy **külön, előre lefuttatandó** lépés
(`scripts/prepare_news.py`), amely feltölti a `data/news/` lokális
cache-t. A szimuláció (`main.py`) futása közben **SOSEM** hív külső
hírforrást – csak olvas (`news/store.py`).

**Indoklás:** ez a 4. fázis "csendes degradáció" problémájának végleges,
architekturális megoldása. Ha egy hét hiányzik a cache-ből, a szimuláció
**egyértelmű hibával áll le** (`MissingNewsCacheError`, a hibaüzenetben a
pontos `prepare_news.py`-parancs, amivel a hiányt be kell tölteni) – nincs
"csendben nincs hír" eset.

### 5.2. Jelöltkiválasztás: GDELT 2.0 publikus BigQuery-adatbázis

**Döntés:** `news/bigquery.py` a `gdelt-bq.gdeltv2.*_partitioned` táblákból
(GKG, EventMentions, Events) választ jelölteket, angol nyelvű, gazdasági
témájú (kezdetben az `"ECON_"` előtaggal – ld. 7. fázis, ahol ez pontosabbá
vált), **volumen** (említésszám) szerint rangsorolva.

**Költségkontroll döntés:** minden lekérdezés előtt `dry_run=True` fut, a
becsült bájtszámot naplózza; ha meghaladja a `max_bytes_per_query` limitet,
a **valós, fizető** lekérdezés nem indul el. Az előkészítő script a teljes
időszakra becsült összmennyiséget is kiírja, megerősítést kérve (`--yes`-szel
átugorható).

### 5.3. Szövegletöltés: Wayback Machine elsőbbséggel

**Döntés:** a jelöltek rangsor szerinti letöltésekor a sorrend
(`text_source_order`) alapesetben: (1) **Wayback Machine-pillanatkép**, a
döntési időpontnál **nem későbbi**, ahhoz legközelebbi mentés (CDX Server
API, `to=<döntési nap>` paraméterrel); (2) **élő oldal**, ha nincs
pillanatkép.

**Ez a look-ahead bias elleni védelem kulcseleme, és megéri kiemelni,
miért:** ha a cikket a döntés után letöltött élő verzióból nyernénk ki, a
cikk szövege tartalmazhatna **utólagos szerkesztést** (pl. egy hír frissül,
ahogy a helyzet fejlődik, vagy egy cikkhez utólag hozzáadják a végeredményt).
A Wayback-pillanatkép garantálja, hogy a promptba **pontosan az a szöveg**
kerül, amit egy valós döntéshozó a döntés pillanatában olvashatott volna.

**Megbízhatósági döntések:** alacsony párhuzamosság, szolgáltatónkénti
minimális szünet, exponenciális backoff `Retry-After` figyelembevételével,
és **folytathatóság** – minden cikk azonnal JSONL-be kerül, újraindításkor a
már (sikeresen vagy véglegesen sikertelenül) próbáltak kihagyódnak.

### 5.4. Tokenkeret és csonkítás: `news/budget.py`

**A probléma:** a hírek mennyisége és hossza változó; ha egyszerűen minden
cikket beillesztenénk, a prompt túllépné a modell kontextusablakát.

**Döntés – dinamikus keretszámítás minden híváskor:**
```
news_budget = num_ctx − system_prompt_tokens − user_prompt_tokens_without_news
              − reserved_output_tokens − safety_margin
```
majd egy **zárt alakú "water-filling" (vízszint-feltöltés)** algoritmus: a
cikkek egyenlő eséllyel indulnak, de a rövidebb cikkek fel nem használt
kerete a hosszabbakhoz kerül, amíg a keret elfogy vagy minden cikk elfér.
**Indoklás a water-filling mellett** (nem egyszerű egyenlő osztás): egy
egyenlő osztás elveszne, ha egy cikk rövidebb a rá jutó résznél – a
felszabaduló token ezzel a módszerrel nem vész el, hasznosan a hosszabb
cikkekhez kerül. A csonkítás szóhatáron történik (bináris kereséssel, a
tokenizáló monotonitására hagyatkozva), `" […]"` jelöléssel.

**Tokenizáló-döntés:** elsődlegesen a modell saját (Llama-3) tokenizálója
(`tokenizers` csomag, helyi `tokenizer.json`), heurisztikus (szóalapú)
becslésre esve vissza, ha ez nem elérhető – **duplázott biztonsági
ráhagyással**, mert a becslés kevésbé pontos.

### 5.5. Konfiguráció: `config.yaml` + `news/config.py`

**Döntés:** a hírbeszerzés paraméterei **külön** YAML-fájlban élnek, nem a
`config.py`-ban. **Indoklás:** a hírbeszerzés más függőségeket igényel
(`google-cloud-bigquery`, `trafilatura`, `tokenizers`) és önálló,
előre lefuttatandó lépés – nincs ok, hogy a szimuláció fő futása (amely
ezeket sosem importálja) a `config.py`-n keresztül ismerje őket.

### 5.6. Tesztek és dokumentáció

`tests/test_news_budget.py` (a water-filling/csonkítás logika, tisztán
offline), `tests/test_news_store.py` (a hiányzó-cache hiba + garantáltan
nincs hálózati hívás, socket-szintű blokkolással ellenőrizve),
`tests/test_integration_single_week.py` (valós BigQuery-hitelesítést
igényel, hitelesítés hiányában automatikusan kihagyva). `README.md` (új) –
a Google Cloud projekt/BigQuery sandbox/ADC beállítása.

**Ekkor felfedezett és javított apró hibák** (a nagy átépítés
melléktermékei, tesztelés közben): a `llm/prompts.py` placeholder-átnevezése
(`news_headlines` → `news_articles`) után a `llm/client.py`-ban és a
`scripts/check_llm.py`-ban maradt egy régi hívási forma – mindkettőt
javítottuk és a helyi Ollama-modellen újra leteszteltük.

**Ekkor létrehozott/érintett fájlok:** `config.yaml`, `news/config.py`,
`news/types.py`, `news/bigquery.py`, `news/download.py`, `news/budget.py`,
`news/tokenizer.py`, `news/store.py`, `scripts/prepare_news.py`,
`llm/client.py` (az Elemző hívás átalakítása), `main.py` (a hírbeszerzés
bekötése), `simulation/data_manager.py` (a GDELT-kód teljes eltávolítása – innentől
csak árfolyamletöltés), `config.py` (a GDELT-specifikus konstansok
törlése), `tests/`, `README.md`.

---

## 6. fázis – GCP-setup végigvezetése, és két, csak éles hitelesítéssel felfedezhető hiba

**Kontextus.** Az 5. fázis kódja nem volt tesztelhető valós BigQuery-
hitelesítés nélkül. A felhasználóval végigmentünk a `gcloud` CLI
telepítésén (Homebrew), a bejelentkezésen, egy új GCP-projekt
létrehozásán, a BigQuery API engedélyezésén és az Application Default
Credentials beállításán.

**Két valódi hiba, amit csak ez a hitelesítés tett felfedezhetővé:**

1. **Hiányzó particiószűrés.** A `news/bigquery.py` lekérdezései a `DATE`/
   `SQLDATE`/`MentionTimeDate` mezőkre szűrtek, de nem a `_PARTITIONTIME`
   particiós pszeudooszlopra. Ennek híján minden heti lekérdezés a **teljes**
   GDELT-adatbázist (2015-től) pásztázta volna végig. **Javítás:** minden
   CTE WHERE-ágába bekerült a `DATE(_PARTITIONTIME) BETWEEN ...` feltétel is
   – élesben ellenőrizve, hogy a táblák valóban ingestion-time
   particionáltak.
2. **Rossz `location` paraméter.** A `QueryJobConfig(location=...)` nem
   létező tulajdonság volt a telepített SDK-verzióban (`AttributeError`).
   **Javítás:** a `location` a `client.query()` hívásra került át.

Mindkét hibát valós lekérdezésekkel igazoltuk (dry run + tényleges
jelöltkiválasztás + egy valós Wayback-letöltés is sikeresen lefutott).

---

## 7. fázis – Gazdasági, azon belül részvénypiaci hírszűrés finomítása

**Kontextus.** A 6. fázis végén futtatott valós lekérdezés eredményei
(a puszta `"ECON_"` előtaggal) túlnyomórészt **nem gazdasági** híreket
hoztak (pl. Izrael–Gáza tudósítások), mert a GDELT GKG egy dokumentumot sok,
egymástól független témával jelöl meg, és egy hosszú geopolitikai hír
mellékesen kaphat gazdasági témát is (pl. olajár-hatás említése miatt).

**1. döntés – a hard szűrő szűkítése.** A `"ECON_"` előtag helyett egy élő
BigQuery-mintavétellel azonosított, kifejezetten pénzügyi/gazdasági
témakód-lista (`ECON_STOCKMARKET`, `ECON_EARNINGSREPORT`,
`ECON_INTEREST_RATES`, `ECON_CENTRALBANK` stb.).

**2. döntés – rangsorolási elsőbbség, nem újabb szűrő.** A felhasználó
kérése ("gazdasági hír, *azon belül ha lehet* piaci") egy kétszintű
preferenciát ír le, nem egy második hard szűrőt. Ezért egy
`market_theme_prefixes` lista (`ECON_STOCKMARKET`, `ECON_EARNINGSREPORT`,
`ECON_IPO`) csak a **rangsorolást** módosítja
(`ORDER BY is_market DESC, volume DESC`) – ha nincs elég piaci jelölt,
a lista a többi gazdasági híranyaggal töltődik ki, nem marad üres.

**Felfedezett probléma útközben #1 – "kitchen sink" dokumentumok.** Élő
teszten kiderült, hogy egyes (napi geopolitikai helyzetjelentés jellegű)
dokumentumok **1000+ GDELT-témával** vannak megjelölve, és ezért
véletlenszerűen egy gazdasági témát is felszednek. **Döntés:** egy
`max_document_theme_count` küszöb (a valós témaszám-eloszlás percentiliseit
megmérve: fókuszált piaci hírek jellemzően 2–90 témával rendelkeznek)
kizárja az ennél "szélesebben" megjelölt dokumentumokat.

**Felfedezett probléma útközben #2 – a `WB_332_CAPITAL_MARKETS` kód.** Ez a
World Bank-taxonómia kód (szabályozási/politikai "tőkepiac" fogalom) is
rendszeresen megjelent hosszú, nem piaci elemzéseken – **törölve** mindkét
listából.

**Felfedezett probléma útközben #3 – strukturális dedup-hiba (független a
téma-finomítástól).** A legmagasabb *volumenű* (leggyakrabban említett)
dokumentumok éppen a legszélesebben **szindikált** (sok forrásban
újraközölt) hírek – ezek a cím/URL szerinti dedup után kevés **egyedi**
történetre esnek össze (élesben mérve: 30 SQL-sor → 3 egyedi jelölt, holott
36 113 releváns sor létezett összesen). **Döntés:** a SQL-lekérdezés a
dedup ELŐTT `candidates_per_week × candidate_overfetch_multiplier`
(alapértelmezés: 15×) sort kér le, és csak a dedupolt eredmény csonkolódik
a célszámra.

**Nyitott, dokumentált korlát (nem implementált, döntést igényel).** Még a
finomított szűréssel is, a találatok többsége geopolitikai jellegű, mert a
GDELT GKG témacímkézése **kulcsszó/szótár-alapú, nem NLP-alapú** –
`ECON_STOCKMARKET` egyetlen héten 100 000+ dokumentumot jelölt meg,
feltehetően a "market"/"stock" szavak nem pénzügyi értelemben (pl.
"labor market") való előfordulása miatt is. Egy erősebb megoldás (megbízható
pénzügyi hírforrás-domainek allowlistje) **szándékosan nincs
implementálva**, mert ellentmondana az eredeti "objektív, kézi szűrés
nélküli, tisztán volumenalapú" kiválasztási elvnek (ld. 5.2. pont) – ez egy
tudatosan a felhasználóra hagyott döntési pont.

---

## 8. fázis – Ez a dokumentum

A felhasználó kérése: egy markdown fájl, amely a projekt fejlődését és a
döntések indoklását a kezdetektől dokumentálja, úgy, hogy az architektúra
és a modulok kapcsolata is megérthető legyen belőle. Ez maga a
`FEJLESZTESI_NAPLO.md`.

---

## 9. fázis – Prompt v1 (angol, aszimmetrikus alapelv, diszkrét akciók)

**Kiindulás:** a `run_007`/`run_008` és a `grid_hf8b` kiértékelése szerint az
LLM-profil hozamhátránya lényegében cash drag (átl. készpénz 1,3–1,5%, a
halasztások sikere 34–37%, a hangulat–következő heti hozam korreláció ≈ 0), és
a 8B a hangulattól függetlenül ~0,6 arányban fektetett be.

**Változtatások (régi változat: `llm/prompts_v0.py`, `llm/schemas_v0.py`):**
A. aszimmetrikus alapelv (alapeset: befektetés, a halasztásnak ára van);
B. trendadatok (ár vs. 20 hetes mozgóátlag, 4 és 13 hetes hozam);
C. diszkrét akciók (`INVEST_ALL/75/50/25`, `HOLD_ALL`) az `invest_ratio`/`cash_ratio` helyett,
   az arányok az `action`-ből származnak;
D. indoklás-első mezősorrend (mindkét ügynöknél);
E. kontrariánus olvasat (a negatív hangulat nem halasztási ok, az eufória igen);
F. a korábbi döntések indoklása nem kerül a promptba, csak az arány;
G. horgonyzott hangulat-/kockázati skála az Elemzőnél;
H'. minden promptszöveg és LLM-kimenet angol;
I. nincs dátum és abszolút árfolyam a promptokban (a cikkfejlécből is kikerült a dátum).

**Egyéb:** az Elemző-gyorsítótár kulcsa tartalmazza a `PROMPT_VERSION`-t és az
Elemző-promptok hash-ét; a HTML-riport jelzi, hogy az indoklás nem része a promptnak.

**Módszertani figyelmeztetés:** a v1 változtatások egy részét (A, E) a
`run_008` mintáján látott mintázatok motiválták; hozamjavulás ezért NEM
bizonyítja a képességet, csak out-of-sample (külön időszakon) mérve. A
promptváltozatokat külön kísérletként kell kezelni és a számukat jelenteni.

---

## 10. fázis – Futások, rács, statisztikai kiértékelés (2026-10-03 – 10-16)

**Futások időrendben** (részletes leltár: `Dolgozat írás/6_Kiertekeles_es_konkluzio.md`):
- `run_001–003` (2026-10-03): rövid működéstesztek (2–4 hét); `run_004–006`: félbemaradt, LLM-kimenet nélkül.
- `run_007` (Llama-3-8B, Ollama, 123 hét) – az első teljes futás; `run_008` (Llama-3-70B, HF router/featherless-ai, 2026-10-14).
- **Rács:** a lokális 8B rács (~1,5 óra/kombináció) leállítva; helyette `grid_hf8b` (Llama-3.1-8B, HF router/deepinfra), 27 kombináció (készpénzplafon × diszkrecionális arány × halasztási plafon), 13,6 óra, 2024-07-29-től. A kombinációk közös Elemző-gyorsítótárat használnak.
- **Prompt v1** (9. fázis), majd a rács legjobb cellája (cash10/llm025/def02) két modellel: `grid_grid_best_hf8b`, `grid_grid_best_cloud` (2026-10-15).

**Statisztikai kiértékelés** (`scripts/bootstrap_analysis.py`, kimenet: `runs/bootstrap_results/`):
- Páros stacionárius blokk-bootstrap (L = 4 hét, B = 10 000) a heti, befizetéstől megtisztított hozamkülönbségekre → 95%-os CI az éves időhozam- és Sharpe-különbségre.
- MDE = 2,80 × SE (α = 5%, erő = 80%).
- Oracle-plafon: tökéletes előrelátású időzítő a szimulátor saját motorjával (a szabályalapú profilt 0,000000 EUR eltéréssel reprodukálja); anti-oracle; megszerzett hányad.
- Cash drag és időzítés felbontása: Δ ≈ −E[c]·E[r] − Cov(c, r).
- Hangulat–hozam Spearman-korreláció bootstrap CI-vel; modell- és promptkontrasztok.

**Fő eredmények:** 31 LLM-konfiguráció egyike sem hozott értelmezhető többletet a passzív DCA-hoz képest; a hátrány 55–66%-a cash drag; hangulat–következő heti hozam ρ ≈ 0 (CI ±0,18); az oracle-plafon +0,19…+1,06 pp/év. Az MDE a legjobb konfigurációban a plafonnál is nagyobb, ezért a hozamalapú teszt a kis készségre vak.

**Ismert, még nem javított korlát:** a heti ár a hét utolsó napjának zárása, a dátum a hét eleje, a hírablak a dátum előtti 7 nap → a hírek ~4 kereskedési nappal régebbiek az árnál (csökkenti a hírek értékét, look-ahead-et nem okoz). Lásd a `6_` fájl 3.6 és 7.1 pontját.

---

## Összefoglaló architektúra-térkép (a 7. fázis végén)

```mermaid
flowchart TB
    subgraph Előkészítés["Előkészítés (scripts/prepare_news.py) – KÜLÖN lépés, hálózatot használ"]
        BQ[news/bigquery.py<br/>GDELT BigQuery jelöltkiválasztás]
        DL[news/download.py<br/>Wayback/élő letöltés + trafilatura]
        NC[news/config.py + config.yaml]
        BQ --> DL
        NC -.paraméterek.-> BQ
        NC -.paraméterek.-> DL
        DL --> CACHE[("data/news/<br/>candidates/*.parquet<br/>articles/*.jsonl")]
    end

    subgraph Szimuláció["Szimuláció (main.py) – SOSEM hív hálózatot hírhez"]
        NS[news/store.py<br/>csak OLVAS]
        NB[news/budget.py<br/>tokenkeret + csonkítás]
        LLM[llm/client.py<br/>Elemző + Döntéshozó ügynök]
        TIM[simulation/timing.py<br/>CycleAllocator +<br/>MovingAverageStrategy]
        PM[simulation/portfolio_math.py<br/>Portfolio + metrikák]
        REP[reporting/reporter.py + reporting/report_records.py<br/>+ reporting/html_report.py]
        PROF[simulation/profiles.py]
        CFG[config.py]
        DM[simulation/data_manager.py<br/>csak árfolyam]

        CACHE --> NS
        NS --> NB
        NB --> LLM
        LLM --> MAIN[main.py]
        TIM --> MAIN
        PM --> MAIN
        PROF -.profilok.-> MAIN
        CFG -.paraméterek.-> MAIN
        DM --> MAIN
        MAIN --> REP
    end

    REP --> OUT[("*_results.csv<br/>Osszehasonlito_tablazat.csv/png<br/>Szimulacio_Reszletek.html<br/>run_config_log.json")]
```

**Hogyan olvasd:** a bal oldali dobozban semmi nem fut a `main.py`
meghívásakor – az ott lévő modulokat kizárólag a `scripts/prepare_news.py`
importálja. A jobb oldali dobozban semmi nem hív hálózatot hírért – a
`news/store.py` a bal oldal által elkészített fájlokból olvas, és
hiba esetén megáll, nem hidal át csendben. Ez a szétválasztás az 5. fázis
központi döntése, és a 4. fázisban felfedezett hiba (csendes cache-romlás)
egyenes következménye.
