# Futtatási útmutató – TDK Investment Simulation

Ez a dokumentum egy **végigcsinálható lépéssor** a projekt futtatásához,
nulláról egy teljes szimulációig. Ha azt akarod tudni, *hogyan működik* a
rendszer, olvasd a [`project_context.md`](project_context.md)-t; ha azt,
*miért* néz ki így, a [`FEJLESZTESI_NAPLO.md`](FEJLESZTESI_NAPLO.md)-t. Ez a
fájl a *"mit gépeljek be"* kérdésre válaszol.

Minden parancsot a projekt gyökeréből futtatva kell kiadni:
```bash
cd "/Users/kozmaszabolcsandras/Documents/AI Msc/TDK/tdk_investment_sim"
```

---

## 0. Áttekintés: mi történik, és milyen sorrendben

```
1. Egyszeri telepítés      →  Python venv, gcloud CLI, Ollama
2. Egyszeri beállítás      →  .env, GCP-projekt, config.yaml/config.py
3. Ellenőrzés              →  check_llm.py, egy BigQuery dry run
4. Hírbeszerzés            →  scripts/prepare_news.py   (KÜLÖN lépés, hálózatot használ)
5. Szimuláció              →  python main.py             (csak a cache-ből olvas)
6. Kimenetek átnézése      →  CSV / PNG / HTML riport
```

A **4. és 5. lépés különválik** (ld. `FEJLESZTESI_NAPLO.md` 5. fázisa): a
szimuláció sosem hív hálózatot hírért, ezért a hírbeszerzést mindig előbb
kell lefuttatni a vizsgált időszakra.

---

## 1. Egyszeri telepítés

### 1.1. Python virtuális környezet

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ellenőrzés: `.venv/bin/python --version` (3.10+ kell).

### 1.2. Google Cloud CLI és projekt (a hírbeszerzéshez)

Ha ezt már egyszer végigcsináltad, ugord át – ellenőrizd gyorsan:
```bash
gcloud config get-value project   # legyen kiírva egy projekt-ID
ls ~/.config/gcloud/application_default_credentials.json   # létezzen
```

Ha nem, a teljes lépéssor:
```bash
brew install --cask google-cloud-sdk        # macOS, Homebrew
gcloud auth login                           # böngészős bejelentkezés
gcloud projects create <egyedi-projekt-id> --name="TDK Investment Sim"
gcloud config set project <egyedi-projekt-id>
gcloud services enable bigquery.googleapis.com
gcloud auth application-default login       # ez adja a Python-kliens hitelesítését
```

A `<egyedi-projekt-id>`-t írd be a `.env`-be (`GCP_PROJECT_ID=...`, ld. 2.1).

**Fontos:** az `auth login` és az `application-default login` **böngészős**
lépések – ha a `!`-lal futtatott gcloud parancs "problem with web
authentication" hibát ad, vagy kódot kérne visszamásolni, azt itt (a
tool-alapú munkamenetben) nem lehet interaktívan megadni. A megbízható
módszer: a sima (flag nélküli) `gcloud auth application-default login`
parancs, amely automatikusan visszaadja a vezérlést, ha a böngészőben
**minden** felkínált engedélyt (a "Google Cloud adatok elérése"-t is)
jóváhagytad.

### 1.3. LLM-végpont (Ollama vagy felhős)

**Lokális teszthez (Ollama):**
```bash
brew install ollama      # ha még nincs
ollama serve             # háttérben fusson
```
A `test` profilhoz egy dedikált, determinisztikus modell kell (a
llm/Modelfile-lal rögzített `temperature=0`, `seed=42`, `num_ctx=8192`):
```bash
ollama create llama3-8b-sim -f llm/Modelfile
```
Ellenőrzés: `curl http://localhost:11434/api/tags` – szerepeljen benne
`llama3-8b-sim`.

**Felhős futáshoz (pl. Groq):** nincs telepítendő, csak a `.env`
`LLM_PROFILE=simulation` + a hozzá tartozó `LLM_BASE_URL`/`LLM_MODEL`/
`LLM_API_KEY` kell (ld. 2.1).

---

## 2. Konfiguráció

### 2.1. `.env`

```dotenv
LLM_PROFILE=test                          # "test" (lokális) vagy "simulation" (felhős)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3-8b-sim
GCP_PROJECT_ID=<a saját GCP projekt-ID-d>
GROQ_API_KEY=...                          # csak ha LLM_PROFILE=simulation és Groq-ot használsz
```

`test` → `simulation` váltás **csak** ennek a fájlnak a felülírását
igényli, a kód nem változik.

### 2.2. `config.py` – a szimuláció paraméterei

A leggyakrabban módosítandó értékek a fájl elején:

| Paraméter | Jelentése | Jelenlegi érték |
|---|---|---|
| `DEV_MODE` | `True`: az LLM-hívások mockoltak (gyors, ingyenes). `False`: valódi hívások. **A hírbeszerzésre ez nem vonatkozik.** | `False` |
| `SIMULATION_START_DATE` / `SIMULATION_END_DATE` | A visszatesztelt időszak | `2024-05-01` – a mai nap |
| `ETF_TICKER` | A szimulált eszköz (yfinance ticker) | `VWCE.DE` |
| `DECISION_FREQUENCY_DAYS` | Egy döntési ciklus hossza napokban | `7` (heti) |

**Teszthez ajánlott**: rövidítsd az időszakot 1-2 hétre, és/vagy állítsd
`DEV_MODE = True`-ra, mielőtt egy teljes, több éves, valódi LLM-hívásokkal
futó szimulációt indítanál.

### 2.3. `config.yaml` – a hírbeszerzés paraméterei

Külön fájl, mert más függőségeket igényel (ld. `FEJLESZTESI_NAPLO.md` 5.5.
pontja). A leggyakrabban módosítandók:

| Paraméter | Jelentése |
|---|---|
| `candidates_per_week` | Hány jelöltet kérjünk le hetente (alapértelmezés: 30) |
| `articles_per_week` | Hány cikk letöltését próbáljuk meg elérni hetente (10) |
| `econ_theme_prefixes` / `market_theme_prefixes` | A gazdasági / piaci téma-szűrés (ld. napló 7. fázisa) |
| `max_bytes_per_query` | Költségvédelmi limit lekérdezésenként (5 GB) |
| `tokenizer_path` | Ha van helyi `tokenizer.json`, ide írd az elérési útját |

---

## 3. Ellenőrzés indítás előtt

```bash
# LLM-végpont él-e, és egy valódi hívás visszaad-e érvényes választ:
python scripts/check_llm.py

# BigQuery-hozzáférés él-e (gyors, ingyenes dry run):
python -c "
from dotenv import load_dotenv; load_dotenv()
import os
from google.cloud import bigquery
client = bigquery.Client(project=os.getenv('GCP_PROJECT_ID'))
print(list(client.query('SELECT 1 AS ok').result()))
"
```
Mindkettőnek hiba nélkül, érvényes választ kell adnia. Ha nem, ld. a
6. pont (Hibaelhárítás) táblázatát.

---

## 4. Hírbeszerzés (`scripts/prepare_news.py`)

**Mindig ezzel kezdd**, ha a szimulációs időszak (2.2. pont) bármely hete
nincs még lekérve (`data/news/articles/<ISO-hét>.jsonl` nem létezik).

### 4.1. Első próba: egyetlen hét

```bash
python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12
```
Ez kiírja a becsült BigQuery-költséget, megerősítést kér, majd letölti a
héthez tartozó cikkeket. Ellenőrizd az összefoglalót a végén (hány cikk
sikerült, wayback/live arány, hibatípusok).

### 4.2. A teljes szimulációs időszak

Igazítsd a `config.py` `SIMULATION_START_DATE`/`SIMULATION_END_DATE`-jéhez:
```bash
python scripts/prepare_news.py --start 2024-05-01 --end "$(date +%Y-%m-%d)"
```

Ez **több órát is igénybe vehet** (kb. 100+ hét × letöltési szünetek). A
script:
- **folytatható**: Ctrl+C után `--force` nélkül újraindítva a már
  meglévő heteket/cikkeket kihagyja;
- **hetente azonnal ment**, így egy megszakítás nem veszíti el a korábbi
  munkát;
- a `--yes` kapcsolóval a költség-megerősítés átugorható (pl. ha egy
  scriptből/cronból futtatod).

Ha egy adott hét lekérdezése túllépné a `max_bytes_per_query` limitet
(ld. 2.3), a script HIBÁVAL leáll ANÉLKÜL, hogy a valós (fizető)
lekérdezés elindulna – ilyenkor emeld fel a limitet a `config.yaml`-ban,
vagy szűkítsd a `--start`/`--end` tartományt.

---

## 5. A szimuláció futtatása

```bash
python main.py
```

Mit látsz futás közben: három élő `tqdm` folyamatjelzőt, egyet
profilonként (`[1/3] Baseline (Passzív DCA)`, `[2/3] Szabályalapú
időzítés`, `[3/3] LLM-vezérelt időzítés`), az utolsóban a feldolgozott hét
dátumával és az eddigi/összes LLM-hívás számával (`hét=2024-05-06,
LLM hívások=4/240`).

**Ha `MissingNewsCacheError`-ral leáll** (tiszta hibaüzenettel, nem
tracebackkel): a hibaüzenet pontosan megmondja, melyik hétre és milyen
paranccsal kell lefuttatni a 4. pontot.

**Várható időtartam**: a Baseline és a Szabályalapú profil pillanatok alatt
lefut (nincs LLM-hívás). Az LLM-profil ciklusonként 2 hívást tesz
(Elemző + Döntéshozó); lokális Ollama-modellel ez néhány másodperc/hét,
tehát egy 100+ hetes teljes futás **10-30 percet** is igénybe vehet,
modelltől és géptől függően.

---

## 6. Kimenetek

Mind a projekt gyökerében jelennek meg, mind git-ignorolt (minden futásnál
újragenerálódnak):

| Fájl | Tartalma |
|---|---|
| `Baseline_Passzív_DCA_results.csv`, `Szabályalapú_időzítés_mozgóátlag_results.csv`, `LLM_vezérelt_időzítés_results.csv` | Heti kvantitatív adatok profilonként |
| `Osszehasonlito_tablazat.csv` | A három profil végső metrikái egy táblában |
| `Portfolioertek_alakulasa.png` | Portfólióérték-grafikon időben, profilonként |
| `Szimulacio_Reszletek.html` | **Nyisd meg böngészőben.** Hetenkénti lenyitható elemek, minden profil bemeneti/kimeneti adatával; az LLM-profilnál a tényleges promptokkal és nyers válaszokkal. Van benne szűrő (dátum/szöveg szerint) és "összes kibontása/összecsukása" gomb. |
| `run_config_log.json` | A futás teljes konfigurációja – reprodukálhatósághoz |

---

## 7. Tesztek

```bash
python -m pytest tests/ -v
```

A `tests/test_integration_single_week.py` valós BigQuery-hitelesítést
igényel; ha a `GCP_PROJECT_ID` be van állítva (ld. 1.2/2.1), lefut és
valós adatot tölt le, egyébként automatikusan kihagyódik.

---

## 8. Hibaelhárítás

| Tünet | Valószínű ok | Megoldás |
|---|---|---|
| `MissingNewsCacheError` a `main.py` futásakor | Az adott hét nincs lekérve | Futtasd a 4. pontot a hibaüzenetben megadott dátumokra |
| `RuntimeError: A GCP_PROJECT_ID környezeti változó nincs beállítva` | `.env` hiányos | Írd be a `GCP_PROJECT_ID`-t (ld. 2.1) |
| `google.auth.exceptions.DefaultCredentialsError` | Nincs ADC beállítva | `gcloud auth application-default login` (ld. 1.2) |
| `QueryTooExpensiveError` | Egy heti lekérdezés becsült mérete meghaladja a `max_bytes_per_query`-t | Emeld a limitet a `config.yaml`-ban, vagy csökkentsd a `candidates_per_week`-et |
| `[HIBA] A szerver nem érhető el` (`check_llm.py`) | Ollama nem fut, vagy rossz `LLM_BASE_URL` | `ollama serve`, és ellenőrizd a `.env`-et |
| `Nincs API-kulcs a(z) '...' modellprofilhoz` | Felhős profil, hiányzó `LLM_API_KEY` | Töltsd ki a `.env`-ben |
| A hét letöltése "HIÁNYOS"-nak jelölve a `prepare_news.py` összefoglalójában | A jelöltlista kimerült, mielőtt `articles_per_week` sikeres letöltés lenne | Normális jelenség (kevés releváns/elérhető cikk azon a héten); a meglévőkkel folytatódik a szimuláció |
| Nagyon sok geopolitikai (nem gazdasági) jelölt | Ismert korlát, ld. `FEJLESZTESI_NAPLO.md` 7. fázisa | Finomíthatod a `config.yaml` `econ_theme_prefixes`/`market_theme_prefixes` listáját |

---

## 9. Gyors "cheat sheet"

```bash
# --- Egyszeri telepítés ---
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

# --- Ellenőrzés ---
python scripts/check_llm.py

# --- Hírbeszerzés (egy hét, teszt) ---
python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12

# --- Hírbeszerzés (teljes időszak) ---
python scripts/prepare_news.py --start 2024-05-01 --end "$(date +%Y-%m-%d)"

# --- Szimuláció ---
python main.py

# --- Tesztek ---
python -m pytest tests/ -v
```
