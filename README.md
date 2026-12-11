# TDK Investment Simulation

Viselkedési pénzügyeket és egy kétügynökös LLM-rendszert ötvöző, heti
ciklusú piaci időzítési (market timing) backtest szimuláció. Három
stratégiát versenyeztet azonos ETF-en, azonos heti befizetéssel: passzív
DCA, szabályalapú (mozgóátlag) időzítés, és LLM-vezérelt időzítés.

A projekt architektúráját, a kutatási fókuszt és a koncepcióváltozásokat a
[`project_context.md`](docs/project_context.md) írja le részletesen; a fejlesztés
történetét és a döntések indoklását (a kezdetektől, időrendben) a
[`FEJLESZTESI_NAPLO.md`](docs/FEJLESZTESI_NAPLO.md). Egy tömör, végigcsinálható
lépéssorért (telepítéstől az első futásig) ld. a
[`FUTTATASI_UTMUTATO.md`](docs/FUTTATASI_UTMUTATO.md)-t.

## 1. Telepítés

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. A szimuláció futtatása

A szimuláció (`main.py`) az LLM-vezérelt profilhoz a heti híreket egy
**előre elkészített, lokális cache-ből** olvassa (ld. 3. pont) – futás
közben SOSEM hív GDELT/BigQuery/Wayback API-t. Ha egy hét hiányzik a
cache-ből, egyértelmű hibaüzenettel áll le, megmondva, melyik hétre kell
lefuttatni az előkészítést.

```bash
python main.py
```

Kimenetek (mind git-ignorolt, minden futásnál újragenerálódnak):
- `<Profil>_results.csv` (profilonként) – heti kvantitatív adatok.
- `Osszehasonlito_tablazat.csv`, `Portfolioertek_alakulasa.png` – profilok közötti összehasonlítás.
- `Szimulacio_Reszletek.html` – heti bontású, lenyitható riport minden bemeneti/kimeneti adattal, az LLM-hívások tényleges promptjaival és nyers válaszaival.
- `run_config_log.json` – a futás teljes konfigurációja, reprodukálhatósághoz.

`config.py`-ban a `DEV_MODE = True` kapcsoló az LLM-hívásokat mockolja
(gyors, ingyenes, hálózat nélküli tesztfutáshoz); a hírbeszerzésre ez **nem**
vonatkozik – a hírcache-nek DEV_MODE-ban is elő kell állnia.

## 3. Hírbeszerzés (előkészítő lépés)

A hírek beszerzése **külön, előre lefuttatandó lépés**
(`scripts/prepare_news.py`), nem a szimuláció része. Két fázisból áll:

1. **Jelöltkiválasztás**: a GDELT 2.0 publikus BigQuery-adatbázisából
   (`gdelt-bq.gdeltv2`), angol nyelvű, gazdasági/pénzügyi témájú
   dokumentumok, volumen (említésszám) szerint rangsorolva.
2. **Szövegletöltés**: a rangsor sorrendjében, elsődlegesen a döntési
   időpontnál nem későbbi Wayback Machine-pillanatképből (ez védi a
   szimulációt a jövőbelátási torzítástól – a cikk pontosan az akkori
   változatában kerül be), másodlagosan élő oldalról; a szöveget
   `trafilatura` nyeri ki.

Az eredmény lokálisan, `data/news/` alatt gyorsítótárazódik
(`candidates/<ISO-hét>.parquet`, `articles/<ISO-hét>.jsonl`).

### 3.1. Google Cloud projekt beállítása

A BigQuery jelöltkiválasztás egy Google Cloud projektet igényel (a GDELT
publikus adatbázisa ingyenes, de a lekérdezés a te projekted kvótáját/BigQuery
sandbox ingyenes keretét használja).

1. **Projekt létrehozása**: [console.cloud.google.com](https://console.cloud.google.com) →
   új projekt (vagy használj egy meglévőt). Nincs szükség számlázási fiók
   csatolására a **BigQuery sandbox** ingyenes kerete alatt (havi 1 TB
   lekérdezés, tárolási korlátokkal) – ez a projekt tipikus, kis
   lekérdezéseihez bőven elég.
2. **BigQuery API engedélyezése** a projektben (Console → "APIs & Services"
   → "Enable APIs" → "BigQuery API").
3. **Application Default Credentials (ADC)** beállítása lokálisan:
   ```bash
   gcloud auth application-default login
   ```
   (Ha nincs telepítve a `gcloud` CLI: [cloud.google.com/sdk/docs/install](https://cloud.google.com/sdk/docs/install).)
4. **A projekt-ID megadása** a `.env` fájlban:
   ```
   GCP_PROJECT_ID=a-te-projekt-azonositod
   ```

### 3.2. Az előkészítő script futtatása

```bash
# Egyetlen hét (gyors teszt/ellenőrzés):
python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12

# A teljes szimulációs időszak (a config.py SIMULATION_START_DATE /
# SIMULATION_END_DATE értékeinek megfelelően):
python scripts/prepare_news.py --start 2024-05-01 --end 2026-09-01

# A becsült BigQuery-költség megerősítésének átugrása (pl. automatizált futáshoz):
python scripts/prepare_news.py --start 2024-05-01 --end 2026-09-01 --yes

# Meglévő cache felülírása/újralekérdezése:
python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12 --force
```

A script a valós (fizető) BigQuery-lekérdezések ELŐTT minden hétre dry
run-t futtat, kiírja a teljes időszakra becsült beolvasott adatmennyiséget,
és megerősítést kér (`--yes`-szel átugorható). Egyetlen hét lekérdezése is
túllépheti a `config.yaml` `news.max_bytes_per_query` limitjét – ilyenkor a
script hibával leáll ANÉLKÜL, hogy a valós (fizető) lekérdezés elindulna.

**Várható időtartam és adatmennyiség**: egy hét feldolgozása a
jelöltkiválasztásból (néhány másodperc–egy-két perc, a BigQuery
terhelésétől függően) és a letöltésből áll (`articles_per_week` = 10
sikeres cikk, `wayback_min_interval_s`/`domain_min_interval_s` szerinti
szüneteléssel – tipikusan 1-3 perc/hét, a jelöltek elérhetőségétől függően).
Egy több éves szimulációs időszak (kb. 100+ hét) előkészítése ezért **több
órát is igénybe vehet**; a script folytatható (Ctrl+C után `--force`
nélkül újraindítva a már letöltötteket kihagyja), és hetente azonnal menti
az eredményt, így biztonságosan megszakítható/folytatható.

### 3.3. Tokenizáló (opcionális, de ajánlott)

A hírek tokenkeret szerinti elosztása (ld. `news/budget.py`) pontosabb, ha
a modell saját (Llama-3) tokenizálóját használja, nem a szóalapú
heurisztikus becslést. Ehhez egy `tokenizer.json` fájl szükséges:

1. Fogadd el a Llama-3 licencfeltételeit a Hugging Face-en
   (`meta-llama/Meta-Llama-3-8B-Instruct` vagy `-70B-Instruct`).
2. Töltsd le a `tokenizer.json` fájlt (pl. `huggingface-cli download
   meta-llama/Meta-Llama-3-8B-Instruct tokenizer.json --local-dir .`).
3. Állítsd be a `config.yaml` `news.tokenizer_path` értékét a fájl elérési
   útjára.

Ha ez nincs beállítva, a rendszer automatikusan szóalapú heurisztikus
becslésre esik vissza (duplázott biztonsági ráhagyással) – a szimuláció
ettől függetlenül működik, csak kevésbé pontosan méri a promptméretet.

## 4. LLM-végpont beállítása

Az aktív LLM-végpontot (lokális Ollama vagy felhős, OpenAI-kompatibilis
szolgáltatás) a `.env` generikus `LLM_*` változói vezérlik:

```
LLM_PROFILE=test            # "test" (lokális) vagy "simulation" (felhős)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3-8b-sim
```

Ellenőrzés a szimuláció futtatása előtt:

```bash
python scripts/check_llm.py
```

## 5. Tesztek

```bash
python -m pytest tests/ -v
```

A `tests/test_integration_single_week.py` valós BigQuery-hitelesítést
igényel; ha a `GCP_PROJECT_ID` nincs beállítva, automatikusan kihagyódik.

## 6. Projektstruktúra

```
main.py              belépési pont (python main.py)
config.py            szimulációs paraméterek;  config.yaml: hírbeszerzés paraméterei
simulation/          portfóliómatek, profilok, időzítési stratégiák, árfolyamadat
llm/                 LLM-kliens, promptok, sémák, Modelfile
news/                hírbeszerzés és -feldolgozás (BigQuery, letöltés, cache, tokenkeret)
reporting/           CSV/grafikon riport, HTML riport, ciklus-rekordok
scripts/             önálló segédscriptek (prepare_news.py, check_llm.py)
tests/               pytest tesztek
docs/                részletes dokumentáció (működés, fejlesztési napló, futtatási útmutató)
data/news/           hírcache (git-ignorált)
runs/                futásonkénti kimenetek: run_<sorszám>_<dátum>/ (git-ignorált)
```
