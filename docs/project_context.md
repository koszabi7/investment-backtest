Projekt Inicializálási Dokumentum (TDK Investment Simulation)

Ez a dokumentum a JELENLEGI állapotot írja le. Ha az érdekel, hogyan és miért
alakult ki ez az állapot (a döntések indoklása, időrendben a kezdetektől),
ld. [`FEJLESZTESI_NAPLO.md`](FEJLESZTESI_NAPLO.md); ha azt, hogyan futtasd
le a projektet, ld. [`FUTTATASI_UTMUTATO.md`](FUTTATASI_UTMUTATO.md).

1. A Projekt Célja és Üzleti Logikája

A projekt egy viselkedési pénzügyeket (behavioral finance) és nagynyelvű modelleket (LLM) ötvöző történelmi visszatesztelő (backtest) szimuláció. A kutatás és a szimuláció KIZÁRÓLAG a piaci időzítésre (market timing) fókuszál: a cél annak bizonyítása egy TDK (Tudományos Diákköri) kutatás keretében, hogy egy kontextustudatos LLM asszisztens képes-e dinamikus időzítéssel és pszichológiai "nudging" (viselkedési befolyásolás) segítségével javítani egy egyetlen ETF-be történő, rendszeres (DCA) befektetés kockázattal korrigált hozamát (Sharpe/Sortino-mutató, Max Drawdown, Calmar-mutató).

Az eszközválasztás (asset selection) és a több eszköz közötti allokáció NEM része a projektnek. A szimuláció egyetlen ETF-fel dolgozik; az LLM (és a kontroll szabályalapú stratégia) egyetlen döntése, hogy a rendelkezésre álló összegből mennyit fektet be MOST, és mennyit tart készpénzben (dry powder) egy későbbi, kedvezőbbnek ítélt pillanatra.

⚬ Szimulációs időtáv: a választott modell kiadása utáni első döntési ciklustól a jelenig (a Llama-3-70B-hez alapértelmezésben 2024-05-01 – jelen), tartalmazza a 2024–2025-ös piaci volatilitást.
⚬ Időbeli lépésköz: heti szintű iteráció (Time Loop); a frekvencia konfigurálható.
⚬ Adatok: valós történelmi árfolyamok (yfinance, egyetlen ETF) és a GDELT 2.0 publikus BigQuery-adatbázisából, tisztán volumenalapon szűrt, Wayback Machine-pillanatképből (vagy élő oldalról) letöltött, teljes szövegű pénzügyi/gazdasági hírek – egy külön, előre lefuttatandó adat-előkészítő lépés eredménye (ld. 6. pont).
⚬ AI szerepe: az LLM nem "tőzsdeguru" és nem eszközallokátor. Két elszeparált ügynökből áll (ld. 6. pont): az Elemző a heti híreket értékeli, a Döntéshozó a diszkrecionális befektetési keret időzítéséről dönt, és megindokolja a döntését a felhasználó megnyugtatása/edukálása érdekében. A jövőbelátási torzítás (look-ahead bias) elkerülése végett egyetlen, rögzített, nyílt súlyú, a szimulációs időtáv elején már kiadott Llama-3-modellt használunk (nincs modellváltás a szimuláció közben).

2. Modellek és a modellválasztás indoklása

A korábbi OpenAI-alapú modellszekvencia (gpt-4-0613 → gpt-4-1106-preview → gpt-4o → gpt-4.1) megszűnt, és elavultként ELTÁVOLÍTVA (nem csak megjelölve). A teljes szimuláció egyetlen, rögzített, nyílt súlyú Llama-3-modellel fut, két előre definiált profillal:

⚬ Tesztelés/fejlesztés ("test" profil): `Meta-Llama-3-8B-Instruct`, lokálisan futtatva Ollamával, egy dedikált `llama3-8b-sim` modellként (ld. a repo gyökerében a `llm/Modelfile`-t: `num_ctx 8192`, `temperature 0`, `seed 42` – a determinizmus szerver oldalon is rögzítve van).
⚬ Végleges szimuláció ("simulation" profil): `Meta-Llama-3-70B-Instruct`, felhőben hosztolva (pl. Groq `llama3-70b-8192` végpontján, OpenAI-kompatibilis API-n keresztül).

Indoklás: a nagy nyílt súlyú Llama-modellek közül a Llama 3 70B-nek a legkorábbi a kiadása (2024.04.18.), a tudásbázisa 2023 decemberében zárul. Így ez adja a leghosszabb, jövőbelátási torzítástól mentes szimulációs ablakot. A Llama 3.1/3.3 70B-nek ugyanez a tudásbázis-lezárása, de később adták ki őket, ezért azoknál később kellene kezdeni a szimulációt. A tesztmodell ugyanabból a modellcsaládból származik (azonos tokenizáló, chat-sablon és promptformátum), így a promptok módosítás nélkül átvihetők a végleges futásra.

Korlát: a kontextusablak 8192 token (ez a helyi `llama3-8b-sim` llm/Modelfile-jának `num_ctx`-e, és egyben a Groq `llama3-70b-8192` végpont tényleges limitje is). A Döntéshozó promptját a `PRIOR_DECISIONS_CONTEXT_N` paraméter korlátozza, a rendszer minden híváskor durva, karakterszám-alapú token-becsléssel figyelmeztet, ha a promptméret közelíti a limitet (`llm_client._check_context_budget`). Az Elemző promptjába kerülő hírek mérete NEM heurisztikus: a `news/budget.py` a modell aktív `num_ctx`-éből, a system/user prompt tényleges tokenszámából és a kimeneti/biztonsági keretből minden híváskor dinamikusan számolja ki a hírekre jutó pontos tokenkeretet (ld. 6. pont), és a tényleges (a szolgáltató által mért) prompttokeneket is naplózza/ellenőrzi.

A modell neve, az endpoint (`base_url`) és az API-kulcs NEM profilonként elnevezett, hanem közös, generikus környezeti változókból jön (`.env`): `LLM_PROFILE` (`test` vagy `simulation`), `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`. Ha egy változó nincs beállítva, az `LLM_PROFILE` névhez tartozó alapértelmezés érvényesül (`config._DEFAULT_LLM_SETTINGS`) – a lokális Ollamához `http://localhost:11434/v1` / `ollama` / `llama3-8b-sim`. A `simulation` profilra váltás csak a `.env` `LLM_PROFILE=simulation` + a Groq `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY` átírását igényli, ugyanazt a klienskódot használva. Az `openai` kliens `base_url` paraméterrel kerül használatra, hogy tetszőleges OpenAI-kompatibilis végpont (lokális vagy felhős) beköthető legyen.

A generálás a lehető legdeterminisztikusabb: `temperature = 0.0` (konfigurálható) és fix `seed = 42` (ha a szolgáltató támogatja; a lokális modellnél a llm/Modelfile ezt szerver oldalon is rögzíti). A strukturált kimenetet az OpenAI SDK `beta.chat.completions.parse` hívása kényszeríti ki: a `response_format` maga a Pydantic-séma (`AnalystAssessment` / `TimingDecision`), a válasz `.parsed` mezője már validált objektum, kézi JSON-dekódolás nélkül. Hibás/hiányos válasz esetén a hívás `LLM_MAX_RETRIES` alkalommal megismétlődik, minden hiba naplózásra kerül, végső hiba esetén biztonságos, passzív alapértelmezésre esünk vissza. A `scripts/check_llm.py` smoke teszt ellenőrzi a szerver elérhetőségét (`llm_client.ping_server`) és egy valódi mintahívásra érvényes `AnalystAssessment`-et vár.

3. Vizsgált időszak

A szimuláció kezdete a választott modell kiadása utáni első döntési ciklus (a Llama-3-70B-hez alapértelmezésben `2024-05-01`), a vége a jelen (`date.today()`); mindkettő konfigurálható (`config.SIMULATION_START_DATE`, `config.SIMULATION_END_DATE`). A kezdés azért a kiadáshoz és nem csak a tudásbázis-lezáráshoz igazodik, mert a finomhangolás és az RLHF a kiadásig tartott, így az addigi időszak információi bekerülhettek a modellbe.

A kezdő dátum validációja (`config.validate_simulation_window`): ha a konfigurált kezdés korábbi, mint a modellprofilban megadott kiadási dátum, a program figyelmeztetést ad (nem hibát dob, mert szándékos érzékenységvizsgálat is elképzelhető).

A korábbi fix "2021 szeptember" / "2023 január" / "2023 július" kezdések megszűntek.

4. Döntési frekvencia és kényszerfeltételek

A havi döntési ciklus helyett heti ciklus van (`config.DECISION_FREQUENCY_DAYS`, alapértelmezés: 7 nap); a heti befektetési keret (`heti_befizetes`) váltja a havi keretet.

⚬ Készpénzlimit: NINCS beégetett maximum. A korábbi "a tőke legfeljebb 20%-a lehet készpénz" szabály megszűnt, mert az első ciklusokban kényszervásárlást okozott akkor is, ha a stratégia kedvezőtlennek ítélte a piacot. A limit opcionális paraméter (`megengedett_max_keszpenz_arany`, alapértelmezés: `None` = nincs limit).
⚬ A halasztás maximális hossza (hány egymást követő ciklusig tartható vissza a diszkrecionális összeg) opcionális, konfigurálható paraméter (`halasztas_engedelyezve_ciklus`, alapértelmezés: 12 hét, `None`-nal kikapcsolható).
⚬ Eladás: alapértelmezésben nem engedélyezett (`eladas_engedelyezve = False`); a stratégia csak a vásárlás időzítéséről dönt. Kapcsolható paraméter; ha `False`, a rendszer a döntéshozó esetleges eladási javaslatát is nullázza (biztonsági korlát).
⚬ Az "előző 5 hónap döntése" helyett az előző N ciklus döntése és indoklása kerül a Döntéshozó promptjába (`config.PRIOR_DECISIONS_CONTEXT_N`, alapértelmezés: 5).
⚬ A tranzakciós költség paraméter (`config.DEFAULT_TRANSACTION_FEE_PCT`, alapértelmezés: 0.1%), és minden vásárlásnál/eladásnál levonásra kerül.

5. Eszközuniverzum és adatok

Egyetlen ETF, konfigurálható tickerrel (`config.ETF_TICKER`, alapértelmezés: Vanguard FTSE All-World, `VWCE.DE`), amely egyszerre a benchmark és az egyetlen kereskedett eszköz. Kikerült: az egyedi részvények, a "növekedési részvény" fogalom, a "top 50 ETF" lista és minden több eszközös árfolyam-letöltés/allokáció.

Az árfolyamadatok (yfinance) csak erre az egy ETF-re vonatkoznak, heti bontásban (`data_manager.get_historical_prices(..., interval="1wk")`). A Döntéshozó a legutóbbi heti záróárakat és a visszatekintő csúcshoz viszonyított eltérést kapja meg; a visszatekintési ablak paraméter (`config.PRICE_LOOKBACK_CYCLES`).

Ismert korlát: a yfinance a heti gyertyát a hét első napjához (jellemzően hétfő) időzíti, miközben a záróár a hét utolsó kereskedési napjáé – ez egy kisebb, a korábbi (havi) verzióból megmaradt dátum/ár-illesztési pontatlanság, amit érdemes figyelembe venni az eredmények értelmezésekor.

6. Hírbeszerzés: GDELT BigQuery + Wayback Machine, offline cache

A korábbi GDELT DOC 2.0 API-ra épülő megoldás megszűnt: rate limitelt (HTTP 429) és csak az utolsó kb. 3 hónapot fedte le megbízhatóan, ezért nem alkalmas egy több éves visszateszthez. A helyette lépő megoldás alapelve: **a hírbeszerzés egy külön, előre lefuttatandó adat-előkészítő lépés** (`scripts/prepare_news.py`), amely feltölti a lokális `data/news/` cache-t; **a szimuláció futása közben SEMMILYEN külső hírforrást nem hív**, csak ebből a cache-ből olvas (`news/store.py`). Ha egy hét hiányzik a cache-ből, a szimuláció egyértelmű hibaüzenettel áll le, megmondva, melyik hétre és milyen paranccsal kell lefuttatni az előkészítést – nem esik vissza csendben "nincs hír" eredményre.

A hét definíciója: a döntési időpont előtti `news.window_days` nap (alapértelmezés: 7), UTC-ben (`config.yaml`).

**1. Jelöltkiválasztás (`news/bigquery.py`)**: a GDELT 2.0 publikus BigQuery-adatbázisából (`gdelt-bq.gdeltv2`, a particionált táblákból: `gkg_partitioned`, `eventmentions_partitioned`, `events_partitioned`), Application Default Credentials-szel (`google-cloud-bigquery`). A szűrés:
   - csak angol nyelvű, a GKG `V2Themes` mezőjében gazdasági/pénzügyi témájú (`news.econ_theme_prefixes`, alapértelmezés: `ECON_*`) dokumentumok;
   - volumen: eseményenkénti (`GLOBALEVENTID`) említésszám a héten belül, az `eventmentions_partitioned` táblából (`news.volume_metric = "mentions_table"`), vagy konfigurálható alternatívaként az Events tábla `NumArticles`/`NumMentions` mezője;
   - rangsor volumen szerint csökkenő sorrendben, URL és normalizált cím szerint dedupolva, domain-tiltólistával (`news.domain_blocklist`) szűrve;
   - hetente `news.candidates_per_week` (alapértelmezés: 30) jelölt kerül mentésre (`data/news/candidates/<ISO-hét>.parquet`).
   - **Költségkontroll**: minden lekérdezés előtt dry run fut, a becsült beolvasott adatmennyiséget naplózza; ha meghaladja a `news.max_bytes_per_query` limitet, a lekérdezés hibával leáll a valós (fizető) futás előtt. Az előkészítő script a teljes időszakra becsült összes adatmennyiséget is kiírja, és megerősítést kér (`--yes`-szel átugorható).

**2. Szövegletöltés (`news/download.py`)**: a jelöltek rangsor szerinti sorrendjében, amíg `news.articles_per_week` (alapértelmezés: 10) sikeres cikk meg nem lesz. Forrás sorrendje (`news.text_source_order`, alapértelmezés):
   1. **Wayback Machine-pillanatkép** (CDX Server API, `to=<döntési nap>` paraméterrel): a döntési időpontnál NEM későbbi, ahhoz legközelebbi mentés. **Ez a look-ahead bias elleni védelem kulcseleme**: a cikk pontosan az akkori (a döntés pillanatában valóban elérhető) változatában kerül a promptba, nem egy utólag módosított/frissített, esetleg a jövőbeli kimenetet már ismerő verzióban.
   2. **Élő oldal**, ha nincs megfelelő pillanatkép (a cache jelöli a forrást: `text_source: "wayback" | "live"`).
   - Szövegkinyerés: `trafilatura`; sikertelen, ha a szöveg rövidebb `news.min_article_words`-nél, vagy fizetős fal/cookie-oldal/hibaoldal jeleit mutatja.
   - Megbízhatóság: alacsony párhuzamosság (`news.max_concurrency`), szolgáltatónkénti minimális szünet (`news.wayback_min_interval_s`, `news.domain_min_interval_s`), 429/5xx esetén exponenciális backoff (`Retry-After` figyelembevételével, `news.max_retries`).
   - Folytathatóság: minden cikk letöltés után azonnal JSONL-be kerül (`data/news/articles/<ISO-hét>.jsonl`); újraindításkor a már letöltött/véglegesen sikertelen URL-ek kihagyódnak. Ha egy héten a jelöltlista kimerül a cél elérése előtt, a hét a meglévő cikkekkel mentődik, figyelmeztetéssel (a script összefoglalója is jelöli).

**3. Tokenkeret és csonkítás (`news/budget.py`)**, az Elemző promptjához: a hírekre jutó keretet minden híváskor dinamikusan számoljuk: `news_budget = num_ctx − system_prompt_tokens − user_prompt_tokens_without_news − reserved_output_tokens − safety_margin`. A keret cikkenkénti egyenletes felosztás (a fejléc-tokenek levonása után) + egy zárt alakú "water-filling" (vízszint-feltöltési) lépés: a rövidebb cikkek fel nem használt kerete a még csonkítást igénylő cikkek között egyenletesen újraosztódik, úgy hogy egyik cikk sem kap többet, mint a saját teljes hossza. A csonkítás szóhatáron történik, a legtöbb olyan szóval, amely még belefér a keretbe, a végén `" […]"` jelöléssel. A tokenszámlálás elsődlegesen a modell saját (Llama-3) tokenizálójával történik (`tokenizers` csomag, helyi `tokenizer.json`-ból); ha ez nem érhető el, szóalapú heurisztikus becslésre esik vissza (`news.fallback_tokens_per_word`), duplázott biztonsági ráhagyással (`news.fallback_safety_margin_multiplier`). Minden hívás naplózza a `news_budget`-et, cikkenként a kiosztott token-/szószámot, és a tényleges (a szolgáltató által mért) `usage.prompt_tokens`-t; ha ez utóbbi meghaladja a `num_ctx − reserved_output_tokens` értéket, a hívás hibának minősül.

A konfiguráció külön fájlban él (`config.yaml`, `news` szekció, ld. `news/config.py`), mert a hírbeszerzés más függőségeket igényel (google-cloud-bigquery, trafilatura, tokenizers), mint a szimuláció fő futása.

**Témaszűrés finomítása gazdasági/részvénypiaci fókuszra, és egy ismert korlát.** Valós BigQuery-hitelesítéssel végzett tesztek alapján az `econ_theme_prefixes` a puszta `"ECON_"` előtag helyett konkrét GDELT GKG témakódokra szűkült (`ECON_STOCKMARKET`, `ECON_EARNINGSREPORT`, `ECON_INTEREST_RATES` stb.) – a széles előtag ugyanis olyan geopolitikai híreket is beengedett, amelyek csak mellékesen kaptak gazdasági címkét. Egy `market_theme_prefixes` lista (`ECON_STOCKMARKET`, `ECON_EARNINGSREPORT`, `ECON_IPO`) rangsorolási elsőbbséget ad a kifejezetten részvénypiaci témáknak (`ORDER BY is_market DESC, volume DESC`), a `NewsCandidate.is_market_related` mezőn keresztül nyomon követhetően. Egy `max_document_theme_count` küszöb (alapértelmezés: 90) kizárja azokat a "mindenre kiterjedő" dokumentumokat (pl. napi geopolitikai helyzetjelentéseket, akár 1000+ GKG-témával), amelyek a témáik között véletlenszerűen egy gazdasági témát is tartalmazhatnak anélkül, hogy arról szólnának – ezt élő mintán igazoltuk (fókuszált piaci hírek jellemzően 2-90 témával rendelkeznek, a kiugró "kitchen sink" dokumentumok 1000+-szal).

ISMERT KORLÁT: a GDELT GKG témacímkézése kulcsszó/szótár-alapú, nem NLP-alapú tartalomértelmezés, ezért egyetlen téma-kód (pl. `ECON_STOCKMARKET`) önmagában is zajos jelzés lehet – élő mintán egyetlen hétre 100 000+ dokumentum kapott ilyen címkét, feltehetően a "market"/"stock" szavak nem pénzügyi értelemben (pl. "labor market", "housing market") való előfordulása miatt is. A mennyiségi (mention-volume) rangsorolás emellett szisztematikusan a legszélesebben szindikált (sok forrásban újraközölt) híreket emeli ki, amelyek gyakran nagy geopolitikai események, nem niche pénzügyi újságírás – ez a téma-alapú szűréstől függetlenül fennáll. Egy erősebb (de a "kézi szűrés nélküli, tisztán volumenalapú" elvtől eltérő) alternatíva egy megbízható pénzügyi hírforrás-lista (domain-allowlist) bevezetése lenne a témacímke-szűrés helyett/mellett; ez jelenleg NINCS implementálva, mert megváltoztatná az eredeti "objektív, kézi szűrés nélküli" kiválasztási elvet – bevezetése előtt egyeztetést igényel.

A `candidates_per_week` cél elérése érdekében a SQL-lekérdezés a dedup ELŐTT `candidates_per_week × candidate_overfetch_multiplier` (alapértelmezés: 15×) sort kér le, mert a legmagasabb volumenű dokumentumok jellemzően épp a legszélesebben szindikált, (közel) azonos című hírek, amelyek a cím/URL szerinti dedup után kevés egyedi történetre esnek össze (élő teszten igazolva: 30 SQL-sor dedup után csak 3 egyedi jelöltre esett össze; 450 sorral 30 egyedi jelölt jött ki).

7. Döntéshozatal: többügynökös architektúra

Az egylépéses "egy LLM értékel és dönt" folyamatot két, egymástól elszeparált hívás váltja fel (`llm/client.py`):

1. Elemző ügynök (`get_analyst_assessment`): csak a heti híreket kapja meg, és strukturált értékelést ad róluk (`schemas.AnalystAssessment`: piaci hangulat -1.0..+1.0 skálán, kockázati szint low/medium/high, rövid indoklás). Portfólióadatot, árfolyamot és korábbi döntést NEM lát.
2. Döntéshozó ügynök (`get_timing_decision`): az Elemző értékelését, az ETF ármozgását, a portfólió állapotát, a felhalmozott készpénzt, az e heti diszkrecionális keretet és a korábbi döntéseket kapja meg, a hírek szövegét NEM. Kimenete szigorú JSON (`schemas.TimingDecision`): a diszkrecionális összegből befektetendő arány (`invest_ratio`), a visszatartott arány (`cash_ratio`), egy opcionális eladási arány (`divest_ratio`, csak eladás-engedélyezett profilnál), a döntés indoklása (`reasoning`) és a felhasználónak szóló viselkedési magyarázat (`user_message`).

Mindkét ügynök ugyanazt a rögzített modellt használja (a config aktív modellprofilja), de külön kontextusban, külön Pydantic sémával validálva. A system promptokból (`llm/prompts.py`) törölve az eszközválasztásra, a "növekedési részvényekre", az "S&P 500 top 50"-re és a "80% ETF / 20% részvény" stratégiára vonatkozó részek; a hónapok helyett hetek szerepelnek.

8. Terminológia: a heti keret felosztása

A korábbi "core-satellite" kifejezés itt NEM eszközosztályokat jelent (ETF vs. részvény), hanem azt, hogy a heti befektetési keret melyik részéről dönthet a stratégia:

⚬ Nem diszkrecionális (mechanikus DCA-) komponens: a heti keret rögzített hányada, amely minden ciklusban automatikusan befektetésre kerül. A stratégia (szabályalapú vagy LLM) ehhez nem nyúlhat.
⚬ Diszkrecionális (taktikai) komponens: a heti keret fennmaradó hányada és az ebből felhalmozott készpénz. Csak erről dönthet a stratégia: befekteti most, vagy visszatartja.

A diszkrecionális hányad paraméter 0 és 100% között (`profiles.InvestmentProfile.diszkrecionalis_arany`; `config.DEFAULT_DISCRETIONARY_RATIO`, alapértelmezés: 50%). 0% = tiszta DCA, 100% = a teljes keret diszkrecionális. A nem diszkrecionális/diszkrecionális felosztást, a felhalmozott készpénzt és a kényszerfeltételeket a `timing.CycleAllocator` osztály kezeli, egységesen a szabályalapú és az LLM-profilra.

9. Szimulációs profilok (`simulation/profiles.py`)

⚬ Baseline – passzív DCA: minden ciklusban a teljes heti keret befektetésre kerül az ETF-be (`strategy_type="passive"`, `diszkrecionalis_arany=0.0`). Változatlan koncepció.
⚬ Szabályalapú időzítési stratégia (a korábbi "Kísérlet 1" helyett): tisztán matematikai, előre rögzített szabállyal működő időzítés, LLM nélkül (`strategy_type="rule_based"`, `timing.MovingAverageStrategy`). Ez a gyakorlatban elterjedt mechanikus időzítési módszereket képviseli, és az LLM-profil közvetlen kontrollcsoportja: ha az ETF árfolyama a mozgóátlaga alatt vagy azon van, a diszkrecionális komponens és a felhalmozott készpénz befektetésre kerül; ha felette van, visszatartásra kerül. A mozgóátlag ablakhossza paraméter (`config.MOVING_AVERAGE_WINDOW_CYCLES`); a szabály moduláris (`timing.TimingStrategy` Protocol), később bonyolultabb matematikai modellre cserélhető. Ugyanazt a diszkrecionális/nem diszkrecionális felosztást és kényszerfeltételeket használja, mint az LLM-profil, így a két stratégia közvetlenül összehasonlítható.
⚬ LLM-vezérelt időzítési stratégia (a korábbi "Kísérlet 2" és "Kísérlet 3" összevonva): egyetlen, paraméterezhető profil (`strategy_type="llm"`). A nem diszkrecionális komponens minden ciklusban automatikusan befektetésre kerül, a diszkrecionális komponens időzítéséről a 7. pontban leírt kétügynökös LLM-rendszer dönt. A diszkrecionális hányad konfigurációból állítható; az eredeti "Kísérlet 2" (alacsony/nulla diszkrecionális hányad) és "Kísérlet 3" (magas diszkrecionális hányad) ennek különböző beállításaiként reprodukálható.

A korábbi Kísérlet 1–3 definíciói és promptjai (80/20 ETF/részvény arány, "teljes szabadság" eszközallokáció) törölve.

10. Kiértékelés (`simulation/portfolio_math.py`)

Benchmark: a baseline passzív DCA (100% ETF). Mutatók minden profilra:

⚬ A szimuláció végén elért portfólióérték, a befizetett összeg és a nettó nyereség (`total_return_pct`).
⚬ Évesített hozam: pénzáramlás-alapú (XIRR-szerű, bisekcióval becsült) évesített ráta (`annualized_return_pct`) a heti befizetések miatt, nem egyszerű (végérték/kezdőérték)-alapú CAGR.
⚬ Sharpe- és Sortino-ráta (`sharpe_ratio`, `sortino_ratio`): a befizetések hatásától megtisztított, ciklusonkénti (heti) időhozamokból, heti annualizálással (`config.CYCLES_PER_YEAR`).
⚬ Maximális visszaesés (Max Drawdown) és Calmar-ráta (`max_drawdown_pct`, `calmar_ratio`).
⚬ Timing Alpha (`timing_alpha_pct`): a profil teljes hozamának többlete a baseline-hoz képest.
⚬ Cash Drag (`cash_drag_pct`): a készpénztartásból eredő becsült hozamveszteség (közelítés: átlagos készpénzarány × baseline évesített hozama).
⚬ A halasztott befektetések becsült sikerességi aránya (`deferral_success_rate_pct`): azon halasztások hányada, amelyeknél a következő ciklus ára alacsonyabb volt, mint a halasztás pillanatában.
⚬ A visszatartott készpénz átlagos és maximális aránya az idő függvényében (`avg_cash_ratio_pct`, `max_cash_ratio_pct`).

A HHI (koncentrációs index) törölve, egyetlen eszköz mellett nincs értelme. A korábbi OpenAI-alapú költségbecslés törölve.

A futás végén egy összehasonlító táblázat (`Osszehasonlito_tablazat.csv`) és egy grafikon (`Portfolioertek_alakulasa.png`, a profilok portfólióértékének időbeli alakulásáról) készül (`reporter.generate_comparison_report`).

11. Reprodukálhatóság

Minden futás naplózza a használt modellt, a profilokat és az összes paramétert egy `run_config_log.json` fájlba (`main._log_run_config`), a reprodukálhatóság érdekében. A hírek gyorsítótárazása (`cache/gdelt/`) biztosítja, hogy egy adott ciklusablak hírei minden újrafuttatásnál azonosak legyenek.

Minden futás emellett egy `Szimulacio_Reszletek.html` fájlt is készít (`reporting/report_records.py` + `reporting/html_report.py`): egy önálló, offline megnyitható riportot, amelyben minden döntési ciklus (hét) egy lenyitható elem, benne mindhárom profil teljes bemeneti és kimeneti adatával, az "llm" stratégiánál pedig az Elemzőnek és a Döntéshozónak ténylegesen elküldött promptokkal és a nyers (validálás előtti) válaszukkal együtt. Ez a CSV-kimenetektől függetlenül készül, mert azok csak a kvantitatív adatokat tartalmazzák.

12. Rendszerarchitektúra és Fájlstruktúra

```
tdk_investment_sim/
├── .env                    # LLM_PROFILE, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, GCP_PROJECT_ID stb.
├── llm/Modelfile               # Ollama llm/Modelfile a lokális "llama3-8b-sim" modellhez
├── config.yaml             # Hírbeszerzési (news) konfiguráció (ld. news/config.py)
├── requirements.txt        # Függőségek (yfinance, pydantic, openai, pandas, matplotlib, requests, …)
├── main.py                 # Fő szimulációs ciklus (heti Time loop, 3 profil)
├── config.py               # DEV_MODE, modellprofilok, minden szimulációs paraméter
├── simulation/profiles.py             # A 3 időzítési stratégia adatstruktúrái
├── simulation/data_manager.py         # ETF árfolyam letöltése (yfinance)
├── news/config.py          # A config.yaml `news` szekciójának Pydantic-modellje
├── news/types.py           # NewsCandidate / NewsArticle / TruncatedArticle adatstruktúrák
├── news/bigquery.py        # Jelöltkiválasztás a GDELT BigQuery-adatbázisból (csak prepare_news.py)
├── news/download.py        # Wayback/élő letöltés + trafilatura + rate limit (csak prepare_news.py)
├── news/budget.py          # Tokenkeret-elosztás és csonkítás az Elemző promptjához
├── news/tokenizer.py       # Llama-3 tokenizáló wrapper (heurisztikus fallback-kel)
├── news/store.py           # A hírcache OLVASÁSA a szimuláció futása közben (nincs hálózat)
├── simulation/portfolio_math.py       # Portfólió-könyvelés és teljesítménymetrikák
├── simulation/timing.py               # Szabályalapú stratégia + nem diszkrecionális/diszkrecionális allokátor
├── llm/client.py           # Kétügynökös (Elemző + Döntéshozó) LLM-hívás, Mock fallback-kal
├── llm/schemas.py              # AnalystAssessment és TimingDecision Pydantic sémák
├── llm/prompts.py              # Elemző és Döntéshozó system/user prompt sablonok
├── reporting/report_records.py       # LLMCallLog / CycleRecord adatstruktúrák a HTML riporthoz
├── reporting/html_report.py          # Heti bontású, promptokat/nyers válaszokat is tartalmazó HTML riport
├── reporting/reporter.py             # Eredményrögzítés, összehasonlító táblázat és grafikon
├── tests/                  # pytest: news_budget, news_store, egyheti BigQuery-integráció
└── scripts/
    ├── prepare_news.py     # Hírbeszerzési előkészítő (BigQuery jelöltkiválasztás + letöltés)
    └── check_llm.py        # Smoke teszt: szerver-elérhetőség + mintahívás validálása
```

13. Fejlesztési Irányelvek

⚬ Mock First: `config.DEV_MODE = True` esetén az `llm/client.py` mindkét ügynöke hálózati hívás nélkül, determinisztikus mock eredményt ad. A hírbeszerzésre ez NEM vonatkozik: a szimuláció DEV_MODE-tól függetlenül sosem hív külső hírforrást, csak a `scripts/prepare_news.py` által előre elkészített lokális cache-t olvassa (`news/store.py`); hiányzó hét esetén egyértelmű hibával áll le.
⚬ Minden számszerű érték (időtartamok, limitek, arányok, darabszámok) konfigurálható paraméter a `config.py`-ban, a `config.yaml`-ban (hírbeszerzés) vagy a `simulation/profiles.py`-ban; a kódba nincs beégetve.
⚬ Fájlonkénti Fókusz: a kódolás során egyszerre csak 1-2 dedikált fájlon dolgozunk, elkerülve a `main.py` monolitikussá válását.

14. Technológiai Stack

⚬ Nyelv: Python 3.10+
⚬ Adatkezelés és elemzés: pandas, numpy, pyarrow
⚬ Pénzügyi API: yfinance
⚬ Hírbeszerzés: google-cloud-bigquery (GDELT 2.0 publikus BigQuery-adatbázis), requests (Wayback Machine CDX API + élő letöltés), trafilatura (szövegkinyerés), tokenizers (Llama-3 tokenizáló)
⚬ Validáció/konfiguráció: pydantic, pyyaml
⚬ AI Interfész: openai (a hivatalos OpenAI SDK, `base_url` átírásával lokális Ollama vagy felhős, OpenAI-kompatibilis Llama-3-végpont, pl. Groq eléréséhez)
⚬ Grafikon: matplotlib
⚬ Folyamatjelző: tqdm
⚬ Tesztek: pytest

---

15. Koncepcióváltozások

| Korábbi megközelítés | Új megközelítés | Megszüntetett torzítás |
|---|---|---|
| Eszközallokáció: 80% ETF / 20% aktív részvény, "teljes szabadság" profil | Egyetlen ETF; a döntés kizárólag az időzítésről szól | Szelekciós torzítás (miért éppen ez az 50 részvény/arány) |
| OpenAI modellszekvencia (gpt-4-0613 → gpt-4o → gpt-4.1), havonta cserélve | Egyetlen, rögzített, nyílt súlyú Llama-3-70B (kiadás: 2024.04.18.) a teljes szimulációra | Look-ahead bias (a modellváltás időzítése és a modellek eltérő tudásbázisa) |
| Szimuláció kezdete: 2021-09 (tudásbázis-lezáráshoz igazítva) | Szimuláció kezdete: a modell KIADÁSA utáni első ciklus (2024-05) | Look-ahead bias (RLHF/finomhangolás a kiadásig tarthatott) |
| Havi döntési ciklus, havi DCA-keret | Heti döntési ciklus, heti DCA-keret (frekvencia paraméter) | – (finomabb felbontás, nem torzítás-specifikus) |
| Kötelező max. 20% készpénzlimit minden ciklusban | Nincs beégetett limit (opcionális paraméter, alapértelmezés: nincs) | Megerősítési torzítás (a limit kényszervásárlást írt elő a stratégia jelzése ellenére) |
| Mock, mindig ugyanazt a mondatot visszaadó "hónapos hír" | GDELT BigQuery-alapú, objektív, volumenalapú jelöltkiválasztás | Szelekciós torzítás (kézi hírszűrés helyett mennyiségi rangsorolás) |
| GDELT DOC 2.0 API futás közben, rate limitelt, csak ~3 hónapot fed le megbízhatóan, csak cím | Előre lefuttatott előkészítő lépés (BigQuery + Wayback/élő + trafilatura), teljes cikkszöveg, offline cache; a szimuláció sosem hív hálózatot, hiányzó hét = egyértelmű hiba | Look-ahead bias (a Wayback-pillanatkép a döntés pillanatában valóban elérhető cikkváltozatot adja, nem egy utólag módosítottat) |
| A hírek nyers, formázatlan tömbje kerül a promptba, kontextusablak-korlát nélkül | Dinamikus, `num_ctx`-ből számolt tokenkeret, "water-filling" szerinti elosztás és szóhatáron csonkítás cikkenként | Megbízhatósági torzítás (a prompt sosem lépi túl a modell kontextusablakát, a hosszú cikkek nem szorítják ki a többit) |
| Egylépéses LLM: hírt lát, portfóliót lát, eszközt választ és időz egyszerre | Kétügynökös architektúra: Elemző (csak hír) + Döntéshozó (csak piaci/portfólió-állapot, hír nélkül) | Megerősítési torzítás (a döntéshozó nem "igazolja vissza" a saját hírinterpretációját explicit piaci adatból) |
| Kísérlet 1/2/3: eltérő ETF/részvény sávok és halasztási keretek | Egyetlen LLM-profil, konfigurálható diszkrecionális aránnyal; a rule-based profil közvetlen kontroll | Túlélési torzítás (a korábbi 3 kísérlet közül a "legjobbat" utólag kiemelni) |
| HHI koncentrációs index és OpenAI-alapú költségbecslés a kiértékelésben | Törölve (egyetlen eszköznél értelmezhetetlen, illetve elavult) | – (mérési relevancia, nem torzítás-specifikus) |
