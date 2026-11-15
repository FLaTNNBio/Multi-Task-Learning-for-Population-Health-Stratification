# Protocollo del confronto finale sul test (passo 11)

Approvato il 14 nov 2026. Commit della preparazione (sezione 5.0): **`11e9ec5`** ("feat: stabilizzazione protocollo di valutazione
e metriche"). Il test si lancia da una copia pulita di questo commit o del commit successivo che aggiunge solo questo hash al
protocollo: il codice è lo stesso, e la versione nei meta del test deve essere senza `-dirty`.
Fino a questo momento nessun file del test è stato letto: `cate/data/cate_full/dataset_test.parquet` esiste (scritto al passo 7)
ma nessuno script l'ha aperto, e nessun oracolo è stato lanciato sugli scenari di test.

Il protocollo fissa **prima** di leggere il test: metodi e configurazioni, la domanda principale, le metriche secondarie, le
regole e i comandi. Tutto ciò che è scritto qui è stato scelto sulla validation (passi 8–10c) e sul train.

---

## 1. Metodi confrontati

Dati comuni a tutti i metodi:

- covariate: insieme **C** (`FEATURE_SETS["anelli"]`, 107 colonne, `cfg.GRF_FEATURE_SET = "anelli"`);
- train: 700 scenari, 546.000 righe (`dataset_train.parquet`); nessun modello si riaddestra per il test;
- test: i 150 scenari con `split == "test"` in `cate/data/scenarios/` (`cfg.SPLIT_SEED = 20261101`), tutti gli stati
  (10 per scenario, 5 uniformi e 5 guidati);
- planner: **"insieme"** (`cfg.PLANNER_DEFAULT`, fissato il 5 nov), punto d'ingresso `build_estimated_plan` di
  `cate/model_planner.py`, invariato dal commit `ccf05f9`; guadagni stimati negativi portati a zero;
- copertura di ogni piano: sempre dal simulatore (`cate/coverage.py`), mai dalle stime; costi e personale da
  `SlotCatalog.resources` (stesse formule di `solve_mip` e di `run_summary.csv`); vincoli ricontrollati con `SlotCatalog.violations`;
- oracolo: `allocator_cp_sat.py` (invariato) con la configurazione fissa `cfg.ORACLE_FIXED` e i parametri dello scenario
  (`cate/scenarios.py: oracle_command`).

| Metodo | Ruolo | Configurazione esatta |
|---|---|---|
| **Oracolo in due fasi** | ottimo di copertura e costo minimo a quella copertura (solo questi due numeri sono riproducibili: sezione 1.1) | `allocator_due_fasi.py` (copia di `allocator_cp_sat.py` con i soli blocchi "DUE FASI"). Fase 1 = solve originale; fase 2 = copertura intera ≥ fase 1 con tolleranza **0** unità (pesi `round(domanda × 1000)`), penalità ≤ fase 1, costo ≤ fase 1, minimo capex + opex dei mezzi non fissi. CP-SAT: 8 thread, `random_seed` 1 (predefinito), nessun limite di tempo. Lanciato da `cate/experiments/oracle_costs.py`. |
| Oracolo originale | riferimento di copertura del cancello | `allocator_cp_sat.py` lanciato da `cate/experiments/gate.py`, run in `cate/results/oracle_runs/<id>`. La copertura deve coincidere con la fase 1 delle due fasi. |
| **Planner con effetti veri** | limite superiore dell'approccio CATE | `TrueEstimates` (effetti veri `tau_k` dal simulatore), planner "insieme". |
| **Punto medio** | riferimento senza apprendimento | `midpoint_predict` (regola del punto medio tra due anelli), planner "insieme". |
| **RF filtrata** (9c) | riferimento ad albero | RF C: 4 foreste T-learner, 300 alberi per braccio (`cfg.PILOT_RF_TREES`), foglia minima 1, `max_features` 1,0, semi del passo 8 (`cfg.PILOT_RF_SEED = 20261107` + indice del primo albero di ogni gruppo da 30); file `cate/data/modelli/rf_C_n700/` (forma compatta, verificata identica alle previsioni del passo 9a). Filtro: classificatore `cate/data/modelli/clf_C_n700/` (100 alberi per braccio), stima = `where(p > τ, max(μ, 0), 0)` con soglie `cate/results/due_parti/soglie.json["rf"]`: AUTO_MED 0,25, ALS 0,50, ILS 0,30, CMR 0,35. |
| **grf filtrata** (9c) | riferimento ad albero causale (baseline della tutor) | `multi_arm_causal_forest`, 200 alberi causali e 200 per Ŷ, W.hat = 1/4, cluster = scenario, seed `cfg.GRF_SEED = 20261110` (gruppi: seed + 1.000.000 × (gruppo − 1)); file `cate/data/modelli/grf_n700/` (forma compatta). Filtro: stesso classificatore, soglie `soglie.json["grf"]`: AUTO_MED 0,25, ALS 0,45, ILS 0,30, CMR 0,35. |
| **CMGP filtrato** (10c) | modello multi-task della tesi | GP a 4 compiti, kernel ICM (rango 1), iperparametri del candidato `cmgp_n3000` scelto con la CV per scenario sul train (`cate/results/cmgp/iperparametri_scelti.json["cv"]`); previsione sparsa **FITC** con **4.000 punti** rappresentativi (1.000 posizioni × 4 bracci, k-means `cfg.CMGP_KMEANS_SEED = 20261112`) su tutte le 546.000 righe del train; file `cfg.CMGP_PLAN_MODEL = cate/data/modelli/cmgp_C/sparso_m4000_n3000.npz`, variante `cfg.CMGP_PLAN_VARIANT = "fitc"`, letto da `SparseMean`. Filtro: stesso classificatore, soglie della RF (`cfg.CMGP_PLAN_THRESHOLDS = "rf"`). |
| Flotta attuale ferma, piano casuale | limiti inferiori (come il cancello) | `cate/experiments/baselines.py`, `cfg.RANDOM_PLAN_SEED = 20261103`. Servono per la quota recuperata. |

I file dei modelli sono fuori da git: il loro hash SHA-256 (53 file: RF, grf, classificatore, GP sparso, soglie e medie di Y
per braccio) è salvato in `cate/results/test/modelli_hash.json` dal 14 nov e si ricontrolla come primo comando del test.

### 1.1 Decisioni prese prima del test

- **Previsioni di RF e grf dai modelli compatti (14 nov).** Sul test RF, grf e classificatore si usano solo nella forma compatta
  salvata in `cate/data/modelli/` (la stessa usata dal planner nei passi 9b, 9c e 10c); nessun modello si riaddestra. Le metriche
  sugli effetti della validation dei passi 9a, 9c e 10b erano state calcolate con le previsioni fatte dentro l'addestramento
  (sklearn e R), che differiscono da quelle compatte per arrotondamenti: RF fino a 7·10⁻⁵ chiamate sul 78% delle righe, grf fino
  a 3·10⁻¹², classificatore e CMGP identici. Per questo le metriche sugli effetti della validation sono state ricalcolate una
  volta con le previsioni compatte, dal codice storico (`cmgp_effects.evaluate`, invariato), in
  `cate/results/verifica_pre_test/riferimento_effetti_val/` (comando `final_effects riferimento-val`); le metriche storiche in
  `cate/results/cmgp/` non sono state toccate. Scostamenti dalle storiche (`scostamenti_dallo_storico.csv`): RF al massimo
  9·10⁻⁸ (PEHE, errori medi, R² per scenario), grf al massimo 6·10⁻¹⁴, punto medio e CMGP zero; nessuna accuratezza o quota
  cambiata. Questo riferimento ricalcolato è quello che la pipeline del test deve ridare identico sulla validation, e quello
  da riportare accanto al test.
- **Oracolo in due fasi: cosa è riproducibile (14 nov).** Con 8 thread CP-SAT non è deterministico quando esistono più soluzioni
  ottime. Dell'oracolo in due fasi sono riproducibili, e usati nel confronto, solo la **copertura** (uguale nelle due fasi) e il
  **costo minimo della fase 2**. Mezzi per tipo e basi della fase 2, e tutto il piano della fase 1 (costo compreso), sono solo
  descrittivi: soluzioni ottime multiple. Il costo della fase 1 non è riproducibile esattamente (in S0030 della validation: 3,56,
  2,23 e 13,13 M€ in tre lanci, sempre con copertura 82,089%); il costo di riferimento è quello della fase 2.
- **Tabelle di riferimento per effetti veri e punto medio (14 nov).** Le tabelle in `cate/results/piani_modelli/n10` di queste due
  fonti vengono dal codice del passo 9b (commit `b18b1d4`), senza le colonne `budget_veri` e `cost_veri` aggiunte al 9c; il
  riferimento della verifica sono le prime 10 righe delle tabelle sui 150 (`piani_modelli/n150`), fatte con il codice attuale.
- **Il test si apre solo con `--via-test`.** Senza quell'opzione ogni script rifiuta lo split test (`cate/checks.py: _path`).

---

## 2. Domanda principale (una sola)

**Differenza media di copertura totale (punti percentuali) tra il piano con CMGP filtrato e il piano con RF filtrata, sui 150
scenari di test**, d = cov(CMGP filtrato) − cov(RF filtrata), scenario per scenario.

- Stima: media delle 150 differenze appaiate.
- Intervallo: bootstrap percentile appaiato sugli scenari, al 95%, **5.000 ripetizioni** (`cfg.PLANNER_BOOT_N`), generatore
  `numpy.random.default_rng([20261109, 10, 0, 1])` (`cfg.PLANNER_BOOT_SEED`, gruppo "tutti" = 0, riferimento `rf_filtro` = 1
  in `COMPARE_TO`), cioè esattamente la funzione `compare` di `cate/experiments/model_plans.py` usata al passo 10c.
- Lettura, decisa ora: intervallo tutto sopra 0 → CMGP filtrato copre di più; tutto sotto 0 → copre di meno; intervallo che
  contiene 0 → nessuna differenza dimostrata. Si riporta anche il numero di scenari meglio / peggio / pari.
- Riferimento sulla validation (solo per confronto, non cambia la domanda): +0,37 punti [0,26; 0,49], 109 meglio e 39 peggio.

Tutto il resto è secondario e descrittivo: nessuna correzione per confronti multipli, nessuna conclusione di superiorità
fuori dalla domanda principale.

---

## 3. Metriche secondarie

Ogni metrica si calcola per tutti i metodi applicabili, su tutti i 150 scenari e **per fascia di budget** (fino a 3 M€,
3–6 M€, oltre 6 M€, senza limite, più i gruppi "con limite" e "sotto 6 M€"; `cfg.BUDGET_BANDS = (3, 6) M€`). Le metriche
sugli effetti si riportano anche per tipo di stato (uniformi, guidati).

### 3.1 Effetti (righe del test, circa 117.000)

Per i modelli (punto medio, RF filtrata, grf filtrata, CMGP filtrato), con le stesse funzioni della validation
(`cate/experiments/cmgp_effects.py: evaluate` e `choice_table`):

- R² e √PEHE per braccio, riduzione del PEHE rispetto alla media, errore sull'effetto medio, R² per scenario (minimo e mediana);
- contrasti rispetto ad AUTO_MED (ALS, ILS, CMR): R² e PEHE;
- stime positive dove l'effetto vero è zero (quota oltre 0, 1, 10, 50 chiamate);
- scelta del braccio: accuratezza top-1 e regret; **metrica di scelta con i costi**: accuratezza per guadagno/costo d'acquisto,
  regret relativo e **tipo giusto nello stesso comune** (costo vero dell'opzione da `costi_test.parquet`, ricostruito con
  `random_partial_state` e gli stessi semi del dataset, come `costi_val.parquet`).

### 3.2 Piani (150 scenari di test)

Per oracolo (fase 1 e fase 2), effetti veri e tutti i modelli:

- copertura totale e per codice;
- distanza dal solver (media, mediana, 90° percentile, massimo) e quota di scenari entro 1 punto;
- distanza dal piano con effetti veri;
- quota del miglioramento recuperata, (metodo − flotta) / (oracolo − flotta), aggregata e mediana, sugli scenari dove la flotta
  attuale è ammissibile;
- **costo diviso per il costo minimo** della fase 2 (media e mediana per scenario, e rapporto aggregato), con la quota di
  scenari sotto il minimo (copertura inferiore);
- copertura per milione speso (punti / M€ di costo totale, media e mediana);
- **copertura persa a parità di tetto**: negli scenari con limite di budget, copertura del solver con lo stesso tetto meno quella
  del metodo;
- budget usato, costo totale, medici, numero di mezzi e **mezzi per tipo** (AUTO_MED, ALS, ILS, CMR), contro effetti veri (quelli della fase 2 dell'oracolo solo descrittivi, sezione 1.1);
- stesso tipo dei veri a parità di base, coppie (tipo, base) in comune con il piano a effetti veri;
- violazioni dei vincoli (attese: zero) e tempo per piano;
- confronti appaiati con bootstrap (stessi 5.000 campioni e semi di `compare`) di CMGP filtrato contro punto medio e grf filtrata,
  come secondari.

---

## 4. Regole

1. **Il test si legge una volta sola**, con i comandi della sezione 5 nell'ordine indicato, da una copia pulita del commit
   del passo 0 (versione nei metadati senza `-dirty`).
2. **Nessuna modifica dopo la lettura** a modelli, iperparametri, soglie, planner, covariate, metriche, gruppi di budget,
   domanda principale, numero di ripetizioni o semi del bootstrap. Niente nuovi metodi o varianti scelti guardando il test.
3. **Se qualcosa si rompe** (errore, crash, file mancante, risultato chiaramente impossibile come una violazione dei vincoli
   o una copertura dell'oracolo diversa tra fase 1 e oracolo originale):
   - si corregge **solo il bug**, senza cambiare scelte di metodo;
   - si documenta nella sezione 7 di questo file (data, comando, sintomo, causa, correzione, commit);
   - si **rilancia tutto** dall'inizio della sezione 5 (passo 1), non solo il pezzo rotto.
   Un risultato peggiore del previsto non è un bug.
4. Il test non si usa per scegliere niente, nemmeno il metodo da integrare nella web app (passo 12): quella scelta resta la
   variante migliore sulla validation (CMGP filtrato).
5. Si riportano sia la validation (già nota) sia il test, con le stesse tabelle.

---

## 5. Comandi e tempi stimati

### 5.0 Preparazione, prima del test (fatta il 14 nov, approvata)

Modifiche al codice, senza cambiare nessun calcolo:

1. opzione `--split {val,test}` (predefinita `val`) e `--via-test` in `gate.py`, `baselines.py`, `model_plans.py`,
   `oracle_costs.py`; con `--split test` leggono e scrivono in `cate/results/test/` (`cancello/`, `piani/n150/`,
   `oracolo_due_fasi/n150/`); i run dell'oracolo vanno in `cate/results/oracle_runs/<id>` e `oracle_runs_due_fasi/<id>` (fuori
   da git, come per la validation). Le opzioni `--out`, `--cartella`, `--run`, `--piani` servono solo alla verifica;
2. nuovo `cate/experiments/final_effects.py`: `hash`, `prevedi` (previsioni dei modelli congelati, in
   `cate/data/modelli/finale/<split>/`, fuori da git), `costi` (`cmgp_effects.option_costs` reso parametrico sullo split),
   `valuta` (stesse funzioni di `cmgp_effects.evaluate`, per i quattro metodi della sezione 3.1), `riferimento-val`, `verifica-val`;
3. `SparseFixed.load` in `cate/models/cmgp.py` (previsione del GP sparso con la stessa aritmetica del 10b);
4. `cate/experiments/pretest_check.py`: confronto valore per valore delle uscite della verifica con i risultati salvati.

Verifica sulla validation (14 nov, in `cate/results/verifica_pre_test/`, esito in `verifica.csv`, comando
`python -m cate.experiments.pretest_check`): **superata**, 22 confronti su 22 con valori identici (non solo vicini), escluse solo
le colonne dei tempi di calcolo e i meta:

- metriche sugli effetti della pipeline (`final_effects costi`, `prevedi`, `valuta --split val`) contro il riferimento
  ricalcolato della sezione 1.1: 5 tabelle, 4 metodi (`final_effects verifica-val`); costi delle opzioni contro `costi_val.parquet`;
- cancello sui primi 10 scenari (con i run salvati dell'oracolo) e riferimenti bassi sui 150;
- piani delle cinque fonti (effetti veri, punto medio, CMGP filtrato, RF filtrata, grf filtrata) sui primi 10 scenari: tabelle e
  piani; per effetti veri e punto medio contro le prime 10 righe delle tabelle sui 150 (sezione 1.1);
- riepilogo e confronto bootstrap dei piani sui 150, ricalcolati dalle tabelle salvate;
- oracolo in due fasi: valuta e confronto sui 150 dai run salvati; rilancio sui primi 10 scenari con copertura della fase 1, costo e
  risorse della fase 2 identici e, nei piani, stesso numero di mezzi per tipo (le basi non si confrontano: sezione 1.1).

### 5.1 Esecuzione sul test

Dalla cartella `AmbulanzeASL`, in una copia pulita del commit indicato in cima (`11e9ec5` o il successivo del solo protocollo), con
`C:\Users\andre\Desktop\Ambulanze\venv\Scripts\python.exe` (sotto abbreviato `python`). Un comando alla volta (RAM: PC con circa
6 GB). Tempi misurati sulla validation (150 scenari, o 117.000 righe) salvo dove indicato.

| # | Comando | Cosa fa | Tempo | RAM di picco |
|---|---|---|---|---|
| 1 | `python -m cate.experiments.final_effects hash --controlla` | modelli identici a quelli congelati | < 1 min | < 0,5 GB |
| 2 | `python -m cate.experiments.gate --split test --via-test --n 150` | oracolo originale sui 150 scenari di test + planner con effetti veri | ~10 min (0,83 s di solver e ~2,5 s di avvio per scenario) | < 1 GB |
| 3 | `python -m cate.experiments.baselines --split test --via-test` | flotta attuale e piani casuali | < 1 min (29 s) | < 1 GB |
| 4 | `python -m cate.experiments.oracle_costs lancia --split test --via-test --n 150` | oracolo in due fasi | ~8 min | < 1 GB |
| 5 | `python -m cate.experiments.oracle_costs valuta --split test --via-test --n 150` | controlli e riepilogo delle due fasi | < 1 min | < 1 GB |
| 6 | `python -m cate.experiments.final_effects prevedi --split test --via-test` | stime dei modelli congelati sulle righe del test | ~5 min (314 s) | ~2,3 GB |
| 7 | `python -m cate.experiments.final_effects costi --split test --via-test` | costo vero di ogni opzione negli stati del test | < 1 min (50 s) | < 1 GB |
| 8 | `python -m cate.experiments.final_effects valuta --split test --via-test` | metriche sugli effetti (3.1) | < 1 min (43 s) | ~1,5 GB |
| 9 | `python -m cate.experiments.model_plans piani --split test --via-test --fonte veri --n 150` | controllo: deve riprodurre il cancello del punto 2 | < 1 min | < 1 GB |
| 10 | `... piani --split test --via-test --fonte punto_medio --n 150` | | ~8 min | < 1 GB |
| 11 | `... piani --split test --via-test --fonte cmgp_filtro --n 150` | | ~11 min | < 0,5 GB |
| 12 | `... piani --split test --via-test --fonte rf_filtro --n 150` | | ~80 min | ~2,6 GB |
| 13 | `... piani --split test --via-test --fonte grf_filtro --n 150` | | ~30 min | ~1,5 GB |
| 14 | `python -m cate.experiments.model_plans riepilogo --split test --via-test --n 150` | metriche dei piani (3.2) | < 1 min | < 1 GB |
| 15 | `python -m cate.experiments.model_plans confronto --split test --via-test --n 150` | **domanda principale** e confronti appaiati | < 1 min | < 1 GB |
| 16 | `python -m cate.experiments.oracle_costs confronto --split test --via-test --n 150` | costi contro il minimo, copertura persa a parità di tetto, copertura per M€ | < 1 min | < 1 GB |

Totale: circa **2,5–3 ore**, metà nei piani della RF filtrata (punto 12). Se un comando supera di molto il tempo previsto non si
interrompe: si annota il tempo.

Uscite: `cate/results/test/` (CSV, meta e piani piccoli su git); previsioni in `cate/data/modelli/finale/test/` (fuori da git).
Ogni meta riporta versione del codice, split letto ("test") e scenari; le previsioni anche l'hash dei modelli.

---

## 6. Cosa resta fuori

- Più GP su sottoinsiemi, altri ranghi o altri numeri di punti di CMGP, nuove soglie del filtro: chiusi sulla validation.
- Ablazione sulle covariate e copertura degli intervalli di confidenza (grf, GP): non fanno parte di questo confronto.
- RF e grf senza filtro: restano solo come storico sulla validation (passo 9b), non si lanciano sul test.
- Più seed per i modelli: i modelli sono quelli salvati; la variabilità riportata è quella tra scenari (bootstrap).

---

## 7. Registro delle deviazioni

Ogni bug corretto durante il test va annotato qui: data, comando, sintomo, causa, correzione, commit, rilancio completo.

**Guasti: nessuno.** Il test è stato lanciato il 14 nov 2026 (17:21–20:06) da una copia pulita del commit `ae36f59`, con i 16
comandi della sezione 5.1 nell'ordine e l'hash dei modelli ricontrollato prima di ognuno: tutti finiti senza errori, versione
nei meta `ae36f59` senza `-dirty`, nessuna violazione dei vincoli, copertura della fase 1 e della fase 2 uguale a quella
dell'oracolo originale. Log dei comandi in `cate/results/test/log/`.

**Osservazione (non è un guasto), punto 9.** I piani con effetti veri di `model_plans piani --fonte veri` riproducono quelli del
cancello in 148 scenari su 150: in S0924 stessa copertura, con un AUTO_MED al posto di un ALS; in S0442 copertura più bassa di
0,056 punti. Sulla validation erano 149 su 150 (S0798, stessa copertura). Nessuna correzione e nessun rilancio; non tocca la
domanda principale.
