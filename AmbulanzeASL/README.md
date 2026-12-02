# AmbulanzeASL

Pianificazione dei mezzi di soccorso del 118 della provincia di Benevento: dove basare ambulanze e automediche per coprire
le chiamate entro le soglie di tempo dei codici ROSSO, GIALLO, VERDE e BIANCO, con vincoli di budget, medici e infermieri.

Il progetto contiene due algoritmi, entrambi lanciabili dalla web app:

| | Algoritmo 1: oracolo | Algoritmo 2: CMGP filtrato + planner |
| --- | --- | --- |
| File | `allocator_cp_sat.py` | `allocator_v2.py` → `cate/algo_v2.py` |
| Metodo | modello a variabili intere risolto con OR-Tools CP-SAT | modello CATE multi-task (CMGP) che stima il guadagno di ogni tipo di mezzo in ogni base; un planner greedy con scambi costruisce il piano |
| Ruolo | piano ottimo, riferimento | modello della tesi |

Il secondo algoritmo è il risultato di un dataset costruito come un trial randomizzato
emulato, quattro fonti di stime degli effetti (random forest, causal forest di `grf`, CMGP, regola del punto medio), un planner
fissato e un confronto finale con l'oracolo su 150 scenari di test mai usati prima.

---

## Indice

1. [Ambiente](#1-ambiente)
2. [Uso rapido: la web app](#2-uso-rapido-la-web-app)
3. [L'oracolo da riga di comando](#3-loracolo-da-riga-di-comando)
4. [Riproducibilità](#4-riproducibilità)
5. [Struttura del progetto](#5-struttura-del-progetto)

---

## 1. Ambiente

### Software

| Componente | Versione usata | A cosa serve |
| --- | --- | --- |
| Python | 3.12.10 (64 bit) | tutto il progetto |
| OR-Tools (CP-SAT) | 9.15 | oracolo |
| numpy / scipy | 2.5.3 / 1.18.1 | simulatore di copertura, CMGP |
| pandas / pyarrow | 3.0.5 / 26.0.0 | dati in formato parquet |
| scikit-learn | 1.9.1 | random forest, classificatori del filtro |
| Flask | 3.1.3 | web app |
| matplotlib | 3.11.2 | solo figure |
| R | 4.6.2 | solo per `grf` |
| `grf` / `arrow` (pacchetti R) | 2.6.1 / 26.0.0 | causal forest multi-braccio |

- **GP senza librerie:** CMGP non usa librerie di processi gaussiani. È scritto in numpy/scipy (`cate/models/cmgp.py`), con
  iperparametri ottimizzati da L-BFGS di scipy e gradienti analitici. Il pacchetto `cmgp` di PyPI non è usabile: gestisce solo 2
  bracci e richiede GPy.
- **grf da Python:** si lancia R con `Rscript --vanilla` e i dati passano in file parquet. Non servono rpy2 né econml.
  Il percorso di `Rscript.exe` è in `cate/config.py` (`RSCRIPT_EXE`).

### Installazione

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install ortools numpy scipy pandas pyarrow scikit-learn flask matplotlib
```

Per `grf` (serve solo per riaddestrarlo, non per usare la web app):

```r
install.packages(c("grf", "arrow"))
```

### Hardware usato

La RAM ha guidato alcune scelte:

- **Dataset:** covariate in float32.
- **Foreste:** RF e grf addestrate a gruppi di alberi e poi unite.
- **CMGP:** versione esatta limitata a qualche migliaio di righe (costo O(n³)), previsione su tutto il train con un GP
  sparso a 4.000 punti.

---

## 2. Uso rapido: la web app

```powershell
cd AmbulanzeASL
..\venv\Scripts\python.exe server.py
```

Poi aprire <http://127.0.0.1:8001>: il server reindirizza a `index_modular.html`.

- **Esegui algoritmo:** lancia l'oracolo CP-SAT (`allocator_cp_sat.py`).
- **Esegui algoritmo 2:** lancia CMGP filtrato + planner (`allocator_v2.py`). Servono i file del modello in `cate/data/modelli/`
  (fuori da git, vedi sezione 5): prima di caricarli se ne controlla l'impronta SHA-256.

Entrambi i bottoni usano gli stessi parametri della pagina, scrivono i risultati in `runs/run_AAAAMMGG_HHMMSS/` con gli
stessi file e la pagina li rilegge per mappa e tabelle. Il secondo algoritmo scrive anche `algo_v2_info.json`: modello,
impronte, tempi, numero di scambi e aggiunte.

Con i valori predefiniti della pagina: oracolo 95,7% di copertura e 14,07 M€; algoritmo 2 95,17% e 11,28 M€, in circa 16 s.

### Avvisi e limiti dell'algoritmo 2

Il modello è addestrato su un intervallo preciso di situazioni. Il log segnala con `[AVVISO] [ALGO v2]`:

- **Parametri fuori dagli intervalli di addestramento:** medici e infermieri 40–160, budget 1–15 M€, soglie pari a 8/20/30/45 per
  un fattore 0,8–1,2, missioni 15.000–25.000.
- **Budget assente:** senza limite il planner spende circa 1,7–1,8 volte il costo minimo dell'oracolo (limite dichiarato nella tesi).
- **Parametri numerici diversi dall'addestramento:** costi, velocità, personale per mezzo.

Si ferma con un errore chiaro sui parametri strutturali non gestiti: `--bases ALL`, `--reloc-psaut on`, `--limit-bases` diverso
da 0, `--auto-med-transport` diverso da `off`, numero di PSAUT diverso da 2.

---

## 3. L'oracolo da riga di comando

`allocator_cp_sat.py` è il modello di ottimizzazione. Non va modificato: è il riferimento di tutta la tesi.
`allocator_v2.py` è una sua copia in cui cambia solo la funzione `solve_mip`, tra i marcatori `INIZIO MODELLO v2` e
`FINE MODELLO v2`. `allocator_due_fasi.py` è un'altra copia, che dopo la massima copertura cerca il piano di costo minimo a
parità di copertura (serve al confronto dei costi).

### Dati di ingresso (`--data-dir`, di solito `dataset/data`)

- `comuni.csv`: colonna **comune**.
- `od_time_min.csv`: tempi in minuti, nel formato **origin_comune**, **dest_comune**, **travel_time_min** oppure
  **from_site_id**, **to_comune**, **time_min** (con `sites.csv`).
- Domanda: `weighted_demand_by_comune_code.csv` (usato se presente, colonna `n_missioni_pesate`) oppure
  `demand_by_comune_code.csv`; colonne **comune**, **codice_invio**/**codice**, **n_missioni_pesate**/**n_missioni**.
- Siti: `sites.csv` se presente, altrimenti `presidi_attuali.csv` (**comune**, **tipo_presidio**) e `presidi_potenziali.csv`
  (**comune**).

Tipi di mezzo: `AUTO_MED`, `AMB_ALS`, `AMB_ILS`, `CMR`, `PSAUT`. Sinonimi come "AUTOMEDICA", "ALS", "ILS" vengono normalizzati.

**Provenienza dei dati.** Comuni, flotta attuale, tempi stradali (OSRM) e coordinate sono reali. La domanda per comune e
codice e la fascia di gravità sono **sintetiche**, generate da `dataset/build_severita_comuni.py` (seed 118, 20.000 missioni).

### Uscite (`--out-dir`)

| File | Contenuto |
| --- | --- |
| `chosen_slots.csv` | mezzi attivi (fissi, esistenti, acquistati), base, costi |
| `coverage_summary.csv` | copertura per codice e totale (qualsiasi mezzo) |
| `doctor_coverage_summary.csv` | copertura con mezzo con medico |
| `uncovered_by_comune_code.csv`, `doctor_uncovered_by_comune_code.csv` | domanda non coperta per comune e codice |
| `doctors_summary.txt` | medici richiesti dai mezzi attivi |
| `feasibility_report.txt`, `feasibility_summary.csv` | eventuali sforamenti dei vincoli |
| `run_summary.csv` | indicatori sintetici del run, compresi i costi (fonte da usare nei confronti) |

### Come funziona

1. **Slot.** Ogni "mezzo in una base" è uno slot che il solver accende o spegne. I PSAUT non rilocabili sono sempre accesi;
   ogni mezzo esistente ha una "famiglia" di cloni, uno per base candidata, di cui se ne accende al massimo uno; i mezzi
   acquistabili sono slot a parte.
2. **Tempi.** Tempo stradale × velocità del tipo (per esempio `AUTO_MED=0.90`, più veloce).
3. **Copertura.** Uno slot copre un comune per un codice se ci arriva entro la soglia (default 8, 20, 30, 45 minuti).
   Con `--doctor-cover strict` (sempre attivo dalla web app), per i codici in `--doctor-codes` (ROSSO e GIALLO) una chiamata
   conta come coperta solo se arriva un mezzo con medico.
4. **Vincoli.** Medici e budget sono vincoli rigidi; gli infermieri hanno uno sforamento penalizzato (8e8). Ogni mezzo
   esistente va piazzato esattamente una volta, salvo le famiglie con medico quando c'è un tetto ai medici o quando
   `--turnoff-doctor-families auto` le spegne.
5. **Obiettivo.** Chiamate pesate coperte − `lambda_cost` × costi − penalità. La web app manda `lambda_cost = 0`:
   si massimizza la copertura senza curarsi del costo, quindi i costi dell'oracolo vanno confrontati con quelli
   dell'oracolo in due fasi.

**Opzioni senza effetto.** Si possono passare ma non cambiano il risultato: `--psaut-min`, `--psaut-exact`,
`--full-coverage`, `--doctors-budget-mode`, `--objective min_cost`. `--bases` accetta solo `ATT_POT` e `ALL`.

### Esempio: configurazione di riferimento

Sono i valori fissati in `cate/config.py` (`ORACLE_FIXED`) e usati per tutti gli scenari:

```powershell
python allocator_cp_sat.py `
  --data-dir dataset\data --out-dir runs\run_prova `
  --T ROSSO=8,GIALLO=20,VERDE=30,BIANCO=45 `
  --type-speed AUTO_MED=0.90,AMB_ALS=0.98,AMB_ILS=1.00,CMR=1.00,PSAUT=0.90 `
  --purchase-costs AUTO_MED=500000,AMB_ALS=350000,AMB_ILS=250000,PSAUT=0,CMR=450000 `
  --opex-costs AUTO_MED=250000,AMB_ALS=200000,AMB_ILS=150000,PSAUT=0,CMR=220000 `
  --bases ATT_POT --limit-bases 0 `
  --doctor-codes ROSSO,GIALLO --doctor-cover strict `
  --staff-per-type PSAUT=6,AUTO_MED=6,AMB_ALS=6,CMR=6 `
  --nurses-per-type PSAUT=1,AUTO_MED=1,AMB_ALS=2,AMB_ILS=2 --nurse-unit-opex 45000 `
  --doctors-total 120 --nurses-total 120 `
  --objective max_cover_budget --lambda-cost 0 `
  --turnoff-doctor-families auto --threads 8 --verbose
```

Per un limite di spesa aggiungere `--budget-total 5000000 --budget-mode purchase`; per fermare il solver dopo un tempo
massimo, `--time-limit-sec 60`.

---

### Comandi, nell'ordine

**1. Scenari e verifiche dell'oracolo**

```powershell
python -m cate.scenarios genera --n 1000      # 1.000 scenari + REF, split 700 / 150 / 150 per scenario
python -m cate.scenarios verifica-domanda     # seed 118: domanda identica byte per byte ai file originali
python -m cate.scenarios verifica-oracolo     # REF: stesso risultato del run di riferimento
python -m cate.scenarios oracolo S0030        # cartella dati e comando dell'oracolo per un singolo scenario
```

**2. Cancello e riferimenti bassi** (oracolo e planner con effetti veri sui 150 scenari di validation)

```powershell
python -m cate.experiments.gate --n 150       # lancia l'oracolo; poi si può usare --riusa-oracolo
python -m cate.experiments.baselines          # flotta attuale e piano casuale
```

**3. Dataset e controllo**

```powershell
python -m cate.dataset genera --completo      # cate/data/cate_full, 780.000 righe
python -m cate.dataset verifica --completo --rif cate/data/cate_pilot
python -m cate.checks bilancio                # bracci e covariate bilanciati
python -m cate.checks esiti                   # quota di esiti nulli
python -m cate.checks punto                   # riferimento senza apprendimento
python -m cate.checks foresta                 # random forest per braccio: deve imparare
```

**4. Modelli**

```powershell
# random forest e grf, salvate in formato compatto interrogabile da Python
python -m cate.experiments.model_plans esporta-rf
python -m cate.experiments.model_plans esporta-grf
python -m cate.experiments.model_plans verifica-modelli

# filtro "c'è guadagno?" (classificatore per braccio + soglia scelta con validazione incrociata sul train)
python -m cate.experiments.two_part incrociata
python -m cate.experiments.two_part scegli
python -m cate.experiments.two_part addestra
python -m cate.experiments.two_part valuta

# CMGP: modelli esatti candidati (uno per processo), scelta degli iperparametri con validazione incrociata per scenario,
# GP sparso a 4.000 punti con gli iperparametri scelti (modello finale: ICM su 3.000 righe)
python -m cate.experiments.cmgp_effects adatta --righe 1000
python -m cate.experiments.cmgp_effects adatta --righe 3000
python -m cate.experiments.cmgp_effects adatta --righe 6000
python -m cate.experiments.cmgp_effects adatta --righe 3000 --rango 2
python -m cate.experiments.cmgp_effects adatta --righe 6000 --rango 2
python -m cate.experiments.cmgp_effects candidati
python -m cate.experiments.cmgp_effects sparso --punti 4000
```

Il passo 9a di grf (valutazione sulla validation) si riproduce con `python -m cate.experiments.grf_effects grf --scenari 700
--alberi 200 --alberi-y 200 --gruppo 50 --gruppo-y 20`.

**5. Piani sulla validation**

```powershell
python -m cate.experiments.model_plans piani --fonte cmgp_filtro --n 150   # una fonte per processo
python -m cate.experiments.model_plans riepilogo --n 150
python -m cate.experiments.model_plans confronto --n 150
python -m cate.experiments.oracle_costs lancia --n 150                      # oracolo in due fasi (costo minimo)
python -m cate.experiments.oracle_costs valuta --n 150
```

Fonti: `veri`, `punto_medio`, `rf_filtro`, `grf_filtro`, `cmgp_filtro` (e, solo storiche, `rf`, `grf`).

**6. Prima del test**

```powershell
python -m cate.experiments.final_effects hash              # impronte SHA-256 dei modelli congelati
python -m cate.experiments.final_effects riferimento-val
python -m cate.experiments.final_effects verifica-val      # la pipeline deve ridare la validation identica
```

**7. Test (una sola volta, già fatto il 14 novembre 2026)**

I 16 comandi sono in `cate/results/test/log/run_test.sh`, con il controllo delle impronte prima di ognuno. Lo schema è:

```powershell
python -m cate.experiments.final_effects hash --controlla
python -m cate.experiments.gate --split test --via-test --n 150
python -m cate.experiments.model_plans piani --split test --via-test --fonte cmgp_filtro --n 150
# ... gli altri comandi del file
```

Il test si apre solo con `--via-test`; i risultati sono in `cate/results/test/`.

**8. Verifica dell'algoritmo 2 della web app**

```powershell
python -m cate.experiments.verify_algo_v2 piani --n 5   # piani identici a quelli della pipeline
python -m cate.experiments.verify_algo_v2 budget
```


## 4. Riproducibilità

### Seed

Tutti in `cate/config.py`, l'unico file da cui gli altri moduli li leggono.

| Seed | Valore |
| --- | --- |
| domanda di riferimento | 118 |
| parametri degli scenari (`SCENARIO_SEED`) | 20261031 |
| split train / validation / test (`SPLIT_SEED`) | 20261101 |
| piani casuali (`RANDOM_PLAN_SEED`) | 20261103 |
| stati del piano (`CATE_STATE_SEED`) | 20261104 |
| sorteggio del mezzo W (`CATE_W_SEED`) | 20261105 |
| curva di apprendimento (`CURVE_SEED`) | 20261108 |
| bootstrap delle varianti del planner (`PLANNER_BOOT_SEED`) | 20261109 |
| grf (`GRF_SEED`) | 20261110 |
| CMGP: righe e punti del GP sparso | 20261111, 20261112 |

**CP-SAT non è deterministico con 8 thread.** La copertura ottima non cambia, ma tra lanci diversi può cambiare la
soluzione tra quelle di pari copertura (per esempio S0030: costo di fase 1 di 3,56, 2,23 o 13,13 M€, copertura sempre
82,089%). Dall'oracolo si usano quindi solo la **copertura** e il **costo minimo della fase 2**.


### Protocollo del test

Metodi, planner, metriche e domanda principale sono scritti in `cate/PROTOCOLLO_TEST.md` prima di aprire il test, e
tutte le scelte sono state fatte su train e validation. Il test è stato aperto una volta; dopo, modelli, planner e
metriche non sono stati modificati.


## 5. Struttura del progetto

```
AmbulanzeASL/
├── allocator_cp_sat.py        # oracolo (non modificare)
├── allocator_v2.py            # algoritmo 2: solve_mip chiama cate/algo_v2.py
├── allocator_due_fasi.py      # oracolo in due fasi: massima copertura, poi costo minimo
├── server.py                  # Flask, porta 8001
├── index_modular.html, assets/   # web app
├── dataset/                   # dati di ingresso e script che li hanno prodotti
├── runs/                      # run della web app (fuori da git)
└── cate/
    ├── config.py              # bracci, covariate, intervalli, seed, percorsi, configurazione dell'oracolo
    ├── coverage.py            # simulatore di copertura con le regole del solver
    ├── scenarios.py           # 1.000 scenari e split
    ├── features.py, dataset.py   # covariate X e dataset (X, W, Y, effetti veri)
    ├── checks.py              # controllo del dataset
    ├── planner.py, model_planner.py   # planner greedy + scambi ("insieme")
    ├── algo_v2.py             # algoritmo 2 della web app
    ├── models/                # RF compatta, grf (R), CMGP, effetti veri
    ├── experiments/           # uno script per passo del lavoro
    ├── PROTOCOLLO_TEST.md     # regole del confronto finale
    ├── data/                  # scenari, dataset, modelli
    └── results/               # tabelle e metadati di ogni passo; test in results/test/
```
