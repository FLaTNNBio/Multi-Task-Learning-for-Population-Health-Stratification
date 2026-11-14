# -*- coding: utf-8 -*-
"""
cate/config.py — Configurazione congelata del progetto CATE.

Contiene:
  - percorsi (dati di input, dati generati, risultati, interprete);
  - configurazione FISSA dell'oracolo, copiata dal run di riferimento
    runs/run_20261024_192627 (vedi riferimento.txt in quella cartella);
  - INTERVALLI dei parametri che variano tra gli scenari (passo 6 del CLAUDE.md);
  - seed.

Tutti gli altri moduli leggono da qui: per cambiare un intervallo o un seed si modifica solo questo file.
"""

from pathlib import Path

# -------------------- Percorsi --------------------

ROOT = Path(__file__).resolve().parent.parent            # cartella AmbulanzeASL
DATA_DIR = ROOT / "dataset" / "data"                      # CSV di input originali (non si modificano)
ORACLE_SCRIPT = ROOT / "allocator_cp_sat.py"
DEMAND_GENERATOR = ROOT / "dataset" / "build_severita_comuni.py"   # generatore della domanda sintetica
PYTHON_EXE = Path(r"C:\Users\andre\Desktop\Ambulanze\venv\Scripts\python.exe")

CATE_DIR = Path(__file__).resolve().parent
GEN_DATA_DIR = CATE_DIR / "data"                          # dati generati (parquet)
SCENARIOS_DIR = GEN_DATA_DIR / "scenarios"                # tabella scenari + domanda per scenario
ORACLE_DATA_DIR = GEN_DATA_DIR / "oracle_inputs"          # cartelle dati per lanciare l'oracolo su uno scenario
RESULTS_DIR = CATE_DIR / "results"
ORACLE_RUNS_DIR = RESULTS_DIR / "oracle_runs"             # uscite dell'oracolo sugli scenari
ORACLE_TWO_PHASE_SCRIPT = ROOT / "allocator_due_fasi.py"   # oracolo in due fasi (copia di allocator_cp_sat.py + fase 2 a costo minimo)
ORACLE_TWO_PHASE_RUNS_DIR = RESULTS_DIR / "oracle_runs_due_fasi"   # uscite dell'oracolo in due fasi: fuori da git
ORACLE_TWO_PHASE_DIR = RESULTS_DIR / "oracolo_due_fasi"   # tabelle e riepiloghi del confronto economico
ORACLE_COST_SCALE = 1000                                  # SCALE di solve_mip: costi e copertura interi in millesimi
GATE_DIR = RESULTS_DIR / "gate"                           # risultati del cancello (passo 5)
GATE_N_SCENARIOS = 10                                     # primi N scenari di validation
GATE_VAL150_DIR = RESULTS_DIR / "gate_val150"             # cancello sui 150 scenari di validation
GATE_REF_DIR = RESULTS_DIR / "gate_val150_insieme"        # riferimento attuale: cancello sui 150 scenari con il planner fisso
PLANNERS = ("insieme", "attuale")                         # "attuale" = versione del cancello del 2 nov, in gate_val150
PLANNER_DEFAULT = "insieme"                               # fissato il 5 nov: non si cambia e non si sceglie per scenario
PLANNER_VARIANTS_DIR = RESULTS_DIR / "planner_varianti"   # varianti del planner sugli stessi 150 scenari
BUDGET_BANDS = (3_000_000, 6_000_000)                     # € : estremi delle fasce di budget nei riepiloghi
PLANNER_BOOT_SEED = 20261109                              # intervalli bootstrap del confronto tra varianti
PLANNER_BOOT_N = 5000

REFERENCE_RUN_DIR = ROOT / "runs" / "run_20261024_192627"

# File di input che l'oracolo legge dalla --data-dir e che NON cambiano tra scenari.
# (load_communes, load_or_build_sites senza sites.csv, load_od_any, build_reloc_families)
ORACLE_FIXED_FILES = ["comuni.csv", "presidi_attuali.csv", "presidi_potenziali.csv", "od_time_min.csv"]

# File scritti dal generatore della domanda (uno per scenario).
DEMAND_FILES = ["demand_by_comune_code.csv", "weighted_demand_by_comune_code.csv",
                "severita_comuni.csv", "thresholds_by_comune.csv"]

# -------------------- Codici e bracci --------------------

CODES = ["ROSSO", "GIALLO", "VERDE", "BIANCO"]
BASE_THRESHOLDS = {"ROSSO": 8.0, "GIALLO": 20.0, "VERDE": 30.0, "BIANCO": 45.0}

# Bracci del trial emulato (W). PSAUT esclusi; nessun controllo: il suo esito è zero per costruzione.
ARMS = ["AUTO_MED", "AMB_ALS", "AMB_ILS", "CMR"]

# -------------------- Configurazione fissa dell'oracolo (run di riferimento) --------------------
# Valori come stringhe nel formato della CLI di allocator_cp_sat.py.
# Le opzioni che variano tra scenari (--T, --doctors-total, --nurses-total, --budget-total)
# non sono qui: le aggiunge cate/scenarios.py.

ORACLE_FIXED = {
    "type-speed": "AUTO_MED=0.90,AMB_ALS=0.98,AMB_ILS=1.00,CMR=1.00,PSAUT=0.90",
    "purchase-costs": "AUTO_MED=500000,AMB_ALS=350000,AMB_ILS=250000,PSAUT=0,CMR=450000",
    "opex-costs": "AUTO_MED=250000,AMB_ALS=200000,AMB_ILS=150000,PSAUT=0,CMR=220000",
    "bases": "ATT_POT",
    "limit-bases": "0",
    "full-coverage": "strict",
    "doctor-codes": "ROSSO,GIALLO",
    "doctor-cover": "strict",
    "staff-per-type": "PSAUT=6,AUTO_MED=6,AMB_ALS=6,CMR=6",
    "doctors-budget-mode": "absolute",
    "reloc-psaut": "off",
    "psaut-min": "2",
    "psaut-exact": "2",
    "threads": "8",
    "relax-weights": "COV=1e9,DOC=8e8,PSAUT=8e8,DOCTORS=8e8,BUDGET=8e8",
    "nurses-per-type": "PSAUT=1,AUTO_MED=1,AMB_ALS=2,AMB_ILS=2",
    "nurse-unit-opex": "45000",
    "auto-med-transport": "off",
    "auto-transport-delay": "5",
    "objective": "max_cover_budget",
    "lambda-cost": "0",
    # Il server passa prima "on" e poi "auto": argparse tiene l'ultimo, quindi vale "auto".
    "turnoff-doctor-families": "auto",
}
ORACLE_VERBOSE = True

# -------------------- Scenario di riferimento --------------------

REFERENCE_SCENARIO = {
    "scenario_id": "REF",
    "demand_seed": 118,            # seed usato per generare i file di domanda attuali
    "total_missions": 20000,
    "doctors_total": 120,
    "nurses_total": 120,
    "budget_total": None,          # None = nessun limite (come nel run di riferimento)
    "threshold_factor": 1.0,
}

# -------------------- Generatore della domanda --------------------
# Parametri di dataset/build_severita_comuni.py tenuti fissi (sono i suoi default, usati per i file attuali).
DEMAND_GENERATOR_FIXED = {
    "mix_high": "0.25,0.40,0.30,0.05",
    "mix_med": "0.15,0.35,0.40,0.10",
    "mix_low": "0.08,0.25,0.50,0.17",
    "tier_shares": "ALTA=0.25,MEDIA=0.45,BASSA=0.30",
    "tier_weights": "ALTA=1.30,MEDIA=1.10,BASSA=1.00",
    "lea_base": "ROSSO=8,GIALLO=20,VERDE=30,BIANCO=45",
    "lea_delta": "ALTA=-2,MEDIA=-1,BASSA=0",
}

# -------------------- Intervalli dei parametri variabili (da mostrare alla tutor) --------------------

N_SCENARIOS = 1000

SCENARIO_RANGES = {
    "doctors_total": (40, 160),          # interi, estremi inclusi (rif. 120)
    "nurses_total": (40, 160),           # interi, estremi inclusi (rif. 120)
    "budget_unlimited_share": 0.5,       # quota di scenari senza limite di budget
    "budget_total": (1_000_000, 15_000_000),   # € (uniforme) per gli scenari con limite
    "threshold_factor": (0.8, 1.2),      # fattore unico su 8/20/30/45 (uniforme)
    "total_missions": (15_000, 25_000),  # interi, estremi inclusi
    "demand_seed": (1_000, 1_000_000),   # seed del generatore, estratti senza ripetizione
}
THRESHOLD_DECIMALS = 2                   # soglie arrotondate a 2 decimali (minuti)
BUDGET_ROUND = 1_000                     # budget arrotondato alle migliaia di €

# -------------------- Seed --------------------

SCENARIO_SEED = 20261031                 # estrazione dei parametri degli scenari
SPLIT_SEED = 20261101                    # assegnazione train / validation / test
SPLIT_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_PLAN_SEED = 20261103              # piani casuali usati come riferimento basso
N_RANDOM_PLANS = 10                      # estrazioni per scenario

# -------------------- Dataset CATE (passo 7) --------------------

CATE_N_STATES = 10                       # K: stati del piano estratti per scenario (metà uniformi, metà guidati)
CATE_GUIDED_POWER = 8.0                  # stati guidati: probabilità di un mezzo proporzionale a guadagno ** potenza
CATE_STATE_SEED = 20261104               # estrazione degli stati del piano
CATE_W_SEED = 20261105                   # randomizzazione a blocchi del trattamento W
N_NEAR_COMMUNES = 5                      # comuni vicini usati per il tempo medio di una base
NEAR_TIER_CODE = "VERDE"                 # "vicini" per la fascia = comuni entro la soglia di questo codice
# Anelli cumulativi di tempo stradale puro dalla base (minuti). Con soglia BIANCO massima 54 e velocità 0,90 serve arrivare a 60.
CATE_TIME_RINGS = (5, 10, 15, 20, 30, 45, 60)
BUDGET_CAP = SCENARIO_RANGES["budget_total"][1]   # valore di budget e residuo quando non c'è limite o lo supera

# Dataset completo (passo 7) e suo controllo (passo 8)
CATE_FULL_DIR = GEN_DATA_DIR / "cate_full"     # i parquet non vanno su git, meta.json e DATASHEET sì
CHECKS_DIR = RESULTS_DIR / "checks"
CATE_X_DTYPE = "float32"                 # covariate; effetti e Y restano float64 per non perdere precisione
CATE_WRITE_BATCH = 25                    # scenari per gruppo di righe nei parquet: si leggono a blocchi con poca memoria
CATE_RECOMPUTE_ROWS = 1000               # righe ricalcolate da zero nei controlli del dataset completo
CURVE_SIZES = (14, 50, 100, 350, 700)    # scenari di train della curva di apprendimento (insiemi annidati)
CURVE_SEED = 20261108                    # ordine degli scenari di train nella curva
CHECK_RF_CHUNK = 30                      # alberi addestrati per volta: si accumula la previsione e si liberano, per la RAM
SMD_LIMIT = 0.1                          # differenza media standardizzata oltre cui una covariata è sbilanciata

# Causal forest (passo 9): grf si usa da R, i dati passano in parquet
RSCRIPT_EXE = Path(r"C:\Program Files\R\R-4.6.2\bin\Rscript.exe")
GRF_DIR = RESULTS_DIR / "grf"
GRF_SEED = 20261110
GRF_FEATURE_SET = "anelli"               # insieme C
GRF_TOL = 1e-9                           # sotto questa differenza due effetti veri sono considerati uguali

# Piani con gli effetti stimati (passo 9b)
MODELS_DIR = GEN_DATA_DIR / "modelli"    # foreste in forma compatta: grandi, fuori da git
MODEL_PLANS_DIR = RESULTS_DIR / "piani_modelli"
MODEL_PLANNER_MAX_STEPS = 500            # scambi e aggiunte per piano: con le stime i guadagni non sono una funzione obiettivo unica
PLAN_COST_RATIOS = (1.25, 1.5, 2.0)      # piani che costano più di queste volte il piano con effetti veri; "di molto" = 1,5

# Modello in due parti (passo 9c): classificatore "guadagno > 0?" per braccio, poi stima del modello solo sopra la soglia
CLF_DIR = MODELS_DIR / "clf_C_n700"      # classificatore e previsioni fuori campione: fuori da git
TWO_PART_DIR = RESULTS_DIR / "due_parti"
TWO_PART_FOLDS = 5                       # validazione incrociata per scenario, sul solo train
TWO_PART_CLF_TREES = 100                 # per braccio: cento alberi bastano per soglie a passi di 0,05 e pesano poco a ogni passo del planner
TWO_PART_CV_RF_TREES = 60                # solo per scegliere la soglia: previsioni fuori campione della RF
TWO_PART_CV_GRF_TREES = 100              # solo per scegliere la soglia: alberi causal e alberi Y_hat di grf
TWO_PART_THRESHOLDS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)

# CMGP a 4 compiti (passo 10a): GP esatto su campioni del train, campionati per scenario
CMGP_DIR = MODELS_DIR / "cmgp_C"         # modelli e previsioni sulla validation: fuori da git
CMGP_RESULTS_DIR = RESULTS_DIR / "cmgp"
CMGP_SIZES = (1_000, 3_000, 10_000)      # righe di train (annidate); ci si ferma prima se tempo o RAM non bastano
CMGP_SAMPLE_SEED = 20261111              # ordine delle righe dentro ogni scenario
CMGP_MAX_ITER = 1000                     # iterazioni di L-BFGS, come max_iters del codice originale (GPy)
CMGP_ML_ROWS = 6_000                     # 10b: campione su cui si confronta la verosimiglianza dei candidati
CMGP_CV_FOLDS = 5                        # 10b: CV per scenario sul train per scegliere gli iperparametri
CMGP_CV_ROWS = 7_500                     # 10b: righe del campione annidato da cui si tolgono quelle del fold (~6.000 per fold)
CMGP_CV_HELD = 4_000                     # 10b: righe tenute fuori per fold, mai viste dai candidati
CMGP_KMEANS_SEED = 20261112              # 10b: posizioni dei punti rappresentativi
CMGP_SPARSE_POINTS = (2_000, 4_000)      # 10b: punti rappresentativi del GP sparso (posizioni × 4 bracci)
CMGP_PLAN_MODEL = CMGP_DIR / "sparso_m4000_n3000.npz"   # 10c: variante migliore del 10b (ICM, iperparametri della CV, 4.000 punti)
CMGP_PLAN_VARIANT = "fitc"
CMGP_PLAN_THRESHOLDS = "rf"              # 10c: soglie del classificatore del 9c usate per CMGP

# Confronto finale (passo 11, cate/PROTOCOLLO_TEST.md)
TEST_DIR = RESULTS_DIR / "test"                               # risultati sul test: cancello, piani, oracolo in due fasi, effetti
PRETEST_DIR = RESULTS_DIR / "verifica_pre_test"               # verifica della pipeline sulla validation, prima del test
FINAL_PRED_DIR = MODELS_DIR / "finale"                        # previsioni dei modelli salvati per split: fuori da git
FINAL_MODEL_FILES = {                                         # modelli e soglie congelati: se ne controlla l'hash prima del test
    "rf": MODELS_DIR / "rf_C_n700", "grf": MODELS_DIR / "grf_n700", "classificatore": MODELS_DIR / "clf_C_n700",
    "cmgp": CMGP_DIR / "sparso_m4000_n3000.npz", "soglie": RESULTS_DIR / "due_parti" / "soglie.json",
    "media_Y_per_braccio": RESULTS_DIR / "grf" / "n700_a200_y200_gruppi" / "meta.json",
}
CMGP_RAM_MARGIN_GB = 0.3               # memoria libera da lasciare al sistema oltre alle due matrici n×n

# Prova pilota del dataset CATE
CATE_PILOT_DIR = GEN_DATA_DIR / "cate_pilot"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot_cate"
PILOT_N_SCENARIOS = 20                   # primi N scenari di train
PILOT_N_TRAIN = 14                       # scenari per addestrare la mini random forest (gli altri per valutarla)
PILOT_SPLIT_SEED = 20261106              # divisione degli scenari pilota
PILOT_RF_SEED = 20261107                 # random forest
PILOT_RF_TREES = 300
