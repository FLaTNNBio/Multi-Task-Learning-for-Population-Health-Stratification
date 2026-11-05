# CLAUDE.md — Progetto AmbulanzeASL (tesi)

Contesto per Claude Code. Riassume decisioni e considerazioni prese prima di iniziare a scrivere codice.
Rispondi in italiano. Commenti nel codice in italiano.

## Obiettivo della tesi

Costruire un'architettura AI, con un modulo **multi-task (MTL)**, che produca un piano di posizionamento
dei mezzi di soccorso vicino a quello del solver CP-SAT, usato come **oracolo**.
Il confronto finale si fa su **copertura** e **costi**.

Impostazione scelta: **CATE** (stima dell'effetto eterogeneo di un trattamento).
Il modello stima *quanto vale* mettere ogni tipo di mezzo in ogni luogo; il piano lo costruisce
uno strato greedy sopra le stime. Il modello non predice direttamente il piano.

Fonti indicate dalla tutor:
- Multi-arm causal forest (pacchetto R `grf`, Athey–Tibshirani–Wager) → **baseline**
- CMGP, Alaa & van der Schaar, NeurIPS 2017 (multi-task GP) → **modello MTL principale**
- NSGP, Alaa & van der Schaar, ICML 2018 (limiti della stima CATE) → **riferimento teorico**

## Struttura attuale del progetto

| File | Ruolo |
| --- | --- |
| `allocator_cp_sat.py` | Oracolo CP-SAT. **Non modificarlo.** Si usa così com'è. |
| `allocator_v2.py` | Copia identica dell'oracolo per il secondo algoritmo. Si modifica solo il blocco tra `INIZIO MODELLO v2` e `FINE MODELLO v2` (la funzione `solve_mip`). |
| `server.py` | Flask, porta 8001. `/api/run` lancia il solver con `subprocess.run`; `/api/evaluate` valuta un piano manuale con `alloc.evaluate_plan`. |
| `index_modular.html`, `assets/js/app.js`, `assets/css/inline.css` | Interfaccia web (mappa Leaflet, parametri, risultati). |
| `dataset/data/` | CSV di input (percorso assoluto in `server.py`: `DEFAULT_DATA_DIR`). |
| `runs/` | Output dei run. |

Ambiente dell'utente: **Windows**. In `server.py` va mantenuto in cima il fix MIME
(`mimetypes.add_type("application/javascript", ".js")` ecc.), altrimenti i moduli JS non si caricano.

### Flusso del bottone "Esegui algoritmo"

`btnRun` → `runAlgorithm()` in `app.js` (costruisce il payload con `buildRunBody()`) →
`fetch('/api/run')` → `build_cmd()` in `server.py` → `subprocess.run(... allocator_cp_sat.py ...)` →
`main()` → `run_single_case()` → `solve_mip()` → `export_results()` scrive i CSV in `runs/run_...` →
il browser chiama `reloadData()` e legge `chosen_slots.csv`, `coverage_summary.csv`,
`doctor_coverage_summary.csv`, `doctors_summary.txt`, `run_summary.csv`.

## L'oracolo: cosa riusare

L'oracolo lavora su **slot** = "questo mezzo in questa base"; decide 0/1 per ogni slot.

Funzioni da importare (`import allocator_cp_sat as alloc`), non da riscrivere:

- `load_communes(data_dir)`, `load_demand(data_dir)`, `load_or_build_sites(data_dir)`, `load_od_any(data_dir, sites)`
- `build_reloc_families(sites, communes, presidi_att, presidi_pot, od, bases_mode, limit_bases, reloc_psaut)`
- `load_for_model(communes, demand, od, sites_reloc, type_speed, thresholds, doctors_per_type, nurses_per_type, nurse_unit_opex)` → `Problem`
- `coverage_stats(pb, covered_matrix)`, `export_results(pb, best, out_dir)`
- `parse_map`, `parse_doctor_codes`
- `run_single_case(...)` per ottenere il piano ottimo di uno scenario

Campi di `Problem` (`pb`):

| Campo | Forma | Contenuto |
| --- | --- | --- |
| `slots` | lista S | `.tipo`, `.base`, `.site_id`, `.is_existing`, `.is_fixed`, `.family`, `.capex`, `.opex`, `.doctors_need`, `.nurses_need` |
| `communes` | lista C | nomi dei comuni |
| `demand` | C × 4 | chiamate per comune e codice (ROSSO, GIALLO, VERDE, BIANCO) |
| `od` | S × C | minuti base→comune |
| `times` | S × C | `od` × velocità del tipo (0.90 = più veloce) |
| `thr_vec` | 4 | soglie (default 8, 20, 30, 45 min) |
| `families` | dict | mezzo esistente → indici dei suoi cloni (al più uno attivo) |
| `fixed_mask` | S | slot sempre attivi (PSAUT non rilocabili) |
| `capex`, `opex`, `doctors_need`, `nurses_need` | S | costi e personale |
| `feasible` | C × 4 | coperture raggiungibili da almeno uno slot |

Copertura: lo slot `i` copre il comune `c` per il codice `k` se `pb.times[i, c] <= pb.thr_vec[k]`.

### Comportamenti dell'oracolo da conoscere (NON correggerli, l'utente ha deciso di usarlo così)

- **Definizione di copertura nel solver:** con `--doctor-cover strict` (il server lo forza sempre), per i codici
  in `--doctor-codes` una chiamata conta come coperta **solo se arriva un mezzo con medico** (`doctors_need > 0`).
  La funzione `evaluate()` dell'oracolo **non** applica questa regola. Per calcolare Y nel dataset CATE va usata
  la stessa regola di `solve_mip`, altrimenti il modello impara un obiettivo diverso da quello dell'oracolo.
- Ogni mezzo esistente deve essere piazzato esattamente una volta (famiglia "== 1"), salvo famiglie con medico
  quando c'è un budget medici ("<= 1") o quando sono spente da `--turnoff-doctor-families`.
- Obiettivo: chiamate coperte − `lambda_cost` × costi. Con `lambda_cost = 1` una chiamata vale 1 €;
  l'interfaccia manda sempre `lambda_cost = 0`.
- `--psaut-min`, `--psaut-exact`, `--full-coverage`, `--doctors-budget-mode`, `--objective min_cost` non hanno effetto.
- Il server aggiunge `--turnoff-doctor-families auto` in fondo, quindi vale sempre `auto`.
- I costi sono calcolati in modo leggermente diverso tra `solve_mip`, `evaluate` ed `export_results`
  (differenze solo con `--nurse-unit-opex > 0`). Per il confronto usare sempre la stessa fonte (`run_summary.csv`).
- `--bases` accetta solo `ATT_POT` e `ALL`.

## Dati disponibili (cartella `dataset/data/`)

Tutti i dati sono **aggregati**: non esistono record per singola missione (mezzo inviato, base, tempo di arrivo;
`synthetic_118/sim_missions.csv` ha solo l'intestazione). Gli esempi (X, W, Y) vanno quindi **calcolati**.

### Provenienza dei dati (verificata dagli script in `dataset/`)

| Dato | Origine | Reale o sintetico | Script / fonte |
| --- | --- | --- | --- |
| Elenco comuni | 78 comuni della provincia di Benevento | reale | `build_presidi_dataset.py` |
| Flotta attuale (`presidi_attuali.csv`) | liste scritte a mano dall'elenco della rete UOC 118 ASL Benevento (13/01/2025) | reale | `build_presidi_dataset.py` |
| Basi potenziali | lista fornita a mano | scelta progettuale | `build_presidi_dataset.py` |
| Coordinate | centroidi dei comuni da Nominatim (OpenStreetMap), con cache | reale (approssimato al centroide) | `od_matrices_builder.py` |
| Tempi e distanze | OSRM `/table/v1/driving` sul server demo pubblico: rete stradale reale, auto, senza traffico né corsia preferenziale | reale-modellato | `od_matrices_builder.py`; il formato comune→comune di `od_time_min.csv` viene da un passaggio successivo **non documentato** (da ricostruire) |
| Domanda per comune e codice | volume per comune da Gamma(2,1) riscalato a 20.000; mix dei codici da multinomiale secondo la fascia | **sintetico** | `dataset/build_severita_comuni.py`, seed 118, 20.000 missioni |
| Fascia di gravità | estratta **a caso** (25% ALTA, 45% MEDIA, 30% BASSA, seed 119), non legata a dati reali | **sintetico** | idem |
| Pesi di gravità e soglie per comune | derivati dalla fascia (pesi 1,3/1,1/1,0; soglie base 8/20/30/45 con delta −2/−1/0) | **sintetico** (derivato) | idem |
| Costi, staff, velocità per tipo | valori impostati nell'interfaccia / CLI | ipotesi da documentare | `index_modular.html`, `allocator_cp_sat.py` |
| Riferimenti esterni | indicatore LEA NSG D09Z (allarme-target ≤ 21 min; Campania 2023: 20:09 reale) | reale | documento "Tempi LEA regioni" (vedi `appuntini.md`) |

**Attenzione al nome:** il file `simulate_demand_and_severity.py` **non esiste**. È stato rinominato in
`dataset/build_severita_comuni.py`; la docstring interna e il comando annotato in `appuntini.md` usano ancora il
vecchio nome. È questo lo script che ha generato `demand_by_comune_code.csv`, `weighted_demand_by_comune_code.csv`,
`severita_comuni.csv` e `thresholds_by_comune.csv`.

Conseguenze: Benevento è 25° per missioni e in fascia BASSA solo per estrazione casuale; tutte le analisi sulla
domanda vanno presentate come dati sintetici plausibili, non come stima della domanda reale.

| File | Contenuto | Usato dall'oracolo |
| --- | --- | --- |
| `comuni.csv`, `communes_alloc.csv` | 78 comuni della provincia (il primo ha duplicati e varianti di maiuscole; `norm_commune` li unifica) | sì (`comuni.csv`) |
| `comuni_geocoded.csv` | lat/lon dei comuni | no (solo mappa) |
| `demand_by_comune_code.csv` | missioni per comune e codice, 20.000 in totale (ROSSO 3.039, GIALLO 6.664, VERDE 8.105, BIANCO 2.192), con fascia di gravità e peso | solo se manca il file pesato |
| `weighted_demand_by_comune_code.csv` | stesso contenuto; l'oracolo usa `n_missioni_pesate` (peso 1,3 ALTA, 1,1 MEDIA, 1,0 BASSA; totale 22.392,7) | **sì** |
| `demand_alloc.csv` | domanda pesata già nel formato interno (`comune, codice_invio, chiamate`) | no |
| `severita_comuni.csv` | quote per codice, indice di gravità, fascia, `SMALL_SAMPLE` per 6 comuni | no |
| `thresholds_by_comune.csv` | soglie per comune derivate dalla fascia (ROSSO 6/7/8 min per ALTA/MEDIA/BASSA) | **no**: l'oracolo usa soglie globali `--T` |
| `od_time_min.csv`, `od_alloc.csv` | tempi comune→comune in minuti (6.724 coppie, media 49 min, max 122) | sì (`od_time_min.csv`) |
| `od_distance_km.csv` | distanze sito→comune in km | no |
| `presidi_attuali.csv` | flotta esistente: 17 mezzi (4 AMB_ALS, 6 AMB_ILS, 3 AUTO_MED, 2 PSAUT, 2 CMR) | sì |
| `presidi_potenziali.csv` | 77 comuni candidati come base | sì |
| `sites_alloc.csv`, `sites_alloc_reloc.csv`, `sites_geocoded.csv`, `presidi_dataset.csv` | file intermedi o per la mappa | no (l'oracolo cerca `sites.csv`, che non c'è) |

**Caratteristica decisiva dei tempi:** solo l'1% delle coppie di comuni diversi è entro 8 minuti
(il 17% entro 30, il 44% entro 45). Una chiamata ROSSA è coperta quasi solo da un mezzo **nello stesso comune**
o in quello accanto; VERDE e BIANCO invece si coprono anche a distanza. Gli effetti dei mezzi sui codici gravi
sono quindi molto locali: conta per le caratteristiche X e riduce l'interazione tra basi sui ROSSI.

## Indicazioni della tutor (31 ott 2026)

| Indicazione | Come si applica |
| --- | --- |
| Dataset completo, con le giuste caratteristiche | Ogni colonna di X documentata (nome, significato, unità, come si calcola) in `cate/data/DATASHEET.md` |
| Tracciare le fonti del dataset (sintetico o no, e perché) | Tabella di provenienza qui sopra + per ogni colonna del dataset la sua origine; ogni versione del dataset salvata con seed, parametri e data |
| Classi bilanciate | I 4 bracci (AUTO_MED, AMB_ALS, AMB_ILS, CMR) compaiono lo stesso numero di volte. Da verificare anche la distribuzione degli esiti (molti guadagni nulli) |
| Emulare un RCT | Trattamento assegnato a caso con probabilità nota; randomizzazione **a blocchi** dentro ogni scenario, così i bracci sono esattamente bilanciati. Controllo di bilanciamento delle covariate tra bracci (differenze medie standardizzate) |
| Le covariate diventano gli scenari | Il "paziente" del trial è lo scenario: le sue caratteristiche (parametri globali, stato del piano, base) sono le covariate X |
| Split 70 / 15 / 15 | Train / validation / test **per scenario** (mai per riga). Validation per scegliere i modelli, test una sola volta alla fine; si riportano entrambi |
| Altre metriche utili | Oltre al PEHE: errore sull'effetto medio per braccio, scelta del mezzo migliore (accuratezza top-1, regret), correlazione di rango tra effetti stimati e veri, calibrazione, copertura degli intervalli; a livello di piano: scarto di copertura, costo, tempo |
| Dataset il più grande possibile, creazione automatizzata | Scenari, stati e tuple generati da script con seed; dimensione configurabile; nessun passaggio manuale |
| Verificare il dataset con il modello più semplice ad albero | Subito dopo la costruzione: un modello ad albero semplice (una random forest per braccio) deve imparare qualcosa; se no, il dataset o le caratteristiche sono sbagliati. I modelli ad albero di solito sono i più forti: la causal forest (anch'essa ad albero) è un riferimento serio, non solo una baseline debole |

## Formulazione CATE

| Problema | Linguaggio CATE |
| --- | --- |
| Tipo di mezzo | Braccio / trattamento = **task** del modulo MTL |
| (scenario, stato del piano, base candidata) | Unità, descritta dalle caratteristiche X |
| Chiamate coperte in più aggiungendo quel mezzo | Outcome Y (un numero, o uno per codice) |
| Mapping mezzo → [luoghi] | Decisione costruita dalle stime |

- **Bracci (deciso con la tutor il 4 nov):** 4 bracci, `1` AUTO_MED, `2` AMB_ALS, `3` AMB_ILS, `4` CMR. **Nessun braccio
  di controllo**: l'esito è la copertura guadagnata, quindi l'esito potenziale senza mezzo è zero per costruzione e
  τ_w(x) = E[Y(w) | X = x]. PSAUT esclusi (fissi).
- **X (candidate):** domanda raggiungibile entro soglia per codice; quota di quella domanda già coperta dal piano
  attuale; tempi minimi e medi verso i comuni vicini; budget e medici residui; soglie dello scenario.
- **Y:** guadagno marginale di copertura rispetto allo stato attuale, con la definizione di copertura del solver.
- **Effetti veri calcolabili:** con i tempi si conosce l'esito di ogni braccio. Si salvano tutti (`tau_k`) per
  calcolare il **PEHE** (errore sugli effetti), metrica dei paper di CMGP e NSGP. Nessun modello li vede in training.
- **Trattamento osservato:** grf e CMGP vogliono un solo trattamento per unità. Si estrae `W` a caso
  (trial randomizzato, propensity nota 1/4).
- **SUTVA violata:** il valore di un mezzo dipende dai mezzi vicini. Si attenua mettendo lo stato del piano in X
  e decidendo un mezzo alla volta.
- **Effetto di un tipo in una base:** non serve uno slot esistente; basta `od[base, c] × velocità[tipo]`
  confrontato con le soglie (attenzione: ILS acquistabili esistono solo nei presidi potenziali, ma i mezzi
  esistenti sono clonati su tutte le basi candidate).

## Architettura

```
SCENARI ──► DATASET (X, W, Y + effetti veri) ──► MODELLI (stima effetti per braccio) ──► PLANNER greedy ──► piano
   │                                                                                                         │
   └──────────────────────► ORACOLO (allocator_cp_sat.py, stessi scenari) ──► piano ottimo ──► CONFRONTO ◄────┘
```

Regola chiave: **tutti i modelli hanno la stessa interfaccia**, così il planner non sa quale modello c'è dietro.

```python
class EffectModel:
    def fit(self, X, W, Y): ...
    def predict_effects(self, X) -> np.ndarray:
        """Matrice n × K: guadagno stimato di ogni braccio per ogni unità."""
```

Struttura delle cartelle:

```
AmbulanzeASL/
├── allocator_cp_sat.py        # oracolo (non toccare)
├── allocator_v2.py            # secondo algoritmo (Fase 8: modello + planner)
└── cate/
    ├── config.py              # bracci, feature, range scenari, seed, percorsi, configurazione oracolo
    ├── coverage.py            # simulatore di copertura con le regole del solver
    ├── scenarios.py           # Fase 2
    ├── features.py            # Fase 3: X per (scenario, stato, base)
    ├── dataset.py             # Fase 3: X, W, Y + effetti veri (RCT emulato)
    ├── checks.py              # controllo del dataset: bilanciamento + modello ad albero
    ├── models/
    │   ├── base.py            # EffectModel
    │   ├── true_effects.py    # restituisce gli effetti veri (limite superiore)
    │   ├── causal_forest.py   # Fase 4
    │   └── mtgp.py            # Fase 5
    ├── planner.py             # Fase 6
    ├── compare_oracle.py      # Fase 7
    └── experiments/
```

## Piano di lavoro

Stato al 31 ott 2026: passi 1, 2, 3 e 4 **fatti** (numerazione aggiornata il 31 ott: il generatore di scenari è diventato il passo 4, il cancello il 5).
- Passo 2: run di riferimento `runs/run_20261024_192627`.
- Passo 3: `cate/coverage.py` verificato (311 celle, 0 differenze); `sim.for_scenario(domanda, soglie)` riusa i tempi.
- Passo 4: `cate/config.py` + `cate/scenarios.py` (comandi `genera`, `verifica-domanda`, `verifica-oracolo`,
  `oracolo <id>`); 1.000 scenari + REF in `cate/data/scenarios/` (700/150/150); verifiche superate (domanda identica
  byte per byte con seed 118; oracolo su REF identico al riferimento).
Passo 5 (cancello) **eseguito il 2 nov** sui primi 10 scenari di validation (`cate/planner.py`, `cate/models/`,
`cate/experiments/gate.py`; risultati in `cate/results/gate/`). Distanza media dall'oracolo: greedy 1,43 punti,
greedy + scambi 0,60 punti (mediana 0,08; 5 scenari su 10 all'ottimo). Tempi: greedy 0,01–0,06 s contro 0,6–2,2 s
del solver. Limiti noti del planner: con budget stretto il criterio "solo guadagno" spende male (S0037, S0038) e gli
scambi non cambiano il tipo di mezzo; con pochi medici e soglie strette la scelta miope delle basi pesa (S0030).
Esteso il 2 nov ai **150 scenari di validation** (`cate/results/gate_val150/`): distanza media greedy 1,22 punti,
greedy + scambi **0,49** (mediana 0,26; 90° percentile 1,09; massimo 4,59); 88% degli scenari entro 1 punto.
Il punto debole è il **budget sotto i 6 M€** (con scambi: 1,53 fino a 3 M€, 0,96 tra 3 e 6 M€; sopra i 6 M€ come
senza budget, circa 0,3). Possibili miglioramenti del planner, da valutare su validation e mai sul test: criterio
guadagno/costo con budget stretto, scambi che cambiano anche il tipo di mezzo. Esito del cancello da confermare con
la tutor (proposta: superato).
Riferimenti bassi (3 nov, `cate/experiments/baselines.py`, risultati in `cate/results/gate_val150/baselines_*`):
flotta attuale ferma 76,6% di copertura media, piano casuale ammissibile 77,2%, greedy + scambi 91,0%, oracolo 91,4%.
Quota del miglioramento recuperata, (metodo − flotta) / (oracolo − flotta), nei 115 scenari dove la flotta attuale
è ammissibile: greedy + scambi 97,3% complessiva (mediana 98,6%). In 35 scenari la flotta attuale non è ammissibile
(richiede 66 medici). Da riportare sempre insieme alla distanza assoluta dall'oracolo.
Passo 7, **prova pilota** (3 nov, 20 scenari di train; `cate/features.py`, `cate/dataset.py`,
`cate/experiments/pilot_cate.py`; dati in `cate/data/cate_pilot/`, risultati in `cate/results/pilot_cate/`):
7.800 righe in 4,1 s (stima 1.000 scenari: 390.000 righe, ~3,5 min, ~22 MB); tutti i controlli superati.
Emerso dal pilota:
- **ordine fisso degli effetti**: nello stesso comune τ AUTO_MED ≥ τ AMB_ALS ≥ τ CMR ≥ τ AMB_ILS ≥ 0 (velocità e
  medico); il tipo da scegliere dipende da medici, budget e costi. ALS e CMR hanno effetto identico nell'80% delle righe
  non nulle; correlazioni tra bracci 0,92–0,997 per costruzione: il vantaggio del multi-task va misurato sul PEHE;
- **covariate quasi sufficienti**: τ CMR si ricava esattamente da domanda raggiungibile × quota scoperta. Random forest
  per braccio: R² 0,92–0,98 con tutte le covariate, 0,60–0,80 senza le quote di copertura. Il dataset conserva tutte le
  colonne; quali covariate usare nei modelli ("pronte" o "grezze") è da decidere con la tutor;
- **difetto negli stati del piano**: nel 53% degli stati restano < 6 medici e la sequenza casuale aggiunge solo ILS
  (media 12,8, fino a 65); ~58% dei sorteggi su AUTO_MED e CMR cade su bracci non ammissibili. **Da correggere prima
  del dataset completo**: tagliare la sequenza in base alle risorse usate (es. quota di medici e budget da usare
  estratta a caso), non al numero di mezzi; ripetere il pilota e verificare ammissibilità e composizione degli stati.
Impostazione della tesi (da confermare con la tutor): la calcolatrice degli effetti veri è già veloce e il greedy con
effetti veri recupera il 97%; l'obiettivo è **valutare quanto bene un modello CATE multi-task impara gli effetti**,
con effetti veri e oracolo come metro.
Pilota **v3** (3 nov): ILS esistenti già piazzate estratte da 0 a 6 (uniforme) + quota casuale di medici e budget sugli
altri mezzi; finché restano ILS esistenti non se ne acquistano. Distribuzione delle ILS equilibrata, effetto medio ILS
tornato a 202, controlli superati (stima 1.000 scenari: 390.000 righe, ~2,6 min, ~24 MB). **Problema aperto**: gli stati
hanno copertura più bassa dei passi del greedy (mediana 66% contro 85%; nel 72% dei passi il greedy supera tutti gli
stati dello scenario), perché le basi sono casuali. Proposta: per una parte degli stati scegliere i mezzi con
probabilità legata al guadagno (stati casuali ma più vicini al greedy; il sorteggio di W resta indipendente, RCT valido).
Pilota **v4** (4 nov): 4 bracci (propensity 1/4); K = 10 stati per scenario, 5 come la v3 e 5 **guidati** (probabilità
di un mezzo ∝ guadagno^8, potenza scelta su 20 scenari di train). Passi del greedy sopra tutti gli stati: 70,6% → 40,1%;
passi con uno stato vicino: 5,5% → 63,3%. Resta poco coperta la fascia 90–100% (36% dei passi del greedy, 9% degli stati).
Stima completa: 780.000 righe, ~3,9 min, ~34 MB. Confronto con il greedy: `python -m cate.experiments.greedy_overlap`.
**Covariate**: senza le quote di copertura la random forest crolla sugli stati guidati (R² 0,25–0,40; ILS −1,65), con le
quote τ CMR è ricavabile esattamente. Proposta da provare (pilota v5): sostituire le covariate "entro le soglie del
mezzo" con **anelli di tempo fissi** dalla base (domanda e quota già coperta, con e senza medico, entro 5/10/15/20/30/45
minuti, per codice), così il modello riceve lo stato della copertura ma deve imparare l'effetto di soglie, velocità e medico.
**grf senza controllo**: `multi_arm_causal_forest` stima τ_k(x) = E[Y(k) − Y(1) | X] rispetto al primo livello di W.
Per avere i guadagni assoluti: passare W.hat = 1/4 noto, poi μ_rif(x) = Ŷ(x) − ¼ Σ_k τ_k(x) e μ_k(x) = μ_rif(x) + τ_k(x).
Alternativa: righe di controllo con esito zero solo per grf. Da confermare con la tutor.
Pilota **v5** (4 nov): covariate ad **anelli di tempo** cumulativi (5, 10, 15, 20, 30, 45, 60 minuti di strada pura) per
codice: domanda, quota coperta da un mezzo qualsiasi, quota coperta da un mezzo con medico (copertura reale dello
stato). Insiemi: **A** attuali con quote (35 colonne), **B** senza quote (27), **C** anelli + parametri di scenario +
risorse residue + n_{tipo}, t_doc_min, t_any_min, t_near_mean, fasce, lat/lon (107). Random forest R² con C 0,90–0,93
(stati guidati 0,89–0,92; B crollava fino a −1,65); nessun effetto ricavabile esattamente da C (13–20% delle righe con
effetto > 0 sì, quando la domanda scoperta è uguale nei due anelli attorno alla zona del mezzo). La "regola del punto
medio" tra due anelli, senza apprendimento, dà già R² 0,81–0,89: da usare come riferimento senza apprendimento.
Anello a 60 min tenuto (peso < 0,2% dell'effetto, ma ogni zona raggiungibile resta dentro gli anelli).
**Decisione proposta (da confermare con la tutor): C insieme principale per i modelli, A riferimento alto**; il dataset
conserva tutte le colonne. Dataset completo stimato: 780.000 righe, ~4,2 min, ~188 MB (valutare float32).
**Passi 7 e 8 fatti (5 nov).** Dataset completo: 780.000 righe, 7,6 min, 131 MB di parquet; covariate in float32,
effetti e Y in float64; controlli superati (1.000 righe ricalcolate da zero, differenza massima 4e-12; identico al pilota
sulle righe in comune). Rigenerato in una copia pulita del commit `a025525`: parquet identici byte per byte, quindi
i risultati del passo 8 restano validi; meta.json e DATASHEET.md riportano ora la versione `a025525`.
Passo 8 (solo train e validation; il test non è stato letto): bracci bilanciati (136.500 righe per braccio in train,
195 per braccio in ogni scenario; SMD massima 0,013 train, 0,033 validation, 0,049 nei sottogruppi). Quota di esiti nulli:
AUTO_MED 14,8%, ALS 17,7%, ILS 73,3% (86% sugli stati guidati), CMR 18,2%; nel 23,2% delle righe nessun braccio guadagna.
Validation con 700 scenari (R² / riduzione PEHE rispetto alla media): punto medio 0,85–0,87 / 61–64%; **C 0,959–0,967 /
80–82%**; A 0,957–0,998 / 79–96%. A vince su ALS, ILS e CMR perché quegli effetti si ricavano dalle sue colonne (tempi
senza fattore di velocità), ma su AUTO_MED (velocità 0,90) C lo supera: conferma che il vantaggio di A è la scorciatoia.
Stati guidati: C 0,958–0,966. Il singolo scenario peggiore può avere R² basso (C su ILS guidati 0,297, dove l'effetto è
quasi sempre nullo), mediane alte. Punto medio sovrastima l'effetto medio (+19/+75 chiamate), foreste entro ±5.
Curva (14/50/100/350/700 scenari, una sola estrazione annidata, senza barre d'errore): C da 0,87–0,90 a 0,96–0,97,
PEHE −40% da 14 a 700 e −6% da 350 a 700; nessun plateau, ma ogni raddoppio rende meno. Random forest 300 alberi
addestrata a gruppi di 30 per la RAM (PC con ~6 GB).
**Planner sui budget stretti (5 nov, `cate/experiments/planner_variants.py`, risultati in `cate/results/planner_varianti/`).**
Due modifiche: (1) criterio guadagno/costo nel greedy, solo con limite di budget; (2) scambi che cambiano tipo di mezzo
(gli ILS esistenti cambiano solo base; a copertura uguale si accetta lo scambio che risparmia; le risorse liberate
possono aggiungere mezzi). Con effetti veri sui 150 scenari di validation del cancello (distanza dal solver / quota del
miglioramento recuperata): attuale 0,487 / 97,3%; **insieme 0,339 / 98,2%**; sotto 6 M€ da 1,247 / 89,6% a 0,726 / 94,6%;
oltre 6 M€ da 0,294 a 0,161. Miglioramento medio dell'insieme +0,148 punti (IC 95% 0,052–0,253; 46 scenari meglio, 19
peggio, il peggiore S0792 da 0 a 1,46). Il solo guadagno/costo peggiora sopra i 6 M€ (sostituisce troppe AUTO_MED con
ALS). Limiti: varianti scelte sugli stessi scenari su cui sono valutate (numeri un po' ottimistici); con effetti stimati
il rapporto guadagno/costo divide stime rumorose, da riverificare con i modelli. Senza limite di budget gli scambi di tipo
riducono il budget usato da 5,73 a 5,37 M€ di media a parità di copertura.
**Planner fissato (5 nov): "insieme" è il predefinito e da qui in poi non si modifica più** (scelto prima di vedere i
risultati dei modelli). Punto d'ingresso `build_plan(cat, effects, limits, planner=...)`, predefinito
`cfg.PLANNER_DEFAULT = "insieme"`; la versione precedente si seleziona con `planner="attuale"` (`gate.py --planner attuale`
riproduce esattamente `gate_val150`). `greedy_plan` non ha più un criterio predefinito: va indicato ogni volta
(`greedy_overlap.py` usa `"gain"`). Nuovo riferimento del cancello: `cate/results/gate_val150_insieme/` (`cfg.GATE_REF_DIR`;
`gate_val150` e `gate` restano intatti e `gate.py` non ci scrive più; `baselines.py` usa la nuova cartella). Sui 150 scenari
di validation: oracolo 91,44%, insieme 91,10% (distanza media 0,339, mediana 0,224, massimo 2,585, 93,3% degli scenari entro
1 punto), attuale 90,95%, piano casuale 77,22%, flotta attuale 76,61%; ~0,05 s per piano contro 0,83 s del solver. Il
cancello rilegge i run salvati in `oracle_runs` (`--riusa-oracolo`). Nella nuova tabella `cov_greedy` è il greedy per
guadagno/costo e `cov_swap` il piano finale; nuove colonne `n_type_changes`, `n_origin_changes`, `n_additions`.
Il dataset non usa il planner (`dataset.py` importa solo `random_partial_state` e `is_admissible`): rigenerato, hash identici.
**R, grf e arrow installati** sul PC (5 nov, verificati da Claude Code). Nel venv non ci sono econml e rpy2: grf si usa da R (Rscript), scambiando i dati in parquet.
**Passo 9a, prima prova grf (5 nov; `cate/models/causal_forest.py`, `cate/models/causal_forest.R`,
`cate/experiments/grf_effects.py`, `cate/results/grf/`).** `multi_arm_causal_forest`, covariate C, W.hat = 1/4,
clusters = scenario, guadagni assoluti ricostruiti (μ_rif = Ŷ − ¼ Σ τ_k; nessun braccio di controllo, come da tutor).
350 scenari di train, 200 alberi causali, 50 per Ŷ. R² su validation: grf 0,932–0,951, RF C (stessi 350 scenari)
0,954–0,962, punto medio 0,846–0,867; PEHE di grf +12–21% rispetto alla RF (+13–33% sugli stati guidati, peggio su ILS).
Ricostruzione coerente (media dei μ_k = Ŷ; contrasti medi doppiamente robusti uguali ai veri). Debolezze: il livello viene
da Ŷ (R² 0,957), i contrasti per riga sono poco precisi (R² 0,39 ALS−AUTO_MED, 0,44 CMR−AUTO_MED, 0,89 ILS−AUTO_MED);
34,7% dei μ di ILS < 0 (il vero non lo è mai). 50 → 200 alberi per Ŷ: +0,003–0,016 di R²; alberi causali 200 → 800:
~+0,001. Ipotesi sul distacco (non verificata): Y senza rumore casuale, mentre honesty dimezza i dati usati per le foglie.
Costo stimato sul train intero: 12–15 min, 4,4–4,6 GB di picco in un colpo solo (PC 5,9 GB, ~2,5 liberi): allenare a
gruppi di alberi.
Prossimo: grf sul train intero, poi passo 9b (planner fissato con le stime di grf sui 150 scenari di validation).
**Costi** (tutor, 4 nov): si fa anche il confronto economico. Serve un oracolo in due fasi (copertura massima, poi
piano meno costoso a parità di copertura), senza modificare `allocator_cp_sat.py`. Da preparare prima del confronto finale.
I costi dell'oracolo non sono confrontabili (con `lambda_cost` = 0 compra mezzi inutili; `--objective min_cost` non ha effetto).

Ogni passo produce un risultato verificabile. Il **passo 5 è un cancello**: si costruiscono i modelli
solo se il greedy con gli effetti veri arriva abbastanza vicino all'oracolo.

1. **Domande alla tutor**: fatte il 31 ott (vedi "Indicazioni della tutor"). La domanda è sintetica (confermato dagli
   script). Restano da chiarire: soglie per comune o globali, e i punti in "Decisioni aperte".
2. **Configurazione congelata e riferimento** (`cate/config.py`): obiettivo, `lambda_cost` (proposta 0),
   `doctor-cover strict`, `doctor-codes`, `bases`, staff per tipo, soglie. Lanciare l'oracolo sui dati reali:
   tempo, stato (`OPTIMAL`?), copertura per codice. Calcolare anche la copertura della **flotta attuale nelle
   posizioni attuali**, come termine di paragone.
3. **Simulatore di copertura** (`cate/coverage.py`): data una lista di (tipo, base) restituisce la copertura per
   comune e codice con **le stesse regole del solver** (domanda pesata, velocità per tipo, regola del medico strict).
   Test obbligatorio: sul piano scelto dall'oracolo deve dare la stessa copertura che riporta l'oracolo.
   Tutto il resto (Y, effetti veri, planner, confronto) si appoggia su questo modulo.
4. **Scenari** (`cate/scenarios.py` + `cate/config.py`). Gli scenari sono le covariate del trial emulato.
   Generati in automatico, quanti se ne vuole (default 1.000, configurabile), ognuno con il proprio seed.
   - **Fissi** (in `config.py`, dal run di riferimento): comuni, tempi OD, flotta attuale, basi potenziali, velocità,
     medici per mezzo (6), codici con medico ROSSO e GIALLO (`strict`), costi, `lambda_cost` = 0.
   - **Variabili** (range proposti, da mostrare alla tutor, tutti in `config.py`):
     medici totali interi 40–160 (rif. 120); infermieri totali 40–160 (rif. 120);
     budget: metà degli scenari senza limite (come il riferimento), metà uniforme 1–15 M€;
     soglie: un fattore unico 0,8–1,2 su 8/20/30/45 (per comune: decisione aperta);
     domanda: **rigenerata con lo stesso generatore di `dataset/build_severita_comuni.py`** con un seed diverso e
     totale missioni 15.000–25.000, così la fonte resta tracciata.
   - Verifiche obbligatorie: con seed 118 e 20.000 missioni il generatore riproduce esattamente i file attuali;
     lo scenario "riferimento" passato all'oracolo dà lo stesso risultato di `runs/run_20261024_192627`.
   - Uscite: tabella degli scenari (id, seed, parametri, split) e domanda per scenario, più una funzione che
     scrive una cartella dati compatibile con l'oracolo e il relativo comando, per lanciarlo su qualsiasi scenario.
   - Il simulatore di copertura deve poter usare domanda e soglie di uno scenario senza ricaricare i tempi OD.
   - Split **70 / 15 / 15 per scenario**, seed fisso.
5. **Prototipo e cancello** (`cate/planner.py` + `models/true_effects.py`): 10 scenari, greedy con effetti veri,
   confronto con l'oracolo. Se la distanza è piccola si prosegue; se è grande si discute con la tutor
   (planner migliore, ad esempio scambi locali dopo il greedy, oppure limite dichiarato).
6. **Formulazione scritta** per la tutor, con i numeri del prototipo: bracci, unità, X, Y, task MTL, ipotesi.
7. **Dataset CATE** (`cate/features.py`, `cate/dataset.py`), costruito come un RCT emulato.
   Unità = (scenario, stato del piano, base). Gli stati del piano (mezzi già piazzati) sono estratti **a caso**, non lungo una sequenza greedy: il greedy si usa solo per costruire il piano finale (passi 5 e 11). X: parametri dello scenario + caratteristiche della base nello stato
   attuale (domanda pesata raggiungibile entro ogni soglia per codice; quota già coperta, con e senza medico; tempo al
   mezzo con medico più vicino già attivo; fascia e soglie dei comuni vicini; lat/lon; budget e medici residui).
   W assegnato con **randomizzazione a blocchi** nello scenario (bracci bilanciati, propensity nota 1/4).
   Y dal simulatore; effetti veri `tau_k` di tutti i bracci (solo per la valutazione).
   Produce anche `cate/data/DATASHEET.md`: ogni colonna con significato, unità, origine (reale / sintetico / calcolato)
   e motivo; parametri, seed e data della versione.
8. **Controllo del dataset** (`cate/checks.py`):
   - bilanciamento: conteggi per braccio (attesi uguali); differenze medie standardizzate delle covariate tra bracci;
   - distribuzione degli esiti (quota di guadagni nulli per braccio);
   - **modello ad albero più semplice**: una random forest per braccio (T-learner) addestrata sul train, valutata su
     validation (R² sugli esiti, PEHE). Se non impara, si correggono dataset e caratteristiche prima di andare avanti.
9. **Baseline** (`models/causal_forest.py`): `multi_arm_causal_forest` di grf (script R; alternativa `econml`).
10. **Modello MTL** (`models/mtgp.py`): GP multi-task con coregionalizzazione (estensione multi-braccio di CMGP;
    GPyTorch, schema "Hadamard multitask"), su sottoinsieme o con GP sparso.
    **Piano B** se il GP non scala o non converge: rete multi-task con encoder condiviso e una testa per braccio
    (stile TARNet), che resta un modello CATE multi-task.
11. **Confronto finale** (`compare_oracle.py`), su **validation e test**, con più seed:

    | Metodo | Ruolo |
    | --- | --- |
    | Solver CP-SAT | oracolo, l'ottimo |
    | Greedy + effetti veri | limite superiore dell'approccio CATE |
    | Greedy + modello MTL | modello della tesi |
    | Greedy + causal forest / random forest | riferimenti ad albero |
    | Flotta attuale / piano casuale entro budget | limiti inferiori |

    Metriche sugli effetti: √PEHE per braccio, errore sull'effetto medio per braccio, accuratezza nella scelta del
    braccio migliore e regret, correlazione di rango (Spearman) tra effetti stimati e veri, calibrazione,
    copertura degli intervalli di confidenza (grf, GP). Metriche sul piano: scarto di copertura dall'oracolo
    (totale e per codice), costo e medici usati, quota di coppie (tipo, base) in comune con il solver, tempo di calcolo.
    Ablation sulle caratteristiche X.
12. **Integrazione nella web app:** in `allocator_v2.py` il blocco del modello diventa modello addestrato + planner.
    Bottone 2 da aggiungere:
    - `index_modular.html`, dentro `<div class="row run-actions">`:
      `<button class="btn" id="btnRun2"><i class="fa-solid fa-play"></i> Esegui algoritmo 2</button>`
    - `app.js`: `btnRun2.onclick = () => runAlgorithm({algo: 2})`; `runAlgorithm(opts = {})` aggiunge
      `body.algo = (opts.algo === 2) ? 2 : 1` prima del `fetch`.
    - `server.py`: `SCRIPT2 = BASE_DIR / "allocator_v2.py"`; in `build_cmd` lo script si sceglie da `p.get("algo")`;
      `has_flag(flag, script)` deve interrogare lo script giusto.

La scrittura della tesi (formulazione, metodologia) va avanti in parallelo, non tutta alla fine.

## Decisioni aperte (chiedere all'utente invece di assumere)

- L'unità è (scenario, stato, base) con lo scenario come insieme di covariate, oppure lo scenario intero? (ipotesi attuale: la prima)
- "Classi bilanciate" = bracci bilanciati? (ipotesi attuale: sì)
- Da dove viene il formato comune→comune di `od_time_min.csv`? Lo script OSRM produce sito→comune.

- L'uscita attesa è l'effetto per mezzo e luogo con piano costruito dopo? (ipotesi attuale: sì)
- Interazione tra basi: stato del piano in X + decisione sequenziale, o semplificazione dichiarata?
- Task MTL = un task per tipo di mezzo, o altra suddivisione (es. per codice)?
- PSAUT esclusi dai bracci?
- Y unico o uno per codice di gravità?
- I mezzi esistenti vanno tutti piazzati prima degli acquisti?
- Criterio del greedy: effetto oppure effetto/costo?

## Convenzioni

- Python, `numpy`/`pandas`, seed fissati e salvati in `config.py`. Interprete: `C:\Users\andre\Desktop\Ambulanze\venv\Scripts\python.exe`.
- Ogni dataset o risultato generato porta con sé seed, parametri, data e versione del codice.
- Fuori da git (`.gitignore` in `AmbulanzeASL`): `cate/data/oracle_inputs/` (si rigenera da `scenarios.py oracolo <id>`), `cate/results/oracle_runs/` (si rigenera rilanciando il solver, ore: l'utente ne tiene uno zip fuori dal repository), `__pycache__/` e i parquet grandi del dataset completo. Su git restano codice, meta.json, DATASHEET e CSV di riepilogo. GitHub rifiuta file sopra i 100 MB.
- **I commit git li fa l'utente.** Claude Code prepara solo `git add` e indica cosa committare. Un risultato generato prima del commit ha versione `-dirty` nei metadati (basta un qualsiasi file modificato nel repository, anche CLAUDE.md o `.idea`): se serve la versione esatta, si rigenera in una copia pulita del commit e si confrontano gli hash.
- Nessuna modifica a `allocator_cp_sat.py`; ogni modifica a `allocator_v2.py` solo dentro i marcatori.
- Dati generati in `cate/data/`, risultati in `cate/results/`, formato parquet.
- Ogni fase produce un risultato verificabile prima di passare alla successiva.
- Percorsi: l'utente è su Windows, usare `pathlib.Path`.
