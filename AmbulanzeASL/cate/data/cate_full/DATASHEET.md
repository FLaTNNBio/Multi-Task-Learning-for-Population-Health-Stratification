# DATASHEET — Dataset CATE

*File generato automaticamente da `cate/dataset.py`: non modificarlo a mano.*

- **Creato:** 2026-11-04T22:29:48
- **Versione del codice:** 0e09233-dirty
- **Scenari:** 1000 (train 700, val 150, test 150); **stati per scenario (K):** 10; **basi:** 78; **righe:** 780000
- **Seed:** stati 20261104, W 20261105
- **File:** `dataset_train.parquet` 91.4 MB, `dataset_val.parquet` 20.0 MB, `dataset_test.parquet` 19.7 MB. Si rigenerano con `python -m cate.dataset genera --completo`.
- **Tipi:** covariate in float32 (errore massimo della conversione 3.91e-04); effetti tau e Y in float64.

## Come leggerlo

Ogni riga è un'unità (scenario, stato del piano, base candidata). La domanda è **sintetica** e la fascia di gravità è estratta a caso: i risultati vanno presentati come dati plausibili, non come stima della domanda reale. Tempi OD ed elenco dei comuni vengono da dati reali o modellati su rete reale.

Gli stati del piano: PSAUT fissi e risorse degli ILS esistenti riservate; numero uniforme di ILS esistenti da 0 a 6 in basi a caso; quota uniforme tra 0 e 1 di medici e budget disponibili; altri mezzi casuali tra gli ammissibili finché una delle due risorse raggiunge la quota o i medici residui non bastano per un altro mezzo. ILS aggiuntivi solo con tutti gli ILS esistenti piazzati. Metà degli stati è uniforme; nell'altra metà (guidati) basi e mezzi si estraggono con probabilità proporzionale a guadagno ** 8.0, fermandosi se nessun mezzo guadagna. Uno stato può quindi non avere ancora piazzato tutti gli ILS obbligatori. Quota e ILS estratti sono in `states.parquet` (`quota_risorse`, `ils_esistenti`); non sono covariate, ma `n_AMB_ILS` conta gli ILS presenti.

Non c'è un braccio di controllo: non aggiungere un mezzo copre zero chiamate in più per costruzione, quindi Y è già l'effetto del braccio sorteggiato.

Le soglie sono quelle globali dell'oracolo. A parità di base gli effetti sono ordinati per costruzione (AUTO_MED ≥ AMB_ALS ≥ CMR ≥ AMB_ILS), per velocità e regola del medico.

Anelli di tempo (`ring_*`): cumulativi a 5, 10, 15, 20, 30, 45, 60 minuti dalla base. I confini usano i tempi OD puri, senza velocità e senza soglie; le quote dicono quanta domanda dell'anello è già coperta nello stato, quindi con la velocità dei mezzi piazzati e le soglie dello scenario.

Il dataset conserva tutte le covariate; il modello ne usa un insieme: `tutte` 35 colonne; `senza quote di copertura` 27 colonne; `anelli` 107 colonne (elenco in `cate/features.py`, `FEATURE_SETS`).

## Identificativi, trattamento ed esito

| colonna | significato | unita | origine | motivo |
| --- | --- | --- | --- | --- |
| scenario_id | Identificativo dello scenario: è il blocco della randomizzazione e l'unità dello split | testo | generato | Lo split si fa per scenario, mai per riga |
| state_id | Numero dello stato del piano nello scenario | intero | generato | Con scenario e base identifica l'unità |
| state_kind | Come è stato estratto lo stato: uniforme o guidato dal guadagno | testo | generato | Non è una covariata: serve a valutare i due tipi di stato separatamente |
| base | Comune base candidato | testo | reale: elenco comuni | Con scenario e stato identifica l'unità |
| W | Braccio sorteggiato (0 AUTO_MED, 1 AMB_ALS, 2 AMB_ILS, 3 CMR) | intero | sorteggio a blocchi nello scenario, propensity 0.25, indipendente dagli stati | Trattamento dell'RCT emulato |
| W_arm | Nome del braccio sorteggiato | testo | derivato da W | Leggibilità |
| Y | Esito osservato: tau del braccio sorteggiato | chiamate pesate | calcolato con il simulatore | L'unico esito che i modelli vedono in training |

## Effetti veri

| colonna | significato | unita | origine | motivo |
| --- | --- | --- | --- | --- |
| tau_AUTO_MED | Chiamate pesate coperte in più mettendo AUTO_MED nella base, con la regola del medico del solver | chiamate pesate | calcolato con il simulatore | Effetto vero, solo per la valutazione: nessun modello lo vede in training |
| tau_AMB_ALS | Chiamate pesate coperte in più mettendo AMB_ALS nella base, con la regola del medico del solver | chiamate pesate | calcolato con il simulatore | Effetto vero, solo per la valutazione: nessun modello lo vede in training |
| tau_AMB_ILS | Chiamate pesate coperte in più mettendo AMB_ILS nella base, con la regola del medico del solver | chiamate pesate | calcolato con il simulatore | Effetto vero, solo per la valutazione: nessun modello lo vede in training |
| tau_CMR | Chiamate pesate coperte in più mettendo CMR nella base, con la regola del medico del solver | chiamate pesate | calcolato con il simulatore | Effetto vero, solo per la valutazione: nessun modello lo vede in training |

## Ammissibilità

| colonna | significato | unita | origine | motivo |
| --- | --- | --- | --- | --- |
| adm_AUTO_MED | True se AUTO_MED si può mettere nella base in questo stato, con le stesse regole del greedy | booleano | calcolato dallo stato | Usato dal planner; il sorteggio di W non ne tiene conto |
| adm_AMB_ALS | True se AMB_ALS si può mettere nella base in questo stato, con le stesse regole del greedy | booleano | calcolato dallo stato | Usato dal planner; il sorteggio di W non ne tiene conto |
| adm_AMB_ILS | True se AMB_ILS si può mettere nella base in questo stato, con le stesse regole del greedy | booleano | calcolato dallo stato | Usato dal planner; il sorteggio di W non ne tiene conto |
| adm_CMR | True se CMR si può mettere nella base in questo stato, con le stesse regole del greedy | booleano | calcolato dallo stato | Usato dal planner; il sorteggio di W non ne tiene conto |

## Covariate X

| colonna | significato | unita | origine | motivo |
| --- | --- | --- | --- | --- |
| doctors_total | Medici totali dello scenario | persone | scenario (parametro campionato) | La risorsa che limita i mezzi con medico |
| nurses_total | Infermieri totali dello scenario | persone | scenario (parametro campionato) | La risorsa che limita ILS e ALS |
| has_budget | 1 se lo scenario ha un limite di budget | 0/1 | scenario (parametro campionato) | Distingue gli scenari senza limite dal valore fittizio di budget |
| budget_total_cap | Budget, pari a 15,000,000 € se non c'è limite | € | scenario (parametro campionato) | La risorsa che limita gli acquisti |
| total_missions | Missioni totali dello scenario | missioni | scenario (parametro campionato), domanda sintetica | Scala della domanda |
| T_ROSSO | Soglia globale per il codice ROSSO | minuti | calcolato: soglia di riferimento × fattore di scenario | Decide quali comuni si raggiungono in tempo |
| T_GIALLO | Soglia globale per il codice GIALLO | minuti | calcolato: soglia di riferimento × fattore di scenario | Decide quali comuni si raggiungono in tempo |
| T_VERDE | Soglia globale per il codice VERDE | minuti | calcolato: soglia di riferimento × fattore di scenario | Decide quali comuni si raggiungono in tempo |
| T_BIANCO | Soglia globale per il codice BIANCO | minuti | calcolato: soglia di riferimento × fattore di scenario | Decide quali comuni si raggiungono in tempo |
| doctors_left | Medici residui nello stato del piano | persone | calcolato dallo stato | Dice se un mezzo con medico è ancora possibile |
| nurses_left | Infermieri residui, con quelli degli ILS esistenti già riservati | persone | calcolato dallo stato | Dice se un mezzo con infermieri è ancora possibile |
| budget_left_cap | Budget residuo, al massimo 15,000,000 €, con il costo degli ILS esistenti già riservato | € | calcolato dallo stato | Dice quali mezzi sono ancora acquistabili |
| n_AUTO_MED | Mezzi AUTO_MED già nel piano | mezzi | calcolato dallo stato (estratto a caso) | Descrive lo stato: il valore di un mezzo dipende da quelli già presenti |
| n_AMB_ALS | Mezzi AMB_ALS già nel piano | mezzi | calcolato dallo stato (estratto a caso) | Descrive lo stato: il valore di un mezzo dipende da quelli già presenti |
| n_AMB_ILS | Mezzi AMB_ILS già nel piano | mezzi | calcolato dallo stato (estratto a caso) | Descrive lo stato: il valore di un mezzo dipende da quelli già presenti |
| n_CMR | Mezzi CMR già nel piano | mezzi | calcolato dallo stato (estratto a caso) | Descrive lo stato: il valore di un mezzo dipende da quelli già presenti |
| dem_reach_ROSSO | Domanda pesata del codice ROSSO entro soglia dalla base, con tempi OD senza fattore di velocità | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM) | Quanta domanda può servire un mezzo in questa base |
| dem_reach_GIALLO | Domanda pesata del codice GIALLO entro soglia dalla base, con tempi OD senza fattore di velocità | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM) | Quanta domanda può servire un mezzo in questa base |
| dem_reach_VERDE | Domanda pesata del codice VERDE entro soglia dalla base, con tempi OD senza fattore di velocità | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM) | Quanta domanda può servire un mezzo in questa base |
| dem_reach_BIANCO | Domanda pesata del codice BIANCO entro soglia dalla base, con tempi OD senza fattore di velocità | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM) | Quanta domanda può servire un mezzo in questa base |
| quota_doc_ROSSO | Quota di dem_reach_ROSSO già raggiunta da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già coperta secondo la regola del medico |
| quota_doc_GIALLO | Quota di dem_reach_GIALLO già raggiunta da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già coperta secondo la regola del medico |
| quota_doc_VERDE | Quota di dem_reach_VERDE già raggiunta da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già coperta secondo la regola del medico |
| quota_doc_BIANCO | Quota di dem_reach_BIANCO già raggiunta da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già coperta secondo la regola del medico |
| quota_any_ROSSO | Quota di dem_reach_ROSSO già raggiunta da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già coperta senza medico |
| quota_any_GIALLO | Quota di dem_reach_GIALLO già raggiunta da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già coperta senza medico |
| quota_any_VERDE | Quota di dem_reach_VERDE già raggiunta da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già coperta senza medico |
| quota_any_BIANCO | Quota di dem_reach_BIANCO già raggiunta da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già coperta senza medico |
| t_doc_min | Tempo verso la base del mezzo con medico attivo più vicino | minuti | calcolato: stato + tempi OD (OSRM) | Misura quanto la zona è già servita |
| t_any_min | Tempo verso la base del mezzo attivo più vicino | minuti | calcolato: stato + tempi OD (OSRM) | Misura quanto la zona è già servita |
| t_near_mean | Tempo medio dalla base ai 5 comuni più vicini | minuti | reale-modellato: tempi OD (OSRM) | Posizione della base nella rete stradale |
| tier_base | Fascia di gravità del comune base (0 BASSA, 1 MEDIA, 2 ALTA) | ordinale | sintetico: estratta a caso nello scenario | La fascia determina il peso della domanda |
| tier_near_alta | Quota di domanda pesata in comuni ALTA entro la soglia VERDE dalla base | frazione 0-1 | sintetico (derivato) | Gravità della zona attorno alla base |
| lat | Latitudine del comune base | gradi | reale: centroide Nominatim | Posizione geografica |
| lon | Longitudine del comune base | gradi | reale: centroide Nominatim | Posizione geografica |
| ring_dem_5_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 5 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_5_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 5 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_5_VERDE | Domanda pesata del codice VERDE nei comuni entro 5 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_5_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 5 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_5_ROSSO | Quota di ring_dem_5_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_5_GIALLO | Quota di ring_dem_5_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_5_VERDE | Quota di ring_dem_5_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_5_BIANCO | Quota di ring_dem_5_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_5_ROSSO | Quota di ring_dem_5_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_5_GIALLO | Quota di ring_dem_5_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_5_VERDE | Quota di ring_dem_5_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_5_BIANCO | Quota di ring_dem_5_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_dem_10_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 10 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_10_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 10 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_10_VERDE | Domanda pesata del codice VERDE nei comuni entro 10 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_10_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 10 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_10_ROSSO | Quota di ring_dem_10_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_10_GIALLO | Quota di ring_dem_10_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_10_VERDE | Quota di ring_dem_10_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_10_BIANCO | Quota di ring_dem_10_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_10_ROSSO | Quota di ring_dem_10_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_10_GIALLO | Quota di ring_dem_10_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_10_VERDE | Quota di ring_dem_10_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_10_BIANCO | Quota di ring_dem_10_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_dem_15_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 15 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_15_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 15 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_15_VERDE | Domanda pesata del codice VERDE nei comuni entro 15 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_15_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 15 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_15_ROSSO | Quota di ring_dem_15_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_15_GIALLO | Quota di ring_dem_15_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_15_VERDE | Quota di ring_dem_15_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_15_BIANCO | Quota di ring_dem_15_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_15_ROSSO | Quota di ring_dem_15_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_15_GIALLO | Quota di ring_dem_15_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_15_VERDE | Quota di ring_dem_15_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_15_BIANCO | Quota di ring_dem_15_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_dem_20_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 20 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_20_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 20 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_20_VERDE | Domanda pesata del codice VERDE nei comuni entro 20 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_20_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 20 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_20_ROSSO | Quota di ring_dem_20_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_20_GIALLO | Quota di ring_dem_20_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_20_VERDE | Quota di ring_dem_20_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_20_BIANCO | Quota di ring_dem_20_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_20_ROSSO | Quota di ring_dem_20_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_20_GIALLO | Quota di ring_dem_20_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_20_VERDE | Quota di ring_dem_20_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_20_BIANCO | Quota di ring_dem_20_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_dem_30_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 30 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_30_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 30 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_30_VERDE | Domanda pesata del codice VERDE nei comuni entro 30 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_30_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 30 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_30_ROSSO | Quota di ring_dem_30_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_30_GIALLO | Quota di ring_dem_30_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_30_VERDE | Quota di ring_dem_30_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_30_BIANCO | Quota di ring_dem_30_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_30_ROSSO | Quota di ring_dem_30_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_30_GIALLO | Quota di ring_dem_30_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_30_VERDE | Quota di ring_dem_30_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_30_BIANCO | Quota di ring_dem_30_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_dem_45_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 45 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_45_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 45 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_45_VERDE | Domanda pesata del codice VERDE nei comuni entro 45 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_45_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 45 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_45_ROSSO | Quota di ring_dem_45_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_45_GIALLO | Quota di ring_dem_45_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_45_VERDE | Quota di ring_dem_45_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_45_BIANCO | Quota di ring_dem_45_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_45_ROSSO | Quota di ring_dem_45_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_45_GIALLO | Quota di ring_dem_45_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_45_VERDE | Quota di ring_dem_45_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_45_BIANCO | Quota di ring_dem_45_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_dem_60_ROSSO | Domanda pesata del codice ROSSO nei comuni entro 60 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_60_GIALLO | Domanda pesata del codice GIALLO nei comuni entro 60 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_60_VERDE | Domanda pesata del codice VERDE nei comuni entro 60 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_dem_60_BIANCO | Domanda pesata del codice BIANCO nei comuni entro 60 minuti di strada dalla base | chiamate pesate | calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie | Dove sta la domanda attorno alla base |
| ring_any_60_ROSSO | Quota di ring_dem_60_ROSSO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_60_GIALLO | Quota di ring_dem_60_GIALLO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_60_VERDE | Quota di ring_dem_60_VERDE già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_any_60_BIANCO | Quota di ring_dem_60_BIANCO già coperta entro soglia da un mezzo qualsiasi | frazione 0-1 | calcolato dallo stato | Domanda già servita, senza regola del medico |
| ring_doc_60_ROSSO | Quota di ring_dem_60_ROSSO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_60_GIALLO | Quota di ring_dem_60_GIALLO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_60_VERDE | Quota di ring_dem_60_VERDE già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
| ring_doc_60_BIANCO | Quota di ring_dem_60_BIANCO già coperta entro soglia da un mezzo con medico | frazione 0-1 | calcolato dallo stato | Domanda già servita secondo la regola del medico |
