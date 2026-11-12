# Proposta per il passo 10b: CMGP su molte più righe

Stato al 11 nov 2026, dopo il passo 10a. Niente è stato lanciato: tempi e RAM sono stime, ricavate dai tempi misurati del GP
esatto e da prove di velocità sul PC (kernel, accumulo KᵀK, Cholesky, soluzioni triangolari, con le dimensioni vere).

## Da dove si parte (passo 10a, validation)

| Righe di train | Tempo | Picco RAM | Valutazioni | R² AUTO_MED / ALS / ILS / CMR | PEHE AUTO_MED / ALS / ILS / CMR |
|---|---|---|---|---|---|
| 1.000 | 59 s | 0,86 GB | 513 | 0,868 / 0,872 / 0,709 / 0,858 | 215 / 187 / 155 / 191 |
| 3.000 | 20 min | 0,86 GB | 1.022 | 0,941 / 0,944 / 0,858 / 0,942 | 143 / 124 / 108 / 122 |
| 6.000 | 44 min | 1,09 GB | 375 | 0,923 / 0,926 / 0,835 / 0,925 | 165 / 142 / 117 / 138 |
| 6.000, iperparametri di 3.000 | ~1 min (nessuna ottimizzazione) | – | 1 | **0,948 / 0,952 / 0,885 / 0,950** | – |

Riferimenti sul train intero (546.000 righe): RF C 0,959–0,967, grf 0,944–0,962.

**Il punto che decide la proposta.** Da 3.000 a 6.000 righe il GP esatto peggiora, ma l'ottimizzatore non si è bloccato: sul
campione da 6.000 i suoi iperparametri hanno −log p(y) = −4.621, quelli di 3.000 −1.744, eppure prevedono meglio
(R² +0,025–0,050). Massimizzare la verosimiglianza marginale non sceglie gli iperparametri migliori per la previsione:
con 6.000 righe 83 covariate su 107 vanno alla lunghezza massima (spente) e il rumore di ILS va al limite inferiore (73% di
zeri esatti in Y). Ipotesi, non verificata: il kernel unico (ICM) deve spiegare insieme ILS, quasi sempre a zero, e gli altri
bracci, e la verosimiglianza premia il modello che riproduce esattamente gli zeri. Quindi nel 10b gli iperparametri si
scelgono **con validazione incrociata per scenario sul train**, non solo con la verosimiglianza, e la versione con due kernel
va provata prima di scalare.

## Tre pezzi, nell'ordine proposto

### 1. Scelta degli iperparametri (prerequisito, economico)

Candidati: GP esatti già addestrati (ICM 1.000, 3.000, 6.000), più 2–3 GP esatti su altri campioni disgiunti da 3.000 righe e
l'LMC a rango 2 (pezzo 3). Ogni candidato si valuta con 5 fold per scenario sul train: GP esatto con iperparametri fissi su
6.000 righe dei fold di addestramento, previsione di ~20.000 righe del fold tenuto fuori, errore quadratico contro Y.

- Tempo: un Cholesky da 6.000 (1,4 s) più la previsione (~3 s) per fold e candidato, quindi pochi minuti per 10 candidati;
  i 2–3 GP esatti in più da 3.000 righe costano ~20 min ciascuno.
- RAM: < 1 GB.

### 2a. Previsione sparsa con punti rappresentativi (proposta principale)

Iperparametri fissi (dal pezzo 1), tutte le 546.000 righe del train. Approssimazione a punti rappresentativi (inducing points):
m punti scelti con k-means sulle covariate scalate per le lunghezze del kernel, m/4 per braccio. Media a posteriori DTC/VFE
(e FITC come variante, con la correzione della diagonale). Il conto si fa a blocchi di 4.000 righe: in memoria restano solo
matrici m×m, mai n×m intera.

| m | Tempo (DTC) | Tempo (FITC) | RAM di picco |
|---|---|---|---|
| 2.000 | ~3 min | ~4 min | ~0,5 GB |
| 4.000 | ~5 min | ~8 min | ~0,8 GB |
| 8.000 | ~12 min | ~22 min | ~2,1 GB (al limite: ~2,4 GB liberi oggi) |

Più k-means (1–3 min) e lettura dei dati (~0,25 GB in float32). Misure: con m = 4.000, 1,1 s per blocco per KᵀK, 0,26 s per il
kernel, 1,0 s per la soluzione triangolare di FITC. Con l'LMC a rango 2 il kernel raddoppia (+0,3 s per blocco), l'accumulo no.

Vantaggi: usa tutti i dati a un costo basso; con m grande la media converge al GP esatto con gli stessi iperparametri.
Rischi: i punti rappresentativi possono non coprire bene gli stati rari (fascia 90–100% di copertura, ILS guidati); gli
iperparametri restano quelli di un campione piccolo.

Ottimizzare gli iperparametri anche sul limite variazionale (Titsias) con tutte le righe costerebbe ~3–4 min per valutazione
con m = 2.000, cioè 5–20 ore per 100–300 valutazioni: **sconsigliato** sul PC. L'alternativa sarebbe SVGP a mini-batch, che
richiede GPyTorch (quindi torch, pacchetto pesante da installare).

### 2b. Combinazione di GP su sottoinsiemi (riferimento, da fare se 2a non basta)

Il train si divide in sottoinsiemi disgiunti, ognuno da tutti i 700 scenari (stesso campionamento del 10a); un GP esatto per
sottoinsieme con gli iperparametri fissi del pezzo 1; previsioni unite.

| Esperti | Solo media (media semplice) | Con varianze (rBCM o gPoE pesati) | RAM di picco |
|---|---|---|---|
| 91 × 6.000 righe | ~20 min | ~2,5 ore | ~0,8 GB |
| 182 × 3.000 righe | ~17 min | ~1,6 ore | ~0,4 GB |

Misure: Cholesky 1,4 s (6.000) e 0,2 s (3.000); varianza per 2.000 righe di validation 1,5 s e 0,4 s. Limite noto: ogni esperto
vede solo 3.000–6.000 righe, e la media di esperti riduce la varianza ma non la distorsione: è improbabile che arrivi alla RF
sul train intero. Serve come confronto per 2a, non come metodo principale.

### 3. LMC a rango 2, come l'originale di Alaa

k = B₁ ∘ RBF₁(ℓ¹) + B₂ ∘ RBF₂(ℓ²): due insiemi di 107 lunghezze, due matrici 4×4, 238 parametri invece di 125. Inizializzazione
dalla soluzione ICM (primo kernel) più un secondo kernel con lunghezze più corte, in modo analogo al codice di Alaa. Il codice
del 10a si estende con un secondo passaggio sul kernel nel calcolo del gradiente (stesse due matrici n×n in memoria).

| Righe | Tempo stimato | RAM di picco |
|---|---|---|
| 3.000 | ~35–45 min (≈1,4 s per valutazione, 1.500–2.000 valutazioni) | ~0,9 GB |
| 6.000 | ~1,5–2 ore (≈9 s per valutazione, 600–800 valutazioni) | ~1,1 GB |

Perché provarlo: B correla ILS con gli altri bracci solo per ~0,5 (contro 0,97–0,998 tra AUTO_MED, ALS e CMR); un secondo
kernel con lunghezze proprie può spiegare la parte di ILS senza costringere tutti i bracci alle stesse lunghezze, cioè proprio
la causa ipotizzata del peggioramento da 3.000 a 6.000. Il numero di valutazioni è l'incognita principale.

## Sequenza proposta e costo totale

1. LMC a rango 2 esatto su 3.000 righe (~40 min) e 2–3 ICM su campioni da 3.000 disgiunti (~1 ora): candidati.
2. Scelta degli iperparametri con validazione incrociata per scenario sul train (minuti).
3. Previsione sparsa su tutte le 546.000 righe con m = 2.000 e 4.000, DTC e FITC (~20 min in tutto), con il kernel scelto.
4. Solo se serve: esperti 182 × 3.000, solo media (~17 min).
5. Valutazione su validation come nel 10a (R², PEHE, contrasti, scelta per guadagno e per guadagno/costo, stime sugli zeri),
   contro RF e grf sul train intero.

Totale ~2,5–3 ore di calcolo, sempre sotto 1 GB di RAM tranne m = 8.000. Test, planner e `allocator_cp_sat.py` invariati.

## Da decidere

- Scegliere gli iperparametri con la validazione incrociata sul train si allontana dall'originale di Alaa, dove sono a massima
  verosimiglianza. Proposta: riportare entrambi, verosimiglianza come metodo dichiarato e CV come correzione motivata dal
  risultato del 10a.
- Un minimo per il rumore di ILS (per esempio l'1% della varianza del braccio) è un'alternativa più semplice alla CV, ma è una
  scelta a mano.
