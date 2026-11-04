# -*- coding: utf-8 -*-
"""
cate/dataset.py — Dataset CATE costruito come un RCT emulato (passo 7 del CLAUDE.md).

Unità = (scenario, stato del piano, base candidata). Per ogni scenario si estraggono K stati a caso, metà uniformi e metà
guidati dal guadagno; per ogni unità si calcolano le covariate X, gli effetti veri tau di tutti i bracci con il simulatore
e il flag di ammissibilità di ogni braccio. W è sorteggiato a blocchi dentro lo scenario (propensity 1/4) tra tutti i
bracci, anche quelli non ammissibili, indipendentemente dagli stati; Y = tau[W]. Non c'è un braccio di controllo: il suo
esito è zero per costruzione. Gli effetti veri servono solo a valutare: nessun modello li vede in training.

Uscite nella cartella scelta: dataset.parquet, states.parquet, DATASHEET.md, meta.json.

Uso (dalla cartella AmbulanzeASL), per la prova pilota:
    python -m cate.dataset genera
    python -m cate.dataset verifica
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES, CoverageParams, CoverageSimulator
from cate.features import FEATURE_NAMES, FEATURE_SETS, FEATURES, RINGS, FeatureBuilder, load_coordinates
from cate.models.true_effects import TrueEffects
from cate.planner import Limits, SlotCatalog, is_admissible, random_partial_state

ARMS = cfg.ARMS
TAU_COLS = [f"tau_{a}" for a in ARMS]
ADM_COLS = [f"adm_{a}" for a in ARMS]


def scenario_tools(scenario: pd.Series, base_sim: CoverageSimulator, cat: SlotCatalog) -> Tuple:
    """Simulatore ed effetti veri dello scenario, più la sua domanda."""
    demand = sc.load_scenario_demand(scenario["scenario_id"])
    sim = base_sim.for_scenario(demand, {k: scenario[f"T_{k}"] for k in CODES})
    return sim, TrueEffects(sim, cat.types, cat.bases), demand


def build_scenario(scenario: pd.Series, k_states: int, base_sim: CoverageSimulator, cat: SlotCatalog,
                   coords: dict, guided_power: float = cfg.CATE_GUIDED_POWER) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Righe del dataset e composizione degli stati di uno scenario. Ogni scenario ha i suoi generatori:
    il risultato non dipende dall'ordine né da quanti scenari si elaborano. I primi K // 2 stati sono uniformi."""
    sid = scenario["scenario_id"]
    num = int(sid[1:])
    sim, effects, demand = scenario_tools(scenario, base_sim, cat)
    limits = Limits.from_scenario(scenario)
    builder = FeatureBuilder(sim, cat, scenario, demand, coords)
    n_bases = len(cat.bases)

    rows, state_rows = [], []
    for state_id in range(k_states):
        kind = "uniforme" if state_id < k_states // 2 else "guidato"
        st, quota, n_ils = random_partial_state(cat, effects, limits, np.random.default_rng([cfg.CATE_STATE_SEED, num, state_id]),
                                                None if kind == "uniforme" else guided_power)
        gains = effects.gains(st.covered)
        table = pd.DataFrame({"scenario_id": sid, "state_id": state_id, "state_kind": kind, "base": cat.bases})
        for arm in ARMS:
            table[f"tau_{arm}"] = gains[effects.tidx[arm]]
            table[f"adm_{arm}"] = [is_admissible(st, cat, arm, b) for b in cat.bases]
        rows.append(pd.concat([table, builder.state_features(st)], axis=1))
        state_rows += [{"scenario_id": sid, "state_id": state_id, "state_kind": kind, "quota_risorse": quota,
                        "ils_esistenti": n_ils, "site_id": s} for s in st.plan]

    data = pd.concat(rows, ignore_index=True)

    # randomizzazione a blocchi: bracci ripetuti in parti uguali e poi permutati dentro lo scenario
    n = k_states * n_bases
    w = np.random.default_rng([cfg.CATE_W_SEED, num]).permutation(np.resize(np.arange(len(ARMS)), n))
    data.insert(4, "W", w)
    data.insert(5, "W_arm", [ARMS[i] for i in w])
    data.insert(6, "Y", data[TAU_COLS].to_numpy()[np.arange(n), w])
    return data, pd.DataFrame(state_rows)


def _write_datasheet(out_dir: Path, meta: dict) -> None:
    head = ["colonna", "significato", "unita", "origine", "motivo"]
    ids = [
        ("scenario_id", "Identificativo dello scenario: è il blocco della randomizzazione e l'unità dello split", "testo", "generato", "Lo split si fa per scenario, mai per riga"),
        ("state_id", "Numero dello stato del piano nello scenario", "intero", "generato", "Con scenario e base identifica l'unità"),
        ("state_kind", "Come è stato estratto lo stato: uniforme o guidato dal guadagno", "testo", "generato",
         "Non è una covariata: serve a valutare i due tipi di stato separatamente"),
        ("base", "Comune base candidato", "testo", "reale: elenco comuni", "Con scenario e stato identifica l'unità"),
        ("W", "Braccio sorteggiato (" + ", ".join(f"{i} {a}" for i, a in enumerate(ARMS)) + ")", "intero",
         f"sorteggio a blocchi nello scenario, propensity {meta['propensity']}, indipendente dagli stati", "Trattamento dell'RCT emulato"),
        ("W_arm", "Nome del braccio sorteggiato", "testo", "derivato da W", "Leggibilità"),
        ("Y", "Esito osservato: tau del braccio sorteggiato", "chiamate pesate", "calcolato con il simulatore", "L'unico esito che i modelli vedono in training"),
    ]
    tau = [(f"tau_{a}", f"Chiamate pesate coperte in più mettendo {a} nella base, con la regola del medico del solver", "chiamate pesate", "calcolato con il simulatore", "Effetto vero, solo per la valutazione: nessun modello lo vede in training") for a in ARMS]
    adm = [(f"adm_{a}", f"True se {a} si può mettere nella base in questo stato, con le stesse regole del greedy", "booleano", "calcolato dallo stato",
            "Usato dal planner; il sorteggio di W non ne tiene conto") for a in ARMS]

    def table(rows) -> List[str]:
        return ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * 5) + " |"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]

    lines = [
        "# DATASHEET — Dataset CATE", "",
        "*File generato automaticamente da `cate/dataset.py`: non modificarlo a mano.*", "",
        f"- **Creato:** {meta['creato']}",
        f"- **Versione del codice:** {meta['versione_codice']}",
        f"- **Scenari:** {meta['n_scenari']} ({', '.join(meta['split'])}); **stati per scenario (K):** {meta['k_stati']}; **basi:** {meta['n_basi']}; **righe:** {meta['n_righe']}",
        f"- **Seed:** stati {meta['seed_stati']}, W {meta['seed_W']}", "",
        "## Come leggerlo", "",
        "Ogni riga è un'unità (scenario, stato del piano, base candidata). La domanda è **sintetica** e la fascia di gravità è estratta a caso: "
        "i risultati vanno presentati come dati plausibili, non come stima della domanda reale. Tempi OD ed elenco dei comuni vengono da dati reali o modellati su rete reale.", "",
        f"Gli stati del piano: {meta['stati_metodo']} Uno stato può quindi non avere ancora piazzato tutti gli ILS obbligatori. "
        "Quota e ILS estratti sono in `states.parquet` (`quota_risorse`, `ils_esistenti`); non sono covariate, ma `n_AMB_ILS` conta gli ILS presenti.", "",
        "Non c'è un braccio di controllo: non aggiungere un mezzo copre zero chiamate in più per costruzione, quindi Y è già l'effetto del braccio sorteggiato.", "",
        "Le soglie sono quelle globali dell'oracolo. A parità di base gli effetti sono ordinati per costruzione (AUTO_MED ≥ AMB_ALS ≥ CMR ≥ AMB_ILS), per velocità e regola del medico.", "",
        f"Anelli di tempo (`ring_*`): cumulativi a {', '.join(map(str, meta['anelli_minuti']))} minuti dalla base. I confini usano i tempi OD puri, senza velocità e senza soglie; "
        "le quote dicono quanta domanda dell'anello è già coperta nello stato, quindi con la velocità dei mezzi piazzati e le soglie dello scenario.", "",
        "Il dataset conserva tutte le covariate; il modello ne usa un insieme: " + "; ".join(f"`{n}` {c} colonne" for n, c in meta["insiemi_covariate"].items()) + " (elenco in `cate/features.py`, `FEATURE_SETS`).", "",
        "## Identificativi, trattamento ed esito", "", *table(ids), "",
        "## Effetti veri", "", *table(tau), "",
        "## Ammissibilità", "", *table(adm), "",
        "## Covariate X", "", *table([[f[c] for c in head] for f in FEATURES]), "",
    ]
    (out_dir / "DATASHEET.md").write_text("\n".join(lines), encoding="utf-8")


def pilot_scenarios(n: int = cfg.PILOT_N_SCENARIOS) -> pd.DataFrame:
    """Primi n scenari di train: lo split è casuale, quindi sono un campione casuale del train."""
    s = sc.load_scenarios()
    return s[s["split"] == "train"].sort_values("scenario_id").head(n)


def build_dataset(scenarios: pd.DataFrame, out_dir: Path, k_states: int = cfg.CATE_N_STATES,
                  guided_power: float = cfg.CATE_GUIDED_POWER) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    coords = load_coordinates()

    parts, states, seconds = [], [], []
    for s in scenarios.to_dict("records"):
        t0 = time.perf_counter()
        d, st = build_scenario(pd.Series(s), k_states, base_sim, cat, coords, guided_power)
        seconds.append(time.perf_counter() - t0)
        parts.append(d)
        states.append(st)
        print(f"[{len(parts)}/{len(scenarios)}] {s['scenario_id']}: {seconds[-1]:.2f} s")

    data = pd.concat(parts, ignore_index=True)
    t0 = time.perf_counter()
    data.to_parquet(out_dir / "dataset.parquet", index=False)
    pd.concat(states, ignore_index=True).to_parquet(out_dir / "states.parquet", index=False)
    write_seconds = time.perf_counter() - t0

    meta = {
        "creato": datetime.now().isoformat(timespec="seconds"),
        "versione_codice": sc._code_version(),
        "seed_stati": cfg.CATE_STATE_SEED,
        "seed_W": cfg.CATE_W_SEED,
        "k_stati": k_states,
        "stati_metodo": "PSAUT fissi e risorse degli ILS esistenti riservate; numero uniforme di ILS esistenti da 0 a 6 in basi a caso; "
                        "quota uniforme tra 0 e 1 di medici e budget disponibili; altri mezzi casuali tra gli ammissibili finché una "
                        "delle due risorse raggiunge la quota o i medici residui non bastano per un altro mezzo. ILS aggiuntivi "
                        "solo con tutti gli ILS esistenti piazzati. Metà degli stati è uniforme; nell'altra metà (guidati) basi e mezzi "
                        f"si estraggono con probabilità proporzionale a guadagno ** {guided_power}, fermandosi se nessun mezzo guadagna.",
        "potenza_stati_guidati": guided_power,
        "bracci": ARMS,
        "propensity": 1 / len(ARMS),
        "n_scenari": len(scenarios),
        "n_basi": len(cat.bases),
        "n_righe": len(data),
        "n_covariate": len(FEATURE_NAMES),
        "anelli_minuti": list(RINGS),
        "insiemi_covariate": {n: len(c) for n, c in FEATURE_SETS.items()},
        "split": sorted(scenarios["split"].unique().tolist()),
        "scenari": scenarios["scenario_id"].tolist(),
        "parametri": {"budget_cap": cfg.BUDGET_CAP, "n_near_communes": cfg.N_NEAR_COMMUNES, "near_tier_code": cfg.NEAR_TIER_CODE},
        "secondi_per_scenario": seconds,
        "secondi_scrittura": write_seconds,
        "bytes_dataset": (out_dir / "dataset.parquet").stat().st_size,
        "bytes_stati": (out_dir / "states.parquet").stat().st_size,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_datasheet(out_dir, meta)
    print(f"[OK] {len(data)} righe in {out_dir}, {np.sum(seconds):.1f} s")
    return data


# -------------------- Controlli --------------------

def verify_dataset(out_dir: Path, n_recompute: int = 300, tol: float = 1e-6, reference: Optional[Path] = None) -> bool:
    """Controlli richiesti più quelli sugli stati. Il ricalcolo usa simulatore, domanda e piani da zero,
    con sim.coverage invece di TrueEffects. `reference` è una versione precedente con gli stessi stati:
    le colonne in comune devono coincidere."""
    data = pd.read_parquet(out_dir / "dataset.parquet")
    states = pd.read_parquet(out_dir / "states.parquet")
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    scen = sc.load_scenarios().set_index("scenario_id")
    ok = True

    def report(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(passed)
        print(f"[{'OK' if passed else 'ERRORE'}] {name}{': ' + detail if detail else ''}")

    counts = data["W"].value_counts().sort_index()
    report("conteggi per braccio uguali", counts.nunique() == 1, str(counts.to_dict()))
    by_scen = data.groupby("scenario_id")["W"].value_counts().unstack()
    report("conteggi uguali dentro ogni scenario", (by_scen.max(axis=1) - by_scen.min(axis=1)).max() <= 1,
           f"da {int(by_scen.min().min())} a {int(by_scen.max().max())} per scenario")
    report("nessun braccio di controllo", "NONE" not in data["W_arm"].values and "tau_NONE" not in data.columns,
           f"bracci {sorted(data['W_arm'].unique())}")
    kinds = data.groupby("state_kind")["state_id"].count()
    report("stati uniformi e guidati in parti uguali", kinds.nunique() == 1, str(kinds.to_dict()))
    print("       W per tipo di stato:", data.groupby("state_kind")["W_arm"].value_counts().unstack().to_dict("index"))
    tau = data[TAU_COLS].to_numpy()
    report("Y = tau[W]", np.array_equal(data["Y"].to_numpy(), tau[np.arange(len(data)), data["W"].to_numpy()]))
    report("nessun valore mancante", not data.isna().any().any())
    report("nessun effetto negativo", (tau >= -tol).all())
    report("ordine degli effetti AUTO_MED >= AMB_ALS >= CMR >= AMB_ILS",
           ((data["tau_AUTO_MED"] >= data["tau_AMB_ALS"] - tol) & (data["tau_AMB_ALS"] >= data["tau_CMR"] - tol)
            & (data["tau_CMR"] >= data["tau_AMB_ILS"] - tol)).all())

    # con velocità 1,0 l'effetto di CMR è la domanda raggiungibile non ancora coperta: lega X e tau
    cmr = sum(data[f"dem_reach_{k}"] * (1 - data[f"quota_doc_{k}"]) for k in ["ROSSO", "GIALLO"]) \
        + sum(data[f"dem_reach_{k}"] * (1 - data[f"quota_any_{k}"]) for k in ["VERDE", "BIANCO"])
    report("tau_CMR ricavabile esattamente dalle covariate", (cmr - data["tau_CMR"]).abs().max() < 1e-6,
           f"differenza massima {(cmr - data['tau_CMR']).abs().max():.2e}")

    # anelli di tempo
    dem = np.stack([data[[f"ring_dem_{m}_{k}" for k in CODES]].to_numpy() for m in RINGS], axis=1)   # n × R × 4
    report("domanda non decrescente da un anello al successivo", (np.diff(dem, axis=1) >= -tol).all())
    q_any = data[[f"ring_any_{m}_{k}" for m in RINGS for k in CODES]].to_numpy()
    q_doc = data[[f"ring_doc_{m}_{k}" for m in RINGS for k in CODES]].to_numpy()
    report("quote degli anelli tra 0 e 1", min(q_any.min(), q_doc.min()) >= 0 and max(q_any.max(), q_doc.max()) <= 1 + tol)
    report("quota con medico non superiore alla quota con mezzo qualsiasi", (q_doc <= q_any + tol).all())
    dem_cols = [f"ring_dem_{m}_{k}" for m in RINGS for k in CODES]
    report("domanda degli anelli uguale in tutti gli stati", data.groupby(["scenario_id", "base"])[dem_cols].nunique().max().max() == 1)
    t_max = scen.loc[meta["scenari"], "T_BIANCO"].max() / min(CoverageParams().type_speed[a] for a in ARMS)
    report("l'ultimo anello contiene ogni comune raggiungibile", t_max <= RINGS[-1] + tol, f"tempo stradale massimo utile {t_max:.2f} min")

    if reference is not None:
        old = pd.read_parquet(reference / "dataset.parquet")
        common = [c for c in old.columns if c in data.columns]
        report(f"colonne in comune con {reference.name} identiche", len(common) == len(old.columns) and old[common].equals(data[common]),
               f"{len(common)} colonne su {len(old.columns)}")
        old_states = pd.read_parquet(reference / "states.parquet")
        report(f"stati identici a {reference.name}", old_states.equals(states[old_states.columns]))

    # ricalcolo da zero
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)

    # il numero di ILS esistenti estratto deve essere quello presente nello stato; ILS acquistati solo con tutti piazzati
    fam = states["site_id"].map(lambda x: cat.rows[x]["reloc_family"])
    tipo = states["site_id"].map(lambda x: cat.rows[x]["tipo"])
    mandatory = fam.isin(cat.mandatory_families)
    keys = [states["scenario_id"], states["state_id"]]
    placed_ils = mandatory.groupby(keys).sum()
    bought_ils = ((tipo == "AMB_ILS") & ~mandatory).groupby(keys).sum()
    drawn = states.groupby(["scenario_id", "state_id"])["ils_esistenti"].first()
    report("ILS esistenti nello stato pari a quelli estratti", placed_ils.equals(drawn.astype(placed_ils.dtype)))
    report("ILS acquistati solo con tutti gli esistenti piazzati",
           (bought_ils[drawn < len(cat.mandatory_families)] == 0).all())
    sample = data.sample(n=min(n_recompute, len(data)), random_state=cfg.CATE_W_SEED)
    worst, checked, bad_state, worst_ring = 0.0, 0, 0, 0.0
    for (sid, state_id), rows in sample.groupby(["scenario_id", "state_id"]):
        s = scen.loc[sid]
        sim = base_sim.for_scenario(sc.load_scenario_demand(sid), {k: s[f"T_{k}"] for k in CODES})
        plan = states[(states["scenario_id"] == sid) & (states["state_id"] == state_id)]["site_id"].tolist()
        # uno stato è ammissibile se lo sono le sue risorse, contando gli ILS esistenti non ancora piazzati
        placed = {cat.rows[p]["reloc_family"] for p in plan}
        reserve = [cat.family_rows[f]["site_id"] for f in cat.mandatory_families if f not in placed]
        limits = Limits.from_scenario(s)
        bad_state += len([v for v in cat.violations(plan + reserve, limits) if "famiglia obbligatoria" not in v])
        pairs = cat.plan_pairs(plan)
        before = sim.coverage(pairs)["total_covered"]
        any_cov = np.zeros_like(sim.demand, dtype=bool)
        doc_cov = np.zeros_like(sim.demand, dtype=bool)
        for t, b in pairs:
            any_cov |= sim.vehicle_reach(t, b)
            if sim.has_doctor(t):
                doc_cov |= sim.vehicle_reach(t, b)
        for r in rows.to_dict("records"):
            for arm in ARMS:
                gain = sim.coverage(pairs + [(arm, r["base"])])["total_covered"] - before
                worst = max(worst, abs(gain - r[f"tau_{arm}"]))
                checked += 1
            od = sim.od[sim.oidx[r["base"]]]
            for m in RINGS:
                for i, k in enumerate(CODES):
                    inside = od <= m
                    d = sim.demand[inside, i].sum()
                    a = sim.demand[inside & any_cov[:, i], i].sum() / d if d > 0 else 0.0
                    c = sim.demand[inside & doc_cov[:, i], i].sum() / d if d > 0 else 0.0
                    worst_ring = max(worst_ring, abs(d - r[f"ring_dem_{m}_{k}"]), abs(a - r[f"ring_any_{m}_{k}"]), abs(c - r[f"ring_doc_{m}_{k}"]))
    report(f"{len(sample)} righe ricalcolate da zero ({checked} effetti)", worst < tol, f"differenza massima {worst:.2e}")
    report("colonne degli anelli ricalcolate da zero", worst_ring < tol, f"differenza massima {worst_ring:.2e}")
    report("stati entro medici, infermieri e budget", bad_state == 0)

    # stessa estrazione se si rigenera uno scenario
    sid = meta["scenari"][0]
    again, _ = build_scenario(sc.get_scenario(sid), meta["k_stati"], base_sim, cat, load_coordinates(), meta["potenza_stati_guidati"])
    saved = data[data["scenario_id"] == sid].reset_index(drop=True)
    report("rigenerando uno scenario si ottengono le stesse righe", again.equals(saved[again.columns]))

    print("[OK] Tutti i controlli superati." if ok else "[FALLITO] Almeno un controllo non è superato.")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Dataset CATE: prova pilota.")
    ap.add_argument("comando", choices=["genera", "verifica"])
    ap.add_argument("--n", type=int, default=cfg.PILOT_N_SCENARIOS, help="Scenari di train")
    ap.add_argument("--k", type=int, default=cfg.CATE_N_STATES, help="Stati del piano per scenario")
    ap.add_argument("--potenza", type=float, default=cfg.CATE_GUIDED_POWER, help="Potenza del guadagno negli stati guidati")
    ap.add_argument("--out", default=str(cfg.CATE_PILOT_DIR))
    ap.add_argument("--rif", help="Cartella di una versione precedente con gli stessi stati, da confrontare in verifica")
    args = ap.parse_args()
    if args.comando == "genera":
        build_dataset(pilot_scenarios(args.n), Path(args.out), args.k, args.potenza)
    else:
        sys.exit(0 if verify_dataset(Path(args.out), reference=Path(args.rif) if args.rif else None) else 1)


if __name__ == "__main__":
    main()
