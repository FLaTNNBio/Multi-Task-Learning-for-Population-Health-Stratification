# -*- coding: utf-8 -*-
"""
cate/experiments/ring_leakage.py — Gli effetti si ricavano dalle covariate ad anelli? E quanto pesa l'ultimo anello sul BIANCO?

Ricavabilità (sempre sugli effetti veri tau, tutte le righe del pilota):
  1. Formula: per ogni codice utile al braccio, la zona raggiunta è compresa tra due anelli, quelli attorno a soglia / velocità.
     La domanda scoperta nei due anelli (domanda × (1 − quota)) dà un limite inferiore e uno superiore di tau. Se coincidono per
     tutti i codici, tau su quella riga si ricava esattamente da C. Si riportano quella quota e la stima con il punto medio.
  2. Regressione lineare sulle colonne di C.
  3. Regressione lineare sulle colonne di C più i prodotti domanda × quota: su tutte le righe, fuori campione
     (14 scenari -> 6) e dentro ogni scenario, dove le soglie sono fisse.
  Controllo positivo: la stessa regressione con l'insieme A deve trovare tau_CMR esattamente, altrimenti il test non vede nulla.

Peso dell'ultimo anello: domanda BIANCO raggiunta oltre il penultimo anello, parte di tau che ne dipende (ricalcolata dagli
stati), righe in cui senza quell'anello la zona non avrebbe limite superiore, foresta con e senza le sue colonne.

Scrive in cate/results/pilot_cate/: ricavabilita_formula.csv, ricavabilita_regressione.csv, anello_finale_peso.csv,
anello_finale_foresta.csv, anello_finale_importanza.csv, ring_leakage_meta.json.

Uso (dalla cartella AmbulanzeASL, dopo python -m cate.dataset genera):
    python -m cate.experiments.ring_leakage
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES, CoverageParams, CoverageSimulator
from cate.dataset import ARMS, scenario_tools
from cate.experiments.pilot_cate import _pehe, _r2, pilot_split
from cate.features import FEATURE_SETS, LAST_RING_NAMES, RING_NAMES, RINGS
from cate.planner import SlotCatalog

EXACT = 1e-6                                  # tolleranza per dire "ricavato esattamente"
DOC_CODES = ["ROSSO", "GIALLO"]               # regola strict del solver
SPEED = CoverageParams().type_speed
LAST, PREV = RINGS[-1], RINGS[-2]
USEFUL = {a: (["VERDE", "BIANCO"] if a == "AMB_ILS" else CODES) for a in ARMS}   # ILS non ha medico


def uncovered(data: pd.DataFrame, ring: np.ndarray, code: str) -> np.ndarray:
    """Domanda scoperta del codice dentro l'anello scelto riga per riga (indice in RINGS)."""
    rule = "doc" if code in DOC_CODES else "any"
    dem = data[[f"ring_dem_{m}_{code}" for m in RINGS]].to_numpy(dtype=float)
    quota = data[[f"ring_{rule}_{m}_{code}" for m in RINGS]].to_numpy(dtype=float)
    idx = np.arange(len(data))
    return dem[idx, ring] * (1 - quota[idx, ring])


def bounds(data: pd.DataFrame, arm: str, tol: float = EXACT):
    """Limiti di tau dalle sole covariate e, per codice, se i due anelli coincidono. Le soglie hanno 2 decimali:
    l'arrotondamento toglie l'errore delle covariate float32. `tol` va allargata con covariate float32."""
    rings = np.array(RINGS, dtype=float)
    low, high = np.zeros(len(data)), np.zeros(len(data))
    closed = np.ones(len(data), dtype=bool)
    for code in USEFUL[arm]:
        thresholds = data[f"T_{code}"].to_numpy(dtype=float).round(cfg.THRESHOLD_DECIMALS)
        reach = np.round(thresholds / SPEED[arm], 9)   # 54 / 0,9 deve dare 60, non 60,00000000000001
        i_low = np.searchsorted(rings, reach, side="right") - 1
        i_high = np.searchsorted(rings, reach, side="left")
        if (i_low < 0).any() or (i_high >= len(rings)).any():
            raise RuntimeError(f"Zona di {arm}/{code} fuori dagli anelli")
        a, b = uncovered(data, i_low, code), uncovered(data, i_high, code)
        low += a
        high += b
        closed &= np.abs(b - a) < tol
    return low, high, closed


def formula_table(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        low, high, closed = bounds(data, arm)
        tau = data[f"tau_{arm}"].to_numpy()
        if ((tau < low - EXACT) | (tau > high + EXACT)).any():
            raise RuntimeError(f"tau_{arm} fuori dai limiti: formula sbagliata")
        for kind, mask in [("tutti", np.ones(len(data), dtype=bool)), *[(k, (data["state_kind"] == k).to_numpy()) for k in ["uniforme", "guidato"]]]:
            pos = mask & (tau > EXACT)
            mid = (low + high)[mask] / 2
            rows.append({
                "braccio": arm, "tipo_stato": kind, "righe": int(mask.sum()),
                "quota_determinate": closed[mask].mean(),
                "quota_nulle_determinate": (closed & (tau <= EXACT))[mask].mean(),
                "quota_determinate_se_effetto_positivo": closed[pos].mean(),
                "ampiezza_media": (high - low)[mask].mean(), "media_tau": tau[mask].mean(),
                "r2_punto_medio": _r2(tau[mask], mid), "pehe_punto_medio": _pehe(tau[mask], mid),
            })
    return pd.DataFrame(rows)


def _design(data: pd.DataFrame, names: list, with_products: bool, pairs: list) -> np.ndarray:
    parts = [np.ones((len(data), 1)), data[names].to_numpy()]
    if with_products:
        parts.append(np.column_stack([data[d].to_numpy() * data[q].to_numpy() for d, q in pairs]))
    return np.hstack(parts)


def _ols(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    scale = np.maximum(np.abs(x).max(axis=0), 1e-12)   # stesse scale: lstsq è più stabile
    coef = np.linalg.lstsq(x / scale, y, rcond=None)[0]
    return (x_new / scale) @ coef


def _fit_row(label: str, arm: str, kind: str, true: np.ndarray, pred: np.ndarray) -> dict:
    err = np.abs(true - pred)
    return {"prova": label, "braccio": arm, "valutazione": kind, "righe": len(true), "r2": _r2(true, pred), "errore_max": err.max(),
            "pehe": _pehe(true, pred), "quota_righe_esatte": (err < EXACT).mean()}


def regression_table(data: pd.DataFrame, train_ids: list) -> pd.DataFrame:
    ring_pairs = [(f"ring_dem_{m}_{k}", f"ring_{r}_{m}_{k}") for m in RINGS for k in CODES for r in ["any", "doc"]]
    a_pairs = [(f"dem_reach_{k}", f"quota_{r}_{k}") for k in CODES for r in ["any", "doc"]]
    tests = [("C, colonne", FEATURE_SETS["anelli"], False, ring_pairs),
             ("C, colonne e prodotti", FEATURE_SETS["anelli"], True, ring_pairs),
             ("A, colonne e prodotti (controllo positivo)", FEATURE_SETS["tutte"], True, a_pairs)]
    is_train = data["scenario_id"].isin(train_ids).to_numpy()
    kinds = data["state_kind"].to_numpy()
    rows = []
    for label, names, products, pairs in tests:
        x = _design(data, names, products, pairs)
        for arm in ARMS:
            y = data[f"tau_{arm}"].to_numpy()
            pred = _ols(x, y, x)
            rows.append(_fit_row(label, arm, "tutte le righe, nel campione", y, pred))
            for k in ["uniforme", "guidato"]:
                rows.append(_fit_row(label, arm, f"{k}, nel campione", y[kinds == k], pred[kinds == k]))
            out = _ols(x[is_train], y[is_train], x[~is_train])
            rows.append(_fit_row(label, arm, "6 scenari di valutazione, fuori campione", y[~is_train], out))
            # dentro ogni scenario le soglie sono fisse: è il caso più favorevole alla regressione
            inside = np.empty(len(y))
            for _, idx in data.groupby("scenario_id").indices.items():
                inside[idx] = _ols(x[idx], y[idx], x[idx])
            rows.append(_fit_row(label, arm, "dentro ogni scenario, nel campione", y, inside))
    return pd.DataFrame(rows)


def last_ring_weight(data: pd.DataFrame, states: pd.DataFrame) -> tuple:
    """Parte di tau che viene dalla domanda BIANCO tra il penultimo anello e la soglia del braccio, ricalcolata dagli stati."""
    scen = sc.load_scenarios().set_index("scenario_id", drop=False)
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    k = CODES.index("BIANCO")
    bases = cat.bases
    far = {a: np.zeros(len(data)) for a in ARMS}
    code_tau = {a: np.zeros(len(data)) for a in ARMS}
    keys = data.groupby(["scenario_id", "state_id"], sort=False).indices
    for (sid, state_id), part in states.groupby(["scenario_id", "state_id"]):
        s = scen.loc[sid]
        sim, _, _ = scenario_tools(s, base_sim, cat)
        od = sim.od[[sim.oidx[b] for b in bases]]
        open_d = sim.demand[:, k].copy()
        for t, b in cat.plan_pairs(part["site_id"].tolist()):
            open_d[sim.vehicle_reach(t, b)[:, k]] = 0.0
        idx = keys[(sid, state_id)]
        order = {b: i for i, b in enumerate(bases)}
        pos = data["base"].to_numpy()[idx]
        for a in ARMS:
            reach = od * SPEED[a] <= sim.thr_vec[k]
            f = ((reach & (od > PREV)) * open_d).sum(axis=1)
            c = (reach * open_d).sum(axis=1)
            for i, b in zip(idx, pos):
                far[a][i], code_tau[a][i] = f[order[b]], c[order[b]]

    rows = []
    dem_last, dem_prev = data[f"ring_dem_{LAST}_BIANCO"], data[f"ring_dem_{PREV}_BIANCO"]
    for a in ARMS:
        reach = data["T_BIANCO"] / SPEED[a]
        tau = data[f"tau_{a}"].to_numpy()
        for kind, mask in [("tutti", np.ones(len(data), dtype=bool)), *[(z, (data["state_kind"] == z).to_numpy()) for z in ["uniforme", "guidato"]]]:
            rows.append({
                "braccio": a, "tipo_stato": kind,
                "quota_righe_con_zona_oltre_penultimo": (reach > PREV)[mask].mean(),
                "quota_domanda_bianco_ultimo_anello": ((dem_last - dem_prev).sum() / dem_last.sum()) if kind == "tutti" else np.nan,
                "tau_medio": tau[mask].mean(), "tau_bianco_medio": code_tau[a][mask].mean(), "tau_oltre_penultimo_medio": far[a][mask].mean(),
                "quota_di_tau": far[a][mask].sum() / tau[mask].sum() if tau[mask].sum() > 0 else np.nan,
                "quota_di_tau_bianco": far[a][mask].sum() / code_tau[a][mask].sum() if code_tau[a][mask].sum() > 0 else np.nan,
                "quota_righe_tau_oltre_penultimo_positivo": (far[a][mask] > EXACT).mean(),
            })
    data_far = pd.DataFrame({a: far[a] for a in ARMS})
    return pd.DataFrame(rows), data_far


def last_ring_forest(data: pd.DataFrame, train_ids: list, far: pd.DataFrame):
    """Foresta di C con e senza le colonne dell'ultimo anello, stessi seed; errori anche sulle righe dove l'anello conta."""
    full = FEATURE_SETS["anelli"]
    sets = {"C": full, "C senza ultimo anello": [n for n in full if n not in LAST_RING_NAMES]}
    train_mask = data["scenario_id"].isin(train_ids).to_numpy()
    train, test = data[train_mask], data[~train_mask]
    kinds = test["state_kind"].to_numpy()
    rows, importance = [], []
    for label, names in sets.items():
        for arm in ARMS:
            part = train[train["W_arm"] == arm]
            rf = RandomForestRegressor(n_estimators=cfg.PILOT_RF_TREES, random_state=cfg.PILOT_RF_SEED, n_jobs=-1)
            rf.fit(part[names].to_numpy(), part["Y"].to_numpy())
            pred = rf.predict(test[names].to_numpy())
            true = test[f"tau_{arm}"].to_numpy()
            base = part["Y"].mean()
            needed = far.loc[~train_mask, arm].to_numpy() > EXACT
            groups = {"tutte": np.ones(len(test), dtype=bool), "uniforme": kinds == "uniforme", "guidato": kinds == "guidato",
                      "oltre il penultimo anello con effetto": needed}
            for g, m in groups.items():
                if m.sum() == 0:
                    continue
                rows.append({"covariate": label, "braccio": arm, "righe": g, "n": int(m.sum()), "r2_rf": _r2(true[m], pred[m]),
                             "pehe_rf": _pehe(true[m], pred[m]), "riduzione_pehe": 1 - _pehe(true[m], pred[m]) / _pehe(true[m], np.full(m.sum(), base))})
            if label == "C":
                imp = pd.Series(rf.feature_importances_, index=names)
                importance.append({"braccio": arm, "ultimo_anello": imp[LAST_RING_NAMES].sum(),
                                   "ultimo_anello_bianco": imp[[n for n in LAST_RING_NAMES if n.endswith("BIANCO")]].sum(),
                                   "tutti_gli_anelli": imp[RING_NAMES].sum()})
    return pd.DataFrame(rows), pd.DataFrame(importance)


def run(data_dir: Path = cfg.CATE_PILOT_DIR, out_dir: Path = cfg.PILOT_RESULTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(data_dir / "dataset.parquet")
    states = pd.read_parquet(data_dir / "states.parquet")
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    train_ids, test_ids = pilot_split(list(meta["scenari"]))

    formula = formula_table(data)
    regression = regression_table(data, train_ids)
    weight, far = last_ring_weight(data, states)
    forest, importance = last_ring_forest(data, train_ids, far)

    formula.to_csv(out_dir / "ricavabilita_formula.csv", index=False)
    regression.to_csv(out_dir / "ricavabilita_regressione.csv", index=False)
    weight.to_csv(out_dir / "anello_finale_peso.csv", index=False)
    forest.to_csv(out_dir / "anello_finale_foresta.csv", index=False)
    importance.to_csv(out_dir / "anello_finale_importanza.csv", index=False)
    (out_dir / "ring_leakage_meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "dataset": data_dir.name,
        "dataset_creato": meta["creato"], "anelli_minuti": list(RINGS), "tolleranza_esatto": EXACT, "seed_rf": cfg.PILOT_RF_SEED,
        "scenari_addestramento": train_ids, "scenari_valutazione": test_ids,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_colwidth", 60)
    print("1. Formula\n", formula.round(4).to_string(index=False))
    print("\n2-3. Regressioni\n", regression.round(4).to_string(index=False))
    print("\nUltimo anello, peso\n", weight.round(4).to_string(index=False))
    print("\nUltimo anello, foresta\n", forest.round(3).to_string(index=False))
    print("\nUltimo anello, importanza\n", importance.round(4).to_string(index=False))
    print(f"[OK] Risultati in {out_dir}")


if __name__ == "__main__":
    run()
