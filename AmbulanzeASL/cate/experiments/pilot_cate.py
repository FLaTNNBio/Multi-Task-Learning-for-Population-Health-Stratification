# -*- coding: utf-8 -*-
"""
cate/experiments/pilot_cate.py — Analisi della prova pilota del dataset CATE.

Riporta dimensioni e stime per 1.000 scenari, statistiche degli effetti per braccio, braccio migliore, correlazioni
tra bracci e una mini random forest per braccio (T-learner): addestrata sugli esiti osservati di PILOT_N_TRAIN scenari,
valutata sugli effetti veri degli altri (split per scenario) e confrontata con il prevedere la media del train.
La stessa foresta è ripetuta sui tre insiemi di covariate di features.FEATURE_SETS: (A) attuali con quote, (B) attuali senza
quote, (C) anelli di tempo. Il controllo su quanto C permetta di ricalcolare gli effetti è in cate/experiments/ring_leakage.py.

Legge cate/data/cate_pilot/ e scrive in cate/results/pilot_cate/.

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.pilot_cate
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from cate import config as cfg
from cate import scenarios as sc
from cate.dataset import ARMS
from cate.features import FEATURE_SETS

ZERO = 1e-9
FULL_SCENARIOS = cfg.N_SCENARIOS


def size_estimate(meta: dict) -> pd.DataFrame:
    sec = np.array(meta["secondi_per_scenario"])
    n = meta["n_scenari"]
    return pd.DataFrame([
        {"misura": "scenari", "pilota": n, "stima_1000": FULL_SCENARIOS},
        {"misura": "righe", "pilota": meta["n_righe"], "stima_1000": meta["n_righe"] / n * FULL_SCENARIOS},
        {"misura": "secondi_per_scenario_medi", "pilota": sec.mean(), "stima_1000": sec.mean()},
        {"misura": "secondi_per_scenario_max", "pilota": sec.max(), "stima_1000": sec.max()},
        {"misura": "minuti_totali", "pilota": sec.sum() / 60, "stima_1000": sec.mean() * FULL_SCENARIOS / 60},
        {"misura": "MB_dataset", "pilota": meta["bytes_dataset"] / 1e6, "stima_1000": meta["bytes_dataset"] / n * FULL_SCENARIOS / 1e6},
        {"misura": "MB_stati", "pilota": meta["bytes_stati"] / 1e6, "stima_1000": meta["bytes_stati"] / n * FULL_SCENARIOS / 1e6},
    ])


def arm_statistics(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        t = data[f"tau_{arm}"]
        w = data["W_arm"] == arm
        rows.append({
            "braccio": arm, "quota_nulli": (t.abs() <= ZERO).mean(), "media": t.mean(), "mediana": t.median(),
            "p90": t.quantile(0.90), "massimo": t.max(), "media_se_non_nullo": t[t.abs() > ZERO].mean() if (t.abs() > ZERO).any() else 0.0,
            "quota_ammissibile": data[f"adm_{arm}"].mean(), "n_W": int(w.sum()),
            "quota_W_non_ammissibile": 1 - data.loc[w, f"adm_{arm}"].mean(),
        })
    return pd.DataFrame(rows)


def _best_counts(tau: np.ndarray, allowed: np.ndarray) -> dict:
    """Per ogni braccio con mezzo: righe in cui è tra i migliori e righe in cui è l'unico migliore.
    Le righe dove nessun braccio ammesso guadagna contano come "nessun guadagno"."""
    t = np.where(allowed, tau, -np.inf)
    best = t.max(axis=1)
    has_gain = best > ZERO
    tied = (t >= best[:, None] - ZERO) & has_gain[:, None]
    only = tied & (tied.sum(axis=1, keepdims=True) == 1)
    return {"tied": tied.sum(axis=0), "only": only.sum(axis=0), "no_gain": int((~has_gain).sum())}


def best_arm_table(data: pd.DataFrame) -> pd.DataFrame:
    tau = data[[f"tau_{a}" for a in ARMS]].to_numpy()
    adm = data[[f"adm_{a}" for a in ARMS]].to_numpy()
    every = _best_counts(tau, np.ones_like(adm))
    allowed = _best_counts(tau, adm)
    rows = [{"braccio": a, "tutti_tra_i_migliori": every["tied"][i], "tutti_unico_migliore": every["only"][i],
             "ammessi_tra_i_migliori": allowed["tied"][i], "ammessi_unico_migliore": allowed["only"][i]}
            for i, a in enumerate(ARMS)]
    rows.append({"braccio": "nessun guadagno", "tutti_tra_i_migliori": every["no_gain"], "tutti_unico_migliore": every["no_gain"],
                 "ammessi_tra_i_migliori": allowed["no_gain"], "ammessi_unico_migliore": allowed["no_gain"]})
    return pd.DataFrame(rows)


def equal_effects(data: pd.DataFrame) -> pd.DataFrame:
    """Quota di righe in cui due bracci hanno lo stesso effetto, escluse quelle dove sono entrambi nulli."""
    rows = []
    for i, a in enumerate(ARMS):
        for b in ARMS[i + 1:]:
            x, y = data[f"tau_{a}"], data[f"tau_{b}"]
            some = (x.abs() > ZERO) | (y.abs() > ZERO)
            rows.append({"bracci": f"{a} / {b}", "quota_uguali": ((x - y).abs() <= ZERO).mean(),
                         "quota_uguali_se_non_nulli": ((x - y).abs() <= ZERO)[some].mean()})
    return pd.DataFrame(rows)


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    den = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / den) if den > 0 else float("nan")


def _pehe(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(((y - pred) ** 2).mean()))


def pilot_split(ids: list) -> tuple:
    """Scenari di addestramento e di valutazione del pilota."""
    perm = np.random.default_rng(cfg.PILOT_SPLIT_SEED).permutation(len(ids))
    train_ids = sorted(ids[i] for i in perm[:cfg.PILOT_N_TRAIN])
    test_ids = sorted(ids[i] for i in perm[cfg.PILOT_N_TRAIN:])
    if set(train_ids) & set(test_ids):
        raise RuntimeError("Scenari in comune tra addestramento e valutazione")
    return train_ids, test_ids


def random_forests(data: pd.DataFrame, train_ids: list, features: list, label: str):
    train, test = data[data["scenario_id"].isin(train_ids)], data[~data["scenario_id"].isin(train_ids)]
    rows, by_scenario, by_kind = [], [], []
    for arm in ARMS:
        part = train[train["W_arm"] == arm]
        rf = RandomForestRegressor(n_estimators=cfg.PILOT_RF_TREES, random_state=cfg.PILOT_RF_SEED, n_jobs=-1)
        rf.fit(part[features].to_numpy(), part["Y"].to_numpy())
        pred = rf.predict(test[features].to_numpy())
        true = test[f"tau_{arm}"].to_numpy()
        mean_pred = np.full_like(true, part["Y"].mean())
        rows.append({
            "covariate": label, "braccio": arm, "n_train": len(part), "n_valutazione": len(test),
            "media_tau": true.mean(), "r2_rf": _r2(true, pred), "pehe_rf": _pehe(true, pred),
            "r2_media": _r2(true, mean_pred), "pehe_media": _pehe(true, mean_pred),
            "riduzione_pehe": 1 - _pehe(true, pred) / _pehe(true, mean_pred),
        })
        for sid, idx in test.groupby("scenario_id").indices.items():
            by_scenario.append({"covariate": label, "braccio": arm, "scenario_id": sid, "r2_rf": _r2(true[idx], pred[idx]),
                                "pehe_rf": _pehe(true[idx], pred[idx]), "pehe_media": _pehe(true[idx], mean_pred[idx])})
        for kind, idx in test.groupby("state_kind").indices.items():
            by_kind.append({"covariate": label, "braccio": arm, "tipo_stato": kind, "media_tau": true[idx].mean(), "r2_rf": _r2(true[idx], pred[idx]),
                            "pehe_rf": _pehe(true[idx], pred[idx]), "pehe_media": _pehe(true[idx], mean_pred[idx]),
                            "riduzione_pehe": 1 - _pehe(true[idx], pred[idx]) / _pehe(true[idx], mean_pred[idx])})
    return rows, by_scenario, by_kind


def run(data_dir: Path = cfg.CATE_PILOT_DIR, out_dir: Path = cfg.PILOT_RESULTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(data_dir / "dataset.parquet")
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    size = size_estimate(meta)
    stats = arm_statistics(data)
    best = best_arm_table(data)
    equal = equal_effects(data)
    tau_cols = [f"tau_{a}" for a in ARMS]
    pearson = data[tau_cols].corr(method="pearson")
    spearman = data[tau_cols].corr(method="spearman")
    within = data[tau_cols].sub(data.groupby(["scenario_id", "state_id"])[tau_cols].transform("mean")).corr()

    ids = list(meta["scenari"])
    train_ids, test_ids = pilot_split(ids)
    results = [random_forests(data, train_ids, names, label) for label, names in FEATURE_SETS.items()]
    rf = pd.DataFrame([x for r in results for x in r[0]])
    rf_scen = pd.DataFrame([x for r in results for x in r[1]])
    rf_kind = pd.DataFrame([x for r in results for x in r[2]])
    spread = (rf_scen.groupby(["covariate", "braccio"], sort=False)
              .agg(r2_min=("r2_rf", "min"), r2_max=("r2_rf", "max"), pehe_min=("pehe_rf", "min"), pehe_max=("pehe_rf", "max")).reset_index())

    size.to_csv(out_dir / "dimensioni.csv", index=False)
    stats.to_csv(out_dir / "effetti_per_braccio.csv", index=False)
    best.to_csv(out_dir / "braccio_migliore.csv", index=False)
    equal.to_csv(out_dir / "effetti_uguali.csv", index=False)
    pearson.to_csv(out_dir / "correlazioni_pearson.csv")
    spearman.to_csv(out_dir / "correlazioni_spearman.csv")
    within.to_csv(out_dir / "correlazioni_dentro_stato.csv")
    rf.to_csv(out_dir / "random_forest.csv", index=False)
    rf_scen.to_csv(out_dir / "random_forest_per_scenario.csv", index=False)
    rf_kind.to_csv(out_dir / "random_forest_per_tipo_stato.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(),
        "dataset": str(data_dir.name), "dataset_creato": meta["creato"], "scenari_addestramento": train_ids,
        "scenari_valutazione": test_ids, "seed_split": cfg.PILOT_SPLIT_SEED, "seed_rf": cfg.PILOT_RF_SEED, "alberi": cfg.PILOT_RF_TREES,
        "n_covariate": {label: len(names) for label, names in FEATURE_SETS.items()},
        "note": "Valutazione sugli effetti veri; PEHE = radice dell'errore quadratico medio, in chiamate pesate.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n1. Dimensioni\n", size.round(3).to_string(index=False))
    print("\n2. Effetti per braccio\n", stats.round(3).to_string(index=False))
    print("\nBraccio migliore\n", best.to_string(index=False))
    print("\nPer tipo di stato\n", rf_kind.round(3).to_string(index=False))
    print("\nEffetti uguali\n", equal.round(3).to_string(index=False))
    print("\n3. Pearson\n", pearson.round(3).to_string())
    print("\nSpearman\n", spearman.round(3).to_string())
    print("\nPearson dentro lo stato\n", within.round(3).to_string())
    print("\n4. Addestramento:", train_ids, "\n   Valutazione:", test_ids)
    print(rf.round(3).to_string(index=False))
    print("\nIntervallo tra i scenari di valutazione\n", spread.round(3).to_string(index=False))
    print(f"[OK] Risultati in {out_dir}")


if __name__ == "__main__":
    run()
