# -*- coding: utf-8 -*-
"""
cate/experiments/pilot_compare.py — Confronto tra le versioni del pilota CATE sugli stessi scenari.

v1 = stati tagliati per numero di mezzi; v2 = quota di risorse; v3 = ILS esistenti estratti + quota di risorse
(cate/data/cate_pilot_vN, cate/results/pilot_cate_vN, 5 bracci e K = 5, conservate così come sono);
v4 = 4 bracci, K = 10, metà stati uniformi e metà guidati (cate_pilot_v4, pilot_cate_v4);
v5 = stessi stati della v4 con gli anelli di tempo in più (cate/data/cate_pilot, cate/results/pilot_cate).

Il confronto con i passi del greedy è in cate/experiments/greedy_overlap.py.

Scrive in cate/results/pilot_cate/: confronto_stati.csv, confronto_sorteggi.csv, confronto_ils.csv,
confronto_random_forest.csv.

Uso (dalla cartella AmbulanzeASL, dopo python -m cate.experiments.pilot_cate):
    python -m cate.experiments.pilot_compare
"""

from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate.dataset import ARMS

ZERO = 1e-9
DOCTOR_ARMS = ["AUTO_MED", "AMB_ALS", "CMR"]
VERSIONS = {
    "v1": (cfg.GEN_DATA_DIR / "cate_pilot_v1", cfg.RESULTS_DIR / "pilot_cate_v1"),
    "v2": (cfg.GEN_DATA_DIR / "cate_pilot_v2", cfg.RESULTS_DIR / "pilot_cate_v2"),
    "v3": (cfg.GEN_DATA_DIR / "cate_pilot_v3", cfg.RESULTS_DIR / "pilot_cate_v3"),
    "v4": (cfg.GEN_DATA_DIR / "cate_pilot_v4", cfg.RESULTS_DIR / "pilot_cate_v4"),
    "v5": (cfg.CATE_PILOT_DIR, cfg.PILOT_RESULTS_DIR),
}


def _state_table(data: pd.DataFrame) -> pd.DataFrame:
    return data.groupby(["scenario_id", "state_id"]).first()


def state_metrics(data: pd.DataFrame, states: pd.DataFrame) -> dict:
    s = _state_table(data)
    vehicles = states.groupby(["scenario_id", "state_id"]).size()
    out = {
        "stati": len(s),
        "stati con meno di 6 medici residui": (s["doctors_left"] < 6).mean(),
        "stati con 0 infermieri residui": (s["nurses_left"] <= 0).mean(),
        "medici residui, mediana": s["doctors_left"].median(),
        "mezzi per stato, media (PSAUT inclusi)": vehicles.mean(),
        "mezzi per stato, massimo": vehicles.max(),
    }
    for t in ["AUTO_MED", "AMB_ALS", "CMR", "AMB_ILS"]:
        out[f"n_{t} medio"] = s[f"n_{t}"].mean()
    out["n_AMB_ILS massimo"] = s["n_AMB_ILS"].max()
    out["stati con almeno 6 ILS"] = (s["n_AMB_ILS"] >= 6).mean()
    return out


def draw_metrics(data: pd.DataFrame) -> dict:
    """Le versioni precedenti hanno anche il braccio NONE: i sorteggi su NONE sono esclusi, così le quote si confrontano."""
    tau = data[[f"tau_{a}" for a in ARMS]].to_numpy()
    adm = data[[f"adm_{a}" for a in ARMS]].to_numpy()
    out = {}
    drawn = data[data["W_arm"] != "NONE"]
    out["sorteggi su bracci non ammissibili"] = 1 - drawn.apply(lambda r: r[f"adm_{r['W_arm']}"], axis=1).mean()
    for a in ARMS:
        out[f"sorteggi non ammissibili, {a}"] = 1 - data.loc[data["W_arm"] == a, f"adm_{a}"].mean()
    for a in ARMS:
        out[f"righe con {a} ammissibile"] = data[f"adm_{a}"].mean()
    out["righe senza braccio utile (ammesso con effetto > 0)"] = 1 - ((tau > ZERO) & adm).any(axis=1).mean()
    out["righe senza braccio utile, anche ignorando i vincoli"] = 1 - (tau > ZERO).any(axis=1).mean()
    out["righe senza mezzi con medico ammessi"] = 1 - data[[f"adm_{a}" for a in DOCTOR_ARMS]].any(axis=1).mean()
    for a in ARMS:
        out[f"effetti nulli, {a}"] = (data[f"tau_{a}"].abs() <= ZERO).mean()
        out[f"effetto medio, {a}"] = data[f"tau_{a}"].mean()
    return out


def ils_distribution(tables: dict) -> pd.DataFrame:
    """Quota di stati per numero di ILS presenti (esistenti più acquistati): le versioni hanno K diversi."""
    labels = [str(i) for i in range(7)] + ["7-10", "oltre 10"]
    bins = list(range(8)) + [11, np.inf]
    out = {"n_ILS": labels}
    for v, data in tables.items():
        n = _state_table(data)["n_AMB_ILS"]
        out[v] = pd.cut(n, bins=bins, right=False, labels=labels).value_counts(normalize=True).reindex(labels).to_numpy()
    return pd.DataFrame(out)


def run(out_dir: Path = cfg.PILOT_RESULTS_DIR) -> None:
    tables = {v: pd.read_parquet(d / "dataset.parquet") for v, (d, _) in VERSIONS.items()}
    plans = {v: pd.read_parquet(d / "states.parquet") for v, (d, _) in VERSIONS.items()}
    if len({frozenset(t["scenario_id"]) for t in tables.values()}) != 1:
        raise RuntimeError("Le versioni non hanno gli stessi scenari")

    # la v4 anche separata per tipo di stato
    for kind in ["uniforme", "guidato"]:
        tables[f"v4 {kind}"] = tables["v4"][tables["v4"]["state_kind"] == kind]
        plans[f"v4 {kind}"] = plans["v4"][plans["v4"]["state_kind"] == kind]

    states = pd.DataFrame({v: state_metrics(tables[v], plans[v]) for v in tables}).rename_axis("misura").reset_index()
    draws = pd.DataFrame({v: draw_metrics(tables[v]) for v in tables}).rename_axis("misura").reset_index()
    ils = ils_distribution(tables)

    keys = ["covariate", "braccio"]
    rf, spread = None, None
    for v, (_, res) in VERSIONS.items():
        part = pd.read_csv(res / "random_forest.csv")[keys + ["n_train", "media_tau", "r2_rf", "pehe_rf", "r2_media", "riduzione_pehe"]]
        part = part.rename(columns={c: f"{c}_{v}" for c in part.columns if c not in keys})
        by = pd.read_csv(res / "random_forest_per_scenario.csv").groupby(keys, sort=False)["r2_rf"].min().reset_index()
        by = by.rename(columns={"r2_rf": f"r2_min_{v}"})
        rf = part if rf is None else rf.merge(part, on=keys)
        spread = by if spread is None else spread.merge(by, on=keys)
    rf = rf.merge(spread, on=keys)

    states.to_csv(out_dir / "confronto_stati.csv", index=False)
    draws.to_csv(out_dir / "confronto_sorteggi.csv", index=False)
    ils.to_csv(out_dir / "confronto_ils.csv", index=False)
    rf.to_csv(out_dir / "confronto_random_forest.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 70)
    print("Stati\n", states.round(3).to_string(index=False))
    print("\nSorteggi ed effetti\n", draws.round(3).to_string(index=False))
    print("\nQuota di stati per numero di ILS\n", ils.round(3).to_string(index=False))
    show = [c for c in rf.columns if c in keys or c.endswith(("_v4", "_v5"))]
    print("\nRandom forest\n", rf[show].round(3).to_string(index=False))
    # stessi dati, seed e colonne: gli insiemi A e B devono ridare i numeri della v4
    same_rf = np.allclose(rf["r2_rf_v4"], rf["r2_rf_v5"], atol=1e-12) and np.allclose(rf["pehe_rf_v4"], rf["pehe_rf_v5"], atol=1e-12)
    print("\nInsiemi A e B della v5 identici alla v4:", same_rf)

    # stati uniformi: stessi generatori della v3, quindi devono coincidere
    v4 = plans["v4 uniforme"]
    v3 = plans["v3"]
    common = v3[v3["state_id"].isin(v4["state_id"].unique())]
    same = (common.sort_values(["scenario_id", "state_id", "site_id"])["site_id"].to_numpy().tolist()
            == v4.sort_values(["scenario_id", "state_id", "site_id"])["site_id"].to_numpy().tolist())
    print("\nStati uniformi della v4 identici agli stati della v3:", same)


if __name__ == "__main__":
    run()
