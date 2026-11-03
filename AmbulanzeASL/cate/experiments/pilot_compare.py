# -*- coding: utf-8 -*-
"""
cate/experiments/pilot_compare.py — Confronto tra due versioni del pilota CATE sugli stessi scenari.

Prima = stati tagliati per numero di mezzi (cate/data/cate_pilot_v1, risultati in cate/results/pilot_cate_v1).
Dopo = stati estratti per quota di risorse (cate/data/cate_pilot, risultati in cate/results/pilot_cate).
Il pilota v1 è conservato così com'è: il codice attuale non lo rigenera.

Scrive in cate/results/pilot_cate/: confronto_stati.csv, confronto_sorteggi.csv, confronto_random_forest.csv.

Uso (dalla cartella AmbulanzeASL, dopo python -m cate.experiments.pilot_cate):
    python -m cate.experiments.pilot_compare
"""

from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate.dataset import VEHICLE_ARMS

ZERO = 1e-9
DOCTOR_ARMS = ["AUTO_MED", "AMB_ALS", "CMR"]
V1_DATA = cfg.GEN_DATA_DIR / "cate_pilot_v1"
V1_RESULTS = cfg.RESULTS_DIR / "pilot_cate_v1"


def state_metrics(data: pd.DataFrame, states: pd.DataFrame) -> dict:
    s = data.groupby(["scenario_id", "state_id"]).first()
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
    return out


def draw_metrics(data: pd.DataFrame) -> dict:
    tau = data[[f"tau_{a}" for a in VEHICLE_ARMS]].to_numpy()
    adm = data[[f"adm_{a}" for a in VEHICLE_ARMS]].to_numpy()
    w = data["W_arm"] != "NONE"
    out = {"sorteggi non ammissibili, tutti i bracci": 1 - data.apply(lambda r: r[f"adm_{r['W_arm']}"], axis=1).mean()}
    for a in VEHICLE_ARMS:
        part = data[data["W_arm"] == a]
        out[f"sorteggi non ammissibili, {a}"] = 1 - part[f"adm_{a}"].mean()
    out["sorteggi non ammissibili, escluso NONE"] = 1 - data[w].apply(lambda r: r[f"adm_{r['W_arm']}"], axis=1).mean()
    out["righe senza braccio utile (ammesso con effetto > 0)"] = 1 - ((tau > ZERO) & adm).any(axis=1).mean()
    out["righe senza braccio utile, anche ignorando i vincoli"] = 1 - (tau > ZERO).any(axis=1).mean()
    out["righe senza mezzi con medico ammessi"] = 1 - data[[f"adm_{a}" for a in DOCTOR_ARMS]].any(axis=1).mean()
    for a in VEHICLE_ARMS:
        out[f"effetti nulli, {a}"] = (data[f"tau_{a}"].abs() <= ZERO).mean()
        out[f"effetto medio, {a}"] = data[f"tau_{a}"].mean()
    return out


def side_by_side(before: dict, after: dict) -> pd.DataFrame:
    return pd.DataFrame({"misura": list(before), "prima": list(before.values()), "dopo": [after[k] for k in before]})


def run(out_dir: Path = cfg.PILOT_RESULTS_DIR) -> None:
    d0, s0 = pd.read_parquet(V1_DATA / "dataset.parquet"), pd.read_parquet(V1_DATA / "states.parquet")
    d1, s1 = pd.read_parquet(cfg.CATE_PILOT_DIR / "dataset.parquet"), pd.read_parquet(cfg.CATE_PILOT_DIR / "states.parquet")
    if set(d0["scenario_id"]) != set(d1["scenario_id"]):
        raise RuntimeError("Le due versioni non hanno gli stessi scenari")

    states = side_by_side(state_metrics(d0, s0), state_metrics(d1, s1))
    draws = side_by_side(draw_metrics(d0), draw_metrics(d1))

    rf0 = pd.read_csv(V1_RESULTS / "random_forest.csv")
    rf1 = pd.read_csv(cfg.PILOT_RESULTS_DIR / "random_forest.csv")
    keys = ["covariate", "braccio"]
    cols = ["media_tau", "r2_rf", "pehe_rf", "r2_media", "pehe_media", "riduzione_pehe"]
    rf = rf0[keys + cols].merge(rf1[keys + cols], on=keys, suffixes=("_prima", "_dopo"))
    scen0 = pd.read_csv(V1_RESULTS / "random_forest_per_scenario.csv")
    scen1 = pd.read_csv(cfg.PILOT_RESULTS_DIR / "random_forest_per_scenario.csv")
    spread = (scen0.groupby(keys, sort=False)["r2_rf"].agg(r2_min_prima="min", r2_max_prima="max").reset_index()
              .merge(scen1.groupby(keys, sort=False)["r2_rf"].agg(r2_min_dopo="min", r2_max_dopo="max").reset_index(), on=keys))
    rf = rf.merge(spread, on=keys)

    states.to_csv(out_dir / "confronto_stati.csv", index=False)
    draws.to_csv(out_dir / "confronto_sorteggi.csv", index=False)
    rf.to_csv(out_dir / "confronto_random_forest.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    print("Stati\n", states.round(3).to_string(index=False))
    print("\nSorteggi ed effetti\n", draws.round(3).to_string(index=False))
    print("\nRandom forest\n", rf.round(3).to_string(index=False))
    same_w = np.array_equal(d0.sort_values(["scenario_id", "state_id", "base"])["W"].to_numpy(),
                            d1.sort_values(["scenario_id", "state_id", "base"])["W"].to_numpy())
    print("\nW identico tra le due versioni:", same_w)


if __name__ == "__main__":
    run()
