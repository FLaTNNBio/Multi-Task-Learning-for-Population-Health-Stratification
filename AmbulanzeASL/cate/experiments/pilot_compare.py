# -*- coding: utf-8 -*-
"""
cate/experiments/pilot_compare.py — Confronto tra le versioni del pilota CATE sugli stessi scenari.

v1 = stati tagliati per numero di mezzi (cate/data/cate_pilot_v1, cate/results/pilot_cate_v1);
v2 = quota di risorse (cate/data/cate_pilot_v2, cate/results/pilot_cate_v2);
v3 = numero di ILS esistenti estratto + quota di risorse (cate/data/cate_pilot, cate/results/pilot_cate).
v1 e v2 sono conservate così come sono: il codice attuale non le rigenera.

Riporta anche i piani del greedy con effetti veri sugli stessi scenari, per vedere se gli stati del dataset coprono
le situazioni che il greedy attraversa.

Scrive in cate/results/pilot_cate/: confronto_stati.csv, confronto_sorteggi.csv, confronto_ils.csv,
confronto_random_forest.csv, greedy_vs_stati.csv.

Uso (dalla cartella AmbulanzeASL, dopo python -m cate.experiments.pilot_cate):
    python -m cate.experiments.pilot_compare
"""

from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CoverageSimulator
from cate.dataset import VEHICLE_ARMS, scenario_tools
from cate.planner import Limits, SlotCatalog, greedy_plan

ZERO = 1e-9
DOCTOR_ARMS = ["AUTO_MED", "AMB_ALS", "CMR"]
VERSIONS = {
    "v1": (cfg.GEN_DATA_DIR / "cate_pilot_v1", cfg.RESULTS_DIR / "pilot_cate_v1"),
    "v2": (cfg.GEN_DATA_DIR / "cate_pilot_v2", cfg.RESULTS_DIR / "pilot_cate_v2"),
    "v3": (cfg.CATE_PILOT_DIR, cfg.PILOT_RESULTS_DIR),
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


def ils_distribution(tables: dict) -> pd.DataFrame:
    """Numero di stati per numero di ILS presenti (esistenti più acquistati)."""
    labels = [str(i) for i in range(7)] + ["7-10", "oltre 10"]
    bins = list(range(8)) + [11, np.inf]
    out = {"n_ILS": labels}
    for v, data in tables.items():
        n = _state_table(data)["n_AMB_ILS"]
        out[v] = pd.cut(n, bins=bins, right=False, labels=labels).value_counts().reindex(labels).to_numpy()
    return pd.DataFrame(out)


def greedy_vs_states(data: pd.DataFrame) -> pd.DataFrame:
    """Per ogni scenario: piano finale del greedy con effetti veri e massimi raggiunti dagli stati del dataset."""
    scen = sc.load_scenarios().set_index("scenario_id", drop=False)
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    states = _state_table(data).reset_index()
    rows = []
    for sid, part in states.groupby("scenario_id"):
        s = scen.loc[sid]
        _, effects, _ = scenario_tools(s, base_sim, cat)
        plan = greedy_plan(cat, effects, Limits.from_scenario(s))
        counts = pd.Series([t for t, _ in cat.plan_pairs(plan)]).value_counts()
        res = cat.resources(plan)
        doctor_vehicles = sum(int(counts.get(t, 0)) for t in DOCTOR_ARMS)
        rows.append({
            "scenario_id": sid, "greedy_n_ILS": int(counts.get("AMB_ILS", 0)), "stati_max_n_ILS": part["n_AMB_ILS"].max(),
            "greedy_mezzi_medico": doctor_vehicles, "stati_max_mezzi_medico": part[[f"n_{t}" for t in DOCTOR_ARMS]].sum(axis=1).max(),
            "greedy_medici_residui": s["doctors_total"] - res["doctors_used"], "stati_min_medici_residui": part["doctors_left"].min(),
        })
    return pd.DataFrame(rows)


def run(out_dir: Path = cfg.PILOT_RESULTS_DIR) -> None:
    tables = {v: pd.read_parquet(d / "dataset.parquet") for v, (d, _) in VERSIONS.items()}
    plans = {v: pd.read_parquet(d / "states.parquet") for v, (d, _) in VERSIONS.items()}
    if len({frozenset(t["scenario_id"]) for t in tables.values()}) != 1:
        raise RuntimeError("Le versioni non hanno gli stessi scenari")

    states = pd.DataFrame({v: state_metrics(tables[v], plans[v]) for v in VERSIONS}).rename_axis("misura").reset_index()
    draws = pd.DataFrame({v: draw_metrics(tables[v]) for v in VERSIONS}).rename_axis("misura").reset_index()
    ils = ils_distribution(tables)
    greedy = greedy_vs_states(tables["v3"])

    keys = ["covariate", "braccio"]
    rf, spread = None, None
    for v, (_, res) in VERSIONS.items():
        part = pd.read_csv(res / "random_forest.csv")[keys + ["media_tau", "r2_rf", "pehe_rf", "r2_media", "riduzione_pehe"]]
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
    greedy.to_csv(out_dir / "greedy_vs_stati.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 70)
    print("Stati\n", states.round(3).to_string(index=False))
    print("\nSorteggi ed effetti\n", draws.round(3).to_string(index=False))
    print("\nNumero di stati per numero di ILS\n", ils.to_string(index=False))
    print("\nRandom forest\n", rf.round(3).to_string(index=False))
    print("\nGreedy e stati del dataset\n", greedy.round(1).to_string(index=False))
    print("\nScenari dove il greedy ha più ILS di ogni stato:", int((greedy["greedy_n_ILS"] > greedy["stati_max_n_ILS"]).sum()),
          "| più mezzi con medico:", int((greedy["greedy_mezzi_medico"] > greedy["stati_max_mezzi_medico"]).sum()))
    order = ["scenario_id", "state_id", "base"]
    print("W identico tra le versioni:", all(
        np.array_equal(tables["v1"].sort_values(order)["W"].to_numpy(), t.sort_values(order)["W"].to_numpy()) for t in tables.values()))


if __name__ == "__main__":
    run()
