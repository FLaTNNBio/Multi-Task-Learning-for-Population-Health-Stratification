# -*- coding: utf-8 -*-
"""
cate/experiments/greedy_overlap.py — Quanto gli stati del dataset CATE si sovrappongono ai passi del greedy.

Per ogni scenario del dataset calcola la copertura di ogni stato e di ogni passo del greedy con effetti veri, dai soli
PSAUT al piano finale, e riporta per versione del dataset e tipo di stato:
  - distribuzione della copertura;
  - sovrapposizione delle due distribuzioni (somma dei minimi degli istogrammi a passi di 5 punti: 1 = identiche, 0 = disgiunte),
    su tutti gli scenari e in media dentro lo scenario;
  - quota di passi del greedy con copertura sopra tutti gli stati dello scenario;
  - quota di passi con uno stato vicino sia per copertura (entro NEAR_COVERAGE punti) sia per mezzi con medico (entro NEAR_DOCTOR).

Il greedy qui serve solo come riferimento: gli effetti veri non entrano nel dataset attraverso questo script.

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.greedy_overlap
    python -m cate.experiments.greedy_overlap --dati nome=cartella --dati altro=cartella --out cartella
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CoverageSimulator
from cate.dataset import scenario_tools
from cate.planner import Limits, SlotCatalog, greedy_plan

BINS = np.arange(0, 105, 5)
NEAR_COVERAGE = 3.0
NEAR_DOCTOR = 2
DOCTOR_TYPES = {"AUTO_MED", "AMB_ALS", "CMR"}
QUANTILES = {"min": 0, "p10": 0.10, "p25": 0.25, "mediana": 0.50, "p75": 0.75, "p90": 0.90, "max": 1}
DEFAULT_DATASETS = {"v3": cfg.GEN_DATA_DIR / "cate_pilot_v3", "v5": cfg.CATE_PILOT_DIR}   # la v5 ha gli stessi stati della v4


def _describe(cov: list, pairs: list) -> dict:
    """Copertura e mezzi con medico di un piano, PSAUT esclusi dal conteggio."""
    types = [t for t, _ in pairs]
    return {"copertura": cov, "mezzi_medico": sum(t in DOCTOR_TYPES for t in types), "n_ILS": types.count("AMB_ILS")}


def greedy_steps(scenario_ids: list, base_sim: CoverageSimulator, cat: SlotCatalog) -> pd.DataFrame:
    """Una riga per ogni passo del greedy: dal piano con i soli PSAUT a quello finale."""
    scen = sc.load_scenarios().set_index("scenario_id", drop=False)
    rows = []
    for sid in scenario_ids:
        s = scen.loc[sid]
        sim, effects, _ = scenario_tools(s, base_sim, cat)
        plan = greedy_plan(cat, effects, Limits.from_scenario(s), "gain")   # il confronto con cui si è scelta la potenza degli stati guidati
        for i in range(len(cat.fixed_ids), len(plan) + 1):
            pairs = cat.plan_pairs(plan[:i])
            rows.append({"scenario_id": sid, "passo": i - len(cat.fixed_ids), **_describe(sim.coverage(pairs)["total_pct"], pairs)})
    return pd.DataFrame(rows)


def state_coverage(data_dir: Path, base_sim: CoverageSimulator, cat: SlotCatalog) -> pd.DataFrame:
    """Una riga per ogni stato del dataset. Le versioni senza state_kind hanno solo stati uniformi."""
    states = pd.read_parquet(data_dir / "states.parquet")
    if "state_kind" not in states:
        states["state_kind"] = "uniforme"
    scen = sc.load_scenarios().set_index("scenario_id", drop=False)
    rows = []
    for sid, part in states.groupby("scenario_id"):
        sim, _, _ = scenario_tools(scen.loc[sid], base_sim, cat)
        for (state_id, kind), g in part.groupby(["state_id", "state_kind"]):
            pairs = cat.plan_pairs(g["site_id"].tolist())
            rows.append({"scenario_id": sid, "state_id": state_id, "state_kind": kind,
                         **_describe(sim.coverage(pairs)["total_pct"], pairs)})
    return pd.DataFrame(rows)


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    pa = np.histogram(a, BINS)[0] / len(a)
    pb = np.histogram(b, BINS)[0] / len(b)
    return float(np.minimum(pa, pb).sum())


def summarize(states: pd.DataFrame, steps: pd.DataFrame) -> dict:
    out = {"n_stati": len(states), **{k: states["copertura"].quantile(q) for k, q in QUANTILES.items()}}
    out["sovrapposizione"] = _overlap(states["copertura"].to_numpy(), steps["copertura"].to_numpy())
    within, above, near, gap = [], [], [], []
    for sid, g in steps.groupby("scenario_id"):
        st = states[states["scenario_id"] == sid]
        within.append(_overlap(st["copertura"].to_numpy(), g["copertura"].to_numpy()))
        above.append((g["copertura"] > st["copertura"].max()).to_numpy())
        dc = np.abs(g["copertura"].to_numpy()[:, None] - st["copertura"].to_numpy()[None])
        dd = np.abs(g["mezzi_medico"].to_numpy()[:, None] - st["mezzi_medico"].to_numpy()[None])
        near.append(((dc <= NEAR_COVERAGE) & (dd <= NEAR_DOCTOR)).any(axis=1))
        gap.append(g["copertura"].iloc[-1] - st["copertura"].max())
    out["sovrapposizione_dentro_scenario"] = float(np.mean(within))
    out["quota_passi_sopra_tutti"] = float(np.concatenate(above).mean())
    out["quota_passi_con_stato_vicino"] = float(np.concatenate(near).mean())
    out["scarto_finale_medio"] = float(np.mean(gap))
    return out


def run(datasets: Dict[str, Path] = DEFAULT_DATASETS, out_dir: Path = cfg.PILOT_RESULTS_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)

    all_states = {v: state_coverage(Path(d), base_sim, cat) for v, d in datasets.items()}
    ids = [set(t["scenario_id"]) for t in all_states.values()]
    if any(i != ids[0] for i in ids):
        raise RuntimeError("Le versioni non hanno gli stessi scenari")
    steps = greedy_steps(sorted(ids[0]), base_sim, cat)

    rows = [{"versione": "greedy", "stati": "passi", "n_stati": len(steps),
             **{k: steps["copertura"].quantile(q) for k, q in QUANTILES.items()}}]
    for v, t in all_states.items():
        groups = {"tutti": t, **{k: g for k, g in t.groupby("state_kind")}} if t["state_kind"].nunique() > 1 else {"tutti": t}
        for name, part in groups.items():
            rows.append({"versione": v, "stati": name, **summarize(part, steps)})
    summary = pd.DataFrame(rows)

    finals = steps.groupby("scenario_id").last().reset_index()
    last = list(all_states.values())[-1]
    per_scenario = finals.rename(columns={"copertura": "greedy_finale", "passo": "greedy_passi", "mezzi_medico": "greedy_mezzi_medico",
                                          "n_ILS": "greedy_n_ILS"}).merge(
        last.groupby("scenario_id").agg(stati_min=("copertura", "min"), stati_max=("copertura", "max"),
                                        stati_max_mezzi_medico=("mezzi_medico", "max"), stati_max_n_ILS=("n_ILS", "max")).reset_index(),
        on="scenario_id")
    hist = pd.DataFrame({"da": BINS[:-1], "a": BINS[1:], "passi_greedy": np.histogram(steps["copertura"], BINS)[0]})
    for v, t in all_states.items():
        hist[f"stati_{v}"] = np.histogram(t["copertura"], BINS)[0]

    summary.to_csv(out_dir / "greedy_overlap_riepilogo.csv", index=False)
    per_scenario.to_csv(out_dir / "greedy_overlap_scenari.csv", index=False)
    hist.to_csv(out_dir / "greedy_overlap_istogramma.csv", index=False)
    steps.to_csv(out_dir / "greedy_passi.csv", index=False)
    (out_dir / "greedy_overlap_meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(),
        "dati": {v: str(d) for v, d in datasets.items()}, "stato_vicino": {"copertura_punti": NEAR_COVERAGE, "mezzi_medico": NEAR_DOCTOR},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print(summary.round(3).to_string(index=False))
    print("\nIstogramma\n", hist[hist.iloc[:, 2:].sum(axis=1) > 0].to_string(index=False))
    print("\nPer scenario\n", per_scenario.round(1).to_string(index=False))
    print(f"[OK] Risultati in {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Sovrapposizione tra stati del dataset CATE e passi del greedy.")
    ap.add_argument("--dati", action="append", help="nome=cartella del dataset, ripetibile")
    ap.add_argument("--out", default=str(cfg.PILOT_RESULTS_DIR))
    args = ap.parse_args()
    datasets = dict(x.split("=", 1) for x in args.dati) if args.dati else DEFAULT_DATASETS
    run(datasets, Path(args.out))


if __name__ == "__main__":
    main()
