# -*- coding: utf-8 -*-
"""
cate/experiments/baselines.py — Riferimenti bassi sui 150 scenari di validation del cancello.

Calcola con il simulatore la copertura di:
  (a) flotta attuale nelle posizioni attuali (segnalando gli scenari dove viola i vincoli);
  (b) piano casuale ammissibile (cate.planner.random_plan), media su N estrazioni;
e la quota di miglioramento recuperata da greedy e greedy + scambi:
    (metodo - flotta attuale) / (oracolo - flotta attuale).

Dove la flotta attuale viola i vincoli non è un punto di partenza ammissibile: la quota non è confrontabile,
quindi il riepilogo principale usa solo gli scenari dove la flotta è ammissibile.

Legge gate_table.parquet da config.GATE_REF_DIR (planner fisso) e scrive nella stessa cartella: baselines_table (parquet e csv),
baselines_riepilogo.csv, flotta_violazioni.csv, random_plans.parquet, baselines_meta.json.

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.baselines
    python -m cate.experiments.baselines --split test --via-test     # confronto finale: cate/results/test/cancello
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES, CoverageSimulator
from cate.models.true_effects import TrueEffects
from cate.planner import Limits, SlotCatalog, random_plan

METHODS = {"greedy": "recovered_greedy", "greedy+scambi": "recovered_swap"}


def _recovered(method: pd.Series, fleet: pd.Series, oracle: pd.Series) -> pd.Series:
    """Quota recuperata; non definita se l'oracolo non migliora la flotta attuale."""
    den = oracle - fleet
    return ((method - fleet) / den).where(den > 1e-9)


def _summary(df: pd.DataFrame, group: str) -> list:
    rows = []
    for name, col in METHODS.items():
        q = df[col].dropna()
        cov_col = {"greedy": "cov_greedy", "greedy+scambi": "cov_swap"}[name]
        used = df.loc[q.index]
        rows.append({
            "gruppo": group, "metodo": name, "n_scenari": len(df), "n_quota_definita": len(q),
            "quota_media": q.mean(), "quota_mediana": q.median(), "quota_p10": q.quantile(0.10), "quota_min": q.min(),
            # quota complessiva: somma dei punti recuperati su somma dei punti recuperabili
            "quota_aggregata": (used[cov_col] - used["cov_fleet"]).sum() / (used["cov_oracle"] - used["cov_fleet"]).sum(),
        })
    return rows


def run(in_dir: Path = cfg.GATE_REF_DIR, n_random: int = cfg.N_RANDOM_PLANS) -> pd.DataFrame:
    gate = pd.read_parquet(in_dir / "gate_table.parquet")
    scen = sc.load_scenarios().set_index("scenario_id")
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)

    fleet = cat.current_fleet
    res = cat.resources(fleet)
    print(f"[FLOTTA] {len(fleet)} mezzi: {pd.Series([t for t, _ in cat.plan_pairs(fleet)]).value_counts().to_dict()}")
    print(f"         medici {res['doctors_used']:.0f}, infermieri {res['nurses_used']:.0f}, "
          f"costo sul budget {res['budget_used']:,.0f} €, costo totale {res['total_cost']:,.0f} €")
    ref_cov = base_sim.coverage(cat.plan_pairs(fleet))
    print(f"[FLOTTA] scenario di riferimento: copertura {ref_cov['total_pct']:.3f}%, "
          f"violazioni {cat.violations(fleet, Limits.from_scenario(pd.Series(sc.reference_scenario()))) or 'nessuna'}")

    rows, random_rows = [], []
    for g in gate.to_dict("records"):
        sid = g["scenario_id"]
        s = scen.loc[sid]
        limits = Limits.from_scenario(s)
        sim = base_sim.for_scenario(sc.load_scenario_demand(sid), {k: s[f"T_{k}"] for k in CODES})
        effects = TrueEffects(sim, cat.types, cat.bases)

        fleet_cov = sim.coverage(cat.plan_pairs(fleet))
        viol = cat.violations(fleet, limits)

        # un generatore per scenario: i risultati non dipendono dall'ordine né da quanti scenari si elaborano
        rng = np.random.default_rng([cfg.RANDOM_PLAN_SEED, int(sid[1:])])
        pcts, doctors, costs = [], [], []
        for draw in range(n_random):
            plan = random_plan(cat, effects, limits, rng)
            bad = cat.violations(plan, limits)
            if bad:
                raise RuntimeError(f"Piano casuale non ammissibile su {sid}: {bad}")
            pcts.append(sim.coverage(cat.plan_pairs(plan))["total_pct"])
            r = cat.resources(plan)
            doctors.append(r["doctors_used"])
            costs.append(r["total_cost"])
            random_rows += [{"scenario_id": sid, "draw": draw, "site_id": x} for x in plan]

        rows.append({
            "scenario_id": sid, "doctors_total": g["doctors_total"], "nurses_total": g["nurses_total"],
            "budget_total": g["budget_total"], "threshold_factor": g["threshold_factor"],
            "cov_fleet": fleet_cov["total_pct"], "cov_ROSSO_fleet": fleet_cov["ROSSO_pct"],
            "cov_GIALLO_fleet": fleet_cov["GIALLO_pct"],
            "fleet_ok": not viol, "fleet_violations": "; ".join(viol),
            "cov_random_mean": float(np.mean(pcts)), "cov_random_std": float(np.std(pcts, ddof=1)),
            "cov_random_min": float(np.min(pcts)), "cov_random_max": float(np.max(pcts)),
            "doctors_random_mean": float(np.mean(doctors)), "cost_random_mean": float(np.mean(costs)),
            "cov_oracle": g["cov_oracle"], "cov_greedy": g["cov_greedy"], "cov_swap": g["cov_swap"],
        })

    t = pd.DataFrame(rows)
    t["recovered_greedy"] = _recovered(t["cov_greedy"], t["cov_fleet"], t["cov_oracle"])
    t["recovered_swap"] = _recovered(t["cov_swap"], t["cov_fleet"], t["cov_oracle"])
    t["recovered_random"] = _recovered(t["cov_random_mean"], t["cov_fleet"], t["cov_oracle"])
    t["fleet_above_oracle"] = t["cov_fleet"] > t["cov_oracle"] + 1e-9

    summary = pd.DataFrame(_summary(t[t["fleet_ok"]], "flotta ammissibile")
                           + _summary(t[~t["fleet_ok"]], "flotta NON ammissibile")
                           + _summary(t, "tutti"))
    t.to_parquet(in_dir / "baselines_table.parquet", index=False)
    t.to_csv(in_dir / "baselines_table.csv", index=False)
    summary.to_csv(in_dir / "baselines_riepilogo.csv", index=False)
    t.loc[~t["fleet_ok"], ["scenario_id", "doctors_total", "nurses_total", "budget_total", "fleet_violations",
                           "cov_fleet", "cov_oracle", "fleet_above_oracle"]].to_csv(
        in_dir / "flotta_violazioni.csv", index=False)
    pd.DataFrame(random_rows).to_parquet(in_dir / "random_plans.parquet", index=False)
    meta = {
        "creato": datetime.now().isoformat(timespec="seconds"),
        "versione_codice": sc._code_version(),
        "random_seed": cfg.RANDOM_PLAN_SEED,
        "n_estrazioni": n_random,
        "piano_casuale": "ILS esistenti in basi a caso, poi (tipo, base) uniformi tra le ammissibili fino a esaurire "
                         "le risorse; a parità di coppia si usa prima un mezzo esistente",
        "quota_recuperata": "(metodo - flotta) / (oracolo - flotta), non definita se oracolo <= flotta",
    }
    (in_dir / "baselines_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nCopertura media (%), per ammissibilità della flotta")
    print(t.groupby("fleet_ok")[["cov_fleet", "cov_random_mean", "cov_greedy", "cov_swap", "cov_oracle"]]
          .agg("mean").round(2).assign(n=t.groupby("fleet_ok").size()).to_string())
    print("\nRiepilogo copertura su tutti i 150")
    print(t[["cov_fleet", "cov_random_mean", "cov_greedy", "cov_swap", "cov_oracle"]].describe().round(2).to_string())
    print("\nQuota recuperata")
    print(summary.round(3).to_string(index=False))
    print("\nViolazioni della flotta:", int((~t["fleet_ok"]).sum()), "scenari; oltre l'oracolo:",
          int(t["fleet_above_oracle"].sum()), "; violazioni per motivo:")
    print(t.loc[~t["fleet_ok"], "fleet_violations"].str.replace(r"[\d\.,]+", "N", regex=True).value_counts().to_string())
    print("\nFlotta peggiore del casuale:", int((t["cov_random_mean"] > t["cov_fleet"]).sum()), "scenari  |  "
          "deviazione std media del casuale:", round(t["cov_random_std"].mean(), 2),
          " |  greedy peggiore della flotta (ammissibile):",
          int((t.loc[t["fleet_ok"], "cov_greedy"] < t.loc[t["fleet_ok"], "cov_fleet"]).sum()))
    print("Peggiori 5 per quota con scambi (flotta ammissibile):")
    print(t[t["fleet_ok"]].nsmallest(5, "recovered_swap")[["scenario_id", "budget_total", "cov_fleet", "cov_swap",
                                                           "cov_oracle", "recovered_greedy", "recovered_swap"]]
          .round(3).to_string(index=False))
    print(f"[OK] Risultati in {in_dir}")
    return t


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Riferimenti bassi (flotta attuale, piani casuali) sugli scenari del cancello.")
    ap.add_argument("--cartella", help="Cartella con gate_table.parquet (predefinita: cfg.GATE_REF_DIR; test: cate/results/test/cancello)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--via-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.via_test:
        raise SystemExit("Il test si usa solo con --via-test, al via del protocollo (cate/PROTOCOLLO_TEST.md)")
    default = cfg.TEST_DIR / "cancello" if args.split == "test" else cfg.GATE_REF_DIR
    run(Path(args.cartella) if args.cartella else default)
