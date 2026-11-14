# -*- coding: utf-8 -*-
"""
cate/experiments/gate.py — Cancello (passo 5): greedy con effetti veri contro l'oracolo.

Per i primi N scenari di validation confronta oracolo, greedy e greedy + scambi locali su copertura, medici,
costo e tempo. I costi vengono dalle stesse formule di solve_mip (come run_summary.csv).
Attenzione nella lettura: con lambda_cost = 0 l'oracolo non minimizza i costi, quindi il suo costo non è un minimo.
Il planner è quello fisso (config.PLANNER_DEFAULT); la versione del cancello del 2 nov resta con --planner attuale.
Nelle tabelle cov_greedy è il greedy del planner scelto, cov_swap il piano finale.

Uscite in cate/results/gate_val<n>_<planner>/: gate_table (parquet e csv), plans.parquet, meta.json.

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.gate --n 150 --riusa-oracolo
    python -m cate.experiments.gate --n 150 --riusa-oracolo --planner attuale --out <cartella>
    python -m cate.experiments.gate --solo-controllo
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES, CoverageSimulator
from cate.models.true_effects import TrueEffects
from cate.planner import Limits, SlotCatalog, build_plan, greedy_plan

TOL = 1e-6
PLANNER_CRITERION = {"insieme": "ratio", "attuale": "gain"}
PLANNER_DESCRIPTION = {
    "insieme": {"criterio_greedy": "guadagno / costo marginale sul budget, solo con limite di budget; senza limite guadagno",
                "scambi": "un mezzo con qualsiasi tipo e base entro le risorse (ILS esistenti: solo base); a copertura uguale vale il "
                          "risparmio sul budget; poi aggiunte con le risorse liberate"},
    "attuale": {"criterio_greedy": "guadagno di copertura; a parità mezzo esistente, poi costo, poi alfabetico",
                "scambi": "spostamento di base di un mezzo (stesso tipo e origine), il migliore a ogni iterazione"},
}


def oracle_plan(run_dir: Path) -> List[str]:
    """Slot scelti dall'oracolo in un run."""
    return pd.read_csv(run_dir / "chosen_slots.csv")["site_id"].astype(str).tolist()


def check_reference(cat: SlotCatalog, sim: CoverageSimulator) -> bool:
    """Controllo preliminare: sul piano del run di riferimento vincoli, personale, costi e copertura
    calcolati qui devono coincidere con run_summary.csv dell'oracolo."""
    plan = oracle_plan(cfg.REFERENCE_RUN_DIR)
    scen = pd.Series(sc.reference_scenario())
    summ = pd.read_csv(cfg.REFERENCE_RUN_DIR / "run_summary.csv").iloc[0]
    viol = cat.violations(plan, Limits.from_scenario(scen))
    res = cat.resources(plan)
    cov = sim.coverage(cat.plan_pairs(plan))
    pairs = [(k, res[k], float(summ[k])) for k in
             ["doctors_used", "nurses_used", "purchase_cost", "opex_cost", "total_cost"]]
    pairs.append(("ANY_total_uncovered", cov["total_uncovered"], float(summ["ANY_total_uncovered"])))
    ok = not viol
    print(f"[CONTROLLO] piano di riferimento: {len(plan)} slot, violazioni: {viol or 'nessuna'}")
    for name, mine, theirs in pairs:
        same = abs(mine - theirs) <= TOL * max(1.0, abs(theirs))
        ok &= same
        print(f"  {name:22s} qui {mine:14.2f}   oracolo {theirs:14.2f}  {'OK' if same else 'DIVERSO'}")
    print("[OK] Vincoli e costi coincidono con l'oracolo." if ok else "[FALLITO] Vincoli o costi NON coincidono.")
    return ok


def _method_row(prefix: str, cat: SlotCatalog, sim: CoverageSimulator, plan: List[str]) -> dict:
    cov = sim.coverage(cat.plan_pairs(plan))
    res = cat.resources(plan)
    row = {f"cov_{prefix}": cov["total_pct"], f"uncovered_{prefix}": cov["total_uncovered"],
           f"doctors_{prefix}": res["doctors_used"], f"nurses_{prefix}": res["nurses_used"],
           f"cost_{prefix}": res["total_cost"], f"budget_used_{prefix}": res["budget_used"],
           f"n_vehicles_{prefix}": len(plan)}
    row.update({f"cov_{code}_{prefix}": cov[f"{code}_pct"] for code in CODES})
    return row


def _plan_rows(sid: str, method: str, cat: SlotCatalog, plan: List[str]) -> List[dict]:
    rows = []
    for s in plan:
        r = cat.rows[s]
        origin = "fisso" if r["is_fixed"] == 1 else ("esistente" if r["is_existing"] == 1 else "acquisto")
        rows.append({"scenario_id": sid, "method": method, "site_id": s, "tipo": r["tipo"],
                     "base": r["fixed_commune"], "origin": origin})
    return rows


def run_gate(n: int = cfg.GATE_N_SCENARIOS, out_dir: Optional[Path] = None, planner: str = cfg.PLANNER_DEFAULT,
             reuse_oracle: bool = False, split: str = "val", via_test: bool = False) -> pd.DataFrame:
    """reuse_oracle: legge i run già salvati in oracle_runs invece di rilanciare il solver, così il confronto resta
    sugli stessi piani dell'oracolo. Le cartelle storiche gate e gate_val150 non si sovrascrivono."""
    if split == "test" and not via_test:
        raise SystemExit("Il test si usa solo con --via-test, al via del protocollo (cate/PROTOCOLLO_TEST.md)")
    default = cfg.TEST_DIR / "cancello" if split == "test" else cfg.RESULTS_DIR / f"gate_val{n}_{planner}"
    out_dir = Path(out_dir) if out_dir else default
    if out_dir.resolve() in (cfg.GATE_DIR.resolve(), cfg.GATE_VAL150_DIR.resolve()):
        raise ValueError(f"{out_dir} è un risultato storico: usa un'altra cartella")
    out_dir.mkdir(parents=True, exist_ok=True)
    scen = sc.load_scenarios()
    val = scen[scen["split"] == split].sort_values("scenario_id").head(n)

    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    if not check_reference(cat, base_sim):
        raise SystemExit(1)

    rows, plan_rows = [], []
    for s in val.to_dict("records"):
        scenario = pd.Series(s)
        sid = str(s["scenario_id"])
        limits = Limits.from_scenario(scenario)
        sim = base_sim.for_scenario(sc.load_scenario_demand(sid), {k: s[f"T_{k}"] for k in CODES})
        effects = TrueEffects(sim, cat.types, cat.bases)

        # oracolo (senza limite di tempo: la soluzione è ottima, se non è vuota)
        if reuse_oracle:
            run_dir, t_oracle_wall = cfg.ORACLE_RUNS_DIR / sid, float("nan")
        else:
            t0 = time.perf_counter()
            run_dir = sc.run_oracle(scenario)
            t_oracle_wall = time.perf_counter() - t0
        summ = pd.read_csv(run_dir / "run_summary.csv").iloc[0]
        p_oracle = oracle_plan(run_dir)
        if not p_oracle:
            raise RuntimeError(f"L'oracolo non ha trovato soluzioni su {sid}")

        # greedy e scambi: il tempo del greedy è misurato a parte perché build_plan li esegue in sequenza
        t0 = time.perf_counter()
        greedy_plan(cat, effects, limits, PLANNER_CRITERION[planner])
        t_greedy = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_swap, info = build_plan(cat, effects, limits, planner)
        t_swap = max(0.0, time.perf_counter() - t0 - t_greedy)
        p_greedy, n_moves = info["greedy"], info["scambi"]

        # ogni piano passa dallo stesso controllo dei vincoli
        for name, plan in [("oracolo", p_oracle), ("greedy", p_greedy), ("scambi", p_swap)]:
            viol = cat.violations(plan, limits)
            if viol:
                raise RuntimeError(f"Piano {name} non ammissibile su {sid}: {viol}")

        row = {"scenario_id": sid, "doctors_total": s["doctors_total"], "nurses_total": s["nurses_total"],
               "budget_total": s["budget_total"], "threshold_factor": s["threshold_factor"],
               "total_missions": s["total_missions"]}
        row.update(_method_row("oracle", cat, sim, p_oracle))
        row.update(_method_row("greedy", cat, sim, p_greedy))
        row.update(_method_row("swap", cat, sim, p_swap))

        # il simulatore e le formule dei costi devono coincidere con l'oracolo anche su questo scenario
        diffs = {"copertura": row["uncovered_oracle"] - float(summ["ANY_total_uncovered"]),
                 "costo": row["cost_oracle"] - float(summ["total_cost"]),
                 "medici": row["doctors_oracle"] - float(summ["doctors_used"])}
        bad = {k: v for k, v in diffs.items() if abs(v) > 1e-3}
        if bad:
            raise RuntimeError(f"Simulatore e oracolo non coincidono su {sid}: {bad}")

        row["gap_greedy"] = row["cov_oracle"] - row["cov_greedy"]
        row["gap_swap"] = row["cov_oracle"] - row["cov_swap"]
        row.update({"n_type_changes": info["cambi_tipo"], "n_origin_changes": info["cambi_origine"], "n_additions": info["aggiunte"]})
        row.update({"n_moves": n_moves, "time_oracle_solver_sec": float(summ["elapsed_sec"]),
                    "time_oracle_wall_sec": t_oracle_wall, "time_greedy_sec": t_greedy,
                    "time_swap_sec": t_swap})
        rows.append(row)
        plan_rows += _plan_rows(sid, "oracle", cat, p_oracle)
        plan_rows += _plan_rows(sid, "greedy", cat, p_greedy)
        plan_rows += _plan_rows(sid, "swap", cat, p_swap)
        print(f"[{sid}] oracolo {row['cov_oracle']:.3f}%  greedy {row['cov_greedy']:.3f}%  "
              f"scambi {row['cov_swap']:.3f}%  ({n_moves} spostamenti)")

    table = pd.DataFrame(rows)
    table.to_parquet(out_dir / "gate_table.parquet", index=False)
    table.to_csv(out_dir / "gate_table.csv", index=False)
    pd.DataFrame(plan_rows).to_parquet(out_dir / "plans.parquet", index=False)
    meta = {
        "creato": datetime.now().isoformat(timespec="seconds"),
        "versione_codice": sc._code_version(),
        "scenari": table["scenario_id"].tolist(),
        "scenario_seed": cfg.SCENARIO_SEED,
        "split_seed": cfg.SPLIT_SEED,
        "planner": planner,
        **PLANNER_DESCRIPTION[planner],
        "oracolo_riusato": reuse_oracle,
        "split": split,
        "oracolo_config_fissa": cfg.ORACLE_FIXED,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Risultati in {out_dir}")
    return table


def main():
    ap = argparse.ArgumentParser(description="Cancello: greedy con effetti veri contro l'oracolo.")
    ap.add_argument("--n", type=int, default=cfg.GATE_N_SCENARIOS)
    ap.add_argument("--solo-controllo", action="store_true", help="Solo il controllo sul run di riferimento")
    ap.add_argument("--planner", choices=cfg.PLANNERS, default=cfg.PLANNER_DEFAULT)
    ap.add_argument("--out", help="Cartella dei risultati (predefinita: cate/results/gate_val<n>_<planner>)")
    ap.add_argument("--riusa-oracolo", action="store_true", help="Legge i run salvati in oracle_runs invece di rilanciare il solver")
    ap.add_argument("--split", choices=["val", "test"], default="val", help="test: confronto finale, con --via-test (cate/PROTOCOLLO_TEST.md)")
    ap.add_argument("--via-test", action="store_true")
    args = ap.parse_args()
    if args.solo_controllo:
        sys.exit(0 if check_reference(SlotCatalog(cfg.DATA_DIR), CoverageSimulator(cfg.DATA_DIR)) else 1)
    run_gate(args.n, args.out, args.planner, args.riusa_oracolo, args.split, args.via_test)


if __name__ == "__main__":
    main()
