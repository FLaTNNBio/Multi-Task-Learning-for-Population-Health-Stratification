# -*- coding: utf-8 -*-
"""
cate/experiments/verify_algo_v2.py — Verifiche del bottone "Esegui algoritmo 2" (passo 12, cate/algo_v2.py).

1. piani: allocator_v2.py lanciato con i parametri di uno scenario di validation (oracle_command, cambiando solo lo script) deve
   dare lo stesso piano (site_id) e la stessa copertura di CMGP filtrato al passo 10c (cate/results/piani_modelli/n150);
2. budget: il budget "all" convertito in "purchase" (cate.algo_v2.purchase_budget) deve dare lo stesso vincolo intero di solve_mip
   dell'oracolo, su piani casuali e sul piano del bottone; e allocator_v2.py con --budget-mode all deve dare lo stesso piano.

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.verify_algo_v2 piani --n 5
    python -m cate.experiments.verify_algo_v2 budget
Risultati in cate/results/algo_v2/ (run in cate/results/algo_v2/runs/, fuori da git).
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.algo_v2 import purchase_budget
from cate.coverage import alloc

OUT = cfg.RESULTS_DIR / "algo_v2"
RUNS = OUT / "runs"
SCRIPT = cfg.ROOT / "allocator_v2.py"
REF = cfg.MODEL_PLANS_DIR / "n150"


def _command(s: pd.Series, out_dir: Path, extra=()) -> list:
    """Comando dell'oracolo sullo scenario (cate/scenarios.py: oracle_command) con allocator_v2.py al posto dell'oracolo."""
    data_dir = sc.prepare_oracle_data_dir(s)
    cmd = sc.oracle_command(s, data_dir, out_dir)
    assert cmd[1] == str(cfg.ORACLE_SCRIPT)
    cmd[1] = str(SCRIPT)
    return cmd + list(extra)


def _run(cmd: list, out_dir: Path) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # stampa dell'oracolo con "≈": in una pipe di Windows serve l'uscita in utf-8 (come nel lancio del test)
    res = subprocess.run(cmd, cwd=cfg.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    seconds = time.perf_counter() - t0
    (out_dir / "log.txt").write_text(subprocess.list2cmdline(cmd) + "\n\n" + res.stdout + "\n[stderr]\n" + res.stderr, encoding="utf-8")
    if res.returncode != 0:
        raise SystemExit(f"allocator_v2.py fallito (codice {res.returncode}): vedi {out_dir / 'log.txt'}")
    return seconds


def _coverage(out_dir: Path) -> float:
    c = pd.read_csv(out_dir / "coverage_summary.csv").set_index("codice")
    return 100.0 * float(c.loc["TOTAL", "covered"]) / float(c.loc["TOTAL", "chiamate"])


def verify_plans(n: int) -> None:
    table = pd.read_csv(REF / "tabella_cmgp_filtro.csv")
    plans = pd.read_parquet(REF / "piani_cmgp_filtro.parquet")
    scen = sc.load_scenarios().set_index("scenario_id")
    rows = []
    for sid in table["scenario_id"].head(n):
        s = scen.loc[sid].copy()
        s["scenario_id"] = sid
        assert s["split"] == "val"
        out_dir = RUNS / sid
        seconds = _run(_command(s, out_dir), out_dir)
        mine = set(pd.read_csv(out_dir / "chosen_slots.csv")["site_id"].astype(str))
        ref = set(plans.loc[plans["scenario_id"] == sid, "site_id"].astype(str))
        # copertura di run_summary.csv: stessa formula del 10c, 100 × (1 − scoperte / totale); quella di coverage_summary.csv
        # (coperte / chiamate) può differire nell'ultima cifra per l'ordine delle somme
        summ = pd.read_csv(out_dir / "run_summary.csv").iloc[0]
        cov, cov_ref = float(summ["ANY_total_pct"]), float(table.loc[table["scenario_id"] == sid, "cov"].iloc[0])
        log = (out_dir / "log.txt").read_text(encoding="utf-8")
        rows.append({"scenario_id": sid, "budget_total": s["budget_total"], "stesso_piano": mine == ref, "mezzi": len(mine), "mezzi_10c": len(ref),
                     "solo_qui": len(mine - ref), "solo_10c": len(ref - mine), "copertura": cov, "copertura_10c": cov_ref,
                     "diff_copertura": cov - cov_ref, "copertura_coverage_summary": _coverage(out_dir), "costo_totale": summ["total_cost"],
                     "avvisi": log.count("[AVVISO]"), "hash_identici": "hash dei 6 file del modello identici" in log, "secondi_processo": seconds})
        r = rows[-1]
        print(f"[{sid}] stesso piano {r['stesso_piano']}, copertura {cov:.6f} contro {cov_ref:.6f}, {seconds:.1f} s", flush=True)
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "verifica_piani.csv", index=False)
    print(t.drop(columns=["copertura_coverage_summary"]).to_string(index=False))
    ok = t["stesso_piano"].all() and (t["diff_copertura"].abs() == 0).all()
    print("[OK] piani e coperture identici al 10c" if ok else "[DIVERSO] piani o coperture diversi dal 10c")


def _problem(data_dir: Path, s: pd.Series):
    """Problem come in run_single_case dell'oracolo, con la configurazione fissa e i parametri dello scenario."""
    F = cfg.ORACLE_FIXED
    communes, sites = alloc.load_communes(data_dir), alloc.load_or_build_sites(data_dir)
    od, demand = alloc.load_od_any(data_dir, sites), alloc.load_demand(data_dir)
    df = alloc.build_reloc_families(sites, communes, data_dir / "presidi_attuali.csv", data_dir / "presidi_potenziali.csv", od,
                                    bases_mode=F["bases"], limit_bases=int(F["limit-bases"]), reloc_psaut=F["reloc-psaut"] == "on")
    purchase, opex = alloc.parse_map(F["purchase-costs"], cast=float), alloc.parse_map(F["opex-costs"], cast=float)
    m = df["is_existing"].fillna(0) == 0
    df.loc[m, "capex"] = df.loc[m, "tipo"].map(lambda t: purchase.get(t, 0.0)).astype(float)
    df.loc[m, "opex"] = df.loc[m, "tipo"].map(lambda t: opex.get(t, 0.0)).astype(float)
    thr = {k: float(s[f"T_{k}"]) for k in cfg.CODES}
    return alloc.load_for_model(communes, demand, od, df, alloc.parse_map(F["type-speed"], cast=float), thr,
                                alloc.parse_map(F["staff-per-type"], cast=float), alloc.parse_map(F["nurses-per-type"], cast=float),
                                nurse_unit_opex=float(F["nurse-unit-opex"]))


def _oracle_budget(pb, budget_total: float, mode: str):
    """Coefficienti e limite interi del vincolo di budget, copiati da solve_mip di allocator_cp_sat.py."""
    S, SCALE = len(pb.slots), 1000
    if mode == "purchase":
        coeff = [int(round((pb.capex[i] + pb.opex[i]) * SCALE)) if not pb.slots[i].is_fixed else 0 for i in range(S)]
    else:
        coeff = [int(round((pb.capex[i] + pb.opex[i]) * SCALE)) for i in range(S)]
    return np.array(coeff, dtype=np.int64), int(round(float(budget_total) * SCALE))


def verify_budget(n_random: int = 20000, seed: int = 20261115) -> None:
    table = pd.read_csv(REF / "tabella_cmgp_filtro.csv")
    scen = sc.load_scenarios().set_index("scenario_id")
    sid = next(x for x in table["scenario_id"] if pd.notna(scen.loc[x, "budget_total"]))
    s = scen.loc[sid].copy()
    s["scenario_id"] = sid
    data_dir = sc.prepare_oracle_data_dir(s)
    pb = _problem(data_dir, s)
    fixed = np.array([bool(sl.is_fixed) for sl in pb.slots])
    budget_purchase = float(s["budget_total"])
    c_p, lim_p = _oracle_budget(pb, budget_purchase, "purchase")
    fixed_cost = int(c_p.size and _oracle_budget(pb, 0, "all")[0][fixed].sum())
    budget_all = (lim_p + fixed_cost) / 1000                    # lo stesso tetto espresso in modalità "all"
    c_a, lim_a = _oracle_budget(pb, budget_all, "all")
    converted = purchase_budget(pb, budget_all, "all")          # conversione del bottone 2
    # 1) piani casuali con i fissi attivi: margine (limite − spesa) uguale nei due vincoli
    rng = np.random.default_rng(seed)
    x = rng.random((n_random, len(pb.slots))) < rng.random((n_random, 1)) * 0.2
    x[:, fixed] = True
    lim_conv = int(round(converted * 1000))
    margin_all, margin_conv = lim_a - x.astype(np.int64) @ c_a, lim_conv - x.astype(np.int64) @ c_p
    same = np.array_equal(margin_all, margin_conv)
    print(f"[budget] scenario {sid}: budget purchase {budget_purchase:,.0f} €, costo dei fissi {fixed_cost / 1000:,.0f} €, "
          f"stesso tetto in modalità all {budget_all:,.0f} €, convertito {converted:,.0f} €")
    print(f"[budget] {n_random} piani casuali: margine del vincolo identico {same}; ammissibili {int((margin_all >= 0).sum())}, "
          f"non ammissibili {int((margin_all < 0).sum())}, margine zero {int((margin_all == 0).sum())}")
    # 2) bottone 2 lanciato con --budget-mode all e il tetto equivalente: stesso piano della modalità purchase
    out_p, out_a = RUNS / f"{sid}_purchase", RUNS / f"{sid}_all"
    _run(_command(s, out_p), out_p)
    cmd_a = _command(s, out_a)
    cmd_a[cmd_a.index("--budget-total") + 1] = f"{budget_all:.0f}"
    _run(cmd_a + ["--budget-mode", "all"], out_a)
    plan_p = set(pd.read_csv(out_p / "chosen_slots.csv")["site_id"])
    plan_a = set(pd.read_csv(out_a / "chosen_slots.csv")["site_id"])
    sel = np.isin([sl.site_id for sl in pb.slots], list(plan_a))
    m_a, m_c = lim_a - int(c_a[sel].sum()), lim_conv - int(c_p[sel].sum())
    print(f"[budget] allocator_v2 con --budget-mode all: stesso piano della modalità purchase {plan_p == plan_a}; "
          f"margine del vincolo sul piano: oracolo all {m_a / 1000:,.0f} €, convertito {m_c / 1000:,.0f} €")
    ok = same and plan_p == plan_a and m_a == m_c and int(round(converted * 1000)) == lim_p
    pd.DataFrame([{"scenario_id": sid, "budget_purchase": budget_purchase, "costo_fissi": fixed_cost / 1000, "budget_all": budget_all,
                   "budget_convertito": converted, "piani_casuali": n_random, "margine_identico": same,
                   "stesso_piano_purchase_all": plan_p == plan_a, "margine_piano_all": m_a / 1000, "margine_piano_convertito": m_c / 1000,
                   "esito": "IDENTICO" if ok else "DIVERSO"}]).to_csv(OUT / "verifica_budget.csv", index=False)
    print("[OK] conversione del budget all in purchase: stesso vincolo dell'oracolo" if ok else "[DIVERSO] conversione del budget")


def main():
    ap = argparse.ArgumentParser(description="Verifiche del bottone 2 (passo 12).")
    ap.add_argument("comando", choices=["piani", "budget"])
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    verify_plans(a.n) if a.comando == "piani" else verify_budget()


if __name__ == "__main__":
    main()
