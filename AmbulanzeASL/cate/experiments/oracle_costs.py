# -*- coding: utf-8 -*-
"""
cate/experiments/oracle_costs.py — Oracolo in due fasi per il confronto economico (solo validation).

Fase 1: massima copertura, il modello originale di allocator_cp_sat.py senza modifiche.
Fase 2: sullo stesso modello, copertura >= fase 1 e minimo costo (stessa espressione del vincolo di budget).
Il solver è allocator_due_fasi.py (copia di allocator_cp_sat.py con i soli blocchi "DUE FASI" aggiunti); allocator_cp_sat.py
non si tocca. Coperture e costi si ricalcolano qui con il simulatore e con SlotCatalog.resources (stesse formule di solve_mip,
come nei piani del passo 9b/10c), così tutti i confronti usano la stessa fonte.

Comandi (dalla cartella AmbulanzeASL):
    python -m cate.experiments.oracle_costs lancia --n 10        # run in cate/results/oracle_runs_due_fasi/<id> (fuori da git)
    python -m cate.experiments.oracle_costs valuta --n 10        # tabella per scenario e riepilogo per fascia di budget
    python -m cate.experiments.oracle_costs confronto --n 150    # costi dei piani già fatti contro il costo minimo della fase 2
Confronto finale: --split test --via-test (cate/PROTOCOLLO_TEST.md); --run, --out, --cartella e --piani per la verifica sulla validation.

Scrive in cate/results/oracolo_due_fasi/n<N>/: tabella.csv, piani.parquet, riepilogo.csv, meta.json; con confronto anche
confronto_costi.csv e confronto_costi_scenari.csv.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES, CoverageSimulator
from cate.dataset import ARMS
from cate.experiments.planner_variants import budget_band
from cate.planner import Limits, SlotCatalog

TOL = 1e-6
METHODS = ["veri", "cmgp_filtro", "rf_filtro", "grf_filtro", "punto_medio"]     # piani già fatti (passi 9b, 9c, 10c)


class Where:
    """Split e cartelle del lancio. Validation: cartelle storiche; test (confronto finale, cate/PROTOCOLLO_TEST.md): cancello in
    cate/results/test/cancello, uscite in cate/results/test/oracolo_due_fasi, piani in cate/results/test/piani. Le opzioni --run,
    --out, --cartella e --piani servono alla verifica sulla validation senza toccare i risultati storici."""
    split, runs, out, folder, plans = "val", None, None, None, None

    @classmethod
    def runs_dir(cls) -> Path:
        return Path(cls.runs) if cls.runs else cfg.ORACLE_TWO_PHASE_RUNS_DIR

    @classmethod
    def out_dir(cls, n: int) -> Path:
        if cls.out:
            return Path(cls.out)
        return cfg.TEST_DIR / "oracolo_due_fasi" / f"n{n}" if cls.split == "test" else cfg.ORACLE_TWO_PHASE_DIR / f"n{n}"

    @classmethod
    def in_dir(cls, n: int) -> Path:
        return Path(cls.folder) if cls.folder else cls.out_dir(n)

    @classmethod
    def plans_dir(cls, n: int) -> Path:
        from cate.experiments.model_plans import plans_dir
        return Path(cls.plans) if cls.plans else plans_dir(cls.split, n)


def _scenarios(n: int) -> pd.DataFrame:
    """Gli stessi scenari, nello stesso ordine, dei piani del passo 9b (primi n del cancello per id)."""
    from cate.experiments.model_plans import gate_dir
    gate = pd.read_parquet(gate_dir(Where.split) / "gate_table.parquet").sort_values("scenario_id").head(n)
    scen = sc.load_scenarios().set_index("scenario_id")
    if set(scen.loc[gate["scenario_id"], "split"]) != {Where.split}:
        raise ValueError(f"Scenari non tutti dello split {Where.split}")
    return gate


def launch(n: int, again: bool = False) -> None:
    scen = sc.load_scenarios().set_index("scenario_id")
    for sid in _scenarios(n)["scenario_id"]:
        out = Where.runs_dir() / sid
        if (out / "due_fasi.json").exists() and not again:
            print(f"[{sid}] già fatto, salto")
            continue
        s = scen.loc[sid].copy()
        s["scenario_id"] = sid
        data_dir = sc.prepare_oracle_data_dir(s)
        out.mkdir(parents=True, exist_ok=True)
        cmd = sc.oracle_command(s, data_dir, out)
        if cmd[1] != str(cfg.ORACLE_SCRIPT):
            raise ValueError("Formato del comando dell'oracolo cambiato")
        cmd[1] = str(cfg.ORACLE_TWO_PHASE_SCRIPT)                 # stesse opzioni dell'oracolo, solver in due fasi
        (out / "comando.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=cfg.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        wall = time.perf_counter() - t0
        (out / "oracolo_stdout.txt").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
        if res.returncode != 0:
            raise RuntimeError(f"Oracolo in due fasi fallito su {sid}: vedi {out / 'oracolo_stdout.txt'}")
        info = json.loads((out / "due_fasi.json").read_text(encoding="utf-8"))
        info["secondi_totali_processo"] = wall
        (out / "due_fasi.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[{sid}] fase 1 {info['fase1_stato']} {info['fase1_secondi']:.1f} s, fase 2 {info.get('fase2_stato')} {info.get('fase2_secondi', float('nan')):.1f} s, "
              f"processo {wall:.1f} s", flush=True)


def _plan(run_dir) -> list:
    return pd.read_csv(run_dir / "chosen_slots.csv")["site_id"].astype(str).tolist()


def evaluate(n: int) -> pd.DataFrame:
    gate = _scenarios(n)
    scen = sc.load_scenarios().set_index("scenario_id")
    base_sim, cat = CoverageSimulator(cfg.DATA_DIR), SlotCatalog(cfg.DATA_DIR)
    rows, plan_rows = [], []
    for g in gate.to_dict("records"):
        sid = g["scenario_id"]
        s = scen.loc[sid]
        run = Where.runs_dir() / sid
        info = json.loads((run / "due_fasi.json").read_text(encoding="utf-8"))
        sim = base_sim.for_scenario(sc.load_scenario_demand(sid), {k: s[f"T_{k}"] for k in CODES})
        limits = Limits.from_scenario(s)
        row = {"scenario_id": sid, "budget_total": s["budget_total"], "fascia": budget_band(s["budget_total"]),
               "doctors_total": s["doctors_total"], "nurses_total": s["nurses_total"], "cov_oracle_runs": g["cov_oracle"], "cost_oracle_runs": g["cost_oracle"]}
        plans = {"fase1": _plan(run / "fase1"), "fase2": _plan(run)}
        for ph, plan in plans.items():
            cov, res = sim.coverage(cat.plan_pairs(plan)), cat.resources(plan)
            types = pd.Series([cat.rows[x]["tipo"] for x in plan]).value_counts()
            origin = pd.Series(["fisso" if cat.rows[x]["is_fixed"] == 1 else ("esistente" if cat.rows[x]["is_existing"] == 1 else "acquisto") for x in plan]).value_counts()
            row.update({f"cov_{ph}": cov["total_pct"], f"uncovered_{ph}": cov["total_uncovered"], **{f"cov_{c}_{ph}": cov[f"{c}_pct"] for c in CODES},
                        f"cost_{ph}": res["total_cost"], f"budget_used_{ph}": res["budget_used"], f"purchase_{ph}": res["purchase_cost"], f"opex_{ph}": res["opex_cost"],
                        f"doctors_{ph}": res["doctors_used"], f"nurses_{ph}": res["nurses_used"], f"n_vehicles_{ph}": len(plan),
                        f"n_acquisti_{ph}": int(origin.get("acquisto", 0)), f"n_violazioni_{ph}": len(cat.violations(plan, limits)),
                        **{f"n_{a}_{ph}": int(types.get(a, 0)) for a in ARMS + ["PSAUT"]}})
            plan_rows += [{"scenario_id": sid, "fase": ph, "site_id": x, "tipo": cat.rows[x]["tipo"], "base": cat.rows[x]["fixed_commune"]} for x in plan]
        row.update({
            "diff_cov_fase1_oracle_runs": row["cov_fase1"] - g["cov_oracle"], "diff_cov_fase2_fase1": row["cov_fase2"] - row["cov_fase1"],
            "diff_uncovered_fase2_fase1": row["uncovered_fase2"] - row["uncovered_fase1"],
            "risparmio": row["cost_fase1"] - row["cost_fase2"], "risparmio_quota": (row["cost_fase1"] - row["cost_fase2"]) / row["cost_fase1"],
            "stesso_piano_fasi": set(plans["fase1"]) == set(plans["fase2"]),
            "fase1_stato": info["fase1_stato"], "fase2_stato": info.get("fase2_stato"), "fase1_secondi": info["fase1_secondi"], "fase2_secondi": info.get("fase2_secondi", np.nan),
            "secondi_processo": info.get("secondi_totali_processo", np.nan),
            **{f"{ph}_{k}": info.get(f"{ph}_parametri", {}).get(k, np.nan) for ph in ("fase1", "fase2") for k in ("thread", "seed", "limite_tempo_s")},
            "fase2_scarto_dal_limite_inferiore": (info["fase2_costo_intero"] - info["fase2_limite_inferiore_costo"]) / cfg.ORACLE_COST_SCALE if "fase2_costo_intero" in info else np.nan,
            "diff_copertura_intera_fase2_fase1": info.get("fase2_copertura_intera", np.nan) - info.get("fase1_copertura_intera", np.nan),
        })
        rows.append(row)
        r = row
        print(f"[{sid}] {r['fascia']:>13s} copertura {r['cov_fase1']:.3f} (run salvato {g['cov_oracle']:.3f}, fase 2 {r['cov_fase2']:.3f}); costo fase 1 {r['cost_fase1'] / 1e6:.2f} M€, "
              f"fase 2 {r['cost_fase2'] / 1e6:.2f} M€; tempi {r['fase1_secondi']:.1f} + {r['fase2_secondi']:.1f} s, {r['fase2_stato']}")
    t = pd.DataFrame(rows)
    out = Where.out_dir(n)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "tabella.csv", index=False)
    pd.DataFrame(plan_rows).to_parquet(out / "piani.parquet", index=False)
    summary = _summary(t)
    summary.to_csv(out / "riepilogo.csv", index=False)
    checks = {"max_diff_copertura_fase1_contro_oracle_runs_punti": float(t["diff_cov_fase1_oracle_runs"].abs().max()),
              "max_diff_copertura_fase2_contro_fase1_punti": float(t["diff_cov_fase2_fase1"].abs().max()),
              "max_diff_chiamate_scoperte_fase2_contro_fase1": float(t["diff_uncovered_fase2_fase1"].abs().max()),
              "violazioni": int(t["n_violazioni_fase1"].sum() + t["n_violazioni_fase2"].sum()),
              "fase2_non_ottime": int((~t["fase2_stato"].astype(str).str.endswith("OPTIMAL")).sum()), "fase1_non_ottime": int((~t["fase1_stato"].astype(str).str.endswith("OPTIMAL")).sum()),
              "max_diff_costo_fase1_contro_oracle_runs": float((t["cost_fase1"] - t["cost_oracle_runs"]).abs().max()), "fase2_piu_cara_della_fase1": int((t["risparmio"] < -TOL).sum())}
    (out / "meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "split": Where.split, "scenari": t["scenario_id"].tolist(), "run": str(Where.runs_dir()),
        "solver": cfg.ORACLE_TWO_PHASE_SCRIPT.name, "opzioni": "come cate/scenarios.py oracle_command (ORACLE_FIXED + parametri dello scenario)",
        "fase2": "copertura intera (pesi round(domanda × 1000)) >= fase 1 con tolleranza 0 unità; penalità <= fase 1; minimo capex + opex dei mezzi non fissi",
        "costi": "SlotCatalog.resources: total_cost = acquisto dei non fissi + opex di tutti (come run_summary.csv)", "controlli": checks,
        "parametri_solver": {ph: [{"thread": int(a), "seed": int(b), "limite_tempo_s": float(c), "scenari": int(m)} for (a, b, c), m in
                                  t.groupby([f"{ph}_thread", f"{ph}_seed", f"{ph}_limite_tempo_s"]).size().items()] for ph in ("fase1", "fase2")},
        "nota_parametri": "letti da CpSolver.parameters dopo ogni solve; limite_tempo_s molto grande = nessun limite (predefinito di CP-SAT); seed = random_seed predefinito, "
                          "ma con più thread la ricerca non è deterministica: a pari copertura la fase 1 può scegliere piani diversi da oracle_runs",
        "secondi_fase1": float(t["fase1_secondi"].sum()), "secondi_fase2": float(t["fase2_secondi"].sum()), "secondi_processi": float(t["secondi_processo"].sum()),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_columns", 40)
    print(summary.round(3).to_string(index=False))
    print("[CONTROLLI]", checks)
    return t


def _groups(t: pd.DataFrame) -> dict:
    low, high = cfg.BUDGET_BANDS
    bands = [f"fino a {low / 1e6:.0f} M€", f"{low / 1e6:.0f}-{high / 1e6:.0f} M€", f"oltre {high / 1e6:.0f} M€", "senza limite"]
    return {"tutti": np.ones(len(t), dtype=bool), "con limite": t["budget_total"].notna().to_numpy(), f"sotto {high / 1e6:.0f} M€": (t["budget_total"] <= high).to_numpy(),
            **{b: (t["fascia"] == b).to_numpy() for b in bands}}


def _summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, mask in _groups(t).items():
        d = t[mask]
        if d.empty:
            continue
        rows.append({"fascia": group, "n_scenari": len(d), "copertura_media": d["cov_fase1"].mean(), "costo_fase1_medio": d["cost_fase1"].mean(), "costo_fase2_medio": d["cost_fase2"].mean(),
                     "risparmio_medio": d["risparmio"].mean(), "risparmio_quota_media": d["risparmio_quota"].mean(), "risparmio_max": d["risparmio"].max(),
                     "budget_fase1_medio": d["budget_used_fase1"].mean(), "budget_fase2_medio": d["budget_used_fase2"].mean(),
                     "medici_fase1_medi": d["doctors_fase1"].mean(), "medici_fase2_medi": d["doctors_fase2"].mean(),
                     "mezzi_fase1_medi": d["n_vehicles_fase1"].mean(), "mezzi_fase2_medi": d["n_vehicles_fase2"].mean(),
                     **{f"{a}_fase1_medi": d[f"n_{a}_fase1"].mean() for a in ARMS}, **{f"{a}_fase2_medi": d[f"n_{a}_fase2"].mean() for a in ARMS},
                     "secondi_fase1_medi": d["fase1_secondi"].mean(), "secondi_fase2_medi": d["fase2_secondi"].mean(), "secondi_fase2_max": d["fase2_secondi"].max()})
    return pd.DataFrame(rows)


def compare(n: int) -> None:
    """Costo di ogni piano già fatto contro il costo minimo della fase 2 (rapporto per scenario: media e mediana), copertura persa rispetto
    al solver (negli scenari con budget, a parità di tetto) e copertura per milione speso (punti percentuali di copertura / M€ di costo totale)."""
    folder, out_dir = Where.in_dir(n), Where.out_dir(n)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(folder / "tabella.csv").set_index("scenario_id")
    per_scen, rows = [], []
    tables = {"oracolo_fase1": None, "oracolo_fase2": "min"}
    for m in METHODS:
        tables[m] = pd.read_csv(Where.plans_dir(n) / f"tabella_{m}.csv").set_index("scenario_id").loc[t.index]
    for m, d in tables.items():
        ph = {None: "fase1", "min": "fase2"}.get(d if isinstance(d, str) or d is None else "x")
        cost = t[f"cost_{ph}"] if ph else d["cost"]
        cov = t[f"cov_{ph}"] if ph else d["cov"]
        budget = t[f"budget_used_{ph}"] if ph else d["budget_used"]
        per_scen.append(pd.DataFrame({"scenario_id": t.index, "metodo": m, "fascia": t["fascia"], "budget_total": t["budget_total"], "cov": cov, "cov_solver": t["cov_fase1"],
                                      "copertura_persa": t["cov_fase1"] - cov, "cost": cost, "cost_min": t["cost_fase2"], "eccesso_costo": cost - t["cost_fase2"],
                                      "rapporto_costo": cost / t["cost_fase2"], "copertura_per_milione": cov / (cost / 1e6), "budget_used": budget}))
    s = pd.concat(per_scen, ignore_index=True)
    s.to_csv(out_dir / "confronto_costi_scenari.csv", index=False)
    gmask = _groups(t.reset_index())
    for m in tables:
        d_all = s[s["metodo"] == m].reset_index(drop=True)
        for group, mask in gmask.items():
            d = d_all[mask]
            if d.empty:
                continue
            lim = d[d["budget_total"].notna()]                 # scenari con tetto di budget: il solver ha lo stesso tetto del metodo
            rows.append({"fascia": group, "metodo": m, "n_scenari": len(d), "copertura_media": d["cov"].mean(), "copertura_solver_media": d["cov_solver"].mean(),
                         "copertura_persa_media": d["copertura_persa"].mean(), "copertura_persa_mediana": d["copertura_persa"].median(), "copertura_persa_max": d["copertura_persa"].max(),
                         "n_con_tetto": len(lim), "copertura_persa_stesso_tetto_media": lim["copertura_persa"].mean() if len(lim) else np.nan,
                         "copertura_persa_stesso_tetto_mediana": lim["copertura_persa"].median() if len(lim) else np.nan,
                         "costo_medio": d["cost"].mean(), "costo_minimo_medio": d["cost_min"].mean(), "eccesso_costo_medio": d["eccesso_costo"].mean(),
                         "rapporto_costo_medio": d["rapporto_costo"].mean(), "rapporto_costo_mediano": d["rapporto_costo"].median(),
                         "rapporto_costo_aggregato": d["cost"].sum() / d["cost_min"].sum(),
                         "copertura_per_milione_media": d["copertura_per_milione"].mean(), "copertura_per_milione_mediana": d["copertura_per_milione"].median(),
                         "scenari_sotto_il_minimo": int((d["eccesso_costo"] < -TOL).sum()), "budget_usato_medio": d["budget_used"].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "confronto_costi.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 100)
    print(out.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Oracolo in due fasi (massima copertura, poi minimo costo): validation; test solo con --via-test.")
    ap.add_argument("comando", choices=["lancia", "valuta", "confronto"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--rifai", action="store_true", help="Rilancia anche gli scenari già fatti")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--via-test", action="store_true", help="Necessario con --split test (cate/PROTOCOLLO_TEST.md)")
    ap.add_argument("--run", help="Cartella dei run (predefinita: cate/results/oracle_runs_due_fasi)")
    ap.add_argument("--out", help="Cartella di uscita di valuta e confronto (predefinita: quella dello split)")
    ap.add_argument("--cartella", help="confronto: cartella con tabella.csv (predefinita: --out)")
    ap.add_argument("--piani", help="confronto: cartella delle tabelle dei piani (predefinita: quella dello split)")
    args = ap.parse_args()
    if args.split == "test" and not args.via_test:
        raise SystemExit("Il test si usa solo con --via-test, al via del protocollo (cate/PROTOCOLLO_TEST.md)")
    Where.split, Where.runs, Where.out, Where.folder, Where.plans = args.split, args.run, args.out, args.cartella, args.piani
    if args.comando == "lancia":
        launch(args.n, args.rifai)
    elif args.comando == "valuta":
        evaluate(args.n)
    else:
        compare(args.n)


if __name__ == "__main__":
    main()
