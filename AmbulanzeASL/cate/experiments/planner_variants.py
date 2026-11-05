# -*- coding: utf-8 -*-
"""
cate/experiments/planner_variants.py — Varianti del planner con gli effetti veri, sugli scenari di validation del cancello.

Due modifiche, separate e insieme, contro la versione attuale:
  attuale    greedy per guadagno + spostamenti di base (improve_by_moves)
  mod1       greedy per guadagno / costo + spostamenti di base
  mod2       greedy per guadagno + scambi anche di tipo (improve_by_swaps)
  insieme    greedy per guadagno / costo + scambi anche di tipo
Si riportano anche i due greedy senza scambi.

L'oracolo non si rilancia: copertura dell'oracolo e della flotta vengono da cate/results/gate_val150. Prima di valutare,
la versione attuale deve riprodurre esattamente coperture e piani del cancello, altrimenti lo script si ferma.
Quota recuperata: (metodo - flotta) / (oracolo - flotta), solo negli scenari dove la flotta attuale è ammissibile.
Legge solo gli scenari di validation; il test non si usa.

Uscite in cate/results/planner_varianti/: tabella (parquet e csv), riepilogo.csv, piani.parquet, meta.json.

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.planner_variants [--n 150]
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES, CoverageSimulator
from cate.experiments.gate import check_reference
from cate.models.true_effects import TrueEffects
from cate.planner import Limits, SlotCatalog, greedy_plan, improve_by_moves, improve_by_swaps

METHODS = ["attuale_greedy", "attuale", "mod1_greedy", "mod1", "mod2", "insieme"]
TOL = 1e-9


def budget_band(budget: float) -> str:
    low, high = cfg.BUDGET_BANDS
    if pd.isna(budget):
        return "senza limite"
    if budget <= low:
        return f"fino a {low / 1e6:.0f} M€"
    return f"{low / 1e6:.0f}-{high / 1e6:.0f} M€" if budget <= high else f"oltre {high / 1e6:.0f} M€"


def build_plans(cat: SlotCatalog, effects, limits: Limits) -> dict:
    """Piani delle sei varianti, con tempi e conteggi degli scambi."""
    out = {}

    def timed(fn, *args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        return result, time.perf_counter() - t0

    p_gain, t_gain = timed(greedy_plan, cat, effects, limits, "gain")
    p_ratio, t_ratio = timed(greedy_plan, cat, effects, limits, "ratio")
    out["attuale_greedy"] = (p_gain, t_gain, {})
    out["mod1_greedy"] = (p_ratio, t_ratio, {})
    for name, start, t_start in [("attuale", p_gain, t_gain), ("mod1", p_ratio, t_ratio)]:
        (plan, moves), sec = timed(improve_by_moves, cat, effects, start)
        out[name] = (plan, t_start + sec, {"scambi": moves})
    for name, start, t_start, crit in [("mod2", p_gain, t_gain, "gain"), ("insieme", p_ratio, t_ratio, "ratio")]:
        (plan, counts), sec = timed(improve_by_swaps, cat, effects, start, limits, crit)
        out[name] = (plan, t_start + sec, counts)
    return out


def check_reproduces_gate(table: pd.DataFrame, gate: pd.DataFrame, plans: pd.DataFrame, in_dir: Path) -> None:
    """La versione attuale deve coincidere con il cancello: coperture e insiemi di slot."""
    g = gate.set_index("scenario_id").loc[table["scenario_id"]]
    for mine, theirs in [("attuale_greedy", "cov_greedy"), ("attuale", "cov_swap")]:
        worst = float(np.abs(table[f"cov_{mine}"].to_numpy() - g[theirs].to_numpy()).max())
        if worst > TOL:
            raise RuntimeError(f"{mine} non riproduce il cancello: differenza di copertura {worst}")
    old = pd.read_parquet(in_dir / "plans.parquet")
    for mine, theirs in [("attuale_greedy", "greedy"), ("attuale", "swap")]:
        for sid in table["scenario_id"]:
            a = set(plans[(plans["scenario_id"] == sid) & (plans["method"] == mine)]["site_id"])
            b = set(old[(old["scenario_id"] == sid) & (old["method"] == theirs)]["site_id"])
            if a != b:
                raise RuntimeError(f"{mine} non riproduce il piano del cancello su {sid}")
    print(f"[OK] La versione attuale riproduce coperture e piani del cancello su {len(table)} scenari")


def summarize(t: pd.DataFrame) -> pd.DataFrame:
    """Riepilogo per fascia di budget e metodo, con il confronto a coppie contro la versione attuale."""
    low, high = cfg.BUDGET_BANDS
    groups = {"tutti": t.index == t.index, "con limite": t["budget_total"].notna(),
              f"sotto {high / 1e6:.0f} M€": t["budget_total"] <= high}
    groups.update({b: t["fascia"] == b for b in [f"fino a {low / 1e6:.0f} M€", f"{low / 1e6:.0f}-{high / 1e6:.0f} M€",
                                                 f"oltre {high / 1e6:.0f} M€", "senza limite"]})
    rows = []
    for group, mask in groups.items():
        d = t[mask]
        for m in METHODS:
            gap, diff = d[f"gap_{m}"], d[f"gap_attuale"] - d[f"gap_{m}"]
            q = d[d["fleet_ok"] & d[f"quota_{m}"].notna()]
            # intervallo bootstrap appaiato sugli scenari; un generatore per riga, così non dipende dall'ordine
            rng = np.random.default_rng([cfg.PLANNER_BOOT_SEED, list(groups).index(group), METHODS.index(m)])
            boot = diff.to_numpy()[rng.integers(len(d), size=(cfg.PLANNER_BOOT_N, len(d)))].mean(axis=1) if len(d) else np.array([np.nan])
            rows.append({
                "miglioramento_ic95_min": np.percentile(boot, 2.5), "miglioramento_ic95_max": np.percentile(boot, 97.5),
                "distanza_media_migliore_con_attuale": np.minimum(d["gap_attuale"], gap).mean(),
                "fascia": group, "metodo": m, "n_scenari": len(d), "distanza_media": gap.mean(), "distanza_mediana": gap.median(),
                "distanza_p90": gap.quantile(0.9), "distanza_max": gap.max(), "quota_entro_1_punto": (gap <= 1).mean(),
                "n_quota": len(q), "quota_aggregata": (q[f"cov_{m}"] - q["cov_fleet"]).sum() / (q["cov_oracle"] - q["cov_fleet"]).sum() if len(q) else np.nan,
                "quota_mediana": q[f"quota_{m}"].median(), "quota_min": q[f"quota_{m}"].min(),
                "miglioramento_medio": diff.mean(), "scenari_meglio": int((diff > 1e-6).sum()), "scenari_peggio": int((diff < -1e-6).sum()),
                "peggioramento_max": max(0.0, -diff.min()), "costo_medio": d[f"cost_{m}"].mean(), "budget_usato_medio": d[f"budget_used_{m}"].mean(),
                "medici_medi": d[f"doctors_{m}"].mean(), "mezzi_medi": d[f"n_vehicles_{m}"].mean(), "secondi_medi": d[f"sec_{m}"].mean(),
            })
    return pd.DataFrame(rows)


def run(n: Optional[int] = None, in_dir: Path = cfg.GATE_VAL150_DIR, out_dir: Path = cfg.PLANNER_VARIANTS_DIR) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = pd.read_parquet(in_dir / "gate_table.parquet").sort_values("scenario_id")
    fleet = pd.read_parquet(in_dir / "baselines_table.parquet").set_index("scenario_id")
    scen = sc.load_scenarios().set_index("scenario_id")
    if n is not None:
        gate = gate.head(n)
    if set(scen.loc[gate["scenario_id"], "split"]) != {"val"}:
        raise ValueError("Questo confronto usa solo scenari di validation")

    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    if not check_reference(cat, base_sim):
        raise SystemExit(1)

    rows: List[dict] = []
    plan_rows: List[dict] = []
    for g in gate.to_dict("records"):
        sid = g["scenario_id"]
        s = scen.loc[sid]
        limits = Limits.from_scenario(s)
        sim = base_sim.for_scenario(sc.load_scenario_demand(sid), {k: s[f"T_{k}"] for k in CODES})
        effects = TrueEffects(sim, cat.types, cat.bases)
        f = fleet.loc[sid]
        row = {"scenario_id": sid, "doctors_total": s["doctors_total"], "nurses_total": s["nurses_total"],
               "budget_total": s["budget_total"], "threshold_factor": s["threshold_factor"], "fascia": budget_band(s["budget_total"]),
               "cov_oracle": g["cov_oracle"], "cost_oracle": g["cost_oracle"], "budget_used_oracle": g["budget_used_oracle"],
               "doctors_oracle": g["doctors_oracle"], "n_vehicles_oracle": g["n_vehicles_oracle"],
               "cov_fleet": f["cov_fleet"], "fleet_ok": bool(f["fleet_ok"])}
        for name, (plan, sec, counts) in build_plans(cat, effects, limits).items():
            viol = cat.violations(plan, limits)
            if viol:
                raise RuntimeError(f"Piano {name} non ammissibile su {sid}: {viol}")
            cov, res = sim.coverage(cat.plan_pairs(plan)), cat.resources(plan)
            den = g["cov_oracle"] - f["cov_fleet"]
            row.update({f"cov_{name}": cov["total_pct"], f"gap_{name}": g["cov_oracle"] - cov["total_pct"],
                        f"quota_{name}": (cov["total_pct"] - f["cov_fleet"]) / den if den > TOL else np.nan,
                        f"cost_{name}": res["total_cost"], f"budget_used_{name}": res["budget_used"], f"doctors_{name}": res["doctors_used"],
                        f"n_vehicles_{name}": len(plan), f"sec_{name}": sec})
            row.update({f"{k}_{name}": v for k, v in counts.items()})
            row.update({f"cov_{code}_{name}": cov[f"{code}_pct"] for code in CODES})
            plan_rows += [{"scenario_id": sid, "method": name, "site_id": x, "tipo": cat.rows[x]["tipo"], "base": cat.rows[x]["fixed_commune"],
                           "origin": "fisso" if cat.rows[x]["is_fixed"] == 1 else ("esistente" if cat.rows[x]["is_existing"] == 1 else "acquisto")} for x in plan]
        rows.append(row)
        print(f"[{sid}] {row['fascia']:>13s}  oracolo {row['cov_oracle']:.3f}  attuale {row['cov_attuale']:.3f}  mod1 {row['cov_mod1']:.3f}  "
              f"mod2 {row['cov_mod2']:.3f}  insieme {row['cov_insieme']:.3f}", flush=True)

    table = pd.DataFrame(rows)
    plans = pd.DataFrame(plan_rows)
    check_reproduces_gate(table, gate, plans, in_dir)
    above = {m: int((table[f"gap_{m}"] < -1e-6).sum()) for m in METHODS}
    if any(above.values()):
        raise RuntimeError(f"Piani sopra l'oracolo, da capire prima di fidarsi dei numeri: {above}")
    summary = summarize(table)

    table.to_parquet(out_dir / "tabella.parquet", index=False)
    table.to_csv(out_dir / "tabella.csv", index=False)
    summary.to_csv(out_dir / "riepilogo.csv", index=False)
    plans.to_parquet(out_dir / "piani.parquet", index=False)
    meta = {
        "creato": datetime.now().isoformat(timespec="seconds"),
        "versione_codice": sc._code_version(),
        "scenari": table["scenario_id"].tolist(),
        "split": "val",
        "fonte_oracolo_e_flotta": str(Path(in_dir).relative_to(cfg.ROOT)).replace("\\", "/"),
        "effetti": "veri (TrueEffects)",
        "fasce_budget": list(cfg.BUDGET_BANDS),
        "mod1": "greedy per guadagno / costo marginale sul budget, solo con limite di budget; costo nullo prima di tutti, per guadagno",
        "mod2": "scambio di un mezzo con qualsiasi tipo e base entro le risorse (ILS esistenti: solo base); a copertura uguale vale il "
                "risparmio sul budget; poi aggiunte con le risorse liberate",
        "quota_recuperata": "(metodo - flotta) / (oracolo - flotta), solo dove la flotta è ammissibile",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 100)
    print(summary[["fascia", "metodo", "n_scenari", "distanza_media", "distanza_mediana", "distanza_p90", "distanza_max", "n_quota", "quota_aggregata",
                   "quota_mediana", "scenari_meglio", "scenari_peggio", "peggioramento_max"]].round(3).to_string(index=False))
    print(f"[OK] Risultati in {out_dir}")
    return table


def main():
    ap = argparse.ArgumentParser(description="Varianti del planner con gli effetti veri su validation.")
    ap.add_argument("--n", type=int, help="Solo i primi N scenari del cancello")
    run(ap.parse_args().n)


if __name__ == "__main__":
    main()
