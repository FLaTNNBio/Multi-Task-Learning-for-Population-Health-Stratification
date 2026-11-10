# -*- coding: utf-8 -*-
"""
cate/experiments/plan_diagnosis.py — Diagnosi del passo 9b, solo su validation, con foreste e piani già salvati.

Comandi (dalla cartella AmbulanzeASL):
    python -m cate.experiments.plan_diagnosis piani              # distanza dai piani con effetti veri: numero, tipo, posizione
    python -m cate.experiments.plan_diagnosis zeri               # stime dove l'effetto vero è zero
    python -m cate.experiments.plan_diagnosis regret --fonte grf # un processo per fonte: ripercorre il greedy
    python -m cate.experiments.plan_diagnosis sintesi-regret

1. Scomposizione. I mezzi non fissi del piano stimato e di quello con effetti veri si appaiano (assegnamento di costo minimo: minuti
   tra le due basi + una penalità se il tipo è diverso); chi resta senza compagno è un mezzo in più o in meno. Si valutano col simulatore gli
   8 piani ibridi in cui si correggono o no numero, tipo e posizione, e la differenza di copertura si divide coi valori di Shapley: i tre
   contributi sommano esattamente alla distanza. Gli ibridi possono non rispettare i vincoli: servono solo a questa attribuzione.
3. Regret. Il ciclo è quello di model_planner._greedy, riscritto solo per registrare ogni passo; i contatori per scenario devono coincidere con
   quelli salvati da model_plans.
"""

import argparse
import json
import math
from datetime import datetime
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from cate import config as cfg
from cate import scenarios as sc
from cate.checks import _path
from cate.coverage import CODES, CoverageSimulator
from cate.dataset import ARMS
from cate.experiments.model_plans import GRF_REF, MODEL_SOURCES, NAMES, RF_REF, _load_source
from cate.experiments.planner_variants import budget_band
from cate.features import FeatureBuilder, load_coordinates
from cate.model_planner import EstimatedEffects, ModelEstimates, midpoint_predict
from cate.models.causal_forest import absolute_effects
from cate.models.true_effects import TrueEffects
from cate.planner import EPS, Limits, SlotCatalog, _apply, _best_addition, _initial_state

N = 150
OUT = cfg.MODEL_PLANS_DIR / f"n{N}" / "diagnosi"
FACTORS = ("numero", "tipo", "posizione")
TYPE_PENALTIES = (10.0, 0.0, 30.0)       # minuti equivalenti a un cambio di tipo nell'appaiamento; il primo è quello principale
ZERO_THRESHOLDS = (0.0, 1.0, 10.0, 50.0) # chiamate pesate
TOL = 1e-6


def _band_masks(t: pd.DataFrame) -> dict:
    low, high = cfg.BUDGET_BANDS
    bands = [f"fino a {low / 1e6:.0f} M€", f"{low / 1e6:.0f}-{high / 1e6:.0f} M€", f"oltre {high / 1e6:.0f} M€", "senza limite"]
    return {"tutti": np.ones(len(t), dtype=bool), "con limite": t["budget_total"].notna().to_numpy(), **{b: (t["fascia"] == b).to_numpy() for b in bands}}


def _write_meta(name: str, extra: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"meta_{name}.json").write_text(json.dumps({"creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "split": "val", **extra}, indent=2, ensure_ascii=False), encoding="utf-8")


# -------------------- 1. Numero, tipo, posizione --------------------

def _base_minutes(sim: CoverageSimulator, bases: list) -> np.ndarray:
    """Minuti di strada tra le basi: AMB_ILS ha velocità 1,00, quindi i suoi tempi sono quelli puri."""
    where = {c: i for i, c in enumerate(sim.communes)}
    positions = [where[b] for b in bases]
    return np.array([sim.vehicle_times("AMB_ILS", b)[positions] for b in bases])


def _match(cat: SlotCatalog, mine: list, ideal: list, minutes: np.ndarray, where: dict, penalty: float):
    if not mine or not ideal:
        return [], list(mine), list(ideal)
    cost = np.empty((len(mine), len(ideal)))
    for i, m in enumerate(mine):
        for j, v in enumerate(ideal):
            a, b = cat.rows[m], cat.rows[v]
            cost[i, j] = minutes[where[a["fixed_commune"]], where[b["fixed_commune"]]] + (penalty if a["tipo"] != b["tipo"] else 0.0)
    rows, cols = linear_sum_assignment(cost)
    return [(mine[i], ideal[j]) for i, j in zip(rows, cols)], [m for i, m in enumerate(mine) if i not in set(rows)], [v for j, v in enumerate(ideal) if j not in set(cols)]


def _hybrid(cat: SlotCatalog, fixed: list, matched: list, extra_mine: list, extra_ideal: list, fix: frozenset) -> list:
    pair = lambda s: (cat.rows[s]["tipo"], cat.rows[s]["fixed_commune"])
    plan = list(fixed)
    for m, v in matched:
        (tm, bm), (tv, bv) = pair(m), pair(v)
        plan.append((tv if "tipo" in fix else tm, bv if "posizione" in fix else bm))
    return plan + [pair(s) for s in (extra_ideal if "numero" in fix else extra_mine)]


def _shapley(value: dict) -> dict:
    out = {}
    for f in FACTORS:
        others = [x for x in FACTORS if x != f]
        total = 0.0
        for size in range(len(others) + 1):
            for subset in combinations(others, size):
                weight = math.factorial(size) * math.factorial(len(FACTORS) - size - 1) / math.factorial(len(FACTORS))
                total += weight * (value[frozenset(subset) | {f}] - value[frozenset(subset)])
        out[f] = total
    return out


def diagnose_plans() -> None:
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    scen = sc.load_scenarios().set_index("scenario_id")
    where = {b: i for i, b in enumerate(cat.bases)}
    minutes = _base_minutes(base_sim, cat.bases)
    reference = pd.read_parquet(cfg.GATE_REF_DIR / "plans.parquet")
    reference = reference[reference["method"] == "swap"].groupby("scenario_id")["site_id"].apply(list)
    subsets = [frozenset(c) for k in range(len(FACTORS) + 1) for c in combinations(FACTORS, k)]
    budget = lambda sites: sum(cat.rows[s]["budget_cost"] for s in sites)
    rows = []
    for source in MODEL_SOURCES:
        table = pd.read_csv(cfg.MODEL_PLANS_DIR / f"n{N}" / f"tabella_{source}.csv").set_index("scenario_id")
        plans = pd.read_parquet(cfg.MODEL_PLANS_DIR / f"n{N}" / f"piani_{source}.parquet").groupby("scenario_id")["site_id"].apply(list)
        for sid in table.index:
            s = scen.loc[sid]
            if s["split"] != "val":
                raise ValueError("Solo scenari di validation")
            sim = base_sim.for_scenario(sc.load_scenario_demand(sid), {k: s[f"T_{k}"] for k in CODES})
            fixed = [(cat.rows[x]["tipo"], cat.rows[x]["fixed_commune"]) for x in plans[sid] if cat.rows[x]["is_fixed"] == 1]
            mine = [x for x in plans[sid] if cat.rows[x]["is_fixed"] != 1]
            ideal = [x for x in reference[sid] if cat.rows[x]["is_fixed"] != 1]
            for penalty in TYPE_PENALTIES:
                matched, extra_mine, extra_ideal = _match(cat, mine, ideal, minutes, where, penalty)
                value = {fix: sim.coverage(_hybrid(cat, fixed, matched, extra_mine, extra_ideal, fix))["total_pct"] for fix in subsets}
                if abs(value[frozenset()] - table.loc[sid, "cov"]) > TOL or abs(value[frozenset(FACTORS)] - table.loc[sid, "cov_veri"]) > TOL:
                    raise RuntimeError(f"Ibridi estremi diversi dai piani salvati: {source} {sid}")
                phi = _shapley(value)
                diff_type = sum(cat.rows[m]["tipo"] != cat.rows[v]["tipo"] for m, v in matched)
                diff_base = sum(cat.rows[m]["fixed_commune"] != cat.rows[v]["fixed_commune"] for m, v in matched)
                both = sum(cat.rows[m]["tipo"] != cat.rows[v]["tipo"] and cat.rows[m]["fixed_commune"] != cat.rows[v]["fixed_commune"] for m, v in matched)
                b_number = budget(extra_mine) - budget(extra_ideal)
                b_type = sum(cat.rows[m]["budget_cost"] - cat.rows[v]["budget_cost"] for m, v in matched if cat.rows[m]["tipo"] != cat.rows[v]["tipo"])
                b_origin = sum(cat.rows[m]["budget_cost"] - cat.rows[v]["budget_cost"] for m, v in matched if cat.rows[m]["tipo"] == cat.rows[v]["tipo"])
                if abs(b_number + b_type + b_origin - (table.loc[sid, "budget_used"] - table.loc[sid, "budget_veri"])) > TOL:
                    raise RuntimeError(f"Scomposizione del budget non esatta: {source} {sid}")
                rows.append({
                    "scenario_id": sid, "fonte": source, "penalita_tipo": penalty, "budget_total": s["budget_total"], "fascia": budget_band(s["budget_total"]), "gap_veri": table.loc[sid, "gap_veri"],
                    **{f"phi_{f}": phi[f] for f in FACTORS}, **{f"solo_{f}": value[frozenset({f})] - value[frozenset()] for f in FACTORS},
                    "mezzi": len(mine), "mezzi_veri": len(ideal), "appaiati": len(matched), "in_piu": len(extra_mine), "in_meno": len(extra_ideal), "uguali": len(matched) - diff_type - diff_base + both,
                    "solo_tipo_diverso": diff_type - both, "solo_base_diversa": diff_base - both, "tipo_e_base_diversi": both,
                    **{f"in_piu_{a}": sum(cat.rows[x]["tipo"] == a for x in extra_mine) for a in ARMS}, **{f"in_meno_{a}": sum(cat.rows[x]["tipo"] == a for x in extra_ideal) for a in ARMS},
                    "budget_diff": b_number + b_type + b_origin, "budget_numero": b_number, "budget_tipo": b_type, "budget_origine": b_origin,
                })
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "scomposizione_scenari.csv", index=False)
    summary = []
    for (source, penalty), d in t.groupby(["fonte", "penalita_tipo"], sort=False):
        for group, mask in _band_masks(d).items():
            x = d[mask]
            summary.append({"fonte": source, "penalita_tipo": penalty, "fascia": group, "n_scenari": len(x), "gap_veri": x["gap_veri"].mean(), **{f"phi_{f}": x[f"phi_{f}"].mean() for f in FACTORS},
                            **{c: x[c].mean() for c in ["mezzi", "mezzi_veri", "uguali", "solo_tipo_diverso", "solo_base_diversa", "tipo_e_base_diversi", "in_piu", "in_meno"]},
                            **{f"in_piu_{a}": x[f"in_piu_{a}"].mean() for a in ARMS}, **{f"in_meno_{a}": x[f"in_meno_{a}"].mean() for a in ARMS},
                            **{c: x[c].mean() for c in ["budget_diff", "budget_numero", "budget_tipo", "budget_origine"]}})
    out = pd.DataFrame(summary)
    out.to_csv(OUT / "scomposizione.csv", index=False)
    _write_meta("scomposizione", {"appaiamento": "minuti tra le basi + penalità se il tipo è diverso", "penalita": TYPE_PENALTIES, "attribuzione": "valori di Shapley su numero, tipo, posizione"})
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 200)
    print(out.round(3).to_string(index=False))


# -------------------- 2. Stime dove l'effetto vero è zero --------------------

def diagnose_zeros() -> None:
    columns = ["scenario_id", "state_kind"] + [f"tau_{a}" for a in ARMS] + [f"adm_{a}" for a in ARMS] + NAMES
    val = pd.read_parquet(_path("val"), columns=columns)
    rf = pd.read_parquet(RF_REF)
    if not (rf["scenario_id"].to_numpy() == val["scenario_id"].to_numpy()).all():
        raise RuntimeError("Righe della RF non allineate alla validation")
    grf = pd.read_parquet(GRF_REF / "val_pred.parquet")
    estimates = {"punto_medio": midpoint_predict(val[NAMES]), "rf": rf[[f"mu_{a}" for a in ARMS]].to_numpy(),
                 "grf": absolute_effects(grf["Y_hat"].to_numpy(), grf[[f"contr_{a}" for a in ARMS[1:]]].to_numpy())}
    rows = []
    for source, e in estimates.items():
        for a, arm in enumerate(ARMS):
            tau = val[f"tau_{arm}"].to_numpy()
            groups = {"tutte": np.ones(len(val), dtype=bool), "ammissibili": val[f"adm_{arm}"].to_numpy(dtype=bool), **{f"stati {k}": (val["state_kind"] == k).to_numpy() for k in val["state_kind"].unique()}}
            for group, mask in groups.items():
                zero = mask & (np.abs(tau) <= cfg.GRF_TOL)
                nonzero = mask & ~(np.abs(tau) <= cfg.GRF_TOL)
                est = e[zero, a]
                pos = est[est > EPS]
                rows.append({"fonte": source, "braccio": arm, "gruppo": group, "righe": int(mask.sum()), "righe_effetto_zero": int(zero.sum()), "quota_effetto_zero": zero.sum() / mask.sum(),
                             **{f"quota_stima_oltre_{x:g}": float((est > max(x, EPS)).mean()) for x in ZERO_THRESHOLDS}, "quota_stima_negativa": float((est < -EPS).mean()),
                             "media_stima_a_zero": float(np.maximum(est, 0.0).mean()), "media_tra_positive": float(pos.mean()) if pos.size else np.nan, "mediana_tra_positive": float(np.median(pos)) if pos.size else np.nan,
                             "p90_tra_positive": float(np.percentile(pos, 90)) if pos.size else np.nan, "massimo": float(est.max()), "media_effetto_vero_non_zero": float(tau[nonzero].mean()) if nonzero.any() else np.nan,
                             "media_stima_con_effetto_non_zero": float(np.maximum(e[nonzero, a], 0.0).mean()) if nonzero.any() else np.nan})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "stime_a_effetto_zero.csv", index=False)
    _write_meta("zeri", {"righe": len(val), "soglia_effetto_zero": cfg.GRF_TOL, "stima_positiva": f"> {EPS}", "stime": "punto medio ricalcolato; RF e grf dalle previsioni del passo 9a"})
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 200)
    print(out.round(3).to_string(index=False))


# -------------------- 3. Regret per passo --------------------

def diagnose_regret(source: str) -> None:
    gate = pd.read_parquet(cfg.GATE_REF_DIR / "gate_table.parquet").sort_values("scenario_id")
    table = pd.read_csv(cfg.MODEL_PLANS_DIR / f"n{N}" / f"tabella_{source}.csv").set_index("scenario_id")
    scen = sc.load_scenarios().set_index("scenario_id")
    if set(scen.loc[gate["scenario_id"], "split"]) != {"val"}:
        raise ValueError("Solo scenari di validation")
    base_sim, cat, coords = CoverageSimulator(cfg.DATA_DIR), SlotCatalog(cfg.DATA_DIR), load_coordinates()
    predict = _load_source(source)
    rows = []
    for sid in gate["scenario_id"]:
        s = scen.loc[sid]
        limits = Limits.from_scenario(s)
        demand = sc.load_scenario_demand(sid)
        sim = base_sim.for_scenario(demand, {k: s[f"T_{k}"] for k in CODES})
        truth = TrueEffects(sim, cat.types, cat.bases)
        effects = EstimatedEffects(truth, ModelEstimates(predict, FeatureBuilder(sim, cat, s, demand, coords), cat))
        use_ratio = limits.budget_total is not None
        total = float(truth.demand.sum())
        st = _initial_state(cat, effects, limits)
        step, same_type, same_pair, compared = 0, 0, 0, 0
        while True:
            effects.state = st
            estimated = effects.gains(st.covered)            # una sola richiesta al modello per passo
            frozen = SimpleNamespace(gains=lambda _: estimated, types=effects.types, bases=effects.bases)
            best = _best_addition(st, cat, frozen, use_ratio)
            if best is None:
                break
            ideal = _best_addition(st, cat, truth, use_ratio)
            top = _best_addition(st, cat, truth, False)
            real = truth.gains(st.covered)
            info = lambda opt: (cat.rows[opt[0]]["tipo"], cat.rows[opt[0]]["fixed_commune"], float(real[truth.tidx[cat.rows[opt[0]]["tipo"]], truth.bidx[cat.rows[opt[0]]["fixed_commune"]]]), float(opt[2])) if opt else ("nessuna", "", 0.0, np.nan)
            tipo, base, gain, cost = info(best)
            ideal_tipo, ideal_base, ideal_gain, ideal_cost = info(ideal)
            _, _, top_gain, _ = info(top)
            step += 1
            if ideal is not None:
                compared += 1
                same_type += int(tipo == ideal_tipo)
                same_pair += int(tipo == ideal_tipo and base == ideal_base)
            rows.append({"scenario_id": sid, "fonte": source, "budget_total": s["budget_total"], "fascia": budget_band(s["budget_total"]), "passo": step, "tipo": tipo, "base": base, "costo": cost,
                         "stima": float(estimated[truth.tidx[tipo], truth.bidx[base]]), "vero": gain, "tipo_ideale": ideal_tipo, "base_ideale": ideal_base, "costo_ideale": ideal_cost, "vero_ideale": ideal_gain, "vero_massimo": top_gain,
                         "domanda_totale": total, "con_rapporto": use_ratio})
            before = st.covered.copy()
            _apply(st, cat, effects, best)
            if abs(float(((st.covered & ~before) * truth.demand).sum()) - gain) > TOL:
                raise RuntimeError(f"Guadagno vero diverso dalla copertura aggiunta: {source} {sid} passo {step}")
        saved = table.loc[sid]
        if (step, compared, same_type, same_pair) != (saved["passi_greedy"], saved["passi_confrontati"], saved["passi_stesso_tipo"], saved["passi_stessa_coppia"]):
            raise RuntimeError(f"Greedy ripercorso diverso da quello dei piani salvati: {source} {sid}")
        print(f"[{sid}] {source}: {step} passi", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"passi_{source}.parquet", index=False)
    print(f"[OK] {source}: i contatori dei {len(gate)} greedy coincidono con quelli salvati", flush=True)


def _regret_row(d: pd.DataFrame) -> dict:
    regret = d["vero_ideale"] - d["vero"]
    top_regret = d["vero_massimo"] - d["vero"]
    points = 100 * top_regret / d["domanda_totale"]
    ratio = d[d["con_rapporto"] & (d["costo"] > EPS) & (d["costo_ideale"] > EPS)]
    return {"n_passi": len(d), "stima_media": d["stima"].mean(), "vero_medio": d["vero"].mean(), "vero_ideale_medio": d["vero_ideale"].mean(), "vero_massimo_medio": d["vero_massimo"].mean(), "regret_criterio_medio": regret.mean(),
            "regret_massimo_medio": top_regret.mean(), "regret_massimo_mediano": top_regret.median(), "regret_massimo_p90": top_regret.quantile(0.9), "regret_punti_medio": points.mean(),
            "valore_preso_su_massimo": d["vero"].sum() / d["vero_massimo"].sum() if d["vero_massimo"].sum() > EPS else np.nan,
            "regret_rapporto_per_Meuro": ((ratio["vero_ideale"] / ratio["costo_ideale"] - ratio["vero"] / ratio["costo"]) * 1e6).mean() if len(ratio) else np.nan,
            "quota_stesso_tipo": (d["tipo"] == d["tipo_ideale"]).mean(), "quota_stessa_coppia": ((d["tipo"] == d["tipo_ideale"]) & (d["base"] == d["base_ideale"])).mean(), "quota_guadagno_vero_zero": (d["vero"] <= EPS).mean(), "sovrastima_media": (d["stima"] - d["vero"]).mean(), "costo_medio": d["costo"].mean()}


def summarize_regret() -> None:
    steps = pd.concat([pd.read_parquet(OUT / f"passi_{s}.parquet") for s in MODEL_SOURCES], ignore_index=True)
    rows, per_scenario, confusion = [], [], []
    for source, d in steps.groupby("fonte", sort=False):
        for group, mask in _band_masks(d).items():
            x = d[mask]
            for tipo in ["tutti"] + ARMS:
                y = x if tipo == "tutti" else x[x["tipo"] == tipo]
                if len(y):
                    rows.append({"fonte": source, "fascia": group, "tipo_scelto": tipo, "quota_passi": len(y) / len(x), **_regret_row(y)})
            gaps = x.assign(r=x["vero_massimo"] - x["vero"], z=(x["vero"] <= EPS) * x["costo"], p=100 * (x["vero_massimo"] - x["vero"]) / x["domanda_totale"]).groupby("scenario_id").agg(regret=("r", "sum"), regret_punti=("p", "sum"), budget_guadagno_zero=("z", "sum"), passi=("r", "size"))
            per_scenario.append({"fonte": source, "fascia": group, "n_scenari": len(gaps), "passi_medi": gaps["passi"].mean(), "regret_totale_medio": gaps["regret"].mean(), "regret_punti_totale_medio": gaps["regret_punti"].mean(), "budget_su_guadagno_zero_medio": gaps["budget_guadagno_zero"].mean()})
            c = pd.crosstab(x["tipo"], x["tipo_ideale"]).stack().rename("passi").reset_index()
            confusion.append(c.assign(fonte=source, fascia=group))
    out, totals = pd.DataFrame(rows), pd.DataFrame(per_scenario)
    out.to_csv(OUT / "regret_per_tipo.csv", index=False)
    totals.to_csv(OUT / "regret_per_scenario.csv", index=False)
    pd.concat(confusion, ignore_index=True).to_csv(OUT / "regret_tipo_scelto_e_ideale.csv", index=False)
    _write_meta("regret", {"passi": "solo greedy, lungo il percorso della fonte", "regret_massimo": "guadagno vero dell'aggiunta ammissibile migliore − guadagno vero della scelta", "regret_criterio": "come sopra, con la migliore secondo il criterio del planner (rapporto con limite di budget)"})
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 200)
    print(out.round(3).to_string(index=False))
    print(totals.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Diagnosi del passo 9b: solo validation, modelli e piani già salvati.")
    ap.add_argument("comando", choices=["piani", "zeri", "regret", "sintesi-regret"])
    ap.add_argument("--fonte", choices=MODEL_SOURCES)
    args = ap.parse_args()
    if args.comando == "piani":
        diagnose_plans()
    elif args.comando == "zeri":
        diagnose_zeros()
    elif args.comando == "regret":
        diagnose_regret(args.fonte)
    else:
        summarize_regret()


if __name__ == "__main__":
    main()
