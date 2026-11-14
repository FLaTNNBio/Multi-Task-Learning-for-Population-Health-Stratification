# -*- coding: utf-8 -*-
"""
cate/experiments/model_plans.py — Passo 9b: piani del planner fissato con gli effetti stimati, solo sulla validation.

Ogni piano si valuta con il simulatore (copertura vera) e passa dallo stesso controllo dei vincoli. Oracolo, flotta e planner con
effetti veri vengono da cate/results/gate_val150_insieme, senza rilanciare nulla.

Comandi (dalla cartella AmbulanzeASL):
    python -m cate.experiments.model_plans esporta-grf         # riaddestra grf con i semi del passo 9a e salva gli alberi
    python -m cate.experiments.model_plans esporta-rf          # riaddestra la RF C con i semi del passo 8 e salva gli alberi
    python -m cate.experiments.model_plans verifica-modelli    # le foreste compatte devono ridare le previsioni salvate
    python -m cate.experiments.model_plans piani --fonte grf --n 10
    python -m cate.experiments.model_plans riepilogo --n 10
Fonti: veri (controllo: deve riprodurre il cancello), punto_medio, rf, grf. Ogni fonte in un processo, per misurarne la RAM.
Passo 9c: rf_filtro, grf_filtro. Passo 10c: cmgp_filtro (GP sparso del 10b con il filtro del 9c e le soglie della RF) e
    python -m cate.experiments.model_plans confronto --n 150   # differenze di copertura di cmgp_filtro, bootstrap appaiato al 95%

Scrive in cate/results/piani_modelli/n<N>/: tabella_<fonte>.csv, piani_<fonte>.parquet, meta_<fonte>.json, e con riepilogo
riepilogo.csv.

Confronto finale (passo 11, cate/PROTOCOLLO_TEST.md): --split test --via-test legge il cancello in cate/results/test/cancello e
scrive in cate/results/test/piani/n<N>/; --out e --cartella servono alla verifica sulla validation senza toccare i risultati storici.
"""

import argparse
import ctypes
import gc
import json
import tempfile
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.checks import _load_train, _path, train_order
from cate.coverage import CODES, CoverageSimulator
from cate.dataset import ARMS
from cate.experiments.grf_effects import RF_LEAF, RF_MAX_FEATURES, RF_TREES
from cate.experiments.planner_variants import budget_band
from cate.features import FEATURE_SETS, FeatureBuilder, load_coordinates
from cate.model_planner import ModelEstimates, TrueEstimates, build_estimated_plan, midpoint_predict
from cate.models.causal_forest import export_r, write_inputs
from cate.models.compact_forest import CompactGrf, CompactRF, fit_export_rf
from cate.models.true_effects import TrueEffects
from cate.planner import Limits, SlotCatalog

SOURCES = ["veri", "punto_medio", "rf", "grf", "rf_filtro", "grf_filtro", "cmgp_filtro"]   # *_filtro: modello in due parti (passo 9c); cmgp: passo 10c
COMPARE_TO = ["punto_medio", "rf_filtro", "grf_filtro"]       # 10c: riferimenti del confronto bootstrap con cmgp_filtro
MODEL_SOURCES = ["punto_medio", "rf", "grf"]
GRF_REF = cfg.GRF_DIR / "n700_a200_y200_gruppi"
RF_REF = cfg.GRF_DIR / "rf_C_n700_val.parquet"
GRF_TREES, GRF_Y_TREES, GRF_GROUP, GRF_Y_GROUP, N_TRAIN = 200, 200, 50, 20, 700
TOL = 1e-6
NAMES = FEATURE_SETS[cfg.GRF_FEATURE_SET]


# -------------------- Memoria --------------------

class _Mem(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def memory_gb() -> dict:
    """Memoria di questo processo in GB (attuale e di picco)."""
    m = _Mem()
    m.cb = ctypes.sizeof(_Mem)
    kernel = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Mem), wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(m), m.cb):
        raise OSError("GetProcessMemoryInfo non riuscita")
    return {"attuale": m.WorkingSetSize / 1024 ** 3, "picco": m.PeakWorkingSetSize / 1024 ** 3, "picco_impegnata": m.PeakPagefileUsage / 1024 ** 3}


# -------------------- Esportazione e verifica delle foreste --------------------

def export_grf() -> None:
    """Stessi dati, gruppi e semi del passo 9a."""
    ids = train_order()[:N_TRAIN]
    t0 = time.perf_counter()
    train = pd.read_parquet(_path("train"), columns=["scenario_id", "W_arm", "Y"] + NAMES, filters=[("scenario_id", "in", ids)])
    x_train = train[NAMES].to_numpy(dtype=np.float32)
    w, y, clusters = train["W_arm"].to_numpy(), train["Y"].to_numpy(), pd.factorize(train["scenario_id"])[0] + 1
    del train
    x_val = pd.read_parquet(_path("val"), columns=NAMES)[NAMES].to_numpy(dtype=np.float32)
    out = cfg.MODELS_DIR / "grf_n700"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="grf_") as tmp:
        write_inputs(Path(tmp), x_train, w, y, clusters, x_val, ARMS)
        del x_train, x_val, w, y, clusters
        gc.collect()
        phases = export_r(Path(tmp), out, GRF_TREES, GRF_Y_TREES, GRF_GROUP, GRF_Y_GROUP)
    print(phases.round(2).to_string(index=False))
    print(f"[OK] grf esportata in {out}, {time.perf_counter() - t0:.0f} s", flush=True)


def export_rf() -> None:
    """Stessi dati, gruppi e semi del passo 8."""
    ids = train_order()[:N_TRAIN]
    out = cfg.MODELS_DIR / "rf_C_n700"
    out.mkdir(parents=True, exist_ok=True)
    for w, arm in enumerate(ARMS):
        t0 = time.perf_counter()
        x, y = _load_train(NAMES, ids, w)
        fit_export_rf(x, y, out / f"rf_{arm}.npz", RF_TREES, RF_LEAF, RF_MAX_FEATURES)
        print(f"[{datetime.now():%H:%M}] {arm}: {time.perf_counter() - t0:.0f} s", flush=True)
        del x, y
        gc.collect()
    print(f"[OK] RF esportata in {out}", flush=True)


def verify_models() -> None:
    x_val = pd.read_parquet(_path("val"), columns=NAMES)[NAMES].to_numpy(dtype=np.float32)
    t0 = time.perf_counter()
    grf = CompactGrf(cfg.MODELS_DIR / "grf_n700")
    mem = memory_gb()
    print(f"grf caricata in {time.perf_counter() - t0:.0f} s, memoria {mem}")
    t0 = time.perf_counter()
    y_hat, contr = grf.y_hat(x_val), grf.contrasts(x_val)
    print(f"previsione su {len(x_val)} righe in {time.perf_counter() - t0:.0f} s")
    ref = pd.read_parquet(GRF_REF / "val_pred.parquet")
    ref_contr = ref[[f"contr_{a}" for a in ARMS[1:]]].to_numpy()
    print(f"grf: differenza massima da 9a: Y_hat {np.abs(y_hat - ref['Y_hat'].to_numpy()).max():.2e}, contrasti {np.abs(contr - ref_contr).max():.2e}")
    del grf
    gc.collect()
    t0 = time.perf_counter()
    rf = CompactRF(cfg.MODELS_DIR / "rf_C_n700", ARMS)
    print(f"RF caricata in {time.perf_counter() - t0:.0f} s, memoria {memory_gb()}")
    t0 = time.perf_counter()
    mu = rf.effects(x_val)
    print(f"previsione su {len(x_val)} righe in {time.perf_counter() - t0:.0f} s")
    ref = pd.read_parquet(RF_REF)
    print("RF: differenza massima da 9a per braccio:", {a: float(np.abs(mu[:, i] - ref[f"mu_{a}"].to_numpy()).max()) for i, a in enumerate(ARMS)})


# -------------------- Piani --------------------

def _load_source(name: str):
    if name.endswith("_filtro"):                     # passo 9c: stima del modello solo dove il classificatore supera la soglia
        model = name[: -len("_filtro")]
        base = _load_source(model)
        clf = CompactRF(cfg.CLF_DIR, ARMS)
        key = cfg.CMGP_PLAN_THRESHOLDS if model == "cmgp" else model       # CMGP non ha soglie proprie: quelle scelte per la RF
        chosen = json.loads((cfg.TWO_PART_DIR / "soglie.json").read_text(encoding="utf-8"))[key]
        limit = np.array([chosen[a] for a in ARMS])
        return lambda table: np.where(clf.effects(table[NAMES].to_numpy(dtype=np.float32)) > limit, base(table), 0.0)
    if name == "grf":
        grf = CompactGrf(cfg.MODELS_DIR / "grf_n700")
        return lambda table: grf.effects(table[NAMES].to_numpy(dtype=np.float32))
    if name == "rf":
        rf = CompactRF(cfg.MODELS_DIR / "rf_C_n700", ARMS)
        return lambda table: rf.effects(table[NAMES].to_numpy(dtype=np.float32))
    if name == "cmgp":                               # passo 10c: GP sparso del 10b, media a posteriori
        from cate.models.cmgp import SparseMean
        gp = SparseMean(cfg.CMGP_PLAN_MODEL, cfg.CMGP_PLAN_VARIANT)
        return lambda table: gp.predict(table[NAMES].to_numpy(dtype=np.float32))
    if name == "punto_medio":
        return midpoint_predict
    raise ValueError(name)


def _pairs_table(sid: str, cat: SlotCatalog, plan: List[str], source: str) -> List[dict]:
    return [{"scenario_id": sid, "fonte": source, "site_id": s, "tipo": cat.rows[s]["tipo"], "base": cat.rows[s]["fixed_commune"],
             "origin": "fisso" if cat.rows[s]["is_fixed"] == 1 else ("esistente" if cat.rows[s]["is_existing"] == 1 else "acquisto")} for s in plan]


def _check_split(split: str, via_test: bool) -> None:
    if split == "test" and not via_test:
        raise SystemExit("Il test si usa solo con --via-test, al via del protocollo (cate/PROTOCOLLO_TEST.md)")


def gate_dir(split: str) -> Path:
    """Cancello (oracolo, effetti veri, flotta) dello split: validation storica o test del confronto finale."""
    return cfg.TEST_DIR / "cancello" if split == "test" else cfg.GATE_REF_DIR


def plans_dir(split: str, n: int) -> Path:
    return cfg.TEST_DIR / "piani" / f"n{n}" if split == "test" else cfg.MODEL_PLANS_DIR / f"n{n}"


def run_plans(source: str, n: int, split: str = "val", via_test: bool = False, out: Path = None) -> None:
    _check_split(split, via_test)
    ref = gate_dir(split)
    gate = pd.read_parquet(ref / "gate_table.parquet").sort_values("scenario_id").head(n)
    fleet = pd.read_parquet(ref / "baselines_table.parquet").set_index("scenario_id")
    true_plans = pd.read_parquet(ref / "plans.parquet")
    true_plans = true_plans[true_plans["method"] == "swap"]
    scen = sc.load_scenarios().set_index("scenario_id")
    if set(scen.loc[gate["scenario_id"], "split"]) != {split}:
        raise ValueError(f"Scenari del cancello non tutti dello split {split}")
    base_sim = CoverageSimulator(cfg.DATA_DIR)
    cat = SlotCatalog(cfg.DATA_DIR)
    coords = load_coordinates()

    t0 = time.perf_counter()
    predict = None if source == "veri" else _load_source(source)
    load_seconds = time.perf_counter() - t0
    gc.collect()
    mem_loaded = memory_gb()
    print(f"[{source}] caricata in {load_seconds:.1f} s, memoria {mem_loaded}", flush=True)

    rows, plan_rows = [], []
    for g in gate.to_dict("records"):
        sid = g["scenario_id"]
        s = scen.loc[sid]
        limits = Limits.from_scenario(s)
        demand = sc.load_scenario_demand(sid)
        sim = base_sim.for_scenario(demand, {k: s[f"T_{k}"] for k in CODES})
        truth = TrueEffects(sim, cat.types, cat.bases)
        estimates = TrueEstimates(truth) if source == "veri" else ModelEstimates(predict, FeatureBuilder(sim, cat, s, demand, coords), cat)

        t0 = time.perf_counter()
        plan, info = build_estimated_plan(cat, truth, estimates, limits)
        seconds = time.perf_counter() - t0

        reference = true_plans[true_plans["scenario_id"] == sid]["site_id"].tolist()
        violations = cat.violations(plan, limits)              # controllo indipendente da chi ha costruito il piano
        cov, res = sim.coverage(cat.plan_pairs(plan)), cat.resources(plan)   # copertura vera, mai le stime
        cov_true = sim.coverage(cat.plan_pairs(reference))["total_pct"]
        res_true = cat.resources(reference)
        f = fleet.loc[sid]
        den = g["cov_oracle"] - f["cov_fleet"]

        # confronto con il piano a effetti veri: mezzi non fissi
        free = lambda p: [cat.plan_pairs([x])[0] for x in p if cat.rows[x]["is_fixed"] != 1]
        mine, ideal = free(plan), free(reference)
        by_base = lambda pairs: {b: sorted(t for t, c in pairs if c == b) for b in {c for _, c in pairs}}
        mb, ib = by_base(mine), by_base(ideal)
        common = set(mb) & set(ib)
        shared = sum(min(mine.count(p), ideal.count(p)) for p in set(ideal))
        count_types = lambda pairs: pd.Series([t for t, _ in pairs]).value_counts().reindex(ARMS, fill_value=0)
        rows.append({
            "scenario_id": sid, "fonte": source, "budget_total": s["budget_total"], "fascia": budget_band(s["budget_total"]), "fleet_ok": bool(f["fleet_ok"]),
            "cov_oracle": g["cov_oracle"], "cov_fleet": f["cov_fleet"], "cov_veri": cov_true, "cov": cov["total_pct"], **{f"cov_{c}": cov[f"{c}_pct"] for c in CODES},
            "gap_oracolo": g["cov_oracle"] - cov["total_pct"], "gap_veri": cov_true - cov["total_pct"],
            "quota": (cov["total_pct"] - f["cov_fleet"]) / den if den > TOL else np.nan, "n_violazioni": len(violations), "violazioni": "; ".join(violations),
            "basi_in_comune": len(common), "basi_stesso_tipo": sum(mb[b] == ib[b] for b in common), "mezzi_veri": len(ideal), "mezzi": len(mine), "coppie_in_comune": shared,
            "passi_greedy": info["passi"], "passi_confrontati": info["passi_confrontati"], "passi_stesso_tipo": info["stesso_tipo"], "passi_stessa_coppia": info["stessa_coppia"],
            **{f"n_{a}": int(count_types(mine)[a]) for a in ARMS}, **{f"n_{a}_veri": int(count_types(ideal)[a]) for a in ARMS},
            "stesso_piano_veri": set(plan) == set(reference), "doctors": res["doctors_used"], "budget_used": res["budget_used"], "cost": res["total_cost"], "budget_veri": res_true["budget_used"], "cost_veri": res_true["total_cost"], "n_vehicles": len(plan),
            "secondi": seconds, "sec_greedy": info["sec_greedy"], "sec_scambi": info["sec_scambi"],
            **{k: info[k] for k in ["scambi", "cambi_tipo", "cambi_origine", "aggiunte", "fermato_ciclo", "fermato_limite"]},
            "sec_covariate": estimates.seconds["covariate"] if source != "veri" else 0.0, "sec_modello": estimates.seconds["modello"] if source != "veri" else 0.0,
            "righe_stimate": estimates.rows if source != "veri" else 0,
        })
        plan_rows += _pairs_table(sid, cat, plan, source)
        r = rows[-1]
        print(f"[{sid}] {r['fascia']:>13s} oracolo {r['cov_oracle']:.2f} veri {r['cov_veri']:.2f} {source} {r['cov']:.2f}, scambi {r['scambi']}, aggiunte {r['aggiunte']}, ciclo {r['fermato_ciclo']}, "
              f"{seconds:.1f} s (covariate {r['sec_covariate']:.1f}, modello {r['sec_modello']:.1f})", flush=True)

    table = pd.DataFrame(rows)
    out = Path(out) if out else plans_dir(split, n)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"tabella_{source}.csv", index=False)
    pd.DataFrame(plan_rows).to_parquet(out / f"piani_{source}.parquet", index=False)
    mem = memory_gb()
    (out / f"meta_{source}.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "split": split, "scenari": table["scenario_id"].tolist(), "fonte": source,
        "planner": "insieme, cicli in cate/model_planner.py", "riferimento": str(ref.relative_to(cfg.ROOT)).replace("\\", "/"), "covariate": cfg.GRF_FEATURE_SET,
        "guadagni_negativi": "portati a zero", "secondi_caricamento": load_seconds, "memoria_dopo_caricamento_gb": mem_loaded, "memoria_finale_gb": mem,
        "secondi_totali_piani": float(table["secondi"].sum()),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{source}] {table['secondi'].sum():.0f} s sui piani, memoria {mem}, violazioni {int(table['n_violazioni'].sum())}")

    if source == "veri":
        different = table[~table["stesso_piano_veri"]]
        worst = float(np.abs(table["cov"] - table["cov_veri"]).max())
        print(f"[CONTROLLO] piani uguali a build_plan: {int(table['stesso_piano_veri'].sum())} su {len(table)}; differenza massima di copertura {worst:.2e}")
        if len(different):
            print(different[["scenario_id", "cov", "cov_veri", "scambi"]].to_string(index=False))


# -------------------- Riepilogo --------------------

def summarize(n: int, split: str = "val", folder: Path = None, out: Path = None) -> None:
    folder = Path(folder) if folder else plans_dir(split, n)
    out_dir = Path(out) if out else folder
    tables = {s: pd.read_csv(folder / f"tabella_{s}.csv") for s in SOURCES if (folder / f"tabella_{s}.csv").exists()}
    low, high = cfg.BUDGET_BANDS
    bands = [f"fino a {low / 1e6:.0f} M€", f"{low / 1e6:.0f}-{high / 1e6:.0f} M€", f"oltre {high / 1e6:.0f} M€", "senza limite"]
    rows = []
    for source, t in tables.items():
        groups = {"tutti": np.ones(len(t), dtype=bool), "con limite": t["budget_total"].notna().to_numpy(), f"sotto {high / 1e6:.0f} M€": (t["budget_total"] <= high).to_numpy(),
                  **{b: (t["fascia"] == b).to_numpy() for b in bands}}
        for group, mask in groups.items():
            d = t[mask]
            if d.empty:
                continue
            q = d[d["fleet_ok"] & d["quota"].notna()]
            rows.append({
                "fascia": group, "fonte": source, "n_scenari": len(d), "copertura_media": d["cov"].mean(), "oracolo_media": d["cov_oracle"].mean(), "veri_media": d["cov_veri"].mean(), "flotta_media": d["cov_fleet"].mean(),
                "distanza_solver_media": d["gap_oracolo"].mean(), "distanza_solver_mediana": d["gap_oracolo"].median(), "distanza_solver_max": d["gap_oracolo"].max(),
                "distanza_veri_media": d["gap_veri"].mean(), "distanza_veri_mediana": d["gap_veri"].median(), "distanza_veri_max": d["gap_veri"].max(),
                "n_quota": len(q), "quota_aggregata": (q["cov"] - q["cov_fleet"]).sum() / (q["cov_oracle"] - q["cov_fleet"]).sum() if len(q) else np.nan, "quota_mediana": q["quota"].median() if len(q) else np.nan,
                "stesso_tipo_a_parita_di_base": d["basi_stesso_tipo"].sum() / d["basi_in_comune"].sum() if d["basi_in_comune"].sum() else np.nan,
                "basi_in_comune_su_veri": d["basi_in_comune"].mean(), "coppie_in_comune_su_veri": d["coppie_in_comune"].sum() / d["mezzi_veri"].sum(),
                "passo_stesso_tipo": d["passi_stesso_tipo"].sum() / d["passi_confrontati"].sum() if d["passi_confrontati"].sum() else np.nan,
                "passo_stessa_coppia": d["passi_stessa_coppia"].sum() / d["passi_confrontati"].sum() if d["passi_confrontati"].sum() else np.nan,
                "secondi_medi": d["secondi"].mean(), "secondi_max": d["secondi"].max(), "scambi_medi": d["scambi"].mean(), "aggiunte_medie": d["aggiunte"].mean(), "cicli": int(d["fermato_ciclo"].sum()), "limiti": int(d["fermato_limite"].sum()),
                "violazioni": int(d["n_violazioni"].sum()), "mezzi_medi": d["n_vehicles"].mean(), "medici_medi": d["doctors"].mean(), "budget_usato_medio": d["budget_used"].mean(),
                "budget_veri_medio": d["budget_veri"].mean(), "costo_medio": d["cost"].mean(), "costo_veri_medio": d["cost_veri"].mean(), "rapporto_costo_mediano": (d["cost"] / d["cost_veri"]).median(),
                **{f"piani_oltre_{r:g}x": int((d["cost"] > r * d["cost_veri"] + TOL).sum()) for r in cfg.PLAN_COST_RATIOS},
                **{f"{a}_medi": d[f"n_{a}"].mean() for a in ARMS}, **{f"{a}_veri_medi": d[f"n_{a}_veri"].mean() for a in ARMS},
            })
    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "riepilogo.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 50, "display.max_rows", 100)
    print(out[["fascia", "fonte", "n_scenari", "copertura_media", "oracolo_media", "veri_media", "distanza_solver_media", "distanza_solver_mediana", "distanza_veri_media", "distanza_veri_max", "n_quota", "quota_aggregata", "quota_mediana", "violazioni"]].round(3).to_string(index=False))
    print(out[["fascia", "fonte", "stesso_tipo_a_parita_di_base", "coppie_in_comune_su_veri", "passo_stesso_tipo", "passo_stessa_coppia", "secondi_medi", "secondi_max", "scambi_medi", "aggiunte_medie", "cicli", "limiti", "mezzi_medi", "medici_medi", "budget_usato_medio"]].round(3).to_string(index=False))
    print(out[["fascia", "fonte", "n_scenari", "budget_usato_medio", "budget_veri_medio", "costo_medio", "costo_veri_medio", "rapporto_costo_mediano"] + [f"piani_oltre_{r:g}x" for r in cfg.PLAN_COST_RATIOS]
              + [f"{a}_medi" for a in ARMS] + [f"{a}_veri_medi" for a in ARMS]].round(3).to_string(index=False))


def compare(n: int, source: str = "cmgp_filtro", split: str = "val", folder: Path = None, out: Path = None) -> None:
    """Passo 10c: differenza di copertura (source − riferimento) scenario per scenario, con intervallo bootstrap appaiato al 95%."""
    folder = Path(folder) if folder else plans_dir(split, n)
    out_dir = Path(out) if out else folder
    mine = pd.read_csv(folder / f"tabella_{source}.csv").set_index("scenario_id")
    low, high = cfg.BUDGET_BANDS
    bands = [f"fino a {low / 1e6:.0f} M€", f"{low / 1e6:.0f}-{high / 1e6:.0f} M€", f"oltre {high / 1e6:.0f} M€", "senza limite"]
    rows = []
    for ri, ref in enumerate(COMPARE_TO):
        other = pd.read_csv(folder / f"tabella_{ref}.csv").set_index("scenario_id")
        if set(other.index) != set(mine.index):
            raise ValueError(f"{ref}: scenari diversi da {source}")
        other = other.loc[mine.index]
        diff_all = (mine["cov"] - other["cov"]).to_numpy()
        groups = {"tutti": np.ones(len(mine), dtype=bool), "con limite": mine["budget_total"].notna().to_numpy(),
                  f"sotto {high / 1e6:.0f} M€": (mine["budget_total"] <= high).to_numpy(), **{b: (mine["fascia"] == b).to_numpy() for b in bands}}
        for gi, (group, mask) in enumerate(groups.items()):
            d = diff_all[mask]
            if not len(d):
                continue
            # un generatore per coppia (gruppo, riferimento): il risultato non dipende dall'ordine dei calcoli
            rng = np.random.default_rng([cfg.PLANNER_BOOT_SEED, 10, gi, ri])
            boot = d[rng.integers(len(d), size=(cfg.PLANNER_BOOT_N, len(d)))].mean(axis=1)
            rows.append({"fascia": group, "fonte": source, "riferimento": ref, "n_scenari": len(d), "differenza_media": d.mean(), "differenza_mediana": float(np.median(d)),
                         "ic95_min": np.percentile(boot, 2.5), "ic95_max": np.percentile(boot, 97.5), "scenari_meglio": int((d > TOL).sum()), "scenari_peggio": int((d < -TOL).sum()),
                         "scenari_pari": int((np.abs(d) <= TOL).sum()), "differenza_min": d.min(), "differenza_max": d.max()})
    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"confronto_{source}.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_rows", 100)
    print(out.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Piani del planner fissato con gli effetti stimati (validation; test solo con --via-test).")
    ap.add_argument("comando", choices=["esporta-grf", "esporta-rf", "verifica-modelli", "piani", "riepilogo", "confronto"])
    ap.add_argument("--fonte", choices=SOURCES)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--split", choices=["val", "test"], default="val", help="test: confronto finale, con --via-test (cate/PROTOCOLLO_TEST.md)")
    ap.add_argument("--via-test", action="store_true")
    ap.add_argument("--cartella", help="riepilogo e confronto: cartella delle tabelle (predefinita: quella dello split)")
    ap.add_argument("--out", help="Cartella di uscita (predefinita: quella dello split); per la verifica sulla validation")
    args = ap.parse_args()
    if args.comando == "esporta-grf":
        export_grf()
    elif args.comando == "esporta-rf":
        export_rf()
    elif args.comando == "verifica-modelli":
        verify_models()
    elif args.comando == "piani":
        run_plans(args.fonte, args.n, args.split, args.via_test, args.out)
    elif args.comando == "confronto":
        _check_split(args.split, args.via_test)
        compare(args.n, split=args.split, folder=args.cartella, out=args.out)
    else:
        _check_split(args.split, args.via_test)
        summarize(args.n, args.split, args.cartella, args.out)


if __name__ == "__main__":
    main()
