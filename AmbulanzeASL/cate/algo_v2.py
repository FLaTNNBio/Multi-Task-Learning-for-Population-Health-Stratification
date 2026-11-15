# -*- coding: utf-8 -*-
"""
cate/algo_v2.py — "Esegui algoritmo 2" della web app (passo 12): piano con CMGP filtrato e planner "insieme" fissato.

allocator_v2.py, dentro i marcatori INIZIO/FINE MODELLO, chiama plan_problem(pb, ...) al posto del solve CP-SAT e riceve lo stesso
dizionario `best` di solve_mip: il resto del programma (export_results, run_summary.csv, riga [ALGO v2]) resta quello dell'oracolo.

Situazione: come uno scenario di cate/experiments/model_plans.py (passo 10c), ricostruita dai parametri ricevuti:
  - domanda pesata e fasce dei comuni dalla cartella --data-dir (weighted_demand_by_comune_code.csv); missioni totali = somma di
    n_missioni; soglie, velocità e medici per tipo da `pb`; codici con medico da doctor_codes_req;
  - catalogo degli slot di cate/planner.py, allineato a `pb` (costi e personale ricevuti);
  - medici, infermieri e budget dai parametri; un budget "all" diventa il budget "purchase" equivalente, togliendo il costo dei mezzi
    fissi, che sono sempre attivi (stesso vincolo intero dell'oracolo: verificato in cate/experiments/verify_algo_v2.py).
Modello e soglie: quelli congelati nel protocollo (cate/PROTOCOLLO_TEST.md): GP sparso FITC a 4.000 punti, classificatore del 9c e
soglie della RF; se ne controlla l'hash contro cate/results/test/modelli_hash.json.

Nel log: avvisi per i parametri fuori dagli intervalli degli scenari di addestramento, per quelli diversi dalla configurazione fissa
e, senza limite di budget, per la tendenza a spendere più del minimo; errore per le opzioni che il planner non sa trattare.
"""

import atexit
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cate import config as cfg
from cate.coverage import CODES, CoverageParams, CoverageSimulator, alloc
from cate.planner import Limits, SlotCatalog

TAG = "[ALGO v2]"
HASH_KEYS = ["cmgp", "classificatore", "soglie"]          # i file del modello usati dal bottone 2 (chiavi di cfg.FINAL_MODEL_FILES)
STRUCTURAL = {"bases": "ATT_POT", "limit-bases": "0", "reloc-psaut": "off", "auto-med-transport": "off"}
THRESHOLD_TOL = 0.002                                     # soglie arrotondate a 2 decimali: scarto massimo tra i fattori dei 4 codici
# costo dei piani senza limite di budget, diviso per il costo minimo (mediana; cate/results/oracolo_due_fasi e cate/results/test)
UNLIMITED_COST_RATIO = "1,83 volte sulla validation e 1,70 sul test"


def log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[AVVISO] {TAG} {msg}", flush=True)


# -------------------- Tempo totale del processo --------------------

def _process_start() -> Optional[float]:
    """Ora di avvio del processo (Windows: GetProcessTimes), oppure None se non si può leggere."""
    try:
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE          # pseudo-handle −1: va passato a 64 bit, non come int
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
        ft = [ctypes.c_ulonglong() for _ in range(4)]
        if k32.GetProcessTimes(k32.GetCurrentProcess(), *[ctypes.byref(f) for f in ft]):
            return ft[0].value / 1e7 - 11644473600.0       # FILETIME (100 ns dal 1601) in secondi dal 1970
    except Exception:
        pass
    return None


_T_IMPORT = time.time()                                    # riserva: quando allocator_v2.py importa questo modulo, prima di leggere i dati


def _log_total_time() -> None:
    start = _process_start()
    since = "dall'avvio del processo" if start is not None else "dall'import del modulo"
    log(f"tempo totale del run ({since}, caricamento di dati e modello compreso): {time.time() - (start or _T_IMPORT):.1f} s")


# -------------------- Riga di comando --------------------

def _cli(argv: List[str]) -> Dict[str, str]:
    """Opzioni "--chiave valore" della riga di comando (l'ultima vince, come argparse); le opzioni senza valore valgono "true"."""
    out = {}
    for i, a in enumerate(argv):
        if a.startswith("--"):
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            out[a[2:]] = nxt if nxt is not None and not nxt.startswith("--") else "true"
    return out


# -------------------- Hash dei file del modello --------------------

def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_hashes() -> Dict[str, str]:
    """Hash dei file usati, con le stesse chiavi e regole di final_effects.model_hashes (nelle cartelle si escludono val_*, oof_*)."""
    out = {}
    for key in HASH_KEYS:
        path = cfg.FINAL_MODEL_FILES[key]
        files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith(("val_", "oof_")))
        for p in files:
            out[f"{key}/{p.name}"] = _sha256(p)
    return out


def check_hashes() -> dict:
    now = model_hashes()
    frozen = json.loads((cfg.TEST_DIR / "modelli_hash.json").read_text(encoding="utf-8"))["file"]
    diff = sorted(k for k in now if frozen.get(k) != now[k])
    for k, h in now.items():
        log(f"modello {k}: sha256 {h} {'= congelato' if k not in diff else 'DIVERSO DAL CONGELATO'}")
    if diff:
        warn(f"file del modello diversi da quelli congelati (cate/results/test/modelli_hash.json): {diff}")
    else:
        log(f"hash dei {len(now)} file del modello identici a quelli congelati")
    return {"file": now, "identici_al_congelato": not diff, "diversi": diff}


# -------------------- Catalogo e parametri allineati a pb --------------------

def _per_type(pb, values: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    out = {}
    for i, sl in enumerate(pb.slots):
        if mask is None or mask[i]:
            out.setdefault(sl.tipo, float(values[i]))
    return out


def aligned_catalog(pb, data_dir: Path) -> SlotCatalog:
    """Catalogo di cate/planner.py con gli stessi slot di pb e i loro costi e personale. Errore se gli slot non sono gli stessi."""
    cat = SlotCatalog(data_dir)
    ids = [sl.site_id for sl in pb.slots]
    if sorted(ids) != sorted(cat.rows):
        raise SystemExit(f"{TAG} [ERRORE] gli slot del problema non coincidono con quelli del catalogo del planner "
                         f"({len(set(ids) - set(cat.rows))} in più, {len(set(cat.rows) - set(ids))} in meno)")
    new = pd.DataFrame({"site_id": ids, "capex": pb.capex.astype(float), "opex": pb.opex.astype(float),
                        "doctors_need": pb.doctors_need.astype(float), "nurses_need": pb.nurses_need.astype(float),
                        "tipo_pb": [sl.tipo for sl in pb.slots], "base_pb": [sl.base for sl in pb.slots],
                        "fixed_pb": [int(sl.is_fixed) for sl in pb.slots], "family_pb": [sl.family or "" for sl in pb.slots]}).set_index("site_id")
    s = cat.slots.set_index("site_id")
    new = new.loc[s.index]
    same = ((new["tipo_pb"] == s["tipo"]) & (new["base_pb"].map(alloc.norm_commune) == s["fixed_commune"].map(alloc.norm_commune))
            & (new["fixed_pb"] == s["is_fixed"].astype(int)) & (new["family_pb"] == s["reloc_family"].fillna("").astype(str)))
    if not same.all():
        raise SystemExit(f"{TAG} [ERRORE] tipo, base, fisso o famiglia diversi in {int((~same).sum())} slot tra problema e catalogo")
    # stessi slot: costi e personale presi dal problema (i valori ricevuti dalla riga di comando)
    for c in ["capex", "opex", "doctors_need", "nurses_need"]:
        cat.slots[c] = new[c].to_numpy()
    cat.slots["budget_cost"] = np.where(cat.slots["is_fixed"] == 1, 0.0, cat.slots["capex"] + cat.slots["opex"])
    cat.rows = {r["site_id"]: r for r in cat.slots.to_dict("records")}
    cat.family_rows = {}
    for r in cat.rows.values():
        if r["reloc_family"]:
            cat.family_rows.setdefault(r["reloc_family"], r)
    cat.mandatory_families = sorted(f for f, r in cat.family_rows.items() if r["doctors_need"] <= 0)
    return cat


def training_differences(pb, cat_ref: SlotCatalog) -> List[str]:
    """Costi, personale e velocità per tipo diversi dalla configurazione fissa degli scenari di addestramento (cfg.ORACLE_FIXED)."""
    out = []
    ref = cat_ref.slots.set_index("site_id")
    ids = [sl.site_id for sl in pb.slots]
    for name, values in [("capex", pb.capex), ("opex (con infermieri)", pb.opex), ("medici per mezzo", pb.doctors_need),
                         ("infermieri per mezzo", pb.nurses_need)]:
        col = {"capex": "capex", "opex (con infermieri)": "opex", "medici per mezzo": "doctors_need", "infermieri per mezzo": "nurses_need"}[name]
        diff = ~np.isclose(np.asarray(values, dtype=float), ref.loc[ids, col].to_numpy(dtype=float), rtol=0, atol=1e-6)
        if diff.any():
            types = sorted({pb.slots[i].tipo for i in np.where(diff)[0]})
            out.append(f"{name} diversi per {', '.join(types)}")
    speed_ref = alloc.parse_map(cfg.ORACLE_FIXED["type-speed"], cast=float)
    speed = _per_type(pb, pb.slot_speed)
    diff = sorted(t for t, v in speed.items() if not np.isclose(v, speed_ref.get(t, 1.0)))
    if diff:
        out.append(f"velocità diverse per {', '.join(f'{t}={speed[t]:g} (addestramento {speed_ref.get(t, 1.0):g})' for t in diff)}")
    return out


# -------------------- Controlli dei parametri --------------------

def structural_errors(opts: Dict[str, str], psaut_min: int, psaut_exact: Optional[int], doctor_cover_mode: str,
                      auto_med_transport: str) -> List[str]:
    out = []
    for key, val in STRUCTURAL.items():
        got = opts.get(key)
        if key == "auto-med-transport":
            got = auto_med_transport
        if got is not None and str(got) != val:
            out.append(f"--{key} {got} (il planner supporta solo {val})")
    fixed_psaut = cfg.ORACLE_FIXED["psaut-exact"]
    if psaut_exact is not None and str(psaut_exact) != fixed_psaut:
        out.append(f"--psaut-exact {psaut_exact} (PSAUT fissi: {fixed_psaut})")
    if int(psaut_min or 0) > int(fixed_psaut):
        out.append(f"--psaut-min {psaut_min} (PSAUT fissi: {fixed_psaut})")
    if doctor_cover_mode not in ("strict", "off"):
        out.append(f"--doctor-cover {doctor_cover_mode} (il simulatore di copertura supporta strict e off)")
    return out


def range_warnings(thr_vec: np.ndarray, doctors: Optional[float], nurses: Optional[float], budget: Optional[float],
                   missions: float) -> List[str]:
    R = cfg.SCENARIO_RANGES
    out = []
    for name, val, key in [("medici totali", doctors, "doctors_total"), ("infermieri totali", nurses, "nurses_total")]:
        lo, hi = R[key]
        if val is None:
            out.append(f"{name} senza limite: negli scenari di addestramento c'era sempre un limite tra {lo} e {hi}")
        elif not lo <= val <= hi:
            out.append(f"{name} {val:g} fuori dall'intervallo degli scenari di addestramento [{lo}, {hi}]")
    if budget is not None:
        lo, hi = R["budget_total"]
        if not lo <= budget <= hi:
            out.append(f"budget {budget / 1e6:.2f} M€ fuori dall'intervallo degli scenari di addestramento "
                       f"[{lo / 1e6:g}, {hi / 1e6:g}] M€ (sopra il massimo il modello lo vede come {hi / 1e6:g} M€)")
    factors = np.array([thr_vec[i] / cfg.BASE_THRESHOLDS[k] for i, k in enumerate(CODES)])
    lo, hi = R["threshold_factor"]
    if factors.max() - factors.min() > THRESHOLD_TOL:
        out.append("soglie non proporzionali a 8/20/30/45 (negli scenari di addestramento variava un solo fattore): fattori "
                   + ", ".join(f"{k} {f:.3f}" for k, f in zip(CODES, factors)))
    if factors.min() < lo - 1e-9 or factors.max() > hi + 1e-9:
        out.append(f"soglie fuori dall'intervallo degli scenari di addestramento (fattore {factors.min():.3f}–{factors.max():.3f}, "
                   f"ammesso {lo}–{hi} su 8/20/30/45 min)")
    lo, hi = R["total_missions"]
    if not lo <= missions <= hi:
        out.append(f"missioni totali {missions:g} fuori dall'intervallo degli scenari di addestramento [{lo}, {hi}]")
    return out


def purchase_budget(pb, budget_total: Optional[float], budget_mode: str) -> Optional[float]:
    """Budget "purchase" equivalente. In modalità "all" l'oracolo somma capex + opex di tutti gli slot attivi; i fissi sono sempre attivi,
    quindi il vincolo è lo stesso togliendo il loro costo dal limite. Coefficienti interi come in solve_mip (round(costo × 1000))."""
    if budget_total is None:
        return None
    if budget_mode == "purchase":
        return float(budget_total)
    scale = 1000
    fixed = sum(int(round((pb.capex[i] + pb.opex[i]) * scale)) for i in range(len(pb.slots)) if pb.slots[i].is_fixed)
    return (int(round(float(budget_total) * scale)) - fixed) / scale


# -------------------- Piano --------------------

def plan_problem(pb, doctor_codes_req: List[bool], doctor_cover_mode: str, psaut_min: int, psaut_exact: Optional[int],
                 doctors_total: Optional[float], nurses_total: Optional[float], budget_total: Optional[float], budget_mode: str,
                 auto_med_transport: str, lambda_cost: float, argv: Optional[List[str]] = None):
    """Piano con CMGP filtrato e planner "insieme"; restituisce (best, info) come solve_mip."""
    from cate.experiments.model_plans import _load_source
    from cate.features import FeatureBuilder, load_coordinates
    from cate.model_planner import ModelEstimates, build_estimated_plan
    from cate.models.true_effects import TrueEffects

    t_start = time.perf_counter()
    atexit.register(_log_total_time)                      # a fine processo, dopo la scrittura dei file dei risultati
    argv = list(sys.argv if argv is None else argv)
    opts = _cli(argv)
    data_dir = Path(opts["data-dir"])
    log("piano con CMGP filtrato (GP sparso FITC a 4.000 punti, filtro del classificatore con le soglie della RF) e planner "
        f"\"{cfg.PLANNER_DEFAULT}\", come al passo 10c; dati da {data_dir}")

    errors = structural_errors(opts, psaut_min, psaut_exact, doctor_cover_mode, auto_med_transport)
    if errors:
        raise SystemExit(f"{TAG} [ERRORE] opzioni che il planner non sa trattare: " + "; ".join(errors))

    # --- situazione: domanda dello scenario, parametri di copertura presi dal problema
    demand = pd.read_csv(data_dir / "weighted_demand_by_comune_code.csv")
    missions = float(demand["n_missioni"].sum())
    params = CoverageParams(
        thresholds={k: float(pb.thr_vec[i]) for i, k in enumerate(CODES)},
        type_speed=_per_type(pb, pb.slot_speed),
        doctors_per_type=_per_type(pb, pb.doctors_need),
        doctor_codes=[c for c, r in zip(CODES, doctor_codes_req) if r],
        doctor_cover=doctor_cover_mode)
    sim = CoverageSimulator(data_dir, params).for_scenario(demand, params.thresholds)
    if [alloc.norm_commune(c) for c in pb.communes] != sim.communes or not np.array_equal(sim.demand, pb.demand):
        raise SystemExit(f"{TAG} [ERRORE] comuni o domanda del simulatore diversi da quelli del problema")
    times = np.array([sim.vehicle_times(sl.tipo, sl.base) for sl in pb.slots])
    if not np.array_equal(times, pb.times):
        raise SystemExit(f"{TAG} [ERRORE] tempi del simulatore diversi da quelli del problema")

    cat_ref = SlotCatalog(data_dir)
    cat = aligned_catalog(pb, data_dir)
    for w in training_differences(pb, cat_ref):
        warn(f"{w} rispetto alla configurazione degli scenari di addestramento: il piano rispetta i valori ricevuti, ma le stime "
             "vengono da un modello addestrato con quelli fissi")

    # --- limiti: senza limite di medici o infermieri si usa il totale che servirebbe a tutti gli slot (nessun vincolo di fatto)
    budget = purchase_budget(pb, budget_total, budget_mode)
    if budget_mode != "purchase" and budget is not None:
        log(f"budget \"{budget_mode}\" {budget_total:,.0f} € convertito nel budget \"purchase\" equivalente {budget:,.0f} € (tolti i mezzi fissi, sempre attivi)")
    for w in range_warnings(pb.thr_vec, doctors_total, nurses_total, budget, missions):
        warn(w)
    if budget is None:
        warn("senza limite di budget il metodo tende a spendere più del minimo: il costo dei suoi piani è stato in mediana "
             f"{UNLIMITED_COST_RATIO} quello del piano più economico con la copertura dell'oracolo")
    if float(lambda_cost or 0) != 0:
        warn(f"--lambda-cost {lambda_cost:g} ignorato: il planner massimizza la copertura entro i limiti, come con lambda-cost 0")
    doctors = float(doctors_total) if doctors_total is not None else float(pb.doctors_need.sum())
    nurses = float(nurses_total) if nurses_total is not None else float(pb.nurses_need.sum())
    scenario = pd.Series({"scenario_id": "WEB", "doctors_total": doctors, "nurses_total": nurses,
                          "budget_total": np.nan if budget is None else budget, "total_missions": missions})
    limits = Limits.from_scenario(scenario)

    # --- modello congelato
    hashes = check_hashes()
    t0 = time.perf_counter()
    predict = _load_source("cmgp_filtro")
    t_load = time.perf_counter() - t0
    log(f"modello caricato in {t_load:.1f} s")

    t0 = time.perf_counter()
    truth = TrueEffects(sim, cat.types, cat.bases)
    estimates = ModelEstimates(predict, FeatureBuilder(sim, cat, scenario, demand, load_coordinates(cfg.DATA_DIR)), cat)
    plan, info = build_estimated_plan(cat, truth, estimates, limits)
    t_plan = time.perf_counter() - t0
    violations = cat.violations(plan, limits)
    if violations:
        raise SystemExit(f"{TAG} [ERRORE] il piano viola i vincoli: {violations}")
    log(f"piano costruito in {t_plan:.1f} s ({info['scambi']} scambi, {info['aggiunte']} aggiunte; covariate {estimates.seconds['covariate']:.1f} s, "
        f"modello {estimates.seconds['modello']:.1f} s); vincoli rispettati")

    # --- risultato nel formato di solve_mip
    index = {sl.site_id: i for i, sl in enumerate(pb.slots)}
    bits = np.zeros(len(pb.slots), dtype=int)
    bits[[index[s] for s in plan]] = 1
    bits[np.asarray(pb.fixed_mask, dtype=bool)] = 1
    active = np.where(bits == 1)[0]
    covered = sim.covered_matrix(cat.plan_pairs([pb.slots[i].site_id for i in active]))
    uncov = float(np.sum(pb.demand * (~covered)))
    res = cat.resources([pb.slots[i].site_id for i in active])
    purchase_cost = float(np.sum(pb.capex[active] * (1 - pb.fixed_mask[active])))
    opex_cost = float(np.sum(pb.opex[active]))
    if not np.isclose(purchase_cost + opex_cost, res["total_cost"]):
        raise SystemExit(f"{TAG} [ERRORE] costo del piano diverso tra problema e catalogo")
    best = {"bits": bits, "purchase_cost": purchase_cost, "opex_cost": opex_cost, "total_cost": purchase_cost + opex_cost,
            "doctors_used": float(np.sum(pb.doctors_need[active])), "nurses_used": float(np.sum(pb.nurses_need[active])),
            "covered_matrix": covered, "uncov": uncov, "status": "CMGP_FILTRATO"}
    seconds = time.perf_counter() - t_start
    log(f"copertura {100 * (1 - uncov / pb.demand.sum()):.3f}%, {len(active)} mezzi, costo {best['total_cost']:,.0f} €, "
        f"budget usato {res['budget_used']:,.0f} €; {seconds:.1f} s dentro il modello (caricamento {t_load:.1f} s, piano {t_plan:.1f} s)")

    out_dir = opts.get("out-dir")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "algo_v2_info.json").write_text(json.dumps({
            "metodo": "cmgp_filtro", "planner": cfg.PLANNER_DEFAULT, "modello": str(cfg.CMGP_PLAN_MODEL.name), "variante": cfg.CMGP_PLAN_VARIANT,
            "soglie": cfg.CMGP_PLAN_THRESHOLDS, "hash": hashes, "budget_purchase_equivalente": budget, "limiti": limits.__dict__,
            "secondi_caricamento_modello": t_load, "secondi_piano": t_plan, "secondi_nel_modello": seconds,
            "scambi": info["scambi"], "aggiunte": info["aggiunte"], "site_id": [pb.slots[i].site_id for i in active],
        }, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return best, {"objective": None, "runtime_sec": seconds}
