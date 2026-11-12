# -*- coding: utf-8 -*-
"""
cate/experiments/cmgp_effects.py — Passo 10a: CMGP a 4 compiti (cate/models/cmgp.py) su campioni crescenti del train, valutato
sulla validation. Il test non si legge (cate.checks._path lo esclude).

Campione: righe da tutti i 700 scenari di train, lo stesso numero per scenario (più una nei primi scenari dell'ordine fisso del
passo 8 se N non è multiplo di 700). Dentro ogni scenario l'ordine delle righe è casuale e alterna i bracci, quindi i campioni
sono annidati (1.000 ⊂ 3.000 ⊂ 10.000) e bilanciati sui bracci. Con circa 780 righe per scenario un campione di scenari interi
darebbe 1–13 scenari: troppo pochi per covariate che sono soprattutto di scenario.

Comandi (dalla cartella AmbulanzeASL), uno per processo così la RAM misurata è quella del solo modello:
    python -m cate.experiments.cmgp_effects adatta --righe 1000     # CMGP: addestra, salva, prevede la validation
    python -m cate.experiments.cmgp_effects pari --righe 1000       # RF C e grf sullo stesso campione
    python -m cate.experiments.cmgp_effects costi                   # costo dell'opzione del planner per stato, base e braccio (validation)
    python -m cate.experiments.cmgp_effects valuta                  # tutte le metriche, per ogni N disponibile
    python -m cate.experiments.cmgp_effects prova                   # controllo del codice: gradiente e giro piccolo in una cartella temporanea

Modelli e previsioni in cfg.CMGP_DIR (fuori da git); tabelle e meta in cfg.CMGP_RESULTS_DIR.
"""

import argparse
import ctypes
import functools
import gc
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.checks import KINDS, _metrics, _path, fit_predict, train_order
from cate.dataset import ARMS
from cate.experiments.grf_effects import RF_LEAF, RF_MAX_FEATURES, RF_TREES, contrast_table
from cate.experiments.model_plans import GRF_REF, NAMES, RF_REF, memory_gb
from cate.model_planner import midpoint_predict
from cate.models.causal_forest import absolute_effects, run_r, write_inputs
from cate.models.cmgp import CMGP
from cate.planner import EPS

log = functools.partial(print, flush=True)
ZERO_LEVELS = (0.0, 1.0, 10.0, 50.0)


class Run:
    """Impostazioni del lancio; con `prova` un giro piccolo in una cartella temporanea."""
    models, out, max_iter, grf_trees, grf_group, grf_y_group, rf_trees = cfg.CMGP_DIR, cfg.CMGP_RESULTS_DIR, cfg.CMGP_MAX_ITER, 200, 50, 20, RF_TREES

    @classmethod
    def trial(cls) -> None:
        root = Path(tempfile.gettempdir()) / "cmgp_prova"
        cls.models, cls.out, cls.max_iter, cls.grf_trees, cls.grf_group, cls.grf_y_group, cls.rf_trees = root / "modelli", root / "ris", 30, 50, 50, 10, 10  # grf: con meno alberi qualche riga resta senza previsione fuori campione


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_gb() -> float:
    """Memoria fisica libera del PC, in GB."""
    s = _MemStatus()
    s.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys / 1024 ** 3


# -------------------- Campione --------------------

def sample(n_rows: int) -> pd.DataFrame:
    """Righe del campione annidato: scenario_id, W, W_arm, Y e covariate C."""
    order = train_order()
    data = pd.read_parquet(_path("train"), columns=["scenario_id", "W", "W_arm", "Y"] + NAMES)
    rng = np.random.default_rng(cfg.CMGP_SAMPLE_SEED)
    data["_u"] = rng.random(len(data))
    # ordine dei bracci nello scenario i-esimo: una permutazione casuale ruotata di i, così il primo braccio cambia a turno
    base = rng.permutation(len(ARMS))
    perms = np.array([np.roll(base, i) for i in range(len(order))])                 # perms[i, j] = braccio in posizione j
    ranks = np.argsort(perms, axis=1)                                                # ranks[i, a] = posizione del braccio a
    arm_rank = pd.Series(ranks.ravel(), index=pd.MultiIndex.from_product([order, range(len(ARMS))]))
    within = data.groupby(["scenario_id", "W"])["_u"].rank(method="first").to_numpy() - 1
    key = within * len(ARMS) + arm_rank.loc[list(zip(data["scenario_id"], data["W"]))].to_numpy()
    data["_pos"] = pd.Series(key, index=data.index).groupby(data["scenario_id"]).rank(method="first").to_numpy() - 1
    q, extra = divmod(n_rows, len(order))
    quota = pd.Series([q + (i < extra) for i in range(len(order))], index=order)
    out = data[data["_pos"] < data["scenario_id"].map(quota)].drop(columns=["_u", "_pos"]).reset_index(drop=True)
    del data
    gc.collect()
    if len(out) != n_rows:
        raise RuntimeError(f"Campione di {len(out)} righe invece di {n_rows}")
    return out


def _val_x() -> np.ndarray:
    return pd.read_parquet(_path("val"), columns=NAMES)[NAMES].to_numpy(dtype=np.float32)


def _save_pred(name: str, n_rows: int, mu: np.ndarray) -> None:
    Run.models.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({f"mu_{a}": mu[:, i] for i, a in enumerate(ARMS)}).to_parquet(Run.models / f"val_{name}_n{n_rows}.parquet", index=False)


def _write_meta(name: str, extra: dict) -> None:
    Run.out.mkdir(parents=True, exist_ok=True)
    (Run.out / f"meta_{name}.json").write_text(json.dumps({"creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(),
                                                            "covariate": cfg.GRF_FEATURE_SET, "seme_campione": cfg.CMGP_SAMPLE_SEED, **extra}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


# -------------------- CMGP --------------------

def fit_cmgp(n_rows: int) -> None:
    need = 2 * n_rows ** 2 * 8 / 1024 ** 3
    free = free_gb()
    log(f"[CMGP n{n_rows}] servono circa {need:.2f} GB per le due matrici n×n; liberi {free:.2f} GB")
    if need + cfg.CMGP_RAM_MARGIN_GB > free:
        raise SystemExit(f"[STOP] memoria insufficiente: {need:.2f} + {cfg.CMGP_RAM_MARGIN_GB} GB di margine > {free:.2f} GB liberi")
    data = sample(n_rows)
    x, w, y = data[NAMES].to_numpy(dtype=np.float64), data["W"].to_numpy(), data["Y"].to_numpy()
    n_scen = data["scenario_id"].nunique()
    del data
    gc.collect()
    t0 = time.perf_counter()
    model = CMGP(len(ARMS), max_iter=Run.max_iter, log=log).fit(x, w, y)
    fit_seconds = time.perf_counter() - t0
    mem_fit = memory_gb()
    res = model.res
    log(f"[CMGP n{n_rows}] {fit_seconds:.0f} s, {model.evals} valutazioni, {res.nit} iterazioni, convergenza {res.success} ({res.message}), "
        f"-log p(y) {res.fun:.2f}, memoria {mem_fit}")
    del x, y
    gc.collect()
    Run.models.mkdir(parents=True, exist_ok=True)
    np.savez(Run.models / f"cmgp_n{n_rows}.npz", **model.state())
    t0 = time.perf_counter()
    mu = model.predict(_val_x())
    pred_seconds = time.perf_counter() - t0
    _save_pred("cmgp", n_rows, mu)
    ell = model.ell
    order = np.argsort(ell)
    _write_meta(f"cmgp_n{n_rows}", {
        "righe": n_rows, "scenari": n_scen, "righe_per_braccio": np.bincount(w, minlength=len(ARMS)).tolist(), "secondi_addestramento": fit_seconds,
        "secondi_previsione_val": pred_seconds, "valutazioni": model.evals, "iterazioni": int(res.nit), "convergenza": bool(res.success), "messaggio": str(res.message),
        "neg_log_verosimiglianza": float(res.fun), "jitter_finale": model.final_jitter, "memoria_dopo_addestramento_gb": mem_fit, "memoria_finale_gb": memory_gb(),
        "max_iter": Run.max_iter, "kernel": "B[a,b] · RBF-ARD (ICM, B piena), rumore per braccio, media per braccio sottratta",
        "B_scala_esiti": (model.B * model.scale ** 2).tolist(), "correlazioni_B": (model.B / np.sqrt(np.outer(np.diag(model.B), np.diag(model.B)))).tolist(),
        "rumore_scala_esiti": (model.noise * model.scale ** 2).tolist(), "lunghezze_minime": {NAMES[i]: float(ell[i]) for i in order[:15]},
        "quota_lunghezze_al_limite_alto": float((ell > 0.99 * 1e4).mean()),
    })
    log(f"[CMGP n{n_rows}] previsione su validation in {pred_seconds:.0f} s; correlazioni tra bracci in B:\n{np.round(model.B / np.sqrt(np.outer(np.diag(model.B), np.diag(model.B))), 3)}")


# -------------------- RF C e grf sullo stesso campione --------------------

def fit_peers(n_rows: int) -> None:
    data = sample(n_rows)
    x, w, y = data[NAMES].to_numpy(dtype=np.float32), data["W"].to_numpy(), data["Y"].to_numpy()
    arm_names, clusters = data["W_arm"].to_numpy(), pd.factorize(data["scenario_id"])[0] + 1
    del data
    gc.collect()
    x_val = _val_x()
    t0 = time.perf_counter()
    mu = np.column_stack([fit_predict(x[w == a], y[w == a], x_val, Run.rf_trees, RF_LEAF, RF_MAX_FEATURES)[0] for a in range(len(ARMS))])
    rf_seconds = time.perf_counter() - t0
    _save_pred("rf", n_rows, mu)
    log(f"[RF n{n_rows}] {rf_seconds:.0f} s")
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="grf_") as tmp:
        write_inputs(Path(tmp), x, arm_names, y, clusters, x_val, ARMS)
        del x_val
        gc.collect()
        res = run_r(Path(tmp), ARMS, Run.grf_trees, Run.grf_trees, Run.grf_group, Run.grf_y_group)
    grf_seconds = time.perf_counter() - t0
    _save_pred("grf", n_rows, absolute_effects(res["Y_hat_val"], res["contr_val"]))
    log(f"[grf n{n_rows}] {grf_seconds:.0f} s")
    _write_meta(f"pari_n{n_rows}", {"righe": n_rows, "secondi_rf": rf_seconds, "secondi_grf": grf_seconds, "alberi_rf": Run.rf_trees, "foglia_rf": RF_LEAF,
                                    "max_features_rf": RF_MAX_FEATURES, "alberi_grf_causal_e_y": Run.grf_trees, "gruppi_grf": [Run.grf_group, Run.grf_y_group], "versioni_grf": res["versioni"]})


# -------------------- Valutazione --------------------

def choice_table(method: str, est: np.ndarray, tau: np.ndarray, kinds: np.ndarray) -> list:
    """Scelta del braccio migliore riga per riga: accuratezza top-1 (a pari effetto vero vale ogni braccio migliore) e regret."""
    rows = []
    for k in KINDS:
        m = np.ones(len(tau), dtype=bool) if k == "tutti" else kinds == k
        t, e = tau[m], est[m]
        best, got = t.max(1), t[np.arange(len(t)), e.argmax(1)]
        useful = best > cfg.GRF_TOL
        right = got >= best - cfg.GRF_TOL
        rows.append({"metodo": method, "stati": k, "righe": int(m.sum()), "quota_righe_con_guadagno": float(useful.mean()), "accuratezza_top1": float(right.mean()),
                     "accuratezza_top1_con_guadagno": float(right[useful].mean()), "regret_medio": float((best - got).mean()),
                     "regret_relativo": float((best - got).sum() / best.sum()), "regret_p90_con_guadagno": float(np.percentile((best - got)[useful], 90))})
    return rows


def option_costs() -> None:
    """Costo sul budget dell'opzione che il planner userebbe per mettere ogni braccio in ogni base, in ogni stato della validation.
    Gli stati si ricostruiscono con gli stessi generatori del dataset (cate/dataset.py); effetti e ammissibilità devono coincidere."""
    from cate.coverage import CoverageSimulator
    from cate.dataset import scenario_tools
    from cate.planner import Limits, SlotCatalog, _option, random_partial_state
    scen = sc.load_scenarios()
    scen = scen[scen["split"] == "val"].sort_values("scenario_id")
    base_sim, cat = CoverageSimulator(cfg.DATA_DIR), SlotCatalog(cfg.DATA_DIR)
    t0, parts = time.perf_counter(), []
    for _, s in scen.iterrows():
        sid = s["scenario_id"]
        _, effects, _ = scenario_tools(s, base_sim, cat)
        limits = Limits.from_scenario(s)
        for state_id in range(cfg.CATE_N_STATES):
            kind = "uniforme" if state_id < cfg.CATE_N_STATES // 2 else "guidato"
            st, _, _ = random_partial_state(cat, effects, limits, np.random.default_rng([cfg.CATE_STATE_SEED, int(sid[1:]), state_id]),
                                            None if kind == "uniforme" else cfg.CATE_GUIDED_POWER)
            gains = effects.gains(st.covered)
            table = pd.DataFrame({"scenario_id": sid, "state_id": state_id, "base": cat.bases})
            for arm in ARMS:
                opts = [_option(st, cat, arm, b) for b in cat.bases]
                table[f"costo_{arm}"] = [o[2] if o else np.nan for o in opts]
                table[f"esistente_{arm}"] = [bool(o and o[1]) for o in opts]
                table[f"tau_check_{arm}"] = gains[effects.tidx[arm]]
            parts.append(table)
    costs = pd.concat(parts, ignore_index=True)
    val = pd.read_parquet(_path("val"), columns=["scenario_id", "state_id", "base"] + [f"tau_{a}" for a in ARMS] + [f"adm_{a}" for a in ARMS])
    both = val.merge(costs, on=["scenario_id", "state_id", "base"], how="left", validate="one_to_one")
    tau_diff = max(float(np.abs(both[f"tau_{a}"] - both[f"tau_check_{a}"]).max()) for a in ARMS)
    adm_diff = sum(int((both[f"adm_{a}"].to_numpy() != both[f"costo_{a}"].notna().to_numpy()).sum()) for a in ARMS)
    log(f"[costi] {len(costs)} righe in {time.perf_counter() - t0:.0f} s; differenza massima degli effetti {tau_diff:.2e}, ammissibilità diverse {adm_diff}")
    if tau_diff > 1e-9 or adm_diff:
        raise RuntimeError("Stati ricostruiti diversi da quelli del dataset")
    Run.models.mkdir(parents=True, exist_ok=True)
    costs.drop(columns=[f"tau_check_{a}" for a in ARMS]).to_parquet(Run.models / "costi_val.parquet", index=False)
    for a in ARMS:
        c = costs[f"costo_{a}"]
        log(f"  {a}: ammissibile {c.notna().mean():.3f}, costo zero {(c <= EPS).mean():.3f}, mezzo esistente {costs[f'esistente_{a}'].mean():.3f}, costi {sorted(c.dropna().unique())[:6]}")


def _ratio_score(gain: np.ndarray, cost: np.ndarray, admissible: np.ndarray) -> np.ndarray:
    """Chiave del criterio guadagno/costo del planner: prima le opzioni a costo zero (per guadagno), poi guadagno per M€.
    -inf dove il braccio non è ammissibile o non fa guadagnare."""
    valid = admissible & (gain > EPS)
    free = cost <= EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(free, 1e12 + gain, gain / (cost / 1e6))
    return np.where(valid, score, -np.inf)


def ratio_choice_table(method: str, est: np.ndarray, tau: np.ndarray, kinds: np.ndarray, budget: np.ndarray, cost: np.ndarray, purchase: np.ndarray) -> list:
    """(1) scelta per guadagno / costo d'acquisto fra tutti i bracci, come la scelta per guadagno ma divisa per il costo;
    (2) nello stesso comune, il tipo che il planner sceglierebbe per guadagno/costo fra i bracci ammissibili nello stato, con il
    costo vero dell'opzione (mezzo esistente o acquisto): giusto se il valore vero della scelta è il migliore vero (pari inclusi)."""
    rows = []
    groups = {"tutti": np.ones(len(tau), dtype=bool), **{f"stati {k}": kinds == k for k in KINDS[1:]}, "con limite di budget": budget, "senza limite di budget": ~budget}
    idx = np.arange(len(tau))
    # (1) costo d'acquisto, nessun vincolo
    r_true, r_est = tau / (purchase / 1e6), est / (purchase / 1e6)
    best1, got1 = r_true.max(1), r_true[idx, r_est.argmax(1)]
    useful1 = best1 > EPS
    right1 = got1 >= best1 - 1e-6                 # a pari effetto vero vale ogni braccio migliore
    # (2) planner, stesso comune
    adm = ~np.isnan(cost)
    s_true, s_est = _ratio_score(tau, cost, adm), _ratio_score(est, cost, adm)
    best2 = s_true.max(1)
    has_true, has_est = np.isfinite(best2), np.isfinite(s_est.max(1))
    pick = s_est.argmax(1)
    got2 = np.where(has_est, s_true[idx, pick], -np.inf)
    right2 = np.where(has_true, has_est & (got2 >= best2 - 1e-3), ~has_est)   # 1e12 + guadagno ha risoluzione ~1e-4
    free_zero = has_est & (cost[idx, pick] <= EPS) & (tau[idx, pick] <= cfg.GRF_TOL)   # opzione gratis scelta per una stima positiva su un guadagno vero nullo
    for g, m in groups.items():
        u1, u2 = m & useful1, m & has_true
        rows.append({"metodo": method, "gruppo": g, "righe": int(m.sum()),
                     "accuratezza_costo_acquisto": float(right1[m].mean()), "accuratezza_costo_acquisto_con_guadagno": float(right1[u1].mean()),
                     "regret_relativo_costo_acquisto": float((best1 - got1)[m].sum() / best1[m].sum()),
                     "quota_righe_con_scelta_vera": float(has_true[m].mean()), "tipo_giusto_stesso_comune": float(right2[u2].mean()),
                     "tipo_giusto_stesso_comune_tutte_le_righe": float(right2[m].mean()), "nessuna_scelta_ma_scelta_vera": float((u2 & ~has_est).sum() / u2.sum()),
                     "sceglie_dove_nessuna_vera": float((m & ~has_true & has_est).sum() / max(1, (m & ~has_true).sum())),
                     "errori_da_opzione_gratis_a_effetto_zero": float((u2 & ~right2 & free_zero).sum() / max(1, (u2 & ~right2).sum()))})
    return rows


def zero_table(method: str, est: np.ndarray, tau: np.ndarray) -> list:
    rows = []
    for a, arm in enumerate(ARMS):
        zero = np.abs(tau[:, a]) <= cfg.GRF_TOL
        e = est[zero, a]
        pos = e[e > EPS]
        rows.append({"metodo": method, "braccio": arm, "righe_effetto_zero": int(zero.sum()), **{f"quota_stima_oltre_{x:g}": float((e > max(x, EPS)).mean()) for x in ZERO_LEVELS},
                     "media_stima_a_zero": float(e.mean()), "mediana_tra_positive": float(np.median(pos)) if pos.size else np.nan,
                     "quota_positivi_azzerati": float((est[~zero, a] <= EPS).mean())})
    return rows


def evaluate() -> None:
    from cate.planner import SlotCatalog
    val = pd.read_parquet(_path("val"), columns=list(dict.fromkeys(["scenario_id", "state_id", "base", "state_kind", "has_budget"] + [f"tau_{a}" for a in ARMS] + NAMES)))   # has_budget è anche covariata
    tau = val[[f"tau_{a}" for a in ARMS]].to_numpy()
    kinds, scen, budget = val["state_kind"].to_numpy(), val["scenario_id"].to_numpy(), val["has_budget"].to_numpy() > 0.5
    costs = val[["scenario_id", "state_id", "base"]].merge(pd.read_parquet(Run.models / "costi_val.parquet"), on=["scenario_id", "state_id", "base"], how="left", validate="one_to_one")
    cost = costs[[f"costo_{a}" for a in ARMS]].to_numpy()
    slots = SlotCatalog(cfg.DATA_DIR).slots
    purchase = np.array([slots.loc[(slots["is_existing"] == 0) & (slots["tipo"] == a), "budget_cost"].iloc[0] for a in ARMS])
    log(f"costo d'acquisto sul budget per braccio: {dict(zip(ARMS, purchase))}")
    methods = {"punto_medio": midpoint_predict(val[NAMES])}
    if Run.models == cfg.CMGP_DIR:                                   # riferimenti sul train intero (non nella prova)
        methods["rf_n700"] = pd.read_parquet(RF_REF)[[f"mu_{a}" for a in ARMS]].to_numpy()
        g = pd.read_parquet(GRF_REF / "val_pred.parquet")
        methods["grf_n700"] = absolute_effects(g["Y_hat"].to_numpy(), g[[f"contr_{a}" for a in ARMS[1:]]].to_numpy())
    sizes = sorted({int(p.stem.split("_n")[-1]) for p in Run.models.glob("val_*_n*.parquet")})
    for n in sizes:
        for name in ["cmgp", "rf", "grf"]:
            p = Run.models / f"val_{name}_n{n}.parquet"
            if p.exists():
                methods[f"{name}_n{n}"] = pd.read_parquet(p)[[f"mu_{a}" for a in ARMS]].to_numpy()
    del val
    gc.collect()
    bases = json.loads((GRF_REF / "meta.json").read_text(encoding="utf-8"))["media_Y_per_braccio"]
    metrics, contrasts, choice, zeros, raw, ratio = [], [], [], [], [], []
    for name, mu in methods.items():
        est = np.maximum(mu, 0.0)                                     # guadagni negativi a zero, come per il planner
        for a, arm in enumerate(ARMS):
            metrics += [{"metodo": name, "braccio": arm, **m} for m in _metrics(tau[:, a], est[:, a], bases[arm], kinds, scen)]
            raw.append({"metodo": name, "braccio": arm, "quota_stime_negative": float((mu[:, a] < 0).mean())})
        contrasts.append(contrast_table(name, est, tau, kinds))
        choice += choice_table(name, est, tau, kinds)
        ratio += ratio_choice_table(name, est, tau, kinds, budget, cost, purchase)
        zeros += zero_table(name, est, tau)
    keep = ["metodo", "braccio", "stati", "n_valutazione", "media_tau", "r2", "pehe", "pehe_media", "riduzione_pehe", "errore_effetto_medio", "r2_scenario_min", "r2_scenario_mediana"]
    metrics = pd.DataFrame(metrics)[keep].merge(pd.DataFrame(raw), on=["metodo", "braccio"])
    contrasts, choice, zeros, ratio = pd.concat(contrasts, ignore_index=True), pd.DataFrame(choice), pd.DataFrame(zeros), pd.DataFrame(ratio)
    Run.out.mkdir(parents=True, exist_ok=True)
    for table, file in [(metrics, "metriche"), (contrasts, "contrasti"), (choice, "scelta"), (zeros, "stime_a_effetto_zero"), (ratio, "scelta_guadagno_costo")]:
        table.to_csv(Run.out / f"{file}.csv", index=False)
    _write_meta("valuta", {"metodi": list(methods), "guadagni_negativi": "portati a zero", "soglia_effetto_zero": cfg.GRF_TOL, "riferimento_pehe_media": "media di Y per braccio sul train intero (meta di grf n700)"})
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    order = list(methods)
    t = metrics[metrics["stati"] == "tutti"]
    for v in ["r2", "pehe"]:
        log(f"--- {v} per braccio, tutti gli stati")
        log(t.pivot(index="metodo", columns="braccio", values=v).reindex(order)[ARMS].round(3).to_string())
    c = contrasts[contrasts["stati"] == "tutti"]
    log("--- R² dei contrasti rispetto ad AUTO_MED, tutti gli stati")
    log(c.pivot(index="metodo", columns="contrasto", values="r2").reindex(order).round(3).to_string())
    log("--- scelta del braccio migliore")
    log(choice[choice["stati"] == "tutti"].set_index("metodo").drop(columns="stati").round(4).to_string())
    log("--- scelta per guadagno / costo")
    for g in ["tutti", "stati guidato", "con limite di budget", "senza limite di budget"]:
        log(f"[{g}]")
        log(ratio[ratio["gruppo"] == g].set_index("metodo").drop(columns=["gruppo", "righe"]).round(4).to_string())
    log("--- stime positive dove l'effetto vero è zero")
    log(zeros.pivot(index="metodo", columns="braccio", values="quota_stima_oltre_0").reindex(order)[ARMS].round(3).to_string())


# -------------------- Prova del codice --------------------

def trial() -> None:
    Run.trial()
    shutil.rmtree(Run.models.parent, ignore_errors=True)
    data = sample(150)
    err = CMGP(len(ARMS)).gradient_check(data[NAMES].to_numpy(dtype=np.float64), data["W"].to_numpy(), data["Y"].to_numpy())
    log(f"[prova] errore relativo massimo del gradiente: {err:.2e}")
    if err > 1e-3:
        raise RuntimeError("Gradiente analitico diverso dalle differenze finite")
    first, second = sample(300), sample(700)
    if not pd.merge(first[["scenario_id", "W", "Y"] + NAMES[:3]], second, how="left", indicator=True)["_merge"].eq("both").all():
        raise RuntimeError("Campioni non annidati")
    log(f"[prova] campioni annidati; bracci nel campione da 700: {np.bincount(second['W'], minlength=len(ARMS)).tolist()}, scenari {second['scenario_id'].nunique()}")
    del data, first, second
    fit_cmgp(300)
    fit_peers(300)
    shutil.copy(cfg.CMGP_DIR / "costi_val.parquet", Run.models / "costi_val.parquet")
    evaluate()
    shutil.rmtree(Run.models.parent, ignore_errors=True)
    log("[OK] prova del codice finita: cartella temporanea rimossa")


def main():
    ap = argparse.ArgumentParser(description="CMGP a 4 compiti su campioni del train, valutato sulla validation.")
    ap.add_argument("comando", choices=["adatta", "pari", "costi", "valuta", "prova"])
    ap.add_argument("--righe", type=int)
    args = ap.parse_args()
    if args.comando == "adatta":
        fit_cmgp(args.righe)
    elif args.comando == "pari":
        fit_peers(args.righe)
    elif args.comando == "costi":
        option_costs()
    elif args.comando == "valuta":
        evaluate()
    else:
        trial()


if __name__ == "__main__":
    main()
