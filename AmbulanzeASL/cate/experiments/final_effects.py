# -*- coding: utf-8 -*-
"""
cate/experiments/final_effects.py — Confronto finale (passo 11), parte sugli effetti: previsioni dei modelli congelati e metriche
su uno split, con le stesse funzioni della validation (cate/experiments/cmgp_effects.py). Vedi cate/PROTOCOLLO_TEST.md.

Il test si legge solo con --split test --via-test. Nessun modello si riaddestra: RF e grf nella forma compatta salvata (quella
usata dal planner), classificatore del 9c, GP sparso del 10b letto con SparseFixed.load (stessa aritmetica del 10b).

Comandi (dalla cartella AmbulanzeASL):
    python -m cate.experiments.final_effects hash [--controlla]       # hash SHA-256 dei modelli e delle soglie congelati
    python -m cate.experiments.final_effects riferimento-val          # una volta, prima del test: metriche della validation
                                                                      # con le previsioni compatte, calcolate dal codice storico
    python -m cate.experiments.final_effects prevedi --split val      # (test: --split test --via-test)
    python -m cate.experiments.final_effects costi --split val
    python -m cate.experiments.final_effects valuta --split val
    python -m cate.experiments.final_effects verifica-val             # valuta --split val deve ridare il riferimento identico

Previsioni in cfg.FINAL_PRED_DIR/<split>/ (fuori da git); metriche in cfg.TEST_DIR/effetti/ per il test e in
cfg.PRETEST_DIR/effetti_val/ per la validation; riferimento in cfg.PRETEST_DIR/riferimento_effetti_val/.
"""

import argparse
import functools
import gc
import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.checks import _metrics, _path
from cate.dataset import ARMS
from cate.experiments.grf_effects import contrast_table
from cate.experiments.model_plans import GRF_REF, NAMES, memory_gb

log = functools.partial(print, flush=True)
METHODS = ["punto_medio", "rf_filtro", "grf_filtro", "cmgp_filtro"]            # metodi del protocollo, sezione 3.1
REF_NAMES = {"punto_medio": "punto_medio", "rf_filtro": "rf_n700_filtro", "grf_filtro": "grf_n700_filtro",
             "cmgp_filtro": "cmgp_sparso_fitc_m4000_n3000_filtro"}           # nomi degli stessi metodi nel codice storico
TABLES = ["metriche", "contrasti", "scelta", "stime_a_effetto_zero", "scelta_guadagno_costo"]


def _check_split(split: str, via_test: bool) -> None:
    if split == "test" and not via_test:
        raise SystemExit("Il test si legge solo con --via-test, al via del protocollo (cate/PROTOCOLLO_TEST.md)")
    if split not in ("val", "test"):
        raise SystemExit(f"Split {split} non previsto")


def _pred_dir(split: str) -> Path:
    return cfg.FINAL_PRED_DIR / split


def _out_dir(split: str) -> Path:
    return cfg.TEST_DIR / "effetti" if split == "test" else cfg.PRETEST_DIR / "effetti_val"


def _meta(folder: Path, name: str, extra: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"meta_{name}.json").write_text(json.dumps({"creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(),
                                                          "covariate": cfg.GRF_FEATURE_SET, **extra}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


# -------------------- Hash dei modelli congelati --------------------

def _hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_hashes() -> dict:
    """Hash di ogni file di modello; nelle cartelle si escludono le previsioni salvate (val_*, oof_*), che non sono il modello."""
    out = {}
    for key, path in cfg.FINAL_MODEL_FILES.items():
        files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith(("val_", "oof_")))
        for p in files:
            out[f"{key}/{p.name}"] = _hash_file(p)
    return out


def hashes(check: bool) -> None:
    target = cfg.TEST_DIR / "modelli_hash.json"
    now = model_hashes()
    if not check:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "file": now},
                                     indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[hash] {len(now)} file scritti in {target}")
        return
    saved = json.loads(target.read_text(encoding="utf-8"))["file"]
    diff = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
    if diff:
        raise SystemExit(f"[STOP] modelli diversi da quelli congelati: {diff}")
    log(f"[OK] {len(now)} file di modello identici a quelli congelati")


# -------------------- Previsioni --------------------

def predict(split: str, via_test: bool = False, folder: Path = None) -> None:
    """Previsioni dei modelli congelati sulle righe dello split, nello stesso ordine del parquet."""
    from cate.models.cmgp import SparseFixed
    from cate.models.compact_forest import CompactGrf, CompactRF
    _check_split(split, via_test)
    folder = folder or _pred_dir(split)
    folder.mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet(_path(split, via_test), columns=NAMES)[NAMES].to_numpy(dtype=np.float32)
    seconds = {}
    t0 = time.perf_counter()
    p = CompactRF(cfg.CLF_DIR, ARMS).effects(x)
    pd.DataFrame({f"p_{a}": p[:, i] for i, a in enumerate(ARMS)}).to_parquet(folder / "clf_p.parquet", index=False)
    seconds["classificatore"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mu = SparseFixed.load(cfg.CMGP_PLAN_MODEL).predict(x)[cfg.CMGP_PLAN_VARIANT]
    pd.DataFrame({f"mu_{a}": mu[:, i] for i, a in enumerate(ARMS)}).to_parquet(folder / "cmgp_mu.parquet", index=False)
    seconds["cmgp"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    grf = CompactGrf(cfg.MODELS_DIR / "grf_n700")
    y_hat, contr = grf.y_hat(x), grf.contrasts(x)
    pd.DataFrame({"Y_hat": y_hat, **{f"contr_{a}": contr[:, i] for i, a in enumerate(ARMS[1:])}}).to_parquet(folder / "grf_pred.parquet", index=False)
    del grf
    gc.collect()
    seconds["grf"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mu = CompactRF(cfg.MODELS_DIR / "rf_C_n700", ARMS).effects(x)
    pd.DataFrame({f"mu_{a}": mu[:, i] for i, a in enumerate(ARMS)}).to_parquet(folder / "rf_mu.parquet", index=False)
    seconds["rf"] = time.perf_counter() - t0
    _meta(folder, "prevedi", {"split": split, "righe": len(x), "secondi": seconds, "memoria_gb": memory_gb(), "hash_modelli": model_hashes(),
                              "cmgp": f"{cfg.CMGP_PLAN_MODEL.name}, variante {cfg.CMGP_PLAN_VARIANT}, SparseFixed.load"})
    log(f"[prevedi {split}] {len(x)} righe; secondi {({k: round(v) for k, v in seconds.items()})}; memoria {memory_gb()}")


# -------------------- Costi delle opzioni --------------------

def costs(split: str, via_test: bool = False) -> None:
    from cate.experiments.cmgp_effects import option_costs
    _check_split(split, via_test)
    t0 = time.perf_counter()
    option_costs(split, _pred_dir(split) / f"costi_{split}.parquet", via_test)
    log(f"[costi {split}] {time.perf_counter() - t0:.0f} s")


# -------------------- Metriche --------------------

def evaluate(split: str, via_test: bool = False) -> None:
    """Le stesse metriche di cmgp_effects.evaluate, per i quattro metodi del protocollo."""
    from cate.experiments.cmgp_effects import choice_table, ratio_choice_table, zero_table
    from cate.model_planner import midpoint_predict
    from cate.models.causal_forest import absolute_effects
    from cate.planner import SlotCatalog
    _check_split(split, via_test)
    preds = _pred_dir(split)
    data = pd.read_parquet(_path(split, via_test), columns=list(dict.fromkeys(["scenario_id", "state_id", "base", "state_kind", "has_budget"] + [f"tau_{a}" for a in ARMS] + NAMES)))
    tau = data[[f"tau_{a}" for a in ARMS]].to_numpy()
    kinds, scen, budget = data["state_kind"].to_numpy(), data["scenario_id"].to_numpy(), data["has_budget"].to_numpy() > 0.5
    cost_table = data[["scenario_id", "state_id", "base"]].merge(pd.read_parquet(preds / f"costi_{split}.parquet"), on=["scenario_id", "state_id", "base"], how="left", validate="one_to_one")
    cost = cost_table[[f"costo_{a}" for a in ARMS]].to_numpy()
    slots = SlotCatalog(cfg.DATA_DIR).slots
    purchase = np.array([slots.loc[(slots["is_existing"] == 0) & (slots["tipo"] == a), "budget_cost"].iloc[0] for a in ARMS])
    clf_p = pd.read_parquet(preds / "clf_p.parquet")[[f"p_{a}" for a in ARMS]].to_numpy()
    thresholds = json.loads((cfg.TWO_PART_DIR / "soglie.json").read_text(encoding="utf-8"))
    keep_where = {m: clf_p > np.array([thresholds[m][a] for a in ARMS]) for m in ("rf", "grf")}
    g = pd.read_parquet(preds / "grf_pred.parquet")
    raw = {"punto_medio": midpoint_predict(data[NAMES]), "rf": pd.read_parquet(preds / "rf_mu.parquet")[[f"mu_{a}" for a in ARMS]].to_numpy(),
           "grf": absolute_effects(g["Y_hat"].to_numpy(), g[[f"contr_{a}" for a in ARMS[1:]]].to_numpy()),
           "cmgp": pd.read_parquet(preds / "cmgp_mu.parquet")[[f"mu_{a}" for a in ARMS]].to_numpy()}
    methods = {"punto_medio": raw["punto_medio"],
               "rf_filtro": np.where(keep_where["rf"], np.maximum(raw["rf"], 0.0), 0.0),
               "grf_filtro": np.where(keep_where["grf"], np.maximum(raw["grf"], 0.0), 0.0),
               "cmgp_filtro": np.where(keep_where[cfg.CMGP_PLAN_THRESHOLDS], np.maximum(raw["cmgp"], 0.0), 0.0)}
    del data, raw
    gc.collect()
    bases = json.loads((GRF_REF / "meta.json").read_text(encoding="utf-8"))["media_Y_per_braccio"]
    metrics, contrasts, choice, zeros, negative, ratio = [], [], [], [], [], []
    for name, mu in methods.items():
        est = np.maximum(mu, 0.0)
        for a, arm in enumerate(ARMS):
            metrics += [{"metodo": name, "braccio": arm, **m} for m in _metrics(tau[:, a], est[:, a], bases[arm], kinds, scen)]
            negative.append({"metodo": name, "braccio": arm, "quota_stime_negative": float((mu[:, a] < 0).mean())})
        contrasts.append(contrast_table(name, est, tau, kinds))
        choice += choice_table(name, est, tau, kinds)
        ratio += ratio_choice_table(name, est, tau, kinds, budget, cost, purchase)
        zeros += zero_table(name, est, tau)
    keep = ["metodo", "braccio", "stati", "n_valutazione", "media_tau", "r2", "pehe", "pehe_media", "riduzione_pehe", "errore_effetto_medio", "r2_scenario_min", "r2_scenario_mediana"]
    out = _out_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"metriche": pd.DataFrame(metrics)[keep].merge(pd.DataFrame(negative), on=["metodo", "braccio"]), "contrasti": pd.concat(contrasts, ignore_index=True),
              "scelta": pd.DataFrame(choice), "stime_a_effetto_zero": pd.DataFrame(zeros), "scelta_guadagno_costo": pd.DataFrame(ratio)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    _meta(out, "valuta", {"split": split, "metodi": METHODS, "previsioni": str(preds), "soglie": thresholds, "soglie_cmgp": cfg.CMGP_PLAN_THRESHOLDS,
                          "guadagni_negativi": "portati a zero", "soglia_effetto_zero": cfg.GRF_TOL, "riferimento_pehe_media": "media di Y per braccio sul train intero (meta di grf n700)"})
    pd.set_option("display.width", 250, "display.max_columns", 40)
    t = tables["metriche"][tables["metriche"]["stati"] == "tutti"]
    for v in ["r2", "pehe"]:
        log(f"--- {v} per braccio, tutti gli stati")
        log(t.pivot(index="metodo", columns="braccio", values=v).reindex(METHODS)[ARMS].round(3).to_string())
    log(f"[valuta {split}] tabelle in {out}")


# -------------------- Riferimento sulla validation e verifica --------------------

def reference_val() -> None:
    """Metriche della validation con le previsioni compatte, calcolate dal codice storico (cmgp_effects.evaluate) senza modificarlo:
    gli si passano, al posto delle previsioni salvate dall'addestramento, quelle dei modelli congelati. Scrive anche gli scostamenti
    dalle metriche storiche (cate/results/cmgp)."""
    from cate.experiments import cmgp_effects as ce
    work = cfg.FINAL_PRED_DIR / "riferimento_val"
    shutil.rmtree(work, ignore_errors=True)
    predict("val", folder=work / "previsioni")
    p = work / "previsioni"
    (work / "modelli").mkdir(parents=True)
    (work / "grf").mkdir()
    (work / "clf").mkdir()
    shutil.copy(p / "rf_mu.parquet", work / "rf_val.parquet")
    shutil.copy(p / "grf_pred.parquet", work / "grf" / "val_pred.parquet")
    shutil.copy(GRF_REF / "meta.json", work / "grf" / "meta.json")
    shutil.copy(p / "clf_p.parquet", work / "clf" / "val_p.parquet")
    shutil.copy(p / "cmgp_mu.parquet", work / "modelli" / "val_cmgp_sparso_fitc_m4000_n3000.parquet")
    shutil.copy(cfg.CMGP_DIR / "costi_val.parquet", work / "modelli" / "costi_val.parquet")
    out = cfg.PRETEST_DIR / "riferimento_effetti_val"
    # solo in questo processo: il codice storico legge questi percorsi
    ce.RF_REF, ce.GRF_REF = work / "rf_val.parquet", work / "grf"
    cfg.CLF_DIR, cfg.CMGP_DIR = work / "clf", work / "modelli"
    ce.Run.models, ce.Run.out = work / "modelli", out
    ce.evaluate()
    rows = []
    for table in TABLES:
        new, old = pd.read_csv(out / f"{table}.csv"), pd.read_csv(cfg.CMGP_RESULTS_DIR / f"{table}.csv")
        keys = [c for c in ["metodo", "braccio", "contrasto", "stati", "gruppo"] if c in new.columns]
        both = new.merge(old, on=keys, suffixes=("", "_storico"))
        for c in [c for c in new.columns if c not in keys and pd.api.types.is_numeric_dtype(new[c])]:
            for m, d in both.groupby("metodo"):
                diff = (d[c] - d[f"{c}_storico"]).abs()
                rows.append({"tabella": table, "metodo": m, "colonna": c, "righe": len(d), "scarto_max": float(diff.max()),
                             "righe_diverse": int((d[c].to_numpy() != d[f"{c}_storico"].to_numpy()).sum() - (d[c].isna() & d[f"{c}_storico"].isna()).sum())})
    dev = pd.DataFrame(rows)
    dev.to_csv(out / "scostamenti_dallo_storico.csv", index=False)
    _meta(out, "riferimento", {"split": "val", "codice": "cmgp_effects.evaluate (storico) con le previsioni dei modelli congelati",
                               "previsioni": str(p), "hash_modelli": model_hashes()})
    s = dev.groupby(["metodo"]).agg(scarto_max=("scarto_max", "max"), righe_diverse=("righe_diverse", "sum")).reset_index()
    log("--- scostamenti dalle metriche storiche (tutte le tabelle e colonne)")
    log(s.to_string(index=False))


def verify_val() -> None:
    """La pipeline per il test, lanciata sulla validation, deve ridare il riferimento in modo identico (stessi valori)."""
    ref_dir, new_dir = cfg.PRETEST_DIR / "riferimento_effetti_val", _out_dir("val")
    problems = []
    for table in TABLES:
        ref = pd.read_csv(ref_dir / f"{table}.csv")
        ref = ref[ref["metodo"].isin(REF_NAMES.values())].copy()
        ref["metodo"] = ref["metodo"].map({v: k for k, v in REF_NAMES.items()})
        new = pd.read_csv(new_dir / f"{table}.csv")
        keys = [c for c in ["metodo", "braccio", "contrasto", "stati", "gruppo"] if c in new.columns]
        ref, new = ref.sort_values(keys).reset_index(drop=True), new.sort_values(keys).reset_index(drop=True)
        if list(ref.columns) != list(new.columns) or len(ref) != len(new) or not ref[keys].equals(new[keys]):
            problems.append(f"{table}: righe o colonne diverse")
            continue
        for c in new.columns:
            if not ref[c].equals(new[c]):
                problems.append(f"{table}.{c}: {int((ref[c] != new[c]).sum())} valori diversi")
        log(f"[{table}] {len(new)} righe, {len(new.columns)} colonne confrontate")
    if problems:
        raise SystemExit("[DIVERSO] " + "; ".join(problems))
    log("[OK] metriche sugli effetti identiche al riferimento")


def main():
    ap = argparse.ArgumentParser(description="Confronto finale, parte sugli effetti (cate/PROTOCOLLO_TEST.md).")
    ap.add_argument("comando", choices=["hash", "riferimento-val", "prevedi", "costi", "valuta", "verifica-val"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--via-test", action="store_true", help="Necessario per leggere il test (solo al via del protocollo)")
    ap.add_argument("--controlla", action="store_true", help="Con hash: controlla invece di scrivere")
    args = ap.parse_args()
    if args.comando == "hash":
        hashes(args.controlla)
    elif args.comando == "riferimento-val":
        reference_val()
    elif args.comando == "prevedi":
        predict(args.split, args.via_test)
    elif args.comando == "costi":
        costs(args.split, args.via_test)
    elif args.comando == "valuta":
        evaluate(args.split, args.via_test)
    else:
        verify_val()


if __name__ == "__main__":
    main()
