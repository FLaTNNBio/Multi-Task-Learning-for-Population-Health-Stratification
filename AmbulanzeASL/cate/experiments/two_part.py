# -*- coding: utf-8 -*-
"""
cate/experiments/two_part.py — Passo 9c: modello in due parti per togliere le stime positive dove il guadagno vero è zero.

Per ogni braccio una foresta impara "guadagno > 0?" dalle righe del train con quel braccio assegnato: l'etichetta viene da Y osservato, gli
effetti veri non si usano in addestramento. Sulle etichette 0/1 una foresta di regressione divide come una di classificazione (la varianza è
proporzionale all'impurità di Gini) e nelle foglie tiene la frazione di positivi: così si riusano il formato compatto e CompactRF senza toccarli.

Stima finale = stima del modello (RF C o grf) se la probabilità supera τ, altrimenti 0. τ si sceglie per modello e braccio con validazione
incrociata per scenario sul solo train: minimo errore quadratico fuori campione contro Y, a parità la soglia più alta. Le foreste della validazione
incrociata hanno meno alberi di quelle finali (cfg.TWO_PART_CV_*): servono solo per la soglia.

Comandi (dalla cartella AmbulanzeASL); con --prova usa pochi scenari e alberi e scrive in una cartella temporanea:
    python -m cate.experiments.two_part incrociata
    python -m cate.experiments.two_part scegli
    python -m cate.experiments.two_part addestra
    python -m cate.experiments.two_part valuta
I piani si costruiscono con cate/experiments/model_plans.py, fonti rf_filtro e grf_filtro.
"""

import argparse
import gc
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cate import config as cfg
from cate import scenarios as sc
from cate.checks import _load_train, _metrics, _path, fit_predict, train_order
from cate.dataset import ARMS
from cate.experiments.grf_effects import RF_LEAF, RF_MAX_FEATURES
from cate.experiments.model_plans import GRF_REF, N_TRAIN, NAMES, RF_REF, memory_gb
from cate.model_planner import midpoint_predict
from cate.models.causal_forest import absolute_effects, run_r, write_inputs
from cate.models.compact_forest import CompactRF, fit_export_rf
from cate.planner import EPS

MODELS = ("rf", "grf")
ZERO_THRESHOLDS = (0.0, 1.0, 10.0, 50.0)    # chiamate pesate, come nella diagnosi del passo 9b


class Run:
    """Impostazioni del lancio: quelle vere o, con --prova, un giro veloce di controllo del codice."""
    clf_dir, out, n_train, folds, clf_trees, rf_trees, grf_trees, grf_group, grf_y_group = cfg.CLF_DIR, cfg.TWO_PART_DIR, N_TRAIN, cfg.TWO_PART_FOLDS, cfg.TWO_PART_CLF_TREES, cfg.TWO_PART_CV_RF_TREES, cfg.TWO_PART_CV_GRF_TREES, 50, 20

    @classmethod
    def trial(cls) -> None:
        root = Path(tempfile.gettempdir()) / "due_parti_prova"
        cls.clf_dir, cls.out, cls.n_train, cls.folds, cls.clf_trees, cls.rf_trees, cls.grf_trees, cls.grf_group, cls.grf_y_group = root / "clf", root / "ris", 20, 2, 10, 6, 10, 10, 10


def _is_positive(y: np.ndarray) -> np.ndarray:
    return (y > cfg.GRF_TOL).astype(np.float64)


def _meta(name: str, extra: dict) -> None:
    Run.out.mkdir(parents=True, exist_ok=True)
    (Run.out / f"meta_{name}.json").write_text(json.dumps({"creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "split_letti": ["train", "val"] if name == "valuta" else ["train"],
                                                           "covariate": cfg.GRF_FEATURE_SET, "scenari_train": Run.n_train, "fold": Run.folds, "alberi_classificatore": Run.clf_trees, "alberi_RF_incrociata": Run.rf_trees, "alberi_grf_incrociata": Run.grf_trees, "ordine_scenari": "train_order (cfg.CURVE_SEED)", **extra}, indent=2, ensure_ascii=False), encoding="utf-8")


# -------------------- Validazione incrociata per scenario --------------------

def cross_fit() -> None:
    order = train_order()[:Run.n_train]
    fold_of = {s: i % Run.folds for i, s in enumerate(order)}          # l'ordine è già casuale e fissato dal seed del passo 8
    Run.clf_dir.mkdir(parents=True, exist_ok=True)
    for k in range(Run.folds):
        path = Run.clf_dir / f"oof_{k}.parquet"
        if path.exists():
            print(f"[fold {k}] già fatto", flush=True)
            continue
        t0 = time.perf_counter()
        data = pd.read_parquet(_path("train"), columns=["scenario_id", "W", "W_arm", "Y"] + NAMES, filters=[("scenario_id", "in", order)])
        held = data["scenario_id"].map(fold_of).to_numpy() == k
        x = data[NAMES].to_numpy(dtype=np.float32)
        w, y, scen, arm_names = data["W"].to_numpy(), data["Y"].to_numpy(), data["scenario_id"].to_numpy(), data["W_arm"].to_numpy()
        del data
        gc.collect()
        n_held = int(held.sum())
        p, mu_rf = np.full(n_held, np.nan), np.full(n_held, np.nan)
        w_held = w[held]
        for a, arm in enumerate(ARMS):
            tr = ~held & (w == a)
            where = np.flatnonzero(w_held == a)
            x_out = x[held][where]
            p[where], _ = fit_predict(x[tr], _is_positive(y[tr]), x_out, Run.clf_trees, RF_LEAF, RF_MAX_FEATURES)
            mu_rf[where], _ = fit_predict(x[tr], y[tr], x_out, Run.rf_trees, RF_LEAF, RF_MAX_FEATURES)
            print(f"[fold {k}] {arm}: foreste in {time.perf_counter() - t0:.0f} s, memoria {memory_gb()}", flush=True)
            del x_out
            gc.collect()
        with tempfile.TemporaryDirectory(prefix="grf_") as tmp:
            clusters = pd.factorize(scen[~held])[0] + 1
            write_inputs(Path(tmp), x[~held], arm_names[~held], y[~held], clusters, x[held], ARMS)
            frame = pd.DataFrame({"scenario_id": scen[held], "fold": k, "W": w_held, "W_arm": arm_names[held], "Y": y[held], "p": p, "mu_rf": mu_rf})
            del x, clusters, scen, arm_names
            gc.collect()
            res = run_r(Path(tmp), ARMS, Run.grf_trees, Run.grf_trees, Run.grf_group, Run.grf_y_group)
        mu = absolute_effects(res["Y_hat_val"], res["contr_val"])
        frame["mu_grf"] = mu[np.arange(n_held), w_held]
        if frame[["p", "mu_rf", "mu_grf"]].isna().any().any():
            raise RuntimeError(f"Previsioni mancanti nel fold {k}")
        frame.to_parquet(path, index=False)
        print(f"[fold {k}] finito in {time.perf_counter() - t0:.0f} s", flush=True)
    _meta("incrociata", {"etichetta": "Y > cfg.GRF_TOL sulle righe del braccio assegnato", "foglia": RF_LEAF, "max_features": RF_MAX_FEATURES})


def choose_thresholds() -> None:
    oof = pd.concat([pd.read_parquet(Run.clf_dir / f"oof_{k}.parquet") for k in range(Run.folds)], ignore_index=True)
    rows, chosen = [], {m: {} for m in MODELS}
    for model in MODELS:
        for arm in ARMS:
            d = oof[oof["W_arm"] == arm]
            y, p, mu = d["Y"].to_numpy(), d["p"].to_numpy(), np.maximum(d[f"mu_{model}"].to_numpy(), 0.0)
            zero = y <= cfg.GRF_TOL
            plain = float(((mu - y) ** 2).mean())
            best_mse, best_tau = np.inf, None
            for tau in cfg.TWO_PART_THRESHOLDS:
                est = np.where(p > tau, mu, 0.0)
                mse = float(((est - y) ** 2).mean())
                rows.append({"modello": model, "braccio": arm, "tau": tau, "mse": mse, "mse_senza_filtro": plain, "quota_positive_su_zeri": float((est[zero] > EPS).mean()), "quota_positivi_azzerati": float((est[~zero] <= EPS).mean()), "righe": len(y)})
                if mse <= best_mse + 1e-12:              # a parità la soglia più alta: i valori sono in ordine crescente
                    best_mse, best_tau = min(mse, best_mse), tau
            chosen[model][arm] = best_tau
    table = pd.DataFrame(rows)
    Run.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(Run.out / "curva_soglie.csv", index=False)
    (Run.out / "soglie.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    _meta("soglie", {"criterio": "minimo errore quadratico fuori campione contro Y, guadagni negativi a zero; a parità la soglia più alta", "griglia": cfg.TWO_PART_THRESHOLDS})
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    best = table.merge(pd.DataFrame([{"modello": m, "braccio": a, "tau": t} for m, d in chosen.items() for a, t in d.items()]), on=["modello", "braccio", "tau"])
    print(best.round(4).to_string(index=False))


# -------------------- Classificatore finale --------------------

def fit_final() -> None:
    ids = train_order()[:Run.n_train]
    Run.clf_dir.mkdir(parents=True, exist_ok=True)
    for w, arm in enumerate(ARMS):
        t0 = time.perf_counter()
        x, y = _load_train(NAMES, ids, w)
        fit_export_rf(x, _is_positive(y), Run.clf_dir / f"rf_{arm}.npz", Run.clf_trees, RF_LEAF, RF_MAX_FEATURES)
        print(f"[{datetime.now():%H:%M}] {arm}: {time.perf_counter() - t0:.0f} s, quota positivi {_is_positive(y).mean():.3f}", flush=True)
        del x, y
        gc.collect()
    _meta("classificatore", {"etichetta": "Y > cfg.GRF_TOL sulle righe del braccio assegnato", "foglia": RF_LEAF, "max_features": RF_MAX_FEATURES, "seed": cfg.PILOT_RF_SEED})


# -------------------- Valutazione su validation --------------------

def evaluate() -> None:
    columns = ["scenario_id", "state_kind"] + [f"tau_{a}" for a in ARMS] + NAMES
    val = pd.read_parquet(_path("val"), columns=columns)
    tau = val[[f"tau_{a}" for a in ARMS]].to_numpy()
    kinds, scen = val["state_kind"].to_numpy(), val["scenario_id"].to_numpy()
    t0 = time.perf_counter()
    clf = CompactRF(Run.clf_dir, ARMS)
    print(f"classificatore caricato, nodi {len(clf.var):,}, memoria {memory_gb()}", flush=True)
    p = clf.effects(val[NAMES].to_numpy(dtype=np.float32))
    print(f"probabilità su {len(val)} righe in {time.perf_counter() - t0:.0f} s", flush=True)
    del clf
    gc.collect()
    pd.DataFrame({f"p_{a}": p[:, i] for i, a in enumerate(ARMS)}).to_parquet(Run.clf_dir / "val_p.parquet", index=False)

    rf = pd.read_parquet(RF_REF)
    if not (rf["scenario_id"].to_numpy() == scen).all():
        raise RuntimeError("Righe della RF non allineate alla validation")
    grf = pd.read_parquet(GRF_REF / "val_pred.parquet")
    thresholds = json.loads((Run.out / "soglie.json").read_text(encoding="utf-8"))
    limit = {m: np.array([thresholds[m][a] for a in ARMS]) for m in MODELS}
    mu_rf = np.maximum(rf[[f"mu_{a}" for a in ARMS]].to_numpy(), 0.0)
    mu_grf = np.maximum(absolute_effects(grf["Y_hat"].to_numpy(), grf[[f"contr_{a}" for a in ARMS[1:]]].to_numpy()), 0.0)
    methods = {"punto_medio": np.maximum(midpoint_predict(val[NAMES]), 0.0), "rf": mu_rf, "rf_filtro": np.where(p > limit["rf"], mu_rf, 0.0), "grf": mu_grf, "grf_filtro": np.where(p > limit["grf"], mu_grf, 0.0)}
    bases = json.loads((GRF_REF / "meta.json").read_text(encoding="utf-8"))["media_Y_per_braccio"]

    metrics, zeros, classifier = [], [], []
    for name, e in methods.items():
        for a, arm in enumerate(ARMS):
            metrics += [{"metodo": name, "braccio": arm, **m} for m in _metrics(tau[:, a], e[:, a], bases[arm], kinds, scen)]
            for group, mask in {"tutte": np.ones(len(val), dtype=bool), **{f"stati {k}": kinds == k for k in np.unique(kinds)}}.items():
                zero = mask & (np.abs(tau[:, a]) <= cfg.GRF_TOL)
                positive = mask & ~(np.abs(tau[:, a]) <= cfg.GRF_TOL)
                est = e[zero, a]
                pos = est[est > EPS]
                killed = positive & (e[:, a] <= EPS)
                zeros.append({"metodo": name, "braccio": arm, "gruppo": group, "righe_effetto_zero": int(zero.sum()), "quota_effetto_zero": zero.sum() / mask.sum(), **{f"quota_stima_oltre_{x:g}": float((est > max(x, EPS)).mean()) for x in ZERO_THRESHOLDS},
                              "media_stima_a_zero": float(est.mean()), "media_tra_positive": float(pos.mean()) if pos.size else np.nan, "mediana_tra_positive": float(np.median(pos)) if pos.size else np.nan, "p90_tra_positive": float(np.percentile(pos, 90)) if pos.size else np.nan,
                              "quota_positivi_azzerati": float(killed.sum() / positive.sum()), "quota_effetto_vero_perso": float(tau[killed, a].sum() / tau[positive, a].sum()), "effetto_medio_azzerati": float(tau[killed, a].mean()) if killed.any() else np.nan})
    for a, arm in enumerate(ARMS):
        truth = tau[:, a] > cfg.GRF_TOL
        classifier.append({"braccio": arm, "quota_positivi": float(truth.mean()), "auc": roc_auc_score(truth, p[:, a]), "tau_rf": float(limit["rf"][a]), "tau_grf": float(limit["grf"][a]), **{f"precisione_{m}": float(truth[p[:, a] > limit[m][a]].mean()) for m in MODELS}, **{f"richiamo_{m}": float((p[:, a] > limit[m][a])[truth].mean()) for m in MODELS}})
    keep = ["metodo", "braccio", "stati", "n_valutazione", "media_tau", "r2", "pehe", "pehe_media", "riduzione_pehe", "errore_effetto_medio", "r2_scenario_min", "r2_scenario_mediana"]
    metrics, zeros, classifier = pd.DataFrame(metrics)[keep], pd.DataFrame(zeros), pd.DataFrame(classifier)
    metrics.to_csv(Run.out / "metriche.csv", index=False)
    zeros.to_csv(Run.out / "stime_a_effetto_zero.csv", index=False)
    classifier.to_csv(Run.out / "classificatore.csv", index=False)
    _meta("valuta", {"righe_val": len(val), "soglie": thresholds, "guadagni_negativi": "portati a zero", "soglia_effetto_zero": cfg.GRF_TOL})
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 300)
    print(classifier.round(4).to_string(index=False))
    print(metrics[metrics["stati"] == "tutti"].pivot_table(index="braccio", columns="metodo", values=["r2", "pehe"], sort=False).round(3).to_string())
    print(zeros[zeros["gruppo"] == "tutte"].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Modello in due parti: classificatore e soglia sul train, valutazione su validation.")
    ap.add_argument("comando", choices=["incrociata", "scegli", "addestra", "valuta", "tutto"])
    ap.add_argument("--prova", action="store_true", help="Pochi scenari e alberi, in una cartella temporanea")
    args = ap.parse_args()
    if args.prova:
        Run.trial()
        shutil.rmtree(Run.clf_dir.parent, ignore_errors=True)
    steps = {"incrociata": [cross_fit], "scegli": [choose_thresholds], "addestra": [fit_final], "valuta": [evaluate], "tutto": [cross_fit, choose_thresholds, fit_final, evaluate]}
    for step in steps[args.comando]:
        step()
        gc.collect()
    if args.prova:
        shutil.rmtree(Run.clf_dir.parent, ignore_errors=True)
        print("[OK] prova del codice finita: cartella temporanea rimossa", flush=True)


if __name__ == "__main__":
    main()
