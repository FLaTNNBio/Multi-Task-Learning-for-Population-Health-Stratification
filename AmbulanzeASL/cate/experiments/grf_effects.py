# -*- coding: utf-8 -*-
"""
cate/experiments/grf_effects.py — Passo 9a: grf solo come stima degli effetti, valutato sulla validation. Il test non si legge.

Con N scenari di train (i primi N dell'ordine fisso del passo 8, gli stessi della curva della random forest):

  grf     addestra e scrive in cate/results/grf/n<N>_a<alberi causal>_y<alberi Y_hat>[_gruppi]/:
            val_pred.parquet  previsioni sulla validation
            controlli.csv     coerenza della ricostruzione dei guadagni assoluti
            ate.csv, fasi.csv, meta.json
          e poi valuta come sotto
  rf      riaddestra la random forest C del passo 8 con gli stessi seed e parametri, controlla che le metriche coincidano con
          quelle del passo 8 e salva le previsioni in cate/results/grf/rf_C_n<N>_val.parquet: al passo 8 non erano state salvate
  valuta  rilegge le previsioni e scrive nella cartella di grf:
            metriche.csv      R² e PEHE per braccio e gruppo di stati: grf grezzo e con i guadagni negativi portati a zero,
                              random forest C alla stessa N, regola del punto medio
            contrasti.csv     gli stessi indici sui contrasti rispetto al braccio di riferimento, per grf e random forest
            ordine.csv        quanto spesso la stima rispetta l'ordine vero dei bracci, per grf e random forest

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.grf_effects grf --scenari 700 --alberi 200 --alberi-y 200 --gruppo 50 --gruppo-y 20
    python -m cate.experiments.grf_effects rf --scenari 700
    python -m cate.experiments.grf_effects valuta --cartella n700_a200_y200_gruppi
"""

import argparse
import gc
import json
import tempfile
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg
from cate import scenarios as sc
from cate.checks import KINDS, _load_train, _metrics, _path, fit_predict as rf_fit_predict, train_order
from cate.dataset import ARMS
from cate.experiments.pilot_cate import _pehe, _r2
from cate.features import FEATURE_SETS
from cate.models.causal_forest import absolute_effects, run_r, write_inputs

TRUE_ORDER = ["AUTO_MED", "AMB_ALS", "CMR", "AMB_ILS"]   # dal più veloce al più lento, a parità di base
RF_TREES, RF_LEAF, RF_MAX_FEATURES = cfg.PILOT_RF_TREES, 1, 1.0   # come la curva del passo 8
RF_CHECK_TOL = 1e-6


def _rf_path(n_scenarios: int) -> Path:
    return cfg.GRF_DIR / f"rf_C_n{n_scenarios}_val.parquet"


def _val_truth() -> pd.DataFrame:
    return pd.read_parquet(_path("val"), columns=["scenario_id", "state_kind", "W_arm", "Y"] + [f"tau_{a}" for a in ARMS])


# -------------------- Indici --------------------

def order_table(method: str, pred: np.ndarray, true: np.ndarray, kinds: np.ndarray) -> pd.DataFrame:
    """Per ogni coppia a ≥ b dell'ordine vero: quota vera e quota stimata, separando le righe con effetti diversi da quelle pari."""
    rows = []
    pos = {a: ARMS.index(a) for a in ARMS}
    chain = [(pos[a], pos[b]) for a, b in zip(TRUE_ORDER, TRUE_ORDER[1:])]
    for k in KINDS:
        m = np.ones(len(true), dtype=bool) if k == "tutti" else kinds == k
        p, t = pred[m], true[m]
        for a, b in combinations(TRUE_ORDER, 2):
            dp, dt = p[:, pos[a]] - p[:, pos[b]], t[:, pos[a]] - t[:, pos[b]]
            different = dt > cfg.GRF_TOL
            tied = np.abs(dt) <= cfg.GRF_TOL
            rows.append({"metodo": method, "stati": k, "coppia": f"{a} >= {b}", "righe": int(m.sum()), "vero_rispettato": (dt >= -cfg.GRF_TOL).mean(), "stima_rispettata": (dp >= 0).mean(),
                         "quota_righe_diverse": different.mean(), "stima_giusta_se_diversi": (dp[different] > 0).mean() if different.any() else np.nan,
                         "stima_rispettata_se_pari": (dp[tied] >= 0).mean() if tied.any() else np.nan,
                         "scarto_medio_se_violata": -dp[dp < 0].mean() if (dp < 0).any() else 0.0})
        rows.append({"metodo": method, "stati": k, "coppia": "catena completa", "righe": int(m.sum()),
                     "vero_rispettato": np.all([t[:, i] >= t[:, j] - cfg.GRF_TOL for i, j in chain], axis=0).mean(),
                     "stima_rispettata": np.all([p[:, i] >= p[:, j] for i, j in chain], axis=0).mean()})
    return pd.DataFrame(rows)


def contrast_table(method: str, pred: np.ndarray, true: np.ndarray, kinds: np.ndarray) -> pd.DataFrame:
    """Indici sui contrasti rispetto al braccio di riferimento. Qui il riferimento del PEHE è il contrasto medio vero (pehe_costante)."""
    rows = []
    for j, a in enumerate(ARMS[1:], start=1):
        t, p = true[:, j] - true[:, 0], pred[:, j] - pred[:, 0]
        for k in KINDS:
            m = np.ones(len(t), dtype=bool) if k == "tutti" else kinds == k
            rows.append({"metodo": method, "contrasto": f"{a} - {ARMS[0]}", "stati": k, "media_vera": t[m].mean(), "dev_std_vera": t[m].std(), "r2": _r2(t[m], p[m]),
                         "pehe": _pehe(t[m], p[m]), "pehe_costante": t[m].std(), "errore_medio": p[m].mean() - t[m].mean()})
    return pd.DataFrame(rows)


def checks_table(res: dict, w_train: np.ndarray, y_train: np.ndarray, val: pd.DataFrame, mu_val: np.ndarray, tau: np.ndarray) -> pd.DataFrame:
    """Controlli della ricostruzione: algebra, medie per braccio contro gli esiti osservati, Y_hat contro la media vera."""
    rows = []
    mu_oob = absolute_effects(res["Y_hat_oob"], res["contr_oob"])
    rows.append({"controllo": "max |media dei bracci - Y_hat|, validation", "valore": np.abs(mu_val.mean(axis=1) - res["Y_hat_val"]).max()})
    rows.append({"controllo": "max |mu_k - mu_rif - contrasto|, validation", "valore": np.abs(mu_val[:, 1:] - mu_val[:, [0]] - res["contr_val"]).max()})
    rows.append({"controllo": "righe OOB senza previsione", "valore": int(np.isnan(mu_oob).any(axis=1).sum())})
    rows.append({"controllo": "R² di Y_hat contro la media vera dei bracci, validation", "valore": _r2(tau.mean(axis=1), res["Y_hat_val"])})
    rows.append({"controllo": "scarto medio di Y_hat dalla media vera, validation", "valore": (res["Y_hat_val"] - tau.mean(axis=1)).mean()})
    w_val, y_val = val["W_arm"].to_numpy(), val["Y"].to_numpy()
    for i, a in enumerate(ARMS):
        negative = mu_val[:, i] < 0
        rows.append({"controllo": f"media mu OOB - media Y osservata, train, {a}", "valore": np.nanmean(mu_oob[w_train == a, i]) - y_train[w_train == a].mean()})
        rows.append({"controllo": f"media mu - media Y osservata, validation, {a}", "valore": mu_val[w_val == a, i].mean() - y_val[w_val == a].mean()})
        rows.append({"controllo": f"quota mu < 0, validation, {a}", "valore": negative.mean()})
        rows.append({"controllo": f"media di mu dove mu < 0, validation, {a}", "valore": mu_val[negative, i].mean() if negative.any() else 0.0})
    observed = mu_val[np.arange(len(mu_val)), [ARMS.index(a) for a in w_val]]
    rows.append({"controllo": "pendenza di Y osservata su mu del braccio assegnato, validation", "valore": np.polyfit(observed, y_val, 1)[0]})
    return pd.DataFrame(rows)


# -------------------- Valutazione --------------------

def evaluate(out: Path) -> None:
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    n_scenarios, bases = meta["n_scenari_train"], meta["media_Y_per_braccio"]
    val = _val_truth()
    tau = val[[f"tau_{a}" for a in ARMS]].to_numpy()
    kinds, scen = val["state_kind"].to_numpy(), val["scenario_id"].to_numpy()
    pred = pd.read_parquet(out / "val_pred.parquet")
    mu = absolute_effects(pred["Y_hat"].to_numpy(), pred[[f"contr_{a}" for a in ARMS[1:]]].to_numpy())
    methods = {"grf": mu, "grf a zero": np.maximum(mu, 0.0)}

    rows = []
    for name, p in methods.items():
        for i, a in enumerate(ARMS):
            rows += [{"metodo": name, "n_scenari": n_scenarios, "braccio": a, **m} for m in _metrics(tau[:, i], p[:, i], bases[a], kinds, scen)]
    rf = pd.read_csv(cfg.CHECKS_DIR / "foresta_curva.csv")
    rf = rf[(rf["insieme"] == "C") & (rf["n_scenari"] == n_scenarios)].assign(metodo="random forest C")
    point = pd.read_csv(cfg.CHECKS_DIR / "punto_medio.csv").assign(metodo="punto medio", n_scenari=0)
    keep = ["metodo", "n_scenari", "braccio", "stati", "n_valutazione", "media_tau", "r2", "pehe", "pehe_media", "riduzione_pehe", "errore_effetto_medio", "r2_scenario_min", "r2_scenario_mediana"]
    metrics = pd.concat([pd.DataFrame(rows)[keep], rf[keep], point[keep]], ignore_index=True)

    rf_path = _rf_path(n_scenarios)
    if rf_path.exists():
        rf_pred = pd.read_parquet(rf_path)
        if not (rf_pred["scenario_id"].to_numpy() == scen).all():
            raise RuntimeError("Le previsioni della random forest non sono allineate alla validation")
        methods["random forest C"] = rf_pred[[f"mu_{a}" for a in ARMS]].to_numpy()
    contrasts = pd.concat([contrast_table(k, p, tau, kinds) for k, p in methods.items()], ignore_index=True)
    order = pd.concat([order_table(k, p, tau, kinds) for k, p in methods.items()], ignore_index=True)

    metrics.to_csv(out / "metriche.csv", index=False)
    contrasts.to_csv(out / "contrasti.csv", index=False)
    order.to_csv(out / "ordine.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    view = metrics[metrics["stati"].isin(["tutti", "guidato"])]
    print(view.pivot_table(index=["stati", "braccio"], columns="metodo", values=["r2", "pehe"], sort=False).round(3).to_string())
    print(contrasts.pivot_table(index=["stati", "contrasto"], columns="metodo", values=["r2", "pehe"], sort=False).round(3).to_string())
    print(order[order["stati"] != "uniforme"].round(3).to_string(index=False))


# -------------------- Addestramento --------------------

def run_grf(n_scenarios: int, trees: int, y_trees: int, group: int, y_group: int, threads: int) -> Path:
    if ARMS[0] != "AUTO_MED":
        raise RuntimeError("Il riferimento atteso è AUTO_MED")
    names = FEATURE_SETS[cfg.GRF_FEATURE_SET]
    ids = train_order()[:n_scenarios]
    t0 = time.perf_counter()

    train = pd.read_parquet(_path("train"), columns=["scenario_id", "W_arm", "Y"] + names, filters=[("scenario_id", "in", ids)])
    x_train = train[names].to_numpy(dtype=np.float32)
    w_arm, y = train["W_arm"].to_numpy(), train["Y"].to_numpy()
    clusters = pd.factorize(train["scenario_id"])[0] + 1
    bases = train.groupby("W_arm")["Y"].mean().to_dict()
    del train
    x_val = pd.read_parquet(_path("val"), columns=names)[names].to_numpy(dtype=np.float32)
    n_rows = len(y)
    gc.collect()

    with tempfile.TemporaryDirectory(prefix="grf_") as tmp:
        write_inputs(Path(tmp), x_train, w_arm, y, clusters, x_val, ARMS)
        del x_train, x_val, clusters
        gc.collect()
        res = run_r(Path(tmp), ARMS, trees, y_trees, group, y_group, threads=threads)

    val = _val_truth()
    tau = val[[f"tau_{a}" for a in ARMS]].to_numpy()
    mu = absolute_effects(res["Y_hat_val"], res["contr_val"])
    checks = checks_table(res, w_arm, y, val, mu, tau)

    # Contrasti medi: stima doppiamente robusta di grf contro il valore vero, che grf non ha visto
    ate = res["ate"]
    true_train = pd.read_parquet(_path("train"), columns=[f"tau_{a}" for a in ARMS], filters=[("scenario_id", "in", ids)])
    ate["vero_train"] = [(true_train[f"tau_{a}"] - true_train[f"tau_{ARMS[0]}"]).mean() for a in ARMS[1:]]
    del true_train

    grouped = group < trees or y_group < y_trees
    out = cfg.GRF_DIR / (f"n{n_scenarios}_a{trees}_y{y_trees}" + ("_gruppi" if grouped else ""))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Y_hat": res["Y_hat_val"], **{f"contr_{a}": res["contr_val"][:, j] for j, a in enumerate(ARMS[1:])}}).to_parquet(out / "val_pred.parquet", index=False)
    checks.to_csv(out / "controlli.csv", index=False)
    ate.to_csv(out / "ate.csv", index=False)
    res["fasi"].to_csv(out / "fasi.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "split_letti": ["train", "val"],
        "n_scenari_train": n_scenarios, "righe_train": n_rows, "righe_val": len(mu), "insieme_covariate": cfg.GRF_FEATURE_SET, "n_covariate": len(names),
        "alberi_causal": trees, "alberi_Y_hat": y_trees, "alberi_per_gruppo_causal": group, "alberi_per_gruppo_Y_hat": y_group,
        "unione": "merge_forests per la causal; media pesata dei gruppi per Y_hat, identica alla foresta unita",
        "seed": cfg.GRF_SEED, "seed_gruppi": "seed + 1000000 × (gruppo - 1)", "riferimento": ARMS[0], "W_hat": 1 / len(ARMS), "cluster": "scenario_id", "media_Y_per_braccio": bases,
        "processori": threads or "tutti", "secondi_totali": time.perf_counter() - t0, **{k: (v.item() if hasattr(v, "item") else v) for k, v in res["versioni"].items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(checks.round(4).to_string(index=False))
    print(ate.round(2).to_string(index=False))
    print(res["fasi"].round(2).to_string(index=False))
    print(f"[OK] grf {time.perf_counter() - t0:.0f} s, risultati in {out}", flush=True)
    del val, tau, mu, res, w_arm, y
    gc.collect()
    evaluate(out)
    return out


def run_rf(n_scenarios: int) -> None:
    """Stessa foresta del passo 8: le metriche devono coincidere con foresta_curva.csv, altrimenti le previsioni non si salvano."""
    names = FEATURE_SETS[cfg.GRF_FEATURE_SET]
    ids = train_order()[:n_scenarios]
    columns = ["scenario_id", "state_kind"] + [f"tau_{a}" for a in ARMS] + names
    data = pd.read_parquet(_path("val"), columns=columns)
    x_val = data[names].to_numpy(dtype=np.float32)
    info = data.drop(columns=names)
    del data
    curve = pd.read_csv(cfg.CHECKS_DIR / "foresta_curva.csv")
    curve = curve[(curve["insieme"] == "C") & (curve["n_scenari"] == n_scenarios) & (curve["alberi"] == RF_TREES) & (curve["stati"] == "tutti")].set_index("braccio")
    out = {}
    for w, arm in enumerate(ARMS):
        t0 = time.perf_counter()
        x, y = _load_train(names, ids, w)
        out[arm], _ = rf_fit_predict(x, y, x_val, RF_TREES, RF_LEAF, RF_MAX_FEATURES)
        r2 = _r2(info[f"tau_{arm}"].to_numpy(), out[arm])
        gap = abs(r2 - curve.loc[arm, "r2"])
        print(f"[{datetime.now():%H:%M}] {arm}: R² {r2:.6f}, passo 8 {curve.loc[arm, 'r2']:.6f}, {time.perf_counter() - t0:.0f} s", flush=True)
        if gap > RF_CHECK_TOL:
            raise RuntimeError(f"La random forest non riproduce il passo 8 su {arm}: differenza {gap}")
        del x, y
        gc.collect()
    frame = pd.DataFrame({"scenario_id": info["scenario_id"], **{f"mu_{a}": out[a] for a in ARMS}})
    cfg.GRF_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(_rf_path(n_scenarios), index=False)
    print(f"[OK] previsioni in {_rf_path(n_scenarios)}")


def main():
    ap = argparse.ArgumentParser(description="grf multi-braccio come stima degli effetti: valutazione su validation.")
    ap.add_argument("comando", choices=["grf", "rf", "valuta"])
    ap.add_argument("--scenari", type=int, default=700)
    ap.add_argument("--alberi", type=int, default=200, help="Alberi della causal forest (pari: ci.group.size = 2)")
    ap.add_argument("--alberi-y", type=int, default=200, help="Alberi della foresta per Y_hat")
    ap.add_argument("--gruppo", type=int, default=0, help="Alberi causal per gruppo; 0 = una foresta sola")
    ap.add_argument("--gruppo-y", type=int, default=0, help="Alberi Y_hat per gruppo; 0 = una foresta sola")
    ap.add_argument("--processori", type=int, default=0, help="0 = tutti")
    ap.add_argument("--cartella", help="Per valuta: cartella dentro cate/results/grf")
    args = ap.parse_args()
    if args.comando == "grf":
        run_grf(args.scenari, args.alberi, args.alberi_y, args.gruppo or args.alberi, args.gruppo_y or args.alberi_y, args.processori)
    elif args.comando == "rf":
        run_rf(args.scenari)
    else:
        evaluate(cfg.GRF_DIR / args.cartella)


if __name__ == "__main__":
    main()
