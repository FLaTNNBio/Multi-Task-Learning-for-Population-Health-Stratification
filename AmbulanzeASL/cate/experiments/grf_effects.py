# -*- coding: utf-8 -*-
"""
cate/experiments/grf_effects.py — Passo 9a: grf solo come stima degli effetti, valutato sulla validation. Il test non si legge.

Con N scenari di train (i primi N dell'ordine fisso del passo 8, gli stessi della curva della random forest) scrive in
cate/results/grf/n<N>_a<alberi causal>_y<alberi Y_hat>/:
  metriche.csv     R² e PEHE per braccio e gruppo di stati, con random forest C alla stessa N e regola del punto medio
  contrasti.csv    gli stessi indici sui contrasti rispetto al braccio di riferimento, cioè ciò che la foresta stima
  ordine.csv       quanto spesso la stima rispetta l'ordine vero dei bracci
  controlli.csv    coerenza della ricostruzione dei guadagni assoluti
  ate.csv, fasi.csv, meta.json

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.grf_effects --scenari 50 --alberi 200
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
from cate.checks import KINDS, _metrics, _path, train_order
from cate.dataset import ARMS
from cate.experiments.pilot_cate import _pehe, _r2
from cate.features import FEATURE_SETS
from cate.models.causal_forest import absolute_effects, run_r, write_inputs

TRUE_ORDER = ["AUTO_MED", "AMB_ALS", "CMR", "AMB_ILS"]   # dal più veloce al più lento, a parità di base


def load_train(ids: list, names: list) -> pd.DataFrame:
    return pd.read_parquet(_path("train"), columns=["scenario_id", "W_arm", "Y"] + names, filters=[("scenario_id", "in", ids)])


def order_table(pred: np.ndarray, true: np.ndarray, kinds: np.ndarray) -> pd.DataFrame:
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
            rows.append({"stati": k, "coppia": f"{a} >= {b}", "righe": int(m.sum()), "vero_rispettato": (dt >= -cfg.GRF_TOL).mean(), "stima_rispettata": (dp >= 0).mean(),
                         "quota_righe_diverse": different.mean(), "stima_giusta_se_diversi": (dp[different] > 0).mean() if different.any() else np.nan,
                         "stima_rispettata_se_pari": (dp[tied] >= 0).mean() if tied.any() else np.nan,
                         "scarto_medio_se_violata": -dp[dp < 0].mean() if (dp < 0).any() else 0.0})
        rows.append({"stati": k, "coppia": "catena completa", "righe": int(m.sum()),
                     "vero_rispettato": np.all([t[:, i] >= t[:, j] - cfg.GRF_TOL for i, j in chain], axis=0).mean(),
                     "stima_rispettata": np.all([p[:, i] >= p[:, j] for i, j in chain], axis=0).mean()})
    return pd.DataFrame(rows)


def checks_table(res: dict, train: pd.DataFrame, val: pd.DataFrame, mu_val: np.ndarray, tau: np.ndarray) -> pd.DataFrame:
    """Controlli della ricostruzione: algebra, medie per braccio contro gli esiti osservati, Y_hat contro la media vera."""
    rows = []
    mu_oob = absolute_effects(res["Y_hat_oob"], res["contr_oob"])
    rows.append({"controllo": "max |media dei bracci - Y_hat|, validation", "valore": np.abs(mu_val.mean(axis=1) - res["Y_hat_val"]).max()})
    rows.append({"controllo": "max |mu_k - mu_rif - contrasto|, validation", "valore": np.abs(mu_val[:, 1:] - mu_val[:, [0]] - res["contr_val"]).max()})
    rows.append({"controllo": "righe OOB senza previsione", "valore": int(np.isnan(mu_oob).any(axis=1).sum())})
    rows.append({"controllo": "R² di Y_hat contro la media vera dei bracci, validation", "valore": _r2(tau.mean(axis=1), res["Y_hat_val"])})
    rows.append({"controllo": "scarto medio di Y_hat dalla media vera, validation", "valore": (res["Y_hat_val"] - tau.mean(axis=1)).mean()})
    w_train, y_train = train["W_arm"].to_numpy(), train["Y"].to_numpy()
    w_val, y_val = val["W_arm"].to_numpy(), val["Y"].to_numpy()
    for i, a in enumerate(ARMS):
        rows.append({"controllo": f"media mu OOB - media Y osservata, train, {a}", "valore": np.nanmean(mu_oob[w_train == a, i]) - y_train[w_train == a].mean()})
        rows.append({"controllo": f"media mu - media Y osservata, validation, {a}", "valore": mu_val[w_val == a, i].mean() - y_val[w_val == a].mean()})
        rows.append({"controllo": f"quota mu < 0, validation, {a}", "valore": (mu_val[:, i] < 0).mean()})
    observed = mu_val[np.arange(len(mu_val)), [ARMS.index(a) for a in w_val]]
    rows.append({"controllo": "pendenza di Y osservata su mu del braccio assegnato, validation", "valore": np.polyfit(observed, y_val, 1)[0]})
    return pd.DataFrame(rows)


def run(n_scenarios: int, trees: int, y_trees: int, threads: int) -> None:
    if ARMS[0] != "AUTO_MED":
        raise RuntimeError("Il riferimento atteso è AUTO_MED")
    names = FEATURE_SETS[cfg.GRF_FEATURE_SET]
    ids = train_order()[:n_scenarios]
    t0 = time.perf_counter()

    train = load_train(ids, names)
    train_info = train[["W_arm", "Y"]].copy()
    bases = train.groupby("W_arm")["Y"].mean().to_dict()
    val = pd.read_parquet(_path("val"), columns=["scenario_id", "state_kind", "W_arm", "Y"] + [f"tau_{a}" for a in ARMS] + names)
    x_val = val[names].to_numpy(dtype=np.float32)
    val_info = val.drop(columns=names)
    del val
    x_train = train[names].to_numpy(dtype=np.float32)
    w_arm, y = train["W_arm"].to_numpy(), train["Y"].to_numpy()
    clusters = pd.factorize(train["scenario_id"])[0] + 1
    n_rows = len(y)
    del train
    gc.collect()

    with tempfile.TemporaryDirectory(prefix="grf_") as tmp:
        write_inputs(Path(tmp), x_train, w_arm, y, clusters, x_val, ARMS)
        del x_train, x_val, w_arm, y, clusters
        gc.collect()
        res = run_r(Path(tmp), ARMS, trees, y_trees, threads=threads)

    mu = absolute_effects(res["Y_hat_val"], res["contr_val"])
    tau = val_info[[f"tau_{a}" for a in ARMS]].to_numpy()
    kinds, scen = val_info["state_kind"].to_numpy(), val_info["scenario_id"].to_numpy()

    rows = []
    for i, a in enumerate(ARMS):
        rows += [{"metodo": "grf", "n_scenari": n_scenarios, "braccio": a, **m} for m in _metrics(tau[:, i], mu[:, i], bases[a], kinds, scen)]
    table = pd.DataFrame(rows)

    rf = pd.read_csv(cfg.CHECKS_DIR / "foresta_curva.csv")
    rf = rf[(rf["insieme"] == "C") & (rf["n_scenari"] == n_scenarios)].assign(metodo="random forest C")
    point = pd.read_csv(cfg.CHECKS_DIR / "punto_medio.csv").assign(metodo="punto medio", n_scenari=0)
    keep = ["metodo", "n_scenari", "braccio", "stati", "n_valutazione", "media_tau", "r2", "pehe", "pehe_media", "riduzione_pehe", "errore_effetto_medio", "r2_scenario_min", "r2_scenario_mediana"]
    metrics = pd.concat([table[keep], rf[keep], point[keep]], ignore_index=True)

    contrast_rows = []
    for j, a in enumerate(ARMS[1:]):
        true = tau[:, j + 1] - tau[:, 0]
        for k in KINDS:
            m = np.ones(len(true), dtype=bool) if k == "tutti" else kinds == k
            contrast_rows.append({"contrasto": f"{a} - {ARMS[0]}", "stati": k, "media_vera": true[m].mean(), "dev_std_vera": true[m].std(), "r2": _r2(true[m], res["contr_val"][m, j]),
                                  "pehe": _pehe(true[m], res["contr_val"][m, j]), "pehe_costante": true[m].std(), "errore_medio": res["contr_val"][m, j].mean() - true[m].mean()})
    contrasts = pd.DataFrame(contrast_rows)

    order = order_table(mu, tau, kinds)
    checks = checks_table(res, train_info, val_info, mu, tau)

    # Contrasti medi: stima doppiamente robusta di grf contro il valore vero, che grf non ha visto
    ate = res["ate"]
    true_train = pd.read_parquet(_path("train"), columns=[f"tau_{a}" for a in ARMS], filters=[("scenario_id", "in", ids)])
    ate["vero_train"] = [(true_train[f"tau_{a}"] - true_train[f"tau_{ARMS[0]}"]).mean() for a in ARMS[1:]]
    del true_train

    out = cfg.GRF_DIR / f"n{n_scenarios}_a{trees}_y{y_trees}"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metriche.csv", index=False)
    contrasts.to_csv(out / "contrasti.csv", index=False)
    order.to_csv(out / "ordine.csv", index=False)
    checks.to_csv(out / "controlli.csv", index=False)
    ate.to_csv(out / "ate.csv", index=False)
    res["fasi"].to_csv(out / "fasi.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(), "split_letti": ["train", "val"],
        "n_scenari_train": n_scenarios, "righe_train": n_rows, "righe_val": len(mu), "insieme_covariate": cfg.GRF_FEATURE_SET, "n_covariate": len(names),
        "alberi_causal": trees, "alberi_Y_hat": y_trees, "seed": cfg.GRF_SEED, "riferimento": ARMS[0], "W_hat": 1 / len(ARMS), "cluster": "scenario_id",
        "processori": threads or "tutti", "secondi_totali": time.perf_counter() - t0, **{k: (v.item() if hasattr(v, "item") else v) for k, v in res["versioni"].items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    view = metrics[metrics["stati"].isin(["tutti", "guidato"])]
    print(view.pivot_table(index=["stati", "braccio"], columns="metodo", values=["r2", "pehe"], sort=False).round(3).to_string())
    print(contrasts.round(3).to_string(index=False))
    print(order[order["stati"] != "uniforme"].round(3).to_string(index=False))
    print(checks.round(4).to_string(index=False))
    print(ate.round(2).to_string(index=False))
    print(res["fasi"].round(2).to_string(index=False))
    print(f"[OK] {time.perf_counter() - t0:.0f} s, risultati in {out}")


def main():
    ap = argparse.ArgumentParser(description="grf multi-braccio come stima degli effetti: valutazione su validation.")
    ap.add_argument("--scenari", type=int, default=50)
    ap.add_argument("--alberi", type=int, default=200, help="Alberi della causal forest (pari: ci.group.size = 2)")
    ap.add_argument("--alberi-y", type=int, default=None, help="Alberi della foresta per Y_hat; predefinito uguale a --alberi")
    ap.add_argument("--processori", type=int, default=0, help="0 = tutti")
    args = ap.parse_args()
    run(args.scenari, args.alberi, args.alberi_y or args.alberi, args.processori)


if __name__ == "__main__":
    main()
