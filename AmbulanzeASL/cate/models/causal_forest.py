# -*- coding: utf-8 -*-
"""
cate/models/causal_forest.py — Causal forest multi-braccio di grf (passo 9), lanciata da Python con Rscript.

grf stima i contrasti tau_k(x) = E[Y(k) - Y(rif) | X = x] rispetto al primo braccio. Per riavere i guadagni assoluti, con
propensione nota 1/K:
    mu_rif(x) = Y_hat(x) - (1/K) * somma_k tau_k(x)
    mu_k(x)   = mu_rif(x) + tau_k(x)
dove Y_hat(x) stima E[Y | X = x], cioè la media dei guadagni dei K bracci.

A R passano solo covariate, W, Y e cluster (lo scenario), attraverso parquet in una cartella temporanea.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg

R_SCRIPT = Path(__file__).with_name("causal_forest.R")


def absolute_effects(y_hat: np.ndarray, contrasts: np.ndarray) -> np.ndarray:
    """Da Y_hat (n) e contrasti (n × K-1) alla matrice n × K dei guadagni: la prima colonna è il braccio di riferimento."""
    k = contrasts.shape[1] + 1
    reference = y_hat - contrasts.sum(axis=1) / k
    return np.column_stack([reference, reference[:, None] + contrasts])


def write_inputs(work: Path, x_train: np.ndarray, w_arm: np.ndarray, y: np.ndarray, clusters: np.ndarray, x_val: np.ndarray, arms: list) -> None:
    """Scrive ciò che R può vedere. Separato da run_r: così Python libera le covariate prima che R parta."""
    if not (np.isfinite(x_train).all() and np.isfinite(x_val).all()):
        raise ValueError("Covariate non finite")
    names = [f"x_{i:03d}" for i in range(x_train.shape[1])]
    train = pd.DataFrame(x_train, columns=names)
    train["W_arm"], train["Y"], train["cluster"] = w_arm, y, clusters
    train.to_parquet(work / "train.parquet", index=False)
    pd.DataFrame(x_val, columns=names).to_parquet(work / "val.parquet", index=False)
    (work / "bracci.txt").write_text("\n".join(arms) + "\n", encoding="utf-8")


def export_r(work: Path, export_dir: Path, trees: int, y_trees: int, group: int, y_group: int, seed: int = cfg.GRF_SEED, threads: int = 0) -> pd.DataFrame:
    """Stesso addestramento di run_r, ma si ferma dopo aver scritto gli alberi: niente unione in R, quindi meno RAM."""
    cmd = [str(cfg.RSCRIPT_EXE), "--vanilla", str(R_SCRIPT), str(work), str(trees), str(y_trees), str(seed), str(threads), str(group), str(y_group), str(export_dir), "1"]
    subprocess.run(cmd, check=True)
    return pd.read_csv(work / "fasi.csv")


def run_r(work: Path, arms: list, trees: int, y_trees: int, group: int, y_group: int, seed: int = cfg.GRF_SEED, threads: int = 0,
          export_dir: Path = None) -> dict:
    """Addestra in R, a gruppi di alberi, e restituisce previsioni (validation e fuori campione sul train), contrasti medi, fasi e versioni.
    Con export_dir scrive anche gli alberi per il formato compatto (cate/models/compact_forest.py)."""
    cmd = [str(cfg.RSCRIPT_EXE), "--vanilla", str(R_SCRIPT), str(work), str(trees), str(y_trees), str(seed), str(threads), str(group), str(y_group),
           str(export_dir) if export_dir else "-", "0"]
    subprocess.run(cmd, check=True)
    val_pred, oob_pred = (pd.read_parquet(work / f"{n}_pred.parquet") for n in ["val", "oob"])
    columns = [f"contr_{a}" for a in arms[1:]]
    return {"Y_hat_val": val_pred["Y_hat"].to_numpy(), "contr_val": val_pred[columns].to_numpy(),
            "Y_hat_oob": oob_pred["Y_hat"].to_numpy(), "contr_oob": oob_pred[columns].to_numpy(),
            "ate": pd.read_csv(work / "ate.csv"), "fasi": pd.read_csv(work / "fasi.csv"), "versioni": pd.read_csv(work / "versioni.csv").iloc[0].to_dict()}
