# -*- coding: utf-8 -*-
"""
cate/models/compact_forest.py — Foreste addestrate, salvate in forma compatta e interrogate da Python.

Il planner chiede stime a ogni passo. In R ogni predict di grf ricostruisce tutta la foresta e la foresta per Y_hat da sola
occuperebbe 3,4 GB; le random forest del passo 8 (127 milioni di nodi) in sklearn non entrano in memoria. Qui ogni nodo è
una riga di pochi array numpy e la discesa degli alberi è vettoriale. I risultati si confrontano con le previsioni salvate al
passo 9a (cate/experiments/model_plans.py, comando verifica-modelli): la forma compatta non deve cambiare i numeri.

Soglie in float32: le covariate sono float32, e per un float32 x vale x <= t se e solo se x <= t arrotondato per difetto a float32.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from cate import config as cfg
from cate.models.causal_forest import absolute_effects

LEAF = 255
CHUNK_ROWS = 4000       # righe per volta: nodi puntati = righe × alberi


def floor_f32(t: np.ndarray) -> np.ndarray:
    out = t.astype(np.float32)
    above = out.astype(np.float64) > t
    out[above] = np.nextafter(out[above], np.float32(-np.inf))
    return out


def _descend(x: np.ndarray, roots: np.ndarray, right: np.ndarray, var: np.ndarray, thr: np.ndarray, left: np.ndarray = None) -> np.ndarray:
    """Foglia raggiunta da ogni riga in ogni albero (righe × alberi). Senza `left`, il figlio sinistro è il nodo successivo."""
    n, trees = len(x), len(roots)
    node = np.tile(roots, n)
    row = np.repeat(np.arange(n), trees)
    active = np.flatnonzero(var[node] != LEAF)
    while active.size:
        at = node[active]
        goes_left = x[row[active], var[at]] <= thr[at]
        if left is None:
            nxt = np.where(goes_left, at + 1, right[at])
        else:
            nxt = np.where(goes_left, left[at], right[at])
        node[active] = nxt
        active = active[var[nxt] != LEAF]
    return node.reshape(n, trees)


def _chunks(n: int) -> List[Tuple[int, int]]:
    return [(i, min(i + CHUNK_ROWS, n)) for i in range(0, n, CHUNK_ROWS)]


# -------------------- Random forest (sklearn) --------------------

def fit_export_rf(x: np.ndarray, y: np.ndarray, path: Path, trees: int, leaf: int, max_features: float, chunk: int = cfg.CHECK_RF_CHUNK) -> None:
    """Stessi alberi di cate.checks.fit_predict (stessi gruppi e semi), salvati invece di essere liberati."""
    rights, variables, values, sizes = [], [], [], []
    for start in range(0, trees, chunk):
        rf = RandomForestRegressor(n_estimators=min(chunk, trees - start), random_state=cfg.PILOT_RF_SEED + start, n_jobs=-1, min_samples_leaf=leaf, max_features=max_features)
        rf.fit(x, y)
        for est in rf.estimators_:
            t = est.tree_
            internal = t.children_left != -1
            if not (t.children_left[internal] == np.flatnonzero(internal) + 1).all():
                raise RuntimeError("Il figlio sinistro non è il nodo successivo: formato compatto non applicabile")
            thr = floor_f32(t.threshold)
            thr[~internal] = t.value[~internal, 0, 0].astype(np.float32)   # nelle foglie la soglia contiene il valore
            rights.append(t.children_right.astype(np.int32))
            variables.append(np.where(internal, t.feature, LEAF).astype(np.uint8))
            values.append(thr)
            sizes.append(t.node_count)
        del rf
    np.savez(path, right=np.concatenate(rights), var=np.concatenate(variables), thr=np.concatenate(values), sizes=np.array(sizes, dtype=np.int64))


class CompactRF:
    """Una foresta per braccio; gli alberi di tutti i bracci stanno in array unici con indici globali."""

    def __init__(self, folder: Path, arms: List[str]):
        self.arms = list(arms)
        rights, variables, values, roots, offset = [], [], [], [], 0
        for arm in arms:
            with np.load(folder / f"rf_{arm}.npz") as d:
                sizes = d["sizes"]
                r = d["right"].astype(np.int32)
                r[r >= 0] += offset
                rights.append(r)
                variables.append(d["var"])
                values.append(d["thr"])
            starts = offset + np.concatenate([[0], np.cumsum(sizes)[:-1]])
            # gli indici destri erano relativi all'albero: si riportano a quelli globali
            tree_of_node = np.repeat(starts - offset, sizes)
            rights[-1][rights[-1] >= 0] += tree_of_node[rights[-1] >= 0].astype(np.int32)
            roots.append(starts.astype(np.int64))
            offset += int(sizes.sum())
        self.right, self.var, self.thr = np.concatenate(rights), np.concatenate(variables), np.concatenate(values)
        self.roots = roots

    def effects(self, x: np.ndarray) -> np.ndarray:
        """Matrice n × K dei guadagni stimati, bracci nell'ordine di `arms`."""
        out = np.empty((len(x), len(self.arms)))
        for a, roots in enumerate(self.roots):
            for i, j in _chunks(len(x)):
                out[i:j, a] = self.thr[_descend(x[i:j], roots, self.right, self.var, self.thr)].mean(axis=1, dtype=np.float64)
        return out


# -------------------- grf --------------------

class _GrfNodes:
    """Alberi di una famiglia di gruppi esportati da causal_forest.R (prefisso y o causal)."""

    def __init__(self, folder: Path, prefix: str):
        lefts, rights, variables, values, pv_tables, roots = [], [], [], [], [], []
        node_offset, pv_offset = 0, 0
        for path in sorted(folder.glob(f"{prefix}_*_radici.parquet")):
            stem = path.name.replace("_radici.parquet", "")
            r = pd.read_parquet(path)
            n = pd.read_parquet(folder / f"{stem}_nodi.parquet")
            pv = pd.read_parquet(folder / f"{stem}_foglie.parquet").to_numpy(dtype=np.float64)
            sizes = r["n_nodes"].to_numpy(dtype=np.int64)
            starts = node_offset + np.concatenate([[0], np.cumsum(sizes)[:-1]])
            shift = np.repeat(starts, sizes)
            left, right = n["left"].to_numpy(dtype=np.int64), n["right"].to_numpy(dtype=np.int64)
            leaf = (left == 0) & (right == 0)
            index = n["pv_index"].to_numpy(dtype=np.int64)
            lefts.append(np.where(leaf, np.where(index >= 0, index + pv_offset, -1), left + shift).astype(np.int32))
            rights.append((right + shift).astype(np.int32))
            variables.append(np.where(leaf, LEAF, n["var"].to_numpy()).astype(np.uint8))
            values.append(floor_f32(n["value"].to_numpy(dtype=np.float64)))
            pv_tables.append(pv)
            roots.append(r["root"].to_numpy(dtype=np.int64) + starts)
            node_offset += int(sizes.sum())
            pv_offset += len(pv)
        if not roots:
            raise FileNotFoundError(f"Nessuna foresta {prefix} in {folder}")
        self.left, self.right, self.var, self.thr = np.concatenate(lefts), np.concatenate(rights), np.concatenate(variables), np.concatenate(values)
        self.pv = np.concatenate(pv_tables)
        self.roots = np.concatenate(roots)

    def mean_stats(self, x: np.ndarray) -> np.ndarray:
        """Media delle statistiche delle foglie sugli alberi: grf prevede partendo da questa media."""
        leaves = self.left[_descend(x, self.roots, self.right, self.var, self.thr, self.left)]
        if (leaves < 0).any():
            raise RuntimeError("Foglia senza statistiche")
        return self.pv[leaves].mean(axis=1)


class CompactGrf:
    """Y_hat e multi_arm_causal_forest. I bracci sono nell'ordine di ARMS, con il riferimento per primo."""

    def __init__(self, folder: Path):
        self.y = _GrfNodes(folder, "y")
        self.causal = _GrfNodes(folder, "causal")

    def y_hat(self, x: np.ndarray) -> np.ndarray:
        s = np.vstack([self.y.mean_stats(x[i:j]) for i, j in _chunks(len(x))])
        return s[:, 0] / s[:, 1]

    def contrasts(self, x: np.ndarray) -> np.ndarray:
        """Soluzione di grf: (WW·p − W W')⁻¹ (WY·p − W Y), dove le medie sono quelle delle foglie (peso, Y, W, WY, WW)."""
        s = np.vstack([self.causal.mean_stats(x[i:j]) for i, j in _chunks(len(x))])
        p, y, w, wy, ww = s[:, 0], s[:, 1], s[:, 2:5], s[:, 5:8], s[:, 8:17].reshape(-1, 3, 3)
        a = ww * p[:, None, None] - w[:, :, None] * w[:, None, :]
        b = wy * p[:, None] - w * y[:, None]
        return np.linalg.solve(a, b[:, :, None])[:, :, 0]

    def effects(self, x: np.ndarray) -> np.ndarray:
        return absolute_effects(self.y_hat(x), self.contrasts(x))
