# -*- coding: utf-8 -*-
"""
cate/checks.py — Controllo del dataset CATE completo (passo 8 del CLAUDE.md). Usa solo train e validation: il test non si legge.

  bilancio   conteggi per braccio e differenze medie standardizzate (SMD) di tutte le covariate tra coppie di bracci
  esiti      distribuzione degli effetti veri e degli esiti osservati per braccio
  punto      regola del punto medio degli anelli sulla validation: riferimento senza apprendimento
  foresta    random forest per braccio (T-learner) con gli insiemi A e C, addestrata sul train e valutata sulla validation,
             su insiemi annidati di scenari: la riga con tutti gli scenari di train è il risultato principale, le altre la curva
  prova      tempi e memoria di una foresta piccola, per stimare la durata di "foresta"

La foresta si addestra a gruppi di alberi: dopo ogni gruppo la previsione si accumula e gli alberi si liberano. Il modello è
equivalente a una foresta unica, ma in memoria c'è solo un gruppo per volta. I risultati si aggiungono a un CSV dopo ogni
braccio: rilanciando il comando si riparte da dove ci si era fermati.

Scrive in cate/results/checks/. Uso (dalla cartella AmbulanzeASL):
    python -m cate.checks bilancio
    python -m cate.checks esiti
    python -m cate.checks punto
    python -m cate.checks prova --scenari 100 --alberi 10
    python -m cate.checks foresta
"""

import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestRegressor

from cate import config as cfg
from cate import scenarios as sc
from cate.coverage import CODES
from cate.dataset import ARMS, X_TOL
from cate.experiments.pilot_cate import _pehe, _r2
from cate.experiments.ring_leakage import bounds
from cate.features import FEATURE_NAMES, FEATURE_SETS, RINGS

ZERO = 1e-9
KINDS = ["tutti", "uniforme", "guidato"]
SETS = {"A": "tutte", "C": "anelli"}
OUT = cfg.CHECKS_DIR
RF_FILE = "foresta_curva.csv"


def _path(split: str, via_test: bool = False) -> Path:
    """Unico punto di accesso ai dati: il test si legge solo con via_test=True, che passa solo il confronto finale
    (cate/PROTOCOLLO_TEST.md) quando gli si dà esplicitamente --via-test."""
    if split == "test" and via_test:
        return cfg.CATE_FULL_DIR / "dataset_test.parquet"
    if split not in ("train", "val"):
        raise ValueError(f"Il passo 8 non legge lo split {split}")
    return cfg.CATE_FULL_DIR / f"dataset_{split}.parquet"


def _chunks(split: str, columns: List[str]):
    pf = pq.ParquetFile(_path(split))
    for i in range(pf.num_row_groups):
        yield pf.read_row_group(i, columns=columns).to_pandas()


def _meta(name: str, **extra) -> None:
    data = json.loads((cfg.CATE_FULL_DIR / "meta.json").read_text(encoding="utf-8"))
    (OUT / f"{name}_meta.json").write_text(json.dumps({
        "creato": datetime.now().isoformat(timespec="seconds"), "versione_codice": sc._code_version(),
        "dataset": cfg.CATE_FULL_DIR.name, "dataset_creato": data["creato"], "dataset_versione_codice": data["versione_codice"],
        "split_letti": ["train", "val"], **extra,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


# -------------------- 1. Conteggi e SMD --------------------

def balance() -> None:
    count_rows, smd_rows = [], []
    for split in ["train", "val"]:
        stats = {(k, a): {"n": 0, "s": np.zeros(len(FEATURE_NAMES)), "q": np.zeros(len(FEATURE_NAMES))} for k in KINDS for a in range(len(ARMS))}
        per_scenario = []
        for data in _chunks(split, ["scenario_id", "state_kind", "W"] + FEATURE_NAMES):
            per_scenario.append(data.groupby("scenario_id")["W"].value_counts().unstack())
            x = data[FEATURE_NAMES].to_numpy(dtype=float)
            w, kind = data["W"].to_numpy(), data["state_kind"].to_numpy()
            for k in KINDS:
                in_kind = np.ones(len(data), dtype=bool) if k == "tutti" else kind == k
                for a in range(len(ARMS)):
                    part = x[in_kind & (w == a)]
                    st = stats[(k, a)]
                    st["n"] += len(part)
                    st["s"] += part.sum(axis=0)
                    st["q"] += (part ** 2).sum(axis=0)
        block = pd.concat(per_scenario)
        for k in KINDS:
            for a, arm in enumerate(ARMS):
                count_rows.append({"split": split, "stati": k, "braccio": arm, "righe": stats[(k, a)]["n"],
                                   "min_per_scenario": int(block[a].min()) if k == "tutti" else None,
                                   "max_per_scenario": int(block[a].max()) if k == "tutti" else None})
            means = np.array([stats[(k, a)]["s"] / stats[(k, a)]["n"] for a in range(len(ARMS))])
            variances = np.array([np.maximum(stats[(k, a)]["q"] / stats[(k, a)]["n"] - means[a] ** 2, 0.0) for a in range(len(ARMS))])
            for j, name in enumerate(FEATURE_NAMES):
                best, pair = 0.0, ""
                for a in range(len(ARMS)):
                    for b in range(a + 1, len(ARMS)):
                        pooled = np.sqrt((variances[a, j] + variances[b, j]) / 2)
                        smd = abs(means[a, j] - means[b, j]) / pooled if pooled > 1e-12 else 0.0
                        if smd > best:
                            best, pair = smd, f"{ARMS[a]} / {ARMS[b]}"
                smd_rows.append({"split": split, "stati": k, "covariata": name, "smd_max": best, "coppia": pair})
    counts, smd = pd.DataFrame(count_rows), pd.DataFrame(smd_rows)

    rows = []
    for (split, k), part in smd.groupby(["split", "stati"], sort=False):
        n_arm = counts[(counts["split"] == split) & (counts["stati"] == k)]["righe"].min()
        for label, names in {"tutte le covariate": FEATURE_NAMES, "A": FEATURE_SETS[SETS["A"]], "C": FEATURE_SETS[SETS["C"]]}.items():
            p = part[part["covariata"].isin(names)]
            top = p.loc[p["smd_max"].idxmax()]
            rows.append({"split": split, "stati": k, "insieme": label, "covariate": len(p), "smd_mediana": p["smd_max"].median(), "smd_p95": p["smd_max"].quantile(0.95),
                         "smd_max": top["smd_max"], "covariata_max": top["covariata"], "oltre_0.05": int((p["smd_max"] > 0.05).sum()), f"oltre_{cfg.SMD_LIMIT}": int((p["smd_max"] > cfg.SMD_LIMIT).sum()),
                         "rumore_atteso_1_sd": float(np.sqrt(2 / n_arm))})
    summary = pd.DataFrame(rows)
    counts.to_csv(OUT / "conteggi.csv", index=False)
    smd.to_csv(OUT / "smd_covariate.csv", index=False)
    summary.to_csv(OUT / "smd_riepilogo.csv", index=False)
    _meta("bilancio", limite_smd=cfg.SMD_LIMIT)
    print(counts.to_string(index=False))
    print(summary.round(4).to_string(index=False))


# -------------------- 2. Esiti --------------------

def outcomes() -> None:
    columns = ["state_kind", "W_arm", "Y"] + [f"tau_{a}" for a in ARMS] + [f"adm_{a}" for a in ARMS]
    rows = []
    for split in ["train", "val"]:
        data = pd.read_parquet(_path(split), columns=columns)
        for k in KINDS:
            part = data if k == "tutti" else data[data["state_kind"] == k]
            tau = part[[f"tau_{a}" for a in ARMS]].to_numpy()
            adm = part[[f"adm_{a}" for a in ARMS]].to_numpy()
            no_gain = 1 - ((tau > ZERO) & adm).any(axis=1).mean()
            for i, arm in enumerate(ARMS):
                t = tau[:, i]
                obs = part.loc[part["W_arm"] == arm, "Y"]
                rows.append({
                    "split": split, "stati": k, "braccio": arm, "righe": len(t), "quota_nulli": (np.abs(t) <= ZERO).mean(), "media": t.mean(), "dev_std": t.std(),
                    "p10": np.quantile(t, 0.10), "p25": np.quantile(t, 0.25), "mediana": np.median(t), "p75": np.quantile(t, 0.75), "p90": np.quantile(t, 0.90),
                    "p99": np.quantile(t, 0.99), "massimo": t.max(), "media_se_non_nullo": t[np.abs(t) > ZERO].mean() if (np.abs(t) > ZERO).any() else 0.0,
                    "quota_ammissibile": adm[:, i].mean(), "n_osservati": len(obs), "media_Y_osservata": obs.mean(),
                    "scarto_Y_tau": obs.mean() - t.mean(), "errore_std_Y": obs.std() / np.sqrt(len(obs)), "quota_righe_senza_braccio_utile": no_gain,
                })
        del data
        gc.collect()
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "esiti.csv", index=False)
    _meta("esiti")
    print(table.round(3).to_string(index=False))


# -------------------- 3. Metriche, punto medio, foresta --------------------

def _metrics(true: np.ndarray, pred: np.ndarray, base: float, kinds: np.ndarray, scen: np.ndarray) -> List[dict]:
    """Una riga per gruppo di stati. Il riferimento della riduzione del PEHE è la media degli esiti di addestramento."""
    out = []
    for k in KINDS:
        m = np.ones(len(true), dtype=bool) if k == "tutti" else kinds == k
        by_scen = [_r2(true[m & (scen == s)], pred[m & (scen == s)]) for s in np.unique(scen)]
        out.append({"stati": k, "n_valutazione": int(m.sum()), "media_tau": true[m].mean(), "r2": _r2(true[m], pred[m]), "pehe": _pehe(true[m], pred[m]),
                    "pehe_media": _pehe(true[m], np.full(m.sum(), base)), "riduzione_pehe": 1 - _pehe(true[m], pred[m]) / _pehe(true[m], np.full(m.sum(), base)),
                    "errore_effetto_medio": pred[m].mean() - true[m].mean(), "r2_scenario_min": float(np.nanmin(by_scen)), "r2_scenario_mediana": float(np.nanmedian(by_scen))})   # R² non definito se l'effetto è costante
    return out


def _train_means() -> dict:
    data = pd.read_parquet(_path("train"), columns=["W", "Y"])
    return {ARMS[w]: float(v) for w, v in data.groupby("W")["Y"].mean().items()}


def midpoint() -> None:
    """Punto medio tra i due anelli attorno a soglia / velocità: nessun apprendimento, ma conosce velocità e regola del medico."""
    ring_cols = [f"ring_{r}_{m}_{k}" for r in ["dem", "any", "doc"] for m in RINGS for k in CODES]
    columns = ["scenario_id", "state_kind"] + [f"T_{k}" for k in CODES] + [f"tau_{a}" for a in ARMS] + ring_cols
    parts = {a: {"true": [], "low": [], "high": [], "closed": []} for a in ARMS}
    kinds, scen = [], []
    for data in _chunks("val", columns):
        kinds.append(data["state_kind"].to_numpy())
        scen.append(data["scenario_id"].to_numpy())
        for a in ARMS:
            low, high, closed = bounds(data, a, tol=X_TOL)
            parts[a]["true"].append(data[f"tau_{a}"].to_numpy())
            parts[a]["low"].append(low)
            parts[a]["high"].append(high)
            parts[a]["closed"].append(closed)
    kinds, scen = np.concatenate(kinds), np.concatenate(scen)
    means = _train_means()
    rows = []
    for a in ARMS:
        true, low, high = (np.concatenate(parts[a][c]) for c in ["true", "low", "high"])
        closed = np.concatenate(parts[a]["closed"])
        outside = ((true < low - X_TOL) | (true > high + X_TOL))
        for row in _metrics(true, (low + high) / 2, means[a], kinds, scen):
            m = np.ones(len(true), dtype=bool) if row["stati"] == "tutti" else kinds == row["stati"]
            pos = m & (true > X_TOL)
            rows.append({"braccio": a, **row, "quota_determinate": closed[m].mean(), "quota_determinate_se_effetto_positivo": closed[pos].mean(),
                         "ampiezza_media": (high - low)[m].mean(), "quota_fuori_dai_limiti": outside[m].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "punto_medio.csv", index=False)
    _meta("punto", tolleranza=X_TOL)
    print(table.round(4).to_string(index=False))


def train_order() -> List[str]:
    """Ordine fisso degli scenari di train: ogni insieme della curva contiene i precedenti."""
    scen = sc.load_scenarios()
    ids = sorted(scen[scen["split"] == "train"]["scenario_id"])
    return [ids[i] for i in np.random.default_rng(cfg.CURVE_SEED).permutation(len(ids))]


def _load_val(names: List[str]) -> dict:
    data = pd.read_parquet(_path("val"), columns=["scenario_id", "state_kind"] + [f"tau_{a}" for a in ARMS] + names)
    out = {"x": data[names].to_numpy(dtype=np.float32), "kinds": data["state_kind"].to_numpy(), "scen": data["scenario_id"].to_numpy()}
    out.update({a: data[f"tau_{a}"].to_numpy() for a in ARMS})
    return out


def _load_train(names: List[str], ids: List[str], w: int):
    data = pd.read_parquet(_path("train"), columns=names + ["Y"], filters=[("W", "==", w), ("scenario_id", "in", ids)])
    return data[names].to_numpy(dtype=np.float32), data["Y"].to_numpy()


def fit_predict(x: np.ndarray, y: np.ndarray, x_val: np.ndarray, trees: int, leaf: int, max_features: float, chunk: int = cfg.CHECK_RF_CHUNK) -> tuple:
    """Previsione media di `trees` alberi, addestrati a gruppi. Restituisce anche i nodi per albero."""
    total, nodes = np.zeros(len(x_val)), []
    for start in range(0, trees, chunk):
        n = min(chunk, trees - start)
        rf = RandomForestRegressor(n_estimators=n, random_state=cfg.PILOT_RF_SEED + start, n_jobs=-1, min_samples_leaf=leaf, max_features=max_features)
        rf.fit(x, y)
        total += rf.predict(x_val) * n
        nodes += [t.tree_.node_count for t in rf.estimators_]
        del rf
        gc.collect()
    return total / trees, nodes


def trial(n_scenarios: int, trees: int, leaf: int, max_features: float, label: str) -> None:
    names = FEATURE_SETS[SETS[label]]
    ids = train_order()[:n_scenarios]
    x_val = _load_val(names)
    x, y = _load_train(names, ids, 0)
    t0 = time.perf_counter()
    _, nodes = fit_predict(x, y, x_val["x"], trees, leaf, max_features, chunk=trees)
    sec = time.perf_counter() - t0
    print(f"insieme {label}, {n_scenarios} scenari, {len(y)} righe per braccio, {trees} alberi, foglia {leaf}, max_features {max_features}: "
          f"{sec:.1f} s, {sec / trees:.2f} s per albero con tutti i processori, {np.mean(nodes):.0f} nodi per albero, "
          f"circa {np.mean(nodes) * 72 / 1e6:.1f} MB per albero")


def forest(sizes: List[int], trees: int, leaf: int, max_features: float) -> pd.DataFrame:
    path = OUT / RF_FILE
    done = set()
    if path.exists():
        old = pd.read_csv(path)
        done = set(zip(old["insieme"], old["n_scenari"], old["braccio"], old["alberi"], old["foglia"], old["max_features"]))
    order = train_order()
    means_cache = {}
    for n in sorted(sizes):
        ids = order[:n]
        for label in SETS:
            names = FEATURE_SETS[SETS[label]]
            todo = [a for a in ARMS if (label, n, a, trees, leaf, max_features) not in done]
            if not todo:
                continue
            val = _load_val(names)
            for arm in todo:
                t0 = time.perf_counter()
                x, y = _load_train(names, ids, ARMS.index(arm))
                pred, nodes = fit_predict(x, y, val["x"], trees, leaf, max_features)
                base = float(y.mean())
                rows = [{"insieme": label, "n_covariate": len(names), "n_scenari": n, "braccio": arm, "n_train": len(y), "alberi": trees, "foglia": leaf,
                         "max_features": max_features, **m, "nodi_medi": float(np.mean(nodes)), "secondi": time.perf_counter() - t0}
                        for m in _metrics(val[arm], pred, base, val["kinds"], val["scen"])]
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
                r = rows[0]
                print(f"[{datetime.now():%H:%M}] {label} n={n} {arm}: R² {r['r2']:.3f}, riduzione PEHE {r['riduzione_pehe']:.3f}, {r['secondi']:.0f} s", flush=True)
                del x, y, pred
                gc.collect()
            del val
            gc.collect()
    _meta("foresta", ordine_seed=cfg.CURVE_SEED, seed_rf=cfg.PILOT_RF_SEED, dimensioni=sorted(sizes), alberi=trees, foglia=leaf, max_features=max_features,
          alberi_per_gruppo=cfg.CHECK_RF_CHUNK, insiemi={k: SETS[k] for k in SETS})
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description="Controllo del dataset CATE completo: solo train e validation.")
    ap.add_argument("comando", choices=["bilancio", "esiti", "punto", "prova", "foresta"])
    ap.add_argument("--scenari", type=int, default=100, help="Scenari di train per la prova")
    ap.add_argument("--insieme", default="C", choices=list(SETS), help="Insieme di covariate per la prova")
    ap.add_argument("--dimensioni", type=int, nargs="+", default=list(cfg.CURVE_SIZES))
    ap.add_argument("--alberi", type=int, default=cfg.PILOT_RF_TREES)
    ap.add_argument("--foglia", type=int, default=1, help="min_samples_leaf")
    ap.add_argument("--max-features", type=float, default=1.0, help="Quota di covariate provate a ogni nodo")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.comando == "bilancio":
        balance()
    elif args.comando == "esiti":
        outcomes()
    elif args.comando == "punto":
        midpoint()
    elif args.comando == "prova":
        trial(args.scenari, args.alberi, args.foglia, args.max_features, args.insieme)
    else:
        forest(args.dimensioni, args.alberi, args.foglia, args.max_features)


if __name__ == "__main__":
    main()
