# -*- coding: utf-8 -*-
"""
cate/experiments/pretest_check.py — Verifica della preparazione del confronto finale (cate/PROTOCOLLO_TEST.md, sezione 5.0),
solo sulla validation: le uscite degli script con l'opzione --split, lanciati sulla validation in cate/results/verifica_pre_test,
devono essere identiche (stessi valori) a quelle già salvate. Si escludono solo le colonne dei tempi di calcolo, che cambiano a
ogni lancio, e i meta (data e versione del codice).

Uso (dalla cartella AmbulanzeASL):
    python -m cate.experiments.pretest_check
Scrive cate/results/verifica_pre_test/verifica.csv; esce con errore alla prima tabella diversa (dopo averle controllate tutte).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cate import config as cfg

V = cfg.PRETEST_DIR
TIME_COLUMNS = {"secondi", "sec_greedy", "sec_scambi", "sec_covariate", "sec_modello", "secondi_medi", "secondi_max", "time_oracle_solver_sec",
                "time_oracle_wall_sec", "time_greedy_sec", "time_swap_sec", "fase1_secondi", "fase2_secondi", "secondi_processo",
                "secondi_fase1_medi", "secondi_fase2_medi", "secondi_fase2_max"}


def _read(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _phase1_plan_column(c: str) -> bool:
    """Colonne che descrivono il piano della fase 1 oltre alla sua copertura: costo, risorse e mezzi. Con 8 thread CP-SAT non è
    deterministico a pari copertura, quindi sono solo descrittive (decisione del 14 nov, cate/PROTOCOLLO_TEST.md, sezione 1.1)."""
    covered = c.startswith(("cov_", "uncovered_", "diff_cov", "diff_uncovered", "fase1_"))
    return (c.endswith("_fase1") and not covered) or c in {"risparmio", "risparmio_quota", "stesso_piano_fasi"}


def compare(new: Path, old: Path, subset: bool = False, phase2_only: bool = False) -> dict:
    """Valori identici, colonna per colonna (NaN uguale a NaN). subset: della tabella salvata si tengono solo gli scenari presenti
    nella nuova (lanci su 10 scenari confrontati con le tabelle da 150), nell'ordine in cui sono scritti. phase2_only: per l'oracolo
    in due fasi rilanciato si confrontano la copertura della fase 1 e la fase 2 (nei piani: mezzi per tipo, non le basi), non il piano
    della fase 1 (decisione del 14 nov, cate/PROTOCOLLO_TEST.md, sezione 1.1)."""
    a, b = _read(new), _read(old)
    if subset:
        b = b[b["scenario_id"].isin(set(a["scenario_id"]))].reset_index(drop=True)
    if phase2_only and "fase" in a.columns:
        # piani dell'oracolo: soluzioni ottime multiple, le basi sono descrittive; si confronta il numero di mezzi per tipo della fase 2
        a, b = (d[d["fase"] == "fase2"].groupby(["scenario_id", "tipo"]).size().rename("mezzi").reset_index() for d in (a, b))
    cols = [c for c in b.columns if c not in TIME_COLUMNS and not (phase2_only and _phase1_plan_column(c))]
    out = {"nuovo": str(new.relative_to(cfg.ROOT)), "salvato": str(old.relative_to(cfg.ROOT)), "righe": len(b), "colonne_confrontate": len(cols),
           "colonne_escluse": len(b.columns) - len(cols), "solo_fase2": phase2_only}
    if list(a.columns) != list(b.columns):
        return {**out, "esito": "DIVERSO", "dettaglio": f"colonne diverse: {sorted(set(a.columns) ^ set(b.columns))}"}
    if len(a) != len(b):
        return {**out, "esito": "DIVERSO", "dettaglio": f"righe {len(a)} contro {len(b)}"}
    bad = []
    for c in cols:
        x, y = a[c], b[c]
        same = x.equals(y) or bool(((x == y) | (x.isna() & y.isna())).all())
        if not same:
            diff = ((x != y) & ~(x.isna() & y.isna()))
            gap = float(np.nanmax(np.abs(pd.to_numeric(x[diff], errors="coerce") - pd.to_numeric(y[diff], errors="coerce")))) if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x) else np.nan
            bad.append(f"{c}: {int(diff.sum())} valori diversi (scarto massimo {gap:.3g})")
    return {**out, "esito": "IDENTICO" if not bad else "DIVERSO", "dettaglio": "; ".join(bad)}


def main():
    P, O, G = cfg.MODEL_PLANS_DIR, cfg.ORACLE_TWO_PHASE_DIR, cfg.GATE_REF_DIR
    checks = [
        # riepiloghi e confronti ricalcolati dalle tabelle salvate dei 150 scenari
        (V / "piani_n150" / "riepilogo.csv", P / "n150" / "riepilogo.csv", False, False),
        (V / "piani_n150" / "confronto_cmgp_filtro.csv", P / "n150" / "confronto_cmgp_filtro.csv", False, False),
        *[(V / "oracolo_due_fasi_n150_valuta" / f, O / "n150" / f, False, False) for f in ["tabella.csv", "riepilogo.csv", "piani.parquet", "confronto_costi.csv", "confronto_costi_scenari.csv"]],
        # cancello e riferimenti bassi sui primi 10 scenari, con i run salvati dell'oracolo
        (V / "cancello_n10" / "gate_table.parquet", G / "gate_table.parquet", True, False),
        (V / "baselines_n150" / "baselines_table.parquet", G / "baselines_table.parquet", False, False),
        # piani delle fonti sui primi 10 scenari
        *[(V / "piani_n10" / f"tabella_{s}.csv", P / "n10" / f"tabella_{s}.csv", False, False) for s in ["cmgp_filtro", "rf_filtro", "grf_filtro"]],
        *[(V / "piani_n10" / f"piani_{s}.parquet", P / "n10" / f"piani_{s}.parquet", False, False) for s in ["cmgp_filtro", "rf_filtro", "grf_filtro"]],
        # effetti veri e punto medio: le tabelle in n10 vengono dal codice del 9b (senza budget_veri e cost_veri); il riferimento sono le
        # prime 10 righe delle tabelle sui 150, fatte con il codice attuale (decisione del 14 nov)
        *[(V / "piani_n10" / f"tabella_{s}.csv", P / "n150" / f"tabella_{s}.csv", True, False) for s in ["veri", "punto_medio"]],
        *[(V / "piani_n10" / f"piani_{s}.parquet", P / "n150" / f"piani_{s}.parquet", True, False) for s in ["veri", "punto_medio"]],
        # oracolo in due fasi rilanciato sui primi 10 scenari: copertura della fase 1, costo e risorse della fase 2, mezzi per tipo
        (V / "oracolo_due_fasi_n10" / "tabella.csv", O / "n150" / "tabella.csv", True, True),
        (V / "oracolo_due_fasi_n10" / "piani.parquet", O / "n150" / "piani.parquet", True, True),
        # costi delle opzioni negli stati della validation
        (cfg.FINAL_PRED_DIR / "val" / "costi_val.parquet", cfg.CMGP_DIR / "costi_val.parquet", False, False),
    ]
    rows = []
    for new, old, subset, phase2 in checks:
        if not new.exists():
            rows.append({"nuovo": str(new.relative_to(cfg.ROOT)), "salvato": str(old.relative_to(cfg.ROOT)), "esito": "MANCANTE"})
            continue
        rows.append(compare(new, old, subset, phase2))
    t = pd.DataFrame(rows)
    t.to_csv(V / "verifica.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(t[["nuovo", "righe", "colonne_confrontate", "esito", "dettaglio"]].to_string(index=False))
    if (t["esito"] != "IDENTICO").any():
        sys.exit(1)
    print("[OK] tutto identico")


if __name__ == "__main__":
    main()
