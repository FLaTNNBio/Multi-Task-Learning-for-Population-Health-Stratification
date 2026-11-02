# -*- coding: utf-8 -*-
"""Statistiche della distanza dall'oracolo sui 150 scenari di validation. Scrive riepilogo.csv in questa cartella.
Uso: python cate/results/gate_val150/riepilogo.py"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
t = pd.read_parquet(HERE / "gate_table.parquet")
METHODS = {"greedy": "gap_greedy", "greedy+scambi": "gap_swap"}


def stats(df: pd.DataFrame, gruppo: str) -> list:
    return [{"gruppo": gruppo, "metodo": m, "n": len(df), "media": df[c].mean(), "mediana": df[c].median(),
             "p90": df[c].quantile(0.90), "massimo": df[c].max(),
             "quota_entro_0.5": (df[c] <= 0.5).mean(), "quota_entro_1": (df[c] <= 1.0).mean()}
            for m, c in METHODS.items()]


rows = stats(t, "tutti")
rows += stats(t[t.budget_total.notna()], "con budget")
rows += stats(t[t.budget_total.isna()], "senza budget")
out = pd.DataFrame(rows)
out.to_csv(HERE / "riepilogo.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))

print("\nscenari:", len(t), " val unici:", t.scenario_id.nunique(), " gap negativi:", int((t[list(METHODS.values())] < -1e-6).sum().sum()))
print("\nI 8 peggiori (dopo gli scambi):")
print(t.sort_values("gap_swap", ascending=False).head(8)[["scenario_id", "doctors_total", "nurses_total", "budget_total",
      "threshold_factor", "cov_oracle", "cov_greedy", "cov_swap", "gap_greedy", "gap_swap", "n_moves"]].round(2).to_string(index=False))

print("\nDistanza media con scambi per fascia di budget e di medici:")
b = pd.cut(t.budget_total, [0, 3e6, 6e6, 10e6, 16e6], labels=["<=3M", "3-6M", "6-10M", ">10M"]).astype(object).fillna("nessuno")
print(t.groupby(b)[["gap_greedy", "gap_swap"]].agg(["mean", "count"]).round(3).to_string())
d = pd.cut(t.doctors_total, [0, 60, 80, 100, 130, 200])
print(t.groupby(d, observed=True)[["gap_greedy", "gap_swap"]].agg(["mean", "count"]).round(3).to_string())
print("\nCorrelazione (Spearman) della distanza con scambi:")
print(t[["gap_swap", "doctors_total", "threshold_factor", "total_missions", "cov_oracle"]].corr(method="spearman")["gap_swap"].round(3).to_string())
print("\nTempi medi (s):", t[["time_oracle_solver_sec", "time_oracle_wall_sec", "time_greedy_sec", "time_swap_sec"]].mean().round(3).to_dict())
print("max solver:", round(t.time_oracle_solver_sec.max(), 2), " spostamenti medi:", round(t.n_moves.mean(), 2))
