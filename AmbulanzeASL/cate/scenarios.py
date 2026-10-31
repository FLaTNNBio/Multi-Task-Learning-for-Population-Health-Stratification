# -*- coding: utf-8 -*-
"""
cate/scenarios.py — Generatore degli scenari (passo 6 del CLAUDE.md).

Uno scenario è una variante del caso reale: comuni, tempi OD, flotta, basi, velocità e costi restano fissi
(cate/config.py); variano medici totali, infermieri totali, budget, fattore sulle soglie e domanda.
La domanda è rigenerata con lo script ORIGINALE dataset/build_severita_comuni.py (non modificato),
cambiando seed e totale missioni, così la fonte resta tracciata.

Uscite (cartella cate/data/scenarios/):
  - scenarios.parquet      una riga per scenario: id, seed, parametri, split
  - demand.parquet         domanda per scenario, comune e codice (come weighted_demand_by_comune_code.csv)
  - comuni_scenario.parquet  fascia di gravità e soglie per comune di ogni scenario (severita + thresholds)
  - meta.json              seed, intervalli, data, versione del codice

Uso (dalla cartella AmbulanzeASL):
    python -m cate.scenarios genera [--n 1000]
    python -m cate.scenarios verifica-domanda
    python -m cate.scenarios verifica-oracolo
"""

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cate import config as cfg

# Import del generatore originale e dell'oracolo dalla cartella AmbulanzeASL, senza modificarli
if str(cfg.ROOT) not in sys.path:
    sys.path.insert(0, str(cfg.ROOT))
from dataset import build_severita_comuni as demand_gen  # noqa: E402
import allocator_cp_sat as alloc  # noqa: E402

SCENARIO_COLUMNS = ["scenario_id", "demand_seed", "total_missions", "doctors_total", "nurses_total",
                    "budget_total", "threshold_factor", "T_ROSSO", "T_GIALLO", "T_VERDE", "T_BIANCO", "split"]


# -------------------- Domanda: chiamata al generatore originale --------------------

def generate_demand_files(demand_seed: int, total_missions: int, out_dir: Path) -> None:
    """Esegue dataset/build_severita_comuni.py (funzione main) e scrive i suoi 4 CSV in out_dir.
    I parametri non variabili sono quelli di cfg.DEMAND_GENERATOR_FIXED (i default dello script)."""
    args = argparse.Namespace(
        comuni_csv=str(cfg.DATA_DIR / "comuni.csv"),
        out_dir=str(out_dir),
        seed=int(demand_seed),
        total_missions=int(total_missions),
        **cfg.DEMAND_GENERATOR_FIXED,
    )
    # lo script stampa un riepilogo a ogni chiamata: lo silenziamo
    with contextlib.redirect_stdout(io.StringIO()):
        demand_gen.main(args)


def generate_demand(demand_seed: int, total_missions: int) -> Dict[str, pd.DataFrame]:
    """Genera la domanda in una cartella temporanea e restituisce i 4 file come DataFrame."""
    with tempfile.TemporaryDirectory() as tmp:
        generate_demand_files(demand_seed, total_missions, Path(tmp))
        return {name: pd.read_csv(Path(tmp) / name) for name in cfg.DEMAND_FILES}


# -------------------- Parametri degli scenari --------------------

def scenario_thresholds(threshold_factor: float) -> Dict[str, float]:
    """Soglie globali dello scenario: fattore unico sulle soglie base 8/20/30/45."""
    return {k: round(v * threshold_factor, cfg.THRESHOLD_DECIMALS) for k, v in cfg.BASE_THRESHOLDS.items()}


def _scenario_row(scenario_id: str, demand_seed: int, total_missions: int, doctors_total: int,
                  nurses_total: int, budget_total: Optional[float], threshold_factor: float, split: str) -> dict:
    thr = scenario_thresholds(threshold_factor)
    return {
        "scenario_id": scenario_id,
        "demand_seed": int(demand_seed),
        "total_missions": int(total_missions),
        "doctors_total": int(doctors_total),
        "nurses_total": int(nurses_total),
        "budget_total": np.nan if budget_total is None else float(budget_total),
        "threshold_factor": float(threshold_factor),
        **{f"T_{k}": v for k, v in thr.items()},
        "split": split,
    }


def reference_scenario() -> dict:
    """Scenario che riproduce il run di riferimento (fuori dallo split)."""
    r = cfg.REFERENCE_SCENARIO
    return _scenario_row(r["scenario_id"], r["demand_seed"], r["total_missions"], r["doctors_total"],
                         r["nurses_total"], r["budget_total"], r["threshold_factor"], split="ref")


def assign_splits(n: int, seed: int = cfg.SPLIT_SEED) -> List[str]:
    """Split per scenario: permutazione casuale, poi i primi 70% train, 15% val, il resto test."""
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(round(n * cfg.SPLIT_SHARES["train"]))
    n_val = int(round(n * cfg.SPLIT_SHARES["val"]))
    labels = np.empty(n, dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train:n_train + n_val]] = "val"
    labels[order[n_train + n_val:]] = "test"
    return labels.tolist()


def sample_scenarios(n: int = cfg.N_SCENARIOS, seed: int = cfg.SCENARIO_SEED) -> pd.DataFrame:
    """Estrae i parametri di n scenari dagli intervalli di cfg.SCENARIO_RANGES.
    Restituisce la tabella degli scenari con lo scenario di riferimento in prima riga."""
    R = cfg.SCENARIO_RANGES
    rng = np.random.default_rng(seed)

    # Seed della domanda: solo pari e senza ripetizioni. Il generatore usa seed (volumi e mix) e seed+1
    # (fasce di gravità): con seed pari il seed+1 di uno scenario non coincide mai col seed di un altro.
    lo, hi = R["demand_seed"]
    half = rng.choice(np.arange((lo + 1) // 2, hi // 2), size=n, replace=False)
    demand_seeds = 2 * half
    assert cfg.REFERENCE_SCENARIO["demand_seed"] not in demand_seeds

    total_missions = rng.integers(R["total_missions"][0], R["total_missions"][1] + 1, size=n)
    doctors = rng.integers(R["doctors_total"][0], R["doctors_total"][1] + 1, size=n)
    nurses = rng.integers(R["nurses_total"][0], R["nurses_total"][1] + 1, size=n)
    unlimited = rng.random(n) < R["budget_unlimited_share"]
    budget = rng.uniform(R["budget_total"][0], R["budget_total"][1], size=n)
    budget = np.round(budget / cfg.BUDGET_ROUND) * cfg.BUDGET_ROUND
    factor = np.round(rng.uniform(R["threshold_factor"][0], R["threshold_factor"][1], size=n), 4)

    splits = assign_splits(n)
    rows = [reference_scenario()]
    for i in range(n):
        rows.append(_scenario_row(f"S{i:04d}", demand_seeds[i], total_missions[i], doctors[i], nurses[i],
                                  None if unlimited[i] else budget[i], factor[i], splits[i]))
    return pd.DataFrame(rows, columns=SCENARIO_COLUMNS)


# -------------------- Generazione completa --------------------

def _code_version() -> str:
    """Commit git corrente (+ '-dirty' se ci sono modifiche non salvate), per tracciare la versione del codice."""
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cfg.ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cfg.ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "sconosciuta"


def build_all(n: int = cfg.N_SCENARIOS, out_dir: Path = cfg.SCENARIOS_DIR) -> pd.DataFrame:
    """Estrae gli scenari, genera la domanda di ognuno e salva tutto in parquet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scen = sample_scenarios(n)

    demand_parts, comuni_parts = [], []
    for k, r in enumerate(scen.itertuples(index=False)):
        files = generate_demand(r.demand_seed, r.total_missions)
        w = files["weighted_demand_by_comune_code.csv"]
        w.insert(0, "scenario_id", r.scenario_id)
        demand_parts.append(w)
        sev = files["severita_comuni.csv"].merge(files["thresholds_by_comune.csv"], on="comune", how="left")
        sev.insert(0, "scenario_id", r.scenario_id)
        comuni_parts.append(sev)
        if (k + 1) % 100 == 0:
            print(f"[INFO] domanda generata per {k + 1}/{len(scen)} scenari")

    scen.to_parquet(out_dir / "scenarios.parquet", index=False)
    pd.concat(demand_parts, ignore_index=True).to_parquet(out_dir / "demand.parquet", index=False)
    pd.concat(comuni_parts, ignore_index=True).to_parquet(out_dir / "comuni_scenario.parquet", index=False)

    meta = {
        "creato": datetime.now().isoformat(timespec="seconds"),
        "versione_codice": _code_version(),
        "n_scenari": int(n),
        "scenario_seed": cfg.SCENARIO_SEED,
        "split_seed": cfg.SPLIT_SEED,
        "split_shares": cfg.SPLIT_SHARES,
        "intervalli": cfg.SCENARIO_RANGES,
        "scenario_riferimento": cfg.REFERENCE_SCENARIO,
        "generatore_domanda": str(cfg.DEMAND_GENERATOR.relative_to(cfg.ROOT)),
        "generatore_parametri_fissi": cfg.DEMAND_GENERATOR_FIXED,
        "oracolo_config_fissa": cfg.ORACLE_FIXED,
        "conteggio_split": scen["split"].value_counts().to_dict(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {len(scen)} scenari salvati in {out_dir}  split={meta['conteggio_split']}")
    return scen


def load_scenarios(path: Path = cfg.SCENARIOS_DIR / "scenarios.parquet") -> pd.DataFrame:
    return pd.read_parquet(path)


def load_scenario_demand(scenario_id: str, path: Path = cfg.SCENARIOS_DIR / "demand.parquet") -> pd.DataFrame:
    """Domanda di uno scenario, nello stesso formato di weighted_demand_by_comune_code.csv."""
    df = pd.read_parquet(path, filters=[("scenario_id", "==", scenario_id)])
    return df.drop(columns="scenario_id").reset_index(drop=True)


def get_scenario(scenario_id: str, scenarios: Optional[pd.DataFrame] = None) -> pd.Series:
    if scenarios is None:
        scenarios = reference_table_or_saved()
    row = scenarios[scenarios["scenario_id"] == scenario_id]
    if row.empty:
        raise KeyError(f"Scenario {scenario_id} non trovato")
    return row.iloc[0]


def reference_table_or_saved() -> pd.DataFrame:
    """Tabella salvata se esiste, altrimenti solo lo scenario di riferimento (utile prima di 'genera')."""
    p = cfg.SCENARIOS_DIR / "scenarios.parquet"
    if p.exists():
        return load_scenarios(p)
    return pd.DataFrame([reference_scenario()], columns=SCENARIO_COLUMNS)


# -------------------- Oracolo su uno scenario --------------------

def prepare_oracle_data_dir(scenario: pd.Series, base_dir: Path = cfg.ORACLE_DATA_DIR) -> Path:
    """Scrive una cartella dati compatibile con allocator_cp_sat.py per lo scenario:
    i file fissi copiati da dataset/data + la domanda rigenerata dal generatore originale."""
    d = Path(base_dir) / str(scenario["scenario_id"])
    d.mkdir(parents=True, exist_ok=True)
    for name in cfg.ORACLE_FIXED_FILES:
        shutil.copy2(cfg.DATA_DIR / name, d / name)
    generate_demand_files(int(scenario["demand_seed"]), int(scenario["total_missions"]), d)
    return d


def oracle_command(scenario: pd.Series, data_dir: Path, out_dir: Path) -> List[str]:
    """Comando (lista di argomenti per subprocess) che lancia l'oracolo sullo scenario,
    nello stesso ordine di opzioni del run di riferimento."""
    thr = ",".join(f"{k}={scenario[f'T_{k}']:g}" for k in cfg.CODES)
    F = cfg.ORACLE_FIXED
    cmd = [str(cfg.PYTHON_EXE), str(cfg.ORACLE_SCRIPT),
           "--data-dir", str(data_dir), "--out-dir", str(out_dir),
           "--T", thr]
    for key in ["type-speed", "purchase-costs", "opex-costs", "bases", "limit-bases", "full-coverage",
                "doctor-codes", "doctor-cover", "staff-per-type"]:
        cmd += [f"--{key}", F[key]]
    cmd += ["--doctors-total", f"{int(scenario['doctors_total'])}"]
    for key in ["doctors-budget-mode", "reloc-psaut", "psaut-min", "psaut-exact", "threads", "relax-weights",
                "nurses-per-type"]:
        cmd += [f"--{key}", F[key]]
    cmd += ["--nurses-total", f"{int(scenario['nurses_total'])}"]
    if pd.notna(scenario["budget_total"]):
        cmd += ["--budget-total", f"{float(scenario['budget_total']):.0f}"]
    for key in ["nurse-unit-opex", "auto-med-transport", "auto-transport-delay", "objective", "lambda-cost",
                "turnoff-doctor-families"]:
        cmd += [f"--{key}", F[key]]
    if cfg.ORACLE_VERBOSE:
        cmd.append("--verbose")
    return cmd


def run_oracle(scenario: pd.Series, out_dir: Optional[Path] = None) -> Path:
    """Prepara la cartella dati, lancia l'oracolo e restituisce la cartella con i risultati."""
    sid = str(scenario["scenario_id"])
    data_dir = prepare_oracle_data_dir(scenario)
    out_dir = Path(out_dir) if out_dir else cfg.ORACLE_RUNS_DIR / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = oracle_command(scenario, data_dir, out_dir)
    (out_dir / "comando.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    res = subprocess.run(cmd, cwd=cfg.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out_dir / "oracolo_stdout.txt").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"Oracolo fallito su {sid} (codice {res.returncode}). Vedi {out_dir / 'oracolo_stdout.txt'}")
    return out_dir


# -------------------- Verifiche obbligatorie --------------------

def verify_demand() -> bool:
    """Verifica 1: il generatore con seed 118 e 20.000 missioni riproduce esattamente i file attuali."""
    r = cfg.REFERENCE_SCENARIO
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        generate_demand_files(r["demand_seed"], r["total_missions"], tmp)
        for name in cfg.DEMAND_FILES:
            new_b, old_b = (tmp / name).read_bytes(), (cfg.DATA_DIR / name).read_bytes()
            same_bytes = new_b == old_b
            same_values = pd.read_csv(tmp / name).equals(pd.read_csv(cfg.DATA_DIR / name))
            ok &= same_values
            print(f"[{'OK' if same_values else 'ERRORE'}] {name:38s} byte identici: {same_bytes}  "
                  f"valori identici: {same_values}")
    print("[OK] La domanda generata coincide con i file attuali." if ok else "[FALLITO] La domanda NON coincide.")
    return ok


def verify_oracle(ref_run: Path = cfg.REFERENCE_RUN_DIR, tol: float = 1e-6) -> bool:
    """Verifica 2: lo scenario di riferimento passato all'oracolo dà lo stesso risultato del run di riferimento."""
    scen = pd.Series(reference_scenario())
    out_dir = run_oracle(scen, cfg.RESULTS_DIR / "verifiche" / "oracolo_riferimento")
    print(f"[INFO] Comando: {(out_dir / 'comando.txt').read_text(encoding='utf-8')}")
    ok = True

    # 1) run_summary: tutte le colonne numeriche tranne il tempo
    a = pd.read_csv(out_dir / "run_summary.csv").iloc[0]
    b = pd.read_csv(ref_run / "run_summary.csv").iloc[0]
    diffs = [c for c in b.index if c != "elapsed_sec" and
             (c not in a.index or abs(float(a[c]) - float(b[c])) > tol * max(1.0, abs(float(b[c]))))]
    ok &= not diffs
    for c in ["ANY_total_uncovered", "ANY_total_pct", "total_cost", "purchase_cost", "opex_cost",
              "doctors_used", "nurses_used"]:
        print(f"  {c:22s} nuovo {float(a[c]):14.4f}   riferimento {float(b[c]):14.4f}")
    print(f"[{'OK' if not diffs else 'ERRORE'}] run_summary.csv: colonne diverse {diffs or 'nessuna'}")

    # 2) mezzi scelti (multinsieme di (tipo, base))
    def _plan(p):
        df = pd.read_csv(p / "chosen_slots.csv")
        return sorted(zip(df["tipo"].map(alloc.normalize_tipo), df["base_comune"].map(alloc.norm_commune)))
    same_plan = _plan(out_dir) == _plan(ref_run)
    print(f"[{'OK' if same_plan else 'AVVISO'}] chosen_slots.csv: stesso piano (tipo, base): {same_plan}")
    if not same_plan:
        print("         (piano diverso ma i numeri coincidono: è un'altra soluzione ottima a pari obiettivo)"
              if not diffs else "")

    # 3) celle scoperte per comune e codice
    ua = pd.read_csv(out_dir / "uncovered_by_comune_code.csv")
    ub = pd.read_csv(ref_run / "uncovered_by_comune_code.csv")
    same_unc = ua.equals(ub)
    ok &= same_unc
    print(f"[{'OK' if same_unc else 'ERRORE'}] uncovered_by_comune_code.csv identico: {same_unc}")

    print("[OK] L'oracolo sullo scenario di riferimento coincide col run di riferimento." if ok
          else "[FALLITO] L'oracolo sullo scenario di riferimento NON coincide.")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Generatore degli scenari CATE.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("genera", help="Estrae gli scenari, genera la domanda e salva in cate/data/scenarios")
    g.add_argument("--n", type=int, default=cfg.N_SCENARIOS)
    sub.add_parser("verifica-domanda", help="Seed 118 e 20.000 missioni riproducono i file attuali?")
    sub.add_parser("verifica-oracolo", help="Lo scenario di riferimento riproduce runs/run_20261024_192627?")
    o = sub.add_parser("oracolo", help="Lancia l'oracolo su uno scenario salvato")
    o.add_argument("scenario_id")
    args = ap.parse_args()

    if args.cmd == "genera":
        build_all(args.n)
    elif args.cmd == "verifica-domanda":
        sys.exit(0 if verify_demand() else 1)
    elif args.cmd == "verifica-oracolo":
        sys.exit(0 if verify_oracle() else 1)
    elif args.cmd == "oracolo":
        print(f"[OK] Risultati in {run_oracle(get_scenario(args.scenario_id))}")


if __name__ == "__main__":
    main()
