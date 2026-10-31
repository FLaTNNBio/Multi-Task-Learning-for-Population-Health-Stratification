# -*- coding: utf-8 -*-
"""
cate/coverage.py — Simulatore di copertura con le stesse regole di solve_mip (allocator_cp_sat.py).

Dato un piano = elenco di (tipo di mezzo, comune base), calcola quali celle (comune, codice)
sono coperte e quante chiamate (pesate) si coprono, per codice e in totale.

Regole riprodotte dal solver:
  - tempo del mezzo verso il comune c = od[base, c] * velocità[tipo]   (stesso ordine di calcolo)
  - un mezzo copre (c, k) se tempo <= soglia[k]
  - doctor-cover "strict": per i codici in doctor_codes la cella è coperta SOLO se arriva entro
    soglia un mezzo con medico (doctors_per_type[tipo] > 0); per gli altri codici basta un mezzo qualsiasi
  - domanda pesata (n_missioni_pesate) caricata con alloc.load_demand
  - coppie OD mancanti = 1e9 minuti (mai coperte), come in load_for_model

Non considera costi, budget, medici/infermieri disponibili né il vincolo di trasporto AUTO_MED
(nel run di riferimento --auto-med-transport è off).

Uso per la verifica (dalla cartella AmbulanzeASL):
    python -m cate.coverage --run-dir runs/run_20261024_192627
"""

import argparse
import copy
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Import dell'oracolo dalla cartella superiore (AmbulanzeASL), senza modificarlo
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import allocator_cp_sat as alloc  # noqa: E402

CODES: List[str] = list(alloc.CODES)          # ["ROSSO", "GIALLO", "VERDE", "BIANCO"]
DEFAULT_DATA_DIR = _ROOT / "dataset" / "data"
OD_MISSING = 1e9                               # stesso valore usato dall'oracolo per coppie OD assenti


# -------------------- Parametri della copertura --------------------

@dataclass
class CoverageParams:
    """Parametri che influiscono sulla copertura. I default sono quelli del run di riferimento
    (runs/run_20261024_192627). Attenzione: NON coincidono con i default della CLI dell'oracolo
    (es. CMR=0.95 nella CLI, 1.00 nel run)."""
    thresholds: Dict[str, float] = field(
        default_factory=lambda: {"ROSSO": 8.0, "GIALLO": 20.0, "VERDE": 30.0, "BIANCO": 45.0})
    type_speed: Dict[str, float] = field(
        default_factory=lambda: {"AUTO_MED": 0.90, "AMB_ALS": 0.98, "AMB_ILS": 1.00, "CMR": 1.00, "PSAUT": 0.90})
    doctors_per_type: Dict[str, float] = field(
        default_factory=lambda: {"PSAUT": 6.0, "AUTO_MED": 6.0, "AMB_ALS": 6.0, "CMR": 6.0})
    doctor_codes: List[str] = field(default_factory=lambda: ["ROSSO", "GIALLO"])
    doctor_cover: str = "strict"               # "strict" (regola del solver) oppure "off"

    @classmethod
    def from_command(cls, text: str) -> "CoverageParams":
        """Ricava i parametri dal comando dell'oracolo (es. il testo di riferimento.txt).
        Le opzioni assenti restano ai valori di default."""
        p = cls()
        # coppie "--opzione valore" (gli apici attorno ai percorsi non interessano qui)
        opts = dict(re.findall(r"--([A-Za-z0-9\-]+)\s+([^\s-][^\s]*)", text))
        if "T" in opts:
            p.thresholds = {**p.thresholds, **alloc.parse_map(opts["T"], cast=float)}
        if "type-speed" in opts:
            p.type_speed = alloc.parse_map(opts["type-speed"], cast=float)
        if "staff-per-type" in opts:
            p.doctors_per_type = alloc.parse_map(opts["staff-per-type"], cast=float)
        if "doctor-codes" in opts:
            req = alloc.parse_doctor_codes(opts["doctor-codes"])
            p.doctor_codes = [c for c, r in zip(CODES, req) if r]
        if "doctor-cover" in opts:
            p.doctor_cover = opts["doctor-cover"]
        return p

    def thr_vec(self) -> np.ndarray:
        # stesso costrutto di load_for_model
        return np.array([float(self.thresholds.get(k, d)) for k, d in zip(CODES, [8, 20, 30, 45])], dtype=float)


# -------------------- Simulatore --------------------

Plan = Sequence[Tuple[str, str]]   # [(tipo, comune_base), ...]


class CoverageSimulator:
    """Carica una volta dati e parametri; poi valuta piani diversi in modo rapido."""

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR, params: Optional[CoverageParams] = None):
        self.data_dir = Path(data_dir)
        self.params = params or CoverageParams()

        # --- comuni e domanda pesata (C × 4), stesse funzioni e stessa logica di load_for_model
        communes_df = alloc.load_communes(self.data_dir)
        self.communes: List[str] = communes_df["comune"].astype(str).map(alloc.norm_commune).tolist()
        self.cidx: Dict[str, int] = {c: i for i, c in enumerate(self.communes)}
        C = len(self.communes)

        self.demand = self._demand_matrix(alloc.load_demand(self.data_dir))

        # --- tempi OD comune→comune: una riga per ogni comune di origine presente nel file
        sites = alloc.load_or_build_sites(self.data_dir)
        od_df = alloc.load_od_any(self.data_dir, sites)
        od_map = {(alloc.norm_commune(o), alloc.norm_commune(d)): float(t)
                  for o, d, t in zip(od_df["origin_comune"], od_df["dest_comune"], od_df["travel_time_min"])}
        self.origins: List[str] = sorted({o for o, _ in od_map})
        self.oidx: Dict[str, int] = {o: i for i, o in enumerate(self.origins)}
        T = np.full((len(self.origins), C), OD_MISSING, dtype=float)
        for (o, d), t in od_map.items():
            if d in self.cidx:
                T[self.oidx[o], self.cidx[d]] = t
        self.od = T

        self.thr_vec = self.params.thr_vec()
        self.doc_code_mask = np.array([c in self.params.doctor_codes for c in CODES], dtype=bool)

    def _demand_matrix(self, demand_df: pd.DataFrame) -> np.ndarray:
        """Matrice C × 4 dalla domanda nel formato di alloc.load_demand (comune, codice_invio, chiamate)."""
        M = np.zeros((len(self.communes), 4), dtype=float)
        for cm, k, v in zip(demand_df["comune"], demand_df["codice_invio"], demand_df["chiamate"]):
            cm = alloc.norm_commune(cm)
            if cm in self.cidx:
                M[self.cidx[cm], alloc.CODE_IDX[str(k).upper()]] += float(v)
        return M

    # --- scenari

    def for_scenario(self, weighted_demand: pd.DataFrame,
                     thresholds: Optional[Dict[str, float]] = None) -> "CoverageSimulator":
        """Nuovo simulatore per uno scenario: stessa matrice dei tempi OD (condivisa, non ricaricata),
        domanda e soglie dello scenario. `weighted_demand` ha il formato di weighted_demand_by_comune_code.csv
        (colonne comune, codice, n_missioni_pesate), come restituito da cate.scenarios.load_scenario_demand."""
        sim = copy.copy(self)   # copia superficiale: od, communes e indici restano gli stessi oggetti
        sim.params = copy.deepcopy(self.params)
        if thresholds is not None:
            sim.params.thresholds = {**sim.params.thresholds, **thresholds}
        sim.thr_vec = sim.params.thr_vec()
        sim.demand = self._demand_matrix(weighted_to_internal(weighted_demand))
        return sim

    # --- singolo mezzo

    def has_doctor(self, tipo: str) -> bool:
        return float(self.params.doctors_per_type.get(alloc.normalize_tipo(tipo), 0.0)) > 0

    def vehicle_times(self, tipo: str, base: str) -> np.ndarray:
        """Vettore C dei tempi di arrivo del mezzo `tipo` posto in `base`."""
        tipo = alloc.normalize_tipo(tipo)
        base = alloc.norm_commune(base)
        speed = float(self.params.type_speed.get(tipo, 1.0))   # come load_for_model: default 1.0
        if base not in self.oidx:
            return np.full(len(self.communes), OD_MISSING) * speed
        return self.od[self.oidx[base]] * speed                # stesso ordine: od * velocità

    def vehicle_reach(self, tipo: str, base: str) -> np.ndarray:
        """Matrice C × 4 booleana: celle che il mezzo raggiunge entro soglia (senza regola medico)."""
        return self.vehicle_times(tipo, base)[:, None] <= self.thr_vec[None, :]

    # --- piano intero

    def covered_matrix(self, plan: Plan) -> np.ndarray:
        """Matrice C × 4 booleana con la regola di copertura del solver."""
        C = len(self.communes)
        any_cov = np.zeros((C, 4), dtype=bool)   # raggiunta da un mezzo qualsiasi
        doc_cov = np.zeros((C, 4), dtype=bool)   # raggiunta da un mezzo con medico
        for tipo, base in plan:
            reach = self.vehicle_reach(tipo, base)
            any_cov |= reach
            if self.has_doctor(tipo):
                doc_cov |= reach
        if self.params.doctor_cover == "strict":
            # per i codici con medico conta solo doc_cov
            return np.where(self.doc_code_mask[None, :], doc_cov, any_cov)
        return any_cov

    def coverage(self, plan: Plan) -> Dict[str, float]:
        """Chiamate per codice: calls / covered / uncovered / pct, più i totali.
        Stesse chiavi di alloc.coverage_stats."""
        cov = self.covered_matrix(plan)
        out: Dict[str, float] = {}
        for k, code in enumerate(CODES):
            calls = float(self.demand[:, k].sum())
            covered = float((self.demand[:, k] * cov[:, k]).sum())
            out[f"{code}_calls"] = calls
            out[f"{code}_covered"] = covered
            out[f"{code}_uncovered"] = calls - covered
            out[f"{code}_pct"] = covered / calls * 100.0 if calls > 0 else 100.0
        tot = float(self.demand.sum())
        unc = float(np.sum(self.demand * (~cov)))
        out["total_calls"] = tot
        out["total_covered"] = tot - unc
        out["total_uncovered"] = unc
        out["total_pct"] = 100.0 * (1.0 - unc / tot) if tot > 0 else 100.0
        return out

    def coverage_by_comune(self, plan: Plan) -> pd.DataFrame:
        """Dettaglio per (comune, codice) con domanda > 0, stesso formato di uncovered_by_comune_code.csv."""
        cov = self.covered_matrix(plan)
        rows = []
        for c, cm in enumerate(self.communes):
            for k, code in enumerate(CODES):
                calls = self.demand[c, k]
                if calls > 0:
                    rows.append({"comune": cm, "codice": code, "chiamate": float(calls),
                                 "covered": bool(cov[c, k]),
                                 "uncovered": 0.0 if cov[c, k] else float(calls)})
        return pd.DataFrame(rows)


def weighted_to_internal(df: pd.DataFrame) -> pd.DataFrame:
    """Converte una tabella come weighted_demand_by_comune_code.csv nel formato interno dell'oracolo,
    con la stessa trasformazione di alloc.load_demand (che però legge solo da file)."""
    code_col = next(c for c in df.columns if str(c).lower().strip() in {"codice", "codice_invio", "colore", "code"})
    out = pd.DataFrame({
        "comune": df["comune"].astype(str).map(alloc.norm_commune),
        "codice_invio": df[code_col].astype(str).str.upper().str.strip(),
        "chiamate": pd.to_numeric(df["n_missioni_pesate"], errors="coerce").fillna(0.0),
    })
    out = out[out["codice_invio"].isin(CODES)]
    return out.groupby(["comune", "codice_invio"], as_index=False)["chiamate"].sum()


def plan_from_chosen_slots(path: Path) -> List[Tuple[str, str]]:
    """Legge chosen_slots.csv di un run e restituisce [(tipo, base_comune), ...]."""
    df = pd.read_csv(path)
    return [(alloc.normalize_tipo(t), alloc.norm_commune(b)) for t, b in zip(df["tipo"], df["base_comune"])]


# -------------------- Verifica contro un run dell'oracolo --------------------

def verify_run(run_dir: Path, data_dir: Path = DEFAULT_DATA_DIR, tol: float = 1e-6) -> bool:
    """Confronta il simulatore con l'oracolo sul piano scelto in `run_dir`.
    Ritorna True se tutte le celle e tutti i totali coincidono."""
    run_dir = Path(run_dir)
    ref = run_dir / "riferimento.txt"
    if ref.exists():
        params = CoverageParams.from_command(ref.read_text(encoding="utf-8", errors="replace"))
        print(f"[INFO] Parametri letti da {ref.name}")
    else:
        params = CoverageParams()
        print("[INFO] riferimento.txt assente: uso i parametri di default")
    print(f"       soglie={params.thresholds}")
    print(f"       velocità={params.type_speed}")
    print(f"       medici per tipo={params.doctors_per_type}")
    print(f"       codici con medico={params.doctor_codes}  doctor_cover={params.doctor_cover}")

    sim = CoverageSimulator(data_dir, params)
    plan = plan_from_chosen_slots(run_dir / "chosen_slots.csv")
    print(f"[INFO] Piano: {len(plan)} mezzi "
          f"({', '.join(f'{t}={n}' for t, n in pd.Series([t for t, _ in plan]).value_counts().items())})")

    ok = True

    # 1) cella per cella
    mine = sim.coverage_by_comune(plan)
    theirs = pd.read_csv(run_dir / "uncovered_by_comune_code.csv")
    theirs["comune"] = theirs["comune"].astype(str).map(alloc.norm_commune)
    m = mine.merge(theirs, on=["comune", "codice"], how="outer", suffixes=("_sim", "_orc"), indicator=True)
    solo = m[m["_merge"] != "both"]
    if len(solo):
        ok = False
        print(f"[ERRORE] {len(solo)} celle presenti in un solo dei due file:")
        print(solo[["comune", "codice", "_merge"]].to_string(index=False))
    both = m[m["_merge"] == "both"]
    diff_cov = both[both["covered_sim"].astype(bool) != both["covered_orc"].astype(bool)]
    diff_calls = both[(both["chiamate_sim"] - both["chiamate_orc"]).abs() > tol]
    if len(diff_cov) or len(diff_calls):
        ok = False
        print(f"[ERRORE] celle con copertura diversa: {len(diff_cov)}, con domanda diversa: {len(diff_calls)}")
        print(pd.concat([diff_cov, diff_calls]).drop_duplicates()[
            ["comune", "codice", "chiamate_sim", "chiamate_orc", "covered_sim", "covered_orc"]].to_string(index=False))
    print(f"[CHECK] celle (comune, codice) confrontate: {len(both)}  "
          f"diverse: {len(diff_cov) + len(diff_calls) + len(solo)}")

    # 2) totali per codice contro run_summary.csv (chiavi ANY_*)
    stats = sim.coverage(plan)
    summ = pd.read_csv(run_dir / "run_summary.csv").iloc[0]
    print(f"{'codice':8s} {'chiamate':>10s} {'coperte sim':>12s} {'coperte orc':>12s} {'diff':>9s}")
    for code in CODES:
        a, b = stats[f"{code}_covered"], float(summ[f"ANY_{code}_covered"])
        flag = "" if abs(a - b) <= tol * max(1.0, abs(b)) else "  <-- DIVERSO"
        ok &= (flag == "")
        print(f"{code:8s} {stats[f'{code}_calls']:10.1f} {a:12.1f} {b:12.1f} {a - b:9.3g}{flag}")
    a, b = stats["total_uncovered"], float(summ["ANY_total_uncovered"])
    flag = "" if abs(a - b) <= tol * max(1.0, abs(b)) else "  <-- DIVERSO"
    ok &= (flag == "")
    print(f"{'SCOPERTE':8s} {stats['total_calls']:10.1f} {a:12.1f} {b:12.1f} {a - b:9.3g}{flag}")
    print(f"Copertura totale: simulatore {stats['total_pct']:.4f}%  oracolo {float(summ['ANY_total_pct']):.4f}%")

    print("[OK] Il simulatore coincide con l'oracolo." if ok else "[FALLITO] Il simulatore NON coincide.")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Verifica il simulatore di copertura su un run dell'oracolo.")
    ap.add_argument("--run-dir", required=True, help="Cartella del run (con chosen_slots.csv, run_summary.csv, ...)")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = ap.parse_args()
    ok = verify_run(Path(args.run_dir), Path(args.data_dir))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
