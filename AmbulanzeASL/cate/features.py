# -*- coding: utf-8 -*-
"""
cate/features.py — Covariate X per le unità (scenario, stato del piano, base candidata).

X è uguale per tutti i bracci: descrive scenario, stato e base, mai il mezzo sorteggiato. Per questo la domanda
"raggiungibile" usa i tempi OD senza il fattore di velocità del tipo di mezzo.
Le soglie sono quelle globali dell'oracolo; thresholds_by_comune non entra perché l'oracolo non lo usa.

FEATURES è anche la fonte del DATASHEET: ogni colonna ha significato, unità, origine e motivo.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from cate import config as cfg
from cate.coverage import CODES, CoverageSimulator, alloc
from cate.planner import Limits, SlotCatalog

TIER_VALUE = {"BASSA": 0.0, "MEDIA": 1.0, "ALTA": 2.0}
VEHICLE_TYPES = ["AUTO_MED", "AMB_ALS", "AMB_ILS", "CMR"]


def _col(name: str, meaning: str, unit: str, origin: str, why: str) -> dict:
    return {"colonna": name, "significato": meaning, "unita": unit, "origine": origin, "motivo": why}


FEATURES: List[dict] = [
    _col("doctors_total", "Medici totali dello scenario", "persone", "scenario (parametro campionato)",
         "La risorsa che limita i mezzi con medico"),
    _col("nurses_total", "Infermieri totali dello scenario", "persone", "scenario (parametro campionato)",
         "La risorsa che limita ILS e ALS"),
    _col("has_budget", "1 se lo scenario ha un limite di budget", "0/1", "scenario (parametro campionato)",
         "Distingue gli scenari senza limite dal valore fittizio di budget"),
    _col("budget_total_cap", f"Budget, pari a {cfg.BUDGET_CAP:,.0f} € se non c'è limite", "€",
         "scenario (parametro campionato)", "La risorsa che limita gli acquisti"),
    _col("total_missions", "Missioni totali dello scenario", "missioni", "scenario (parametro campionato), domanda sintetica",
         "Scala della domanda"),
]
FEATURES += [_col(f"T_{k}", f"Soglia globale per il codice {k}", "minuti", "calcolato: soglia di riferimento × fattore di scenario",
                  "Decide quali comuni si raggiungono in tempo") for k in CODES]
FEATURES += [
    _col("doctors_left", "Medici residui nello stato del piano", "persone", "calcolato dallo stato",
         "Dice se un mezzo con medico è ancora possibile"),
    _col("nurses_left", "Infermieri residui, con quelli degli ILS esistenti già riservati", "persone", "calcolato dallo stato",
         "Dice se un mezzo con infermieri è ancora possibile"),
    _col("budget_left_cap", f"Budget residuo, al massimo {cfg.BUDGET_CAP:,.0f} €, con il costo degli ILS esistenti già riservato", "€",
         "calcolato dallo stato", "Dice quali mezzi sono ancora acquistabili"),
]
FEATURES += [_col(f"n_{t}", f"Mezzi {t} già nel piano", "mezzi", "calcolato dallo stato (estratto a caso)",
                  "Descrive lo stato: il valore di un mezzo dipende da quelli già presenti") for t in VEHICLE_TYPES]
FEATURES += [_col(f"dem_reach_{k}", f"Domanda pesata del codice {k} entro soglia dalla base, con tempi OD senza fattore di velocità",
                  "chiamate pesate", "calcolato: domanda sintetica × tempi OD (OSRM)",
                  "Quanta domanda può servire un mezzo in questa base") for k in CODES]
FEATURES += [_col(f"quota_doc_{k}", f"Quota di dem_reach_{k} già raggiunta da un mezzo con medico", "frazione 0-1",
                  "calcolato dallo stato", "Domanda già coperta secondo la regola del medico") for k in CODES]
FEATURES += [_col(f"quota_any_{k}", f"Quota di dem_reach_{k} già raggiunta da un mezzo qualsiasi", "frazione 0-1",
                  "calcolato dallo stato", "Domanda già coperta senza medico") for k in CODES]
FEATURES += [
    _col("t_doc_min", "Tempo verso la base del mezzo con medico attivo più vicino", "minuti", "calcolato: stato + tempi OD (OSRM)",
         "Misura quanto la zona è già servita"),
    _col("t_any_min", "Tempo verso la base del mezzo attivo più vicino", "minuti", "calcolato: stato + tempi OD (OSRM)",
         "Misura quanto la zona è già servita"),
    _col("t_near_mean", f"Tempo medio dalla base ai {cfg.N_NEAR_COMMUNES} comuni più vicini", "minuti", "reale-modellato: tempi OD (OSRM)",
         "Posizione della base nella rete stradale"),
    _col("tier_base", "Fascia di gravità del comune base (0 BASSA, 1 MEDIA, 2 ALTA)", "ordinale", "sintetico: estratta a caso nello scenario",
         "La fascia determina il peso della domanda"),
    _col("tier_near_alta", f"Quota di domanda pesata in comuni ALTA entro la soglia {cfg.NEAR_TIER_CODE} dalla base", "frazione 0-1",
         "sintetico (derivato)", "Gravità della zona attorno alla base"),
    _col("lat", "Latitudine del comune base", "gradi", "reale: centroide Nominatim", "Posizione geografica"),
    _col("lon", "Longitudine del comune base", "gradi", "reale: centroide Nominatim", "Posizione geografica"),
]
# colonne che, con dem_reach, permettono di ricalcolare l'effetto: servono per misurarne il peso
COVERAGE_QUOTA_NAMES: List[str] = [f["colonna"] for f in FEATURES if f["colonna"].startswith("quota_")]
_CURRENT_NAMES: List[str] = [f["colonna"] for f in FEATURES]

# Anelli cumulativi: i confini usano i tempi OD puri, le quote la copertura reale dello stato (velocità dei mezzi piazzati e soglie).
RINGS = tuple(cfg.CATE_TIME_RINGS)
for _m in RINGS:
    FEATURES += [_col(f"ring_dem_{_m}_{k}", f"Domanda pesata del codice {k} nei comuni entro {_m} minuti di strada dalla base", "chiamate pesate",
                      "calcolato: domanda sintetica × tempi OD (OSRM), senza velocità e senza soglie", "Dove sta la domanda attorno alla base") for k in CODES]
    FEATURES += [_col(f"ring_any_{_m}_{k}", f"Quota di ring_dem_{_m}_{k} già coperta entro soglia da un mezzo qualsiasi", "frazione 0-1",
                      "calcolato dallo stato", "Domanda già servita, senza regola del medico") for k in CODES]
    FEATURES += [_col(f"ring_doc_{_m}_{k}", f"Quota di ring_dem_{_m}_{k} già coperta entro soglia da un mezzo con medico", "frazione 0-1",
                      "calcolato dallo stato", "Domanda già servita secondo la regola del medico") for k in CODES]
RING_NAMES: List[str] = [f["colonna"] for f in FEATURES if f["colonna"].startswith("ring_")]
FEATURE_NAMES: List[str] = [f["colonna"] for f in FEATURES]

# Insiemi di covariate da confrontare: il dataset le conserva tutte, il modello ne usa un insieme.
_NO_QUOTA = [n for n in _CURRENT_NAMES if n not in COVERAGE_QUOTA_NAMES]
FEATURE_SETS: Dict[str, List[str]] = {
    "tutte": _CURRENT_NAMES,                                                                  # A
    "senza quote di copertura": _NO_QUOTA,                                                    # B
    "anelli": [n for n in _NO_QUOTA if not n.startswith("dem_reach_")] + RING_NAMES,          # C
}
LAST_RING_NAMES: List[str] = [n for n in RING_NAMES if n.split("_")[2] == str(RINGS[-1])]


def load_coordinates(data_dir=cfg.DATA_DIR) -> Dict[str, tuple]:
    g = pd.read_csv(data_dir / "comuni_geocoded.csv")
    g["comune"] = g["comune"].astype(str).map(alloc.norm_commune)
    g = g.drop_duplicates("comune")
    return {c: (float(a), float(o)) for c, a, o in zip(g["comune"], g["lat"], g["lon"])}


class FeatureBuilder:
    """Prepara la parte di X fissa nello scenario; `state_features` aggiunge quella che dipende dallo stato."""

    def __init__(self, sim: CoverageSimulator, cat: SlotCatalog, scenario: pd.Series, demand: pd.DataFrame,
                 coords: Dict[str, tuple]):
        self.sim, self.cat = sim, cat
        self.limits = Limits.from_scenario(scenario)
        self.bases = cat.bases
        self.base_cidx = np.array([sim.cidx[b] for b in self.bases])
        od = sim.od[[sim.oidx[b] for b in self.bases]]               # B × C
        self.reach = od[:, :, None] <= sim.thr_vec[None, None, :]    # B × C × 4
        self.dem_reach = (self.reach * sim.demand[None]).sum(axis=1)  # B × 4

        tiers = (demand.assign(comune=demand["comune"].astype(str).map(alloc.norm_commune))
                 .drop_duplicates("comune").set_index("comune")["severity_tier"])
        tier_of = np.array([tiers[c] for c in sim.communes])
        total = sim.demand.sum(axis=1)                               # domanda pesata per comune
        near = self.reach[:, :, CODES.index(cfg.NEAR_TIER_CODE)]
        near_total = (near * total).sum(axis=1)
        near_alta = (near * total * (tier_of == "ALTA")).sum(axis=1)

        # il comune stesso è escluso dal tempo medio verso i vicini
        od_others = od.copy()
        od_others[np.arange(len(self.bases)), self.base_cidx] = np.inf
        near_mean = np.sort(od_others, axis=1)[:, :cfg.N_NEAR_COMMUNES].mean(axis=1)

        # B × C × R: comuni dentro ogni anello, con i tempi OD puri
        self.ring_mask = (od[:, :, None] <= np.array(RINGS, dtype=float)[None, None, :]).astype(float)
        self.ring_dem = np.einsum("bcr,ck->brk", self.ring_mask, sim.demand)   # B × R × 4

        has_budget = not pd.isna(scenario["budget_total"])
        self.static = pd.DataFrame({
            "doctors_total": float(scenario["doctors_total"]),
            "nurses_total": float(scenario["nurses_total"]),
            "has_budget": float(has_budget),
            "budget_total_cap": min(float(scenario["budget_total"]), cfg.BUDGET_CAP) if has_budget else float(cfg.BUDGET_CAP),
            "total_missions": float(scenario["total_missions"]),
            **{f"T_{k}": float(sim.thr_vec[i]) for i, k in enumerate(CODES)},
            **{f"dem_reach_{k}": self.dem_reach[:, i] for i, k in enumerate(CODES)},
            "t_near_mean": near_mean,
            "tier_base": [TIER_VALUE[tier_of[c]] for c in self.base_cidx],
            "tier_near_alta": np.where(near_total > 0, near_alta / np.maximum(near_total, 1e-12), 0.0),
            "lat": [coords[b][0] for b in self.bases],
            "lon": [coords[b][1] for b in self.bases],
        })

    def state_features(self, st) -> pd.DataFrame:
        """Tabella B × X per lo stato del piano `st`."""
        sim = self.sim
        pairs = self.cat.plan_pairs(st.plan)
        any_cov = np.zeros_like(sim.demand, dtype=bool)
        doc_cov = np.zeros_like(sim.demand, dtype=bool)
        t_any = np.full(len(self.bases), np.inf)
        t_doc = np.full(len(self.bases), np.inf)
        for tipo, base in pairs:
            any_cov |= sim.vehicle_reach(tipo, base)
            t = sim.vehicle_times(tipo, base)[self.base_cidx]
            t_any = np.minimum(t_any, t)
            if sim.has_doctor(tipo):
                doc_cov |= sim.vehicle_reach(tipo, base)
                t_doc = np.minimum(t_doc, t)

        def quota(covered: np.ndarray) -> np.ndarray:
            done = (self.reach * (covered * sim.demand)[None]).sum(axis=1)
            return np.divide(done, self.dem_reach, out=np.zeros_like(done), where=self.dem_reach > 0)

        q_doc, q_any = quota(doc_cov), quota(any_cov)
        counts = pd.Series([t for t, _ in pairs]).value_counts()
        out = self.static.copy()
        out["doctors_left"] = st.doctors_left
        out["nurses_left"] = st.nurses_left
        out["budget_left_cap"] = min(st.budget_left, float(cfg.BUDGET_CAP))
        for t in VEHICLE_TYPES:
            out[f"n_{t}"] = float(counts.get(t, 0))
        for i, k in enumerate(CODES):
            out[f"quota_doc_{k}"] = q_doc[:, i]
            out[f"quota_any_{k}"] = q_any[:, i]
        out["t_doc_min"] = t_doc
        out["t_any_min"] = t_any

        def ring_quota(covered: np.ndarray) -> np.ndarray:
            done = np.einsum("bcr,ck->brk", self.ring_mask, covered * sim.demand)
            return np.divide(done, self.ring_dem, out=np.zeros_like(done), where=self.ring_dem > 0)

        r_any, r_doc = ring_quota(any_cov), ring_quota(doc_cov)
        rings = {}
        for r, m in enumerate(RINGS):
            for i, k in enumerate(CODES):
                rings[f"ring_dem_{m}_{k}"] = self.ring_dem[:, r, i]
                rings[f"ring_any_{m}_{k}"] = r_any[:, r, i]
                rings[f"ring_doc_{m}_{k}"] = r_doc[:, r, i]
        return pd.concat([out, pd.DataFrame(rings, index=out.index)], axis=1)[FEATURE_NAMES]
