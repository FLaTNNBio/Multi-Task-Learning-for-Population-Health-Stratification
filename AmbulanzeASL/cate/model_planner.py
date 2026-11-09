# -*- coding: utf-8 -*-
"""
cate/model_planner.py — Il planner fissato ("insieme") con gli effetti stimati da un modello.

cate/planner.py non cambia. I suoi cicli calcolano però i guadagni dalla copertura (zone raggiunte × domanda), e i modelli vogliono
le covariate dello stato: qui i due cicli sono riscritti uguali, e usano le stesse funzioni del planner per opzioni ammissibili,
scelta dell'aggiunta, applicazione e destinazione degli scambi. Con gli effetti veri (TrueEstimates) devono dare gli stessi
piani di build_plan: è il controllo che i cicli siano davvero gli stessi.

A ogni passo si ricalcolano le covariate dello stato corrente per tutte le basi. Scambio: la perdita di togliere un mezzo è il guadagno
stimato di rimetterlo nello stesso punto, partendo dallo stato senza di lui; il guadagno dello scambio è guadagno(nuovo) − guadagno(vecchio),
entrambi sullo stato senza il mezzo vecchio.

Con gli effetti veri la copertura sale a ogni scambio e il ciclo termina. Con le stime non c'è una funzione obiettivo unica e potrebbero
esserci cicli: ci si ferma se uno scambio riporterebbe a un piano già visto, o oltre MODEL_PLANNER_MAX_STEPS passi.
"""

import time
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from cate import config as cfg
from cate.dataset import ARMS, X_TOL
from cate.experiments.ring_leakage import bounds
from cate.features import FEATURE_SETS, FeatureBuilder
from cate.models.true_effects import TrueEffects
from cate.planner import (EPS, SWAP_MIN_SAVING, SWAP_TOL, Limits, SlotCatalog, _apply, _best_addition, _initial_state,
                          _state_from_plan, _swap_target)

C_NAMES = FEATURE_SETS[cfg.GRF_FEATURE_SET]


class TrueEstimates:
    """Effetti veri con la stessa interfaccia delle stime: serve a controllare i cicli di questo modulo."""

    def __init__(self, truth: TrueEffects):
        self.truth = truth

    def batch(self, states: Sequence) -> np.ndarray:
        return np.stack([self.truth.gains(s.covered) for s in states])


class ModelEstimates:
    """Stime di un modello per una lista di stati: righe = stati × basi, covariate calcolate come nel dataset e in float32."""

    def __init__(self, predict, builder: FeatureBuilder, cat: SlotCatalog):
        self.predict, self.builder = predict, builder
        self.tidx = {t: i for i, t in enumerate(cat.types)}
        self.n_types, self.n_bases = len(cat.types), len(cat.bases)
        self.seconds = {"covariate": 0.0, "modello": 0.0}
        self.rows = 0

    def batch(self, states: Sequence) -> np.ndarray:
        t0 = time.perf_counter()
        table = pd.concat([self.builder.state_features(s)[C_NAMES] for s in states], ignore_index=True).astype(cfg.CATE_X_DTYPE)
        t1 = time.perf_counter()
        pred = self.predict(table)                       # righe × bracci, nell'ordine di ARMS
        t2 = time.perf_counter()
        self.seconds["covariate"] += t1 - t0
        self.seconds["modello"] += t2 - t1
        self.rows += len(table)
        out = np.zeros((len(states), self.n_types, self.n_bases))
        for a, arm in enumerate(ARMS):                   # i PSAUT non sono un braccio e restano a zero: sono fissi
            out[:, self.tidx[arm]] = np.maximum(pred[:, a], 0.0).reshape(len(states), self.n_bases)   # il guadagno vero non è mai negativo
        return out


def midpoint_predict(table: pd.DataFrame) -> np.ndarray:
    """Regola del punto medio tra gli anelli attorno a soglia / velocità, come al passo 8."""
    return np.column_stack([(lambda lh: (lh[0] + lh[1]) / 2)(bounds(table, a, tol=X_TOL)[:2]) for a in ARMS])


class EstimatedEffects:
    """Quello che il planner chiede a `effects`. gains() risponde per lo stato corrente, l'unica informazione che covered non contiene.
    reach e demand restano veri: servono alla contabilità della copertura e non entrano nelle scelte."""

    def __init__(self, truth: TrueEffects, estimates):
        self.truth, self.estimates = truth, estimates
        self.sim, self.types, self.bases, self.tidx, self.bidx = truth.sim, truth.types, truth.bases, truth.tidx, truth.bidx
        self.demand, self.reach = truth.demand, truth.reach
        self.state = None

    def gains(self, covered: np.ndarray) -> np.ndarray:
        return self.estimates.batch([self.state])[0]


def _state_without(cat: SlotCatalog, st, plan: List[str], i: int, covered: np.ndarray) -> SimpleNamespace:
    """Stato senza il mezzo i. I mezzi obbligatori restano riservati, come negli stati del dataset: le loro risorse non tornano."""
    r = cat.rows[plan[i]]
    mandatory = r["reloc_family"] in cat.mandatory_families
    return SimpleNamespace(plan=plan[:i] + plan[i + 1:], covered=covered,
                           doctors_left=st.doctors_left + (0.0 if mandatory else r["doctors_need"]),
                           nurses_left=st.nurses_left + (0.0 if mandatory else r["nurses_need"]),
                           budget_left=st.budget_left + (0.0 if mandatory else r["budget_cost"]))


def _greedy(cat: SlotCatalog, effects: EstimatedEffects, limits: Limits, trace: dict) -> List[str]:
    """Come planner.greedy_plan con criterio "ratio"."""
    use_ratio = limits.budget_total is not None
    st = _initial_state(cat, effects, limits)
    while True:
        effects.state = st
        best = _best_addition(st, cat, effects, use_ratio)
        if best is None:
            break
        ideal = _best_addition(st, cat, effects.truth, use_ratio)   # solo per misurare l'errore di scelta, non decide nulla
        trace["passi"] += 1
        if ideal is not None:
            trace["passi_confrontati"] += 1
            trace["stesso_tipo"] += int(cat.rows[best[0]]["tipo"] == cat.rows[ideal[0]]["tipo"])
            trace["stessa_coppia"] += int(cat.plan_pairs([best[0]]) == cat.plan_pairs([ideal[0]]))
        _apply(st, cat, effects, best)

    for tipo, fams in list(st.existing_left.items()):
        for fam in [f for f in fams if f in cat.mandatory_families]:
            bases = [b for b in effects.bases if (fam, b) in cat.family_slot]
            base = min(bases, key=lambda b: (float(np.mean(effects.sim.vehicle_times(tipo, b))), b))
            _apply(st, cat, effects, (cat.family_slot[(fam, base)], fam, 0.0))
    return st.plan


def _improve(cat: SlotCatalog, effects: EstimatedEffects, start: Sequence[str], limits: Limits) -> Tuple[List[str], dict]:
    """Come planner.improve_by_swaps con criterio "ratio". Unica differenza: guadagno dello scambio dalle stime, sugli stati senza il mezzo."""
    use_ratio = limits.budget_total is not None
    plan = list(start)
    counts = {"scambi": 0, "cambi_tipo": 0, "cambi_origine": 0, "aggiunte": 0, "fermato_ciclo": 0, "fermato_limite": 0}
    seen = {frozenset(plan)}
    while True:
        if counts["scambi"] + counts["aggiunte"] >= cfg.MODEL_PLANNER_MAX_STEPS:
            counts["fermato_limite"] = 1
            return plan, counts
        st = _state_from_plan(cat, effects, limits, plan)
        reach_count = np.zeros_like(effects.demand, dtype=int)
        for s in plan:
            r = cat.rows[s]
            reach_count += effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]
        used = set(plan)

        movable = [i for i, s in enumerate(plan) if cat.rows[s]["is_fixed"] != 1]
        without = []
        for i in movable:
            r = cat.rows[plan[i]]
            covered_wo = (reach_count - effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]) > 0
            without.append(_state_without(cat, st, plan, i, covered_wo))
        all_gains = effects.estimates.batch(without) if without else np.zeros((0, len(effects.types), len(effects.bases)))

        best_rank, best_swap = (SWAP_TOL, 0.0), None
        for pos, i in enumerate(movable):
            r = cat.rows[plan[i]]
            fam = r["reloc_family"]
            types = [r["tipo"]] if fam in cat.mandatory_families else effects.types
            old_gain = all_gains[pos, effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]
            for tipo in types:
                deltas = all_gains[pos, effects.tidx[tipo]] - old_gain
                for b in np.nonzero(deltas >= -SWAP_TOL)[0]:
                    new = _swap_target(cat, tipo, effects.bases[b], fam, st.existing_left, used)
                    if new is None:
                        continue
                    n = cat.rows[new]
                    if (n["doctors_need"] > st.doctors_left + r["doctors_need"] + EPS
                            or n["nurses_need"] > st.nurses_left + r["nurses_need"] + EPS
                            or n["budget_cost"] > st.budget_left + r["budget_cost"] + EPS):
                        continue
                    delta, saving = float(deltas[b]), r["budget_cost"] - n["budget_cost"]
                    rank = (delta, saving) if delta > SWAP_TOL else (0.0, saving)
                    if rank[0] == 0.0 and saving <= SWAP_MIN_SAVING:
                        continue
                    if best_swap is None or rank > best_rank:
                        best_rank, best_swap = rank, (i, new)
        if best_swap is not None:
            i, new = best_swap
            candidate = plan[:i] + [new] + plan[i + 1:]
            key = frozenset(candidate)
            if key in seen:
                counts["fermato_ciclo"] = 1
                return plan, counts
            seen.add(key)
            old_r, new_r = cat.rows[plan[i]], cat.rows[new]
            plan = candidate
            counts["scambi"] += 1
            counts["cambi_tipo"] += int(old_r["tipo"] != new_r["tipo"])
            counts["cambi_origine"] += int(old_r["is_existing"] != new_r["is_existing"])
            continue
        effects.state = st
        addition = _best_addition(st, cat, effects, use_ratio)
        if addition is None:
            return plan, counts
        plan.append(addition[0])
        seen.add(frozenset(plan))
        counts["aggiunte"] += 1


def build_estimated_plan(cat: SlotCatalog, truth: TrueEffects, estimates, limits: Limits) -> Tuple[List[str], dict]:
    """Greedy per guadagno / costo e scambi, come build_plan(planner="insieme"), con gli effetti di `estimates`."""
    effects = EstimatedEffects(truth, estimates)
    trace = {"passi": 0, "passi_confrontati": 0, "stesso_tipo": 0, "stessa_coppia": 0}
    t0 = time.perf_counter()
    start = _greedy(cat, effects, limits, trace)
    t1 = time.perf_counter()
    plan, counts = _improve(cat, effects, start, limits)
    return plan, {"greedy": start, "sec_greedy": t1 - t0, "sec_scambi": time.perf_counter() - t1, **trace, **counts}
