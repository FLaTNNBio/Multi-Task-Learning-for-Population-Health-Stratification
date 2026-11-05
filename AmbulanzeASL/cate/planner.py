# -*- coding: utf-8 -*-
"""
cate/planner.py — Costruzione di un piano a partire dagli effetti (greedy + scambi locali).

Un piano è una lista di site_id, cioè degli stessi slot dell'oracolo. Gli slot si costruiscono con le funzioni di
allocator_cp_sat.py (build_reloc_families) e con la stessa configurazione del run di riferimento (cate/config.py).

Vincoli riprodotti da solve_mip (con --doctors-total sempre presente negli scenari):
  - PSAUT fissi: sempre attivi; contano su medici e infermieri, non sul budget in modalità purchase;
  - famiglie senza medico (ILS esistenti): esattamente una base ("== 1"), quindi obbligatorie;
  - famiglie con medico (ALS, AUTO_MED, CMR esistenti): al più una base ("<= 1");
  - acquistabili: uno slot per (tipo, base); ILS solo nei presidi potenziali;
  - medici: limite rigido; budget: capex + opex degli slot non fissi;
  - infermieri: limite con penalità dominante nell'obiettivo, quindi trattato come rigido.

L'opex degli slot comprende gli infermieri (nurses_need × nurse-unit-opex) anche per i mezzi esistenti, come in
load_for_model: un mezzo esistente non ha acquisto ma può pesare sul budget.
Lo spegnimento automatico delle famiglie con medico non serve qui: scatta solo se i medici residui non bastano
per un mezzo, e in quel caso il limite sui medici esclude già quei mezzi.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from cate import config as cfg
from cate.coverage import alloc

EPS = 1e-9
SWAP_TOL = 1e-6          # chiamate pesate: sotto questa differenza due piani hanno la stessa copertura
SWAP_MIN_SAVING = 1.0    # euro: risparmio minimo per accettare uno scambio a copertura uguale


@dataclass(frozen=True)
class Limits:
    """Limiti di risorse di uno scenario. budget_total = None significa nessun limite."""
    doctors_total: float
    nurses_total: float
    budget_total: Optional[float] = None

    @classmethod
    def from_scenario(cls, scenario: pd.Series) -> "Limits":
        b = scenario["budget_total"]
        return cls(float(scenario["doctors_total"]), float(scenario["nurses_total"]),
                   None if pd.isna(b) else float(b))


class SlotCatalog:
    """Tutti gli slot dell'oracolo con costi e personale. Non dipende dallo scenario."""

    def __init__(self, data_dir=cfg.DATA_DIR):
        F = cfg.ORACLE_FIXED
        communes = alloc.load_communes(data_dir)
        sites = alloc.load_or_build_sites(data_dir)
        od = alloc.load_od_any(data_dir, sites)
        df = alloc.build_reloc_families(
            sites, communes, data_dir / "presidi_attuali.csv", data_dir / "presidi_potenziali.csv", od,
            bases_mode=F["bases"], limit_bases=int(F["limit-bases"]), reloc_psaut=F["reloc-psaut"] == "on")

        # costi degli acquistabili: come run_single_case
        purchase = alloc.parse_map(F["purchase-costs"], cast=float)
        opex = alloc.parse_map(F["opex-costs"], cast=float)
        mask = df["is_existing"] == 0
        df.loc[mask, "capex"] = df.loc[mask, "tipo"].map(purchase).astype(float)
        df.loc[mask, "opex"] = df.loc[mask, "tipo"].map(opex).astype(float)

        # personale e costo infermieri: come load_for_model
        doctors = alloc.parse_map(F["staff-per-type"], cast=float)
        nurses = alloc.parse_map(F["nurses-per-type"], cast=float)
        df["doctors_need"] = df["tipo"].map(lambda t: float(doctors.get(t, 0.0)))
        df["nurses_need"] = df["tipo"].map(lambda t: float(nurses.get(t, 0.0)))
        df["opex"] = df["opex"].astype(float) + df["nurses_need"] * float(F["nurse-unit-opex"])
        # costo sul budget in modalità purchase: come solve_mip
        df["budget_cost"] = np.where(df["is_fixed"] == 1, 0.0, df["capex"].astype(float) + df["opex"])

        self.slots = df.reset_index(drop=True)
        self.rows: Dict[str, dict] = {r["site_id"]: r for r in self.slots.to_dict("records")}
        if len(self.rows) != len(self.slots):
            raise ValueError("site_id duplicati nel catalogo degli slot")

        self.fixed_ids: List[str] = self.slots.loc[self.slots["is_fixed"] == 1, "site_id"].tolist()
        self.types: List[str] = sorted(self.slots["tipo"].unique())
        self.bases: List[str] = sorted(self.slots["fixed_commune"].unique())

        # famiglie (mezzi esistenti rilocabili) e slot acquistabili
        self.family_slot: Dict[Tuple[str, str], str] = {}
        self.family_rows: Dict[str, dict] = {}
        self.purchase_slot: Dict[Tuple[str, str], str] = {}
        for r in self.rows.values():
            if r["reloc_family"]:
                self.family_slot[(r["reloc_family"], r["fixed_commune"])] = r["site_id"]
                self.family_rows.setdefault(r["reloc_family"], r)
            elif r["is_existing"] == 0:
                self.purchase_slot[(r["tipo"], r["fixed_commune"])] = r["site_id"]
        self.mandatory_families: List[str] = sorted(
            f for f, r in self.family_rows.items() if r["doctors_need"] <= 0)

        # flotta attuale nelle posizioni attuali: i mezzi esistenti negli slot della loro base di oggi
        existing = sites[sites["is_fixed"] == 1]
        self.current_fleet: List[str] = [
            s if s in self.rows else self.family_slot[(s, b)]
            for s, b in zip(existing["site_id"].astype(str), existing["fixed_commune"])]

    def plan_pairs(self, site_ids: Sequence[str]) -> List[Tuple[str, str]]:
        """Piano nel formato del simulatore di copertura: [(tipo, base), ...]."""
        return [(self.rows[s]["tipo"], self.rows[s]["fixed_commune"]) for s in site_ids]

    def resources(self, site_ids: Sequence[str]) -> dict:
        """Personale e costi di un piano, con le stesse formule di solve_mip (come in run_summary.csv)."""
        rows = [self.rows[s] for s in site_ids]
        purchase_cost = sum(r["capex"] for r in rows if r["is_fixed"] != 1)
        opex_cost = sum(r["opex"] for r in rows)
        return {
            "doctors_used": sum(r["doctors_need"] for r in rows),
            "nurses_used": sum(r["nurses_need"] for r in rows),
            "purchase_cost": float(purchase_cost),
            "opex_cost": float(opex_cost),
            "total_cost": float(purchase_cost + opex_cost),
            "budget_used": float(sum(r["budget_cost"] for r in rows)),
        }

    def violations(self, site_ids: Sequence[str], limits: Limits) -> List[str]:
        """Controllo dei vincoli indipendente da chi ha costruito il piano. Lista vuota = piano ammissibile."""
        out: List[str] = []
        unknown = [s for s in site_ids if s not in self.rows]
        if unknown:
            return [f"slot sconosciuti: {unknown}"]
        chosen = set(site_ids)
        if len(chosen) != len(site_ids):
            out.append("slot ripetuti")
        missing = [s for s in self.fixed_ids if s not in chosen]
        if missing:
            out.append(f"slot fissi mancanti: {missing}")
        count: Dict[str, int] = {}
        for s in chosen:
            fam = self.rows[s]["reloc_family"]
            if fam:
                count[fam] = count.get(fam, 0) + 1
        out += [f"famiglia {f} attiva {n} volte" for f, n in count.items() if n > 1]
        out += [f"famiglia obbligatoria {f} non piazzata" for f in self.mandatory_families if count.get(f, 0) != 1]
        res = self.resources(list(chosen))
        if res["doctors_used"] > limits.doctors_total + EPS:
            out.append(f"medici {res['doctors_used']} > {limits.doctors_total}")
        if res["nurses_used"] > limits.nurses_total + EPS:
            out.append(f"infermieri {res['nurses_used']} > {limits.nurses_total}")
        if limits.budget_total is not None and res["budget_used"] > limits.budget_total + EPS:
            out.append(f"budget {res['budget_used']} > {limits.budget_total}")
        return out


# -------------------- Greedy --------------------

@dataclass
class _State:
    doctors_left: float
    nurses_left: float
    budget_left: float
    covered: np.ndarray
    plan: List[str] = field(default_factory=list)
    purchased: Set[str] = field(default_factory=set)
    existing_left: Dict[str, List[str]] = field(default_factory=dict)   # tipo -> famiglie non ancora piazzate


def _initial_state(cat: SlotCatalog, effects, limits: Limits) -> _State:
    """PSAUT attivi e risorse delle famiglie obbligatorie riservate da subito."""
    st = _State(limits.doctors_total, limits.nurses_total,
                np.inf if limits.budget_total is None else limits.budget_total,
                np.zeros_like(effects.demand, dtype=bool))
    for fam, r in sorted(cat.family_rows.items()):
        st.existing_left.setdefault(r["tipo"], []).append(fam)
    for s in cat.fixed_ids:
        _charge(st, cat.rows[s])
        _activate(st, cat, effects, s)
    for fam in cat.mandatory_families:
        _charge(st, cat.family_rows[fam])
    if st.doctors_left < 0 or st.nurses_left < 0 or st.budget_left < 0:
        raise ValueError(f"Risorse insufficienti per i mezzi obbligatori: {limits}")
    return st


def _charge(st: _State, r: dict) -> None:
    st.doctors_left -= r["doctors_need"]
    st.nurses_left -= r["nurses_need"]
    st.budget_left -= r["budget_cost"]


def _activate(st: _State, cat: SlotCatalog, effects, site_id: str) -> None:
    r = cat.rows[site_id]
    st.plan.append(site_id)
    st.covered |= effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]


def _option(st: _State, cat: SlotCatalog, tipo: str, base: str) -> Optional[Tuple[str, str, float]]:
    """Modo ammissibile più economico di mettere `tipo` in `base`: (site_id, famiglia o "", costo sul budget).
    La copertura è la stessa, quindi si usa prima un mezzo esistente e solo dopo un acquisto."""
    for fam in st.existing_left.get(tipo, [])[:1]:
        sid = cat.family_slot.get((fam, base))
        if sid is not None:
            r = cat.rows[sid]
            if fam in cat.mandatory_families:   # risorse già riservate in _initial_state
                return sid, fam, 0.0
            if (r["doctors_need"] <= st.doctors_left and r["nurses_need"] <= st.nurses_left
                    and r["budget_cost"] <= st.budget_left):
                return sid, fam, r["budget_cost"]
    sid = cat.purchase_slot.get((tipo, base))
    if sid is not None and sid not in st.purchased:
        r = cat.rows[sid]
        if (r["doctors_need"] <= st.doctors_left and r["nurses_need"] <= st.nurses_left
                and r["budget_cost"] <= st.budget_left):
            return sid, "", r["budget_cost"]
    return None


def _best_addition(st: _State, cat: SlotCatalog, effects, use_ratio: bool) -> Optional[Tuple[str, str, float]]:
    """Aggiunta ammissibile migliore, None se nessuna fa guadagnare. Con use_ratio il criterio è guadagno / costo sul budget:
    un'opzione a costo marginale nullo (risorse già riservate, CMR esistente) viene prima di tutte, ordinata per guadagno."""
    G = effects.gains(st.covered)
    best_key, best = None, None
    for t, b in zip(*np.nonzero(G > EPS)):
        tipo, base = effects.types[t], effects.bases[b]
        opt = _option(st, cat, tipo, base)
        if opt is None:
            continue
        gain = round(float(G[t, b]), 6)
        key = (-gain, 0 if opt[1] else 1, opt[2], tipo, base)
        if use_ratio:
            key = (-(np.inf if opt[2] <= EPS else gain / opt[2]),) + key
        if best_key is None or key < best_key:
            best_key, best = key, opt
    return best


def greedy_plan(cat: SlotCatalog, effects, limits: Limits, criterion: str) -> List[str]:
    """A ogni passo aggiunge la coppia (tipo, base) ammissibile con il guadagno più alto; si ferma quando nessuna
    aggiunta fa guadagnare. A parità di guadagno: mezzo esistente, poi costo minore, poi ordine alfabetico.
    criterion = "ratio": sceglie per guadagno / costo sul budget, solo negli scenari con limite di budget; senza limite
    il costo non vincola nulla e il piano è quello del criterio "gain"."""
    if criterion not in ("gain", "ratio"):
        raise ValueError(f"Criterio sconosciuto: {criterion}")
    use_ratio = criterion == "ratio" and limits.budget_total is not None
    st = _initial_state(cat, effects, limits)
    while True:
        best = _best_addition(st, cat, effects, use_ratio)
        if best is None:
            break
        _apply(st, cat, effects, best)

    # ILS esistenti rimasti (guadagno nullo): vanno piazzati comunque, nella base più centrale
    for tipo, fams in list(st.existing_left.items()):
        for fam in [f for f in fams if f in cat.mandatory_families]:
            bases = [b for b in effects.bases if (fam, b) in cat.family_slot]
            base = min(bases, key=lambda b: (float(np.mean(effects.sim.vehicle_times(tipo, b))), b))
            _apply(st, cat, effects, (cat.family_slot[(fam, base)], fam, 0.0))
    return st.plan


def _apply(st: _State, cat: SlotCatalog, effects, option: Tuple[str, str, float]) -> None:
    sid, fam, _ = option
    r = cat.rows[sid]
    if fam:
        st.existing_left[r["tipo"]].remove(fam)
        if fam not in cat.mandatory_families:
            _charge(st, r)
    else:
        st.purchased.add(sid)
        _charge(st, r)
    _activate(st, cat, effects, sid)


# -------------------- Piano casuale (riferimento basso) --------------------

def random_plan(cat: SlotCatalog, effects, limits: Limits, rng: np.random.Generator) -> List[str]:
    """Piano casuale ammissibile: ILS esistenti in basi a caso, poi coppie (tipo, base) estratte uniformemente tra
    quelle ancora ammissibili, finché le risorse lo consentono. Non guarda i guadagni e usa tutte le risorse possibili."""
    st = _initial_state(cat, effects, limits)
    for fam in cat.mandatory_families:
        bases = [b for b in effects.bases if (fam, b) in cat.family_slot]
        base = bases[int(rng.integers(len(bases)))]
        _apply(st, cat, effects, (cat.family_slot[(fam, base)], fam, 0.0))
    while True:
        options = [opt for tipo in effects.types for base in effects.bases
                   if (opt := _option(st, cat, tipo, base)) is not None]
        if not options:
            return st.plan
        _apply(st, cat, effects, options[int(rng.integers(len(options)))])


# -------------------- Stati casuali del piano (dataset CATE) --------------------

def _guided_index(gains: np.ndarray, rng: np.random.Generator, power: float) -> Optional[int]:
    """Indice estratto con probabilità proporzionale a guadagno ** power; None se nessuna opzione guadagna."""
    top = gains.max()
    if top <= EPS:
        return None
    weights = (gains / top) ** power
    return int(rng.choice(len(gains), p=weights / weights.sum()))


def random_partial_state(cat: SlotCatalog, effects, limits: Limits, rng: np.random.Generator,
                         guided_power: Optional[float] = None) -> Tuple[_State, float, int]:
    """Stato del piano casuale, quota di risorse e numero di ILS esistenti estratti. Parte da PSAUT attivi e risorse degli
    ILS esistenti riservate; piazza un numero uniforme di ILS esistenti (da 0 a tutti) in basi a caso; estrae una quota
    uniforme tra 0 e 1 e aggiunge altri mezzi tra gli ammissibili finché medici o budget disponibili non
    raggiungono quella quota: l'ultimo mezzo può superarla, mai i limiti dello scenario.
    Finché restano ILS esistenti non si aggiungono ILS: il greedy userebbe prima quelli, quindi il numero estratto resta
    esatto; solo con tutti gli ILS esistenti piazzati si possono acquistarne altri.
    Ci si ferma anche quando i medici residui non bastano per un altro mezzo: gli ILS non li consumano, quindi
    continuare porterebbe ad accumularli a fine sequenza.

    guided_power = None: ogni scelta è uniforme. Altrimenti stato guidato: stessa procedura, ma basi e mezzi si estraggono
    con probabilità proporzionale a guadagno ** guided_power. Gli ILS estratti vanno piazzati comunque (uniformi se nessuna
    base guadagna); gli altri mezzi si fermano quando nessuno guadagna, come il greedy."""
    st = _initial_state(cat, effects, limits)
    n_ils = int(rng.integers(len(cat.mandatory_families) + 1))
    for fam in cat.mandatory_families[:n_ils]:   # gli ILS esistenti sono intercambiabili
        bases = [b for b in effects.bases if (fam, b) in cat.family_slot]
        i = None
        if guided_power is not None:
            r = cat.family_rows[fam]
            G = effects.gains(st.covered)[effects.tidx[r["tipo"]]]
            i = _guided_index(np.array([G[effects.bidx[b]] for b in bases]), rng, guided_power)
        base = bases[int(rng.integers(len(bases))) if i is None else i]
        _apply(st, cat, effects, (cat.family_slot[(fam, base)], fam, 0.0))
    types = [t for t in effects.types if n_ils == len(cat.mandatory_families) or not _is_mandatory_type(cat, t)]
    quota = float(rng.random())
    doctor_need = max(r["doctors_need"] for r in cat.rows.values())
    doctors_start, budget_start = st.doctors_left, st.budget_left
    while True:
        if doctors_start - st.doctors_left >= quota * doctors_start or st.doctors_left < doctor_need:
            break
        if limits.budget_total is not None and budget_start - st.budget_left >= quota * budget_start:
            break
        options = [opt for tipo in types for base in effects.bases
                   if (opt := _option(st, cat, tipo, base)) is not None]
        if not options:
            break
        if guided_power is None:
            i = int(rng.integers(len(options)))
        else:
            G = effects.gains(st.covered)
            i = _guided_index(np.array([G[effects.tidx[cat.rows[o[0]]["tipo"]], effects.bidx[cat.rows[o[0]]["fixed_commune"]]]
                                        for o in options]), rng, guided_power)
            if i is None:
                break
        _apply(st, cat, effects, options[i])
    return st, quota, n_ils


def _is_mandatory_type(cat: SlotCatalog, tipo: str) -> bool:
    return any(cat.family_rows[f]["tipo"] == tipo for f in cat.mandatory_families)


def is_admissible(st: _State, cat: SlotCatalog, tipo: str, base: str) -> bool:
    """True se nello stato `st` si può mettere `tipo` in `base`, con le stesse regole del greedy."""
    return _option(st, cat, tipo, base) is not None


# -------------------- Scambi locali --------------------

def improve_by_moves(cat: SlotCatalog, effects, plan: Sequence[str]) -> Tuple[List[str], int]:
    """Sposta di base un mezzo alla volta (stesso tipo, stessa origine, quindi stesse risorse e stesso costo),
    applicando lo spostamento migliore finché la copertura migliora. Restituisce il piano e il numero di spostamenti."""
    plan = list(plan)
    n_moves = 0
    while True:
        counts = np.zeros_like(effects.demand, dtype=int)
        for s in plan:
            r = cat.rows[s]
            counts += effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]
        current = effects.value(counts > 0)
        used = set(plan)

        best_delta, best_move = EPS, None
        for i, s in enumerate(plan):
            r = cat.rows[s]
            if r["is_fixed"] == 1:
                continue
            t, b_now = effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]
            covered_wo = (counts - effects.reach[t, b_now]) > 0
            base_value = effects.value(covered_wo)
            gains = ((effects.reach[t] & ~covered_wo[None]) * effects.demand[None]).sum(axis=(1, 2))
            for b, base in enumerate(effects.bases):
                if b == b_now:
                    continue
                if r["reloc_family"]:
                    new = cat.family_slot.get((r["reloc_family"], base))
                else:
                    new = cat.purchase_slot.get((r["tipo"], base))
                if new is None or new in used:
                    continue
                delta = base_value + float(gains[b]) - current
                if delta > best_delta + EPS:
                    best_delta, best_move = delta, (i, new)
        if best_move is None:
            return plan, n_moves
        plan[best_move[0]] = best_move[1]
        n_moves += 1


def _state_from_plan(cat: SlotCatalog, effects, limits: Limits, plan: Sequence[str]) -> _State:
    """Stato corrispondente a un piano completo, con tutti i mezzi obbligatori già piazzati."""
    res = cat.resources(plan)
    budget = np.inf if limits.budget_total is None else limits.budget_total - res["budget_used"]
    st = _State(limits.doctors_total - res["doctors_used"], limits.nurses_total - res["nurses_used"], budget,
                np.zeros_like(effects.demand, dtype=bool), plan=list(plan))
    placed = {cat.rows[s]["reloc_family"] for s in plan}
    if any(f not in placed for f in cat.mandatory_families):
        raise ValueError("Il piano non contiene tutti i mezzi obbligatori")
    for fam, r in sorted(cat.family_rows.items()):
        if fam not in placed:
            st.existing_left.setdefault(r["tipo"], []).append(fam)
    for s in plan:
        r = cat.rows[s]
        st.covered |= effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]
        if r["is_existing"] == 0:
            st.purchased.add(s)
    return st


def _swap_target(cat: SlotCatalog, tipo: str, base: str, own_family: str, free: Dict[str, List[str]], used: Set[str]) -> Optional[str]:
    """Slot che mette `tipo` in `base` dopo aver tolto un mezzo: la sua stessa famiglia se è di questo tipo,
    poi un mezzo esistente non piazzato, altrimenti un acquisto."""
    families = ([own_family] if own_family and cat.family_rows[own_family]["tipo"] == tipo else []) + free.get(tipo, [])[:1]
    for fam in families:
        sid = cat.family_slot.get((fam, base))
        if sid is not None and sid not in used:
            return sid
    sid = cat.purchase_slot.get((tipo, base))
    return None if sid is None or sid in used else sid


def improve_by_swaps(cat: SlotCatalog, effects, plan: Sequence[str], limits: Limits,
                     criterion: str) -> Tuple[List[str], dict]:
    """Sostituisce un mezzo alla volta con un altro di qualsiasi tipo e base, rispettando medici, infermieri e budget.
    Gli ILS esistenti sono obbligatori e cambiano solo base. Accetta lo scambio che fa guadagnare di più o, a copertura
    uguale, quello che fa risparmiare di più sul budget. Quando nessuno scambio migliora, prova ad aggiungere mezzi con
    le risorse liberate (criterio come il greedy) e ricomincia. Restituisce il piano e i conteggi."""
    use_ratio = criterion == "ratio" and limits.budget_total is not None
    plan = list(plan)
    counts = {"scambi": 0, "cambi_tipo": 0, "cambi_origine": 0, "aggiunte": 0}
    while True:
        st = _state_from_plan(cat, effects, limits, plan)
        reach_count = np.zeros_like(effects.demand, dtype=int)
        for s in plan:
            r = cat.rows[s]
            reach_count += effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]
        current = effects.value(reach_count > 0)
        used = set(plan)

        best_rank, best_swap = (SWAP_TOL, 0.0), None
        for i, s in enumerate(plan):
            r = cat.rows[s]
            if r["is_fixed"] == 1:
                continue
            fam = r["reloc_family"]
            types = [r["tipo"]] if fam in cat.mandatory_families else effects.types
            covered_wo = (reach_count - effects.reach[effects.tidx[r["tipo"]], effects.bidx[r["fixed_commune"]]]) > 0
            base_value = effects.value(covered_wo)
            for tipo in types:
                t = effects.tidx[tipo]
                gains = ((effects.reach[t] & ~covered_wo[None]) * effects.demand[None]).sum(axis=(1, 2))
                deltas = base_value + gains - current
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
                    # a copertura uguale conta il risparmio: copertura e costo migliorano sempre, quindi non ci sono cicli
                    rank = (delta, saving) if delta > SWAP_TOL else (0.0, saving)
                    if rank[0] == 0.0 and saving <= SWAP_MIN_SAVING:
                        continue
                    if best_swap is None or rank > best_rank:
                        best_rank, best_swap = rank, (i, new)
        if best_swap is not None:
            i, new = best_swap
            old_r, new_r = cat.rows[plan[i]], cat.rows[new]
            plan[i] = new
            counts["scambi"] += 1
            counts["cambi_tipo"] += int(old_r["tipo"] != new_r["tipo"])
            counts["cambi_origine"] += int(old_r["is_existing"] != new_r["is_existing"])
            continue
        addition = _best_addition(st, cat, effects, use_ratio)
        if addition is None:
            return plan, counts
        plan.append(addition[0])
        counts["aggiunte"] += 1


# -------------------- Planner completo --------------------

def build_plan(cat: SlotCatalog, effects, limits: Limits, planner: str = cfg.PLANNER_DEFAULT) -> Tuple[List[str], dict]:
    """Piano finale: l'unico punto da cui i confronti ottengono un piano.
      "insieme" (predefinito): greedy per guadagno / costo + scambi anche di tipo;
      "attuale": greedy per guadagno + spostamenti di base, la versione del cancello del 2 nov.
    Il planner si sceglie una volta per tutte, mai scenario per scenario: con un modello non si saprebbe quale piano è migliore.
    Restituisce il piano e {"greedy": piano prima degli scambi, "scambi", "cambi_tipo", "cambi_origine", "aggiunte"}."""
    if planner == "insieme":
        start = greedy_plan(cat, effects, limits, "ratio")
        plan, counts = improve_by_swaps(cat, effects, start, limits, "ratio")
    elif planner == "attuale":
        start = greedy_plan(cat, effects, limits, "gain")
        plan, moves = improve_by_moves(cat, effects, start)
        counts = {"scambi": moves, "cambi_tipo": 0, "cambi_origine": 0, "aggiunte": 0}
    else:
        raise ValueError(f"Planner sconosciuto: {planner}. Possibili: {cfg.PLANNERS}")
    return plan, {"greedy": start, **counts}
