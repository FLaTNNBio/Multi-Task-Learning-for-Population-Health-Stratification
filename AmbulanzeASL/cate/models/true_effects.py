# -*- coding: utf-8 -*-
"""
cate/models/true_effects.py — Effetti veri dal simulatore di copertura (limite superiore dell'approccio CATE).

L'effetto vero di (tipo, base) in uno stato del piano è il numero di chiamate pesate coperte in più
aggiungendo quel mezzo, con la stessa regola di copertura del solver (cate/coverage.py).
"""

from typing import List

import numpy as np

from cate.coverage import CoverageSimulator


class TrueEffects:
    """Precalcola le celle che ogni (tipo, base) copre; poi calcola i guadagni per qualsiasi stato."""

    def __init__(self, sim: CoverageSimulator, types: List[str], bases: List[str]):
        self.sim = sim
        self.types = list(types)
        self.bases = list(bases)
        self.tidx = {t: i for i, t in enumerate(self.types)}
        self.bidx = {b: i for i, b in enumerate(self.bases)}
        self.demand = sim.demand

        # reach[t, b, c, k] = il mezzo t in base b conta come copertura per (comune c, codice k)
        reach = np.zeros((len(self.types), len(self.bases), len(sim.communes), 4), dtype=bool)
        for t, tipo in enumerate(self.types):
            # regola del medico strict: per i codici con medico contano solo i mezzi con medico
            usable = np.ones(4, dtype=bool)
            if sim.params.doctor_cover == "strict" and not sim.has_doctor(tipo):
                usable = ~sim.doc_code_mask
            for b, base in enumerate(self.bases):
                reach[t, b] = sim.vehicle_reach(tipo, base) & usable[None, :]
        self.reach = reach

    def gains(self, covered: np.ndarray) -> np.ndarray:
        """Matrice T × B: chiamate pesate coperte in più aggiungendo (tipo, base) allo stato `covered` (C × 4)."""
        return ((self.reach & ~covered[None, None]) * self.demand[None, None]).sum(axis=(2, 3))

    def value(self, covered: np.ndarray) -> float:
        """Chiamate pesate coperte nello stato `covered`."""
        return float((self.demand * covered).sum())
