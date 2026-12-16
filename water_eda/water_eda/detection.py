"""Heuristic H2O site detection from geometry alone.

Rules (defaults from the specification):
  1. Each hydrogen is assigned to its nearest oxygen under periodic boundary
     conditions if that distance lies in [oh_min_A, oh_max_A] (inclusive).
  2. A hydrogen is *ambiguous* if a second oxygen also lies inside the window and is
     less than ``ambiguity_A`` farther away than the nearest one.  Ambiguous hydrogens
     are not assigned to any oxygen, and every oxygen involved is rejected.
  3. An oxygen is an H2O site only if exactly two hydrogens are assigned to it, none of
     its candidate hydrogens is ambiguous, and no hydrogen whose nearest oxygen it is
     falls outside the window ("out-of-range bond").

This is a geometry-only heuristic.  It does not establish intact water versus
hydroxide or shared-proton environments.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .geometry import min_image_matrix
from .vasp_parser import Structure


@dataclass(frozen=True)
class DetectionSettings:
    oh_min_A: float = 0.85
    oh_max_A: float = 1.20
    ambiguity_A: float = 0.05
    neighbor_radius_A: float = 4.0

    def __post_init__(self):
        for name in ("oh_min_A", "oh_max_A", "ambiguity_A", "neighbor_radius_A"):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.oh_min_A <= 0:
            raise ValueError("oh_min_A must be positive")
        if self.oh_max_A <= self.oh_min_A:
            raise ValueError("oh_max_A must be greater than oh_min_A")
        if self.ambiguity_A < 0:
            raise ValueError("ambiguity_A must be non-negative")
        if self.neighbor_radius_A <= 0:
            raise ValueError("neighbor_radius_A must be positive")


@dataclass(frozen=True)
class WaterSite:
    oxygen: int  # 0-based atom index
    hydrogens: tuple  # two 0-based indices, ascending


@dataclass
class DetectionResult:
    waters: list = field(default_factory=list)
    h_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    o_table: pd.DataFrame = field(default_factory=pd.DataFrame)


def detect_waters(structure: Structure, settings: DetectionSettings) -> DetectionResult:
    lattice = structure.lattice
    o_idx = structure.indices_of("O")
    h_idx = structure.indices_of("H")
    h_rows: list[dict] = []
    o_rows: list[dict] = []

    if len(o_idx) == 0 or len(h_idx) == 0:
        h_table = pd.DataFrame(h_rows)
        o_table = pd.DataFrame([
            {"oxygen_atom_index": int(o) + 1, "n_assigned_H": 0, "assigned_H_atom_indices": "",
             "status": "rejected", "reason": "no_hydrogen_in_structure"}
            for o in o_idx
        ])
        return DetectionResult([], h_table, o_table)

    _, dist, _ = min_image_matrix(lattice, structure.frac[h_idx], structure.frac[o_idx])
    n_o = len(o_idx)

    assigned_to: dict[int, int] = {}  # local H position -> local O position
    flagged_o: set[int] = set()  # local O positions involved in an ambiguous hydrogen
    out_of_range_nearest: dict[int, int] = {}  # local O position -> count of H it is nearest to

    for hp, h in enumerate(h_idx):
        d = dist[hp]
        order = np.argsort(d, kind="stable")
        j1 = int(order[0])
        d1 = float(d[j1])
        in_window = np.flatnonzero((d >= settings.oh_min_A) & (d <= settings.oh_max_A))
        n_candidates = int(len(in_window))
        d2_idx = int(order[1]) if n_o > 1 else None
        d2 = float(d[d2_idx]) if d2_idx is not None else float("nan")

        if not (settings.oh_min_A <= d1 <= settings.oh_max_A):
            status = "out_of_window"
            assigned = None
            out_of_range_nearest[j1] = out_of_range_nearest.get(j1, 0) + 1
        else:
            close = [int(j) for j in in_window if j != j1 and d[j] - d1 < settings.ambiguity_A]
            if close:
                status = "ambiguous"
                assigned = None
                flagged_o.update([j1, *close])
            else:
                status = "assigned"
                assigned = j1
                assigned_to[hp] = j1

        h_rows.append({
            "hydrogen_atom_index": int(h) + 1,
            "nearest_oxygen_atom_index": int(o_idx[j1]) + 1,
            "nearest_oh_A": d1,
            "second_oxygen_atom_index": int(o_idx[d2_idx]) + 1 if d2_idx is not None else None,
            "second_oh_A": d2,
            "n_oxygens_in_window": n_candidates,
            "status": status,
            "assigned_oxygen_atom_index": int(o_idx[assigned]) + 1 if assigned is not None else None,
        })

    waters: list[WaterSite] = []
    claimed_h: set[int] = set()
    for op, o in enumerate(o_idx):
        hs = sorted(int(h_idx[hp]) for hp, oo in assigned_to.items() if oo == op)
        if op in flagged_o:
            reason = "ambiguous_proton"
        elif out_of_range_nearest.get(op, 0):
            reason = "out_of_window_H"
        elif len(hs) != 2:
            reason = f"{len(hs)}_assigned_H"
        else:
            reason = ""
        is_water = reason == ""
        if is_water:
            for h in hs:
                if h in claimed_h:  # cannot happen with nearest-oxygen assignment; guard anyway
                    raise RuntimeError(f"hydrogen {h + 1} assigned to two waters")
                claimed_h.add(h)
            waters.append(WaterSite(oxygen=int(o), hydrogens=(hs[0], hs[1])))
        o_rows.append({
            "oxygen_atom_index": int(o) + 1,
            "n_assigned_H": len(hs),
            "assigned_H_atom_indices": " ".join(str(h + 1) for h in hs),
            "status": "H2O" if is_water else "rejected",
            "reason": "" if is_water else reason,
        })

    return DetectionResult(
        waters=waters,
        h_table=pd.DataFrame(h_rows),
        o_table=pd.DataFrame(o_rows),
    )
