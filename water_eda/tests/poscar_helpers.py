"""Helpers for writing small synthetic POSCAR texts in tests."""

from __future__ import annotations

import numpy as np


def make_poscar(
    cell,
    atoms,
    *,
    mode: str = "Direct",
    scale: float = 1.0,
    title: str = "test structure",
    selective: bool = False,
) -> str:
    """Build a VASP 5 POSCAR string.

    ``atoms`` is a list of (symbol, (x, y, z)).  Atoms are grouped by symbol in order of
    first appearance, which is also the file order used for atom indices.  Coordinates
    are fractional for mode 'Direct' and Cartesian (in the scaled frame) for 'Cartesian'.
    """
    order: list[str] = []
    for sym, _ in atoms:
        if sym not in order:
            order.append(sym)
    grouped = []
    for sym in order:
        grouped.extend((s, c) for s, c in atoms if s == sym)
    cell = np.asarray(cell, dtype=float)
    lines = [title, f"{scale:.10f}"]
    lines += [" ".join(f"{x:.10f}" for x in row) for row in cell]
    lines.append(" ".join(order))
    lines.append(" ".join(str(sum(1 for s, _ in atoms if s == sym)) for sym in order))
    if selective:
        lines.append("Selective dynamics")
    lines.append(mode)
    for _, c in grouped:
        row = " ".join(f"{x:.10f}" for x in c)
        lines.append(row + (" T T T" if selective else ""))
    return "\n".join(lines) + "\n"


def water_positions(o, angle_deg=104.52, oh=0.9572, direction=(1.0, 0.0, 0.0), plane=(0.0, 1.0, 0.0)):
    """Cartesian O, H1, H2 for an ideal water with the given bond length and angle."""
    o = np.asarray(o, dtype=float)
    d1 = np.asarray(direction, dtype=float)
    d1 = d1 / np.linalg.norm(d1)
    p = np.asarray(plane, dtype=float)
    p = p - np.dot(p, d1) * d1
    p = p / np.linalg.norm(p)
    t = np.radians(angle_deg)
    d2 = np.cos(t) * d1 + np.sin(t) * p
    return o, o + oh * d1, o + oh * d2
