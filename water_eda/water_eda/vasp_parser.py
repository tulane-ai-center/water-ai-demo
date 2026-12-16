"""Strict parser for VASP 5+ POSCAR/CONTCAR geometry files.

Supported
    * VASP 5 layout: title, scale, 3 lattice vectors, explicit element symbols,
      element counts, optional "Selective dynamics", Direct or Cartesian mode,
      one coordinate line per atom.  Trailing lines (velocities, etc.) are ignored.
    * A single positive scale factor (applied to lattice vectors and, for
      Cartesian coordinates, to the positions), following VASP's rules.

Rejected with an explanatory message
    * VASP 4 files (no element symbol line), per-axis scale triples, negative
      scale factors (the volume convention), unknown element symbols,
      inconsistent counts, zero-volume lattices, malformed or missing coordinates.

The parser never reads other files from disk (unlike ASE's reader, which can fall
back to sibling OUTCAR/POTCAR files), so it is safe for user uploads.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols

_ELEMENTS = frozenset(chemical_symbols[1:])  # index 0 is the placeholder "X"
_INT_RE = re.compile(r"^[+]?\d+$")
_MIN_VOLUME_A3 = 1e-6


class VaspParseError(ValueError):
    """A structure file could not be parsed; the message gives the cause."""


@dataclass(frozen=True)
class Structure:
    """A parsed periodic structure with stable provenance.

    Coordinates are in file order (0-based internally).  ``frac`` holds fractional
    coordinates and ``cart`` Cartesian coordinates in angstrom, both computed from
    the scaled lattice with the row-vector convention ``cart = frac @ lattice``.
    """

    structure_id: str
    filename: str
    title: str
    source: str  # "sample" or "upload"
    lattice: np.ndarray  # (3, 3) rows are lattice vectors, angstrom (scale applied)
    symbols: tuple  # element symbol per atom, file order
    frac: np.ndarray  # (N, 3)
    cart: np.ndarray  # (N, 3), angstrom
    coord_mode: str  # "Direct" or "Cartesian", as supplied
    selective_dynamics: bool
    scale: float
    content_sha256: str
    compound: str | None = None  # display label from a manifest, if supplied

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def length_unit(self) -> str:
        return "angstrom"

    @property
    def element_counts(self) -> "OrderedDict[str, int]":
        counts: OrderedDict[str, int] = OrderedDict()
        for sym in self.symbols:
            counts[sym] = counts.get(sym, 0) + 1
        return counts

    @property
    def display_formula(self) -> str:
        """Manifest compound label if available, otherwise a Hill-style formula."""
        if self.compound:
            return self.compound
        return hill_formula(self.element_counts)

    def indices_of(self, element: str) -> np.ndarray:
        """0-based indices of atoms with the given element symbol."""
        return np.array([i for i, s in enumerate(self.symbols) if s == element], dtype=int)


def hill_formula(counts) -> str:
    """Hill-convention formula: C first, then H, then alphabetical (no C: all alphabetical)."""
    keys = list(counts)
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else []) + sorted(k for k in keys if k not in ("C", "H"))
    else:
        order = sorted(keys)
    parts = []
    for k in order:
        n = counts[k]
        parts.append(k if n == 1 else f"{k}{n}")
    return "".join(parts)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _to_float(token: str, what: str, line_no: int) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise VaspParseError(f"line {line_no}: {what} '{token}' is not a number") from exc
    if not math.isfinite(value):
        raise VaspParseError(f"line {line_no}: {what} '{token}' is not finite")
    return value


def parse_vasp_text(
    text: str,
    *,
    filename: str,
    structure_id: str,
    source: str = "upload",
    compound: str | None = None,
) -> Structure:
    """Parse the text of a VASP 5 POSCAR/CONTCAR file.

    Raises ``VaspParseError`` with a human-readable cause on any unsupported or
    invalid input.
    """
    if "\x00" in text:
        raise VaspParseError("file contains NUL bytes and does not look like a text POSCAR/CONTCAR")
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    if len(lines) < 8:
        raise VaspParseError(
            f"file has {len(lines)} lines; a VASP 5 POSCAR/CONTCAR needs at least 8 header lines"
        )

    title = lines[0].strip()

    # --- scale factor -------------------------------------------------------
    scale_tokens = lines[1].split()
    if not scale_tokens:
        raise VaspParseError("line 2: scale factor is missing")
    if len(scale_tokens) > 1 and not scale_tokens[1].startswith(("!", "#")):
        raise VaspParseError(
            "line 2: per-axis scale factors (three values) are not supported; use one scale factor"
        )
    scale = _to_float(scale_tokens[0], "scale factor", 2)
    if scale < 0:
        raise VaspParseError(
            "line 2: negative scale factors (cell-volume convention) are not supported"
        )
    if scale == 0:
        raise VaspParseError("line 2: scale factor must be positive")

    # --- lattice ------------------------------------------------------------
    lattice_rows = []
    for k in range(3):
        line_no = 3 + k
        tokens = lines[2 + k].split()
        if len(tokens) < 3:
            raise VaspParseError(f"line {line_no}: lattice vector needs three components")
        lattice_rows.append([_to_float(t, "lattice component", line_no) for t in tokens[:3]])
    lattice = np.array(lattice_rows, dtype=float)
    volume = abs(float(np.linalg.det(lattice)))
    if volume < _MIN_VOLUME_A3:
        raise VaspParseError("lattice vectors are linearly dependent (zero cell volume): invalid lattice")
    cell = lattice * scale

    # --- element symbols and counts ----------------------------------------
    sym_tokens = lines[5].split()
    if not sym_tokens:
        raise VaspParseError("line 6: element symbol line is empty")
    if all(_INT_RE.match(t) for t in sym_tokens):
        raise VaspParseError(
            "line 6: looks like a VASP 4 file (no element symbols); only VASP 5+ explicit-symbol files are supported"
        )
    symbols_unique: list[str] = []
    for tok in sym_tokens:
        # Tolerate POTCAR-style suffixes such as "Mg_pv" or hashed "Na_pv/6a2f".
        elem = tok.split("/")[0].split("_")[0]
        if elem not in _ELEMENTS:
            raise VaspParseError(f"line 6: '{tok}' is not a recognised element symbol")
        if elem in symbols_unique:
            raise VaspParseError(f"line 6: element '{elem}' is listed more than once")
        symbols_unique.append(elem)

    count_tokens = lines[6].split()
    if len(count_tokens) < len(symbols_unique):
        raise VaspParseError(
            f"line 7: {len(symbols_unique)} element symbols but {len(count_tokens)} counts"
        )
    count_tokens = count_tokens[: len(symbols_unique)]
    counts = []
    for tok in count_tokens:
        if not _INT_RE.match(tok) or int(tok) < 1:
            raise VaspParseError(f"line 7: atom count '{tok}' must be a positive integer")
        counts.append(int(tok))

    symbols: list[str] = []
    for elem, n in zip(symbols_unique, counts):
        symbols.extend([elem] * n)
    n_atoms = len(symbols)

    # --- coordinate mode and coordinates -----------------------------------
    idx = 7
    selective = lines[idx].strip()[:1].lower() == "s"
    if selective:
        idx += 1
        if idx >= len(lines):
            raise VaspParseError("file ends before the coordinate mode line")
    mode_char = lines[idx].strip()[:1].lower()
    if mode_char == "d":
        coord_mode = "Direct"
    elif mode_char in ("c", "k"):
        coord_mode = "Cartesian"
    else:
        raise VaspParseError(
            f"line {idx + 1}: coordinate mode must be Direct or Cartesian, found '{lines[idx].strip()}'"
        )

    first = idx + 1
    available = len(lines) - first
    if available < n_atoms:
        raise VaspParseError(
            f"expected {n_atoms} coordinate lines after line {idx + 1}, found {max(available, 0)}"
        )
    coords = np.empty((n_atoms, 3), dtype=float)
    for i in range(n_atoms):
        line_no = first + i + 1
        tokens = lines[first + i].split()
        if len(tokens) < 3:
            raise VaspParseError(f"line {line_no}: coordinate line needs three components")
        coords[i] = [_to_float(t, "coordinate", line_no) for t in tokens[:3]]

    if coord_mode == "Direct":
        frac = coords
        cart = frac @ cell
    else:
        cart = coords * scale
        frac = cart @ np.linalg.inv(cell)

    return Structure(
        structure_id=structure_id,
        filename=filename,
        title=title,
        source=source,
        lattice=cell,
        symbols=tuple(symbols),
        frac=frac,
        cart=cart,
        coord_mode=coord_mode,
        selective_dynamics=selective,
        scale=scale,
        content_sha256=content_hash(text),
        compound=compound,
    )
