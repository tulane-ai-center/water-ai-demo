"""Periodic (minimum-image) geometry for triclinic cells.

Conventions
    * ``lattice`` is a (3, 3) array whose rows are the lattice vectors (angstrom).
    * Cartesian = fractional @ lattice (row-vector convention).
    * A displacement from atom a to atom b is ``(f_b - f_a + n) @ lattice`` for an
      integer translation ``n``.  The minimum-image displacement is the one with the
      smallest Cartesian length over all integer ``n``.

Component-wise rounding of fractional differences is *not* sufficient for skewed
cells, so the search below enumerates a bounded set of translations derived from
the reciprocal lattice, which is exact: any translation giving a vector of length
R has fractional components bounded by R times the norm of the matching column of
inv(lattice).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# Maximum number of (pair, translation) combinations evaluated at once.
_CHUNK_ELEMENTS = 2_000_000


@lru_cache(maxsize=256)
def _shift_grid_cached(key: bytes, shape: tuple, radius_key: float) -> np.ndarray:
    lattice = np.frombuffer(key, dtype=float).reshape(shape)
    return _build_shift_grid(lattice, radius_key)


def _build_shift_grid(lattice: np.ndarray, radius: float) -> np.ndarray:
    inv = np.linalg.inv(lattice)
    col_norms = np.linalg.norm(inv, axis=0)  # |frac_k| <= |v| * col_norms[k]
    bounds = [int(math.ceil(radius * c)) + 1 for c in col_norms]
    axes = [np.arange(-b, b + 1) for b in bounds]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid.astype(float)


def shift_grid(lattice: np.ndarray, radius: float) -> np.ndarray:
    """Integer translations (S, 3) that cover every image within ``radius`` of
    a fractional displacement whose wrapped components lie in [-0.5, 0.5]."""
    lattice = np.ascontiguousarray(lattice, dtype=float)
    return _shift_grid_cached(lattice.tobytes(), lattice.shape, float(radius))


def wrap_fractional(frac: np.ndarray) -> np.ndarray:
    """Map fractional coordinates into [0, 1)."""
    return frac - np.floor(frac)


def min_image_matrix(lattice: np.ndarray, frac_a: np.ndarray, frac_b: np.ndarray):
    """Minimum-image displacements from every atom in ``frac_a`` to every atom in ``frac_b``.

    Returns
        vec   (A, B, 3)  Cartesian displacement a -> b (angstrom)
        dist  (A, B)     length of ``vec``
        shift (A, B, 3)  integer translation n such that vec = (f_b - f_a + n) @ lattice
    """
    frac_a = np.asarray(frac_a, dtype=float).reshape(-1, 3)
    frac_b = np.asarray(frac_b, dtype=float).reshape(-1, 3)
    na, nb = len(frac_a), len(frac_b)
    vec = np.zeros((na, nb, 3))
    dist = np.zeros((na, nb))
    shift = np.zeros((na, nb, 3))
    if na == 0 or nb == 0:
        return vec, dist, shift

    d = frac_b[None, :, :] - frac_a[:, None, :]
    base = -np.round(d)
    dw = d + base  # components in [-0.5, 0.5]
    r_upper = np.linalg.norm(dw @ lattice, axis=-1)
    grid = shift_grid(lattice, float(r_upper.max()))
    per_row = max(1, _CHUNK_ELEMENTS // (nb * len(grid) * 3))

    for start in range(0, na, per_row):
        stop = min(na, start + per_row)
        cand_frac = dw[start:stop, :, None, :] + grid[None, None, :, :]  # (a, B, S, 3)
        cand_cart = cand_frac @ lattice
        norm2 = np.einsum("abni,abni->abn", cand_cart, cand_cart)
        k = np.argmin(norm2, axis=-1)  # (a, B)
        ii, jj = np.indices(k.shape)
        best_cart = cand_cart[ii, jj, k]
        vec[start:stop] = best_cart
        dist[start:stop] = np.sqrt(norm2[ii, jj, k])
        shift[start:stop] = base[start:stop] + grid[k]
    return vec, dist, shift


def min_image_pair(lattice: np.ndarray, frac_a, frac_b):
    """Minimum-image displacement between two single atoms: (vec (3,), dist, shift (3,))."""
    vec, dist, shift = min_image_matrix(lattice, np.reshape(frac_a, (1, 3)), np.reshape(frac_b, (1, 3)))
    return vec[0, 0], float(dist[0, 0]), shift[0, 0].astype(int)


def images_within(lattice: np.ndarray, frac_a, frac_b: np.ndarray, radius: float):
    """All periodic images of every atom in ``frac_b`` lying within ``radius`` of a single
    atom at ``frac_a``.

    Returns (index (M,), shift (M, 3) int, vec (M, 3) Cartesian a -> image, dist (M,)).
    Each row is a distinct (atom, translation) pair; the zero-translation image of an
    atom coinciding with ``frac_a`` (distance 0) is included, so callers must exclude
    their own atoms explicitly.
    """
    frac_b = np.asarray(frac_b, dtype=float).reshape(-1, 3)
    d = frac_b - np.reshape(frac_a, (1, 3))
    base = -np.round(d)
    dw = d + base
    grid = shift_grid(lattice, float(radius))
    cand_cart = (dw[:, None, :] + grid[None, :, :]) @ lattice  # (N, S, 3)
    dist = np.linalg.norm(cand_cart, axis=-1)
    atom_idx, grid_idx = np.nonzero(dist <= radius + 1e-12)
    shift = (base[atom_idx] + grid[grid_idx]).astype(int)
    vec = cand_cart[atom_idx, grid_idx]
    return atom_idx, shift, vec, dist[atom_idx, grid_idx]


def angle_deg(v1, v2) -> float:
    """Angle between two Cartesian vectors in degrees; the cosine is clamped to [-1, 1]."""
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0.0:
        return float("nan")
    cos = float(np.dot(v1, v2) / n)
    cos = min(1.0, max(-1.0, cos))
    return math.degrees(math.acos(cos))


def aligned_planar_coordinates(v_short, v_long):
    """Place O at the origin, the short O-H vector on +X and the long one in the +Y half-plane.

    Returns two 2D points (short_xy, long_xy).  Lengths and the O-H-O angle are preserved
    exactly because the construction is an isometry of the plane spanned by the two vectors.
    """
    v_short = np.asarray(v_short, dtype=float)
    v_long = np.asarray(v_long, dtype=float)
    ls = float(np.linalg.norm(v_short))
    if ls == 0.0:
        raise ValueError("zero-length O-H vector cannot define an alignment axis")
    u = v_short / ls
    x_long = float(np.dot(v_long, u))
    y_long = float(np.sqrt(max(np.dot(v_long, v_long) - x_long * x_long, 0.0)))
    return np.array([ls, 0.0]), np.array([x_long, y_long])
