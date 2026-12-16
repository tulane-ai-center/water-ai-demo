"""Periodic geometry: minimum-image search, images, angles and alignment."""

import itertools
import math

import numpy as np
import pytest

from water_eda.geometry import (
    aligned_planar_coordinates,
    angle_deg,
    images_within,
    min_image_matrix,
    min_image_pair,
)
from poscar_helpers import water_positions


def brute_force_min_image(lattice, fa, fb, span=4):
    best = None
    d = np.asarray(fb) - np.asarray(fa)
    for n in itertools.product(range(-span, span + 1), repeat=3):
        v = (d + np.array(n)) @ lattice
        length = np.linalg.norm(v)
        if best is None or length < best[0] - 1e-12:
            best = (length, v)
    return best


def test_known_water_geometry_in_cubic_cell():
    cell = np.eye(3) * 10.0
    o, h1, h2 = water_positions([5, 5, 5], angle_deg=104.52, oh=0.9572)
    frac = lambda c: np.asarray(c) / 10.0
    v1, d1, _ = min_image_pair(cell, frac(o), frac(h1))
    v2, d2, _ = min_image_pair(cell, frac(o), frac(h2))
    assert d1 == pytest.approx(0.9572, abs=1e-12)
    assert d2 == pytest.approx(0.9572, abs=1e-12)
    assert angle_deg(v1, v2) == pytest.approx(104.52, abs=1e-10)


def test_rotation_and_translation_leave_descriptors_unchanged():
    rng = np.random.default_rng(7)
    cell = np.array([[11.0, 0.0, 0.0], [1.3, 9.5, 0.0], [0.7, 2.1, 12.2]])
    o, h1, h2 = water_positions([3.0, 4.0, 5.0], angle_deg=103.0, oh=0.99)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = rng.uniform(-20, 20, size=3)
    inv = np.linalg.inv(cell)
    ref = None
    for transform in [lambda x: x, lambda x: (x - [3, 4, 5]) @ q.T + shift]:
        pts = [transform(p) for p in (o, h1, h2)]
        frac = [np.asarray(p) @ inv for p in pts]
        v1, d1, _ = min_image_pair(cell, frac[0], frac[1])
        v2, d2, _ = min_image_pair(cell, frac[0], frac[2])
        result = (d1, d2, angle_deg(v1, v2))
        if ref is None:
            ref = result
        else:
            assert result[0] == pytest.approx(ref[0], abs=1e-9)
            assert result[1] == pytest.approx(ref[1], abs=1e-9)
            assert result[2] == pytest.approx(ref[2], abs=1e-9)


def test_water_split_across_boundary_uses_minimum_image():
    cell = np.eye(3) * 10.0
    o = np.array([0.1, 5.0, 5.0])
    h = np.array([9.6, 5.0, 5.0])  # 0.5 A through the boundary, 9.5 A direct
    vec, dist, shift = min_image_pair(cell, o / 10, h / 10)
    assert dist == pytest.approx(0.5, abs=1e-12)
    assert vec[0] == pytest.approx(-0.5, abs=1e-12)
    assert np.any(shift != 0)


def test_non_orthogonal_cell_matches_brute_force():
    rng = np.random.default_rng(42)
    for _ in range(40):
        lattice = rng.uniform(-1, 1, size=(3, 3)) * 6.0
        lattice[0] += np.array([9.0, 0, 0])
        lattice[1] += np.array([0, 9.0, 0])
        lattice[2] += np.array([0, 0, 9.0])
        if abs(np.linalg.det(lattice)) < 50:
            continue
        fa = rng.uniform(0, 1, size=3)
        fb = rng.uniform(0, 1, size=3)
        vec, dist, _ = min_image_pair(lattice, fa, fb)
        bf_len, _ = brute_force_min_image(lattice, fa, fb, span=5)
        assert dist == pytest.approx(bf_len, abs=1e-10)
        assert np.linalg.norm(vec) == pytest.approx(dist, abs=1e-12)


def test_skewed_cell_where_componentwise_rounding_fails():
    # Strongly sheared cell: rounding each fractional component independently gives
    # a longer vector than the true minimum image.
    lattice = np.array([[5.0, 0.0, 0.0], [4.9, 1.0, 0.0], [0.0, 0.0, 8.0]])
    fa = np.array([0.0, 0.0, 0.5])
    fb = np.array([0.95, 0.05, 0.5])
    naive = (fb - fa - np.round(fb - fa)) @ lattice
    vec, dist, _ = min_image_pair(lattice, fa, fb)
    bf_len, _ = brute_force_min_image(lattice, fa, fb, span=5)
    assert dist == pytest.approx(bf_len, abs=1e-10)
    assert dist <= np.linalg.norm(naive) + 1e-12


def test_min_image_matrix_matches_pairwise():
    rng = np.random.default_rng(3)
    lattice = np.array([[6.0, 0, 0], [2.0, 5.5, 0], [1.0, 1.5, 7.0]])
    fa = rng.uniform(size=(4, 3))
    fb = rng.uniform(size=(6, 3))
    vec, dist, shift = min_image_matrix(lattice, fa, fb)
    for i in range(4):
        for j in range(6):
            v, d, n = min_image_pair(lattice, fa[i], fb[j])
            assert dist[i, j] == pytest.approx(d, abs=1e-12)
            assert np.allclose(vec[i, j], v)


def test_images_within_radius_counts_distinct_translations():
    lattice = np.eye(3) * 3.0
    frac_b = np.array([[0.0, 0.0, 0.0]])  # one atom: its images lie on a 3 A lattice
    idx, shifts, vecs, dists = images_within(lattice, np.array([0.0, 0.0, 0.0]), frac_b, 3.01)
    # Images at distance 0 (self), 6 face neighbours at 3.0 A.
    assert sorted(np.round(dists, 6).tolist()) == [0.0] + [3.0] * 6
    assert len({tuple(s) for s in shifts}) == len(shifts)


def test_images_within_matches_brute_force_in_triclinic_cell():
    rng = np.random.default_rng(11)
    lattice = np.array([[7.0, 0.0, 0.0], [2.5, 6.0, 0.0], [1.5, 1.0, 5.0]])
    frac_b = rng.uniform(size=(5, 3))
    fa = rng.uniform(size=3)
    radius = 4.0
    idx, shifts, _, dists = images_within(lattice, fa, frac_b, radius)
    found = {(int(a), tuple(int(x) for x in n)) for a, n in zip(idx, shifts)}
    expected = set()
    for j in range(len(frac_b)):
        for n in itertools.product(range(-4, 5), repeat=3):
            v = (frac_b[j] + np.array(n) - fa) @ lattice
            if np.linalg.norm(v) <= radius:
                expected.add((j, tuple(n)))
    assert found == expected


def test_angle_is_clamped_for_parallel_vectors():
    v = np.array([0.3, 0.4, 0.5])
    # acos near 1 limits precision to ~1e-6 deg; the cosine is clamped, so no NaN.
    assert angle_deg(v, 2.0 * v) == pytest.approx(0.0, abs=1e-5)
    assert angle_deg(v, -v) == pytest.approx(180.0, abs=1e-5)


def test_aligned_coordinates_preserve_lengths_and_angle():
    rng = np.random.default_rng(5)
    for _ in range(20):
        vs, vl = rng.normal(size=3), rng.normal(size=3)
        short_xy, long_xy = aligned_planar_coordinates(vs, vl)
        assert short_xy[1] == 0.0 and short_xy[0] == pytest.approx(np.linalg.norm(vs))
        assert long_xy[1] >= 0.0
        assert np.linalg.norm(long_xy) == pytest.approx(np.linalg.norm(vl), abs=1e-12)
        ang_before = math.acos(np.clip(np.dot(vs, vl) / np.linalg.norm(vs) / np.linalg.norm(vl), -1, 1))
        ang_after = math.acos(np.clip(np.dot(short_xy, long_xy) / np.linalg.norm(short_xy) / np.linalg.norm(long_xy), -1, 1))
        assert ang_after == pytest.approx(ang_before, abs=1e-10)


def test_zero_length_alignment_axis_is_rejected():
    with pytest.raises(ValueError):
        aligned_planar_coordinates([0, 0, 0], [1, 0, 0])
