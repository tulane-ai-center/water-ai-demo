"""Acceptance checks on the supplied synthetic dataset.

The reference CSV is used *only* here, as an independent oracle.  The application
itself never reads it.
"""

import itertools
import shutil

import numpy as np
import pandas as pd
import pytest

from water_eda.analysis import run_analysis, summarize, verify_manifest
from water_eda.detection import DetectionSettings
from water_eda.features import local_environment
from water_eda.loading import load_sample
from conftest import SAMPLE_DIR

SETTINGS = DetectionSettings()


@pytest.fixture(scope="module")
def sample():
    loaded = load_sample(SAMPLE_DIR)
    assert loaded.errors == []
    return loaded


@pytest.fixture(scope="module")
def analysis(sample):
    return run_analysis(sample.structures, SETTINGS)


@pytest.fixture(scope="module")
def reference():
    return pd.read_csv(SAMPLE_DIR / "reference_geometry.csv")


def test_ten_structures_and_396_atoms(sample):
    assert len(sample.structures) == 10
    assert sum(s.n_atoms for s in sample.structures) == 396


def test_totals_and_per_structure_counts(analysis):
    assert len(analysis.water_df) == 112
    assert len(analysis.bond_df) == 224
    counts = analysis.structure_table.set_index("structure_id")["n_waters"].to_dict()
    assert all(counts[f"S{i:02d}"] == 12 for i in range(1, 9))
    assert counts["S09"] == 8 and counts["S10"] == 8


def test_boundary_crossing_totals(analysis):
    assert int(analysis.water_df["crosses_boundary"].sum()) == 12
    per = analysis.water_df.groupby("structure_id")["crosses_boundary"].sum()
    assert (per >= 1).all()


def test_hydrogen_indices_unique_and_distinct_per_water(analysis):
    for sid, sub in analysis.water_df.groupby("structure_id"):
        hs = pd.concat([sub.hydrogen_1_atom_index, sub.hydrogen_2_atom_index])
        assert hs.is_unique, sid
        assert (sub.hydrogen_1_atom_index != sub.hydrogen_2_atom_index).all()


def test_bond_invariants(analysis):
    w = analysis.water_df
    assert (w.oh_short_A <= w.oh_long_A).all()
    assert w.hoh_deg.between(0, 180).all() and np.isfinite(w.hoh_deg).all()
    b = analysis.bond_df
    assert b.bond_length_A.between(0.85, 1.20).all()


def test_detection_has_no_rejections_or_ambiguities_in_sample(analysis):
    st = analysis.structure_table
    assert (st.n_rejected_O_sites == 0).all()
    assert (st.n_ambiguous_H == 0).all()
    assert (st.n_out_of_window_H == 0).all()


def test_manifest_counts_verified(sample, analysis):
    checks = verify_manifest(sample.structures, analysis, sample.manifest)
    assert not checks.empty
    assert checks["pass"].all(), checks[~checks["pass"]]


def test_matches_reference_csv_row_for_row(analysis, reference):
    m = reference.merge(
        analysis.water_df, on=["structure_id", "oxygen_atom_index"],
        suffixes=("_ref", "_app"), how="outer", indicator=True,
    )
    assert (m["_merge"] == "both").all(), "water sets differ"
    assert len(m) == 112
    assert (m.water_id_ref == m.water_id_app).all()
    assert (m.hydrogen_1_atom_index_ref == m.hydrogen_1_atom_index_app).all()
    assert (m.hydrogen_2_atom_index_ref == m.hydrogen_2_atom_index_app).all()
    assert (m.crosses_boundary_ref.astype(int) == m.crosses_boundary_app.astype(int)).all()
    assert np.max(np.abs(m.oh_short_A_ref - m.oh_short_A_app)) <= 1e-5
    assert np.max(np.abs(m.oh_long_A_ref - m.oh_long_A_app)) <= 1e-5
    assert np.max(np.abs(m.hoh_deg_ref - m.hoh_deg_app)) <= 1e-3
    assert np.max(np.abs(m.nearest_metal_O_A_ref - m.nearest_metal_O_A_app)) <= 1e-5
    assert np.max(np.abs(m.nearest_halide_H_A_ref - m.nearest_halide_H_A_app)) <= 1e-5


def test_bond_table_matches_reference_lengths(analysis, reference):
    ref_long = reference.set_index(["structure_id", "oxygen_atom_index"])
    b = analysis.bond_df
    short = b[b.bond_rank == 1].set_index(["structure_id", "oxygen_atom_index"])
    longb = b[b.bond_rank == 2].set_index(["structure_id", "oxygen_atom_index"])
    assert np.max(np.abs(short.bond_length_A.values - ref_long.loc[short.index].oh_short_A.values)) <= 1e-5
    assert np.max(np.abs(longb.bond_length_A.values - ref_long.loc[longb.index].oh_long_A.values)) <= 1e-5


def test_neighbor_counts_match_independent_brute_force(sample, analysis):
    """Brute force over a wide translation range, independent of the grid search."""
    radius = SETTINGS.neighbor_radius_A
    checked = 0
    for s in sample.structures[:3]:
        lattice = s.lattice
        frac = s.frac
        for _, row in analysis.water_df[analysis.water_df.structure_id == s.structure_id].iterrows():
            o = row.oxygen_atom_index - 1
            central = {o, row.hydrogen_1_atom_index - 1, row.hydrogen_2_atom_index - 1}
            count = 0
            for j in range(s.n_atoms):
                for n in itertools.product(range(-2, 3), repeat=3):
                    if j == o and n == (0, 0, 0):
                        continue
                    if j in central:
                        continue
                    v = (frac[j] + np.array(n) - frac[o]) @ lattice
                    if np.linalg.norm(v) <= radius:
                        count += 1
            assert row.local_neighbor_count == count, (s.structure_id, o)
            checked += 1
    assert checked == 36


def test_nearest_metal_and_halide_are_reported_with_identity(analysis):
    w = analysis.water_df
    assert w.nearest_metal_element.isin(["Mg", "Ca", "Sr", "Zn"]).all()
    assert w.nearest_halide_element.isin(["Cl", "Br", "I"]).all()
    assert w.nearest_metal_atom_index.notna().all()


def test_summary_statistics_match_pandas(analysis):
    s = summarize(analysis.water_df, "oh_mean_A", "structure_id")
    s1 = analysis.water_df[analysis.water_df.structure_id == "S01"].oh_mean_A
    row = s[s.structure_id == "S01"].iloc[0]
    assert row.n == 12
    assert row["mean"] == pytest.approx(s1.mean())
    assert row["sd"] == pytest.approx(s1.std(ddof=1))
    assert row["iqr"] == pytest.approx(s1.quantile(0.75) - s1.quantile(0.25))


def test_local_environment_central_bonds_are_ordinary_length(sample, analysis):
    row = analysis.water_df[analysis.water_df.crosses_boundary].iloc[0]
    s = next(x for x in sample.structures if x.structure_id == row.structure_id)
    env, contacts = local_environment(
        s, row.oxygen_atom_index - 1,
        [row.hydrogen_1_atom_index - 1, row.hydrogen_2_atom_index - 1],
        4.0,
    )
    central_h = env[env.role == "central_H"]
    assert np.allclose(sorted(central_h.distance_A.values), sorted([row.oh_short_A, row.oh_long_A]), atol=1e-9)
    assert (env.distance_A[env.role == "neighbor"] <= 4.0 + 1e-9).all()
    assert (env.role == "neighbor").sum() == row.local_neighbor_count


def test_changed_coordinates_change_results(tmp_path):
    """Moving one hydrogen must propagate into the output (no cached reference answers)."""
    work = tmp_path / "synthetic"
    shutil.copytree(SAMPLE_DIR, work)
    target = work / "structures" / "S09_ZnCl2_4H2O.vasp"
    lines = target.read_text().splitlines()
    # Coordinates start at line index 8. Atom order: Zn(2) Cl(4) O(8) H(16).
    # 1-based atom 15 is the first hydrogen, bonded to O007 (water S09:O007).
    h_line = 8 + 15 - 1
    x, y, z = map(float, lines[h_line].split())
    lines[h_line] = f"{x + 0.05:.10f} {y:.10f} {z:.10f}"
    target.write_text("\n".join(lines) + "\n")

    base = run_analysis(load_sample(SAMPLE_DIR).structures, SETTINGS).water_df.set_index("water_id")
    changed_df = run_analysis(load_sample(work).structures, SETTINGS).water_df.set_index("water_id")
    assert len(changed_df) == len(base)
    old, new = base.loc["S09:O007"], changed_df.loc["S09:O007"]
    assert not np.isclose(old.oh_short_A, new.oh_short_A) or not np.isclose(old.oh_long_A, new.oh_long_A)
    # Untouched waters in the same structure are unaffected.
    assert base.loc["S09:O008", "oh_long_A"] == pytest.approx(changed_df.loc["S09:O008", "oh_long_A"])


def test_unseen_compound_with_fluoride_and_potassium(tmp_path):
    """A new structure not in the sample: values come from its own coordinates."""
    from poscar_helpers import make_poscar, water_positions
    from water_eda.loading import load_uploads

    cell = np.diag([8.0, 8.0, 8.0])
    o, h1, h2 = water_positions([2.0, 2.0, 2.0], angle_deg=110.0, oh=1.00)
    atoms = [("K", (6.0, 6.0, 6.0)), ("F", (6.0, 6.0, 2.5)), ("O", tuple(o)), ("H", tuple(h1)), ("H", tuple(h2))]
    text = make_poscar(cell, atoms, mode="Cartesian", title="unseen KF hydrate")
    result = load_uploads([("unseen_KF.vasp", text.encode())])
    assert result.errors == []
    an = run_analysis(result.structures, SETTINGS)
    row = an.water_df.iloc[0]
    assert row.oh_short_A == pytest.approx(1.0, abs=1e-9)
    assert row.hoh_deg == pytest.approx(110.0, abs=1e-8)
    assert row.nearest_metal_element == "K"
    assert row.nearest_halide_element == "F"
    assert row.water_id == "unseen_KF:O003"
    assert row.source_type == "user-provided"


def test_missing_metal_gives_null_metal_column(tmp_path):
    from poscar_helpers import make_poscar, water_positions
    from water_eda.loading import load_uploads

    o, h1, h2 = water_positions([3.0, 3.0, 3.0])
    text = make_poscar(np.eye(3) * 8.0, [("O", tuple(o)), ("H", tuple(h1)), ("H", tuple(h2)), ("Cl", (6.0, 6.0, 6.0))], mode="Cartesian")
    an = run_analysis(load_uploads([("nometal.vasp", text.encode())]).structures, SETTINGS)
    assert an.water_df.nearest_metal_O_A.isna().all()
    assert an.water_df.nearest_halide_H_A.notna().all()


def test_correlation_matrix_handles_constant_and_pairwise_missing(analysis):
    from water_eda.analysis import correlation_matrix
    w = analysis.water_df.copy()
    w["const"] = 1.0
    w.loc[w.index[:5], "hoh_deg"] = np.nan
    corr, n = correlation_matrix(w, ["oh_mean_A", "hoh_deg", "const"])
    assert corr.loc["oh_mean_A", "oh_mean_A"] == pytest.approx(1.0)
    assert np.isnan(corr.loc["const", "const"]) and np.isnan(corr.loc["oh_mean_A", "const"])
    assert n.loc["oh_mean_A", "hoh_deg"] == 107
    assert n.loc["oh_mean_A", "oh_mean_A"] == 112
    ref = w[["oh_mean_A", "hoh_deg"]].dropna()
    assert corr.loc["oh_mean_A", "hoh_deg"] == pytest.approx(np.corrcoef(ref.oh_mean_A, ref.hoh_deg)[0, 1])
