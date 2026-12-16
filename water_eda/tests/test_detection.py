"""Water detection rules, rejection reasons and feature behaviour on synthetic structures."""

import numpy as np
import pytest

from water_eda.analysis import run_analysis
from water_eda.detection import DetectionSettings, detect_waters
from water_eda.features import METAL_ELEMENTS, analyze_structure
from water_eda.vasp_parser import parse_vasp_text
from poscar_helpers import make_poscar, water_positions

BOX = np.eye(3) * 12.0
SET = DetectionSettings()


def _struct(atoms, cell=BOX, sid="X1", mode="Cartesian"):
    text = make_poscar(cell, atoms, mode=mode)
    return parse_vasp_text(text, filename=f"{sid}.vasp", structure_id=sid, source="upload")


def _water(o, angle=104.52, oh=0.9572, direction=(1, 0, 0)):
    o, h1, h2 = water_positions(o, angle_deg=angle, oh=oh, direction=direction)
    return [("O", tuple(o)), ("H", tuple(h1)), ("H", tuple(h2))]


def test_single_water_is_detected_with_expected_descriptors():
    s = _struct(_water([6, 6, 6]))
    det, mols, bonds = analyze_structure(s, SET)
    assert len(det.waters) == 1
    assert det.waters[0].oxygen == 0 and det.waters[0].hydrogens == (1, 2)
    row = mols[0]
    assert row["water_id"] == "X1:O001"
    assert row["oh_short_A"] == pytest.approx(0.9572, abs=1e-10)
    assert row["oh_mean_A"] == pytest.approx(0.9572, abs=1e-10)
    assert row["oh_asymmetry_A"] == pytest.approx(0.0, abs=1e-10)
    assert row["hoh_deg"] == pytest.approx(104.52, abs=1e-8)
    assert row["crosses_boundary"] is False or row["crosses_boundary"] == False  # noqa: E712
    assert len(bonds) == 2
    assert {b["bond_rank"] for b in bonds} == {1, 2}


def test_no_metal_or_halide_gives_null_contacts_not_zero():
    s = _struct(_water([6, 6, 6]))
    _, mols, _ = analyze_structure(s, SET)
    assert np.isnan(mols[0]["nearest_metal_O_A"])
    assert np.isnan(mols[0]["nearest_halide_H_A"])
    assert mols[0]["nearest_metal_element"] is None


def test_metal_and_halide_contacts_are_reported_with_element_and_index():
    atoms = _water([6, 6, 6]) + [("Mg", (6, 6, 9.0)), ("Cl", (1.0, 1.0, 1.0))]
    s = _struct(atoms)
    _, mols, _ = analyze_structure(s, SET)
    assert mols[0]["nearest_metal_O_A"] == pytest.approx(3.0, abs=1e-10)
    assert mols[0]["nearest_metal_element"] == "Mg"
    assert mols[0]["nearest_metal_atom_index"] == 4
    assert mols[0]["nearest_halide_element"] == "Cl"
    assert mols[0]["nearest_halide_atom_index"] == 5
    assert mols[0]["nearest_halide_H_A"] > 0


def test_nearest_metal_chosen_via_periodic_image():
    # Mg just across the boundary from O (x = 0.2 vs x = 11.8 in a 12 A box).
    atoms = _water([0.2, 6, 6]) + [("Mg", (11.8, 6, 6))]
    s = _struct(atoms)
    _, mols, _ = analyze_structure(s, SET)
    assert mols[0]["nearest_metal_O_A"] == pytest.approx(0.4, abs=1e-10)


def test_water_across_boundary_is_flagged_and_bonds_are_ordinary_length():
    # O at x=0.2; H1 is 0.9572 A away through the x=0 face (x=-0.7572, i.e. wrapped to 11.24);
    # H2 is 0.9572 A away on the same side as the cell interior (no crossing).
    o = (0.2, 6.0, 6.0)
    h1 = (0.2 - 0.9572, 6.0, 6.0)
    ang = np.radians(75.0)
    h2 = (0.2 + 0.9572 * np.cos(ang), 6.0 + 0.9572 * np.sin(ang), 6.0)
    s = _struct([("O", o), ("H", h1), ("H", h2)])
    _, mols, bonds = analyze_structure(s, SET)
    row = mols[0]
    assert row["oh_short_A"] == pytest.approx(0.9572, abs=1e-9)
    assert row["oh_long_A"] == pytest.approx(0.9572, abs=1e-9)
    assert row["crosses_boundary"] == True  # noqa: E712
    by_h = {b["hydrogen_atom_index"]: b for b in bonds}
    assert by_h[2]["crosses_boundary"] == True  # noqa: E712
    assert by_h[3]["crosses_boundary"] == False  # noqa: E712
    assert by_h[2]["bond_length_A"] == pytest.approx(0.9572, abs=1e-9)


def test_unassigned_hydrogen_out_of_window_rejects_its_nearest_oxygen():
    # O with two proper H plus a third H at 1.5 A: its nearest O is out of window.
    atoms = _water([6, 6, 6]) + [("H", (7.5, 6.0, 6.0))]
    s = _struct(atoms)
    det = detect_waters(s, SET)
    assert det.waters == []
    row = det.o_table.iloc[0]
    assert row["reason"] == "out_of_window_H"
    assert det.h_table.iloc[2]["status"] == "out_of_window"


def test_isolated_hydrogen_is_unassigned_and_creates_no_water():
    atoms = [("O", (1.0, 1.0, 1.0)), ("H", (6.0, 6.0, 6.0))]
    det = detect_waters(_struct(atoms), SET)
    assert det.waters == []
    assert det.h_table.iloc[0]["status"] == "out_of_window"


def test_oxygen_with_one_hydrogen_is_not_a_water():
    atoms = [("O", (6, 6, 6)), ("H", (6 + 0.97, 6, 6))]
    det = detect_waters(_struct(atoms), SET)
    assert det.waters == []
    assert det.o_table.iloc[0]["reason"] == "1_assigned_H"


def test_oxygen_with_three_hydrogens_is_not_a_water():
    atoms = [("O", (6, 6, 6)),
             ("H", (6 + 0.97, 6, 6)),
             ("H", (6, 6 + 0.97, 6)),
             ("H", (6, 6, 6 + 0.97))]
    det = detect_waters(_struct(atoms), SET)
    assert det.waters == []
    assert det.o_table.iloc[0]["reason"] == "3_assigned_H"


def test_ambiguous_proton_between_two_oxygens_rejects_both():
    # H equidistant (0.98 A) from two O atoms: the nearly equal nearest distances are ambiguous.
    o1 = (5.0, 6.0, 6.0)
    o2 = (5.0 + 1.96, 6.0, 6.0)
    h_mid = (5.0 + 0.98, 6.0, 6.0)
    atoms = [("O", o1), ("O", o2), ("H", h_mid)]
    det = detect_waters(_struct(atoms), SET)
    assert det.waters == []
    assert set(det.o_table["reason"]) == {"ambiguous_proton"}
    assert det.h_table.iloc[0]["status"] == "ambiguous"


def test_ambiguity_requires_gap_below_threshold():
    o1 = (5.0, 6.0, 6.0)
    o2 = (5.0 + 1.9, 6.0, 6.0)
    h = (5.0 + 0.97, 6.0, 6.0)
    det = detect_waters(_struct([("O", o1), ("O", o2), ("H", h)]), SET)
    # Nearest O is O2 at 0.93 A; the other O is 0.97 A: gap 0.04 < 0.05 -> ambiguous.
    assert det.h_table.iloc[0]["status"] == "ambiguous"
    # Widen the gap by moving O2 further away: now the H is assigned to O1 at 0.97 A.
    o2_far = (5.0 + 2.1, 6.0, 6.0)
    det2 = detect_waters(_struct([("O", o1), ("O", o2_far), ("H", h)]), SET)
    assert det2.h_table.iloc[0]["status"] == "assigned"
    assert det2.h_table.iloc[0]["assigned_oxygen_atom_index"] == 1


def test_ambiguity_threshold_is_configurable():
    o1 = (5.0, 6.0, 6.0)
    o2 = (5.0 + 1.95, 6.0, 6.0)
    h = (5.0 + 0.97, 6.0, 6.0)
    s = _struct([("O", o1), ("O", o2), ("H", h)])
    # gap = 0.01 Å (both within window); threshold 0.005 -> not ambiguous
    tight = DetectionSettings(ambiguity_A=0.005)
    assert detect_waters(s, tight).h_table.iloc[0]["status"] == "assigned"
    assert detect_waters(s, SET).h_table.iloc[0]["status"] == "ambiguous"


def test_distance_window_is_configurable_and_recomputes():
    s = _struct(_water([6, 6, 6], oh=1.10))
    assert len(detect_waters(s, DetectionSettings()).waters) == 1
    narrow = DetectionSettings(oh_min_A=0.85, oh_max_A=1.00)
    det = detect_waters(s, narrow)
    assert det.waters == []
    assert det.o_table.iloc[0]["reason"] == "out_of_window_H"


def test_structure_without_water_yields_no_molecules():
    atoms = [("Mg", (3, 3, 3)), ("Cl", (6, 6, 6)), ("O", (9, 9, 9))]
    s = _struct(atoms)
    det, mols, bonds = analyze_structure(s, SET)
    assert det.waters == [] and mols == [] and bonds == []
    an = run_analysis([s], SET)
    assert an.water_df.empty and an.bond_df.empty
    assert an.structure_table.iloc[0]["n_waters"] == 0


def test_duplicate_structure_ids_are_rejected_by_pipeline():
    a = _struct(_water([6, 6, 6]), sid="SAME")
    b = _struct(_water([3, 3, 3]), sid="SAME")
    with pytest.raises(ValueError):
        run_analysis([a, b], SET)


def test_hydrogen_belongs_to_at_most_one_water():
    s = _struct(_water([6, 6, 6]) + _water([6.9, 6, 6]))
    det = detect_waters(s, SET)
    claimed = [h for w in det.waters for h in w.hydrogens]
    assert len(claimed) == len(set(claimed))


def test_settings_validation():
    with pytest.raises(ValueError):
        DetectionSettings(oh_min_A=1.2, oh_max_A=0.85)
    with pytest.raises(ValueError):
        DetectionSettings(neighbor_radius_A=0)
    with pytest.raises(ValueError):
        DetectionSettings(ambiguity_A=-0.1)


def test_metal_set_includes_sample_metals():
    assert {"Mg", "Ca", "Sr", "Zn"} <= METAL_ELEMENTS


def test_neighbor_count_excludes_central_molecule_and_counts_images():
    # One water in a small box so that periodic images of the neighbour are within 4 A.
    cell = np.eye(3) * 3.0
    atoms = _water([1.5, 1.5, 1.5]) + [("Na", (0.0, 0.0, 0.0))]
    s = _struct(atoms, cell=cell)
    settings = DetectionSettings(neighbor_radius_A=2.0)
    _, mols, _ = analyze_structure(s, settings)
    # Na images within 2 A of O at (1.5,1.5,1.5): the atom at the origin is at distance
    # sqrt(3)*1.5 = 2.6 A, and the images at (3,0,0)-type offsets are at 2.12 A-ish; count them directly.
    o = np.array([1.5, 1.5, 1.5])
    expected = 0
    for n in np.ndindex(5, 5, 5):
        shift = np.array(n) - 2
        d = np.linalg.norm(np.zeros(3) + shift * 3.0 - o)
        if d <= 2.0 + 1e-12:
            expected += 1
    assert mols[0]["local_neighbor_count"] == expected
