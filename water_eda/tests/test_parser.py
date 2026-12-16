"""VASP 5 parsing: supported variants, scale factor rules, and rejected inputs."""

import numpy as np
import pytest
from ase.io import read as ase_read

from water_eda.vasp_parser import VaspParseError, hill_formula, parse_vasp_text
from conftest import SAMPLE_DIR
from poscar_helpers import make_poscar, water_positions


def _parse(text, **kw):
    return parse_vasp_text(text, filename=kw.pop("filename", "t.vasp"),
                           structure_id=kw.pop("structure_id", "T1"), **kw)


SIMPLE_CELL = [[6.0, 0, 0], [0, 6.0, 0], [0, 0, 6.0]]


def test_fixture_s01_header_and_composition():
    text = (SAMPLE_DIR / "structures" / "S01_MgCl2_6H2O.vasp").read_text()
    s = _parse(text, filename="S01_MgCl2_6H2O.vasp", structure_id="S01")
    assert s.n_atoms == 42
    assert s.coord_mode == "Direct"
    assert s.scale == 1.0
    assert dict(s.element_counts) == {"Mg": 2, "Cl": 4, "O": 12, "H": 24}
    assert s.display_formula == "Cl4H24Mg2O12"
    assert s.lattice.shape == (3, 3)
    assert np.allclose(np.diag(s.lattice), [24.5, 15.2, 16.1])


@pytest.mark.parametrize("name", [
    "S01_MgCl2_6H2O.vasp", "S02_MgBr2_6H2O.vasp", "S03_MgI2_6H2O.vasp", "S04_CaCl2_6H2O.vasp",
    "S05_CaBr2_6H2O.vasp", "S06_CaI2_6H2O.vasp", "S07_SrCl2_6H2O.vasp", "S08_SrBr2_6H2O.vasp",
    "S09_ZnCl2_4H2O.vasp", "S10_ZnBr2_4H2O.vasp",
])
def test_fixtures_agree_with_ase_reader(name):
    """Independent cross-check: the strict parser reproduces ASE's cell, symbols and Cartesian positions."""
    path = SAMPLE_DIR / "structures" / name
    s = _parse(path.read_text(), filename=name, structure_id=name[:3])
    atoms = ase_read(str(path), format="vasp")
    assert list(atoms.get_chemical_symbols()) == list(s.symbols)
    assert np.allclose(atoms.get_cell()[:], s.lattice, atol=1e-10)
    assert np.allclose(atoms.get_positions(), s.cart, atol=1e-8)


def test_scale_factor_applies_to_lattice_and_positions():
    base = make_poscar(SIMPLE_CELL, [("O", (0.5, 0.5, 0.5))], mode="Cartesian")
    scaled = base.replace(base.splitlines()[1], "2.0", 1)
    s1 = _parse(base)
    s2 = _parse(scaled)
    assert np.allclose(s2.lattice, 2.0 * s1.lattice)
    # Cartesian positions are multiplied by the scale factor (VASP rule).
    assert np.allclose(s2.cart, 2.0 * s1.cart)
    assert np.allclose(s2.frac, s1.frac)


def test_direct_positions_are_not_scaled_separately():
    text = make_poscar(SIMPLE_CELL, [("O", (0.25, 0.5, 0.75))], scale=3.0)
    s = _parse(text)
    assert np.allclose(s.frac, [[0.25, 0.5, 0.75]])
    assert np.allclose(s.cart, [[0.25 * 18, 0.5 * 18, 0.75 * 18]])


def test_cartesian_and_direct_inputs_are_equivalent():
    atoms_frac = [("O", (0.1, 0.2, 0.3)), ("H", (0.15, 0.2, 0.3))]
    cell = np.array([[5.0, 0.4, 0], [0.2, 6.0, 0], [0, 0.1, 7.0]])
    direct = _parse(make_poscar(cell, atoms_frac, mode="Direct"))
    cart_atoms = [(s, tuple(np.array(c) @ cell)) for s, c in atoms_frac]
    cartesian = _parse(make_poscar(cell, cart_atoms, mode="Cartesian"))
    assert np.allclose(direct.cart, cartesian.cart, atol=1e-8)
    assert np.allclose(direct.frac, cartesian.frac, atol=1e-8)
    assert cartesian.coord_mode == "Cartesian"


def test_selective_dynamics_flags_are_accepted():
    text = make_poscar(SIMPLE_CELL, [("H", (0.1, 0.1, 0.1))], selective=True)
    s = _parse(text)
    assert s.selective_dynamics is True
    assert s.n_atoms == 1


def test_trailing_velocity_block_is_ignored():
    text = make_poscar(SIMPLE_CELL, [("O", (0.1, 0.1, 0.1))]) + "\n   0.0 0.0 0.0\n"
    assert _parse(text).n_atoms == 1


def test_compound_label_overrides_formula():
    text = make_poscar(SIMPLE_CELL, [("O", (0.1, 0.1, 0.1))])
    assert _parse(text, compound="MgCl2·6H2O").display_formula == "MgCl2·6H2O"


def test_hill_formula_conventions():
    assert hill_formula({"O": 1, "H": 2}) == "H2O"
    assert hill_formula({"C": 6, "H": 12, "O": 6}) == "C6H12O6"
    assert hill_formula({"Mg": 1, "Cl": 2}) == "Cl2Mg"


@pytest.mark.parametrize("text, fragment", [
    ("", "lines"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\n12\n", "at least 8"),
    ("title\n-216.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\n0 0 0\n", "negative scale"),
    ("title\n0.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\n0 0 0\n", "must be positive"),
    ("title\n1.0 1.0 1.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\n0 0 0\n", "per-axis"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\n2 1\nDirect\n0 0 0\n0 0 0\n0 0 0\n", "VASP 4"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nXx\n1\nDirect\n0 0 0\n", "not a recognised element"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO H\n1\nDirect\n0 0 0\n", "2 element symbols but 1 counts"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n0\nDirect\n0 0 0\n", "positive integer"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n2\nDirect\n0 0 0\n", "expected 2 coordinate lines"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nFractional\n0 0 0\n", "coordinate mode"),
    ("title\n1.0\n1 0 0\n2 0 0\n0 0 6\nO\n1\nDirect\n0 0 0\n", "zero cell volume"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\n0 nan 0\n", "not finite"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\nabc 0 0\n", "not a number"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO O\n1 1\nDirect\n0 0 0\n0 0 0\n", "more than once"),
    ("title\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\n", "expected 1 coordinate"),
])
def test_invalid_inputs_are_rejected_with_cause(text, fragment):
    with pytest.raises(VaspParseError) as info:
        _parse(text)
    assert fragment.lower() in str(info.value).lower()


def test_nul_bytes_rejected():
    with pytest.raises(VaspParseError):
        _parse("title\x00\n1.0\n6 0 0\n0 6 0\n0 0 6\nO\n1\nDirect\n0 0 0\n")


def test_wrong_extension_content_is_still_validated():
    # Validity depends on content, not the filename.
    text = make_poscar(SIMPLE_CELL, [("O", (0.1, 0.1, 0.1))])
    assert _parse(text, filename="notes.txt").n_atoms == 1
    with pytest.raises(VaspParseError):
        _parse("hello\nworld\n", filename="CONTCAR")


def test_water_fixture_built_in_test_matches_expected_length():
    o, h1, h2 = water_positions([3.0, 3.0, 3.0], oh=0.96)
    cell = np.eye(3) * 9.0
    text = make_poscar(cell, [("O", tuple(o)), ("H", tuple(h1)), ("H", tuple(h2))], mode="Cartesian")
    s = _parse(text)
    assert np.allclose(s.cart, [o, h1, h2])
