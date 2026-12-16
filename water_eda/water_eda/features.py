"""Molecule- and bond-level descriptors computed from parsed structures.

Every value is calculated from the structure's coordinates; nothing is read from the
reference oracle.  Missing descriptors are NaN (exported as empty cells), never zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .detection import DetectionResult, DetectionSettings, detect_waters
from .geometry import angle_deg, images_within, min_image_matrix, min_image_pair
from .vasp_parser import Structure

# Metal element set used for nearest_metal_O_A.  Covers alkali, alkaline-earth, Al,
# first-row transition metals, Ag, and Cd; the sample uses only Mg, Ca, Sr and Zn.
METAL_ELEMENTS = frozenset({
    "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Al",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ag", "Cd",
})
# Halide element set used for nearest_halide_H_A (F is included).
HALIDE_ELEMENTS = frozenset({"F", "Cl", "Br", "I"})

MOLECULE_COLUMNS = [
    "structure_id", "compound", "water_id", "oxygen_atom_index",
    "hydrogen_1_atom_index", "hydrogen_2_atom_index",
    "oh_short_A", "oh_long_A", "oh_mean_A", "oh_asymmetry_A", "hoh_deg",
    "nearest_metal_O_A", "nearest_metal_element", "nearest_metal_atom_index",
    "nearest_halide_H_A", "nearest_halide_element", "nearest_halide_atom_index",
    "local_neighbor_count", "crosses_boundary", "source_file", "source_type",
]

BOND_COLUMNS = [
    "structure_id", "compound", "water_id", "oxygen_atom_index", "hydrogen_atom_index",
    "bond_length_A", "bond_rank", "bond_class", "crosses_boundary",
    "vector_x_A", "vector_y_A", "vector_z_A", "source_file", "source_type",
]


def water_id_for(structure_id: str, oxygen_atom_index_1based: int) -> str:
    return f"{structure_id}:O{oxygen_atom_index_1based:03d}"


def analyze_structure(structure: Structure, settings: DetectionSettings):
    """Return (detection, molecule_rows, bond_rows) for one structure."""
    detection: DetectionResult = detect_waters(structure, settings)
    lattice = structure.lattice
    frac = structure.frac
    symbols = structure.symbols
    metal_idx = np.array([i for i, s in enumerate(symbols) if s in METAL_ELEMENTS], dtype=int)
    halide_idx = np.array([i for i, s in enumerate(symbols) if s in HALIDE_ELEMENTS], dtype=int)

    mol_rows: list[dict] = []
    bond_rows: list[dict] = []
    compound = structure.display_formula
    source_type = "sample" if structure.source == "sample" else "user-provided"

    for site in detection.waters:
        o, h1, h2 = site.oxygen, site.hydrogens[0], site.hydrogens[1]
        v1, d1, _ = min_image_pair(lattice, frac[o], frac[h1])
        v2, d2, _ = min_image_pair(lattice, frac[o], frac[h2])

        # Short/long ranking: sort by length, break exact ties by atom index (h1 < h2).
        pairs = [(d1, h1, v1), (d2, h2, v2)]
        pairs.sort(key=lambda t: (t[0], t[1]))
        (short_d, short_h, short_v), (long_d, long_h, long_v) = pairs

        # Periodic crossing: wrapped direct subtraction needs a non-zero translation.
        crosses = {}
        for h in (h1, h2):
            _, _, n = min_image_pair(lattice, frac[o] % 1.0, frac[h] % 1.0)
            crosses[h] = bool(np.any(n != 0))

        # Nearest metal (any periodic image of the water oxygen).
        if len(metal_idx):
            _, dm, _ = min_image_matrix(lattice, frac[o:o + 1], frac[metal_idx])
            k = int(np.argmin(dm[0]))
            metal_d = float(dm[0, k])
            metal_el = symbols[metal_idx[k]]
            metal_atom = int(metal_idx[k]) + 1
        else:
            metal_d, metal_el, metal_atom = float("nan"), None, None

        # Nearest halide to either water hydrogen.
        if len(halide_idx):
            _, dh, _ = min_image_matrix(lattice, frac[[h1, h2]], frac[halide_idx])
            flat = int(np.argmin(dh))
            hp, k = divmod(flat, dh.shape[1])
            halide_d = float(dh[hp, k])
            halide_el = symbols[halide_idx[k]]
            halide_atom = int(halide_idx[k]) + 1
        else:
            halide_d, halide_el, halide_atom = float("nan"), None, None

        # Local neighbours: distinct (atom, translation) images within the radius,
        # excluding every image of the central molecule's three atoms.
        atom_idx, _, _, _ = images_within(lattice, frac[o], frac, settings.neighbor_radius_A)
        central = {o, h1, h2}
        neighbor_count = int(sum(1 for a in atom_idx if int(a) not in central))

        wid = water_id_for(structure.structure_id, o + 1)
        mol_rows.append({
            "structure_id": structure.structure_id,
            "compound": compound,
            "water_id": wid,
            "oxygen_atom_index": o + 1,
            "hydrogen_1_atom_index": h1 + 1,
            "hydrogen_2_atom_index": h2 + 1,
            "oh_short_A": short_d,
            "oh_long_A": long_d,
            "oh_mean_A": 0.5 * (short_d + long_d),
            "oh_asymmetry_A": long_d - short_d,
            "hoh_deg": angle_deg(v1, v2),
            "nearest_metal_O_A": metal_d,
            "nearest_metal_element": metal_el,
            "nearest_metal_atom_index": metal_atom,
            "nearest_halide_H_A": halide_d,
            "nearest_halide_element": halide_el,
            "nearest_halide_atom_index": halide_atom,
            "local_neighbor_count": neighbor_count,
            "crosses_boundary": any(crosses.values()),
            "source_file": structure.filename,
            "source_type": source_type,
        })

        for h, v, d in ((h1, v1, d1), (h2, v2, d2)):
            rank = 1 if h == short_h else 2
            bond_rows.append({
                "structure_id": structure.structure_id,
                "compound": compound,
                "water_id": wid,
                "oxygen_atom_index": o + 1,
                "hydrogen_atom_index": h + 1,
                "bond_length_A": d,
                "bond_rank": rank,
                "bond_class": "short" if rank == 1 else "long",
                "crosses_boundary": crosses[h],
                "vector_x_A": float(v[0]),
                "vector_y_A": float(v[1]),
                "vector_z_A": float(v[2]),
                "source_file": structure.filename,
                "source_type": source_type,
            })

    return detection, mol_rows, bond_rows


def local_environment(structure: Structure, oxygen_index: int, hydrogen_indices, radius_A: float):
    """Atoms and periodic images around one water for the 3D view.

    The central O and its two H atoms are placed contiguously relative to the oxygen
    (minimum-image vectors).  Neighbour positions are relative to the same oxygen.

    Returns (env: DataFrame, contacts: dict) where contacts holds the nearest metal and
    halide contact vectors (may be None when no such element is present).
    """
    lattice = structure.lattice
    frac = structure.frac
    o = int(oxygen_index)
    hs = [int(h) for h in hydrogen_indices]
    rows = [{
        "role": "central_O", "element": structure.symbols[o], "atom_index": o + 1,
        "image": "0,0,0", "x_A": 0.0, "y_A": 0.0, "z_A": 0.0, "distance_A": 0.0,
    }]
    for h in hs:
        v, d, n = min_image_pair(lattice, frac[o], frac[h])
        rows.append({
            "role": "central_H", "element": structure.symbols[h], "atom_index": h + 1,
            "image": ",".join(str(int(x)) for x in n),
            "x_A": float(v[0]), "y_A": float(v[1]), "z_A": float(v[2]), "distance_A": d,
        })

    central = {o, *hs}
    atom_idx, shifts, vecs, dists = images_within(lattice, frac[o], frac, radius_A)
    for a, n, v, d in zip(atom_idx, shifts, vecs, dists):
        a = int(a)
        if a in central or d <= 1e-12:
            continue
        rows.append({
            "role": "neighbor", "element": structure.symbols[a], "atom_index": a + 1,
            "image": ",".join(str(int(x)) for x in n),
            "x_A": float(v[0]), "y_A": float(v[1]), "z_A": float(v[2]), "distance_A": float(d),
        })

    contacts = {"metal": None, "halide": None}
    metals = [i for i, s in enumerate(structure.symbols) if s in METAL_ELEMENTS]
    halides = [i for i, s in enumerate(structure.symbols) if s in HALIDE_ELEMENTS]
    if metals:
        _, dm, _ = min_image_matrix(lattice, frac[o:o + 1], frac[metals])
        k = int(np.argmin(dm[0]))
        v, d, _ = min_image_pair(lattice, frac[o], frac[metals[k]])
        contacts["metal"] = {
            "element": structure.symbols[metals[k]], "atom_index": metals[k] + 1,
            "origin": np.zeros(3), "vector": v, "distance_A": d,
        }
    if halides and hs:
        # Closest hydrogen-halide pair; drawn from the H position (O + min-image O->H vector).
        _, dh, _ = min_image_matrix(lattice, frac[hs], frac[halides])
        hp, k = np.unravel_index(int(np.argmin(dh)), dh.shape)
        h, hal = hs[hp], halides[k]
        v_oh, _, _ = min_image_pair(lattice, frac[o], frac[h])
        v_hal, d, _ = min_image_pair(lattice, frac[h], frac[hal])
        contacts["halide"] = {
            "element": structure.symbols[hal], "atom_index": hal + 1,
            "from_hydrogen_index": h + 1,
            "origin": v_oh, "vector": v_hal, "distance_A": d,
        }
    return pd.DataFrame(rows), contacts


def molecule_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=MOLECULE_COLUMNS)
    if not df.empty:
        df["crosses_boundary"] = df["crosses_boundary"].astype(bool)
    return df


def bond_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=BOND_COLUMNS)
    if not df.empty:
        df["crosses_boundary"] = df["crosses_boundary"].astype(bool)
    return df
