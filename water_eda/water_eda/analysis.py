"""Dataset-level analysis: pipeline over structures, grouped summaries, correlations,
and manifest verification.  Pure pandas/numpy, no web framework dependency."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .detection import DetectionSettings
from .features import analyze_structure, bond_frame, molecule_frame
from .vasp_parser import Structure


@dataclass
class Analysis:
    settings: DetectionSettings
    structures: list
    water_df: pd.DataFrame
    bond_df: pd.DataFrame
    detections: dict = field(default_factory=dict)  # structure_id -> DetectionResult
    site_table: pd.DataFrame = field(default_factory=pd.DataFrame)  # oxygen-level diagnostics
    proton_table: pd.DataFrame = field(default_factory=pd.DataFrame)  # hydrogen-level diagnostics
    structure_table: pd.DataFrame = field(default_factory=pd.DataFrame)


def run_analysis(structures: list[Structure], settings: DetectionSettings) -> Analysis:
    ids = [s.structure_id for s in structures]
    if len(set(ids)) != len(ids):
        raise ValueError("structure IDs must be unique")
    mol_rows: list[dict] = []
    bond_rows: list[dict] = []
    detections: dict = {}
    site_frames, proton_frames, struct_rows = [], [], []
    for s in structures:
        det, mrows, brows = analyze_structure(s, settings)
        detections[s.structure_id] = det
        mol_rows.extend(mrows)
        bond_rows.extend(brows)
        site = det.o_table.copy()
        site.insert(0, "structure_id", s.structure_id)
        site_frames.append(site)
        proton = det.h_table.copy()
        proton.insert(0, "structure_id", s.structure_id)
        proton_frames.append(proton)
        struct_rows.append({
            "structure_id": s.structure_id,
            "compound": s.display_formula,
            "source_file": s.filename,
            "source_type": "sample" if s.source == "sample" else "user-provided",
            "n_atoms": s.n_atoms,
            "composition": ", ".join(f"{k}{v}" for k, v in s.element_counts.items()),
            "n_waters": len(det.waters),
            "n_bonds": 2 * len(det.waters),
            "n_waters_crossing_boundary": int(sum(
                1 for r in mrows if r["crosses_boundary"])),
            "n_rejected_O_sites": int((det.o_table["status"] != "H2O").sum()) if len(det.o_table) else 0,
            "n_ambiguous_H": int((det.h_table["status"] == "ambiguous").sum()) if len(det.h_table) else 0,
            "n_out_of_window_H": int((det.h_table["status"] == "out_of_window").sum()) if len(det.h_table) else 0,
            "coord_mode": s.coord_mode,
            "scale": s.scale,
            "selective_dynamics": s.selective_dynamics,
        })

    def _concat(frames):
        frames = [f for f in frames if len(f)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return Analysis(
        settings=settings,
        structures=list(structures),
        water_df=molecule_frame(mol_rows),
        bond_df=bond_frame(bond_rows),
        detections=detections,
        site_table=_concat(site_frames),
        proton_table=_concat(proton_frames),
        structure_table=pd.DataFrame(struct_rows),
    )


def summarize(df: pd.DataFrame, value_col: str, group_col: str) -> pd.DataFrame:
    """Per-group n, mean, median, sample SD (n>1), min, max, IQR and missing count.

    Missing values are excluded from statistics and counted separately.  Groups are
    never pooled across rows that represent different molecules unless the caller
    passes bond-level data explicitly.
    """
    rows = []
    if df.empty:
        return pd.DataFrame(columns=[group_col, "n", "n_missing", "mean", "median", "sd",
                                     "min", "max", "q1", "q3", "iqr"])
    for group, sub in df.groupby(group_col, sort=True):
        values = pd.to_numeric(sub[value_col], errors="coerce")
        present = values.dropna()
        n = int(present.size)
        if n:
            q1, q3 = float(present.quantile(0.25)), float(present.quantile(0.75))
            row = {
                "n": n,
                "n_missing": int(values.isna().sum()),
                "mean": float(present.mean()),
                "median": float(present.median()),
                "sd": float(present.std(ddof=1)) if n > 1 else float("nan"),
                "min": float(present.min()),
                "max": float(present.max()),
                "q1": q1, "q3": q3, "iqr": q3 - q1,
            }
        else:
            row = {"n": 0, "n_missing": int(values.isna().sum()), **{k: float("nan") for k in
                   ["mean", "median", "sd", "min", "max", "q1", "q3", "iqr"]}}
        rows.append({group_col: group, **row})
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame, columns: list[str]):
    """Pairwise-complete Pearson correlations and pairwise n.

    Constant (zero-variance) features yield NaN correlations rather than errors.
    Returns (corr DataFrame, n DataFrame).
    """
    data = df[columns].apply(pd.to_numeric, errors="coerce")
    n = pd.DataFrame(index=columns, columns=columns, dtype=float)
    corr = pd.DataFrame(index=columns, columns=columns, dtype=float)
    for a in columns:
        for b in columns:
            mask = data[a].notna() & data[b].notna()
            xa = data.loc[mask, a].to_numpy(dtype=float)
            xb = data.loc[mask, b].to_numpy(dtype=float)
            n.loc[a, b] = float(len(xa))
            if len(xa) < 3 or np.std(xa) == 0 or np.std(xb) == 0:
                corr.loc[a, b] = np.nan
            else:
                corr.loc[a, b] = float(np.corrcoef(xa, xb)[0, 1])
    return corr, n


def verify_manifest(structures: list[Structure], analysis: Analysis, manifest: dict | None) -> pd.DataFrame:
    """Compare manifest expectations with computed counts (observations are never taken from it)."""
    if not manifest:
        return pd.DataFrame()
    computed = analysis.structure_table.set_index("structure_id") if len(analysis.structure_table) else None
    by_file = {s.filename: s for s in structures}
    rows = []
    for entry in manifest.get("structures", []):
        file_name = str(entry.get("file", "")).split("/")[-1]
        struct = by_file.get(file_name)
        sid = entry.get("structure_id")
        if struct is None or computed is None or struct.structure_id not in computed.index:
            rows.append({"structure_id": sid, "check": "loaded", "expected": "present",
                         "observed": "missing", "pass": False})
            continue
        c = computed.loc[struct.structure_id]
        checks = [
            ("atoms", entry.get("atom_count"), int(c["n_atoms"])),
            ("waters", entry.get("water_count"), int(c["n_waters"])),
            ("waters crossing boundary", entry.get("waters_crossing_periodic_boundary"),
             int(c["n_waters_crossing_boundary"])),
        ]
        for label, exp, obs in checks:
            if exp is None:
                continue
            rows.append({"structure_id": sid, "check": label, "expected": int(exp),
                         "observed": obs, "pass": int(exp) == obs})
    return pd.DataFrame(rows)


def aligned_table(bond_df: pd.DataFrame) -> pd.DataFrame:
    """One row per water with the short and long O–H vectors mapped into the common plane.

    Short bond lies on +X; the long bond lies in the +Y half-plane (see
    ``geometry.aligned_planar_coordinates``).  Only waters with both bonds present appear.
    """
    from .geometry import aligned_planar_coordinates

    cols = ["water_id", "structure_id", "compound", "oxygen_atom_index",
            "short_H_atom_index", "long_H_atom_index", "oh_short_A", "oh_long_A", "hoh_deg",
            "short_x", "short_y", "long_x", "long_y"]
    if bond_df.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for wid, sub in bond_df.groupby("water_id", sort=False):
        short = sub[sub.bond_rank == 1]
        long_ = sub[sub.bond_rank == 2]
        if len(short) != 1 or len(long_) != 1:
            continue
        vs = short[["vector_x_A", "vector_y_A", "vector_z_A"]].to_numpy()[0]
        vl = long_[["vector_x_A", "vector_y_A", "vector_z_A"]].to_numpy()[0]
        p_s, p_l = aligned_planar_coordinates(vs, vl)
        first = short.iloc[0]
        rows.append({
            "water_id": wid,
            "structure_id": first.structure_id,
            "compound": first.compound,
            "oxygen_atom_index": int(first.oxygen_atom_index),
            "short_H_atom_index": int(short.hydrogen_atom_index.iloc[0]),
            "long_H_atom_index": int(long_.hydrogen_atom_index.iloc[0]),
            "oh_short_A": float(short.bond_length_A.iloc[0]),
            "oh_long_A": float(long_.bond_length_A.iloc[0]),
            "hoh_deg": float(angle_between(vs, vl)),
            "short_x": float(p_s[0]), "short_y": float(p_s[1]),
            "long_x": float(p_l[0]), "long_y": float(p_l[1]),
        })
    return pd.DataFrame(rows, columns=cols)


def angle_between(v1, v2) -> float:
    from .geometry import angle_deg
    return angle_deg(v1, v2)
