"""CSV and JSON exports.  The same tables that the UI displays are written here."""

from __future__ import annotations

import datetime as _dt
import json

import pandas as pd

from . import __version__
from .features import METAL_ELEMENTS, HALIDE_ELEMENTS


def _bool_as_int(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "crosses_boundary" in out.columns:
        out["crosses_boundary"] = out["crosses_boundary"].astype(int)
    return out


def water_csv(water_df: pd.DataFrame) -> bytes:
    """Molecule-level CSV.  Missing descriptors are empty cells (null), never zero."""
    return _bool_as_int(water_df).to_csv(index=False).encode("utf-8")


def bond_csv(bond_df: pd.DataFrame) -> bytes:
    """Bond-level CSV: two rows per water, bond_rank 1 = short, 2 = long."""
    return _bool_as_int(bond_df).to_csv(index=False).encode("utf-8")


def metadata_json(*, analysis, source_label: str, synthetic: bool, files_loaded, filters: dict,
                  row_counts: dict) -> bytes:
    """Settings, provenance, units and conventions accompanying a CSV export."""
    s = analysis.settings
    meta = {
        "application": "Water Across Compounds (geometry-only EDA)",
        "application_version": __version__,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "data_source": source_label,
        "synthetic_sample": bool(synthetic),
        "notice": ("Synthetic sample — not DFT results." if synthetic
                   else "User-provided structures; DFT status is not asserted by this tool."),
        "files": [
            {"structure_id": st.structure_id, "filename": st.filename, "source": st.source,
             "content_sha256": st.content_sha256, "n_atoms": st.n_atoms,
             "coordinate_mode": st.coord_mode, "scale": st.scale}
            for st in files_loaded
        ],
        "detection_settings": {
            "oh_window_min_A": s.oh_min_A,
            "oh_window_max_A": s.oh_max_A,
            "ambiguity_threshold_A": s.ambiguity_A,
            "neighbor_radius_A": s.neighbor_radius_A,
        },
        "filters": filters,
        "row_counts": row_counts,
        "units": {"length": "angstrom (Å)", "angle": "degree (°)",
                  "crosses_boundary": "0 = no, 1 = yes", "missing": "empty cell (null); never zero"},
        "conventions": {
            "water_id": "<structure_id>:O<oxygen atom index, 1-based, zero-padded to 3 digits>",
            "oh_short_A / oh_long_A": "two minimum-image O–H lengths, sorted by length",
            "nearest_metal_O_A": "metal element set: " + ", ".join(sorted(METAL_ELEMENTS)),
            "nearest_halide_H_A": "halide element set: " + ", ".join(sorted(HALIDE_ELEMENTS))
                                  + "; a geometric H···halide distance, not a verified hydrogen bond",
            "local_neighbor_count": "distinct (atom, periodic image) pairs within neighbor_radius_A "
                                    "of the oxygen, excluding the central molecule",
        },
    }
    return json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8")
