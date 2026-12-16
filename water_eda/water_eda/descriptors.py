"""Descriptor registry used by the UI: column names, labels, units and observation level."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Descriptor:
    key: str  # column name in the molecule or bond table
    label: str
    unit: str  # "Å", "°", or "count"
    level: str  # "bond" (one row per O-H bond) or "molecule" (one row per water)
    table: str  # "bond" or "molecule"
    decimals: int = 4

    @property
    def axis_label(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


DESCRIPTORS = {
    d.key: d for d in [
        Descriptor("bond_length_A", "O–H bond length", "Å", "bond", "bond"),
        Descriptor("oh_mean_A", "Mean O–H length", "Å", "molecule", "molecule"),
        Descriptor("oh_short_A", "Short O–H length", "Å", "molecule", "molecule"),
        Descriptor("oh_long_A", "Long O–H length", "Å", "molecule", "molecule"),
        Descriptor("oh_asymmetry_A", "O–H length asymmetry (long − short)", "Å", "molecule", "molecule"),
        Descriptor("hoh_deg", "H–O–H angle", "°", "molecule", "molecule", decimals=2),
        Descriptor("nearest_metal_O_A", "Nearest metal–O distance", "Å", "molecule", "molecule"),
        Descriptor("nearest_halide_H_A", "Nearest halide–H distance", "Å", "molecule", "molecule"),
        Descriptor("local_neighbor_count", "Local neighbour count", "count", "molecule", "molecule", decimals=0),
    ]
}

# Descriptors offered for the X/Y relationship view and the correlation heatmap
# (molecule-level only; bond-level values would double-count molecules).
MOLECULE_DESCRIPTOR_KEYS = [k for k, d in DESCRIPTORS.items() if d.level == "molecule"]
DEFAULT_X = "oh_mean_A"
DEFAULT_Y = "hoh_deg"
DEFAULT_DISTRIBUTION = "oh_mean_A"
