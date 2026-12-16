"""Command-line workflow: load a structure folder, analyse it, and write CSV/JSON exports.

Example (from the water_eda folder):
    .venv/bin/python -m water_eda.cli ../synthetic_dft_structures --out exports/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import run_analysis
from .detection import DetectionSettings
from .export import bond_csv, metadata_json, water_csv
from .loading import load_sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export water-molecule geometry tables from a structure folder.")
    parser.add_argument("sample_dir", type=Path, help="folder containing structures/ (and optional manifest.json)")
    parser.add_argument("--out", type=Path, default=Path("exports"), help="output folder (default: ./exports)")
    parser.add_argument("--oh-min", type=float, default=0.85, help="O–H window minimum in Å (default 0.85)")
    parser.add_argument("--oh-max", type=float, default=1.20, help="O–H window maximum in Å (default 1.20)")
    parser.add_argument("--ambiguity", type=float, default=0.05, help="ambiguity threshold in Å (default 0.05)")
    parser.add_argument("--radius", type=float, default=4.0, help="neighbour radius in Å (default 4.0)")
    args = parser.parse_args(argv)

    loaded = load_sample(args.sample_dir)
    for name, msg in loaded.errors:
        print(f"skipped {name}: {msg}", file=sys.stderr)
    if not loaded.structures:
        print("no usable structures", file=sys.stderr)
        return 1

    settings = DetectionSettings(oh_min_A=args.oh_min, oh_max_A=args.oh_max,
                                 ambiguity_A=args.ambiguity, neighbor_radius_A=args.radius)
    analysis = run_analysis(loaded.structures, settings)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = "sample" if loaded.source_kind == "sample" else "uploaded"
    (args.out / f"{prefix}_water_molecules.csv").write_bytes(water_csv(analysis.water_df))
    (args.out / f"{prefix}_oh_bonds.csv").write_bytes(bond_csv(analysis.bond_df))
    (args.out / f"{prefix}_export_metadata.json").write_bytes(metadata_json(
        analysis=analysis, source_label=loaded.source_label, synthetic=loaded.source_kind == "sample",
        files_loaded=loaded.structures, filters={"structures": "all"},
        row_counts={"structures": len(loaded.structures), "waters_exported": len(analysis.water_df),
                    "bonds_exported": len(analysis.bond_df)},
    ))
    print(f"{len(loaded.structures)} structures, {len(analysis.water_df)} waters, "
          f"{len(analysis.bond_df)} O–H bonds -> {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
