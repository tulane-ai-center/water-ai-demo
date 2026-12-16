"""Exports: explicit columns, 0/1 booleans, empty cells for nulls, and metadata content."""

import csv
import io
import json

import numpy as np

from water_eda.analysis import run_analysis
from water_eda.detection import DetectionSettings
from water_eda.export import bond_csv, metadata_json, water_csv
from water_eda.loading import load_sample
from water_eda.cli import main as cli_main
from conftest import SAMPLE_DIR


def _rows(data: bytes):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def test_water_csv_columns_and_booleans():
    an = run_analysis(load_sample(SAMPLE_DIR).structures, DetectionSettings())
    rows = _rows(water_csv(an.water_df))
    assert len(rows) == 112
    assert {"water_id", "oh_short_A", "oh_long_A", "hoh_deg", "nearest_metal_O_A",
            "nearest_halide_H_A", "local_neighbor_count", "crosses_boundary", "source_file"} <= set(rows[0])
    assert set(r["crosses_boundary"] for r in rows) <= {"0", "1"}
    assert sum(int(r["crosses_boundary"]) for r in rows) == 12


def test_nulls_are_empty_cells_not_zero():
    from poscar_helpers import make_poscar, water_positions
    from water_eda.loading import load_uploads
    o, h1, h2 = water_positions([3.0, 3.0, 3.0])
    text = make_poscar(np.eye(3) * 8.0, [("O", tuple(o)), ("H", tuple(h1)), ("H", tuple(h2))], mode="Cartesian")
    an = run_analysis(load_uploads([("w.vasp", text.encode())]).structures, DetectionSettings())
    row = _rows(water_csv(an.water_df))[0]
    assert row["nearest_metal_O_A"] == ""
    assert row["nearest_halide_H_A"] == ""


def test_bond_csv_has_two_rows_per_water_with_rank():
    an = run_analysis(load_sample(SAMPLE_DIR).structures, DetectionSettings())
    rows = _rows(bond_csv(an.bond_df))
    assert len(rows) == 224
    ranks = [int(r["bond_rank"]) for r in rows if r["water_id"] == "S09:O007"]
    assert sorted(ranks) == [1, 2]


def test_metadata_documents_settings_and_units():
    loaded = load_sample(SAMPLE_DIR)
    settings = DetectionSettings(neighbor_radius_A=5.0)
    an = run_analysis(loaded.structures, settings)
    meta = json.loads(metadata_json(
        analysis=an, source_label=loaded.source_label, synthetic=True, files_loaded=loaded.structures,
        filters={"structures": "all"}, row_counts={"waters_exported": 112},
    ))
    assert meta["synthetic_sample"] is True
    assert meta["detection_settings"]["neighbor_radius_A"] == 5.0
    assert meta["detection_settings"]["oh_window_min_A"] == 0.85
    assert len(meta["files"]) == 10
    assert "angstrom" in meta["units"]["length"]


def test_cli_writes_exports(tmp_path):
    code = cli_main([str(SAMPLE_DIR), "--out", str(tmp_path)])
    assert code == 0
    assert len(_rows((tmp_path / "sample_water_molecules.csv").read_bytes())) == 112
    assert len(_rows((tmp_path / "sample_oh_bonds.csv").read_bytes())) == 224
    assert (tmp_path / "sample_export_metadata.json").exists()


def test_cli_fails_cleanly_without_structures(tmp_path):
    (tmp_path / "structures").mkdir()
    assert cli_main([str(tmp_path), "--out", str(tmp_path / "o")]) == 1
