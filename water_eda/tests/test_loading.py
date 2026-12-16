"""Upload validation, identifiers, provenance and limits."""

import json

import numpy as np

from water_eda.loading import MAX_FILE_BYTES, MAX_UPLOAD_FILES, load_sample, load_uploads
from water_eda.analysis import run_analysis
from water_eda.detection import DetectionSettings
from conftest import SAMPLE_DIR
from poscar_helpers import make_poscar, water_positions


def _water_text(title="w", shift=0.0):
    o, h1, h2 = water_positions([3.0 + shift, 3.0, 3.0])
    return make_poscar(np.eye(3) * 8.0, [("O", tuple(o)), ("H", tuple(h1)), ("H", tuple(h2))],
                       mode="Cartesian", title=title).encode()


def test_sample_loads_with_manifest_ids_and_provenance():
    ld = load_sample(SAMPLE_DIR)
    assert ld.source_kind == "sample"
    assert "not DFT" in ld.source_label
    assert [s.structure_id for s in ld.structures] == [f"S{i:02d}" for i in range(1, 11)]
    assert all(s.source == "sample" for s in ld.structures)
    assert ld.structures[0].display_formula == "MgCl2·6H2O"


def test_sample_without_manifest_derives_ids_from_filenames(tmp_path):
    (tmp_path / "structures").mkdir()
    src = SAMPLE_DIR / "structures" / "S09_ZnCl2_4H2O.vasp"
    (tmp_path / "structures" / "S09_ZnCl2_4H2O.vasp").write_text(src.read_text())
    ld = load_sample(tmp_path)
    assert ld.structures[0].structure_id == "S09_ZnCl2_4H2O"
    assert ld.manifest is None


def test_invalid_file_is_reported_and_valid_files_continue():
    files = [
        ("good.vasp", _water_text()),
        ("bad.vasp", b"not a structure at all\nreally\n"),
        ("also_good.CONTCAR", _water_text(title="second")),
    ]
    ld = load_uploads(files)
    assert [s.filename for s in ld.structures] == ["good.vasp", "also_good.CONTCAR"]
    assert len(ld.errors) == 1
    assert ld.errors[0][0] == "bad.vasp"
    assert ld.errors[0][1]  # has a cause


def test_no_usable_structures_gives_empty_result_with_errors():
    ld = load_uploads([("junk.txt", b"hello")])
    assert ld.structures == []
    assert len(ld.errors) == 1


def test_duplicate_filenames_get_distinct_ids_and_keep_provenance():
    ld = load_uploads([("CONTCAR", _water_text(shift=0.0)), ("CONTCAR", _water_text(shift=0.1))])
    ids = [s.structure_id for s in ld.structures]
    assert len(set(ids)) == 2
    assert all(s.filename == "CONTCAR" for s in ld.structures)
    an = run_analysis(ld.structures, DetectionSettings())
    assert an.water_df.water_id.is_unique


def test_identical_content_is_noted():
    ld = load_uploads([("a.vasp", _water_text()), ("b.vasp", _water_text())])
    assert len(ld.structures) == 2
    assert any("identical" in n for n in ld.notices)


def test_extension_is_not_a_validity_gate():
    ld = load_uploads([("POSCAR-no-extension", _water_text())])
    assert len(ld.structures) == 1


def test_path_components_are_stripped_from_names():
    ld = load_uploads([("../../evil/CONTCAR", _water_text())])
    assert ld.structures[0].filename == "CONTCAR"


def test_size_and_count_limits():
    big = b"x" * (MAX_FILE_BYTES + 1)
    ld = load_uploads([("big.vasp", big)])
    assert ld.structures == [] and "limit" in ld.errors[0][1]
    many = [(f"f{i}.vasp", _water_text()) for i in range(MAX_UPLOAD_FILES + 1)]
    ld2 = load_uploads(many)
    assert ld2.structures == [] and "too many" in ld2.errors[0][1]


def test_non_utf8_upload_is_rejected():
    ld = load_uploads([("latin.vasp", b"\xff\xfe\x00bad")])
    assert ld.structures == [] and ld.errors


def test_upload_manifest_labels_matched_by_basename():
    manifest = {"structures": [{"structure_id": "MYX", "file": "structures/w.vasp", "compound": "H2O-test"}]}
    ld = load_uploads([("w.vasp", _water_text())], manifest_bytes=json.dumps(manifest).encode())
    assert ld.structures[0].structure_id == "MYX"
    assert ld.structures[0].display_formula == "H2O-test"


def test_bad_manifest_is_ignored_with_notice():
    ld = load_uploads([("w.vasp", _water_text())], manifest_bytes=b"{not json")
    assert len(ld.structures) == 1
    assert ld.notices and "manifest" in ld.notices[0]


def test_upload_source_label_does_not_claim_dft():
    ld = load_uploads([("w.vasp", _water_text())])
    assert "DFT status not asserted" in ld.source_label
    assert ld.structures[0].source == "upload"
