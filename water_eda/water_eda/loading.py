"""Loading structures from the sample archive folder or from user uploads.

Filename extensions are not used to decide validity: every candidate is parsed and
failures are reported with the filename and cause.  Manifest metadata (IDs and
compound labels) is used when present; sample structures are discovered from the
``structures`` directory rather than from the manifest.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .vasp_parser import Structure, VaspParseError, parse_vasp_text

MAX_UPLOAD_FILES = 200
MAX_FILE_BYTES = 1_000_000  # 1 MB per structure file
MAX_MANIFEST_BYTES = 1_000_000

SAMPLE_LABEL = "Synthetic sample — not DFT results"
UPLOAD_LABEL = "User-provided structures (DFT status not asserted)"


@dataclass
class LoadResult:
    structures: list = field(default_factory=list)
    errors: list = field(default_factory=list)  # (filename, message)
    notices: list = field(default_factory=list)
    manifest: dict | None = None
    source_label: str = ""
    source_kind: str = "none"  # "sample" | "upload" | "none"


def _sanitize_id(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._-")
    return cleaned or "structure"


def _unique_id(base: str, used: set[str]) -> str:
    if base not in used:
        return base
    k = 2
    while f"{base}_{k}" in used:
        k += 1
    return f"{base}_{k}"


def _manifest_lookup(manifest: dict | None) -> dict:
    """Map basename -> manifest entry, and structure_id -> entry."""
    lookup: dict = {}
    if not manifest:
        return lookup
    for entry in manifest.get("structures", []):
        file_value = str(entry.get("file", ""))
        if file_value:
            lookup[Path(file_value).name] = entry
    return lookup


def load_sample(sample_dir: str | Path) -> LoadResult:
    """Parse every ``*.vasp`` file in ``<sample_dir>/structures``."""
    root = Path(sample_dir)
    result = LoadResult(source_label=SAMPLE_LABEL, source_kind="sample")
    struct_dir = root / "structures"
    if not struct_dir.is_dir():
        result.errors.append((str(root), "sample directory has no 'structures' folder"))
        return result

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        try:
            result.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            result.notices.append(f"manifest.json could not be read and was ignored: {exc}")
    lookup = _manifest_lookup(result.manifest)

    used: set[str] = set()
    for path in sorted(struct_dir.glob("*.vasp")):
        entry = lookup.get(path.name)
        base = str(entry["structure_id"]) if entry and entry.get("structure_id") else _sanitize_id(path.stem)
        sid = _unique_id(base, used)
        used.add(sid)
        try:
            text = path.read_text(encoding="utf-8")
            struct = parse_vasp_text(
                text,
                filename=path.name,
                structure_id=sid,
                source="sample",
                compound=(entry or {}).get("compound"),
            )
            result.structures.append(struct)
        except (OSError, UnicodeDecodeError, VaspParseError) as exc:
            result.errors.append((path.name, str(exc)))

    if not result.structures and not result.errors:
        result.errors.append((str(struct_dir), "no .vasp files found in the sample folder"))
    return result


def load_uploads(files, manifest_bytes: bytes | None = None) -> LoadResult:
    """Parse uploaded files.

    ``files`` is an iterable of ``(filename, data_bytes)``.  Optional ``manifest_bytes``
    is a JSON manifest whose entries are matched by file basename.
    """
    result = LoadResult(source_label=UPLOAD_LABEL, source_kind="upload")
    files = list(files)
    if len(files) > MAX_UPLOAD_FILES:
        result.errors.append(("(upload)", f"too many files: {len(files)} (limit {MAX_UPLOAD_FILES})"))
        return result

    if manifest_bytes:
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            result.notices.append("manifest is larger than 1 MB and was ignored")
        else:
            try:
                result.manifest = json.loads(manifest_bytes.decode("utf-8"))
                if not isinstance(result.manifest, dict):
                    raise ValueError("top-level JSON value must be an object")
            except (UnicodeDecodeError, ValueError) as exc:
                result.notices.append(f"manifest could not be parsed and was ignored: {exc}")
                result.manifest = None
    lookup = _manifest_lookup(result.manifest)

    used: set[str] = set()
    for raw_name, data in files:
        name = Path(str(raw_name).replace("\\", "/")).name or "(unnamed)"
        if len(data) > MAX_FILE_BYTES:
            result.errors.append((name, f"file is {len(data)} bytes; the limit is {MAX_FILE_BYTES}"))
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            result.errors.append((name, "file is not UTF-8 text"))
            continue
        entry = lookup.get(name)
        base = str(entry["structure_id"]) if entry and entry.get("structure_id") else _sanitize_id(Path(name).stem)
        sid = _unique_id(base, used)
        used.add(sid)
        try:
            result.structures.append(parse_vasp_text(
                text, filename=name, structure_id=sid, source="upload",
                compound=(entry or {}).get("compound"),
            ))
        except VaspParseError as exc:
            result.errors.append((name, str(exc)))

    dupes = _duplicate_contents(result.structures)
    for group in dupes:
        result.notices.append(
            "identical file contents: " + ", ".join(s.filename + f" ({s.structure_id})" for s in group)
        )
    return result


def _duplicate_contents(structures: list[Structure]) -> list[list[Structure]]:
    by_hash: dict[str, list[Structure]] = {}
    for s in structures:
        by_hash.setdefault(s.content_sha256, []).append(s)
    return [g for g in by_hash.values() if len(g) > 1]
