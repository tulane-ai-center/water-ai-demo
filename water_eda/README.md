# Water Across Compounds

A local, browser-based exploratory data analysis (EDA) app for water molecules in periodic
structures. It parses VASP-style geometry files (POSCAR/CONTCAR), identifies H₂O sites from
geometry alone, computes O–H and H–O–H descriptors with minimum-image periodic geometry, and
lets you compare distributions, relationships, aligned molecules and local 3D environments.

> **Synthetic sample — not DFT results.** The bundled fixtures are geometry-only synthetic
> files built to exercise this analysis. They carry no chemical or numerical evidence. Uploaded
> structures are analysed as geometry only; the app does not assert they are DFT outputs.

Out of scope: machine learning, running DFT/MD, energies, charges, dipoles, spectra, and any
claim about stability or bonding.

## Contents of this folder

```
water_eda/                  this application (run everything from here)
  streamlit_app.py          the Streamlit workspace (five views)
  water_eda/                the package
    vasp_parser.py          strict VASP 5+ POSCAR/CONTCAR parser (scale factor, Direct/Cartesian)
    geometry.py             periodic minimum-image geometry for triclinic cells
    detection.py            H2O site detection and rejection rules
    features.py             molecule/bond descriptors and local environment
    analysis.py             pipeline, grouped summaries, correlations, manifest checks
    loading.py              sample folder and upload loading with validation
    export.py               CSV and JSON exports
    viz.py                  Plotly figures
    descriptors.py          descriptor labels, units and levels
    cli.py                  command-line export of the sample (no browser needed)
  tests/                    automated scientific and fixture acceptance tests
  requirements.txt          runtime dependencies
  requirements-dev.txt      adds pytest for running tests
../synthetic_dft_structures/   the companion dataset (README, manifest.json, reference CSV, structures/)
../water_molecule_eda_spec.md  the specification this app implements
```

## Installation

Tested with Python 3.12 (other 3.10+ versions are not tested). Run these from the `water_eda` folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

On Windows use `.venv\Scripts\pip` and `.venv\Scripts\streamlit`. If the folder is inside a
synced directory (such as Dropbox), you may prefer to create the virtual environment elsewhere,
e.g. `python3 -m venv ~/.venvs/water-eda`, and run the same commands with that path.

## Launch the app locally

```bash
.venv/bin/streamlit run streamlit_app.py
```

Then open the URL Streamlit prints (default <http://localhost:8501>). If that port is busy,
add `--server.port 8502`. Nothing is sent over the network; the app runs entirely on your machine.

## Loading data

**Sample dataset.** Click **Load sample dataset** in the sidebar. The app reads the ten
`*.vasp` files in `../synthetic_dft_structures/structures/`. IDs and compound labels come from
`manifest.json` when present. To point at a different copy of the archive, set the environment
variable before launching:

```bash
WATER_EDA_SAMPLE_DIR=/path/to/synthetic_dft_structures .venv/bin/streamlit run streamlit_app.py
```

**Your own structures.** Use **Upload structure files**. Any filename is accepted; validity is
decided by the file contents, so `CONTCAR`, `POSCAR`, `*.vasp` or other names all work. Optionally
upload a `manifest.json` (entries are matched by file basename and may supply `structure_id` and
`compound`). Limits: 1 MB per file, 200 files per upload. Uploaded content is parsed as text only
and is never executed. Files that fail are listed with their name and cause; valid files continue.
ZIP archives are not accepted; extract the archive first and upload the `.vasp` files.

Accepted format: VASP 5+ POSCAR/CONTCAR with explicit element symbols, one scale factor (applied to
the lattice, and to Cartesian positions per VASP's rule), `Direct` or `Cartesian` coordinates,
optional `Selective dynamics` flags (ignored), and trailing velocity blocks (ignored). Rejected
with a stated cause: VASP 4 files, negative (volume) scale factors, per-axis scale triples,
unknown or repeated element symbols, count mismatches, zero-volume lattices, malformed or missing
coordinates, and non-UTF-8 content.

Duplicate filenames receive distinct structure IDs (`CONTCAR`, `CONTCAR_2`, …) while the original
filename is kept as provenance. Identical file contents are noted in the page.

## The analysis

* **Periodicity.** All three dimensions are periodic. Displacements are minimum-image vectors
  found by enumerating translations bounded by the reciprocal lattice, which is exact for
  non-orthogonal cells. Bond lengths are never computed by subtracting wrapped Cartesian positions.
* **Water detection (defaults).** Each H is assigned to its nearest O if that distance is within
  0.85–1.20 Å (inclusive). An H is *ambiguous* if a second O lies inside the window less than
  0.05 Å farther away; ambiguous H are unassigned and every O involved is rejected. An O is an
  H₂O site only if exactly two H are assigned to it, none is ambiguous, and no H whose nearest O it
  is lies outside the window. Rejected O sites and unassigned/ambiguous H are listed in the
  Diagnostics panel with their reason. These are geometric heuristics, not chemical identification.
* **Water IDs** are `<structure_id>:O<oxygen index>`, e.g. `S01:O007`, with 1-based file-order
  atom indices. Hydrogen indices are listed in ascending order. Short and long O–H lengths are
  sorted by length (ties broken by atom index).
* **Descriptors.** `oh_short_A`, `oh_long_A`, `oh_mean_A`, `oh_asymmetry_A` (long − short),
  `hoh_deg` (clamped-cosine angle between the two O→H minimum-image vectors),
  `nearest_metal_O_A` (metal set: alkali, alkaline-earth, Al, 3d transition metals, Ag, Cd),
  `nearest_halide_H_A` (F, Cl, Br, I; a geometric contact, not a verified hydrogen bond),
  `local_neighbor_count` (distinct atom–image pairs within the radius, central molecule excluded),
  and `crosses_boundary` (a bond's minimum image differs from the wrapped direct subtraction).
  Missing values are null (empty in CSV), never zero.
* **Summaries** report n, missing count, mean, median, sample SD (n > 1), min, max and IQR per
  group. Bond-level observations are labelled as bonds and are never treated as independent waters.

## Using the views

Filters (sidebar) select structures, optionally a molecule-level range, and set the detection window,
ambiguity threshold and neighbour radius. Every view updates from the same filtered data. A
single **shared selection** (the "Inspect water molecule" box) is changed by clicking a point in
any chart or by selecting a row in the table.

| Tab | What it shows |
|---|---|
| A · Distributions | Strip plots with boxes (n ≥ 5) for any descriptor; grouped by structure or compound; bond-level descriptor uses two rows per water. Group summary table. |
| B · Relationships | Scatter of any two molecule-level descriptors (default: mean O–H vs H–O–H angle), with excluded-missing counts; optional correlation heatmap with pairwise n. |
| C · Aligned molecules | All filtered waters overlaid with O at the origin, the shorter O–H on +x and the longer in the +y half-plane (equal scale, Å). Subset selector, reset/recentre, detail plot of aligned long-H endpoints, optional displacement from the selected water. |
| D · Local 3D environment | Rotatable Plotly view centred on the O: the central molecule with contiguous O–H bonds, surrounding atoms and periodic images within the radius, nearest metal/halide guides (labelled as distances). Reset camera, toggles, neighbour table. |
| E · Data & export | Sortable water table (click a row to select), bond table, CSV downloads (water- and bond-level), JSON settings/provenance download, and diagnostics (per structure counts, rejected sites, unassigned/ambiguous H, manifest verification, skipped files). |

Chart images can be saved with the camera icon in each chart's toolbar (PNG, offline).

### CSV and JSON exports

* `water_molecules.csv`: one row per water, columns named as in the definitions above, booleans as
  0/1, missing values empty. Reflects the active filters and settings.
* `oh_bonds.csv`: two rows per water with `bond_rank` (1 = short, 2 = long) and the O→H
  displacement components in Å.
* `export_metadata.json`: detection settings, file provenance (SHA-256 of each file), filters,
  row counts, units and conventions.

From the command line (no browser):

```bash
.venv/bin/python -m water_eda.cli ../synthetic_dft_structures --out exports/
```

## Tests

```bash
.venv/bin/python -m pytest
```

The suite (103 tests) covers:

* parser behaviour, scale-factor rules, Direct/Cartesian equivalence, cross-check against ASE's
  reader for all ten fixtures, and rejected-input messages;
* periodic geometry against brute-force translation search, including a sheared cell where
  component-wise rounding fails, a water split across a boundary, and rotation/translation
  invariance;
* detection rules: unassigned H, out-of-window bonds, one/three H on an O, ambiguous protons,
  configurable window and threshold, and a water-free structure;
* acceptance on the sample: 10 structures, 396 atoms, 112 waters, 224 bonds, per-structure counts
  (12 × 8, 8 × 2), 12 boundary-crossing waters, unique H assignments, and a row-by-row comparison
  against `reference_geometry.csv` (lengths and nearest contacts within 1e-5 Å, angles within 1e-3°,
  indices and boundary flags exact). The reference file is used only in tests, never by the app;
* changed coordinates propagate into results, an unseen compound (with F and K) is analysed from its
  own coordinates, and a missing metal yields null rather than zero;
* upload validation, duplicate names, size and count limits, manifest matching, exports and CLI.

## Verification performed

The sample was checked in a browser against the spec's manual checks: the header shows 10 / 112 /
224 with the synthetic notice; selecting only S09 gives 8 waters and 16 bonds in the counts, plots,
table and the water CSV (8 rows, all S09); clearing and restoring filters works; a
boundary-crossing water (S01:O013) renders central O–H bonds of 0.9827 and 0.9684 Å in 3D; a
row selected in the table updates the shared selection; an invalid upload is reported with its
cause while a valid one loads; the layout stacks at mobile width.

## Limitations

* Geometry only. Descriptors describe a static structure in one cell; they do not establish
  energetics, polarisation, dynamics or hydrogen-bond strength.
* Water detection is a distance heuristic. Hydroxide, shared-proton and strongly distorted
  environments can be rejected or misclassified; rejected sites are listed rather than hidden.
* Site counts are per simulation cell. The tool does not detect symmetry or infer independent
  observations.
* The metal and halide element sets are fixed constants (see `water_eda/features.py`).
* Single scale factor only; per-axis scale triples and negative (volume) scale factors are rejected.
* VASP 4 files and ZIP uploads are not supported. Trailing data such as velocities is ignored.
* The sample fixtures are small (≤ 42 atoms). Performance on large user cells has not been measured.
