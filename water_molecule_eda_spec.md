# Water Across Compounds
## Implementation specification for an agentic coding solution

### 1. Objective and scope

Build a small, local, browser-based exploratory data analysis application for comparing water molecules embedded in different compounds, starting from optimized atomic geometries produced by (or formatted like) DFT simulations. A scientist should be able to load structures, identify H2O sites, calculate geometric descriptors, compare distributions, and inspect individual water molecules in their local 3D environments.

Use the companion synthetic dataset to develop and test the application. These are geometry-only synthetic VASP-style outputs, not genuine DFT results. The tool must visibly distinguish the sample dataset from real user-provided data.

**Out of scope:** machine learning, training or prediction, running DFT or molecular dynamics, real-time atomic dynamics, determining stability or bonding from geometry alone, and deriving electronic or vibrational properties from coordinates. Do not invent energies, temperatures, charges, dipoles, or spectra.

### 2. Deliverables and technical approach

Deliver a runnable application repository containing:

- Application source code and clearly separated parsing, molecular geometry, and visualization modules.
- A dependency file (such as `requirements.txt` or `pyproject.toml`) with compatible versions.
- A README with installation, local launch, dataset-loading, and user instructions.
- Automated tests covering the scientific calculations and fixture acceptance criteria below.
- A small sample-data loading workflow using the provided archive.
- A clean, responsive web UI; not a notebook-only solution and not a set of static screenshots.

**Recommended stack (a suggestion, not a requirement):** Python 3, Streamlit for the local web UI, ASE or pymatgen for VASP parsing and periodic geometry, NumPy and pandas for computation, and Plotly for coordinated charts and rotatable 3D plots. An equivalent web stack is acceptable if it meets all behavioral and scientific requirements. Prefer an established crystallographic parser over writing a general-purpose VASP parser from scratch.

No paid services, cloud inference, external APIs, accounts, or network calls are necessary at runtime. The app must work against local structures.

### 3. Input contract

The companion archive, `synthetic_dft_structures.zip`, contains:

```
synthetic_dft_structures/
  README.md
  manifest.json
  reference_geometry.csv
  structures/
    S01_MgCl2_6H2O.vasp
    ...
    S10_ZnBr2_4H2O.vasp
```

Each structure is a VASP CONTCAR/POSCAR-style text file. It has a title, scale, three lattice vectors, element symbols and counts, coordinate mode, and coordinates. The fixture files use Direct (fractional) positions; several have non-orthogonal cells. The user may later supply Cartesian positions. Support these two modes for standard VASP 5+ explicit-symbol files; support or clearly reject optional flags and unsupported variants. For all supported inputs, account for the scale factor using the format's rules rather than assuming it is always 1.

Input requirements:

1. An obvious **Load sample dataset** action that parses the ten supplied structure files. Obtain metadata from the manifest when present; otherwise derive a stable structure identifier from the filename and composition from the parsed element counts.
2. An upload option for one or more local `.vasp` files or files named CONTCAR/POSCAR, with an optional manifest; filename extensions must not be the sole determinant of validity. An optional ZIP upload is useful but not required because users can extract the companion archive locally. If accepting ZIP uploads, restrict file size and count, reject unsafe paths and unsupported members, and do not execute uploaded content.
3. Validate each input, display parse failures with the filename and cause, continue with valid inputs, and provide a clear no-data state if none are usable.
4. Keep structure IDs unique and preserve file provenance. Two separate files with identical nominal composition must remain distinguishable.
5. Record units and source (sample fixture or user-provided). For uploaded structures, do not label the input as a successful DFT calculation unless that status is actually supplied.

**Important:** `reference_geometry.csv` is a validation oracle only. Never use it to supply chart data, water detection answers, or analysis results. The app must calculate all observations from the uploaded structures and respond correctly to changed coordinates or unfamiliar compounds.

### 4. Analysis pipeline

#### 4.1 Parse and normalize

For every structure retain:

- Unique structure ID, filename, display formula, original atom order, element labels, lattice vectors, atomic coordinates, coordinate mode, and periodicity.
- An explicit stable 1-based atom index (matching file order).
- Cartesian coordinates in angstrom, fractional coordinates, and the ability to display periodic images.

For the VASP fixtures assume periodicity in all three dimensions. Use minimum-image displacement calculations from a tested geometry routine, including non-orthogonal cells. Component-wise fractional rounding alone is not generally sufficient for non-orthogonal cells. Never calculate bond lengths simply by subtracting wrapped Cartesian positions.

#### 4.2 Detect water molecules

For this fixture set, assign each hydrogen atom to its nearest oxygen atom under periodic boundary conditions if its distance is between 0.85 and 1.20 Å (inclusive). Then classify an oxygen as an H2O site only if exactly two hydrogens are assigned and there is no ambiguity or out-of-range bond.

- A hydrogen can belong to at most one detected water molecule.
- Make the distance window configurable (default 0.85–1.20 Å). Recompute the analysis when it changes; use clear units. Optionally expose an ambiguity threshold (suggestion: 0.05 Å for nearly equal nearest distances).
- Flag cases where multiple nearby oxygens could own a proton, or where an oxygen has one, three, or other non-two numbers of assigned hydrogens. Do not silently classify such sites as H2O.
- Surface rejected/ambiguous sites and counts in a diagnostic view. For unfamiliar inputs, this geometry-only assignment is a heuristic, not a definitive chemical identification of intact water, hydroxide, or shared-proton environments.
- Unwrap each detected H atom relative to its oxygen using minimum-image vectors so that each molecule is contiguous in visualizations.
- Use IDs such as `S01:O007` (structure ID plus oxygen atom index); retain both H atom indices. Sort the two O–H lengths, not the two chemical identities, for short/long comparisons. Break exact length ties using atom index.

#### 4.3 Calculate features

One row per detected water molecule:

| Feature | Units/type | Definition |
|---|---|---|
| structure_id | string | Unique source structure |
| compound | string | Display formula; not the molecule identifier |
| water_id | string | Stable oxygen-based ID within structure |
| oxygen_atom_index | integer | 1-based file order |
| hydrogen_1_atom_index, hydrogen_2_atom_index | integers | 1-based ascending atom order |
| oh_short_A | Å | Shorter minimum-image O–H distance |
| oh_long_A | Å | Longer minimum-image O–H distance |
| oh_mean_A | Å | Arithmetic mean of both lengths |
| oh_asymmetry_A | Å | Long minus short O–H length |
| hoh_deg | degrees | Angle between the two minimum-image O→H displacement vectors |
| nearest_metal_O_A | Å or null | Nearest periodic metal distance from water O; sample metals are Mg, Ca, Sr, Zn |
| nearest_halide_H_A | Å or null | Minimum periodic distance from either water H to any Cl, Br, or I in the sample; include F if supporting additional halides |
| local_neighbor_count | integer | Atoms/images within a selectable radius of water O, excluding the central molecule and counting distinct periodic neighbors |
| crosses_boundary | boolean | At least one O–H bond is recovered by a periodic image instead of direct wrapped coordinates |
| source_file | string | Original filename |

Use double precision for calculations, clamp the normalized angle cosine to [-1,1], and retain full precision internally. Default display precision: four decimal places (Å) and two decimal places (degrees). Missing descriptors are null, never zero. For arbitrary other compounds, define/document the metal and halide element sets and allow users to inspect the actual nearest element and atom index. Do not call the nearest H···halide distance a verified hydrogen bond.

Also compute a long-form bond table with two rows per detected water, including source IDs, H index, bond length, and short/long rank. Optional local contact descriptors may be added if their geometric definitions and limitations are documented. Do not confuse force magnitudes in a raw output with bond lengths.

#### 4.4 Summarize

Group molecule-level measurements first by structure; provide an explicit optional grouping by compound for datasets with multiple structures per compound. Report n, mean, median, standard deviation (sample SD if n > 1), min, max, and interquartile range for the selected numeric descriptor. Show distributions without pooling O–H bond rows as if they were independent molecules. Display counts of available and missing values.

The sample does not provide symmetry equivalence or independent experimental replicates. Report water sites as observed in each simulation cell; do not silently de-duplicate by guessed symmetry, infer statistical independence, or add significance tests.

### 5. Web page design and interactions

Build a single analysis workspace with clear scientific labels rather than a marketing or dashboard landing page.

#### 5.1 Header and filtering

- Title: **Water Across Compounds**.
- Dataset-load controls, current source label, and count summary (structures, water molecules, O–H bonds).
- Clearly visible **Synthetic sample — not DFT results** notice for sample data.
- Filter panel: multiselect by structure/compound, selectable descriptor(s), optional range filters, molecule detection distance settings, and reset button.
- Default to all ten sample structures, primary descriptor mean O–H length, and a sensible first water molecule for inspection.
- Use consistent colors per structure or compound across charts; include legends, labels, units, and tooltips. Do not rely on color alone.
- All views and downloads must reflect the active dataset and appropriate active filters. Show helpful empty states if filters remove all data.

#### 5.2 View A — Distributions

**Primary question:** How much does water geometry vary within and between different compounds?

- Grouped strip/dot plots with individual data points, plus box plots where there are enough observations. Use violin plots only when a distribution estimate is defensible.
- Descriptor selector: individual O–H bond lengths, mean length, short length, long length, length asymmetry, H–O–H angle, nearest metal, nearest halide contact.
- For individual bond length, plot two observations per water from the bond table (and label counts as bonds). For the remaining descriptors, plot one point per water.
- Hover reveals compound, structure ID, water ID, and value; clicking a molecule-level point selects that molecule. For a bond point reveal bond rank and select its parent molecule.
- Pair with compact group summary statistics and visible axis units. Use meaningful bounds rather than forcing bond lengths or angles to start at zero.

#### 5.3 View B — Relationships

**Primary question:** Are changes in one water property associated with another or with local chemistry?

- Interactive scatterplot, one dot per molecule.
- Independent X and Y descriptor selectors. Default X = mean O–H bond length (Å); Y = H–O–H angle (°).
- Additional suggested views: nearest metal–O distance versus mean O–H length, nearest halide–H contact versus length asymmetry, short versus long O–H length.
- Color and/or distinguish groups consistently; display points with missing X/Y outside the chart count rather than as zeros.
- Hover and point selection as above. Optional correlation heatmap: use molecule-level data, show sample sizes, use pairwise available values, and handle constant features. Relationships here are descriptive, not causal.

#### 5.4 View C — Aligned molecules and geometry deviations

**Primary question:** Can we see differences in the internal shapes directly?

- Overlay the filtered water molecules as line-and-atom structures in a common molecular plane. Place O at the origin and orient a consistently selected O–H vector (suggested: short bond) along +X, placing the other H in the +Y half-plane. Use the true minimum-image vectors and preserve distances and angles.
- Use equal physical scale on X/Y, units in Å, translucent lines and markers, and group coloring. Highlight a selected water distinctly.
- Include selectable comparison subsets (e.g., two compounds) and a reset/recenter action. Display how the alignment treats H exchange.
- Provide a detail view for small differences, such as a scatterplot of aligned H endpoint positions with tightly fitted, clearly labeled axes; optionally show displacement from the selected reference geometry separately. If offering magnification, label it explicitly and do not present exaggerated structures as physically accurate.
- Provide a table or annotations showing both O–H lengths, asymmetry, and angle for the currently selected water. Avoid using different axis scales to make molecular shapes look different.

#### 5.5 View D — Local 3D environment

**Primary question:** What surrounding atoms may explain an unusual water geometry?

- Select a molecule from the dropdown or any compatible chart and table. Show its O and two H atoms and their local periodic neighbors in a rotatable, zoomable Plotly/3Dmol.js or equivalent 3D viewer.
- Center the view on the selected oxygen at (0,0,0). Construct contiguous O→H coordinates and periodic neighbor images within a radius around that oxygen. Default radius 4.0 Å; offer an adjustable range (e.g., 2–8 Å). If multiple periodic images are in range, label/count distinct image instances. Deduplicate by atom index plus lattice translation, not just element or wrapped position.
- Show the central water in a contrasting color/style; draw actual O–H bonds for it. Other atoms are colored by element and shown as spheres (optional contextual bonds only if explicitly inferred and styled differently). Include an element legend.
- Hover reveals element, atom index, image translation if relevant, Cartesian position relative to the selected oxygen, and distance from the central oxygen.
- Optionally show closest metal/halide contact guides using dashed lines and label them as distances, not established bonds. Support toggle for surrounding atoms and distances.
- Include a reset-camera button. Preserve a consistent aspect ratio and default camera.
- Include a compact local-neighbor table and selected-water metrics. The 3D viewer must work offline after dependencies are installed.

#### 5.6 View E — Data and export

- A sortable/filterable water-level table with source and all computed descriptors; optional tab for bond-level data. Provide diagnostics for skipped files and oxygen/proton assignment issues.
- Clicking a water row changes the shared molecule selection (or a clearly labeled molecule selector provides an equivalent action if the chosen framework cannot support row selection).
- Download current filtered molecule-level and bond-level data as CSV using explicit column names/units. Include metadata on the distance window and selected files either in a separate JSON export or an accompanying settings download.
- Offer graph image export where supported by the chart library. All displayed numbers and exported numbers should come from the same computation.

### 6. Suggested implementation order

1. Read the provided fixture README and inspect the actual structure files plus the manifest.
2. Implement parsing, stable IDs, periodic geometry, water detection, and unit tests. Confirm results against the independent reference CSV before creating plots.
3. Implement dataset loading, filters, shared selection state, and error/empty handling.
4. Build molecule-level table, bond-level table, group summaries, and CSV export.
5. Build the distribution and relationship plots, then the aligned overlay and 3D local environment.
6. Wire coordinated interactions; filters update views and a supported chart/table selection updates the inspector. Provide an accessible selection alternative if a chart API cannot emit events.
7. Run automated tests, then launch the local app and manually verify the happy path and failure states in the browser. Fix any issues. Document launch commands, supported formats, and limitations.

Keep scientific calculations testable outside the web framework. Cache parsed data by file content and analysis settings, not just filename. Avoid unnecessary recomputation for UI changes that do not affect analysis. Do not hardcode sample IDs, formulas, counts, or computed values into the application; the manifest may be used for labels and fixture verification, not molecule extraction.

### 7. Acceptance criteria and tests

#### Automated scientific checks

The unmodified sample must produce:

- Exactly 10 successfully loaded structures and 396 total atoms.
- Exactly 112 detected water molecules and 224 O–H bonds at default settings.
- S01–S08: 12 waters each; S09–S10: 8 waters each.
- 12 waters crossing periodic boundaries in total, including at least one in each structure.
- Every water has two distinct H indices; no H index is assigned to two distinct waters in the same structure.
- `oh_short_A <= oh_long_A`; every default fixture bond is within the detection window. Angles are finite and between 0 and 180 degrees.
- Match every molecule in `reference_geometry.csv` by structure ID and oxygen index. Compare short/long lengths and nearest contacts within 1e-5 Å and angle within 1e-3 degrees. Compare indices and boundary indicator exactly. Verify the manifest counts but compute observations independently.

Additional tests must cover:

- Known three-atom water geometry and a water rotated/translated with unchanged internal descriptors.
- A water split across a periodic boundary; its O–H distance must be the minimum-image distance, not the cell-length-scale direct subtraction.
- Non-orthogonal PBC geometry (use a tested reference or brute-force periodic images in a bounded test).
- An unassigned H, an O with the wrong number of H neighbors, an ambiguous assignment, invalid element/atom counts, invalid lattice, duplicate filenames/IDs, and a valid structure containing no water.
- A modified geometry file and an unseen structure: output must follow changed coordinates rather than fixed reference data.
- Missing contact feature when no eligible metal/halide is present.

#### Manual UI checks

- Load sample; the page shows 10 structures, 112 water molecules and 224 bonds with a visible synthetic notice.
- Select only S09; the relevant counts, plots, table and CSV contain 8 water molecules (16 bonds) and no unrelated structures. Restore filters.
- Change relationship axes; labels, units, data points and missing-value counts update.
- Select a boundary-crossing water; both central O–H bonds render at ordinary bond length. Change the environment radius; nearby atom/image counts update and selection remains coherent.
- Rotate and zoom the 3D view; inspect central geometry and reset camera.
- Select a highly asymmetric water from a chart/table; inspect the same water in the 2D overlay, 3D view and data table.
- Test empty filters, invalid file, upload of a valid structure, and the two CSV exports. Ensure no unreported errors, stale selections, blank screens or unreadable units.
- Inspect layout at desktop and narrower widths; no unintended clipping, chart overlap, or hidden essential controls.

### 8. Scientific limits and future extensions

A geometry-only CONTCAR contains a static structure. Geometric features cannot establish electronic polarization, actual hydrogen-bond energies, dynamic behavior, or differences in real-world stability. All sample trends were imposed by synthetic construction and have no evidentiary significance. They are useful only to test EDA and visualization behavior.

Real DFT datasets should preserve calculation settings, relaxation status, temperature if applicable, and structural provenance. Comparable interpretations require consistent methods. If later materials include trajectories or electronic-structure outputs, extend the input contract separately. Those extensions and machine learning are explicitly not part of this first implementation.
