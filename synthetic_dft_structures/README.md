# Synthetic DFT-like output: hydrated structures

## Purpose and provenance

Ten independently constructed, periodic atomic geometries for an exploratory data analysis (EDA) demonstration. These are **synthetic fixtures**, not experimental crystal structures, predictions, or results of actual DFT calculations. They are written in the geometry-output format used by VASP (CONTCAR, which has the same layout as POSCAR). No total energies, forces, dipoles, charge densities, vibrational frequencies, temperature, convergence status, or other DFT properties have been fabricated. The formulas denote illustrative stoichiometries, not claims of the existence or stability of particular crystalline hydrate phases.

All structures contain two formula units of a metal dihalide with water. The metallic species, halide species, coordination motifs, bond lengths, angles, and local contacts are intentionally varied. Several donor bonds were artificially elongated to create exploratory variation. Do not use these fixtures to infer actual chemistry or numerical results for these compounds.

## What's included

- `structures/`: exactly ten VASP geometry-output files (`.vasp`; CONTCAR layout). Each file includes a scale of 1, three lattice vectors (angstrom), element symbols, element counts, a Direct coordinate marker, and fractional coordinates. All three dimensions are periodic.
- `manifest.json`: identifies the ten structures, synthetic composition labels, relative paths, expected atom and water counts, and numbers of boundary-crossing waters.
- `reference_geometry.csv`: independently extracted geometric reference values from the serialized coordinates, provided solely for validating an implementation. Your visualization should parse and analyze the actual geometry files, not read these answers as its observations.

| ID | Illustrative composition | Formula units | Atoms | Water molecules |
|---|---|---:|---:|---:|
| S01 | MgCl2·6H2O | 2 | 42 | 12 |
| S02 | MgBr2·6H2O | 2 | 42 | 12 |
| S03 | MgI2·6H2O | 2 | 42 | 12 |
| S04 | CaCl2·6H2O | 2 | 42 | 12 |
| S05 | CaBr2·6H2O | 2 | 42 | 12 |
| S06 | CaI2·6H2O | 2 | 42 | 12 |
| S07 | SrCl2·6H2O | 2 | 42 | 12 |
| S08 | SrBr2·6H2O | 2 | 42 | 12 |
| S09 | ZnCl2·4H2O | 2 | 30 | 8 |
| S10 | ZnBr2·4H2O | 2 | 30 | 8 |
| Total | 10 structures | 20 | 396 | 112 |

## Geometry notes and reference conventions

- Convert fractional coordinates f to Cartesian coordinates using the lattice vectors (row-vector convention: r = f @ lattice). The lattice matrices include both orthogonal and mildly non-orthogonal cells.
- Use minimum-image distances (or a tested periodic neighbor search) for assigning hydrogen atoms to oxygen atoms. Each hydrogen has exactly one oxygen within 1.20 angstrom; each water oxygen has exactly two such hydrogens. Every structure contains at least one water split across a periodic cell boundary; there are 12 such waters across the ten fixtures.
- The supplied files use 1-based atom indices in file order. `water_id` is the structure ID followed by `:O` and the zero-padded (at least three digits) oxygen atom index. Hydrogen indices are ordered by file index, whereas short and long lengths are sorted by magnitude, independent of index.
- `oh_short_A` and `oh_long_A` are the two sorted O–H lengths; `hoh_deg` is the angle calculated from minimum-image O→H displacement vectors (degrees).
- `nearest_metal_O_A` is the minimum periodic distance from water oxygen to any metal atom (Mg, Ca, Sr, Zn). `nearest_halide_H_A` is the minimum periodic distance from either water hydrogen to any halide atom (Cl, Br, I). A short H···halide distance is a contact descriptor, not by itself proof of a hydrogen bond.
- `crosses_boundary` = 1 if a water's directly subtracted, wrapped O–H coordinates have a Cartesian distance above 1.20 Å although the periodic O–H distance is within the water detection range. Otherwise it is 0.
- Molecular counts are site counts in the provided cell, not numbers of symmetry-independent experimental observations. No space-group assignment is provided.

## Validation

The coordinates were written to disk and re-read. Each atom's element and position were reconstructed, hydrogen-to-oxygen assignments were recovered from periodic distances, all water O–H lengths were between 0.85 and 1.20 Å, and all expected waters were found with unique H assignments. The dataset also contains deliberate periodic-wrap cases. Reference quantities are rounded to eight decimal places; reasonable comparison tolerances are 0.00001 Å and 0.001°.

A real VASP geometry may have other elements, different topology, ambiguous protons, more complex lattice geometry, and varying format conventions. The synthetic fixtures are an exercise, not an exhaustive parser test.
