"""Water Across Compounds — local Streamlit workspace.

Run with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from water_eda.analysis import aligned_table, correlation_matrix, run_analysis, summarize, verify_manifest
from water_eda.descriptors import DEFAULT_DISTRIBUTION, DEFAULT_X, DEFAULT_Y, DESCRIPTORS, MOLECULE_DESCRIPTOR_KEYS
from water_eda.detection import DetectionSettings
from water_eda.export import bond_csv, metadata_json, water_csv
from water_eda.features import local_environment
from water_eda.loading import load_sample, load_uploads
from water_eda import viz

APP_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = Path(os.environ.get("WATER_EDA_SAMPLE_DIR", APP_ROOT.parent / "synthetic_dft_structures"))

DEFAULT_SETTINGS = {"oh_min": 0.85, "oh_max": 1.20, "ambiguity": 0.05, "radius": 4.0}
# Widget keys carry a reset generation so that 'Reset' creates fresh widgets with their defaults.

st.set_page_config(page_title="Water Across Compounds", layout="wide", page_icon="💧")


# ----------------------------------------------------------------------------- cached work
@st.cache_data(show_spinner="Parsing sample structures…")
def cached_sample(sample_dir: str):
    return load_sample(sample_dir)


@st.cache_data(show_spinner="Parsing uploaded structures…")
def cached_uploads(files: tuple, manifest: bytes | None):
    return load_uploads(files, manifest)


@st.cache_data(show_spinner="Detecting waters and computing geometry…")
def cached_analysis(structures: tuple, settings: DetectionSettings):
    return run_analysis(list(structures), settings)


# ----------------------------------------------------------------------------- session helpers
def _use_sample():
    st.session_state["source"] = "sample"


def _mark_upload():
    if st.session_state.get("uploads"):
        st.session_state["source"] = "upload"


def _set_inspect():
    st.session_state["selected_water"] = st.session_state.get("inspect_box")


def _reset_all():
    st.session_state["reset_gen"] = st.session_state.get("reset_gen", 0) + 1
    st.session_state["selected_water"] = None
    st.session_state.pop("inspect_box", None)


def _extract_plot_water(state):
    """Water ID and signature from a Plotly on_select state, or (None, None)."""
    try:
        points = state["selection"]["points"]
    except (KeyError, TypeError):
        return None, None
    if not points:
        return None, None
    first = points[0]
    cd = first.get("customdata")
    wid = cd[0] if isinstance(cd, (list, tuple)) else cd
    return (str(wid) if wid is not None else None), repr(points)


def _extract_table_water(tag: str, state):
    try:
        rows = state["selection"]["rows"]
    except (KeyError, TypeError):
        return None, None
    ids = st.session_state.get(f"tbl_ids_{tag}", [])
    if not rows or not ids:
        return None, None
    pos = rows[0]
    if pos >= len(ids):
        return None, None
    return ids[pos], f"row:{pos}:{ids[pos]}"


def _consume_selection_events(inspect_ids: list[str]):
    """Turn new chart/table selections into the shared water selection (once per new event)."""
    sources = [
        ("dist_chart", "plot"), ("rel_chart", "plot"), ("aligned_chart", "plot"),
        ("water_table", "table"),
    ]
    for tag, kind in sources:
        state = st.session_state.get(tag)
        if state is None:
            continue
        if kind == "plot":
            wid, sig = _extract_plot_water(state)
        else:
            wid, sig = _extract_table_water(tag, state)
        if wid is None:
            continue
        marker_key = f"last_event_{tag}"
        if st.session_state.get(marker_key) == sig:
            continue
        st.session_state[marker_key] = sig
        if wid in inspect_ids:
            st.session_state["selected_water"] = wid
            st.session_state["inspect_box"] = wid


def _format_num(v, decimals=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{decimals}f}"


# ----------------------------------------------------------------------------- load data
st.session_state.setdefault("source", "sample")
st.session_state.setdefault("camera_nonce", 0)
st.session_state.setdefault("reset_gen", 0)
G = st.session_state["reset_gen"]
st.session_state.setdefault("aligned_nonce", 0)

with st.sidebar:
    st.header("Data")
    st.button("Load sample dataset", on_click=_use_sample, type="primary", use_container_width=True,
              help=f"Parses the ten fixtures in {SAMPLE_DIR}")
    st.file_uploader(
        "Upload structure files (.vasp, CONTCAR, POSCAR…)", accept_multiple_files=True, key="uploads",
        on_change=_mark_upload,
        help="Any filename is accepted; content is validated. Max 1 MB per file, 200 files.",
    )
    manifest_upload = st.file_uploader("Optional manifest.json (labels and counts)", type=["json"],
                                       key="manifest_upload")

loaded = None
if st.session_state["source"] == "sample":
    loaded = cached_sample(str(SAMPLE_DIR))
elif st.session_state.get("uploads"):
    files = tuple((f.name, f.getvalue()) for f in st.session_state["uploads"])
    manifest_bytes = manifest_upload.getvalue() if manifest_upload is not None else None
    loaded = cached_uploads(files, manifest_bytes)

# ----------------------------------------------------------------------------- settings
with st.sidebar:
    st.header("Molecule detection")
    with st.expander("Distance window and settings", expanded=False):
        oh_min = st.number_input("O–H minimum (Å)", min_value=0.01, max_value=5.0, step=0.01,
                                 value=DEFAULT_SETTINGS["oh_min"], format="%.2f", key=f"oh_min_{G}")
        oh_max = st.number_input("O–H maximum (Å)", min_value=0.01, max_value=5.0, step=0.01,
                                 value=DEFAULT_SETTINGS["oh_max"], format="%.2f", key=f"oh_max_{G}")
        ambiguity = st.number_input("Ambiguity threshold (Å)", min_value=0.0, max_value=1.0, step=0.01,
                                    value=DEFAULT_SETTINGS["ambiguity"], format="%.2f", key=f"ambiguity_{G}",
                                    help="Two oxygens within the window whose distances differ by less than this are ambiguous.")
        radius = st.slider("Local environment radius (Å)", min_value=2.0, max_value=8.0,
                           value=DEFAULT_SETTINGS["radius"], step=0.5, key=f"radius_{G}",
                           help="Used for local neighbour counts and the 3D view.")
    try:
        settings = DetectionSettings(oh_min_A=float(oh_min), oh_max_A=float(oh_max),
                                     ambiguity_A=float(ambiguity), neighbor_radius_A=float(radius))
    except ValueError as exc:
        st.error(f"Invalid detection settings: {exc}")
        st.stop()

# ----------------------------------------------------------------------------- header
st.title("Water Across Compounds")

if loaded is None:
    st.info("No structures are loaded. Click **Load sample dataset** in the sidebar, or upload structure files.")
    st.stop()

if loaded.source_kind == "sample":
    st.warning("**Synthetic sample — not DFT results.** Geometry-only fixtures used to exercise this "
               "analysis; they carry no chemical or numerical evidence.", icon="⚠️")
else:
    st.info("**User-provided structures.** Analysed as geometry only; this tool does not assert that they are "
            "DFT outputs or converged calculations.", icon="ℹ️")

for fname, msg in loaded.errors:
    st.error(f"Skipped **{fname}**: {msg}")
for note in loaded.notices:
    st.caption(note)

if not loaded.structures:
    st.error("No usable structures. Check the file errors above, upload valid POSCAR/CONTCAR files, or load the sample.")
    st.stop()

analysis = cached_analysis(tuple(loaded.structures), settings)
water_all = analysis.water_df
bond_all = analysis.bond_df

# ----------------------------------------------------------------------------- filters
all_struct_ids = [s.structure_id for s in loaded.structures]
DATASET_SIG = hashlib.md5("|".join(all_struct_ids).encode()).hexdigest()[:8]
with st.sidebar:
    st.header("Filters")
    chosen_structs = st.multiselect(
        "Structures", options=all_struct_ids, default=all_struct_ids, key=f"f_structs_{G}_{DATASET_SIG}",
        format_func=lambda sid: f"{sid} — {analysis.structure_table.set_index('structure_id').loc[sid, 'compound']}"
        if sid in set(analysis.structure_table.structure_id) else sid,
    )
    range_on = st.checkbox("Filter molecules by a descriptor range", value=False, key=f"f_range_on_{G}")
    range_desc = st.selectbox("Range descriptor", MOLECULE_DESCRIPTOR_KEYS, key=f"f_range_desc_{G}",
                              format_func=lambda k: DESCRIPTORS[k].label, disabled=not range_on)
    desc_info = DESCRIPTORS[range_desc]
    col_vals = pd.to_numeric(water_all[range_desc], errors="coerce").dropna() if len(water_all) else pd.Series(dtype=float)
    lo_default = float(col_vals.min()) if len(col_vals) else 0.0
    hi_default = float(col_vals.max()) if len(col_vals) else 0.0
    c1, c2 = st.columns(2)
    range_lo = c1.number_input("Min", value=lo_default, format="%.4f", key=f"f_range_lo_{G}_{range_desc}",
                               disabled=not range_on)
    range_hi = c2.number_input("Max", value=hi_default, format="%.4f", key=f"f_range_hi_{G}_{range_desc}",
                               disabled=not range_on)
    st.button("Reset filters and settings", on_click=_reset_all, use_container_width=True)

water_f = water_all[water_all.structure_id.isin(chosen_structs)] if len(water_all) else water_all
if range_on and len(water_f):
    vals = pd.to_numeric(water_f[range_desc], errors="coerce")
    water_f = water_f[vals.between(range_lo, range_hi)]
bond_f = bond_all[bond_all.water_id.isin(water_f.water_id)] if len(bond_all) else bond_all

# ----------------------------------------------------------------------------- inspection state
inspect_ids = water_f.water_id.tolist()
_consume_selection_events(inspect_ids)
selected = st.session_state.get("selected_water")
if selected not in inspect_ids:
    selected = inspect_ids[0] if inspect_ids else None
    st.session_state["selected_water"] = selected
    st.session_state["inspect_box"] = selected
elif st.session_state.get("inspect_box") != selected:
    st.session_state["inspect_box"] = selected

colors = viz.color_map(analysis.structure_table.structure_id) if len(analysis.structure_table) else {}
compound_colors = viz.color_map(analysis.structure_table.compound) if len(analysis.structure_table) else {}

# Counts header
r1c1, r1c2 = st.columns(2)
r1c1.metric("Structures", f"{len(chosen_structs)} / {len(all_struct_ids)}")
r1c2.metric("Water molecules", f"{len(water_f)} / {len(water_all)}")
r2c1, r2c2 = st.columns(2)
r2c1.metric("O–H bonds", f"{len(bond_f)} / {len(bond_all)}")
r2c2.metric("Waters crossing a boundary", int(water_f.crosses_boundary.sum()) if len(water_f) else 0)
st.caption(f"Source: {loaded.source_label} · Detection window {settings.oh_min_A:.2f}–{settings.oh_max_A:.2f} Å · "
           f"ambiguity {settings.ambiguity_A:.2f} Å · neighbour radius {settings.neighbor_radius_A:.1f} Å")

if not chosen_structs:
    st.warning("No structures are selected. Choose at least one structure in the sidebar.")
    st.stop()

if water_all.empty:
    st.info("The loaded structures contain no detected water molecules at the current settings. "
            "See the Data & export tab for rejected oxygen sites and unassigned hydrogens.")
    st.stop()

if len(water_f) == 0:
    st.info("Current filters remove every water molecule. Adjust the structure selection or range filter, "
            "or use **Reset filters and settings**.")

# Inspector bar (shared selection for all views)
ins1, ins2 = st.columns([2, 3])
with ins1:
    if inspect_ids:
        st.selectbox("Inspect water molecule", inspect_ids, key="inspect_box", on_change=_set_inspect,
                     help="Click points or table rows in the views to change this selection.")
with ins2:
    if selected:
        row = water_f[water_f.water_id == selected].iloc[0]
        cross = " · crosses a periodic boundary" if row.crosses_boundary else ""
        st.markdown(
            f"**{selected}** · {row.compound} · O index {row.oxygen_atom_index}, H {row.hydrogen_1_atom_index} & "
            f"{row.hydrogen_2_atom_index} · O–H {_format_num(row.oh_short_A)} / {_format_num(row.oh_long_A)} Å · "
            f"H–O–H {_format_num(row.hoh_deg, 2)}°{cross}"
        )

tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs([
    "A · Distributions", "B · Relationships", "C · Aligned molecules", "D · Local 3D environment",
    "E · Data & export",
])

# ----------------------------------------------------------------------------- View A
with tab_a:
    st.subheader("How much does water geometry vary within and between compounds?")
    d1, d2 = st.columns([3, 2])
    dist_key = d1.selectbox("Descriptor", list(DESCRIPTORS), index=list(DESCRIPTORS).index(DEFAULT_DISTRIBUTION),
                            format_func=lambda k: f"{DESCRIPTORS[k].label} ({DESCRIPTORS[k].unit})", key=f"dist_desc_{G}")
    group_mode = d2.radio("Group by", ["Structure", "Compound"], horizontal=True, key=f"dist_group_{G}")
    desc = DESCRIPTORS[dist_key]
    frame = bond_f if desc.table == "bond" else water_f
    group_col = "structure_id" if group_mode == "Structure" else "compound"
    if frame.empty:
        st.info("No observations match the current filters.")
    else:
        obs_word = "bond" if desc.table == "bond" else "molecule"
        st.caption(
            f"One point per {obs_word} observation"
            + (" — each water contributes two O–H bonds; bonds from the same molecule are not independent."
               if desc.table == "bond" else ".")
            + " Boxes appear for groups with at least 5 observations. Hover for details; click a point to inspect that water."
        )
        fig = viz.distribution_figure(frame, desc, group_col, dist_key, colors if group_col == "structure_id" else compound_colors,
                                      selected)
        st.plotly_chart(fig, key="dist_chart", on_select="rerun", selection_mode=("points",),
                        use_container_width=True, config={"displaylogo": False})
        summ = summarize(frame, dist_key, group_col)
        summ = summ.rename(columns={group_col: "group", "sd": "sample SD", "q1": "Q1", "q3": "Q3",
                                    "iqr": "IQR", "n_missing": "missing"})
        n_label = "bonds" if desc.table == "bond" else "waters"
        summ.insert(1, "unit", desc.unit)
        st.dataframe(summ[["group", "n", "missing", "mean", "median", "sample SD", "min", "max", "IQR", "unit"]]
                     .rename(columns={"n": f"n ({n_label})"}),
                     hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4f")
                                    for c in ["mean", "median", "sample SD", "min", "max", "IQR"]})

# ----------------------------------------------------------------------------- View B
with tab_b:
    st.subheader("Are changes in one water property associated with another or with local chemistry?")
    x1, x2, x3 = st.columns(3)
    xkey = x1.selectbox("X axis", MOLECULE_DESCRIPTOR_KEYS,
                        index=MOLECULE_DESCRIPTOR_KEYS.index(DEFAULT_X), key=f"rel_x_{G}",
                        format_func=lambda k: f"{DESCRIPTORS[k].label} ({DESCRIPTORS[k].unit})")
    ykey = x2.selectbox("Y axis", MOLECULE_DESCRIPTOR_KEYS,
                        index=MOLECULE_DESCRIPTOR_KEYS.index(DEFAULT_Y), key=f"rel_y_{G}",
                        format_func=lambda k: f"{DESCRIPTORS[k].label} ({DESCRIPTORS[k].unit})")
    color_by = x3.radio("Colour and legend by", ["Structure", "Compound"], horizontal=True, key=f"rel_color_{G}")
    if water_f.empty:
        st.info("No molecules match the current filters.")
    else:
        ccol = "structure_id" if color_by == "Structure" else "compound"
        xd, yd = DESCRIPTORS[xkey], DESCRIPTORS[ykey]
        valid = water_f.dropna(subset=[xkey, ykey])
        missing_n = len(water_f) - len(valid)
        st.caption(f"Plotted {len(valid)} molecules; {missing_n} excluded because X or Y is missing (null, not zero). "
                   "Relationships are descriptive and do not imply causation.")
        if xkey == ykey:
            st.info("Choose two different descriptors to see a relationship.")
        fig = viz.relationship_figure(water_f, xd, yd, ccol,
                                      colors if ccol == "structure_id" else compound_colors, selected)
        st.plotly_chart(fig, key="rel_chart", on_select="rerun", selection_mode=("points",),
                        use_container_width=True, config={"displaylogo": False})
        with st.expander("Correlation heatmap (molecule-level, pairwise available values)"):
            cols = [k for k in MOLECULE_DESCRIPTOR_KEYS if water_f[k].notna().any()]
            non_constant = [k for k in cols if pd.to_numeric(water_f[k], errors="coerce").nunique() > 1]
            constant = [k for k in cols if k not in non_constant]
            if len(non_constant) < 2:
                st.info("Fewer than two non-constant descriptors are available for the current selection.")
            else:
                corr, nmat = correlation_matrix(water_f, non_constant)
                st.plotly_chart(viz.correlation_figure(corr, nmat), key="corr_chart", use_container_width=True)
                st.caption("Pearson r on molecule-level data; n shows the pairwise sample size. "
                           "Correlations are descriptive only.")
            if constant:
                st.caption("Constant or empty descriptors (no correlation computed): "
                           + ", ".join(DESCRIPTORS[k].label for k in constant))

# ----------------------------------------------------------------------------- View C
with tab_c:
    st.subheader("Can we see differences in the internal shapes directly?")
    st.caption("Each water is drawn with O at the origin, its shorter O–H bond along +x and the longer bond in the "
               "+y half-plane, using minimum-image vectors (bond lengths and the H–O–H angle are preserved). "
               "Which hydrogen is 'short' is decided per molecule, so H identities can swap between molecules.")
    aligned_all = aligned_table(bond_f)
    if aligned_all.empty:
        st.info("No complete waters match the current filters.")
    else:
        subset = st.multiselect("Comparison subset (structures)", options=sorted(aligned_all.structure_id.unique()),
                                default=sorted(aligned_all.structure_id.unique()), key=f"aligned_subset_{G}_{DATASET_SIG}")
        al = aligned_all[aligned_all.structure_id.isin(subset)]
        ctrl1, ctrl2 = st.columns([1, 3])
        if ctrl1.button("Reset view / recentre"):
            st.session_state["aligned_nonce"] += 1
        show_delta = ctrl2.checkbox("Detail: show displacement from the selected water", value=False, key="aligned_delta")
        if al.empty:
            st.info("The selected comparison subset is empty.")
        else:
            fig = viz.aligned_figure(al, compound_colors, selected)
            st.plotly_chart(fig, key=f"aligned_chart_{st.session_state['aligned_nonce']}",
                            on_select="rerun", selection_mode=("points",), use_container_width=True,
                            config={"displaylogo": False})
            ref_row = al[al.water_id == selected]
            ref = ref_row.iloc[0] if len(ref_row) else None
            st.markdown("**Detail: aligned long-H endpoints**" + (" — relative to the selected water" if show_delta else ""))
            st.plotly_chart(viz.aligned_detail_figure(al, ref if show_delta else None, compound_colors),
                            key=f"aligned_detail_{st.session_state['aligned_nonce']}_{int(show_delta)}",
                            use_container_width=True)
            st.caption("Both axes use equal physical scale (Å). Detail axes are fitted to the data range, so "
                       "they magnify small differences; they are not molecular shapes.")
            if ref is not None:
                st.markdown(
                    f"**Selected {selected}:** short O–H {_format_num(ref.oh_short_A)} Å (H{int(ref.short_H_atom_index)}), "
                    f"long O–H {_format_num(ref.oh_long_A)} Å (H{int(ref.long_H_atom_index)}), "
                    f"asymmetry {_format_num(ref.oh_long_A - ref.oh_short_A)} Å, H–O–H {_format_num(ref.hoh_deg, 2)}°"
                )
            else:
                st.caption("The selected water is outside the current comparison subset.")

# ----------------------------------------------------------------------------- View D
with tab_d:
    st.subheader("What surrounding atoms may explain an unusual water geometry?")
    if not selected:
        st.info("No water is selected.")
    else:
        srow = water_f[water_f.water_id == selected].iloc[0]
        struct = next(s for s in loaded.structures if s.structure_id == srow.structure_id)
        hs = [int(srow.hydrogen_1_atom_index) - 1, int(srow.hydrogen_2_atom_index) - 1]
        env, contacts = local_environment(struct, int(srow.oxygen_atom_index) - 1, hs, settings.neighbor_radius_A)
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.markdown(f"**{selected}** — centred on the oxygen at (0, 0, 0). Radius {settings.neighbor_radius_A:.1f} Å.")
        show_neighbors = c2.checkbox("Show surrounding atoms", value=True, key="env_neighbors")
        show_contacts = c3.checkbox("Show nearest metal/halide guides", value=True, key="env_contacts")
        if st.button("Reset camera"):
            st.session_state["camera_nonce"] += 1
        fig = viz.environment_figure(env, contacts, settings.neighbor_radius_A, show_neighbors, show_contacts)
        st.plotly_chart(fig, key=f"env_chart_{st.session_state['camera_nonce']}", use_container_width=True,
                        config={"displaylogo": False})
        st.caption("Drag to rotate, scroll to zoom. Dashed/dotted guides are distances to the nearest metal or halide, "
                   "not established bonds. Neighbour images are distinct (atom, periodic translation) pairs.")
        neigh = env[env.role == "neighbor"].sort_values("distance_A")
        st.markdown(f"**Local neighbours within {settings.neighbor_radius_A:.1f} Å:** {len(neigh)} "
                    "(central molecule excluded)")
        if len(neigh):
            table = neigh[["element", "atom_index", "image", "distance_A", "x_A", "y_A", "z_A"]].rename(columns={
                "atom_index": "atom index", "image": "image (n₁,n₂,n₃)", "distance_A": "distance from O (Å)",
                "x_A": "x (Å)", "y_A": "y (Å)", "z_A": "z (Å)"})
            st.dataframe(table, hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(format="%.4f")
                                        for c in ["distance from O (Å)", "x (Å)", "y (Å)", "z (Å)"]})
        mm = st.columns(4)
        mm[0].metric("Nearest metal–O (Å)", _format_num(srow.nearest_metal_O_A),
                     help=f"{srow.nearest_metal_element or '—'} atom {srow.nearest_metal_atom_index or '—'}")
        mm[1].metric("Nearest halide–H (Å)", _format_num(srow.nearest_halide_H_A),
                     help=f"{srow.nearest_halide_element or '—'} atom {srow.nearest_halide_atom_index or '—'}")
        mm[2].metric("Local neighbours", int(srow.local_neighbor_count))
        mm[3].metric("Crosses boundary", "yes" if srow.crosses_boundary else "no")

# ----------------------------------------------------------------------------- View E
with tab_e:
    st.subheader("Water-level table, bond-level table, downloads and diagnostics")
    water_cols = ["water_id", "compound", "structure_id", "oxygen_atom_index", "hydrogen_1_atom_index",
                  "hydrogen_2_atom_index", "oh_short_A", "oh_long_A", "oh_mean_A", "oh_asymmetry_A", "hoh_deg",
                  "nearest_metal_O_A", "nearest_metal_element", "nearest_halide_H_A", "nearest_halide_element",
                  "local_neighbor_count", "crosses_boundary", "source_file"]
    st.caption("Click a row to make that water the shared selection. Click a column header to sort.")
    if water_f.empty:
        st.info("No water molecules match the current filters.")
    else:
        st.session_state["tbl_ids_water_table"] = water_f.water_id.tolist()
        st.dataframe(
            water_f[water_cols].reset_index(drop=True), hide_index=True, use_container_width=True,
            key="water_table", on_select="rerun", selection_mode="single-row", height=360,
            column_config={
                "oh_short_A": st.column_config.NumberColumn(format="%.4f", label="O–H short (Å)"),
                "oh_long_A": st.column_config.NumberColumn(format="%.4f", label="O–H long (Å)"),
                "oh_mean_A": st.column_config.NumberColumn(format="%.4f", label="O–H mean (Å)"),
                "oh_asymmetry_A": st.column_config.NumberColumn(format="%.4f", label="asymmetry (Å)"),
                "hoh_deg": st.column_config.NumberColumn(format="%.2f", label="H–O–H (°)"),
                "nearest_metal_O_A": st.column_config.NumberColumn(format="%.4f", label="metal–O (Å)"),
                "nearest_halide_H_A": st.column_config.NumberColumn(format="%.4f", label="halide–H (Å)"),
                "crosses_boundary": st.column_config.CheckboxColumn(label="crosses boundary"),
            },
        )

    with st.expander(f"Bond-level table ({len(bond_f)} rows)"):
        st.dataframe(bond_f.reset_index(drop=True), hide_index=True, use_container_width=True, height=300,
                     column_config={"bond_length_A": st.column_config.NumberColumn(format="%.4f")})

    st.markdown("**Downloads** (reflect the current filters and detection settings)")
    filters_meta = {"structures": chosen_structs, "range_filter": (
        {"descriptor": range_desc, "min": float(range_lo), "max": float(range_hi)} if range_on else None)}
    meta_bytes = metadata_json(
        analysis=analysis, source_label=loaded.source_label, synthetic=loaded.source_kind == "sample",
        files_loaded=analysis.structures, filters=filters_meta,
        row_counts={"structures": len(chosen_structs), "waters_exported": int(len(water_f)),
                    "bonds_exported": int(len(bond_f))},
    )
    prefix = "sample" if loaded.source_kind == "sample" else "uploaded"
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download water table (CSV)",
                       data=water_csv(water_f),
                       file_name=f"{prefix}_water_molecules.csv", mime="text/csv", use_container_width=True,
                       disabled=water_f.empty)
    d2.download_button("Download bond table (CSV)",
                       data=bond_csv(bond_f),
                       file_name=f"{prefix}_oh_bonds.csv", mime="text/csv", use_container_width=True,
                       disabled=bond_f.empty)
    d3.download_button("Download settings and provenance (JSON)",
                       data=meta_bytes,
                       file_name=f"{prefix}_export_metadata.json", mime="application/json",
                       use_container_width=True)
    st.caption("For chart images, use the camera icon in each chart's toolbar (PNG, offline).")

    with st.expander("Diagnostics: structures, rejected sites and proton assignments"):
        st.markdown("**Per structure**")
        st.dataframe(analysis.structure_table, hide_index=True, use_container_width=True)
        if len(analysis.site_table):
            rejected = analysis.site_table[analysis.site_table.status != "H2O"]
            st.markdown(f"**Oxygen sites not classified as H2O** ({len(rejected)})")
            if len(rejected):
                st.dataframe(rejected, hide_index=True, use_container_width=True)
            else:
                st.caption("None at the current settings.")
        if len(analysis.proton_table):
            problems = analysis.proton_table[analysis.proton_table.status != "assigned"]
            st.markdown(f"**Hydrogens not uniquely assigned** ({len(problems)})")
            if len(problems):
                st.dataframe(problems, hide_index=True, use_container_width=True)
            else:
                st.caption("Every hydrogen is uniquely assigned at the current settings.")
        if loaded.manifest:
            st.markdown("**Manifest verification** (manifest values are compared, never used as observations)")
            checks = verify_manifest(loaded.structures, analysis, loaded.manifest)
            if len(checks):
                st.dataframe(checks, hide_index=True, use_container_width=True)
                if checks["pass"].all():
                    st.success("All manifest counts match the computed values.")
                else:
                    st.error("Some manifest counts differ from the computed values; see the table.")
        if loaded.errors:
            st.markdown("**Skipped files**")
            st.dataframe(pd.DataFrame(loaded.errors, columns=["file", "cause"]), hide_index=True,
                         use_container_width=True)
