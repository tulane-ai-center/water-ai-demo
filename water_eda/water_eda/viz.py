"""Plotly figure builders.  Figures receive already-computed tables; no analysis happens here."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .descriptors import DESCRIPTORS, Descriptor

# Colour-blind-safe qualitative palette (Okabe–Ito extended); colour is never the only
# encoding: markers and legends also carry the structure/compound label.
PALETTE = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
    "#56B4E9", "#F0E442", "#332288", "#44AA99", "#882255",
    "#999933", "#AA4499",
]

ELEMENT_STYLE = {  # (colour, marker size in the 3D view)
    "O": ("#D62728", 11), "H": ("#F2F2F2", 6), "Cl": ("#2CA02C", 9), "Br": ("#8C3B1D", 10),
    "I": ("#6A3D9A", 11), "F": ("#90E050", 8), "Mg": ("#B5D334", 9), "Ca": ("#A0A0A0", 9),
    "Sr": ("#E377C2", 9), "Zn": ("#4E79A7", 9),
}
DEFAULT_ELEMENT_STYLE = ("#888888", 8)

SYNTH_NOTE = "Synthetic sample — not DFT results"


def color_map(keys) -> dict:
    """Deterministic colour per key (sorted), so the same structure keeps its colour everywhere."""
    keys = sorted({str(k) for k in keys})
    return {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(keys)}


def _jitter(labels) -> np.ndarray:
    """Deterministic horizontal jitter in [-0.18, 0.18] derived from each label."""
    out = []
    for lab in labels:
        h = int(hashlib.md5(str(lab).encode()).hexdigest()[:8], 16)
        out.append((h / 0xFFFFFFFF - 0.5) * 0.36)
    return np.array(out)


def _axis_range(values: pd.Series, pad_frac: float = 0.08):
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return None
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        pad = max(abs(hi) * 0.01, 1e-3)
    else:
        pad = (hi - lo) * pad_frac
    return [lo - pad, hi + pad]


def _col(sub: pd.DataFrame, name: str) -> np.ndarray:
    if name in sub.columns:
        return sub[name].astype(str).values
    return np.array([""] * len(sub))


def distribution_figure(df: pd.DataFrame, desc: Descriptor, group_col: str, value_col: str,
                        colors: dict, selected: str | None, box_min_n: int = 5) -> go.Figure:
    """Grouped strip plot with optional box plots (only where n >= box_min_n).

    Each point is one molecule (molecule-level descriptors) or one O–H bond (bond-level).
    Boxes are drawn only for groups with at least ``box_min_n`` observations.
    """
    fig = go.Figure()
    groups = list(dict.fromkeys(df[group_col].astype(str)))
    for gi, g in enumerate(groups):
        sub = df[df[group_col].astype(str) == g].copy()
        sub["_v"] = pd.to_numeric(sub[value_col], errors="coerce")
        sub = sub.dropna(subset=["_v"])
        if sub.empty:
            continue
        if len(sub) >= box_min_n:
            fig.add_trace(go.Box(
                x=[gi] * len(sub), y=sub["_v"], name=f"{g} box", legendgroup=g, showlegend=False,
                boxpoints=False, width=0.5, line=dict(color=colors.get(g, "#444")),
                fillcolor="rgba(0,0,0,0)", hoverinfo="skip",
            ))
        keys = _col(sub, "water_id")
        if "hydrogen_atom_index" in sub.columns:
            keys = np.char.add(np.char.add(keys, "/"), _col(sub, "hydrogen_atom_index"))
        jit = _jitter(keys)
        wids = _col(sub, "water_id")
        custom = np.stack([wids, _col(sub, "structure_id"), _col(sub, "compound"),
                           _col(sub, "bond_class"), _col(sub, "hydrogen_atom_index")], axis=-1)
        is_sel = np.array([bool(selected) and w == selected for w in wids])
        fig.add_trace(go.Scatter(
            x=gi + jit, y=sub["_v"].values, mode="markers", name=g, legendgroup=g,
            marker=dict(size=np.where(is_sel, 13, 9), color=colors.get(g, "#444"), opacity=0.85,
                        line=dict(width=np.where(is_sel, 2.2, 0.6),
                                  color=np.where(is_sel, "#000", "rgba(0,0,0,0.35)"))),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>compound: %{customdata[2]}<br>"
                "structure: %{customdata[1]}<br>"
                f"{desc.label}: " + "%{y:." + str(desc.decimals) + "f} " + desc.unit +
                "<br>%{customdata[3]}<extra></extra>"
            ),
        ))
    fig.update_layout(
        xaxis=dict(tickmode="array", tickvals=list(range(len(groups))), ticktext=groups,
                   title="Group", range=[-0.6, max(len(groups) - 0.4, 0.6)]),
        yaxis=dict(title=desc.axis_label, range=_axis_range(df[value_col])),
        height=460, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        clickmode="event+select", dragmode="pan",
    )
    return fig


def relationship_figure(df: pd.DataFrame, xdesc: Descriptor, ydesc: Descriptor,
                        color_col: str, colors: dict, selected: str | None) -> go.Figure:
    """One point per molecule; points with a missing X or Y are excluded (counted by the caller)."""
    fig = go.Figure()
    plot_df = df.dropna(subset=[xdesc.key, ydesc.key])
    for g in list(dict.fromkeys(plot_df[color_col].astype(str))):
        sub = plot_df[plot_df[color_col].astype(str) == g]
        custom = np.stack([sub.water_id.astype(str).values, sub.structure_id.astype(str).values,
                           sub.compound.astype(str).values], axis=-1)
        sizes = [13 if (selected and w == selected) else 9 for w in custom[:, 0]]
        lines = [dict(width=2.5, color="#000") if (selected and w == selected) else dict(width=0.6, color="rgba(0,0,0,0.4)")
                 for w in custom[:, 0]]
        fig.add_trace(go.Scatter(
            x=sub[xdesc.key], y=sub[ydesc.key], mode="markers", name=g,
            marker=dict(size=sizes, color=colors.get(g, "#444"), opacity=0.85,
                        line=dict(width=[ln["width"] for ln in lines], color=[ln["color"] for ln in lines])),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>compound: %{customdata[2]}<br>structure: %{customdata[1]}<br>"
                f"{xdesc.label}: " + "%{x:." + str(xdesc.decimals) + "f} " + xdesc.unit + "<br>"
                f"{ydesc.label}: " + "%{y:." + str(ydesc.decimals) + "f} " + ydesc.unit + "<extra></extra>"
            ),
        ))
    fig.update_layout(
        xaxis=dict(title=xdesc.axis_label, range=_axis_range(plot_df[xdesc.key]) if len(plot_df) else None),
        yaxis=dict(title=ydesc.axis_label, range=_axis_range(plot_df[ydesc.key]) if len(plot_df) else None),
        height=520, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        clickmode="event+select", dragmode="select",
    )
    return fig


def correlation_figure(corr: pd.DataFrame, n: pd.DataFrame) -> go.Figure:
    labels = [DESCRIPTORS[c].label if c in DESCRIPTORS else c for c in corr.columns]
    text = []
    for i, a in enumerate(corr.index):
        row = []
        for j, b in enumerate(corr.columns):
            v = corr.loc[a, b]
            row.append("n/a" if pd.isna(v) else f"{v:.2f}<br>n={int(n.loc[a, b])}")
        text.append(row)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True, text=text, texttemplate="%{text}",
        hovertemplate="%{y}<br>vs %{x}<br>r = %{z:.3f}<extra></extra>",
        colorbar=dict(title="Pearson r"),
    ))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
                      xaxis=dict(tickangle=-30))
    return fig


def aligned_figure(aligned: pd.DataFrame, colors: dict, selected: str | None) -> go.Figure:
    """Overlay of all filtered waters: O at origin, short bond on +X, long bond in +Y half-plane."""
    fig = go.Figure()
    for g in list(dict.fromkeys(aligned.compound.astype(str))) if len(aligned) else []:
        sub = aligned[aligned.compound.astype(str) == g]
        xs, ys = [], []
        for _, r in sub.iterrows():
            xs += [0.0, r.short_x, None, 0.0, r.long_x, None]
            ys += [0.0, r.short_y, None, 0.0, r.long_y, None]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name=g, legendgroup=g,
            line=dict(color=colors.get(g, "#444"), width=1.6), opacity=0.35,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=sub.short_x, y=sub.short_y, mode="markers", name=f"{g} short H", legendgroup=g,
            showlegend=False, marker=dict(size=7, color=colors.get(g, "#444"), symbol="circle", opacity=0.8),
            customdata=np.stack([sub.water_id.astype(str), sub.oh_short_A.round(4).astype(str),
                                 sub.oh_long_A.round(4).astype(str), sub.hoh_deg.round(2).astype(str)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>short bond %{customdata[1]} Å, long %{customdata[2]} Å"
                          "<br>H–O–H %{customdata[3]}°<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=sub.long_x, y=sub.long_y, mode="markers", name=f"{g} long H", legendgroup=g,
            showlegend=False, marker=dict(size=7, color=colors.get(g, "#444"), symbol="diamond", opacity=0.8),
            customdata=np.stack([sub.water_id.astype(str), sub.oh_short_A.round(4).astype(str),
                                 sub.oh_long_A.round(4).astype(str), sub.hoh_deg.round(2).astype(str)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>short bond %{customdata[1]} Å, long %{customdata[2]} Å"
                          "<br>H–O–H %{customdata[3]}°<extra></extra>",
        ))
    if selected is not None and len(aligned):
        sel = aligned[aligned.water_id == selected]
        for _, r in sel.iterrows():
            fig.add_trace(go.Scatter(
                x=[0.0, r.short_x, None, 0.0, r.long_x], y=[0.0, r.short_y, None, 0.0, r.long_y],
                mode="lines+markers", name=f"selected {r.water_id}", line=dict(color="#000", width=4),
                marker=dict(size=10, color="#000"), hoverinfo="skip",
            ))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="O (origin)",
                             marker=dict(size=12, color=ELEMENT_STYLE["O"][0], line=dict(width=1, color="#000")),
                             hoverinfo="skip"))
    fig.update_layout(
        xaxis=dict(title="x (Å), short O–H bond along +x", zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y (Å), long O–H bond in +y half-plane", zeroline=True),
        height=520, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
    )
    return fig


def aligned_detail_figure(aligned: pd.DataFrame, reference: pd.Series | None, colors: dict) -> go.Figure:
    """Tight-axis view of aligned long-H endpoints, plus displacement from the selected water."""
    fig = go.Figure()
    if len(aligned) == 0:
        fig.update_layout(height=380)
        return fig
    if reference is None:
        dx = aligned.long_x
        dy = aligned.long_y
        title_x, title_y = "aligned long-H x (Å)", "aligned long-H y (Å)"
    else:
        dx = aligned.long_x - reference.long_x
        dy = aligned.long_y - reference.long_y
        title_x = "Δx from selected water (Å)"
        title_y = "Δy from selected water (Å)"
    for g in list(dict.fromkeys(aligned.compound.astype(str))):
        mask = aligned.compound.astype(str) == g
        fig.add_trace(go.Scatter(
            x=dx[mask], y=dy[mask], mode="markers", name=g,
            marker=dict(size=8, color=colors.get(g, "#444"), opacity=0.85),
            customdata=aligned.loc[mask, "water_id"].astype(str).values,
            hovertemplate="<b>%{customdata}</b><br>x %{x:.4f} Å<br>y %{y:.4f} Å<extra></extra>",
        ))
    fig.update_layout(
        xaxis=dict(title=title_x, range=_axis_range(dx, 0.15), zeroline=True),
        yaxis=dict(title=title_y, range=_axis_range(dy, 0.15), zeroline=True, scaleanchor="x", scaleratio=1),
        height=380, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
        showlegend=False,
    )
    return fig


def environment_figure(env: pd.DataFrame, contacts: dict, radius_A: float,
                       show_neighbors: bool, show_contacts: bool, camera=None) -> go.Figure:
    """Rotatable 3D view centred on the oxygen at the origin with equal axis scales."""
    fig = go.Figure()
    central_O = env[env.role == "central_O"]
    central_H = env[env.role == "central_H"]
    neigh = env[env.role == "neighbor"]

    # Central O-H bonds.
    for _, h in central_H.iterrows():
        fig.add_trace(go.Scatter3d(
            x=[0, h.x_A], y=[0, h.y_A], z=[0, h.z_A], mode="lines",
            line=dict(color="#222", width=10), name="O–H bond (central)",
            legendgroup="central", showlegend=False, hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter3d(
        x=central_O.x_A, y=central_O.y_A, z=central_O.z_A, mode="markers",
        marker=dict(size=ELEMENT_STYLE["O"][1] + 3, color="#D62728", line=dict(color="#000", width=2)),
        name="central O", legendgroup="central",
        customdata=np.stack([["O"] * len(central_O), central_O.atom_index.astype(str), central_O.image,
                             ["0.0000"] * len(central_O)], axis=-1),
        hovertemplate="<b>central O</b> atom %{customdata[1]}<br>image (n₁,n₂,n₃) %{customdata[2]}"
                      "<br>offset from O: (0,0,0) Å<extra></extra>",
    ))
    fig.add_trace(go.Scatter3d(
        x=central_H.x_A, y=central_H.y_A, z=central_H.z_A, mode="markers",
        marker=dict(size=ELEMENT_STYLE["H"][1] + 3, color="#FFFFFF", line=dict(color="#333", width=2)),
        name="central H", legendgroup="central",
        customdata=np.stack([central_H.atom_index.astype(str), central_H.image,
                             central_H.x_A.round(3).astype(str), central_H.y_A.round(3).astype(str),
                             central_H.z_A.round(3).astype(str), central_H.distance_A.round(4).astype(str)], axis=-1),
        hovertemplate="<b>central H</b> atom %{customdata[0]}<br>image %{customdata[1]}"
                      "<br>Δ from O (x,y,z) = (%{customdata[2]}, %{customdata[3]}, %{customdata[4]}) Å"
                      "<br>distance from O %{customdata[5]} Å<extra></extra>",
    ))

    if show_neighbors and len(neigh):
        for el in sorted(neigh.element.unique()):
            sub = neigh[neigh.element == el]
            colour, size = ELEMENT_STYLE.get(el, DEFAULT_ELEMENT_STYLE)
            fig.add_trace(go.Scatter3d(
                x=sub.x_A, y=sub.y_A, z=sub.z_A, mode="markers",
                marker=dict(size=size, color=colour, opacity=0.9, line=dict(color="#444", width=0.5)),
                name=f"{el} (neighbour)",
                customdata=np.stack([sub.element, sub.atom_index.astype(str), sub.image,
                                     sub.x_A.round(3).astype(str), sub.y_A.round(3).astype(str),
                                     sub.z_A.round(3).astype(str), sub.distance_A.round(4).astype(str)], axis=-1),
                hovertemplate="<b>%{customdata[0]}</b> atom %{customdata[1]}<br>image (n₁,n₂,n₃) %{customdata[2]}"
                              "<br>position from O (x,y,z) = (%{customdata[3]}, %{customdata[4]}, %{customdata[5]}) Å"
                              "<br>distance from O %{customdata[6]} Å<extra></extra>",
            ))

    if show_contacts:
        for key, label, dash in (("metal", "metal", "dash"), ("halide", "halide", "dot")):
            c = contacts.get(key)
            if not c:
                continue
            o = np.asarray(c["origin"], dtype=float)
            end = o + np.asarray(c["vector"], dtype=float)
            fig.add_trace(go.Scatter3d(
                x=[o[0], end[0]], y=[o[1], end[1]], z=[o[2], end[2]], mode="lines+text",
                line=dict(color="#7B3294", width=4, dash=dash),
                text=["", f"{c['element']} contact {c['distance_A']:.3f} Å (distance, not a bond)"],
                textposition="top center", name=f"nearest {label} distance (guide)",
                hoverinfo="text", hovertext=f"nearest {label} {c['element']} {c['distance_A']:.4f} Å",
            ))

    lim = [-radius_A * 1.05, radius_A * 1.05]
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=0), template="plotly_white",
        scene=dict(
            xaxis=dict(title="x (Å)", range=lim), yaxis=dict(title="y (Å)", range=lim),
            zaxis=dict(title="z (Å)", range=lim), aspectmode="cube",
            camera=camera or dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        legend=dict(font=dict(size=11), itemsizing="constant"),
        uirevision=None,
    )
    return fig
