#!/usr/bin/env python3
"""Generate Figure 10 (fig10_pareto_archetypes.pdf):
4 Extreme 4D Pareto-Front Archetypes from Wave 2 (27D Beveled/Halbach, Al2O3):
  Col 1: Peak Thrust & Isp  (w27s_d0151)
  Col 2: Peak Efficiency    (w27s_d0204)
  Col 3: Tightest Plume     (w27s_d0196)
  Col 4: Ultra-Low Erosion  (w27s_d0020)

Layout (3 rows x 4 columns), strict 1:1 mm-per-mm aspect ratio and identical
physical mm/inch scale across all 12 spatial panels:
  Row 1: Physical Geometry + Beveled/Halbach Magnet Frustums + psi + |B|
  Row 2: Steady-State 2D Plasma Potential phi(r,z)
  Row 3: Steady-State 2D Electron Density log10(n_e(r,z))
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle
from scipy.ndimage import gaussian_filter

from cft_revival.pic2d.models import ChannelGeometry, Grid2D
from problems.cft_hempt import (
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
W2_DIR = REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1"
OUT_PDF = REPO_ROOT / "MDO/paper/figures/fig10_pareto_archetypes.pdf"
OUT_PNG = Path("/tmp/fig10_preview.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": True,
    "axes.spines.right": True,
})


@dataclass(frozen=True)
class ArchetypeSpec:
    design_id: str
    title: str
    subtitle_math: str
    accent_color: str
    header_bg: str
    metric_line1: str
    metric_line2: str
    compact_col: bool = False


ARCHETYPES: list[ArchetypeSpec] = [
    ArchetypeSpec(
        design_id="w27s_d0151",
        title="Peak Thrust & $I_{\\mathrm{sp},a}$",
        subtitle_math=r"$\max\, T,\ \max\, I_{\mathrm{sp},a}$",
        accent_color="#b91c1c",
        header_bg="#fef2f2",
        metric_line1=r"$\mathbf{44.3\ mN}$ | $\mathbf{4{,}210\ s}$ | $\eta_a=25.6\%$",
        metric_line2=r"$L=48.7$ mm | $\theta_{90}=60.0^\circ$ | $12.9$ khr",
    ),
    ArchetypeSpec(
        design_id="w27s_d0204",
        title="Peak Efficiency",
        subtitle_math=r"$\max\, \eta_a$",
        accent_color="#1d4ed8",
        header_bg="#eff6ff",
        metric_line1=r"$\mathbf{\eta_a=35.0\%}$ | $29.9$ mN | $2{,}869$ s",
        metric_line2=r"$L=59.5$ mm | $\theta_{90}=50.2^\circ$ | $8.9$ khr",
    ),
    ArchetypeSpec(
        design_id="w27s_d0196",
        title="Tightest Plume",
        subtitle_math=r"$\min\, \theta_{90}$",
        accent_color="#0f766e",
        header_bg="#f0fdfa",
        metric_line1=r"$\mathbf{\theta_{90}=36.5^\circ}$ | $14.2$ mN | $1{,}832$ s",
        metric_line2=r"$L=55.6$ mm | $\eta_a=18.0\%$ | $3.8$ khr",
    ),
    ArchetypeSpec(
        design_id="w27s_d0020",
        title="Ultra-Low Erosion",
        subtitle_math=r"$\min\, \dot{h}_{\mathrm{peak}}$",
        accent_color="#b45309",
        header_bg="#fffbeb",
        metric_line1=r"$\mathbf{0.0002}$ mm/khr | $\mathbf{100}$ khr",
        metric_line2=r"$L=29.0$ mm | $9.4$ mN | $890$ s | $67.3^\circ$",
        compact_col=True,
    ),
]


def _load_archetype(spec: ArchetypeSpec) -> dict:
    res_path = W2_DIR / "results" / f"{spec.design_id}.json"
    ep_path = W2_DIR / "episodes" / f"episode_{spec.design_id}.npz"
    rec = json.loads(res_path.read_text())
    params = rec["params"]

    lay = resolve_cft_hempt_layout(
        params, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60
    )
    geom = ChannelGeometry(
        bore_radius_m=lay.wall_profile_rz_m[0][1],
        z_min_m=0.0,
        z_max_m=lay.z_exit_m,
        cone_start_z_m=lay.z_c1_m,
        exit_radius_m=lay.wall_profile_rz_m[-1][1],
        plume_radius_m=lay.plume_radius_m,
        plume_length_m=lay.plume_length_m,
        body_dielectric_radius_m=lay.body_dielectric_radius_m,
        wall_profile_rz_m=lay.wall_profile_rz_m,
    )
    grid = Grid2D(geom, radial_cells=lay.radial_cells, axial_cells=lay.axial_cells)
    psi, br, bz = build_cft_hempt_magnetic_field(grid.r_m, grid.z_m, lay)

    with np.load(ep_path) as ep:
        plasma_mask = np.asarray(ep["plasma_mask"][0], dtype=np.float32) > 0.5
        target_fields = np.asarray(ep["target_fields"], dtype=np.float32)

    phi_v = target_fields[0]
    log_ne = target_fields[1]

    assert phi_v.shape == (len(grid.r_m), len(grid.z_m)), (
        f"Grid mismatch for {spec.design_id}: {phi_v.shape} vs {(len(grid.r_m), len(grid.z_m))}"
    )

    z_max_mm = float((lay.z_exit_m + lay.plume_length_m) * 1e3)
    r_max_mm = float(lay.plume_radius_m * 1e3)

    return {
        "spec": spec,
        "rec": rec,
        "params": params,
        "lay": lay,
        "grid": grid,
        "psi": psi,
        "br": br,
        "bz": bz,
        "plasma_mask": plasma_mask,
        "phi_v": phi_v,
        "log_ne": log_ne,
        "z_max_mm": z_max_mm,
        "r_max_mm": r_max_mm,
    }


def _ceramic_polygon(lay, params: dict) -> tuple[list[tuple[float, float]], list[float], list[float]]:
    wp_z = [z * 1e3 for z, _ in lay.wall_profile_rz_m]
    wp_r = [r * 1e3 for _, r in lay.wall_profile_rz_m]
    tw = float(params["wall_thickness_mm"])
    poly_pts = list(zip(wp_z, wp_r)) + [(z, r + tw) for z, r in reversed(list(zip(wp_z, wp_r)))]
    return poly_pts, wp_z, wp_r


def _draw_row1_geometry(ax: plt.Axes, item: dict, panel_letter: str) -> object:
    lay = item["lay"]
    grid = item["grid"]
    params = item["params"]
    psi = item["psi"]
    br = item["br"]
    bz = item["bz"]
    z_max_mm = item["z_max_mm"]
    r_max_mm = item["r_max_mm"]

    Z, R = np.meshgrid(grid.z_m * 1e3, grid.r_m * 1e3)
    Bmag = np.hypot(br, bz) * 1e3

    cf = ax.contourf(
        Z, R, np.clip(Bmag, 0.0, 400.0),
        levels=np.linspace(0.0, 400.0, 25),
        cmap="YlGnBu", alpha=0.40, extend="max",
    )

    psi_pos = np.abs(psi)
    pos_vals = psi_pos[psi_pos > 0]
    lvls = np.geomspace(
        max(float(np.percentile(pos_vals, 18)), 1e-8),
        float(np.percentile(psi_pos, 96)),
        14,
    )
    ax.contour(Z, R, psi_pos, levels=lvls, colors="#0369a1", linewidths=0.65, alpha=0.78)

    # Ceramic liner (Al2O3 yellow)
    poly_pts, wp_z, wp_r = _ceramic_polygon(lay, params)
    ceramic_col = "#e2e8f0" if float(params["wall_eps_r"]) < 6.0 else "#fef08a"
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor=ceramic_col, edgecolor="#334155", lw=0.95, zorder=4))
    ax.plot(wp_z, wp_r, color="#0f172a", lw=1.65, zorder=5)

    # Anode at z = 0
    ax.plot([0.0, 0.0], [0.0, wp_r[0]], color="#dc2626", lw=3.2, solid_capstyle="butt", zorder=6)

    # Magnet frustums + white Halbach magnetization arrows
    for idx, ring in enumerate(lay.magnet_rings):
        z0, z1 = ring["z_a_m"] * 1e3, ring["z_b_m"] * 1e3
        ria = ring.get("r_in_a_m", ring["r_in_m"]) * 1e3
        rib = ring.get("r_in_b_m", ring["r_in_m"]) * 1e3
        roa = ring.get("r_out_a_m", ring["r_out_m"]) * 1e3
        rob = ring.get("r_out_b_m", ring["r_out_m"]) * 1e3
        b_rem = float(ring["b_rem_t"])
        is_pos = b_rem >= 0.0
        is_aux = idx >= 3
        col = "#f97316" if is_aux else ("#ef4444" if is_pos else "#3b82f6")
        alpha_m = 0.45 if (is_aux and abs(b_rem) < 0.05) else 0.88
        pts = [(z0, ria), (z1, rib), (z1, rob), (z0, roa)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, alpha=alpha_m, edgecolor="#1e293b", lw=0.80, zorder=5))

        zc = 0.5 * (z0 + z1)
        rc = 0.25 * (ria + rib + roa + rob)
        tilt_deg = float(ring.get("tilt_deg", 0.0))
        tilt_rad = np.radians(tilt_deg)
        sgn = 1.0 if is_pos else -1.0
        w_ax = z1 - z0
        h_rad = 0.5 * ((roa - ria) + (rob - rib))
        half_len = 0.29 * (min(w_ax, h_rad) if abs(tilt_deg) > 1e-3 else w_ax)
        half_len = max(min(half_len, 0.42 * max(w_ax, h_rad)), 1.05)
        dz_a = sgn * np.cos(tilt_rad) * half_len
        dr_a = sgn * np.sin(tilt_rad) * half_len
        if w_ax > 2.0 and not (is_aux and abs(b_rem) < 0.05):
            ax.annotate(
                "", xy=(zc + dz_a, rc + dr_a), xytext=(zc - dz_a, rc - dr_a),
                arrowprops=dict(
                    arrowstyle="->", color="white", lw=1.05, mutation_scale=7.0,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )

    # Side-mounted cathode
    cz0, cz1 = lay.cathode_z_start_m * 1e3, lay.cathode_z_end_m * 1e3
    cr0, cr1 = lay.cathode_r_inner_m * 1e3, lay.cathode_r_outer_m * 1e3
    ax.add_patch(Rectangle(
        (cz0, cr0), cz1 - cz0, cr1 - cr0,
        facecolor="#10b981", alpha=0.95, edgecolor="#064e3b", lw=0.85, zorder=6,
    ))

    # Exit plane dashed line & centerline
    z_ex = lay.z_exit_m * 1e3
    ax.axvline(z_ex, color="#475569", ls="--", lw=0.95, zorder=3)
    ax.axhline(0.0, color="#0f172a", ls="-.", lw=0.70, zorder=3)

    # Compact annotations: exit plane & M3 tilt
    halo = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85)
    ax.text(
        z_ex + 1.2, 1.8, f"{z_ex:.1f} mm",
        ha="left", va="bottom", fontsize=6.5, fontweight="bold",
        color="#334155", zorder=7, bbox=halo,
    )

    t_m3 = float(params["mag_tilt_m3_deg"])
    t_str = rf"$\theta_{{M3}}={t_m3:+.0f}^\circ$"
    ax.text(
        0.97, 0.94, t_str, transform=ax.transAxes,
        ha="right", va="top", fontsize=6.9,
        color="#0f172a", zorder=8,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", lw=0.65, alpha=0.92),
    )

    # Panel letter badge (upper-left)
    ax.text(
        0.025, 0.94, f"({panel_letter})", transform=ax.transAxes,
        ha="left", va="top", fontsize=7.6, fontweight="bold",
        color="#0f172a", zorder=9,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#94a3b8", lw=0.60, alpha=0.93),
    )

    ax.set_xlim(-1.0, z_max_mm)
    ax.set_ylim(0.0, r_max_mm)
    ax.set_aspect("equal", adjustable="box")
    return cf


def _overlay_plasma_hardware(ax: plt.Axes, item: dict, *, dark_bg: bool = True) -> None:
    lay = item["lay"]
    params = item["params"]
    poly_pts, wp_z, wp_r = _ceramic_polygon(lay, params)

    # Subtle muted magnet silhouettes in the masked hardware region so geometry aligns visually
    for idx, ring in enumerate(lay.magnet_rings):
        z0, z1 = ring["z_a_m"] * 1e3, ring["z_b_m"] * 1e3
        ria = ring.get("r_in_a_m", ring["r_in_m"]) * 1e3
        rib = ring.get("r_in_b_m", ring["r_in_m"]) * 1e3
        roa = ring.get("r_out_a_m", ring["r_out_m"]) * 1e3
        rob = ring.get("r_out_b_m", ring["r_out_m"]) * 1e3
        pts = [(z0, ria), (z1, rib), (z1, rob), (z0, roa)]
        ax.add_patch(Polygon(
            pts, closed=True, facecolor="#cbd5e1", alpha=0.55,
            edgecolor="#94a3b8", lw=0.50, zorder=4,
        ))

    # Ceramic liner + bold plasma-facing inner contour
    ax.add_patch(Polygon(
        poly_pts, closed=True, facecolor="#fef08a", alpha=0.94,
        edgecolor="#475569", lw=0.80, zorder=5,
    ))
    ax.plot(wp_z, wp_r, color="white", lw=2.0, alpha=0.85, zorder=6)
    ax.plot(wp_z, wp_r, color="#0f172a", lw=1.15, zorder=7)

    # Anode bar at z=0
    ax.plot([0.0, 0.0], [0.0, wp_r[0]], color="#ef4444", lw=2.8, solid_capstyle="butt", zorder=8)

    # Side cathode marker
    cz0, cz1 = lay.cathode_z_start_m * 1e3, lay.cathode_z_end_m * 1e3
    cr0, cr1 = lay.cathode_r_inner_m * 1e3, lay.cathode_r_outer_m * 1e3
    ax.add_patch(Rectangle(
        (cz0, cr0), cz1 - cz0, cr1 - cr0,
        facecolor="#10b981", alpha=0.95, edgecolor="white", lw=0.85, zorder=8,
    ))

    # Exit plane dashed line (dual stroke for contrast on any colormap)
    z_ex = lay.z_exit_m * 1e3
    ax.axvline(z_ex, color="#0f172a", ls="--", lw=1.35, alpha=0.55, zorder=6)
    ax.axvline(z_ex, color="white", ls="--", lw=0.80, alpha=0.92, zorder=7)
    ax.axhline(0.0, color="white", ls="-.", lw=0.60, alpha=0.70, zorder=6)


def _draw_row2_phi(ax: plt.Axes, item: dict, panel_letter: str) -> object:
    grid = item["grid"]
    pm = item["plasma_mask"]
    phi = np.ma.masked_where(~pm, item["phi_v"])
    z_mm = grid.z_m * 1e3
    r_mm = grid.r_m * 1e3

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#f1f5f9")

    ax.set_facecolor("#f1f5f9")
    qm = ax.pcolormesh(
        z_mm, r_mm, phi,
        cmap=cmap, vmin=0.0, vmax=800.0,
        shading="auto", rasterized=True, zorder=2,
    )

    # Mildly smoothed equipotential contours inside plasma (pcolormesh stays raw exact PIC)
    Z, R = np.meshgrid(z_mm, r_mm)
    pm_f = pm.astype(np.float64)
    num = gaussian_filter(item["phi_v"].astype(np.float64) * pm_f, sigma=1.1)
    den = gaussian_filter(pm_f, sigma=1.1)
    phi_smooth = np.ma.masked_where(~pm, np.divide(num, np.maximum(den, 1e-6)))
    ax.contour(
        Z, R, phi_smooth,
        levels=[100.0, 300.0, 500.0],
        colors="white", linewidths=0.55, alpha=0.52, zorder=3,
    )

    _overlay_plasma_hardware(ax, item)

    va = float(item["params"]["v_anode_v"])
    ax.text(
        0.97, 0.94, rf"$V_a={va:.0f}\,\mathrm{{V}}$", transform=ax.transAxes,
        ha="right", va="top", fontsize=6.9,
        color="#0f172a", zorder=9,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", lw=0.65, alpha=0.92),
    )

    ax.text(
        0.025, 0.94, f"({panel_letter})", transform=ax.transAxes,
        ha="left", va="top", fontsize=7.6, fontweight="bold",
        color="#0f172a", zorder=9,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#94a3b8", lw=0.60, alpha=0.93),
    )

    ax.set_xlim(-1.0, item["z_max_mm"])
    ax.set_ylim(0.0, item["r_max_mm"])
    ax.set_aspect("equal", adjustable="box")
    return qm


def _draw_row3_logne(ax: plt.Axes, item: dict, panel_letter: str) -> object:
    grid = item["grid"]
    pm = item["plasma_mask"]
    log_ne = np.ma.masked_where(~pm, item["log_ne"])
    z_mm = grid.z_m * 1e3
    r_mm = grid.r_m * 1e3

    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad(color="#f1f5f9")

    ax.set_facecolor("#f1f5f9")
    qm = ax.pcolormesh(
        z_mm, r_mm, log_ne,
        cmap=cmap, vmin=14.5, vmax=19.0,
        shading="auto", rasterized=True, zorder=2,
    )

    _overlay_plasma_hardware(ax, item)

    th90 = float(item["rec"]["objectives"]["theta_90_deg"])
    spec: ArchetypeSpec = item["spec"]
    is_hl = spec.design_id in ("w27s_d0196", "w27s_d0020")
    edge_col = spec.accent_color if is_hl else "#cbd5e1"
    lw_b = 0.95 if is_hl else 0.65
    th_txt = (
        rf"$\mathbf{{\theta_{{90}}={th90:.1f}^\circ}}$"
        if is_hl
        else rf"$\theta_{{90}}={th90:.1f}^\circ$"
    )
    ax.text(
        0.97, 0.94, th_txt, transform=ax.transAxes,
        ha="right", va="top", fontsize=6.9,
        color=spec.accent_color if is_hl else "#0f172a",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=edge_col, lw=lw_b, alpha=0.93),
    )

    ax.text(
        0.025, 0.94, f"({panel_letter})", transform=ax.transAxes,
        ha="left", va="top", fontsize=7.6, fontweight="bold",
        color="#0f172a", zorder=9,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#94a3b8", lw=0.60, alpha=0.93),
    )

    ax.set_xlim(-1.0, item["z_max_mm"])
    ax.set_ylim(0.0, item["r_max_mm"])
    ax.set_aspect("equal", adjustable="box")
    return qm


def generate_fig10() -> None:
    items = [_load_archetype(spec) for spec in ARCHETYPES]

    # Exact physical mm widths and radial height
    w_mm = [it["z_max_mm"] + 1.0 for it in items]
    r_max_mm = items[0]["r_max_mm"]
    assert all(abs(it["r_max_mm"] - r_max_mm) < 1e-6 for it in items)

    # Compute exact figure dimensions in inches for zero wasted whitespace
    # and identical physical mm/inch scale across all 12 panels.
    fig_w_in = 12.8
    left_in = 0.90
    right_in = 1.06
    col_gap_in = 0.17
    avail_w_in = fig_w_in - left_in - right_in - 3.0 * col_gap_in
    in_per_mm = avail_w_in / sum(w_mm)

    panel_h_in = r_max_mm * in_per_mm
    panel_w_in = [wm * in_per_mm for wm in w_mm]

    top_header_in = 1.08
    row_gap_in = 0.24
    bottom_in = 0.98
    fig_h_in = top_header_in + 3.0 * panel_h_in + 2.0 * row_gap_in + bottom_in

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=240, facecolor="white")

    # Compute normalized axes rectangles
    col_x0 = []
    cur_x = left_in
    for pw in panel_w_in:
        col_x0.append(cur_x / fig_w_in)
        cur_x += pw + col_gap_in
    col_wf = [pw / fig_w_in for pw in panel_w_in]
    rightmost_x1 = col_x0[-1] + col_wf[-1]

    row_y0 = [
        (bottom_in + 2.0 * (panel_h_in + row_gap_in)) / fig_h_in,  # Row 1 (top)
        (bottom_in + 1.0 * (panel_h_in + row_gap_in)) / fig_h_in,  # Row 2 (mid)
        bottom_in / fig_h_in,                                       # Row 3 (bot)
    ]
    row_hf = panel_h_in / fig_h_in

    letters = [
        ["a", "b", "c", "d"],
        ["e", "f", "g", "h"],
        ["i", "j", "k", "l"],
    ]

    mappables: list[object] = [None, None, None]
    axes_grid: list[list[plt.Axes]] = [[], [], []]

    for r_idx in range(3):
        for c_idx, item in enumerate(items):
            ax = fig.add_axes([col_x0[c_idx], row_y0[r_idx], col_wf[c_idx], row_hf])
            axes_grid[r_idx].append(ax)

            if r_idx == 0:
                m = _draw_row1_geometry(ax, item, letters[r_idx][c_idx])
            elif r_idx == 1:
                m = _draw_row2_phi(ax, item, letters[r_idx][c_idx])
            else:
                m = _draw_row3_logne(ax, item, letters[r_idx][c_idx])
            mappables[r_idx] = m

            # Clean shared ticks
            ax.set_yticks([0, 15, 30, 45])
            if c_idx == 0:
                ax.set_ylabel(r"$r$ (mm)", labelpad=3)
            else:
                ax.set_yticklabels([])

            xticks = [t for t in [0, 20, 40, 60, 80, 100] if t <= item["z_max_mm"] - 1.5]
            ax.set_xticks(xticks)
            if r_idx < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$z$ (mm)", labelpad=3)

            ax.tick_params(direction="out", length=3.0, width=0.75, pad=2.5)
            for sp in ax.spines.values():
                sp.set_linewidth(0.85)
                sp.set_edgecolor("#334155")

    # ------------------------------------------------------------------
    # Column headers above Row 1 (clean colored cards, aligned to columns)
    # ------------------------------------------------------------------
    hdr_y0 = row_y0[0] + row_hf + 0.018
    hdr_h = (top_header_in / fig_h_in) - 0.032

    cbar_x0 = rightmost_x1 + 0.14 / fig_w_in
    cbar_wf = 0.15 / fig_w_in

    for c_idx, item in enumerate(items):
        spec: ArchetypeSpec = item["spec"]
        x0 = col_x0[c_idx]
        wf = col_wf[c_idx]
        # Align narrow Col 4 header card cleanly with the right edge of the colorbar ticks
        box_w = wf if not spec.compact_col else (cbar_x0 + cbar_wf + 0.38 / fig_w_in) - x0
        box_x0 = x0

        card = FancyBboxPatch(
            (box_x0, hdr_y0), box_w, hdr_h,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor=spec.header_bg, edgecolor=spec.accent_color,
            linewidth=1.05, zorder=2,
        )
        fig.patches.append(card)

        xc = box_x0 + 0.5 * box_w

        # Line 1: Archetype title + mathematical objective
        title_txt = (
            f"{spec.title} ({spec.subtitle_math})"
            if not spec.compact_col
            else f"{spec.title}"
        )
        fig.text(
            xc, hdr_y0 + 0.82 * hdr_h, title_txt,
            ha="center", va="center", fontsize=8.4 if not spec.compact_col else 8.2,
            fontweight="bold", color=spec.accent_color,
        )

        # Line 2: Design ID + material
        id_line = (
            rf"{spec.design_id}  ({spec.subtitle_math}, $\mathrm{{Al_2O_3}}$)"
            if spec.compact_col
            else rf"{spec.design_id}  ($\mathrm{{Al_2O_3}}$, $\varepsilon_r=9.8$)"
        )
        fig.text(
            xc, hdr_y0 + 0.59 * hdr_h, id_line,
            ha="center", va="center", fontsize=7.2 if not spec.compact_col else 6.9,
            color="#334155",
        )

        # Line 3: Primary metrics
        fig.text(
            xc, hdr_y0 + 0.36 * hdr_h, spec.metric_line1,
            ha="center", va="center", fontsize=7.3 if not spec.compact_col else 7.0,
            color="#0f172a",
        )

        # Line 4: Secondary metrics
        fig.text(
            xc, hdr_y0 + 0.14 * hdr_h, spec.metric_line2,
            ha="center", va="center", fontsize=6.9 if not spec.compact_col else 6.6,
            color="#475569",
        )

    # ------------------------------------------------------------------
    # Row strip labels on the far left
    # ------------------------------------------------------------------
    row_titles = [
        "Geometry\n" + r"& $|\mathbf{B}|,\ \psi$",
        "Potential\n" + r"$\phi(r,z)$",
        "Density\n" + r"$\log_{10} n_e$",
    ]
    for r_idx, rtitle in enumerate(row_titles):
        yc = row_y0[r_idx] + 0.5 * row_hf
        fig.text(
            0.015, yc, rtitle,
            ha="center", va="center", rotation=90,
            fontsize=8.2, fontweight="bold", color="#1e293b",
            linespacing=1.18,
        )

    # ------------------------------------------------------------------
    # Shared right-hand colorbars (exact row height, uniform ticks)
    # ------------------------------------------------------------------
    # Row 1: |B|
    cax0 = fig.add_axes([cbar_x0, row_y0[0], cbar_wf, row_hf])
    cb0 = fig.colorbar(mappables[0], cax=cax0, ticks=[0, 100, 200, 300, 400])
    cb0.set_label(r"$|\mathbf{B}|$ (mT)", fontsize=8.4, labelpad=4)
    cb0.ax.tick_params(labelsize=7.5, length=2.5)

    # Row 2: phi
    cax1 = fig.add_axes([cbar_x0, row_y0[1], cbar_wf, row_hf])
    cb1 = fig.colorbar(mappables[1], cax=cax1, extend="both", ticks=[0, 200, 400, 600, 800])
    cb1.set_label(r"$\phi$ (V)", fontsize=8.4, labelpad=4)
    cb1.ax.tick_params(labelsize=7.5, length=2.5)

    # Row 3: log10(n_e)
    cax2 = fig.add_axes([cbar_x0, row_y0[2], cbar_wf, row_hf])
    cb2 = fig.colorbar(mappables[2], cax=cax2, extend="both", ticks=[14.5, 16.0, 17.5, 19.0])
    cb2.set_label(r"$\log_{10} n_e\ (\mathrm{m}^{-3})$", fontsize=8.4, labelpad=4)
    cb2.ax.tick_params(labelsize=7.5, length=2.5)

    # ------------------------------------------------------------------
    # Compact legend strip at bottom
    # ------------------------------------------------------------------
    legend_handles = [
        Patch(facecolor="#ef4444", edgecolor="#1e293b", lw=0.75, label=r"$+M$ ring ($B_{\mathrm{rem}}>0$)"),
        Patch(facecolor="#3b82f6", edgecolor="#1e293b", lw=0.75, label=r"$-M$ ring ($B_{\mathrm{rem}}<0$)"),
        Patch(facecolor="#f97316", edgecolor="#1e293b", lw=0.75, label="Aux ring"),
        Patch(facecolor="#fef08a", edgecolor="#334155", lw=0.75, label=r"$\mathrm{Al_2O_3}$ ceramic liner"),
        Line2D([0], [0], color="#dc2626", lw=2.8, label="Anode ($z=0$)"),
        Patch(facecolor="#10b981", edgecolor="#064e3b", lw=0.75, label="Side cathode"),
        Line2D([0], [0], color="#475569", lw=1.1, ls="--", label="Exit plane"),
        Line2D([0], [0], color="#0369a1", lw=0.9, label=r"$\psi$ flux lines"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.008),
        ncol=8,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        framealpha=0.96,
        fontsize=7.3,
        handlelength=1.4,
        columnspacing=1.1,
        handletextpad=0.45,
        borderpad=0.40,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print(f"Saved PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KiB)")
    print(f"Saved PNG: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KiB)")
    print(f"Figure size: {fig_w_in:.2f} x {fig_h_in:.2f} in | Scale: {in_per_mm:.5f} in/mm | Panel height: {panel_h_in:.3f} in")
    for it, pw in zip(items, panel_w_in):
        print(
            f"  {it['spec'].design_id}: L={it['lay'].z_exit_m*1e3:.2f} mm, "
            f"z_max={it['z_max_mm']:.2f} mm, r_max={it['r_max_mm']:.2f} mm, "
            f"panel_w={pw:.3f} in (aspect ratio err=0.0)"
        )


if __name__ == "__main__":
    generate_fig10()
