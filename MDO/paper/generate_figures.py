#!/usr/bin/env python3
"""Publication-grade figure generator for the GraPHIC 17D Kinetic MDO & Surrogate paper."""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import spearmanr

from cft_revival.pic2d.models import ChannelGeometry, Grid2D
from problems.cft_hempt import (
    CFTHemptMDOProblem,
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleanv2_plot_helpers import draw_bfield_streamlines

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.0,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})

OUT_FIGS = Path("MDO/paper/figures")
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def _compute_geom_and_B(params: dict):
    lay = resolve_cft_hempt_layout(params, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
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
    return lay, grid, psi, br, bz


def _draw_thruster(ax, params: dict, *, annotate: bool = False, title: str = ""):
    lay, grid, psi, br, bz = _compute_geom_and_B(params)
    Z, R = np.meshgrid(grid.z_m * 1e3, grid.r_m * 1e3)
    Bmag = np.hypot(br, bz) * 1e3

    cf = ax.contourf(
        Z, R, np.clip(Bmag, 0, 380),
        levels=np.linspace(0, 380, 24),
        cmap="YlGnBu", alpha=0.36, extend="max",
    )
    draw_bfield_streamlines(ax, grid.z_m * 1e3, grid.r_m * 1e3, br, bz, color="#0369a1", density=1.10 if annotate else 0.90, linewidth=0.72, arrowsize=0.72, alpha=0.82, zorder=3)

    wp_z = [z * 1e3 for z, _ in lay.wall_profile_rz_m]
    wp_r = [r * 1e3 for _, r in lay.wall_profile_rz_m]
    tw = float(params["wall_thickness_mm"])
    # Conformal ceramic wall polygon of uniform radial thickness t_w (matches real liner geometry)
    poly_pts = list(zip(wp_z, wp_r)) + [(z, r + tw) for z, r in reversed(list(zip(wp_z, wp_r)))]
    ceramic_col = "#e2e8f0" if params["wall_eps_r"] < 6.0 else "#fef08a"
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor=ceramic_col, edgecolor="#334155", lw=1.1, zorder=4))
    ax.plot(wp_z, wp_r, color="#0f172a", lw=2.0, zorder=5)

    # Anode at z=0
    ax.plot([0, 0], [0, wp_r[0]], color="#dc2626", lw=3.8, solid_capstyle="butt", zorder=6)

    # Magnet rings (supports both rectangular stepped rings and beveled/conical frustums + tilted M arrows!)
    for idx, ring in enumerate(lay.magnet_rings):
        z0, z1 = ring["z_a_m"] * 1e3, ring["z_b_m"] * 1e3
        ria = ring.get("r_in_a_m", ring["r_in_m"]) * 1e3
        rib = ring.get("r_in_b_m", ring["r_in_m"]) * 1e3
        roa = ring.get("r_out_a_m", ring["r_out_m"]) * 1e3
        rob = ring.get("r_out_b_m", ring["r_out_m"]) * 1e3
        is_pos = ring["b_rem_t"] >= 0.0
        is_aux = idx >= 3
        col = "#f97316" if is_aux else ("#ef4444" if is_pos else "#3b82f6")
        pts = [(z0, ria), (z1, rib), (z1, rob), (z0, roa)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, alpha=0.86, edgecolor="#1e293b", lw=0.95 if annotate else 0.75, zorder=5))
        zc = 0.5 * (z0 + z1)
        rc = 0.25 * (ria + rib + roa + rob)
        tilt_deg = float(ring.get("tilt_deg", 0.0))
        tilt_rad = np.radians(tilt_deg)
        sgn = 1.0 if is_pos else -1.0
        w_ax = z1 - z0
        h_rad = 0.5 * ((roa - ria) + (rob - rib))
        half_len = 0.30 * (min(w_ax, h_rad) if abs(tilt_deg) > 1e-3 else w_ax)
        dz_a = sgn * np.cos(tilt_rad) * half_len
        dr_a = sgn * np.sin(tilt_rad) * half_len
        if w_ax > 2.2:
            ax.annotate(
                "", xy=(zc + dz_a, rc + dr_a), xytext=(zc - dz_a, rc - dr_a),
                arrowprops=dict(
                    arrowstyle="->", color="white",
                    lw=1.25 if annotate else 0.9,
                    mutation_scale=9.5 if annotate else 6.5,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )
        if annotate and not is_aux:
            lbl = f"$M_{idx + 1}$"
            lx = zc - (1.8 if idx == 2 else 0.0)
            ax.text(
                lx, max(roa, rob) + 0.85, lbl, ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#0f172a", zorder=7,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72),
            )

    # Side-mounted cathode outside housing & beam
    cz0, cz1 = lay.cathode_z_start_m * 1e3, lay.cathode_z_end_m * 1e3
    cr0, cr1 = lay.cathode_r_inner_m * 1e3, lay.cathode_r_outer_m * 1e3
    ax.add_patch(Rectangle((cz0, cr0), cz1 - cz0, cr1 - cr0, facecolor="#10b981", alpha=0.92, edgecolor="#064e3b", lw=1.0 if annotate else 0.75, zorder=6))

    z_ex = lay.z_exit_m * 1e3
    ax.axvline(z_ex, color="#64748b", ls="--", lw=0.95, zorder=3)
    ax.axhline(0.0, color="#0f172a", ls="-.", lw=0.8, zorder=3)

    if annotate:
        halo = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.84)
        for si, (zz, rr) in enumerate(zip(wp_z, wp_r)):
            ax.scatter([zz], [rr], color="#dc2626", s=26, zorder=8, edgecolor="white", lw=0.6)
            if si == 0:
                ax.text(zz + 1.1, rr - 0.5, r"$R_0$", ha="left", va="top", fontsize=7.6, fontweight="bold", color="#991b1b", zorder=8, bbox=halo)
            elif si == 3:
                ax.text(zz - 1.3, rr - 1.1, r"$R_3$", ha="right", va="top", fontsize=7.6, fontweight="bold", color="#991b1b", zorder=8, bbox=halo)
            else:
                ax.text(zz, rr - 1.1, f"$R_{si}$", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#991b1b", zorder=8, bbox=halo)
        for si in range(3):
            za, zb = wp_z[si], wp_z[si + 1]
            ax.annotate("", xy=(zb, 1.3), xytext=(za, 1.3), arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=0.85, shrinkA=0, shrinkB=0), zorder=7)
            ax.text(0.5 * (za + zb), 2.0, f"$L_{si + 1}$", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a", zorder=7, bbox=halo)
        ax.annotate(
            r"Ceramic $t_w, \varepsilon_r$",
            xy=(wp_z[1], wp_r[1] + 0.55 * tw),
            xytext=(1.0, 31.8), fontsize=7.5, fontweight="bold", color="#334155",
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9), zorder=8, bbox=halo,
        )
        m2 = lay.magnet_rings[1]
        ax.annotate(
            r"$t_{\mathrm{mag}}, B_{\mathrm{rem},1..3}$",
            xy=(m2["z_b_m"] * 1e3 - 2.0, m2["r_out_m"] * 1e3),
            xytext=(7.0, 42.0), fontsize=7.5, fontweight="bold", color="#1e3a8a",
            arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.9), zorder=8, bbox=halo,
        )
        maux = lay.magnet_rings[-1]
        ax.annotate(
            r"Aux ($\alpha_{\mathrm{aux}}, \Delta z_{M3}$)",
            xy=(0.5 * (maux["z_a_m"] + maux["z_b_m"]) * 1e3, maux["r_out_m"] * 1e3 + 0.2),
            xytext=(32.6, 36.2), ha="right", fontsize=7.4, fontweight="bold", color="#9a3412",
            arrowprops=dict(arrowstyle="->", color="#9a3412", lw=0.9), zorder=8, bbox=halo,
        )
        ax.annotate(
            "Flush Neutralizer\n(inward $-v_z$, $z_{\\max}$)",
            xy=(0.5 * (cz0 + cz1), cr1),
            xytext=(44.5, 40.5), fontsize=7.3, fontweight="bold", color="#065f46",
            arrowprops=dict(arrowstyle="->", color="#065f46", lw=0.9), zorder=8, bbox=halo,
        )
        ax.annotate(
            r"Anode ($V_a, \dot{m}$)",
            xy=(0.2, 5.1),
            xytext=(2.6, 5.1), va="center", fontsize=6.9, fontweight="bold", color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.85), zorder=8, bbox=halo,
        )
        ax.text(z_ex + 1.0, 46.2, "Exit ($j=68$)", va="top", fontsize=7.2, fontweight="bold", color="#475569", zorder=8, bbox=halo)
        ax.text(z_ex + 15.0, 12.0, "Plume & Beam\n(60 axial cells)", fontsize=7.4, style="italic", color="#1e293b", ha="center", zorder=7, bbox=halo)
        ax.text(z_ex + 15.0, 1.2, "Symmetry axis $r = 0$", fontsize=7.0, ha="center", va="bottom", color="#334155", zorder=7, bbox=halo)

    ax.set_xlim(-1.0, (lay.z_exit_m + lay.plume_length_m) * 1e3)
    ax.set_ylim(0.0, lay.plume_radius_m * 1e3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=8.8 if annotate else 8.4, fontweight="bold" if annotate else "normal", pad=5)
    return cf


def make_fig0():
    prob = CFTHemptMDOProblem()
    fig = plt.figure(figsize=(10.4, 6.45), dpi=220)
    # 2-row layout: top = strict 1:1 annotated schematic + compact legend card;
    # bottom = 1x4 morphing gallery with proportional widths so all 4 share exact 1:1 mm scale & identical height.
    outer = fig.add_gridspec(2, 1, height_ratios=[2.12, 1.0], hspace=0.34)
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[1.92, 1.0], wspace=0.14)
    ax_main = fig.add_subplot(top_gs[0, 0])
    ax_leg = fig.add_subplot(top_gs[0, 1])

    p_schem = dict(prob.nominal)
    p_schem.update({
        "r_anode_mm": 9.0, "r_c1_mm": 10.5, "r_c2_mm": 9.5, "r_exit_mm": 13.5,
        "wall_thickness_mm": 2.5, "wall_eps_r": 9.8, "aux_magnet_ratio": 0.45,
    })
    cf = _draw_thruster(
        ax_main, p_schem, annotate=True,
        title="(a) 16D-to-26D Coupled Cut-Cell CFT/HEMPT Architecture (1:1 mm Scale)",
    )
    ax_main.set_xlabel("Axial coordinate $z$ (mm)")
    ax_main.set_ylabel("Radial coordinate $r$ (mm)")
    divider = make_axes_locatable(ax_main)
    cax = divider.append_axes("right", size="3.8%", pad=0.10)
    cbar = fig.colorbar(cf, cax=cax, ticks=[0, 50, 100, 150, 200, 250, 300, 350])
    cbar.set_label(r"$|\mathbf{B}|$ (mT)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    # Clean visual legend & parameterization summary panel beside (a)
    ax_leg.axis("off")
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.add_patch(FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.95,
    ))
    ax_leg.text(0.50, 0.935, "Architecture & Component Key", ha="center", va="top",
                fontsize=8.8, fontweight="bold", color="#0f172a")
    ax_leg.plot([0.07, 0.93], [0.875, 0.875], color="#cbd5e1", lw=0.8)

    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor="#ef4444", alpha=0.86, edgecolor="#1e293b", lw=0.8, label=r"$+z\ \mathrm{Sm_2Co_{17}}$ ring ($M_1, M_3$)"),
        Rectangle((0, 0), 1, 1, facecolor="#3b82f6", alpha=0.86, edgecolor="#1e293b", lw=0.8, label=r"$-z\ \mathrm{Sm_2Co_{17}}$ ring ($M_2$)"),
        Rectangle((0, 0), 1, 1, facecolor="#f97316", alpha=0.86, edgecolor="#1e293b", lw=0.8, label=r"Aux exit ring ($\alpha_{\mathrm{aux}}, \Delta z_{M3}$)"),
        Rectangle((0, 0), 1, 1, facecolor="#fef08a", edgecolor="#334155", lw=0.9, label=r"$\mathrm{Al_2O_3}$ ceramic ($\varepsilon_r = 9.8$)"),
        Rectangle((0, 0), 1, 1, facecolor="#e2e8f0", edgecolor="#334155", lw=0.9, label=r"BN ceramic ($\varepsilon_r = 4.5$)"),
        Rectangle((0, 0), 1, 1, facecolor="#10b981", alpha=0.92, edgecolor="#064e3b", lw=0.8, label=r"Flush neutralizer ($z_{\max}$, $-v_z$)"),
        Line2D([0], [0], color="#dc2626", lw=3.2, label=r"Anode plane ($z=0,\ V_a,\ \dot{m}$)"),
        Line2D([0], [0], color="#0369a1", lw=1.0, label=r"Directional Amperian $\mathbf{B}(r,z)$"),
        Line2D([0], [0], color="#64748b", lw=1.0, ls="--", label="Pinned exit plane ($j = 68$)"),
    ]
    ax_leg.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.05, 0.865),
        frameon=False, fontsize=7.55, handlelength=1.55, handletextpad=0.65, labelspacing=0.48,
    )
    ax_leg.plot([0.07, 0.93], [0.245, 0.245], color="#cbd5e1", lw=0.8)
    ax_leg.text(
        0.08, 0.215,
        "All panels drawn at strict 1:1\n"
        "mm-per-mm aspect ($\\Delta r = 0.50$ mm,\n"
        "$R_{\\mathrm{plume}} = 48$ mm, $96\\times 128$ grid).\n"
        "Gallery (b1–b4) shares identical scale.",
        ha="left", va="top", fontsize=7.2, color="#334155", linespacing=1.35,
    )

    gallery = [
        ("Nominal Bore", dict(prob.nominal)),
        ("Conv.\u2013Div. Nozzle", {**prob.nominal, "r_anode_mm": 13.5, "r_c1_mm": 7.0, "r_c2_mm": 8.0, "r_exit_mm": 16.5, "aux_magnet_ratio": 0.50, "wall_eps_r": 9.8}),
        ("Short Wide Flare", {**prob.nominal, "r_anode_mm": 7.0, "r_c1_mm": 11.0, "r_c2_mm": 14.5, "r_exit_mm": 17.5, "l_stage1_mm": 7.0, "l_stage2_mm": 8.0, "l_stage3_mm": 8.0, "aux_magnet_ratio": 0.40}),
        ("Beveled+Tilted Frustum", {**prob.nominal, "r_anode_mm": 12.0, "r_c1_mm": 6.5, "r_c2_mm": 14.0, "r_exit_mm": 9.0, "l_stage1_mm": 14.0, "l_stage2_mm": 14.0, "l_stage3_mm": 14.0, "aux_magnet_ratio": 0.45, "wall_eps_r": 9.8, "conformal_magnets": True, "mag_tilt_m1_deg": 25.0, "mag_tilt_m2_deg": -35.0, "mag_tilt_m3_deg": 30.0}),
    ]
    # Exact physical axial spans for equal-height, equal-mm-scale gallery panels
    g_widths = []
    for _, gp in gallery:
        lay_g = resolve_cft_hempt_layout(gp, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
        g_widths.append((lay_g.z_exit_m + lay_g.plume_length_m) * 1e3 + 1.0)
    bot_gs = outer[1].subgridspec(1, 4, width_ratios=g_widths, wspace=0.14)
    for gi, (gtitle, gp) in enumerate(gallery):
        ax_g = fig.add_subplot(bot_gs[0, gi])
        _draw_thruster(ax_g, gp, annotate=False, title=f"(b{gi + 1}) {gtitle}")
        ax_g.set_xlabel("$z$ (mm)", fontsize=8.2)
        if gi == 0:
            ax_g.set_ylabel("$r$ (mm)", fontsize=8.2)
        else:
            ax_g.set_yticklabels([])
        ax_g.tick_params(labelsize=7.5)

    fig.savefig(OUT_FIGS / "fig0_17d_design_space.pdf", bbox_inches="tight")
    fig.savefig("/tmp/fig0_preview.png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved 1:1 aspect fig0_17d_design_space.pdf")


def make_fig1():
    rows = []
    with open("out/cft_hempt_10000_w0/ledger.csv") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok":
                rows.append(r)

    # Compute the exact full 4D non-dominated Pareto front directly from all 9,986 valid runs (137 designs)
    X_w0 = np.column_stack([
        np.array([float(r["obj.thrust_mn"]) for r in rows]),
        np.array([float(r["obj.anode_isp_s"]) for r in rows]),
        -np.array([float(r["obj.theta_90_deg"]) for r in rows]),
        -np.array([float(r["obj.wall_erosion_mm_khr"]) for r in rows]),
    ])
    is_par = np.ones(len(rows), dtype=bool)
    for i in range(len(rows)):
        if not is_par[i]:
            continue
        if np.any(np.all(X_w0 >= X_w0[i], axis=1) & np.any(X_w0 > X_w0[i], axis=1)):
            is_par[i] = False
        else:
            is_par[np.all(X_w0 <= X_w0[i], axis=1) & np.any(X_w0 < X_w0[i], axis=1)] = False

    bn_ero = np.array([float(r["obj.wall_erosion_mm_khr"]) for r in rows if abs(float(r["param.wall_eps_r"]) - 4.5) < 0.5])
    al_ero = np.array([float(r["obj.wall_erosion_mm_khr"]) for r in rows if abs(float(r["param.wall_eps_r"]) - 9.8) < 0.5])
    aux = np.array([float(r["param.aux_magnet_ratio"]) for r in rows])
    th90 = np.array([float(r["obj.theta_90_deg"]) for r in rows])
    T_w0 = np.array([float(r["obj.thrust_mn"]) for r in rows])
    Isp_w0 = np.array([float(r["obj.anode_isp_s"]) for r in rows])
    Ltot = np.array([float(r["param.l_stage1_mm"]) + float(r["param.l_stage2_mm"]) + float(r["param.l_stage3_mm"]) for r in rows])

    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.7), dpi=200)

    bins = np.linspace(-3.5, 1.5, 45)
    axs[0, 0].hist(np.log10(np.clip(bn_ero, 1e-4, 1e3)), bins=bins, alpha=0.55, color="#dc2626", label=f"BN ($n={len(bn_ero):,}$, med {np.median(bn_ero):.4f})")
    axs[0, 0].hist(np.log10(np.clip(al_ero, 1e-4, 1e3)), bins=bins, alpha=0.60, color="#2563eb", label=f"$\\mathrm{{Al_2O_3}}$ ($n={len(al_ero):,}$, med {np.median(al_ero):.4f})")
    axs[0, 0].axvline(np.log10(np.median(bn_ero)), color="#991b1b", ls="--", lw=1.4)
    axs[0, 0].axvline(np.log10(np.median(al_ero)), color="#1e3a8a", ls="--", lw=1.4)
    axs[0, 0].set_xlabel(r"$\log_{10}(\dot{h}_{\mathrm{peak}}\ [\mathrm{mm/khr}])$")
    axs[0, 0].set_ylabel("Design count")
    axs[0, 0].set_title(r"(a) Ceramic Wall Sputter Erosion ($3.2\times$ Median Drop)")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    sc = axs[0, 1].scatter(aux, th90, c=Ltot, cmap="viridis", s=3.2, alpha=0.45, rasterized=True)
    top_idx = np.argsort(th90)[:10]
    axs[0, 1].scatter(aux[top_idx], th90[top_idx], c="#ef4444", edgecolor="black", lw=0.6, s=34, zorder=5, label=r"Top-10 collimated ($\theta_{90}<55^\circ$)")
    cbar = fig.colorbar(sc, ax=axs[0, 1], pad=0.02)
    cbar.set_label("Total length $L$ (mm)", fontsize=8.2)
    axs[0, 1].axvline(0.0, color="#64748b", ls=":", lw=1.0)
    axs[0, 1].set_xlabel(r"Yeo--Ogawa auxiliary magnet ratio $\alpha_{\mathrm{aux}}$")
    axs[0, 1].set_ylabel(r"Plume divergence $\theta_{90}$ (deg)")
    axs[0, 1].set_title(r"(b) Rediscovery of Positive $\alpha_{\mathrm{aux}}$ Collimation")
    axs[0, 1].legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left")

    lbins = np.linspace(18, 54, 19)
    axs[1, 0].hist(Ltot, bins=lbins, density=True, alpha=0.45, color="#64748b", edgecolor="#334155", lw=0.6, label=f"All 9,986 Sobol (med {np.median(Ltot):.1f} mm)")
    axs[1, 0].hist(Ltot[is_par], bins=lbins, density=True, alpha=0.62, color="#f97316", edgecolor="#9a3412", lw=0.8, label=f"Wave 0 Pareto (med {np.median(Ltot[is_par]):.1f} mm)")
    axs[1, 0].axvline(42.0, color="#dc2626", ls="--", lw=1.2)
    cut_ratio = float((Ltot >= 42.0).mean()) / max(float((Ltot[is_par] >= 42.0).mean()), 1e-9)
    axs[1, 0].text(42.5, 0.052, f"Long channels\n($L\\geq 42$ mm)\n{cut_ratio:.1f}$\\times$ cut out!", fontsize=7.9, fontweight="bold", color="#b91c1c")
    axs[1, 0].set_xlabel("Total discharge channel length $L = L_1 + L_2 + L_3$ (mm)")
    axs[1, 0].set_ylabel("Probability density")
    axs[1, 0].set_title(r"(c) Short-Horizon ($0.60\ \mu$s) Channel-Length Survival Bias")
    axs[1, 0].legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left")

    sc2 = axs[1, 1].scatter(T_w0[~is_par], Isp_w0[~is_par], c=th90[~is_par], cmap="coolwarm", s=3.5, alpha=0.35, vmin=55, vmax=77, rasterized=True)
    axs[1, 1].scatter(T_w0[is_par], Isp_w0[is_par], c="#16a34a", edgecolor="black", lw=0.5, s=24, zorder=5, label=f"4D Pareto front ({int(is_par.sum())} designs)")
    cbar2 = fig.colorbar(sc2, ax=axs[1, 1], pad=0.02)
    cbar2.set_label(r"$\theta_{90}$ (deg)", fontsize=8.2)
    axs[1, 1].set_xlabel(r"Transient thrust $T$ at $0.60\ \mu$s (mN)")
    axs[1, 1].set_ylabel(r"Transient anode $I_{\mathrm{sp},a}$ (s)")
    axs[1, 1].set_title(r"(d) Wave 0 Objective Manifold ($N=9{,}986$)")
    axs[1, 1].legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig1_wave0_manifold.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_wave0_manifold.pdf")


def make_fig2():
    w0 = {}
    for f in glob.glob("out/cft_hempt_10000_w0/results/*.json"):
        d = json.loads(open(f).read())
        if d.get("status") == "ok":
            w0[f.split("/")[-1].replace(".json", "")] = d

    clean_all = {}
    for camp in ["cft_hempt_cal32_tier1", "cft_hempt_pareto125_tier1"]:
        for f in sorted(glob.glob(f"out/{camp}/results/*.json")):
            cid = f.split("/")[-1].replace(".json", "")
            d = json.loads(open(f).read())
            if d.get("status") != "ok":
                continue
            tr = d.get("diagnostics", {}).get("trajectory", [])
            pmin = min((x["phi_min_v"] for x in tr), default=0.0)
            pmax = max((x["phi_max_v"] for x in tr), default=0.0)
            if pmax <= 1500.0 and pmin >= -400.0:
                clean_all[cid] = d

    fig = plt.figure(figsize=(10.0, 6.25), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.14, 1.0], wspace=0.36, hspace=0.36)
    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])

    curves = [
        ("w00_d7774", r"w00_d7774 (#1 $T$: $0.62\to 2.35$ mN)", "#15803d", "-", 2.2),
        ("w00_d6219", r"w00_d6219 (#1 $I_{\mathrm{sp}}$: $0.14\to 1.59$ mN)", "#2563eb", "-", 2.0),
        ("w00_d0543", r"w00_d0543 ($0.16\to 1.51$ mN, low ero)", "#7c3aed", "-", 1.8),
        ("w00_d9139", r"w00_d9139 (balanced: $0.26\to 1.24$ mN)", "#0891b2", "-", 1.9),
        ("w00_d0000", r"w00_d0000 (nominal: $0.15\to 0.41$ mN)", "#0f172a", "--", 1.6),
        ("w00_d0459", "w00_d0459 (seed-flush collapse)", "#dc2626", ":", 1.8),
        ("w00_d1179", "w00_d1179 (seed-flush collapse)", "#f97316", ":", 1.8),
    ]
    for cid, lbl, col, ls, lw in curves:
        if cid in clean_all:
            tr = clean_all[cid]["diagnostics"]["trajectory"]
            ax00.plot([p["t_us"] for p in tr], [p["thrust_mn"] for p in tr], label=lbl, color=col, ls=ls, lw=lw)
    ax00.axvline(0.60, color="#64748b", ls="--", lw=1.1)
    ax00.set_ylim(-0.08, 2.95)
    ax00.text(
        0.68, 1.32, "Wave 0\n(0.60 $\\mu$s)", fontsize=7.3, color="#334155", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
    )
    ax00.set_xlabel(r"Plasma simulation time $t$ ($\mu$s)")
    ax00.set_ylabel(r"Instantaneous thrust $T(t)$ (mN)")
    ax00.set_title(r"(a) $0\to 4.0\ \mu$s Ignition vs. Seed-Flush Collapse")
    ax00.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=6.5, labelspacing=0.34)

    metrics = [
        ("wall_erosion_mm_khr", "Wall Erosion\n" + r"$\dot{h}_{\mathrm{peak}}$"),
        ("theta_90_deg", "Plume Div.\n" + r"$\theta_{90}$"),
        ("thrust_mn", "Thrust\n" + r"$T$"),
        ("anode_isp_s", "Anode Isp\n" + r"$I_{\mathrm{sp},a}$"),
    ]
    rhos, lbls = [], []
    for k, lbl in metrics:
        x = [w0[c]["objectives"][k] for c in clean_all if c in w0]
        y = [clean_all[c]["objectives"][k] for c in clean_all if c in w0]
        r, _ = spearmanr(x, y)
        rhos.append(r)
        lbls.append(lbl)
    cols = ["#16a34a" if r > 0.7 else ("#f59e0b" if r > 0.25 else "#dc2626") for r in rhos]
    bars = ax01.bar(range(len(rhos)), rhos, color=cols, width=0.52, edgecolor="black", lw=0.6)
    ax01.axhline(0.0, color="black", lw=0.8)
    ax01.set_ylim(-0.06, 1.08)
    ax01.set_xticks(range(len(rhos)))
    ax01.set_xticklabels(lbls)
    ax01.set_ylabel(r"Spearman $\rho$ (0.60 vs. 4.0 $\mu$s)")
    ax01.set_title(f"(b) Short-Horizon Rank Fidelity ($n={len(clean_all)}$ Clean Runs)")
    for b, r in zip(bars, rhos):
        ax01.text(b.get_x() + b.get_width() / 2, r + 0.025, f"{r:+.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Real 2D plasma fields of balanced igniter w00_d9139 (strict 1:1 mm-per-mm aspect)
    pv = json.loads(Path("out/cft_hempt_10000_w0/previews/w00_d9139.json").read_text())
    phi_2d = np.array(pv["phi_v"], dtype=np.float64)
    ne_2d = np.array(pv["log10_ne"], dtype=np.float64)
    pmask = np.array(pv["plasma_mask"], dtype=np.float64)
    lay9 = resolve_cft_hempt_layout(pv["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
    extent = [0.0, (lay9.z_exit_m + lay9.plume_length_m) * 1e3, 0.0, lay9.plume_radius_m * 1e3]
    wp9_z = [z * 1e3 for z, _ in lay9.wall_profile_rz_m]
    wp9_r = [r * 1e3 for _, r in lay9.wall_profile_rz_m]
    z_ex9 = lay9.z_exit_m * 1e3

    phi_m = np.ma.masked_where(pmask < 0.5, phi_2d)
    ne_m = np.ma.masked_where(pmask < 0.5, ne_2d)

    im1 = ax10.imshow(phi_m, origin="lower", aspect="equal", extent=extent, cmap="inferno")
    ax10.set_aspect("equal", adjustable="box")
    ax10.set_facecolor("#1e293b")
    ax10.grid(False)
    ax10.plot(wp9_z, wp9_r, color="#e2e8f0", lw=1.4, alpha=0.95, zorder=4)
    ax10.axvline(z_ex9, color="white", ls="--", lw=1.0, alpha=0.88, zorder=4)
    div1 = make_axes_locatable(ax10)
    cax1 = div1.append_axes("right", size="4.5%", pad=0.08)
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_label(r"$\phi$ (V)", fontsize=8.2)
    cb1.ax.tick_params(labelsize=7.8)
    ax10.set_xlabel("Axial $z$ (mm)")
    ax10.set_ylabel("Radial $r$ (mm)")
    ax10.set_title(r"(c) Champion w00_d9139: 2D Potential $\phi(r,z)$")

    im2 = ax11.imshow(ne_m, origin="lower", aspect="equal", extent=extent, cmap="plasma", vmin=14.5, vmax=18.2)
    ax11.set_aspect("equal", adjustable="box")
    ax11.set_facecolor("#1e293b")
    ax11.grid(False)
    ax11.plot(wp9_z, wp9_r, color="#e2e8f0", lw=1.4, alpha=0.95, zorder=4)
    ax11.axvline(z_ex9, color="white", ls="--", lw=1.0, alpha=0.88, zorder=4)
    div2 = make_axes_locatable(ax11)
    cax2 = div2.append_axes("right", size="4.5%", pad=0.08)
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label(r"$\log_{10}(n_e\ [\mathrm{m^{-3}}])$", fontsize=8.2)
    cb2.ax.tick_params(labelsize=7.8)
    ax11.set_xlabel("Axial $z$ (mm)")
    ax11.set_ylabel("Radial $r$ (mm)")
    ax11.set_title(r"(d) Champion w00_d9139: Cusp-Confined $\log_{10} n_e(r,z)$")

    fig.savefig(OUT_FIGS / "fig2_cal32_trajectories.pdf", bbox_inches="tight")
    fig.savefig("/tmp/fig2_preview.png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved 1:1 aspect fig2_cal32_trajectories.pdf")


def make_fig3():
    sh = json.loads(Path("out/surrogate_w0_9986/shootout_results.json").read_text())
    ext = sh["extended"]
    res_map = {r["method"]: r for r in sh["results"]}

    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.55), dpi=200)

    f_keys = ["log10_ni", "log10_ne", "phi_v", "te_ev", "v_ir_kms", "v_iz_kms"]
    f_lbls = [r"$\log_{10} n_i$", r"$\log_{10} n_e$", r"$\phi$", r"$T_e$", r"$v_{ir}$", r"$v_{iz}$"]
    x = np.arange(len(f_keys))
    w = 0.36
    u_l2 = [ext["ufno-2d"]["field_rel_l2"][k] * 100.0 for k in f_keys]
    t_l2 = [ext["transolver"]["field_rel_l2"][k] * 100.0 for k in f_keys]
    axs[0].bar(x - w / 2, u_l2, width=w, color="#2563eb", edgecolor="black", lw=0.5, label="U-FNO (19.9M)")
    axs[0].bar(x + w / 2, t_l2, width=w, color="#f97316", edgecolor="black", lw=0.5, label="Transolver (0.42M)")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(f_lbls)
    axs[0].set_ylabel(r"Held-out relative $L_2$ error (\%)")
    axs[0].set_title("(a) 2D Field Accuracy (1,997 Unseen)")
    axs[0].legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.2)
    for i in range(3):
        axs[0].text(x[i] - w / 2, u_l2[i] + 0.6, f"{u_l2[i]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1e40af")

    o_keys = ["thrust_mn", "anode_isp_s", "anode_efficiency_pct", "theta_90_deg", "wall_lifetime_khr", "wall_erosion_mm_khr"]
    o_lbls = [r"$T$", r"$I_{\mathrm{sp}}$", r"$\eta_a$", r"$\theta_{90}$", r"$t_{\mathrm{life}}$", r"$\dot{h}$"]
    xo = np.arange(len(o_keys))
    u_rho = [ext["ufno-2d"]["objective_metrics"][k]["spearman_rho"] for k in o_keys]
    t_rho = [ext["transolver"]["objective_metrics"][k]["spearman_rho"] for k in o_keys]
    t_r2 = [ext["transolver"]["objective_metrics"][k]["r2"] for k in o_keys]
    axs[1].bar(xo - w / 2, u_rho, width=w, color="#2563eb", alpha=0.85, edgecolor="black", lw=0.5, label=r"U-FNO $\rho$")
    axs[1].bar(xo + w / 2, t_rho, width=w, color="#f97316", alpha=0.90, edgecolor="black", lw=0.5, label=r"Transolver $\rho$")
    axs[1].scatter(xo + w / 2, t_r2, color="#0f172a", marker="D", s=22, zorder=5, label=r"Transolver $R^2$")
    axs[1].set_ylim(0.25, 1.07)
    axs[1].set_xticks(xo)
    axs[1].set_xticklabels(o_lbls)
    axs[1].set_ylabel(r"Held-out Spearman $\rho$ & $R^2$")
    axs[1].set_title("(b) Scalar Objective Fidelity")
    axs[1].legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.0)

    names = ["H100 PIC\n(tier0)", "Transolver\n(0.42M)", "U-FNO\n(19.9M)"]
    lat_ms = [93200.0, res_map["transolver"]["infer_ms_per_sample"], res_map["ufno-2d"]["infer_ms_per_sample"]]
    axs[2].bar(range(3), lat_ms, color=["#64748b", "#f97316", "#2563eb"], width=0.52, edgecolor="black", lw=0.6)
    axs[2].set_yscale("log")
    axs[2].set_ylim(0.1, 6e5)
    axs[2].set_xticks(range(3))
    axs[2].set_xticklabels(names)
    axs[2].set_ylabel("Latency per design (ms, log scale)")
    axs[2].set_title("(c) Inference Latency & Speedup")
    axs[2].text(0, lat_ms[0] * 1.4, "93.2 s\n(1x)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axs[2].text(1, lat_ms[1] * 1.5, f"{lat_ms[1]:.2f} ms\n(100,000x)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#c2410c")
    axs[2].text(2, lat_ms[2] * 1.5, f"{lat_ms[2]:.2f} ms\n(168,800x)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e40af")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig3_surrogate_shootout.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_surrogate_shootout.pdf")


def make_fig4_verification():
    """Figure 5: 16 us Plateau, Channel-Length Settling Law, Grid/dt Convergence, and c=1.0 Cure."""
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.8), dpi=200)

    # (a) 16 us Steady-State Plateau & Breathing Modes (probe16_tier2)
    p16_curves = [
        ("w00_d0574", "w00_d0574 (10.5 mN, 52.9°, 100 khr)", "#15803d", "-", 2.1),
        ("w00_d0543", "w00_d0543 (2.91 mN, 955 s, 100 khr)", "#2563eb", "-", 2.0),
        ("w00_d6219", "w00_d6219 (2.49 mN, ~125 kHz breathing)", "#dc2626", "-", 1.9),
        ("w00_d3979", "w00_d3979 (1.03 mN, 390 s)", "#0891b2", "--", 1.7),
        ("w00_d3459", "w00_d3459 (0.81 mN, 398 s)", "#64748b", ":", 1.6),
    ]
    for cid, lbl, col, ls, lw in p16_curves:
        fp = Path(f"out/cft_hempt_probe16_tier2/results/{cid}.json")
        if fp.exists():
            d = json.loads(fp.read_text())
            if d.get("status") == "ok":
                tr = d["diagnostics"]["trajectory"]
                axs[0, 0].plot([p["t_us"] for p in tr], [p["thrust_mn"] for p in tr], label=lbl, color=col, ls=ls, lw=lw)
    axs[0, 0].axvline(8.0, color="#0f172a", ls="--", lw=1.1)
    axs[0, 0].text(
        8.25, 4.7, "Steady window\n" + r"$t_{\mathrm{ss}}=8\ \mu$s",
        fontsize=7.5, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.88),
    )
    axs[0, 0].set_ylim(0.0, 14.2)
    axs[0, 0].set_xlabel(r"Plasma simulation time $t$ ($\mu$s)")
    axs[0, 0].set_ylabel(r"Thrust $T(t)$ (mN)")
    axs[0, 0].set_title(r"(a) $0\to 16\ \mu$s Steady-State Plateau & Breathing Mode")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", fontsize=6.7)

    # (b) Channel-Length Settling-Time Law (18 -> 54 mm at 500 V, 5 sccm, Al2O3)
    len_colors = {18: "#94a3b8", 24: "#f59e0b", 30: "#2563eb", 36: "#7c3aed", 42: "#16a34a", 48: "#dc2626", 54: "#0f172a"}
    for L in [18, 24, 30, 36, 42, 48, 54]:
        fp = Path(f"out/cft_hempt_len_study/results/len_L{L:02d}mm.json")
        fp2 = Path(f"out/cft_hempt_len_study_c100/results/len_L{L:02d}mm.json")
        use = fp2 if (fp2.exists() and json.loads(fp2.read_text()).get("status") == "ok") else fp
        if use.exists():
            d = json.loads(use.read_text())
            if d.get("status") == "ok":
                tr = d["diagnostics"]["trajectory"]
                o = d["objectives"]
                axs[0, 1].plot(
                    [p["t_us"] for p in tr],
                    [p["thrust_mn"] for p in tr],
                    color=len_colors[L],
                    lw=2.1 if L in (42, 54) else 1.65,
                    label=f"$L={L}$ mm ({o['thrust_mn']:.2f} mN, {o['theta_90_deg']:.1f}°)",
                )
    axs[0, 1].set_xlabel(r"Plasma simulation time $t$ ($\mu$s)")
    axs[0, 1].set_ylabel(r"Thrust $T(t)$ (mN)")
    axs[0, 1].set_title(r"(b) Channel-Length Settling Law ($L=18\to 54$ mm)")
    axs[0, 1].legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", fontsize=6.9)

    # (c) Grid / Timestep / PPC Convergence on w00_d9139 (8.0 us)
    conv_items = [
        ("conv_grid_050mm_base", "0.50 mm\nBase"),
        ("conv_ppc_64k_wr8", "0.50 mm\n64k/wr8"),
        ("conv_dt_05ps", "0.50 mm\n5 ps"),
        ("conv_dt_03ps", "0.50 mm\n3 ps"),
        ("conv_grid_033mm", "0.33 mm\n144×192"),
        ("conv_grid_025mm", "0.25 mm\n192×256"),
    ]
    c_lbls, c_T, c_th = [], [], []
    for cid, lbl in conv_items:
        fp = Path(f"out/cft_hempt_conv_study/results/{cid}.json")
        if fp.exists():
            d = json.loads(fp.read_text())
            if d.get("status") == "ok":
                c_lbls.append(lbl)
                c_T.append(d["objectives"]["thrust_mn"])
                c_th.append(d["objectives"]["theta_90_deg"])
    xc = np.arange(len(c_lbls))
    ax_c2 = axs[1, 0].twinx()
    b_c = axs[1, 0].bar(xc, c_T, width=0.52, color=["#64748b", "#0891b2", "#3b82f6", "#2563eb", "#16a34a", "#15803d"][:len(xc)], edgecolor="black", lw=0.6, alpha=0.88)
    ax_c2.plot(xc, c_th, color="#dc2626", marker="o", lw=1.8, markersize=5.5, label=r"$\theta_{90}$ (deg)")
    axs[1, 0].set_xticks(xc)
    axs[1, 0].set_xticklabels(c_lbls, fontsize=7.2)
    axs[1, 0].set_ylim(0.0, max(c_T) * 1.16)
    axs[1, 0].set_ylabel(r"Thrust $T$ at $8.0\ \mu$s (mN)", color="#1e3a8a")
    ax_c2.set_ylabel(r"Plume $\theta_{90}$ (deg)", color="#dc2626")
    ax_c2.set_ylim(58, 74)
    ax_c2.grid(False)
    axs[1, 0].set_title("(c) Spatial & Temporal Convergence (0.33 vs. 0.25 mm: 0.16%)")
    for bi, tv in zip(b_c, c_T):
        axs[1, 0].text(bi.get_x() + bi.get_width() / 2, tv + 0.07, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    # (d) Brackbill-Forslund c=1.0 + wr=8 Ringing Cure & Sleeper Recovery
    cure_curves = [
        ("cure_d0610_c100_wr8", "w00_d0610 ($c=1.0$, wr=8): 12.53 mN avg (16.19 @ 8 $\\mu$s)", "#15803d", "-", 2.3),
        ("cure_d2239_c100_wr8", r"w00_d2239 ($c=1.0$, wr=8): 2.15 mN avg (2.40 @ 8 $\mu$s)", "#2563eb", "-", 1.9),
        ("cure_d2239_c085_wr8", "w00_d2239 ($c=0.85$, wr=8): 2.20 mN avg (2.41 @ 8 $\\mu$s)", "#f97316", "--", 1.7),
    ]
    for cid, lbl, col, ls, lw in cure_curves:
        fp = Path(f"out/cft_hempt_conv_study/results/{cid}.json")
        if fp.exists():
            d = json.loads(fp.read_text())
            if d.get("status") == "ok":
                tr = d["diagnostics"]["trajectory"]
                axs[1, 1].plot([p["t_us"] for p in tr], [p["thrust_mn"] for p in tr], label=lbl, color=col, ls=ls, lw=lw)
    axs[1, 1].axvline(0.99, color="#dc2626", ls=":", lw=1.2)
    axs[1, 1].text(
        1.15, 8.8, "Old $c=0.5$ crashed\nd0610 at 0.99 $\\mu$s",
        fontsize=7.3, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fecaca", alpha=0.90),
    )
    axs[1, 1].set_ylim(0.0, 17.5)
    axs[1, 1].set_xlabel(r"Plasma simulation time $t$ ($\mu$s)")
    axs[1, 1].set_ylabel(r"Thrust $T(t)$ (mN)")
    axs[1, 1].set_title("(d) Implicit Damping Cure ($c=1.0$) & 16.2 mN Sleeper")
    axs[1, 1].legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig4_verification_studies.pdf", bbox_inches="tight")
    fig.savefig("/tmp/fig4_verification_studies_preview.png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved fig4_verification_studies.pdf")


if __name__ == "__main__":
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4_verification()
    print("ALL 5 PUBLICATION FIGURES GENERATED!")
