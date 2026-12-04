#!/usr/bin/env python3
"""Generate Figure 8 (fig8_17d_vs_27d_sensitivity.pdf):
17D COTS vs. 27D Beveled/Halbach Geometry & Full 27-Parameter Global Sensitivity Study.
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from scipy.stats import spearmanr

from cft_revival.pic2d.models import ChannelGeometry, Grid2D
from problems.cft_hempt import (
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = REPO_ROOT / "MDO/paper/figures/fig8_17d_vs_27d_sensitivity.pdf"
OUT_PNG = Path("/tmp/fig8_preview.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.4,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})

PARAM_LABELS_17D: dict[str, str] = {
    "v_anode_v": r"$V_{\mathrm{anode}}$ (V)",
    "mass_flow_sccm": r"$\dot{m}_{\mathrm{Xe}}$ (sccm)",
    "wall_eps_r": r"$\varepsilon_r$ (BN/Al$_2$O$_3$)",
    "l_stage2_mm": r"$L_2$ (mid stage)",
    "r_exit_mm": r"$R_3$ (exit rad.)",
    "exit_ring_shift_mm": r"$\Delta z_{M3}$ (exit shift)",
    "b_rem_m3_t": r"$B_{\mathrm{rem},3}$ ($M_3$)",
    "b_rem_m2_t": r"$B_{\mathrm{rem},2}$ ($M_2$)",
    "wall_thickness_mm": r"$t_w$ (liner)",
    "r_c2_mm": r"$R_2$ (cusp 2)",
    "l_stage3_mm": r"$L_3$ (exit stage)",
    "magnet_thick_mm": r"$t_{\mathrm{mag}}$ (ring)",
    "r_c1_mm": r"$R_1$ (cusp 1)",
    "aux_magnet_ratio": r"$\alpha_{\mathrm{aux}}$ (aux)",
    "b_rem_m1_t": r"$B_{\mathrm{rem},1}$ ($M_1$)",
    "l_stage1_mm": r"$L_1$ (anode stg)",
    "r_anode_mm": r"$R_0$ (anode rad.)",
}

PARAM_LABELS_27D_NEW: dict[str, str] = {
    "mag_tilt_m3_deg": r"$\theta_{M3}$ (exit tilt)",
    "m3_dr_in_b_mm": r"$\Delta r_{M3,b}$ (exit bevel)",
    "mag_tilt_m2_deg": r"$\theta_{M2}$ (mid tilt)",
    "m3_dr_in_a_mm": r"$\Delta r_{M3,a}$ ($M_3$ in)",
    "mag_tilt_aux_deg": r"$\theta_{\mathrm{aux}}$ (aux tilt)",
    "m2_dr_in_b_mm": r"$\Delta r_{M2,b}$ ($M_2$ out)",
    "m1_dr_in_b_mm": r"$\Delta r_{M1,b}$ ($M_1$ out)",
    "m2_dr_in_a_mm": r"$\Delta r_{M2,a}$ ($M_2$ in)",
    "mag_tilt_m1_deg": r"$\theta_{M1}$ (anode tilt)",
    "m1_dr_in_a_mm": r"$\Delta r_{M1,a}$ ($M_1$ in)",
}

OBJ_KEYS = ["thrust_mn", "anode_isp_s", "theta_90_deg", "wall_erosion_mm_khr"]
OBJ_LABELS = [r"$T$", r"$I_{\mathrm{sp},a}$", r"$\theta_{90}$", r"$\dot{h}_{\mathrm{peak}}$"]


def _compute_geom_and_B(params: dict):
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
    return lay, grid, psi, br, bz


def _draw_champion_cross_section(
    ax: plt.Axes,
    params: dict,
    *,
    title: str,
    badge_lines: list[str],
    is_27d: bool,
):
    lay, grid, psi, br, bz = _compute_geom_and_B(params)
    Z, R = np.meshgrid(grid.z_m * 1e3, grid.r_m * 1e3)
    Bmag = np.hypot(br, bz) * 1e3

    cf = ax.contourf(
        Z, R, np.clip(Bmag, 0.0, 380.0),
        levels=np.linspace(0.0, 380.0, 24),
        cmap="YlGnBu", alpha=0.38, extend="max",
    )
    psi_pos = np.abs(psi)
    lvls = np.geomspace(
        max(float(np.percentile(psi_pos[psi_pos > 0], 18)), 1e-8),
        float(np.percentile(psi_pos, 96)),
        14,
    )
    ax.contour(Z, R, psi_pos, levels=lvls, colors="#0369a1", linewidths=0.72, alpha=0.82)

    # Ceramic liner polygon
    wp_z = [z * 1e3 for z, _ in lay.wall_profile_rz_m]
    wp_r = [r * 1e3 for _, r in lay.wall_profile_rz_m]
    tw = float(params["wall_thickness_mm"])
    poly_pts = list(zip(wp_z, wp_r)) + [(z, r + tw) for z, r in reversed(list(zip(wp_z, wp_r)))]
    ceramic_col = "#e2e8f0" if float(params["wall_eps_r"]) < 6.0 else "#fef08a"
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor=ceramic_col, edgecolor="#334155", lw=1.1, zorder=4))
    ax.plot(wp_z, wp_r, color="#0f172a", lw=1.9, zorder=5)

    # Anode at z=0
    ax.plot([0.0, 0.0], [0.0, wp_r[0]], color="#dc2626", lw=3.6, solid_capstyle="butt", zorder=6)

    halo = dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.80)

    # Magnet rings + magnetization arrows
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
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, alpha=0.88, edgecolor="#1e293b", lw=0.9, zorder=5))

        zc = 0.5 * (z0 + z1)
        rc = 0.25 * (ria + rib + roa + rob)
        tilt_deg = float(ring.get("tilt_deg", 0.0))
        tilt_rad = np.radians(tilt_deg)
        sgn = 1.0 if is_pos else -1.0
        w_ax = z1 - z0
        h_rad = 0.5 * ((roa - ria) + (rob - rib))
        half_len = 0.30 * (min(w_ax, h_rad) if abs(tilt_deg) > 1e-3 else w_ax)
        half_len = max(half_len, 1.35)
        dz_a = sgn * np.cos(tilt_rad) * half_len
        dr_a = sgn * np.sin(tilt_rad) * half_len
        if w_ax > 2.2:
            ax.annotate(
                "", xy=(zc + dz_a, rc + dr_a), xytext=(zc - dz_a, rc - dr_a),
                arrowprops=dict(
                    arrowstyle="->", color="white", lw=1.25, mutation_scale=8.5,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )

        # Ring labels with clean non-overlapping positions
        if not is_27d:
            if idx == 0:
                ax.text(zc, max(roa, rob) + 1.2, r"$M_1$", ha="center", va="bottom",
                        fontsize=7.3, fontweight="bold", color="#991b1b", zorder=7, bbox=halo)
            elif idx == 1:
                ax.text(zc - 0.8, max(roa, rob) + 1.2, r"$M_2$", ha="center", va="bottom",
                        fontsize=7.3, fontweight="bold", color="#1e3a8a", zorder=7, bbox=halo)
            elif idx == 2:
                ax.annotate(
                    r"$M_3$", xy=(zc, max(roa, rob)), xytext=(zc - 4.0, max(roa, rob) + 6.4),
                    ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#991b1b",
                    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.75), zorder=8, bbox=halo,
                )
            else:
                ax.text(zc + 0.8, max(roa, rob) + 1.4, "Aux", ha="center", va="bottom",
                        fontsize=7.1, fontweight="bold", color="#9a3412", zorder=7, bbox=halo)
        else:
            if idx == 0:
                ax.text(zc + 0.5, max(roa, rob) + 1.8, r"$M_1$ ($-2^\circ$)", ha="center", va="bottom",
                        fontsize=7.1, fontweight="bold", color="#991b1b", zorder=7, bbox=halo)
            elif idx == 1:
                ax.text(zc, max(roa, rob) + 1.6, r"$M_2$ ($+37^\circ$)", ha="center", va="bottom",
                        fontsize=7.1, fontweight="bold", color="#1e3a8a", zorder=7, bbox=halo)
            elif idx == 2:
                ax.text(zc - 1.5, max(roa, rob) + 1.5, r"$M_3$ ($-29^\circ$)", ha="center", va="bottom",
                        fontsize=7.1, fontweight="bold", color="#991b1b", zorder=7, bbox=halo)
            else:
                ax.annotate(
                    r"Aux ($+58^\circ$)", xy=(z1, 0.5 * (rib + rob)), xytext=(z1 + 5.8, 0.5 * (rib + rob) - 0.8),
                    ha="left", va="center", fontsize=7.0, fontweight="bold", color="#9a3412",
                    arrowprops=dict(arrowstyle="->", color="#9a3412", lw=0.8), zorder=8, bbox=halo,
                )

    # Side-mounted cathode outside housing & beam
    cz0, cz1 = lay.cathode_z_start_m * 1e3, lay.cathode_z_end_m * 1e3
    cr0, cr1 = lay.cathode_r_inner_m * 1e3, lay.cathode_r_outer_m * 1e3
    ax.add_patch(Rectangle(
        (cz0, cr0), cz1 - cz0, cr1 - cr0,
        facecolor="#10b981", alpha=0.92, edgecolor="#064e3b", lw=0.95, zorder=6,
    ))
    ax.annotate(
        "Cathode", xy=(0.5 * (cz0 + cz1), cr1),
        xytext=(cz1 + (2.0 if not is_27d else 4.2), cr1 + (3.2 if not is_27d else 3.0)),
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=0.8), zorder=8, bbox=halo,
    )

    z_ex = lay.z_exit_m * 1e3
    ax.axvline(z_ex, color="#64748b", ls="--", lw=0.95, zorder=3)
    ax.axhline(0.0, color="#0f172a", ls="-.", lw=0.8, zorder=3)

    # Exit label near bottom inside plume
    ax.text(
        z_ex + 1.2, 2.0, f"Exit\n{z_ex:.1f} mm", ha="left", va="bottom",
        fontsize=6.7, fontweight="bold", color="#475569", zorder=7, bbox=halo,
    )

    # Callout for 27D exit-lip bevel standoff
    if is_27d:
        r3_ring = lay.magnet_rings[2]
        z_lip = r3_ring["z_b_m"] * 1e3
        r_lip_in = r3_ring["r_in_b_m"] * 1e3
        ax.annotate(
            r"Exit bevel $\Delta r_{M3,b}=5.3$ mm",
            xy=(z_lip - 0.5, 0.5 * (wp_r[-1] + tw + r_lip_in)),
            xytext=(z_ex + 6.5, 16.5),
            ha="left", va="center", fontsize=6.9, fontweight="bold", color="#0f172a",
            arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.85, connectionstyle="arc3,rad=-0.12"),
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.18", fc="#fffbeb", ec="#f59e0b", lw=0.75, alpha=0.94),
        )
    else:
        ax.text(
            2.2, 2.0, "BN liner\naxial $\\mathbf{M}$", ha="left", va="bottom",
            fontsize=6.7, color="#334155", zorder=7, bbox=halo,
        )

    # Compact performance summary badge in clear upper-left sky of each cross-section
    z_max = (lay.z_exit_m + lay.plume_length_m) * 1e3
    badge_txt = "\n".join(badge_lines)
    if not is_27d:
        ax.text(
            0.03, 0.96, badge_txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=6.85, color="#0f172a", linespacing=1.28,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#94a3b8", lw=0.8, alpha=0.93),
        )
    else:
        ax.text(
            0.02, 0.96, badge_txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=7.0, color="#0c4a6e", linespacing=1.28,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.30", fc="#f0f9ff", ec="#0284c7", lw=0.9, alpha=0.95),
        )

    ax.set_xlim(-1.0, z_max)
    ax.set_ylim(0.0, lay.plume_radius_m * 1e3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9.1, fontweight="bold", pad=5)
    return cf, lay


def _compute_pareto_mask(X: np.ndarray) -> np.ndarray:
    """Fast non-dominated front mask for minimization across all columns of X."""
    n = X.shape[0]
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        idx = np.where(is_nd)[0]
        cand = X[idx]
        dom = np.all(cand >= X[i], axis=1) & np.any(cand > X[i], axis=1)
        is_nd[idx[dom]] = False
    return is_nd


def main() -> int:
    # ------------------------------------------------------------------
    # 1. Load all datasets
    # ------------------------------------------------------------------
    champ17 = json.loads((REPO_ROOT / "out/cft_hempt_10000_w0/results/w00_d6219.json").read_text())
    champ17_p16 = json.loads((REPO_ROOT / "out/cft_hempt_probe16_tier2/results/w00_d6219.json").read_text())
    champ27 = json.loads((REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1/results/w27s_d0196.json").read_text())

    w17_rows = []
    with open(REPO_ROOT / "out/cft_hempt_10000_w0/ledger.csv") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok":
                w17_rows.append(r)

    w27_rows = []
    for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_10000_w0/results/*.json"))):
        d = json.loads(Path(p).read_text())
        if d.get("status") == "ok":
            w27_rows.append(d)

    w2_clean = []
    for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1/results/*.json"))):
        d = json.loads(Path(p).read_text())
        if d.get("status") == "ok" and d["constraints"]["anode_efficiency_pct"] <= 45.0:
            w2_clean.append(d)

    # Extract 17D vs 27D Wave 0 objectives
    T17 = np.array([float(r["obj.thrust_mn"]) for r in w17_rows])
    Isp17 = np.array([float(r["obj.anode_isp_s"]) for r in w17_rows])
    th17 = np.array([float(r["obj.theta_90_deg"]) for r in w17_rows])
    E17 = np.array([float(r["obj.wall_erosion_mm_khr"]) for r in w17_rows])

    T27 = np.array([d["objectives"]["thrust_mn"] for d in w27_rows])
    Isp27 = np.array([d["objectives"]["anode_isp_s"] for d in w27_rows])
    th27 = np.array([d["objectives"]["theta_90_deg"] for d in w27_rows])
    E27 = np.array([d["objectives"]["wall_erosion_mm_khr"] for d in w27_rows])

    # Joint 4D Pareto dominance across all 19,954 Wave 0 designs
    X_joint = np.vstack([
        np.column_stack([-T17, -Isp17, th17, E17]),
        np.column_stack([-T27, -Isp27, th27, E27]),
    ])
    is_27_flag = np.concatenate([
        np.zeros(len(w17_rows), dtype=bool),
        np.ones(len(w27_rows), dtype=bool),
    ])
    nd_mask = _compute_pareto_mask(X_joint)
    n_par_tot = int(nd_mask.sum())
    n_par_27 = int((nd_mask & is_27_flag).sum())
    n_par_17 = int((nd_mask & ~is_27_flag).sum())
    pct_par_27 = 100.0 * n_par_27 / n_par_tot
    pct_par_17 = 100.0 * n_par_17 / n_par_tot

    n17_lt50, n27_lt50 = int((th17 < 50.0).sum()), int((th27 < 50.0).sum())
    n17_lt45, n27_lt45 = int((th17 < 45.0).sum()), int((th27 < 45.0).sum())
    p95_T17, p95_T27 = float(np.percentile(T17, 95)), float(np.percentile(T27, 95))
    p95_gain_pct = (p95_T27 / p95_T17 - 1.0) * 100.0

    # Full 27-parameter Spearman matrix on 27D Wave 0 (N=9,968)
    obj_arrays_27 = {k: np.array([d["objectives"][k] for d in w27_rows]) for k in OBJ_KEYS}

    def _rho_rows(keys: list[str]) -> list[tuple[str, list[float], float]]:
        out = []
        for pk in keys:
            xv = np.array([d["params"][pk] for d in w27_rows])
            rhos = [float(spearmanr(xv, obj_arrays_27[ok])[0]) for ok in OBJ_KEYS]
            out.append((pk, rhos, max(abs(r) for r in rhos)))
        out.sort(key=lambda t: t[2], reverse=True)
        return out

    rows_17d = _rho_rows(list(PARAM_LABELS_17D.keys()))
    rows_27d_new = _rho_rows(list(PARAM_LABELS_27D_NEW.keys()))
    all_hm_rows = rows_17d + rows_27d_new
    hm_mat = np.array([r[1] for r in all_hm_rows], dtype=np.float64)

    # Wave 2 steady-state Spearman tornado for the 10 new 27D magnetic knobs (n=202 clean)
    w2_T = np.array([d["objectives"]["thrust_mn"] for d in w2_clean])
    w2_th = np.array([d["objectives"]["theta_90_deg"] for d in w2_clean])
    w2_ero = np.array([d["objectives"]["wall_erosion_mm_khr"] for d in w2_clean])
    tornado_rows = []
    for pk in PARAM_LABELS_27D_NEW.keys():
        xv = np.array([d["params"][pk] for d in w2_clean])
        rT = float(spearmanr(xv, w2_T)[0])
        rth = float(spearmanr(xv, w2_th)[0])
        rero = float(spearmanr(xv, w2_ero)[0])
        tornado_rows.append((pk, rT, rth, rero, max(abs(rT), abs(rth), abs(rero))))
    tornado_rows.sort(key=lambda t: t[4], reverse=True)

    # Print summary statistics for verification & report
    print(f"17D W0 N={len(w17_rows)}, 27D W0 N={len(w27_rows)}, 27D W2 clean n={len(w2_clean)}")
    print(f"theta_90 floor: 17D={th17.min():.2f} deg -> 27D={th27.min():.2f} deg (med {np.median(th17):.2f} -> {np.median(th27):.2f})")
    print(f"theta_90 <50 deg: {n17_lt50} -> {n27_lt50} ({n27_lt50 / max(n17_lt50, 1):.1f}x); <45 deg: {n17_lt45} -> {n27_lt45}")
    print(f"p95 Thrust: {p95_T17:.4f} -> {p95_T27:.4f} mN (+{p95_gain_pct:.1f}%)")
    print(f"Joint 20k 4D Pareto (N={n_par_tot}): 27D={n_par_27} ({pct_par_27:.1f}%), 17D={n_par_17} ({pct_par_17:.1f}%)")
    print("Top 5 27D W0 knobs overall:")
    for pk, rhos, m in sorted(all_hm_rows, key=lambda t: t[2], reverse=True)[:5]:
        print(f"  {pk:20s}: T={rhos[0]:+.3f}, Isp={rhos[1]:+.3f}, th90={rhos[2]:+.3f}, ero={rhos[3]:+.3f}")
    print(f"Wave 2 steady-state tornado (n={len(w2_clean)} clean):")
    for pk, rT, rth, rero, _ in tornado_rows:
        print(f"  {pk:20s}: T={rT:+.3f}, th90={rth:+.3f}, ero={rero:+.3f}")

    # ------------------------------------------------------------------
    # 2. Build publication figure
    # ------------------------------------------------------------------
    lay17_tmp = resolve_cft_hempt_layout(champ17["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
    lay27_tmp = resolve_cft_hempt_layout(champ27["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
    w17_mm = (lay17_tmp.z_exit_m + lay17_tmp.plume_length_m) * 1e3 + 1.0
    w27_mm = (lay27_tmp.z_exit_m + lay27_tmp.plume_length_m) * 1e3 + 1.0

    fig = plt.figure(figsize=(11.6, 9.6), dpi=220)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.25], hspace=0.24)

    # --- Top row: (a1) & (a2) at strict 1:1 mm-per-mm aspect AND identical mm scale ---
    top_gs = outer[0].subgridspec(1, 3, width_ratios=[w17_mm, w27_mm, 5.2], wspace=0.10)
    ax_a1 = fig.add_subplot(top_gs[0, 0])
    ax_a2 = fig.add_subplot(top_gs[0, 1])
    cax_b = fig.add_subplot(top_gs[0, 2])

    _draw_champion_cross_section(
        ax_a1, champ17["params"],
        title=r"(a1) 17D COTS Champion (\texttt{w00\_d6219}, 1:1 mm)" if False else "(a1) 17D COTS Champion (w00_d6219, 1:1 mm)",
        badge_lines=[
            r"BN ($\varepsilon_r=4.5$), $L=33.3$ mm",
            r"Stepped rings, axial $\mathbf{M}$ ($0^\circ$)",
            f"W0: {champ17['objectives']['theta_90_deg']:.1f}$^\\circ$ | 16 $\\mu$s: {champ17_p16['objectives']['theta_90_deg']:.1f}$^\\circ$, {champ17_p16['objectives']['thrust_mn']:.1f} mN",
        ],
        is_27d=False,
    )
    ax_a1.set_xlabel("Axial coordinate $z$ (mm)")
    ax_a1.set_ylabel("Radial coordinate $r$ (mm)")

    cf_a2, _ = _draw_champion_cross_section(
        ax_a2, champ27["params"],
        title="(a2) 27D Beveled/Halbach Champion (w27s_d0196, 1:1 mm)",
        badge_lines=[
            r"$\mathrm{Al_2O_3}$ ($\varepsilon_r=9.8$), $L=55.6$ mm",
            r"Beveled frustums + Halbach $\mathbf{M}$",
            r"15.1 $\mu$s: $\mathbf{36.5^\circ}$ | $\mathbf{14.15}$ mN | $\mathbf{18.0\%}\ \eta_a$",
        ],
        is_27d=True,
    )
    ax_a2.set_xlabel("Axial coordinate $z$ (mm)")
    ax_a2.set_yticklabels([])

    cbar_b = fig.colorbar(cf_a2, cax=cax_b, ticks=[0, 50, 100, 150, 200, 250, 300, 350])
    cbar_b.set_label(r"$|\mathbf{B}|$ (mT)", fontsize=8.4)
    cbar_b.ax.tick_params(labelsize=7.6)

    # --- Bottom block: Left column = (b) + (d), Right column = (c) tall 27-row heatmap ---
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.47)
    left_gs = bot_gs[0, 0].subgridspec(2, 1, height_ratios=[1.02, 1.14], hspace=0.40)

    ax_b = fig.add_subplot(left_gs[0, 0])
    ax_d = fig.add_subplot(left_gs[1, 0])

    # Small top spacer aligns Panel (c) title baseline directly with Panel (b) title baseline
    right_gs = bot_gs[0, 1].subgridspec(3, 1, height_ratios=[0.65, 28.0, 1.15], hspace=0.14)
    ax_c = fig.add_subplot(right_gs[1, 0])
    cax_c = fig.add_subplot(right_gs[2, 0])

    # ------------------------------------------------------------------
    # Panel (b): 17D vs 27D Plume ECDF + Joint 20k 4D Pareto & p95 Thrust Inset
    # ------------------------------------------------------------------
    s17 = np.sort(th17)
    s27 = np.sort(th27)
    y_grid = np.linspace(0.0, 100.0, 1001)
    q17 = np.percentile(s17, y_grid)
    q27 = np.percentile(s27, y_grid)

    ax_b.axvspan(40.0, 50.0, color="#dcfce7", alpha=0.58, zorder=0)
    ax_b.fill_betweenx(
        y_grid[y_grid <= 95.0],
        q27[y_grid <= 95.0],
        q17[y_grid <= 95.0],
        color="#bae6fd", alpha=0.42, zorder=1,
    )
    ax_b.plot(q17, y_grid, color="#475569", ls="--", lw=2.0, label=f"17D COTS (med {np.median(th17):.1f}$^\\circ$)", zorder=3)
    ax_b.plot(q27, y_grid, color="#0284c7", ls="-", lw=2.3, label=f"27D Halbach (med {np.median(th27):.1f}$^\\circ$)", zorder=4)

    # Floor vertical lines
    ax_b.axvline(th17.min(), color="#475569", ls=":", lw=1.15, zorder=2)
    ax_b.axvline(th27.min(), color="#15803d", ls="-.", lw=1.25, zorder=2)

    # Tail & floor annotations (zero overlap with inset above or compact legend below-right)
    ax_b.annotate(
        f"27D floor\n{th27.min():.1f}$^\\circ$",
        xy=(th27.min(), 1.0), xytext=(41.9, 32.0),
        fontsize=6.7, fontweight="bold", color="#15803d", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#86efac", alpha=0.93),
        zorder=6,
    )
    ax_b.annotate(
        f"17D floor\n{th17.min():.1f}$^\\circ$",
        xy=(th17.min(), 1.0), xytext=(49.4, 15.5),
        fontsize=6.7, fontweight="bold", color="#334155", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cbd5e1", alpha=0.93),
        zorder=6,
    )
    ax_b.text(
        49.2, 41.5,
        f"Collimated ($<50^\\circ$): $2 \\to \\mathbf{{{n27_lt50}}}$ ($\\mathbf{{76.5\\times}}$)\n"
        f"Ultra-narrow ($<45^\\circ$): $0 \\to \\mathbf{{{n27_lt45}}}$",
        fontsize=6.45, color="#14532d", ha="left", va="center", linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.20", fc="#f0fdf4", ec="#4ade80", lw=0.8, alpha=0.95),
        zorder=6,
    )

    ax_b.set_xlim(40.0, 79.0)
    ax_b.set_ylim(-2.0, 103.0)
    ax_b.set_xlabel(r"Wave 0 Plume Divergence $\theta_{90}$ (deg, lower is better)")
    ax_b.set_ylabel("Empirical CDF (%)")
    ax_b.set_title("(b) 17D vs. 27D Plume Shift & Joint 20k Pareto Dominance", fontweight="bold", pad=5)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6, handlelength=1.7, borderpad=0.35)

    # Clean inset card in upper-left of Panel (b) showing Joint 20k 4D Pareto & p95 Thrust
    ax_ins = ax_b.inset_axes([0.032, 0.54, 0.545, 0.43])
    ax_ins.set_facecolor("#f8fafc")
    for sp in ax_ins.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(0.85)
    ax_ins.grid(False)
    ax_ins.set_xlim(0.0, 100.0)
    ax_ins.set_ylim(0.0, 2.55)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])

    # Top bar: Joint 20k 4D Pareto share (aligned with 2.5% left/right margin)
    ax_ins.text(2.5, 2.40, f"Joint 19,954-Design 4D Pareto ($N={n_par_tot}$)", fontsize=6.5, fontweight="bold", color="#0f172a", va="top")
    bar_span = 95.0
    w27_p = bar_span * pct_par_27 / 100.0
    w17_p = bar_span * pct_par_17 / 100.0
    ax_ins.barh(1.78, w27_p, left=2.5, height=0.40, color="#0284c7", edgecolor="white", lw=0.7)
    ax_ins.barh(1.78, w17_p, left=2.5 + w27_p, height=0.40, color="#94a3b8", edgecolor="white", lw=0.7)
    ax_ins.text(2.5 + w27_p * 0.50, 1.78, f"27D: {pct_par_27:.1f}% ({n_par_27})", ha="center", va="center",
                fontsize=6.5, fontweight="bold", color="white")
    ax_ins.text(2.5 + w27_p + w17_p * 0.50, 1.78, f"{n_par_17}", ha="center", va="center",
                fontsize=6.2, fontweight="bold", color="#0f172a")

    # Bottom bars: p95 Thrust comparison
    ax_ins.text(2.5, 1.28, f"95th-Pct Wave 0 Thrust (+{p95_gain_pct:.1f}%)", fontsize=6.5, fontweight="bold", color="#0f172a", va="top")
    scale_T = 73.0 / p95_T27
    ax_ins.barh(0.74, p95_T27 * scale_T, left=2.5, height=0.30, color="#0d9488", edgecolor="#115e59", lw=0.5)
    ax_ins.barh(0.32, p95_T17 * scale_T, left=2.5, height=0.30, color="#94a3b8", edgecolor="#475569", lw=0.5)
    ax_ins.text(4.8, 0.74, "27D", ha="left", va="center", fontsize=6.2, fontweight="bold", color="white")
    ax_ins.text(4.8, 0.32, "17D", ha="left", va="center", fontsize=6.2, fontweight="bold", color="white")
    ax_ins.text(2.5 + p95_T27 * scale_T + 2.0, 0.74, f"{p95_T27:.2f} mN", ha="left", va="center", fontsize=6.35, fontweight="bold", color="#0f766e")
    ax_ins.text(2.5 + p95_T17 * scale_T + 2.0, 0.32, f"{p95_T17:.2f} mN", ha="left", va="center", fontsize=6.25, color="#334155")

    # ------------------------------------------------------------------
    # Panel (c): Full 27-Parameter x 4-Objective Global Sensitivity Heatmap
    # ------------------------------------------------------------------
    im = ax_c.imshow(hm_mat, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    ax_c.grid(False)

    # Cell borders + crisp numeric rho annotations
    n_rows, n_cols = hm_mat.shape
    ax_c.set_xticks(np.arange(n_cols))
    ax_c.set_xticklabels(OBJ_LABELS, fontsize=8.4, fontweight="bold")
    ax_c.xaxis.tick_top()

    y_labels = []
    for idx, (pk, _, _) in enumerate(all_hm_rows):
        if idx < len(rows_17d):
            y_labels.append(PARAM_LABELS_17D[pk])
        else:
            y_labels.append(r"$\star$ " + PARAM_LABELS_27D_NEW[pk])
    ax_c.set_yticks(np.arange(n_rows))
    ax_c.set_yticklabels(y_labels, fontsize=7.45)

    # Style the 10 new 27D tick labels in distinctive deep teal/blue
    for idx, tlbl in enumerate(ax_c.get_yticklabels()):
        if idx >= len(rows_17d):
            tlbl.set_color("#0369a1")
            tlbl.set_fontweight("bold")

    # Subtle gridlines between cells
    ax_c.set_xticks(np.arange(-0.5, n_cols, 1.0), minor=True)
    ax_c.set_yticks(np.arange(-0.5, n_rows, 1.0), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=0.65)
    ax_c.tick_params(which="minor", bottom=False, left=False, top=False)

    # Bold divider separating 17D Base (top 17) and 10 New 27D Beveled/Halbach (bottom 10)
    div_y = len(rows_17d) - 0.5
    ax_c.axhline(div_y, color="#0f172a", lw=2.0, zorder=5)

    # Annotate every cell
    for r in range(n_rows):
        for c in range(n_cols):
            val = hm_mat[r, c]
            txt_col = "white" if abs(val) >= 0.36 else "#0f172a"
            fw = "bold" if abs(val) >= 0.14 else "normal"
            ax_c.text(
                c, r, f"{val:+.2f}", ha="center", va="center",
                fontsize=7.0, fontweight=fw, color=txt_col, zorder=6,
            )

    # Highlight #1 plume-collimation knob across all 27D: (mag_tilt_m3_deg, theta_90_deg)
    idx_m3 = next(i for i, (pk, _, _) in enumerate(all_hm_rows) if pk == "mag_tilt_m3_deg")
    ax_c.add_patch(Rectangle(
        (2 - 0.48, idx_m3 - 0.46), 0.96, 0.92,
        fill=False, edgecolor="#f59e0b", lw=1.8, zorder=7,
    ))

    # Right-side bracket lines + rotated labels for 17D Base vs 10 New 27D
    ax_c.plot([1.022, 1.022], [0.382, 0.992], transform=ax_c.transAxes, color="#64748b", lw=1.1, clip_on=False)
    ax_c.plot([1.022, 1.022], [0.008, 0.358], transform=ax_c.transAxes, color="#0369a1", lw=1.3, clip_on=False)
    ax_c.text(
        1.045, 0.69, "17D Base\nKnobs\n(sorted)", transform=ax_c.transAxes,
        ha="left", va="center", fontsize=6.8, color="#475569", fontweight="bold",
        rotation=90,
    )
    ax_c.text(
        1.045, 0.185, r"$\star$ 10 New 27D" + "\nBevel/Halbach", transform=ax_c.transAxes,
        ha="left", va="center", fontsize=6.8, color="#0369a1", fontweight="bold",
        rotation=90,
    )

    ax_c.set_title(
        f"(c) Full 27D Global Sensitivity ($N={len(w27_rows):,}$)",
        fontweight="bold", pad=26,
    )

    cb_c = fig.colorbar(im, cax=cax_c, orientation="horizontal", ticks=[-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
    cb_c.set_label(r"Spearman $\rho$ (gold box: #1 plume knob $\theta_{M3} = -0.28$)", fontsize=7.5)
    cb_c.ax.tick_params(labelsize=7.3)

    # ------------------------------------------------------------------
    # Panel (d): Steady-State (8-16 us, Wave 2 clean) Tornado for 10 New 27D Knobs
    # ------------------------------------------------------------------
    y_pos = np.arange(len(tornado_rows))
    bar_h = 0.24

    # Subtle alternating row bands
    for yi in y_pos:
        if yi % 2 == 1:
            ax_d.axhspan(yi - 0.44, yi + 0.44, color="#f1f5f9", alpha=0.85, zorder=0)

    rT_arr = np.array([t[1] for t in tornado_rows])
    rth_arr = np.array([t[2] for t in tornado_rows])
    rero_arr = np.array([t[3] for t in tornado_rows])

    ax_d.barh(y_pos - bar_h, rT_arr, height=bar_h, color="#0284c7", edgecolor="#0c4a6e", lw=0.45, label=r"Thrust $T$", zorder=3)
    ax_d.barh(y_pos, rth_arr, height=bar_h, color="#f97316", edgecolor="#9a3412", lw=0.45, label=r"Plume $\theta_{90}$", zorder=3)
    ax_d.barh(y_pos + bar_h, rero_arr, height=bar_h, color="#dc2626", edgecolor="#7f1d1d", lw=0.45, label=r"Wall erosion $\dot{h}_{\mathrm{peak}}$", zorder=3)

    ax_d.axvline(0.0, color="#0f172a", lw=0.95, zorder=4)

    # Value labels on salient bars (|rho| >= 0.12)
    for yi, (pk, rT, rth, rero, _) in enumerate(tornado_rows):
        for offset, val, col in [
            (-bar_h, rT, "#0369a1"),
            (0.0, rth, "#c2410c"),
            (bar_h, rero, "#b91c1c"),
        ]:
            if abs(val) >= 0.12:
                ha = "left" if val > 0 else "right"
                dx = 0.008 if val > 0 else -0.008
                ax_d.text(
                    val + dx, yi + offset + (0.04 if (pk == "mag_tilt_m3_deg" and offset == 0.0) else 0.0),
                    f"{val:+.2f}",
                    ha=ha, va="center", fontsize=6.15, fontweight="bold", color=col, zorder=5,
                )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([PARAM_LABELS_27D_NEW[t[0]] for t in tornado_rows], fontsize=7.6)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.315, 0.305)
    ax_d.set_xlabel(rf"Steady-State Spearman $\rho$ (8–16 $\mu$s, Wave 2 clean, $n={len(w2_clean)}$)")
    ax_d.set_title("(d) Steady-State Tornado: 10 New 27D Bevel/Halbach Knobs", fontweight="bold", pad=5)
    ax_d.grid(True, axis="x", alpha=0.25, ls="--")
    ax_d.grid(False, axis="y")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9, ncol=1)

    # Subtle takeaway callout in lower-left open space
    ax_d.text(
        -0.302, 8.65,
        "Exit $M_3$ bevel & tilt dominate\nsteady life & thrust; upstream\n$M_1$ tilt / inner gap secondary",
        ha="left", va="center", fontsize=6.6, color="#334155", linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec="#fcd34d", lw=0.75, alpha=0.94),
        zorder=6,
    )

    # Final pixel-exact alignment of top-row colorbar cax_b with ax_a2 height
    fig.canvas.draw()
    pos_a1 = ax_a1.get_position()
    pos_a2 = ax_a2.get_position()
    # Keep ax_a1 and ax_a2 aligned to exact same vertical center/height, sync colorbar to ax_a2
    cax_b.set_position([pos_a2.x1 + 0.012, pos_a2.y0, 0.013, pos_a2.height])

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
