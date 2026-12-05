#!/usr/bin/env python3
"""Generate Figure 8a and Figure 8b:
  - fig8a_17d_vs_27d_architecture.pdf : 17D COTS vs. 27D Beveled/Halbach Geometry,
    Plume Divergence ECDF, and Joint 20k Pareto Dominance & Metric Shifts.
  - fig8b_27d_global_sensitivity.pdf  : Full 27-Parameter Wave 0 Global Sensitivity
    Matrix and Steady-State (8-16 us) Wave 2 Tornado for the 10 New 27D Knobs.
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
from matplotlib.patches import Polygon, Rectangle
from scipy.stats import spearmanr

from cft_revival.pic2d.models import ChannelGeometry, Grid2D
from problems.cft_hempt import (
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_FIG8A_PDF = REPO_ROOT / "MDO/paper/figures/fig8a_17d_vs_27d_architecture.pdf"
OUT_FIG8A_PNG = Path("/tmp/fig8a_preview.png")
OUT_FIG8B_PDF = REPO_ROOT / "MDO/paper/figures/fig8b_27d_global_sensitivity.pdf"
OUT_FIG8B_PNG = Path("/tmp/fig8b_preview.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.0,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "axes.spines.top": True,
    "axes.spines.right": True,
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
    ax.contour(Z, R, psi_pos, levels=lvls, colors="#0369a1", linewidths=0.72, alpha=0.80)

    # Ceramic liner polygon
    wp_z = [z * 1e3 for z, _ in lay.wall_profile_rz_m]
    wp_r = [r * 1e3 for _, r in lay.wall_profile_rz_m]
    tw = float(params["wall_thickness_mm"])
    poly_pts = list(zip(wp_z, wp_r)) + [(z, r + tw) for z, r in reversed(list(zip(wp_z, wp_r)))]
    ceramic_col = "#e2e8f0" if float(params["wall_eps_r"]) < 6.0 else "#fef08a"
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor=ceramic_col, edgecolor="#334155", lw=1.1, zorder=4))
    ax.plot(wp_z, wp_r, color="#0f172a", lw=1.9, zorder=5)

    # Anode at z=0
    ax.plot([0.0, 0.0], [0.0, wp_r[0]], color="#dc2626", lw=3.8, solid_capstyle="butt", zorder=6)

    halo = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84)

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
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, alpha=0.88, edgecolor="#1e293b", lw=0.95, zorder=5))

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
                    arrowstyle="->", color="white", lw=1.3, mutation_scale=8.5,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )

        # Clean, spacious ring labels
        if not is_27d:
            if idx == 0:
                ax.text(zc, max(roa, rob) + 1.5, r"$M_1$", ha="center", va="bottom",
                        fontsize=7.6, fontweight="bold", color="#991b1b", zorder=7, bbox=halo)
            elif idx == 1:
                ax.text(zc - 0.6, max(roa, rob) + 1.5, r"$M_2$", ha="center", va="bottom",
                        fontsize=7.6, fontweight="bold", color="#1e3a8a", zorder=7, bbox=halo)
            elif idx == 2:
                ax.annotate(
                    r"$M_3$", xy=(zc, max(roa, rob)), xytext=(zc - 3.6, max(roa, rob) + 7.2),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991b1b",
                    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.8), zorder=8, bbox=halo,
                )
            else:
                ax.text(zc + 1.0, max(roa, rob) + 1.7, "Aux", ha="center", va="bottom",
                        fontsize=7.4, fontweight="bold", color="#9a3412", zorder=7, bbox=halo)
        else:
            if idx == 0:
                ax.text(zc + 0.5, max(roa, rob) + 1.8, r"$M_1$ ($-2^\circ$)", ha="center", va="bottom",
                        fontsize=7.6, fontweight="bold", color="#991b1b", zorder=7, bbox=halo)
            elif idx == 1:
                ax.text(zc, max(roa, rob) + 1.7, r"$M_2$ ($+37^\circ$)", ha="center", va="bottom",
                        fontsize=7.6, fontweight="bold", color="#1e3a8a", zorder=7, bbox=halo)
            elif idx == 2:
                ax.text(zc - 1.2, max(roa, rob) + 1.8, r"$M_3$ ($-29^\circ$)", ha="center", va="bottom",
                        fontsize=7.6, fontweight="bold", color="#991b1b", zorder=7, bbox=halo)
            else:
                ax.annotate(
                    r"Aux ($+58^\circ$)", xy=(z1, 0.5 * (rib + rob)), xytext=(z1 + 7.0, 0.5 * (rib + rob) - 0.5),
                    ha="left", va="center", fontsize=7.5, fontweight="bold", color="#9a3412",
                    arrowprops=dict(arrowstyle="->", color="#9a3412", lw=0.85), zorder=8, bbox=halo,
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
        xytext=(cz1 + (2.5 if not is_27d else 4.8), cr1 + (3.8 if not is_27d else 3.5)),
        ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=0.85), zorder=8, bbox=halo,
    )

    z_ex = lay.z_exit_m * 1e3
    ax.axvline(z_ex, color="#64748b", ls="--", lw=1.0, zorder=3)
    ax.axhline(0.0, color="#0f172a", ls="-.", lw=0.8, zorder=3)

    # Exit label near bottom inside plume
    ax.text(
        z_ex + 1.6, 2.2, f"Exit\n{z_ex:.1f} mm", ha="left", va="bottom",
        fontsize=7.2, fontweight="bold", color="#475569", zorder=7, bbox=halo,
    )

    # Callout for 27D exit-lip bevel standoff vs 17D liner note
    if is_27d:
        r3_ring = lay.magnet_rings[2]
        z_lip = r3_ring["z_b_m"] * 1e3
        r_lip_in = r3_ring["r_in_b_m"] * 1e3
        ax.annotate(
            r"Exit bevel $\Delta r_{M3,b}=5.3$ mm",
            xy=(z_lip - 0.5, 0.5 * (wp_r[-1] + tw + r_lip_in)),
            xytext=(z_ex + 8.5, 16.5),
            ha="left", va="center", fontsize=7.5, fontweight="bold", color="#0f172a",
            arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9, connectionstyle="arc3,rad=-0.12"),
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec="#f59e0b", lw=0.8, alpha=0.95),
        )
    else:
        ax.text(
            2.2, 2.2, "BN liner\naxial $\\mathbf{M}$", ha="left", va="bottom",
            fontsize=7.2, color="#334155", zorder=7, bbox=halo,
        )

    # Clean performance summary badge in clear upper-left sky
    z_max = (lay.z_exit_m + lay.plume_length_m) * 1e3
    badge_txt = "\n".join(badge_lines)
    if not is_27d:
        ax.text(
            0.03, 0.96, badge_txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=7.2, color="#0f172a", linespacing=1.30,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#94a3b8", lw=0.85, alpha=0.94),
        )
    else:
        ax.text(
            0.02, 0.96, badge_txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, color="#0c4a6e", linespacing=1.30,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.32", fc="#f0f9ff", ec="#0284c7", lw=0.95, alpha=0.95),
        )

    ax.set_xlim(-1.0, z_max)
    ax.set_ylim(0.0, lay.plume_radius_m * 1e3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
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


def _load_all_data() -> dict:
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

    # Wave 2 steady-state: automatically merge any "status": "ok" rescued JSONs
    # from out/cft_hempt_27d_w2_rescue_dt35/results/*.json on top of tier1 results.
    w2_by_id: dict[str, dict] = {}
    for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1/results/*.json"))):
        d = json.loads(Path(p).read_text())
        key = str(d.get("design_id") or Path(p).stem)
        w2_by_id[key] = d

    n_rescued_merged = 0
    for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_w2_rescue_dt35/results/*.json"))):
        d = json.loads(Path(p).read_text())
        if d.get("status") == "ok":
            key = str(d.get("design_id") or Path(p).stem)
            w2_by_id[key] = d
            n_rescued_merged += 1

    def _is_w2_clean(d: dict) -> bool:
        if d.get("status") != "ok":
            return False
        if float(d.get("constraints", {}).get("anode_efficiency_pct", 0.0)) > 45.0:
            return False
        va = float(d["params"]["v_anode_v"])
        tr = d.get("diagnostics", {}).get("trajectory") or []
        pmax = max((float(x.get("phi_max_v", 0.0)) for x in tr), default=0.0)
        pmin = min((float(x.get("phi_min_v", 0.0)) for x in tr), default=0.0)
        return (pmax <= max(1800.0, 2.5 * va)) and (pmin >= -400.0)

    w2_clean = [d for d in w2_by_id.values() if _is_w2_clean(d)]

    # Extract 17D vs 27D Wave 0 objectives & wall permittivity
    T17 = np.array([float(r["obj.thrust_mn"]) for r in w17_rows])
    Isp17 = np.array([float(r["obj.anode_isp_s"]) for r in w17_rows])
    th17 = np.array([float(r["obj.theta_90_deg"]) for r in w17_rows])
    E17 = np.array([float(r["obj.wall_erosion_mm_khr"]) for r in w17_rows])
    eps17 = np.array([float(r["param.wall_eps_r"]) for r in w17_rows])

    T27 = np.array([d["objectives"]["thrust_mn"] for d in w27_rows])
    Isp27 = np.array([d["objectives"]["anode_isp_s"] for d in w27_rows])
    th27 = np.array([d["objectives"]["theta_90_deg"] for d in w27_rows])
    E27 = np.array([d["objectives"]["wall_erosion_mm_khr"] for d in w27_rows])
    eps27 = np.array([d["params"]["wall_eps_r"] for d in w27_rows])

    # Joint 4D Pareto dominance across all Wave 0 designs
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

    # Ceramic erosion reduction ratio: median BN erosion / median Al2O3 erosion
    ero_ratio_17 = float(np.median(E17[eps17 < 6.0]) / np.median(E17[eps17 > 6.0]))
    ero_ratio_27 = float(np.median(E27[eps27 < 6.0]) / np.median(E27[eps27 > 6.0]))

    # Full 27-parameter Spearman matrix on 27D Wave 0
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

    # Wave 2 steady-state Spearman tornado for the 10 new 27D magnetic knobs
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

    return {
        "champ17": champ17,
        "champ17_p16": champ17_p16,
        "champ27": champ27,
        "w17_rows": w17_rows,
        "w27_rows": w27_rows,
        "w2_clean": w2_clean,
        "n_rescued_merged": n_rescued_merged,
        "T17": T17,
        "T27": T27,
        "th17": th17,
        "th27": th27,
        "n_par_tot": n_par_tot,
        "n_par_27": n_par_27,
        "n_par_17": n_par_17,
        "pct_par_27": 100.0 * n_par_27 / n_par_tot,
        "pct_par_17": 100.0 * n_par_17 / n_par_tot,
        "n17_lt50": int((th17 < 50.0).sum()),
        "n27_lt50": int((th27 < 50.0).sum()),
        "n17_lt45": int((th17 < 45.0).sum()),
        "n27_lt45": int((th27 < 45.0).sum()),
        "p95_T17": float(np.percentile(T17, 95)),
        "p95_T27": float(np.percentile(T27, 95)),
        "max_T17": float(T17.max()),
        "max_T27": float(T27.max()),
        "ero_ratio_17": ero_ratio_17,
        "ero_ratio_27": ero_ratio_27,
        "rows_17d": rows_17d,
        "rows_27d_new": rows_27d_new,
        "tornado_rows": tornado_rows,
    }


def _generate_fig8a(data: dict) -> None:
    champ17 = data["champ17"]
    champ17_p16 = data["champ17_p16"]
    champ27 = data["champ27"]
    th17 = data["th17"]
    th27 = data["th27"]

    lay17_tmp = resolve_cft_hempt_layout(champ17["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
    lay27_tmp = resolve_cft_hempt_layout(champ27["params"], radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
    w17_mm = (lay17_tmp.z_exit_m + lay17_tmp.plume_length_m) * 1e3 + 1.0
    w27_mm = (lay27_tmp.z_exit_m + lay27_tmp.plume_length_m) * 1e3 + 1.0

    fig = plt.figure(figsize=(10.6, 6.8), dpi=220)
    outer = fig.add_gridspec(
        2, 1, height_ratios=[1.02, 1.12], hspace=0.33,
        left=0.065, right=0.925, top=0.945, bottom=0.085,
    )

    # ------------------------------------------------------------------
    # Top row: (a1) & (a2) strict 1:1 mm-per-mm aspect AND identical mm/in scale
    # ------------------------------------------------------------------
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[w17_mm, w27_mm], wspace=0.065)
    ax_a1 = fig.add_subplot(top_gs[0, 0])
    ax_a2 = fig.add_subplot(top_gs[0, 1])

    _draw_champion_cross_section(
        ax_a1, champ17["params"],
        title="(a1) 17D COTS (w00_d6219, 1:1 mm)",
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
        title="(a2) 27D Beveled/Halbach (w27s_d0196, 1:1 mm)",
        badge_lines=[
            r"$\mathrm{Al_2O_3}$ ($\varepsilon_r=9.8$), $L=55.6$ mm",
            r"Beveled frustums + Halbach $\mathbf{M}$",
            r"15.1 $\mu$s: $\mathbf{36.5^\circ}$ | $\mathbf{14.15}$ mN | $\mathbf{18.0\%}\ \eta_a$",
        ],
        is_27d=True,
    )
    ax_a2.set_xlabel("Axial coordinate $z$ (mm)")
    ax_a2.set_yticklabels([])

    # Synchronize exact mm/inch scale across (a1) and (a2) and attach exact-height colorbar
    fig.canvas.draw()
    pos_a1 = ax_a1.get_position()
    pos_a2 = ax_a2.get_position()
    # Compute exact common scale (inches per mm) that fits both boxes cleanly
    fig_w_in, fig_h_in = fig.get_size_inches()
    r_max_mm = lay17_tmp.plume_radius_m * 1e3
    avail_w_in = (pos_a2.x1 - pos_a1.x0) * fig_w_in
    gap_in = 0.24
    scale_by_w = (avail_w_in - gap_in) / (w17_mm + w27_mm)
    scale_by_h = min(pos_a1.height, pos_a2.height) * fig_h_in / r_max_mm
    in_per_mm = min(scale_by_w, scale_by_h)

    h_frac = (r_max_mm * in_per_mm) / fig_h_in
    w17_frac = (w17_mm * in_per_mm) / fig_w_in
    w27_frac = (w27_mm * in_per_mm) / fig_w_in
    gap_frac = gap_in / fig_w_in
    total_w_frac = w17_frac + gap_frac + w27_frac
    x_start = pos_a1.x0 + 0.5 * ((pos_a2.x1 - pos_a1.x0) - total_w_frac)
    y_bot = pos_a1.y0 + 0.5 * (pos_a1.height - h_frac)

    ax_a1.set_position([x_start, y_bot, w17_frac, h_frac])
    ax_a2.set_position([x_start + w17_frac + gap_frac, y_bot, w27_frac, h_frac])

    cax_b = fig.add_axes([x_start + total_w_frac + 0.012, y_bot, 0.014, h_frac])
    cbar_b = fig.colorbar(cf_a2, cax=cax_b, ticks=[0, 50, 100, 150, 200, 250, 300, 350])
    cbar_b.set_label(r"$|\mathbf{B}|$ (mT)", fontsize=8.8)
    cbar_b.ax.tick_params(labelsize=8.0)

    # ------------------------------------------------------------------
    # Bottom row: Two spacious side-by-side panels (b) & (c)
    # ------------------------------------------------------------------
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.36)

    # Panel (b): 17D vs. 27D Plume Divergence ECDF (NO crammed inset)
    ax_b = fig.add_subplot(bot_gs[0, 0])
    s17 = np.sort(th17)
    s27 = np.sort(th27)
    y_grid = np.linspace(0.0, 100.0, 1001)
    q17 = np.percentile(s17, y_grid)
    q27 = np.percentile(s27, y_grid)

    ax_b.axvspan(39.5, 50.0, color="#dcfce7", alpha=0.58, zorder=0)
    ax_b.fill_betweenx(
        y_grid[y_grid <= 96.0],
        q27[y_grid <= 96.0],
        q17[y_grid <= 96.0],
        color="#bae6fd", alpha=0.42, zorder=1,
    )
    ax_b.plot(
        q17, y_grid, color="#475569", ls="--", lw=2.2,
        label=f"17D COTS ($N={len(th17):,}$, med {np.median(th17):.1f}$^\\circ$)", zorder=3,
    )
    ax_b.plot(
        q27, y_grid, color="#0284c7", ls="-", lw=2.5,
        label=f"27D Halbach ($N={len(th27):,}$, med {np.median(th27):.1f}$^\\circ$)", zorder=4,
    )

    ax_b.axvline(th17.min(), color="#475569", ls=":", lw=1.25, zorder=2)
    ax_b.axvline(th27.min(), color="#15803d", ls="-.", lw=1.35, zorder=2)

    # Spacious, non-overlapping annotations inside Panel (b)
    ax_b.text(
        42.3, 96.2, "Collimated band\n($\\theta_{90} < 50^\\circ$)",
        fontsize=7.5, fontweight="bold", color="#166534", ha="left", va="top",
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.18", fc="#dcfce7", ec="none", alpha=0.88),
        zorder=5,
    )

    ax_b.annotate(
        f"27D floor: {th27.min():.1f}$^\\circ$\n($48.1^\\circ \\to 41.5^\\circ$)",
        xy=(th27.min(), 1.5), xytext=(42.6, 40.5),
        fontsize=7.6, fontweight="bold", color="#15803d", ha="left", va="center",
        linespacing=1.28,
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=0.95, connectionstyle="arc3,rad=0.10"),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#86efac", lw=0.85, alpha=0.96),
        zorder=6,
    )
    ax_b.annotate(
        f"17D floor\n{th17.min():.1f}$^\\circ$",
        xy=(th17.min(), 1.5), xytext=(50.8, 17.5),
        fontsize=7.5, fontweight="bold", color="#334155", ha="left", va="center",
        linespacing=1.25,
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", lw=0.85, alpha=0.96),
        zorder=6,
    )

    mult_50 = data["n27_lt50"] / max(data["n17_lt50"], 1)
    ax_b.text(
        42.6, 69.5,
        f"Collimated ($<50^\\circ$): ${data['n17_lt50']} \\to \\mathbf{{{data['n27_lt50']}}}$ ($\\mathbf{{{mult_50:.1f}\\times}}$)\n"
        f"Ultra-narrow ($<45^\\circ$): ${data['n17_lt45']} \\to \\mathbf{{{data['n27_lt45']}}}$",
        fontsize=7.6, color="#14532d", ha="left", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.30", fc="#f0fdf4", ec="#4ade80", lw=0.9, alpha=0.96),
        zorder=6,
    )

    ax_b.set_xlim(39.5, 79.5)
    ax_b.set_ylim(-2.5, 103.5)
    ax_b.set_xlabel(r"Wave 0 Plume Divergence $\theta_{90}$ (deg, lower is better)")
    ax_b.set_ylabel("Empirical CDF (%)")
    ax_b.set_title("(b) 17D vs. 27D Plume Divergence ECDF", fontweight="bold", pad=8)
    ax_b.legend(
        loc="lower right", frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=7.4, handlelength=1.8, borderpad=0.38,
    )

    # ------------------------------------------------------------------
    # Panel (c): Dedicated Joint 20k Pareto Dominance & Thrust/Erosion Shift
    # Split cleanly into top stacked bar (Pareto share) + bottom relative-lift grouped bars
    # ------------------------------------------------------------------
    c_gs = bot_gs[0, 1].subgridspec(2, 1, height_ratios=[0.35, 0.95], hspace=0.58)
    ax_c_top = fig.add_subplot(c_gs[0, 0])
    ax_c_bot = fig.add_subplot(c_gs[1, 0])

    # Top sub-axis: Joint 19,954-design 4D Pareto stacked horizontal bar
    n_tot_designs = len(th17) + len(th27)
    pct27 = data["pct_par_27"]
    pct17 = data["pct_par_17"]
    n_par_tot = data["n_par_tot"]
    n_par_27 = data["n_par_27"]
    n_par_17 = data["n_par_17"]

    ax_c_top.grid(False)
    ax_c_top.barh(0, pct27, left=0.0, height=0.62, color="#0284c7", edgecolor="white", lw=1.2)
    ax_c_top.barh(0, pct17, left=pct27, height=0.62, color="#94a3b8", edgecolor="white", lw=1.2)
    ax_c_top.text(
        pct27 * 0.50, 0.0,
        f"27D Beveled/Halbach: {pct27:.1f}% ({n_par_27} / {n_par_tot})",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="white",
    )
    ax_c_top.text(
        pct27 + pct17 * 0.50, 0.0,
        f"{pct17:.1f}%\n({n_par_17})",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#0f172a", linespacing=1.05,
    )
    ax_c_top.set_xlim(0.0, 100.0)
    ax_c_top.set_ylim(-0.52, 0.72)
    ax_c_top.set_yticks([])
    ax_c_top.set_xticks([0, 25, 50, 75, 100])
    ax_c_top.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.6)
    ax_c_top.spines["top"].set_visible(False)
    ax_c_top.spines["right"].set_visible(False)
    ax_c_top.spines["left"].set_visible(False)
    ax_c_top.set_title(
        f"(c) Joint {n_tot_designs:,}-Design 4D Pareto ($N={n_par_tot}$) & Shifts",
        fontweight="bold", pad=8,
    )
    ax_c_top.text(
        0.0, 0.48, "Share of non-dominated front (27D vs. 17D):",
        fontsize=7.6, color="#334155", ha="left", va="bottom",
    )

    # Bottom sub-axis: Grouped horizontal comparison normalized to 17D = 1.00x
    p95_T17, p95_T27 = data["p95_T17"], data["p95_T27"]
    max_T17, max_T27 = data["max_T17"], data["max_T27"]
    er17, er27 = data["ero_ratio_17"], data["ero_ratio_27"]

    metrics = [
        {
            "label": "95th-pct $T_{95}$\n(Wave 0)",
            "v17": p95_T17,
            "v27": p95_T27,
            "txt17": f"{p95_T17:.2f} mN",
            "txt27": f"{p95_T27:.2f} mN",
            "delta": f"+{(p95_T27 / p95_T17 - 1.0) * 100.0:.1f}%",
        },
        {
            "label": "Peak $T_{\\max}$\n(Wave 0)",
            "v17": max_T17,
            "v27": max_T27,
            "txt17": f"{max_T17:.2f} mN",
            "txt27": f"{max_T27:.2f} mN",
            "delta": f"+{(max_T27 / max_T17 - 1.0) * 100.0:.1f}%",
        },
        {
            "label": r"BN / Al$_2$O$_3$" + "\nErosion Ratio",
            "v17": er17,
            "v27": er27,
            "txt17": f"{er17:.1f}$\\times$",
            "txt27": f"{er27:.1f}$\\times$",
            "delta": f"+{(er27 / er17 - 1.0) * 100.0:.1f}%",
        },
    ]

    y_idx = np.arange(len(metrics))
    bh = 0.31
    rel_17 = np.ones(len(metrics))
    rel_27 = np.array([m["v27"] / m["v17"] for m in metrics])

    ax_c_bot.axvline(1.0, color="#64748b", ls=":", lw=1.1, zorder=1)
    ax_c_bot.barh(
        y_idx + 0.5 * bh + 0.02, rel_17, height=bh,
        color="#94a3b8", edgecolor="#475569", lw=0.65, label="17D COTS", zorder=3,
    )
    ax_c_bot.barh(
        y_idx - 0.5 * bh - 0.02, rel_27, height=bh,
        color="#0d9488", edgecolor="#115e59", lw=0.65, label="27D Beveled/Halbach", zorder=3,
    )

    for yi, m, r27 in zip(y_idx, metrics, rel_27):
        ax_c_bot.text(
            1.025, yi + 0.5 * bh + 0.02, m["txt17"],
            ha="left", va="center", fontsize=7.8, color="#334155", fontweight="bold", zorder=5,
        )
        ax_c_bot.text(
            r27 + 0.025, yi - 0.5 * bh - 0.02, f"{m['txt27']}  ({m['delta']})",
            ha="left", va="center", fontsize=8.0, color="#0f766e", fontweight="bold", zorder=5,
        )

    ax_c_bot.set_yticks(y_idx)
    ax_c_bot.set_yticklabels([m["label"] for m in metrics], fontsize=8.0, fontweight="bold")
    ax_c_bot.invert_yaxis()
    ax_c_bot.set_xlim(0.0, 1.92)
    ax_c_bot.set_xticks([0.0, 0.5, 1.0, 1.25, 1.5])
    ax_c_bot.set_xticklabels(["0", "0.5$\\times$", "1.0$\\times$\n(17D)", "1.25$\\times$", "1.5$\\times$"], fontsize=7.8)
    ax_c_bot.set_xlabel("Relative to 17D COTS Baseline (exact physical values labeled)", fontsize=8.4)
    ax_c_bot.grid(True, axis="x", alpha=0.25, ls="--")
    ax_c_bot.grid(False, axis="y")
    ax_c_bot.spines["top"].set_visible(False)
    ax_c_bot.spines["right"].set_visible(False)
    # Place clean 2-column horizontal legend above bars (zero bar/text overlap)
    ax_c_bot.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.02),
        frameon=False, fontsize=7.8, ncol=2, columnspacing=1.4, handletextpad=0.5,
    )

    # Verify identical mm/in scale across (a1) and (a2)
    fig.canvas.draw()
    p1 = ax_a1.get_position()
    p2 = ax_a2.get_position()
    s1_x = (p1.width * fig_w_in) / w17_mm
    s2_x = (p2.width * fig_w_in) / w27_mm
    s1_y = (p1.height * fig_h_in) / r_max_mm
    s2_y = (p2.height * fig_h_in) / r_max_mm
    print(f"Fig 8a scale check (in/mm): a1=({s1_x:.5f}, {s1_y:.5f}), a2=({s2_x:.5f}, {s2_y:.5f})")

    OUT_FIG8A_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG8A_PDF, bbox_inches="tight")
    fig.savefig(OUT_FIG8A_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_FIG8A_PDF} and {OUT_FIG8A_PNG}")


def _generate_fig8b(data: dict) -> None:
    rows_17d = data["rows_17d"]
    rows_27d_new = data["rows_27d_new"]
    all_hm_rows = rows_17d + rows_27d_new
    hm_mat = np.array([r[1] for r in all_hm_rows], dtype=np.float64)
    tornado_rows = data["tornado_rows"]
    n_w27 = len(data["w27_rows"])
    n_w2_clean = len(data["w2_clean"])

    fig = plt.figure(figsize=(11.0, 7.2), dpi=220)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.22, 1.0], wspace=0.48,
        left=0.145, right=0.975, top=0.905, bottom=0.105,
    )

    # Left: (a) Full 27-Parameter Global Sensitivity Matrix + horizontal colorbar beneath
    left_gs = gs[0, 0].subgridspec(2, 1, height_ratios=[27.0, 1.05], hspace=0.055)
    ax_a = fig.add_subplot(left_gs[0, 0])
    cax_a = fig.add_subplot(left_gs[1, 0])

    # Right: (b) Full-height Steady-State Tornado
    ax_b = fig.add_subplot(gs[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Full 27-Parameter x 4-Objective Global Sensitivity Matrix
    # ------------------------------------------------------------------
    im = ax_a.imshow(hm_mat, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    ax_a.grid(False)

    n_rows, n_cols = hm_mat.shape
    ax_a.set_xticks(np.arange(n_cols))
    ax_a.set_xticklabels(OBJ_LABELS, fontsize=9.4, fontweight="bold")
    ax_a.xaxis.tick_top()

    y_labels = []
    for idx, (pk, _, _) in enumerate(all_hm_rows):
        if idx < len(rows_17d):
            y_labels.append(PARAM_LABELS_17D[pk])
        else:
            y_labels.append(r"$\star$ " + PARAM_LABELS_27D_NEW[pk])
    ax_a.set_yticks(np.arange(n_rows))
    ax_a.set_yticklabels(y_labels, fontsize=8.6)

    for idx, tlbl in enumerate(ax_a.get_yticklabels()):
        if idx >= len(rows_17d):
            tlbl.set_color("#0369a1")
            tlbl.set_fontweight("bold")

    # Crisp white cell separators
    ax_a.set_xticks(np.arange(-0.5, n_cols, 1.0), minor=True)
    ax_a.set_yticks(np.arange(-0.5, n_rows, 1.0), minor=True)
    ax_a.grid(which="minor", color="white", linestyle="-", linewidth=0.85)
    ax_a.tick_params(which="minor", bottom=False, left=False, top=False)

    # Bold divider between 17D Base (top 17) and 10 New 27D Bevel/Halbach (bottom 10)
    div_y = len(rows_17d) - 0.5
    ax_a.axhline(div_y, color="#0f172a", lw=2.3, zorder=5)

    for r in range(n_rows):
        for c in range(n_cols):
            val = hm_mat[r, c]
            txt_col = "white" if abs(val) >= 0.36 else "#0f172a"
            fw = "bold" if abs(val) >= 0.14 else "normal"
            ax_a.text(
                c, r, f"{val:+.2f}", ha="center", va="center",
                fontsize=8.2, fontweight=fw, color=txt_col, zorder=6,
            )

    # Gold highlight box around #1 plume knob: (mag_tilt_m3_deg, theta_90_deg)
    idx_m3 = next(i for i, (pk, _, _) in enumerate(all_hm_rows) if pk == "mag_tilt_m3_deg")
    rho_m3_th = hm_mat[idx_m3, 2]
    ax_a.add_patch(Rectangle(
        (2 - 0.475, idx_m3 - 0.455), 0.95, 0.91,
        fill=False, edgecolor="#f59e0b", lw=2.2, zorder=7,
    ))

    # Right-side bracket lines + rotated group labels
    top_frac = len(rows_27d_new) / n_rows  # bottom 10 rows occupy [0, top_frac] in Axes coords
    ax_a.plot([1.022, 1.022], [top_frac + 0.012, 0.992], transform=ax_a.transAxes, color="#64748b", lw=1.4, clip_on=False)
    ax_a.plot([1.022, 1.022], [0.008, top_frac - 0.012], transform=ax_a.transAxes, color="#0369a1", lw=1.6, clip_on=False)
    # Small horizontal bracket ticks
    for y_tk, col in [(0.992, "#64748b"), (top_frac + 0.012, "#64748b"), (top_frac - 0.012, "#0369a1"), (0.008, "#0369a1")]:
        ax_a.plot([1.010, 1.022], [y_tk, y_tk], transform=ax_a.transAxes, color=col, lw=1.3, clip_on=False)

    ax_a.text(
        1.048, 0.5 * (top_frac + 1.0), "17D Base Knobs\n(sorted by max $|\\rho|$)",
        transform=ax_a.transAxes, ha="left", va="center",
        fontsize=8.0, color="#475569", fontweight="bold", rotation=90,
    )
    ax_a.text(
        1.048, 0.5 * top_frac, r"$\star$ 10 New 27D" + "\nBevel / Halbach",
        transform=ax_a.transAxes, ha="left", va="center",
        fontsize=8.0, color="#0369a1", fontweight="bold", rotation=90,
    )

    ax_a.set_title(
        f"(a) Full 27-Parameter Global Sensitivity Matrix ($N = {n_w27:,}$)",
        fontsize=10.2, fontweight="bold", pad=28,
    )

    cb_a = fig.colorbar(
        im, cax=cax_a, orientation="horizontal",
        ticks=[-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75],
    )
    cb_a.set_label(
        rf"Wave 0 Spearman $\rho$  (gold box: #1 plume knob $\star\,\theta_{{M3}} = {rho_m3_th:+.2f}$)",
        fontsize=8.6,
    )
    cb_a.ax.tick_params(labelsize=8.2)

    # ------------------------------------------------------------------
    # Panel (b): Full-Height Steady-State (8-16 us) Tornado for 10 New 27D Knobs
    # ------------------------------------------------------------------
    y_pos = np.arange(len(tornado_rows))
    bar_h = 0.245

    for yi in y_pos:
        if yi % 2 == 1:
            ax_b.axhspan(yi - 0.45, yi + 0.45, color="#f1f5f9", alpha=0.90, zorder=0)

    rT_arr = np.array([t[1] for t in tornado_rows])
    rth_arr = np.array([t[2] for t in tornado_rows])
    rero_arr = np.array([t[3] for t in tornado_rows])

    ax_b.barh(
        y_pos - bar_h, rT_arr, height=bar_h,
        color="#0284c7", edgecolor="#0c4a6e", lw=0.55, label=r"Thrust $T$", zorder=3,
    )
    ax_b.barh(
        y_pos, rth_arr, height=bar_h,
        color="#f97316", edgecolor="#9a3412", lw=0.55, label=r"Plume $\theta_{90}$", zorder=3,
    )
    ax_b.barh(
        y_pos + bar_h, rero_arr, height=bar_h,
        color="#dc2626", edgecolor="#7f1d1d", lw=0.55, label=r"Wall erosion $\dot{h}_{\mathrm{peak}}$", zorder=3,
    )

    ax_b.axvline(0.0, color="#0f172a", lw=1.05, zorder=4)

    # Dynamic x-limits with generous margins for crisp non-overlapping value labels
    all_vals = np.concatenate([rT_arr, rth_arr, rero_arr])
    x_min = min(-0.32, float(all_vals.min()) - 0.085)
    x_max = max(0.32, float(all_vals.max()) + 0.085)
    ax_b.set_xlim(x_min, x_max)

    # Label all salient bars (|rho| >= 0.09)
    for yi, (pk, rT, rth, rero, _) in enumerate(tornado_rows):
        for offset, val, col in [
            (-bar_h, rT, "#0369a1"),
            (0.0, rth, "#c2410c"),
            (bar_h, rero, "#b91c1c"),
        ]:
            if abs(val) >= 0.09:
                ha = "left" if val > 0 else "right"
                dx = 0.008 if val > 0 else -0.008
                ax_b.text(
                    val + dx, yi + offset, f"{val:+.2f}",
                    ha=ha, va="center", fontsize=7.8, fontweight="bold", color=col, zorder=5,
                )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r"$\star$ " + PARAM_LABELS_27D_NEW[t[0]] for t in tornado_rows], fontsize=8.8)
    for tlbl in ax_b.get_yticklabels():
        tlbl.set_color("#0c4a6e")
        tlbl.set_fontweight("bold")
    ax_b.invert_yaxis()
    ax_b.set_ylim(len(tornado_rows) - 0.35, -0.58)
    ax_b.set_xlabel(rf"Steady-State Spearman $\rho$ (8–16 $\mu$s, Wave 2 clean, $n = {n_w2_clean}$)", fontsize=9.2)
    ax_b.set_title(
        "(b) Steady-State Tornado: 10 New 27D Knobs",
        fontsize=10.2, fontweight="bold", pad=28,
    )
    ax_b.grid(True, axis="x", alpha=0.25, ls="--")
    ax_b.grid(False, axis="y")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Clean 3-column horizontal legend aligned with Panel (a) column headers
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.005),
        frameon=False, fontsize=8.3, ncol=3, columnspacing=1.1, handletextpad=0.45,
    )

    # Compact summary takeaway box placed cleanly in lower-left open whitespace
    # (strictly left of x = -0.05 across bottom 3 weak rows, zero overlap with any bar)
    ax_b.text(
        0.02, 0.025,
        "Exit $M_3$ bevel & tilt\n"
        "dominate steady wear\n"
        "& thrust; upstream $M_1$\n"
        "tilt / gap secondary",
        transform=ax_b.transAxes,
        ha="left", va="bottom", fontsize=7.6, color="#334155", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec="#f59e0b", lw=0.85, alpha=0.96),
        zorder=6,
    )

    # Align top & bottom of Panel (b) cleanly with Panel (a) heatmap cells
    fig.canvas.draw()
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    ax_b.set_position([pos_b.x0, pos_a.y0, pos_b.width, pos_a.height])

    OUT_FIG8B_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG8B_PDF, bbox_inches="tight")
    fig.savefig(OUT_FIG8B_PNG, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_FIG8B_PDF} and {OUT_FIG8B_PNG}")


def main() -> int:
    data = _load_all_data()

    # Print verified summary statistics
    th17, th27 = data["th17"], data["th27"]
    print(
        f"17D W0 N={len(data['w17_rows'])}, 27D W0 N={len(data['w27_rows'])}, "
        f"27D W2 clean n={len(data['w2_clean'])} (rescued merged={data['n_rescued_merged']})"
    )
    print(
        f"theta_90 floor: 17D={th17.min():.2f} deg -> 27D={th27.min():.2f} deg "
        f"(med {np.median(th17):.2f} -> {np.median(th27):.2f})"
    )
    print(
        f"theta_90 <50 deg: {data['n17_lt50']} -> {data['n27_lt50']} "
        f"({data['n27_lt50'] / max(data['n17_lt50'], 1):.1f}x); "
        f"<45 deg: {data['n17_lt45']} -> {data['n27_lt45']}"
    )
    print(
        f"p95 Thrust: {data['p95_T17']:.4f} -> {data['p95_T27']:.4f} mN "
        f"(+{(data['p95_T27'] / data['p95_T17'] - 1.0) * 100.0:.1f}%)"
    )
    print(
        f"Max Thrust: {data['max_T17']:.4f} -> {data['max_T27']:.4f} mN "
        f"(+{(data['max_T27'] / data['max_T17'] - 1.0) * 100.0:.1f}%)"
    )
    print(
        f"BN/Al2O3 median erosion ratio: {data['ero_ratio_17']:.2f}x -> {data['ero_ratio_27']:.2f}x"
    )
    print(
        f"Joint 4D Pareto (N={data['n_par_tot']}): 27D={data['n_par_27']} "
        f"({data['pct_par_27']:.1f}%), 17D={data['n_par_17']} ({data['pct_par_17']:.1f}%)"
    )
    print(f"Wave 2 steady-state tornado (n={len(data['w2_clean'])} clean):")
    for pk, rT, rth, rero, _ in data["tornado_rows"]:
        print(f"  {pk:20s}: T={rT:+.3f}, th90={rth:+.3f}, ero={rero:+.3f}")

    _generate_fig8a(data)
    _generate_fig8b(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
