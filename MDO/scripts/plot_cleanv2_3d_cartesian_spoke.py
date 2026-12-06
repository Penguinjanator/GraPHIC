#!/usr/bin/env python3
"""Generate Clean v2 Exact 3D Cartesian Spoke Reconstruction (matching GraPHIC Paper Fig 6):
  Row 1: 26D Beveled/Halbach Grand Champion (cv2_26d_s2_163, m*=1, alpha_eff_cusp=0.043, -33% leak)
  Row 2: 16D COTS Stepped-Ring Grand Champion (cv2_16d_s2_084, m*=3 trefoil, alpha_eff_cusp=0.064)

Each row renders:
  (a) 3D Cartesian cylindrical volume delta_phi(x, y, z) = sum_{m=1}^4 [phi_m^cos cos(m*th) + phi_m^sin sin(m*th)]
  (b) Upstream circular (x, y) cross-section (z = 0.28 * z_exit)
  (c) Mid-Cusp circular (x, y) cross-section (z = 0.62 * z_exit)
  (d) Exit-Cusp circular (x, y) cross-section (z = 0.96 * z_exit)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
import numpy as np
from scipy.interpolate import RegularGridInterpolator

REPO_ROOT = Path(__file__).resolve().parents[2]
IN_DIR = REPO_ROOT / "out" / "cft_hempt_cleanv2_s3_3d3v_modes"
OUT_FIGS = REPO_ROOT / "MDO" / "paper" / "figures"
OUT_PREV = REPO_ROOT / "out" / "cleanv2_fig_previews"
OUT_FIGS.mkdir(parents=True, exist_ok=True)
OUT_PREV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.6,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.0,
})


def _plot_row(fig: plt.Figure, row_idx: int, design_id: str, label_prefix: str, row_title: str) -> None:
    npz_p = IN_DIR / f"{design_id}_3d3v.npz"
    js_p = IN_DIR / f"{design_id}_3d3v.json"
    zc = np.load(npz_p)
    rep = json.loads(js_p.read_text())

    r_mm = np.asarray(zc["r_m"], dtype=float) * 1e3
    z_mm = np.asarray(zc["z_m"], dtype=float) * 1e3
    z_exit = float(zc["z_exit_m"]) * 1e3
    phi_c = np.asarray(zc["phi_cos"], dtype=float)  # (nm, nr, nz)
    phi_s = np.asarray(zc["phi_sin"], dtype=float)
    nm = phi_c.shape[0]
    rmax = float(r_mm[-1])
    zmax = float(z_mm[-1])

    ic = [RegularGridInterpolator((r_mm, z_mm), phi_c[m], bounds_error=False, fill_value=0.0) for m in range(1, nm)]
    is_ = [RegularGridInterpolator((r_mm, z_mm), phi_s[m], bounds_error=False, fill_value=0.0) for m in range(1, nm)]

    def eval_dphi(r_arr: np.ndarray, th_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        pts = np.stack([np.clip(r_arr, 0.0, rmax), np.clip(z_arr, 0.0, zmax)], axis=-1)
        out = np.zeros_like(r_arr, dtype=float)
        for idx, m in enumerate(range(1, nm)):
            out += ic[idx](pts) * np.cos(m * th_arr) + is_[idx](pts) * np.sin(m * th_arr)
        return out

    # Auto-scale symmetric colorbar cleanly from 97th percentile of |delta_phi|
    z_s = np.linspace(0.05 * zmax, 0.95 * zmax, 36)
    r_s = np.linspace(0.0, rmax, 24)
    th_s = np.linspace(0.0, 2.0 * np.pi, 48)
    RR, TT, ZZ = np.meshgrid(r_s, th_s, z_s, indexing="ij")
    sample_vals = eval_dphi(RR, TT, ZZ)
    vlim = float(np.percentile(np.abs(sample_vals), 98.0))
    vlim = max(10.0, round(vlim / 5.0) * 5.0)
    norm = Normalize(vmin=-vlim, vmax=vlim)
    cmap = cm.coolwarm

    # Vertical positioning for 2-row figure (generous headroom above row titles)
    y0 = 0.525 if row_idx == 0 else 0.045
    h_row = 0.345
    fig.text(0.015, y0 + h_row + 0.072, row_title, fontsize=10.2, fontweight="bold", color="#0f172a")

    # (a) 3D Cartesian Cylinder Volume
    ax3d = fig.add_axes([0.005, y0 - 0.015, 0.34, h_row + 0.015], projection="3d", computed_zorder=False)
    ax3d.set_facecolor("none")

    r_surf = rmax
    z_cyl = np.linspace(0.03 * zmax, 0.97 * zmax, 80)
    th_lo, th_hi = 0.35 * np.pi, 1.35 * np.pi

    th_back = np.linspace(th_hi, th_lo + 2.0 * np.pi, 72)
    TH_b, Z_b = np.meshgrid(th_back, z_cyl)
    R_b = np.full_like(TH_b, r_surf)
    ax3d.plot_surface(
        Z_b, R_b * np.cos(TH_b), R_b * np.sin(TH_b),
        facecolors=cmap(norm(eval_dphi(R_b, TH_b, Z_b))),
        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1,
    )

    th_front = np.linspace(th_lo, th_hi, 72)
    TH_f, Z_f = np.meshgrid(th_front, z_cyl)
    R_f = np.full_like(TH_f, r_surf)
    ax3d.plot_surface(
        Z_f, R_f * np.cos(TH_f), R_f * np.sin(TH_f),
        facecolors=cmap(norm(eval_dphi(R_f, TH_f, Z_f))),
        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=2,
    )

    # Exit-end circular disk slice at z = 0.97 * zmax
    r_cap = np.linspace(0.0, r_surf, 44)
    th_cap = np.linspace(0.0, 2.0 * np.pi, 128)
    R_e, TH_e = np.meshgrid(r_cap, th_cap)
    Z_e = np.full_like(R_e, 0.97 * zmax)
    ax3d.plot_surface(
        Z_e, R_e * np.cos(TH_e), R_e * np.sin(TH_e),
        facecolors=cmap(norm(eval_dphi(R_e, TH_e, Z_e))),
        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=4,
    )

    th_full = np.linspace(0.0, 2.0 * np.pi, 160)
    th_vis = np.linspace(th_lo, th_hi, 100)
    ax3d.plot(np.full_like(th_vis, 0.03 * zmax), r_surf * np.cos(th_vis), r_surf * np.sin(th_vis), color="#222222", lw=1.2, zorder=6)
    ax3d.plot(np.full_like(th_vis, z_exit), r_surf * np.cos(th_vis), r_surf * np.sin(th_vis), color="#111111", lw=2.0, ls="--", zorder=6)
    ax3d.plot(np.full_like(th_full, 0.97 * zmax), r_surf * np.cos(th_full), r_surf * np.sin(th_full), color="#111111", lw=1.4, zorder=6)
    ax3d.text2D(0.50, 0.92, f"Exit Cusp ($z={z_exit:.1f}$ mm)", transform=ax3d.transAxes, fontsize=7.6, fontweight="bold", ha="center")
    ax3d.set_xlabel("$z$ (mm)", labelpad=2, fontsize=8.0)
    ax3d.set_ylabel("$x$ (mm)", labelpad=2, fontsize=8.0)
    ax3d.set_zlabel("$y$ (mm)", labelpad=1, fontsize=8.0)
    ax3d.set_xlim(0.0, zmax)
    ax3d.set_ylim(-rmax, rmax)
    ax3d.set_zlim(-rmax, rmax)
    ax3d.set_box_aspect((1.55, 1.0, 1.0))
    ax3d.view_init(elev=22, azim=-52)
    ax3d.tick_params(labelsize=7.0, pad=1)
    ax3d.set_title(f"({label_prefix}1) 3D Volume $\\delta\\phi(x,y,z)$ ($t=200$ ns)", fontsize=8.8, fontweight="bold", pad=-2)

    # (b, c, d) Three circular (x, y) end-on slices: Upstream, Mid-Cusp, Exit Cusp
    slice_specs = [
        (0.28 * z_exit, f"({label_prefix}2) Upstream ($z={0.28*z_exit:.1f}$ mm)"),
        (0.62 * z_exit, f"({label_prefix}3) Mid-Channel ($z={0.62*z_exit:.1f}$ mm)"),
        (0.96 * z_exit, f"({label_prefix}4) Exit Cusp ($z={0.96*z_exit:.1f}$ mm)"),
    ]
    r_g = np.linspace(0.0, rmax, 96)
    th_g = np.linspace(0.0, 2.0 * np.pi, 180)
    RG, TG = np.meshgrid(r_g, th_g, indexing="ij")
    XG = RG * np.cos(TG)
    YG = RG * np.sin(TG)
    cx = rmax * np.cos(th_full)
    cy = rmax * np.sin(th_full)

    for si, (zs, stitle) in enumerate(slice_specs):
        ax = fig.add_axes([0.365 + si * 0.195, y0 + 0.035, 0.175, h_row - 0.045])
        dphi_s = eval_dphi(RG, TG, np.full_like(RG, zs))
        ax.pcolormesh(XG, YG, dphi_s, cmap=cmap, norm=norm, shading="auto")
        ax.contour(XG, YG, dphi_s, levels=[0.0], colors=["#334155"], linewidths=0.7, linestyles="--", alpha=0.8)
        ax.plot(cx, cy, color="#0f172a", lw=1.2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-rmax * 1.04, rmax * 1.04)
        ax.set_ylim(-rmax * 1.04, rmax * 1.04)
        ax.set_xlabel("$x$ (mm)", fontsize=8.0)
        if si == 0:
            ax.set_ylabel("$y$ (mm)", fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.set_title(stitle, fontsize=8.4, fontweight="bold", pad=4)
        ax.tick_params(labelsize=7.4)
        ax.grid(False)

    # Row-specific colorbar on right
    cax = fig.add_axes([0.955, y0 + 0.045, 0.013, h_row - 0.065])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\delta\phi(x,y,z)$ (V)", fontsize=8.2)
    cb.ax.tick_params(labelsize=7.4)


def main() -> int:
    fig = plt.figure(figsize=(13.2, 7.6), dpi=200, facecolor="white")
    _plot_row(
        fig, 0, "cv2_26d_s2_163", "a",
        r"26D Beveled/Halbach Grand Champ (cv2_26d_s2_163, Al$_2$O$_3$, $\theta_{M3}=-35.0^\circ$): $m^*=1$, $\alpha_{\mathrm{eff,cusp}}=0.043$ ($-33\%$ leakage)",
    )
    _plot_row(
        fig, 1, "cv2_16d_s2_084", "b",
        r"16D Stepped-Ring COTS Grand Champ (cv2_16d_s2_084, Al$_2$O$_3$, $\theta_M=0^\circ$): $m^*=3$ trefoil ($470$ kHz), $\alpha_{\mathrm{eff,cusp}}=0.064$",
    )
    out_pdf = OUT_FIGS / "fig13_cleanv2_3d_cartesian_spoke.pdf"
    out_png = OUT_FIGS / "fig13_cleanv2_3d_cartesian_spoke.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, bbox_inches="tight", dpi=200, facecolor="white")
    fig.savefig(OUT_PREV / "fig13_cleanv2_3d_cartesian_spoke.png", bbox_inches="tight", dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_pdf} & {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
