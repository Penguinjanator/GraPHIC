#!/usr/bin/env python3
"""Generate Figure 12 (fig12_powis2025_cross_gpu.png): Full 500 us Powis et al. (2025)
Cross-GPU Consensus Verification and Scaling across V100, RTX 5090, A100, and H100 Mega.

Reads exact 500 us benchmark JSONs from --data-dir (default: out/powis2025_all_gpus)
and outputs publication-ready 300 DPI figure to modern/paper/figures/fig12_powis2025_cross_gpu.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "out" / "powis2025_all_gpus"
DEFAULT_OUT = ROOT / "modern" / "paper" / "figures" / "fig12_powis2025_cross_gpu.png"

# Powis et al. (2025) PPPL LTP-PIC rolling 300 us uncertainty envelopes (Figs. 5-7)
BAND_X_MM = np.array([
    0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 7.8,
    9.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 23.5, 24.5, 25.0,
])
BAND_NI_LO = np.array([
    5.07, 4.74, 4.37, 4.18, 3.82, 3.36, 2.91, 2.01, 1.50, 1.06, 0.79,
    0.58, 0.39, 0.29, 0.22, 0.16, 0.12, 0.07, 0.06, 0.04, 0.02, 0.01,
])
BAND_NI_HI = np.array([
    6.10, 5.76, 5.39, 5.16, 4.66, 4.15, 3.63, 2.60, 2.11, 1.56, 1.19,
    0.92, 0.64, 0.49, 0.38, 0.30, 0.25, 0.21, 0.17, 0.13, 0.09, 0.07,
])
BAND_PHI_LO = np.array([
    -2.66, -2.66, -2.66, -2.65, -2.63, -2.60, -2.58, -2.53, -2.46, -2.39, -2.33,
    -2.23, -2.15, -1.95, -1.76, -1.55, -1.36, -1.18, -0.86, -0.48, -0.18, -0.02,
])
BAND_PHI_HI = np.array([
    -1.96, -1.94, -1.92, -1.91, -1.90, -1.89, -1.87, -1.84, -1.83, -1.82, -1.80,
    -1.72, -1.66, -1.49, -1.32, -1.15, -0.98, -0.80, -0.56, -0.29, -0.05, 0.00,
])
BAND_TE2_LO = np.array([
    14.83, 14.79, 14.73, 14.69, 14.65, 14.60, 14.68, 14.82, 15.16, 15.45, 15.63,
    15.47, 15.26, 14.93, 14.56, 14.22, 13.83, 13.33, 11.83, 9.70, 7.83, 7.20,
])
BAND_TE2_HI = np.array([
    15.26, 15.23, 15.19, 15.14, 15.09, 15.03, 15.14, 15.38, 15.76, 16.10, 16.33,
    16.21, 16.01, 15.75, 15.42, 15.14, 14.85, 14.50, 12.89, 10.62, 8.84, 8.02,
])


def load_run(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    runs = [
        ("GraPHIC 1x V100 (2.88 h)", args.data_dir / "powis2025_1x_v100_500us.json", "#e69f00", ":", 1.8),
        ("GraPHIC 4x V100 (2.16 h)", args.data_dir / "powis2025_4x_v100_500us.json", "#cc3366", "-.", 1.9),
        ("GraPHIC 1x A100 (1.96 h)", args.data_dir / "powis2025_1x_a100_500us.json", "#1f77b4", "-", 1.9),
        ("GraPHIC 1x H100 Mega (1.17 h)", args.data_dir / "powis2025_1x_h100mega_500us.json", "#009e73", "-", 1.9),
        ("GraPHIC 8x H100 Mega (30.2 m)", args.data_dir / "powis2025_8x_h100mega_500us.json", "#d55e00", "--", 2.0),
    ]
    loaded = [(lbl, load_run(p), col, ls, lw) for lbl, p, col, ls, lw in runs]

    h100_scaling = json.loads((args.data_dir / "h100mega_scaling_18p4m.json").read_text(encoding="utf-8"))
    v100_scaling = json.loads((args.data_dir / "v100_scaling_18p4m_nvrelay.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=300)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # --- Panel (a): Ion density n_i(x) ---
    ax_a.fill_between(BAND_X_MM, BAND_NI_LO, BAND_NI_HI, color="#b8b8b8", alpha=0.52, label="Powis (2025) reference band", zorder=1)
    for lbl, d, col, ls, lw in loaded:
        x = np.asarray(d["half_profiles"]["x_m"]) * 1e3
        ni = np.asarray(d["half_profiles"]["ni_m3"]) * 1e-15
        ax_a.plot(x, ni, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)
    ax_a.set_title("(a) Time-Averaged Ion Density $n_i(x)$ (200–500 $\\mu$s)")
    ax_a.set_xlabel("Distance from center $x$ (mm)")
    ax_a.set_ylabel("$n_i$ ($10^{15}\\,\\mathrm{m}^{-3}$)")
    ax_a.set_xlim(0.0, 25.0)
    ax_a.set_ylim(0.0, 6.45)
    ax_a.grid(True, linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

    # --- Panel (b): Plasma potential phi(x) ---
    ax_b.fill_between(BAND_X_MM, BAND_PHI_LO, BAND_PHI_HI, color="#b8b8b8", alpha=0.52, zorder=1)
    for lbl, d, col, ls, lw in loaded:
        x = np.asarray(d["half_profiles"]["x_m"]) * 1e3
        phi = np.asarray(d["half_profiles"]["phi_v"])
        ax_b.plot(x, phi, color=col, linestyle=ls, linewidth=lw, zorder=3)
    ax_b.set_title("(b) Time-Averaged Plasma Potential $\\phi(x)$")
    ax_b.set_xlabel("Distance from center $x$ (mm)")
    ax_b.set_ylabel("$\\phi$ (V)")
    ax_b.set_xlim(0.0, 25.0)
    ax_b.set_ylim(-2.80, 0.15)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.text(
        0.04, 0.93,
        "Center $\\phi_0 = -2.09$ to $-2.24\\,\\mathrm{V}$\n"
        "Spoke $f = 42.2$–$43.9\\,\\mathrm{kHz}$ (ref $43.2^{+2.9}_{-2.1}$)",
        transform=ax_b.transAxes,
        va="top", ha="left", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # --- Panel (c): Electron Temperature T_e(x) (Type II) + zoomed core inset ---
    ax_c.fill_between(BAND_X_MM, BAND_TE2_LO, BAND_TE2_HI, color="#b8b8b8", alpha=0.52, zorder=1)
    for lbl, d, col, ls, lw in loaded:
        x = np.asarray(d["half_profiles"]["x_m"]) * 1e3
        te2 = np.asarray(d["half_profiles"]["te_type2_ev"])
        ax_c.plot(x, te2, color=col, linestyle=ls, linewidth=lw, zorder=3)
    ax_c.set_title("(c) Electron Temperature $T_e(x)$ (Type II) vs. Powis Fig. 7")
    ax_c.set_xlabel("Distance from center $x$ (mm)")
    ax_c.set_ylabel("$T_e$ (eV)")
    ax_c.set_xlim(0.0, 25.0)
    ax_c.set_ylim(6.0, 17.2)
    ax_c.grid(True, linestyle=":", alpha=0.45)

    # Core dip (3.5 mm) & hump (7.8 mm) zoomed inset (cleanly offset from main y-axis ticks!)
    ax_in_c = ax_c.inset_axes([0.135, 0.105, 0.48, 0.41])
    ax_in_c.fill_between(BAND_X_MM, BAND_TE2_LO, BAND_TE2_HI, color="#b8b8b8", alpha=0.52, zorder=1)
    for lbl, d, col, ls, lw in loaded:
        x = np.asarray(d["half_profiles"]["x_m"]) * 1e3
        te2 = np.asarray(d["half_profiles"]["te_type2_ev"])
        ax_in_c.plot(x, te2, color=col, linestyle=ls, linewidth=lw * 0.9, zorder=3)
    ax_in_c.set_xlim(0.0, 11.5)
    ax_in_c.set_ylim(14.3, 16.5)
    ax_in_c.set_xticks([0, 4, 8])
    ax_in_c.set_yticks([14.5, 15.0, 15.5, 16.0])
    ax_in_c.tick_params(labelsize=8.2)
    ax_in_c.set_title("Core dip (3.5 mm) & hump (7.8 mm)", fontsize=8.8, pad=2)
    ax_in_c.grid(True, linestyle=":", alpha=0.4)

    # --- Panel (d): Cross-GPU Wall Time (log scale) + H100/V100 scaling inset ---
    bars = [
        ("LTP-PIC\n(4x V100)", 82.0, "#8f9eb5", "82.0 h*", "#333333"),
        ("PICASO-G\n(1x A100)", 10.0, "#6c757d", "10.0 h", "#222222"),
        ("GraPHIC\n(1x V100)", 2.88, "#e69f00", "2.88 h", "#111111"),
        ("GraPHIC\n(1x RTX 5090)", 2.65, "#7b2cbf", "2.65 h", "#111111"),
        ("GraPHIC\n(4x V100)", 2.16, "#cc3366", "2.16 h (matched)", "#111111"),
        ("GraPHIC\n(1x A100)", 1.96, "#1f77b4", "1.96 h (5.09x matched)", "#111111"),
        ("GraPHIC\n(1x H100)", 1.17, "#009e73", "1.17 h", "#111111"),
        ("GraPHIC\n(8x H100)", 30.16 / 60.0, "#d55e00", "30.2 min", "#111111"),
    ]
    y_pos = np.arange(len(bars))[::-1]
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax_d.barh(y_pos, vals, height=0.66, color=cols, edgecolor="#333333", linewidth=0.55, zorder=3)
    ax_d.set_xscale("log")
    ax_d.set_xlim(0.25, 2500.0)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([b[0] for b in bars], fontsize=8.4)
    ax_d.set_xlabel("Reported wall-clock time (hours, log scale)")
    ax_d.set_title("(d) Cross-GPU Wall Time & Multi-GPU Scaling")
    ax_d.grid(True, which="both", axis="x", linestyle=":", alpha=0.4)

    for y, (_, v, _, txt, tc) in zip(y_pos, bars):
        ax_d.text(v * 1.15, y, txt, va="center", ha="left", fontsize=8.4, fontweight="bold", color=tc)

    # Strong scaling inset (cleanly tucked into lower-right beside the 1.17 h / 30.2 min bars!)
    ax_in_d = ax_d.inset_axes([0.65, 0.08, 0.325, 0.28])
    h_g = [r["n_gpus"] for r in h100_scaling]
    h_s = [r["steps_per_sec"] / 1e3 for r in h100_scaling]
    v_g = [r["n_gpus"] for r in v100_scaling]
    v_s = [r["steps_per_sec"] / 1e3 for r in v100_scaling]
    ax_in_d.plot(h_g, h_s, "-o", color="#d55e00", linewidth=1.7, markersize=4.2, label="H100 Mega")
    ax_in_d.plot(v_g, v_s, "--s", color="#cc3366", linewidth=1.5, markersize=3.8, label="V100-SXM2")
    ax_in_d.set_xticks([1, 2, 4, 8])
    ax_in_d.set_xticklabels(["1x", "2x", "4x", "8x"], fontsize=7.6)
    ax_in_d.set_ylim(0.4, 7.6)
    ax_in_d.set_yticks([2, 4, 6])
    ax_in_d.tick_params(labelsize=7.6)
    ax_in_d.set_ylabel("k st/s", fontsize=7.8, labelpad=1)
    ax_in_d.set_title("18.4M p Scaling", fontsize=8.0, pad=2)
    ax_in_d.grid(True, linestyle=":", alpha=0.4)
    ax_in_d.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.9, handlelength=1.4, borderpad=0.22)

    fig.tight_layout(pad=1.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
