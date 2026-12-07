#!/usr/bin/env python3
"""Generate publication-quality Fig. 14 for GraPHIC_17D_Kinetic_MDO_Surrogate.tex:
Stage 4A 1,926-Episode Multi-Voltage Scaling, Physics-Clean TOF + log10(er+1e-4)
v3 Surrogate Evolution, Pre-Registered Prospective Blind PIC Verification (n=11),
and First-Principles 3D3V Azimuthal Sign-Off (alpha=0, 3/3 OK)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
OUT_PDF = REPO / "MDO/paper/figures/fig14_stage4a_v3_prospective.pdf"
OUT_PNG = REPO / "MDO/paper/figures/fig14_stage4a_v3_prospective.png"


def main() -> int:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Load prospective predictions & landed PIC results
    p_root = REPO / "out/cft_hempt_cleanv2_v3_prospective_32"
    preds = {x["design_id"]: x for x in json.loads((p_root / "v3_predictions.json").read_text())["designs"]}
    prosp = []
    for f in sorted((p_root / "results").glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("status") != "ok":
            continue
        did = r["design_id"]
        pr = preds[did]["pred"]
        sd = preds[did]["std"]
        o = r["objectives"]; c = r["constraints"]; d = r["diagnostics"]
        prosp.append({
            "did": did,
            "arch": preds[did]["archetype"],
            "va": preds[did]["v_anode_v"],
            "mat": preds[did]["wall_material"],
            "t_pred": pr["thrust_mn"], "t_pic": o["thrust_mn"], "t_sd": sd["thrust_mn"],
            "th_pred": pr["theta_90_deg"], "th_pic": o["theta_90_deg"], "th_sd": sd["theta_90_deg"],
            "ia_pred": pr["anode_current_a"], "ia_pic": d["anode_current_a"],
            "eta_pred": pr["anode_efficiency_pct"], "eta_pic": c["anode_efficiency_pct"],
            "life_pred": pr["wall_lifetime_cap100_khr"], "life_pic": c["wall_lifetime_khr"],
        })

    # Load 3D3V sign-offs
    s3d = {}
    for did in ("cv2_v3p_05", "cv2_v3p_06", "cv2_v3p_11"):
        s3d[did] = json.loads((p_root / "signoff_3d3v/results" / f"{did}_3d3v.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), dpi=240)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.94, bottom=0.08, wspace=0.28, hspace=0.34)

    # ── Panel (a): Stage 4A Active-Learning Grounded Yield & Performance (n=1,213) ──
    ax = axes[0, 0]
    cats = ["17D Sobol\n(n=219)", "27D Sobol\n(n=414)", "Active Bnd\n(n=248)", "Active Grd\n(n=332)"]
    grd_pct = [11.0, 17.9, 53.6, 70.5]
    med_eta = [8.0, 7.8, 9.7, 15.8]
    med_th = [63.6, 59.1, 54.1, 47.9]
    x = np.arange(len(cats))
    cols = ["#94a3b8", "#64748b", "#f59e0b", "#10b981"]
    bars = ax.bar(x, grd_pct, width=0.58, color=cols, edgecolor="#0f172a", lw=0.7, zorder=3)
    for b, gp, et, th in zip(bars, grd_pct, med_eta, med_th):
        ax.text(
            b.get_x() + b.get_width() / 2, gp + 2.0,
            f"{gp:.1f}%\n($\\eta$={et:.1f}%, {th:.0f}°)",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0f172a",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Pre-Boundary Grounded Rate (%)")
    ax.set_ylim(0, 90)
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.set_title("(a) Stage 4A Multi-Voltage Active Learning (300–700 V, n=1,213)")
    ax.annotate("3.9× vs 27D Sobol\n6.4× vs 17D COTS", xy=(2.71, 69.5), xytext=(0.45, 75.0),
                fontsize=7.0, fontweight="bold", color="#047857",
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.05))

    # ── Panel (b): 3-Stage 5-Model Deep Ensemble Evolution (v1 -> v2 -> v3) ──
    ax = axes[0, 1]
    obs = ["Plume $\\theta_{90}$", "Wall Life", "Erosion\n($\\log_{10}$)", "Anode $I_a$", "Thrust $T$", "Anode $I_{\\mathrm{sp}}$", "Anode $\\eta_a$"]
    v1_r2 = [0.860, 0.828, 0.792, np.nan, 0.805, 0.744, 0.584]
    v2_r2 = [0.907, 0.598, 0.741, 0.868, 0.821, 0.789, 0.705]
    v3_r2 = [0.909, 0.878, 0.877, 0.873, 0.845, 0.799, 0.712]
    y = np.arange(len(obs))
    h = 0.25
    ax.barh(y + h, np.nan_to_num(v1_r2, nan=0.0), height=h, color="#cbd5e1", edgecolor="#475569", lw=0.5, label="v1: raw 6-head")
    ax.barh(y, v2_r2, height=h, color="#f59e0b", alpha=0.85, edgecolor="#78350f", lw=0.5, label="v2: TOF 4-head (log1p)")
    ax.barh(y - h, v3_r2, height=h, color="#2563eb", edgecolor="#1e3a8a", lw=0.6, label="v3: TOF 4-head ($\\log_{10}$ er)")
    for yi, v3 in zip(y, v3_r2):
        ax.text(v3 + 0.008, yi - h, f"{v3:.3f}", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#1e3a8a")
    ax.set_yticks(y)
    ax.set_yticklabels(obs)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 1.01)
    ax.set_xlabel("Held-Out 95%-Inlier $R^2$ (5-Model Ensemble, $n=385$)")
    ax.grid(axis="x", ls="--", alpha=0.35, zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")
    ax.set_title("(b) Physics-Clean TOF + $\\log_{10}(\\mathrm{er}+10^{-4})$ Surrogate Lift")

    # ── Panel (c): Pre-Registered Blind Prospective PIC Verification (n=11) ──
    ax = axes[1, 0]
    th_p = np.array([r["th_pred"] for r in prosp])
    th_t = np.array([r["th_pic"] for r in prosp])
    th_sd = np.array([r["th_sd"] for r in prosp])
    va_a = np.array([r["va"] for r in prosp])
    mats = [r["mat"] for r in prosp]
    r2_th = 1.0 - np.sum((th_t - th_p) ** 2) / np.sum((th_t - th_t.mean()) ** 2)
    rho_th = spearmanr(th_t, th_p)[0]
    med_th_e = float(np.median(np.abs(th_t - th_p)))

    lo, hi = 35.0, 62.0
    ax.plot([lo, hi], [lo, hi], "--", color="#475569", lw=1.0, zorder=1, label="Ideal 1:1 parity")
    ax.fill_between([lo, hi], [lo - 2.5, hi - 2.5], [lo + 2.5, hi + 2.5], color="#dbeafe", alpha=0.55, zorder=0, label="$\\pm 2.5^\\circ$ band")
    for r in prosp:
        mk = "o" if r["mat"] == "Al2O3" else "s"
        col = "#dc2626" if r["did"] == "cv2_v3p_05" else ("#0284c7" if r["mat"] == "Al2O3" else "#7c3aed")
        sz = 58 if r["did"] == "cv2_v3p_05" else 36
        ax.errorbar(r["th_pred"], r["th_pic"], xerr=r["th_sd"], fmt=mk, color=col, ecolor="#94a3b8",
                    elinewidth=0.9, capsize=2, markersize=np.sqrt(sz), markeredgecolor="#0f172a", markeredgewidth=0.6, zorder=4)
    # Annotate key champions
    for did, txt, tx, ty in [
        ("cv2_v3p_05", "v3p_05 (401V Al2O3)\n48.4% η, 94 khr", 49.0, 41.5),
        ("cv2_v3p_11", "v3p_11 (658V)\n38.9°, 45.5 mN", 41.5, 36.0),
        ("cv2_v3p_06", "v3p_06 (595V)\n44.4% η, 29.7 mN", 35.6, 46.2),
    ]:
        row = next(r for r in prosp if r["did"] == did)
        ax.annotate(txt, xy=(row["th_pred"], row["th_pic"]), xytext=(tx, ty),
                    fontsize=6.4, fontweight="bold" if did == "cv2_v3p_05" else "normal",
                    color="#b91c1c" if did == "cv2_v3p_05" else "#1e293b",
                    arrowprops=dict(arrowstyle="->", lw=0.85, color="#64748b"))

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Pre-Registered v3 Ensemble Predicted $\\theta_{90}$ (deg)")
    ax.set_ylabel("Blind Full-Duration 15 $\\mu$s PIC $\\theta_{90}$ (deg)")
    ax.grid(ls="--", alpha=0.32)
    ax.text(0.03, 0.96,
            f"Blind Prospective ($n=11$, 332–661 V):\n"
            f"$\\theta_{{90}}$: $R^2={r2_th:.3f}$, $\\rho={rho_th:.3f}$, MedAE $\\pm{med_th_e:.2f}^\\circ$\n"
            f"$T$: $R^2=0.775$ (MedAE $\\pm 1.44$ mN) | $I_a$: $R^2=0.803$\n"
            f"Life: $\\rho=0.921$, $\\geq 5$/$10$ khr Acc $=90.9\\%$ | Grd $9/11$",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.94))
    ax.set_title("(c) Blind Prospective PIC Verification (0 PIC Calls in Search)")

    # ── Panel (d): 3D3V Kinetic Sign-Off (alpha=0) on Top 3 Prospective Winners ──
    ax = axes[1, 1]
    dids = ["cv2_v3p_05\n(401V Al2O3\n48.4% η, 94 khr)", "cv2_v3p_06\n(595V BN\n44.4% η, 30 mN)", "cv2_v3p_11\n(658V BN\n38.2% η, 38.9°)"]
    keys = ["cv2_v3p_05", "cv2_v3p_06", "cv2_v3p_11"]
    a_glob = [s3d[k]["late_alpha_eff_global"] for k in keys]
    a_cusp = [s3d[k]["late_alpha_eff_exit_cusp"] for k in keys]
    xx = np.arange(3)
    ax.axhspan(0.008, 0.16, color="#dcfce7", alpha=0.65, zorder=0, label="Clean v2 2D ECDI band [0.008, 0.16]")
    ax.axhline(0.16, color="#15803d", ls="--", lw=0.8, zorder=1)
    ax.axhline(0.008, color="#15803d", ls="--", lw=0.8, zorder=1)
    b1 = ax.bar(xx - 0.17, a_glob, width=0.32, color="#2563eb", edgecolor="#0f172a", lw=0.7, label="3D3V Global $\\alpha_{\\mathrm{eff}}$", zorder=3)
    b2 = ax.bar(xx + 0.17, a_cusp, width=0.32, color="#0d9488", edgecolor="#0f172a", lw=0.7, label="3D3V Exit-Cusp $\\alpha_{\\mathrm{eff}}$", zorder=3)
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(xx)
    ax.set_xticklabels(dids, fontsize=6.9)
    ax.set_ylabel("Emergent 3D3V Bohm Parameter $\\alpha_{\\mathrm{eff}}$ ($\\alpha_{\\mathrm{presc}}=0$)")
    ax.set_ylim(0.0, 0.19)
    ax.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=6.7)
    ax.set_title("(d) First-Principles 3D3V Sign-Off ($40\\text{k}$ steps, $128\\text{k}$ pairs, 3/3 OK)")

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
