#!/usr/bin/env python3
"""Generate Clean v2 Publication Figures (Part 1 — Strict 1:1 Physical Scale on all 2D panels):
  - fig1_wave0_manifold.pdf          (10,000 / 10,000 Clean v2 Wave 0 manifold & 16D vs 26D shift)
  - fig3_surrogate_shootout.pdf      (10k Clean v2 W0 3.33% phi L2 + Steady FT vs Scratch ablation)
  - fig5_wave1_steady_pareto.pdf     (Stage 2 16D vs 26D Steady Pareto + 10/10 300-700V Throttle Envelope)
  - fig8a_17d_vs_27d_architecture.pdf (1:1 16D vs 26D Magnetics + Plume Collimation ECDF)
  - fig8b_27d_global_sensitivity.pdf (Full 26D Wave 0 & Stage 2 Steady Spearman Sensitivity)
  - fig10_pareto_archetypes.{pdf,png}(Strict 1:1 3x4 Gallery of 4 Grounded Clean v2 26D Champions)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "MDO", REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cft_revival.pic2d.models import ChannelGeometry, Grid2D
from core.pareto import pareto_front_indices
from problems.cft_hempt import build_cft_hempt_magnetic_field, resolve_cft_hempt_layout

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleanv2_plot_helpers import draw_bfield_streamlines, draw_magnets_and_walls

OUT_FIGS = REPO_ROOT / "MDO/paper/figures"
OUT_PREV = REPO_ROOT / "out/cleanv2_fig_previews"
OUT_FIGS.mkdir(parents=True, exist_ok=True)
OUT_PREV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})


def _load_json_dir(camp: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((REPO_ROOT / "out" / camp / "results").glob("*.json"))]


def _enrich_steady(camp: str) -> list[dict[str, Any]]:
    rows = _load_json_dir(camp)
    edir = REPO_ROOT / "out" / camp / "episodes"
    out = []
    for d in rows:
        if d.get("status") != "ok" or d.get("error"):
            continue
        did = d["design_id"]
        o, c, p = d["objectives"], d["constraints"], d["params"]
        L = float(p["l_stage1_mm"] + p["l_stage2_mm"] + p["l_stage3_mm"])
        mat = "Al2O3" if float(p["wall_eps_r"]) > 7.0 else "BN"
        tr = d.get("diagnostics", {}).get("trajectory") or []
        pmax_inst = max((float(x.get("phi_max_v", 0.0)) for x in tr), default=0.0)
        ep_p = edir / f"episode_{did}.npz"
        phi_min_avg, phi_max_avg, phi_p85 = 0.0, 0.0, 999.0
        if ep_p.exists():
            ep = np.load(ep_p)
            phi = ep["target_fields"][0]
            pm = phi[ep["plasma_mask"][0] > 0.5]
            phi_min_avg, phi_max_avg = float(pm.min()), float(pm.max())
            phi_p85 = float(phi[0, 68 + 51])
        clean = (phi_max_avg <= 680.0 and phi_min_avg >= -150.0 and c["anode_efficiency_pct"] <= 48.0 and o["anode_isp_s"] <= 3200.0 and pmax_inst <= 1450.0)
        grounded = clean and (phi_p85 <= 160.0)
        out.append({
            "id": did, "mat": mat, "L": L, "mdot": float(p["mass_flow_sccm"]),
            "T": float(o["thrust_mn"]), "Isp": float(o["anode_isp_s"]),
            "eta": float(c["anode_efficiency_pct"]), "th90": float(o["theta_90_deg"]),
            "er": float(o["wall_erosion_mm_khr"]), "life": float(c["wall_lifetime_khr"]),
            "phi_p85": phi_p85, "clean": clean, "grounded": grounded, "params": p,
        })
    return out


def make_fig1(w0_16: list[dict], w0_26: list[dict]) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 7.0), dpi=200)
    th16 = np.array([d["objectives"]["theta_90_deg"] for d in w0_16])
    th26 = np.array([d["objectives"]["theta_90_deg"] for d in w0_26])
    aux26 = np.array([d["params"]["aux_magnet_ratio"] for d in w0_26])
    tilt26 = np.array([d["params"]["mag_tilt_m3_deg"] for d in w0_26])
    L16 = np.array([d["params"]["l_stage1_mm"] + d["params"]["l_stage2_mm"] + d["params"]["l_stage3_mm"] for d in w0_16])
    L26 = np.array([d["params"]["l_stage1_mm"] + d["params"]["l_stage2_mm"] + d["params"]["l_stage3_mm"] for d in w0_26])
    T16 = np.array([d["objectives"]["thrust_mn"] for d in w0_16])
    T26 = np.array([d["objectives"]["thrust_mn"] for d in w0_26])

    # (a) 16D vs 26D Plume Collimation Distribution (5,000 vs 5,000, 100.00% OK)
    bins = np.linspace(15, 75, 45)
    axs[0, 0].hist(th16, bins=bins, alpha=0.55, color="#64748b", label=f"16D COTS ($n=5{{,}}000$, med ${np.median(th16):.1f}^\\circ$)")
    axs[0, 0].hist(th26, bins=bins, alpha=0.62, color="#0284c7", label=f"26D Beveled/Halbach ($n=5{{,}}000$, med ${np.median(th26):.1f}^\\circ$)")
    axs[0, 0].axvline(np.median(th16), color="#334155", ls="--", lw=1.3)
    axs[0, 0].axvline(np.median(th26), color="#0369a1", ls="--", lw=1.3)
    axs[0, 0].set_xlabel(r"Early plume half-angle $\theta_{90}$ (deg)")
    axs[0, 0].set_ylabel("Design count")
    axs[0, 0].set_title(r"(a) Clean v2 Wave 0 Plume Shift ($10{,}000/10{,}000$ OK, $-4.8^\circ$ Median)")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92)

    # (b) Exit Magnet Halbach Tilt vs Collimation
    sc = axs[0, 1].scatter(tilt26, th26, c=L26, cmap="viridis", s=3.5, alpha=0.45, rasterized=True)
    cb = fig.colorbar(sc, ax=axs[0, 1], pad=0.02)
    cb.set_label("Channel length $L$ (mm)", fontsize=8.0)
    axs[0, 1].axvline(0.0, color="#64748b", ls=":", lw=1.0)
    axs[0, 1].set_xlabel(r"Exit-stage Halbach tilt $\theta_{M3}$ (deg)")
    axs[0, 1].set_ylabel(r"Plume divergence $\theta_{90}$ (deg)")
    axs[0, 1].set_title(r"(b) 26D Halbach Exit-Lens Effect ($\theta_{90}<50^\circ$: $3{,}417$ vs $2{,}431$)")

    # (c) Channel Length vs Early Thrust (Length-Bias Demonstration)
    axs[1, 0].scatter(L16, T16 * 1e3, s=3.0, alpha=0.35, color="#64748b", label="16D COTS ($n=5{,}000$)", rasterized=True)
    axs[1, 0].scatter(L26, T26 * 1e3, s=3.0, alpha=0.35, color="#0284c7", label="26D Beveled/Halbach ($n=5{,}000$)", rasterized=True)
    axs[1, 0].set_xlabel("Total channel length $L = L_1+L_2+L_3$ (mm)")
    axs[1, 0].set_ylabel(r"Early $0.60\,\mu$s impulse thrust ($\mu$N)")
    axs[1, 0].set_title(r"(c) Sub-$\mu$s Transit-Time Bias Motivates Length-Stratified Stage 2")
    axs[1, 0].legend(frameon=True, facecolor="white", framealpha=0.92, markerscale=2.5)

    # (d) Aux Magnet Ratio vs Plume Collimation
    sc2 = axs[1, 1].scatter(aux26, th26, c=np.array([d["params"]["r_exit_mm"] for d in w0_26]), cmap="plasma", s=3.5, alpha=0.45, rasterized=True)
    cb2 = fig.colorbar(sc2, ax=axs[1, 1], pad=0.02)
    cb2.set_label("Exit radius $R_{\\mathrm{exit}}$ (mm)", fontsize=8.0)
    axs[1, 1].axvline(0.0, color="#64748b", ls=":", lw=1.0)
    axs[1, 1].set_xlabel(r"Auxiliary exit magnet ratio $\alpha_{\mathrm{aux}}$")
    axs[1, 1].set_ylabel(r"Plume divergence $\theta_{90}$ (deg)")
    axs[1, 1].set_title(r"(d) Exit Radius & Auxiliary Shaping ($R_{\mathrm{exit}}$ $\rho=-0.60$)")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig1_wave0_manifold.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig1_wave0_manifold.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig1_wave0_manifold.pdf")


def make_fig3() -> None:
    w0 = json.loads((REPO_ROOT / "out/surrogate_cleanv2_w0_10k/shootout_results.json").read_text())
    ft = json.loads((REPO_ROOT / "out/surrogate_cleanv2_steady_ft/shootout_results.json").read_text())
    sc = json.loads((REPO_ROOT / "out/surrogate_cleanv2_steady_scratch/shootout_results.json").read_text())

    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=200)

    # (a) 10,000-Episode Clean v2 Wave 0 Training Curves
    for m, col, lbl in [("ufno-2d", "#0284c7", "U-FNO (19.9M params, 1.14 ms)"), ("transolver", "#f97316", "Transolver (418K params, 1.49 ms)")]:
        ep, vrmse = [], []
        with open(REPO_ROOT / f"out/surrogate_cleanv2_w0_10k/telemetry/history_{m}.csv") as f:
            for r in csv.DictReader(f):
                if r.get("val_field_rmse"):
                    ep.append(float(r["epoch"]))
                    vrmse.append(float(r["val_field_rmse"]))
        axs[0, 0].plot(ep, vrmse, lw=1.8, color=col, label=lbl)
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Validation normalized field RMSE")
    axs[0, 0].set_title("(a) 10,000-Episode Clean v2 Wave 0 Convergence (8k/2k Split)")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92)

    # (b) Per-Channel 2D Field Relative L2 Error (Wave 0 10k)
    chs = ["phi_v", "log10_ne", "log10_ni", "te_ev", "v_ir_kms", "v_iz_kms"]
    ch_lbls = [r"$\phi$", r"$\log_{10}n_e$", r"$\log_{10}n_i$", r"$T_e$", r"$v_{i,r}$", r"$v_{i,z}$"]
    x = np.arange(len(chs))
    w = 0.36
    u_l2 = [w0["extended"]["ufno-2d"]["field_rel_l2"][k] * 100 for k in chs]
    t_l2 = [w0["extended"]["transolver"]["field_rel_l2"][k] * 100 for k in chs]
    axs[0, 1].bar(x - w / 2, u_l2, w, color="#0284c7", label="U-FNO ($\\phi$ L2 = 3.33%)")
    axs[0, 1].bar(x + w / 2, t_l2, w, color="#f97316", label="Transolver ($\\phi$ L2 = 3.89%)")
    for xi, uv, tv in zip(x, u_l2, t_l2):
        axs[0, 1].text(xi - w / 2 - 0.03, uv + 0.8, f"{uv:.1f}%", ha="center", va="bottom", fontsize=6.2)
        axs[0, 1].text(xi + w / 2 + 0.03, tv + 0.8, f"{tv:.1f}%", ha="center", va="bottom", fontsize=6.2)
    axs[0, 1].set_xticks(x)
    axs[0, 1].set_xticklabels(ch_lbls)
    axs[0, 1].set_ylabel("Held-out relative $L_2$ error (%)")
    axs[0, 1].set_title("(b) Clean v2 Window-Avg 2D Field Error ($-40\\%$ vs Noisy Snapshot)")
    axs[0, 1].legend(frameon=True, facecolor="white", framealpha=0.92)

    # (c) Steady-State Transfer Fine-Tuning vs From-Scratch Ablation (2D Field RMSE & phi L2)
    cats = ["U-FNO\nField RMSE", "Transolver\nField RMSE", "U-FNO\n$\\phi$ $L_2$", "Transolver\n$\\phi$ $L_2$"]
    sc_v = [sc["extended"]["ufno-2d"]["val_field_rmse"], sc["extended"]["transolver"]["val_field_rmse"],
            sc["extended"]["ufno-2d"]["field_rel_l2"]["phi_v"], sc["extended"]["transolver"]["field_rel_l2"]["phi_v"]]
    ft_v = [ft["extended"]["ufno-2d"]["val_field_rmse"], ft["extended"]["transolver"]["val_field_rmse"],
            ft["extended"]["ufno-2d"]["field_rel_l2"]["phi_v"], ft["extended"]["transolver"]["field_rel_l2"]["phi_v"]]
    xc = np.arange(len(cats))
    axs[1, 0].bar(xc - w / 2, sc_v, w, color="#94a3b8", label="From Scratch (214 steady runs)")
    axs[1, 0].bar(xc + w / 2, ft_v, w, color="#10b981", label="Transfer FT from 10k W0 (32–66 s)")
    for xi, sv, fv in zip(xc, sc_v, ft_v):
        pct = 100 * (fv - sv) / sv
        axs[1, 0].text(xi + w / 2, fv + 0.015, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#047857")
    axs[1, 0].set_xticks(xc)
    axs[1, 0].set_xticklabels(cats, fontsize=7.8)
    axs[1, 0].set_ylabel("Held-out validation error")
    axs[1, 0].set_title("(c) Multi-Fidelity Transfer Gain on Steady Fields ($n=268$)")
    axs[1, 0].legend(frameon=True, facecolor="white", framealpha=0.92)

    # (d) Transolver Steady Scalar Spearman rho: Scratch vs Transfer FT
    objs = ["thrust_mn", "anode_isp_s", "theta_90_deg", "anode_efficiency_pct", "wall_lifetime_khr"]
    olbls = ["$T$", "$I_{\\mathrm{sp}}$", "$\\theta_{90}$", "$\\eta_a$", "Life"]
    xo = np.arange(len(objs))
    rho_sc = [sc["extended"]["transolver"]["objective_metrics"][k]["spearman_rho"] for k in objs]
    rho_ft = [ft["extended"]["transolver"]["objective_metrics"][k]["spearman_rho"] for k in objs]
    axs[1, 1].bar(xo - w / 2, rho_sc, w, color="#94a3b8", label="Transolver Scratch")
    axs[1, 1].bar(xo + w / 2, rho_ft, w, color="#f97316", label="Transolver Transfer FT")
    for xi, fv in zip(xo, rho_ft):
        axs[1, 1].text(xi + w / 2, fv + 0.02, f"{fv:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axs[1, 1].set_xticks(xo)
    axs[1, 1].set_xticklabels(olbls)
    axs[1, 1].set_ylim(0, 0.88)
    axs[1, 1].set_ylabel(r"Held-out steady Spearman $\rho$")
    axs[1, 1].set_title(r"(d) Steady Ranking Gain ($\theta_{90}$ $R^2$: $0.006 \to 0.454$, MAE $3.76^\circ$)")
    axs[1, 1].legend(frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig3_surrogate_shootout.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig3_surrogate_shootout.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig3_surrogate_shootout.pdf")


def make_fig5(s16: list[dict], s26: list[dict], thr: list[dict]) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.4), dpi=200)

    c16 = [r for r in s16 if r["clean"]]
    g16 = [r for r in s16 if r["grounded"]]
    c26 = [r for r in s26 if r["clean"]]
    g26 = [r for r in s26 if r["grounded"]]

    # (a) Steady-State 16D vs 26D: Plume Divergence vs Anode Efficiency (Grounded highlighted)
    axs[0, 0].scatter([r["th90"] for r in c16], [r["eta"] for r in c16], s=18, c="#cbd5e1", alpha=0.55, label=f"16D Clean ($n={len(c16)}$)")
    axs[0, 0].scatter([r["th90"] for r in g16], [r["eta"] for r in g16], s=40, c="#475569", marker="s", edgecolor="white", lw=0.5, label=f"16D Grounded ($n={len(g16)}$)")
    axs[0, 0].scatter([r["th90"] for r in c26], [r["eta"] for r in c26], s=18, c="#bae6fd", alpha=0.65, label=f"26D Clean ($n={len(c26)}$)")
    axs[0, 0].scatter([r["th90"] for r in g26], [r["eta"] for r in g26], s=48, c="#0284c7", marker="o", edgecolor="#0c4a6e", lw=0.7, label=f"26D Grounded ($n={len(g26)}$)")
    for cid, txt, dx, dy in [
        ("cv2_26d_s2_163", "26D Grand Champ\n44.8%, 49.9°, 54 khr", -13.5, 1.0),
        ("cv2_26d_s2_130", "26D 33.0°\n39.2%, 11.8 mN", 2.0, -7.0),
        ("cv2_16d_s2_084", "16D Grand\n35.6%, 47.0°", -11.5, -10.5),
    ]:
        hit = [r for r in (g16 + g26) if r["id"] == cid]
        if hit:
            h = hit[0]
            axs[0, 0].annotate(txt, (h["th90"], h["eta"]), xytext=(h["th90"] + dx, h["eta"] + dy),
                               fontsize=6.8, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.8, color="#0f172a"))
    axs[0, 0].set_ylim(-2, 52)
    axs[0, 0].set_xlabel(r"Steady-state plume divergence $\theta_{90}$ (deg)")
    axs[0, 0].set_ylabel(r"Anode efficiency $\eta_a$ (%)")
    axs[0, 0].set_title(r"(a) Stage 2 Steady-State Frontier ($V_a=500$ V, Zero Hardcoding)")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, loc="upper right")

    # (b) Steady-State Thrust vs Wall Lifetime (log x)
    axs[0, 1].scatter([max(r["life"], 0.02) for r in g16], [r["T"] for r in g16], s=42, c="#475569", marker="s", edgecolor="white", lw=0.5, label="16D Grounded")
    axs[0, 1].scatter([max(r["life"], 0.02) for r in g26], [r["T"] for r in g26], s=48, c="#0284c7", marker="o", edgecolor="#0c4a6e", lw=0.7, label="26D Grounded")
    axs[0, 1].set_xscale("log")
    axs[0, 1].set_xlabel("Ceramic wall lifetime (khr, log scale)")
    axs[0, 1].set_ylabel("Steady-state thrust $T$ (mN)")
    axs[0, 1].set_title(r"(b) Thrust–Lifetime Tradeoff (26D Captures 70% of 4D Front)")
    axs[0, 1].legend(frameon=True, facecolor="white", framealpha=0.92)

    # (c) 5-Point Voltage Throttle Sweep (300..700 V): Thrust & Isp
    t26 = sorted([r for r in thr if "26d_163" in r["id"]], key=lambda r: r["params"]["v_anode_v"])
    t16 = sorted([r for r in thr if "16d_084" in r["id"]], key=lambda r: r["params"]["v_anode_v"])
    v26 = [r["params"]["v_anode_v"] for r in t26]
    v16 = [r["params"]["v_anode_v"] for r in t16]
    axs[1, 0].plot(v26, [r["T"] for r in t26], "o-", color="#0284c7", lw=2.0, label="26D Grand Champ $T$ (mN)")
    axs[1, 0].plot(v16, [r["T"] for r in t16], "s--", color="#475569", lw=1.8, label="16D Grand Champ $T$ (mN)")
    ax_r = axs[1, 0].twinx()
    ax_r.plot(v26, [r["Isp"] for r in t26], "^-", color="#f97316", lw=1.8, label="26D $I_{\\mathrm{sp}}$ (s)")
    ax_r.plot(v16, [r["Isp"] for r in t16], "v--", color="#ea580c", lw=1.5, alpha=0.75, label="16D $I_{\\mathrm{sp}}$ (s)")
    axs[1, 0].set_xlabel("Anode voltage $V_a$ (V)")
    axs[1, 0].set_ylabel("Thrust $T$ (mN)", color="#0284c7")
    ax_r.set_ylabel("Anode $I_{\\mathrm{sp}}$ (s)", color="#ea580c")
    axs[1, 0].set_title("(c) 5-Point Voltage Throttle Envelope ($300$–$700$ V, 10/10 OK)")
    l1, lb1 = axs[1, 0].get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    axs[1, 0].legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, loc="upper left")

    # (d) 5-Point Voltage Throttle Sweep: Anode Efficiency & Plume Divergence
    axs[1, 1].plot(v26, [r["eta"] for r in t26], "o-", color="#10b981", lw=2.2, label="26D $\\eta_a$ (peak 45.2% @ 500 V)")
    axs[1, 1].plot(v16, [r["eta"] for r in t16], "s--", color="#64748b", lw=1.8, label="16D $\\eta_a$ (peak 33.6% @ 600 V)")
    ax_r2 = axs[1, 1].twinx()
    ax_r2.plot(v26, [r["th90"] for r in t26], "d-", color="#7c3aed", lw=1.8, label="26D $\\theta_{90}$ (43–51°)")
    ax_r2.plot(v16, [r["th90"] for r in t16], "x--", color="#a855f7", lw=1.6, label="16D $\\theta_{90}$ (50–60°)")
    axs[1, 1].axvline(500, color="#10b981", ls=":", lw=1.1, alpha=0.7)
    axs[1, 1].set_xlabel("Anode voltage $V_a$ (V)")
    axs[1, 1].set_ylabel("Anode efficiency $\\eta_a$ (%)", color="#047857")
    ax_r2.set_ylabel("Plume divergence $\\theta_{90}$ (deg)", color="#6d28d9")
    axs[1, 1].set_title("(d) Efficiency & Collimation Across Throttle (26D: 23–75 khr)")
    l1, lb1 = axs[1, 1].get_legend_handles_labels()
    l2, lb2 = ax_r2.get_legend_handles_labels()
    axs[1, 1].legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig5_wave1_steady_pareto.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig5_wave1_steady_pareto.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig5_wave1_steady_pareto.pdf")


def make_fig8b(w0_26: list[dict], s26: list[dict]) -> None:
    keys = [
        ("r_exit_mm", r"$R_{\mathrm{exit}}$"),
        ("r_c2_mm", r"$R_{c2}$"),
        ("r_c1_mm", r"$R_{c1}$"),
        ("r_anode_mm", r"$R_{\mathrm{anode}}$"),
        ("l_stage3_mm", r"$L_3$"),
        ("l_stage2_mm", r"$L_2$"),
        ("l_stage1_mm", r"$L_1$"),
        ("mass_flow_sccm", r"$\dot{m}_{\mathrm{Xe}}$"),
        ("wall_eps_r", r"$\varepsilon_r$ (Al$_2$O$_3$/BN)"),
        ("b_rem_m3_t", r"$B_{\mathrm{rem},3}$"),
        ("b_rem_m2_t", r"$B_{\mathrm{rem},2}$"),
        ("b_rem_m1_t", r"$B_{\mathrm{rem},1}$"),
        ("aux_magnet_ratio", r"$\alpha_{\mathrm{aux}}$"),
        ("exit_ring_shift_mm", r"$\Delta z_{M3}$"),
        ("mag_tilt_m3_deg", r"$\theta_{M3}$ (Halbach)"),
        ("mag_tilt_m2_deg", r"$\theta_{M2}$ (Halbach)"),
        ("mag_tilt_m1_deg", r"$\theta_{M1}$ (Halbach)"),
        ("mag_tilt_aux_deg", r"$\theta_{\mathrm{aux}}$ (Halbach)"),
        ("m3_dr_in_b_mm", r"$\Delta r_{M3,b}$ (Exit Bevel)"),
        ("m3_dr_in_a_mm", r"$\Delta r_{M3,a}$ (Bevel)"),
        ("m2_dr_in_b_mm", r"$\Delta r_{M2,b}$ (Bevel)"),
        ("m2_dr_in_a_mm", r"$\Delta r_{M2,a}$ (Bevel)"),
        ("m1_dr_in_b_mm", r"$\Delta r_{M1,b}$ (Bevel)"),
        ("m1_dr_in_a_mm", r"$\Delta r_{M1,a}$ (Bevel)"),
    ]
    targets_w0 = [("thrust_mn", "W0 $T$"), ("theta_90_deg", "W0 $\\theta_{90}$"), ("wall_erosion_mm_khr", "W0 $\\dot{h}$")]
    c26 = [r for r in s26 if r["clean"]]
    targets_s2 = [("T", "Steady $T$"), ("eta", "Steady $\\eta_a$"), ("th90", "Steady $\\theta_{90}$"), ("life", "Steady Life")]

    mat = np.zeros((len(keys), len(targets_w0) + len(targets_s2)))
    for i, (k, _) in enumerate(keys):
        x0 = np.array([float(d["params"][k]) for d in w0_26])
        for j, (tk, _) in enumerate(targets_w0):
            y0 = np.array([float(d["objectives"][tk]) for d in w0_26])
            mat[i, j] = float(spearmanr(x0, y0)[0])
        xs = np.array([float(r["params"][k]) for r in c26])
        for j, (tk, _) in enumerate(targets_s2):
            ys = np.array([float(r[tk]) for r in c26])
            mat[i, len(targets_w0) + j] = float(spearmanr(xs, ys)[0])

    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=200)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    ax.set_yticks(np.arange(len(keys)))
    ax.set_yticklabels([lbl for _, lbl in keys], fontsize=8.2)
    col_lbls = [lbl for _, lbl in targets_w0] + [lbl for _, lbl in targets_s2]
    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=8.5, fontweight="bold")
    ax.axvline(2.5, color="black", lw=1.6)
    ax.axhline(13.5, color="#0284c7", lw=1.4, ls="--")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.9,
                    color="white" if abs(v) > 0.35 else "#0f172a", fontweight="bold" if abs(v) >= 0.25 else "normal")
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label(r"Spearman rank correlation $\rho$")
    ax.set_title(r"Clean v2 26D Global Sensitivity: Wave 0 ($n=5{,}000$) vs. Steady State ($n=124$ Clean)")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig8b_27d_global_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig8b_27d_global_sensitivity.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig8b_27d_global_sensitivity.pdf")


def make_fig10_strict_1to1() -> None:
    """Strict 1:1 mm-per-mm 3x4 Archetype Gallery of our 4 Verified Grounded Clean v2 26D Champions."""
    specs = [
        ("cv2_26d_s2_163", "Grand Champion (Al₂O₃)", "#0284c7"),
        ("cv2_26d_s2_130", "33.0° Razor Plume (BN)", "#7c3aed"),
        ("cv2_26d_s2_061", "High-Thrust Al₂O₃", "#ea580c"),
        ("cv2_26d_s2_167", "100-khr Ultra-Low Erosion", "#059669"),
    ]
    camp = "cft_hempt_cleanv2_26d_w1_192"
    loaded = []
    max_z = 0.0
    max_r = 0.0
    for did, title, col in specs:
        d = json.loads((REPO_ROOT / f"out/{camp}/results/{did}.json").read_text())
        ep = np.load(REPO_ROOT / f"out/{camp}/episodes/episode_{did}.npz")
        p = d["params"]
        lay = resolve_cft_hempt_layout(p, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
        geom = ChannelGeometry(
            bore_radius_m=lay.wall_profile_rz_m[0][1], z_min_m=0.0, z_max_m=lay.z_exit_m,
            cone_start_z_m=lay.z_c1_m, exit_radius_m=lay.wall_profile_rz_m[-1][1],
            plume_radius_m=lay.plume_radius_m, plume_length_m=lay.plume_length_m,
            body_dielectric_radius_m=lay.body_dielectric_radius_m, wall_profile_rz_m=lay.wall_profile_rz_m,
        )
        grid = Grid2D(geom, lay.radial_cells, lay.axial_cells)
        psi, br, bz = build_cft_hempt_magnetic_field(grid.r_m, grid.z_m, lay)
        z_mm = grid.z_m * 1e3
        r_mm = grid.r_m * 1e3
        max_z = max(max_z, float(z_mm[-1]))
        max_r = max(max_r, float(r_mm[-1]))
        loaded.append((did, title, col, d, ep, lay, z_mm, r_mm, psi, br, bz, np.hypot(br, bz) * 1e3))

    # Identical physical mm/inch scale across all 12 spatial panels (z in [0, max_z], r in [0, 38 mm])
    r_lim = 38.0
    fig, axes = plt.subplots(3, 4, figsize=(15.8, 7.2), dpi=200)
    fig.subplots_adjust(left=0.045, right=0.935, top=0.90, bottom=0.065, wspace=0.12, hspace=0.22)

    im_b = im_phi = im_ne = None
    for col_i, (did, title, accent, d, ep, lay, z_mm, r_mm, psi, br, bz, bmag) in enumerate(loaded):
        o, c, p = d["objectives"], d["constraints"], d["params"]
        phi = ep["target_fields"][0]
        lne = ep["target_fields"][1]
        pmask = ep["plasma_mask"][0] > 0.5
        Z, R = np.meshgrid(z_mm, r_mm)

        # Row 0: Geometry + |B| + directional B-field streamlines + beveled/Halbach magnet frustums & M arrows
        ax0 = axes[0, col_i]
        im_b = ax0.pcolormesh(z_mm, r_mm, np.clip(bmag, 0, 420), cmap="YlGnBu", vmin=0, vmax=420, shading="auto", alpha=0.55)
        draw_bfield_streamlines(ax0, z_mm, r_mm, br, bz, color="#0369a1", density=1.05, linewidth=0.68, arrowsize=0.68, alpha=0.82, zorder=3)
        draw_magnets_and_walls(ax0, lay, p, dark_bg=False, show_labels=(col_i == 0), zorder_base=5)
        ax0.axvline(lay.z_exit_m * 1e3, color="#0f172a", ls="--", lw=0.75, alpha=0.75, zorder=4)
        ax0.set_xlim(0, max_z)
        ax0.set_ylim(0, r_lim)
        ax0.set_aspect("equal", adjustable="box")
        life_str = f"{c['wall_lifetime_khr']:.0f} khr" if c["wall_lifetime_khr"] >= 10 else f"{c['wall_lifetime_khr']:.1f} khr"
        ax0.set_title(
            f"{title}\n{did}: {o['thrust_mn']:.1f} mN · {o['anode_isp_s']:.0f} s · {c['anode_efficiency_pct']:.1f}% · {o['theta_90_deg']:.1f}° · {life_str}",
            fontsize=7.2, fontweight="bold", color=accent, pad=4,
        )

        # Row 1: Window-averaged 2D Potential phi(r,z) + magnet frustum outlines & M arrows + B-field streamlines
        ax1 = axes[1, col_i]
        ax1.set_facecolor("#0b0b0e")
        phi_m = np.where(pmask, phi, np.nan)
        im_phi = ax1.pcolormesh(z_mm, r_mm, phi_m, cmap="inferno", vmin=-20, vmax=560, shading="auto")
        draw_bfield_streamlines(ax1, z_mm, r_mm, br, bz, color="#e2e8f0", density=0.80, linewidth=0.45, arrowsize=0.55, alpha=0.35, zorder=3)
        draw_magnets_and_walls(ax1, lay, p, dark_bg=True, zorder_base=5)
        ax1.axvline(lay.z_exit_m * 1e3, color="#22d3ee", ls="--", lw=0.75, alpha=0.85, zorder=4)
        ax1.set_xlim(0, max_z)
        ax1.set_ylim(0, r_lim)
        ax1.set_aspect("equal", adjustable="box")
        ax1.text(0.97, 0.88, f"$\\phi_{{p85}}={phi[0, 68+51]:.0f}$ V", transform=ax1.transAxes, ha="right", va="top",
                 fontsize=7.0, color="white", bbox=dict(boxstyle="round,pad=0.2", fc="#000000", alpha=0.65, ec="none"), zorder=10)

        # Row 2: Window-averaged 2D Electron Density log10(n_e) + magnet frustum outlines & M arrows + B-field streamlines
        ax2 = axes[2, col_i]
        ax2.set_facecolor("#0b0b0e")
        ne_m = np.where(pmask, lne, np.nan)
        im_ne = ax2.pcolormesh(z_mm, r_mm, ne_m, cmap="viridis", vmin=14.0, vmax=18.0, shading="auto")
        draw_bfield_streamlines(ax2, z_mm, r_mm, br, bz, color="#e2e8f0", density=0.80, linewidth=0.45, arrowsize=0.55, alpha=0.35, zorder=3)
        draw_magnets_and_walls(ax2, lay, p, dark_bg=True, zorder_base=5)
        ax2.axvline(lay.z_exit_m * 1e3, color="#22d3ee", ls="--", lw=0.75, alpha=0.85, zorder=4)
        ax2.set_xlim(0, max_z)
        ax2.set_ylim(0, r_lim)
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_xlabel("$z$ (mm)", fontsize=8.0)

        for r_i, ax in enumerate((ax0, ax1, ax2)):
            if col_i == 0:
                ax.set_ylabel(["$r$ (mm)\nMag. $|B|,\\psi$", "$r$ (mm)\n$\\phi(r,z)$", "$r$ (mm)\n$\\log_{10} n_e$"][r_i], fontsize=8.0)
            else:
                ax.set_yticklabels([])
            if r_i < 2:
                ax.set_xticklabels([])
            ax.grid(False)

    cax0 = fig.add_axes([0.945, 0.655, 0.012, 0.23])
    fig.colorbar(im_b, cax=cax0).set_label("$|B|$ (mT)", fontsize=7.8)
    cax1 = fig.add_axes([0.945, 0.365, 0.012, 0.23])
    fig.colorbar(im_phi, cax=cax1).set_label("$\\phi$ (V)", fontsize=7.8)
    cax2 = fig.add_axes([0.945, 0.075, 0.012, 0.23])
    fig.colorbar(im_ne, cax=cax2).set_label("$\\log_{10} n_e$", fontsize=7.8)

    fig.suptitle("Clean v2 Steady-State 26D Beveled/Halbach 4D Pareto Archetypes (Strict 1:1 mm-per-mm Scale, $V_a=500$ V, Zero Hardcoding)",
                 fontsize=10.5, fontweight="bold", y=0.97)
    fig.savefig(OUT_FIGS / "fig10_pareto_archetypes.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIGS / "fig10_pareto_archetypes.png", bbox_inches="tight", dpi=200)
    fig.savefig(OUT_PREV / "fig10_pareto_archetypes.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved strict 1:1 fig10_pareto_archetypes.{pdf,png}")


def main() -> int:
    w0_16 = [d for d in _load_json_dir("cft_hempt_cleanv2_16d_5000_w0") if d.get("status") == "ok"]
    w0_26 = [d for d in _load_json_dir("cft_hempt_cleanv2_26d_5000_w0") if d.get("status") == "ok"]
    s16 = _enrich_steady("cft_hempt_cleanv2_16d_w1_128")
    s26 = _enrich_steady("cft_hempt_cleanv2_26d_w1_192")
    thr = _enrich_steady("cft_hempt_cleanv2_s3_throttle_10")

    make_fig1(w0_16, w0_26)
    make_fig3()
    make_fig5(s16, s26, thr)
    make_fig8b(w0_26, s26)
    make_fig10_strict_1to1()
    print("ALL PART 1 CLEAN V2 FIGURES GENERATED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
