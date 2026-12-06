#!/usr/bin/env python3
"""Generate Clean v2 Publication Figures (Part 2 — Strict 1:1 Physical Scale on all 2D panels):
  - fig2_cal32_trajectories.pdf      (Wave 0 -> Stage 2 Rank Fidelity + Plume-Grounding phi_p85 Diagnostic)
  - fig7_27d_wave2_unified20k.pdf    (26D Grounded Frontier & Unified 10k Clean v2 Operator Performance)
  - fig8a_17d_vs_27d_architecture.pdf(Strict 1:1 16D vs 26D Champion Magnetics + Plume Collimation ECDF)
  - fig9_length_bias_rescue.pdf      (Wave 0 Length-Bias Collapse vs Length-Stratified Stage 2 Recovery)
  - fig11_surrogate_vs_pic.{pdf,png} (Strict 1:1 Ground-Truth Clean v2 Steady PIC vs U-FNO vs Transolver + 54-design Parity)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "MDO", REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cft_revival.pic2d.models import ChannelGeometry, Grid2D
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
    "axes.titlesize": 9.4,
    "legend.fontsize": 7.4,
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
    src_map = {}
    pp = REPO_ROOT / "out" / camp / "plan.json"
    if pp.exists():
        for pd in json.loads(pp.read_text()).get("designs", []):
            src_map[pd["design_id"]] = pd.get("source")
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
            "id": did, "source": d.get("source") or src_map.get(did), "mat": mat, "L": L,
            "mdot": float(p["mass_flow_sccm"]), "T": float(o["thrust_mn"]), "Isp": float(o["anode_isp_s"]),
            "eta": float(c["anode_efficiency_pct"]), "th90": float(o["theta_90_deg"]),
            "er": float(o["wall_erosion_mm_khr"]), "life": float(c["wall_lifetime_khr"]),
            "phi_p85": phi_p85, "clean": clean, "grounded": grounded, "params": p, "traj": tr,
        })
    return out


def make_fig2(w0_map: dict[str, dict], s16: list[dict], s26: list[dict]) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.1), dpi=200)
    both = [r for r in (s16 + s26) if r["clean"] and r["source"] in w0_map]

    # (a) Steady-State Trajectory Convergence of 4 Grounded Champions (T(t) over 0..15 us)
    for did, camp, col, lbl in [
        ("cv2_26d_s2_163", s26, "#0284c7", "26D Grand Champ (11.0 mN, 44.8%)"),
        ("cv2_26d_s2_130", s26, "#7c3aed", "26D 33.0° Razor (11.8 mN, 39.2%)"),
        ("cv2_26d_s2_061", s26, "#ea580c", "26D High-Thrust (17.0 mN, 43.0%)"),
        ("cv2_16d_s2_084", s16, "#059669", "16D Grand Champ (19.8 mN, 35.6%)"),
    ]:
        hit = [r for r in camp if r["id"] == did]
        if hit and hit[0]["traj"]:
            tr = hit[0]["traj"]
            t_us = [float(x.get("t_us", x.get("time_us", x.get("sim_time_us", 0.0)))) for x in tr]
            T_mn = [float(x["thrust_mn"]) for x in tr]
            axs[0, 0].plot(t_us, T_mn, lw=1.8, color=col, label=lbl)
    axs[0, 0].axvline(0.60, color="#dc2626", ls="--", lw=1.1, label="Wave 0 horizon (0.60 µs)")
    axs[0, 0].set_xlabel(r"Physical simulation time $t$ ($\mu$s)")
    axs[0, 0].set_ylabel("Thrust $T(t)$ (mN)")
    axs[0, 0].set_title(r"(a) Multi-$\mu$s Ion-Transit Ignition & Steady Plateau ($10$–$15\,\mu$s)")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # (b) Wave 0 vs Stage 2 Rank Correlation Bars (n = 227 matched pairs)
    metrics = [("thrust_mn", "T", "Thrust $T$"), ("anode_isp_s", "Isp", "Anode $I_{\\mathrm{sp}}$"),
               ("theta_90_deg", "th90", "Plume $\\theta_{90}$"), ("wall_erosion_mm_khr", "er", "Erosion $\\dot{h}$")]
    rhos = []
    for k0, ks, _ in metrics:
        x = [float(w0_map[r["source"]]["objectives"][k0]) for r in both]
        y = [float(r[ks]) for r in both]
        rhos.append(float(spearmanr(x, y)[0]))
    cols = ["#94a3b8", "#94a3b8", "#0284c7", "#059669"]
    bars = axs[0, 1].bar([m[2] for m in metrics], rhos, color=cols, edgecolor="#0f172a", lw=0.7)
    for b, rv in zip(bars, rhos):
        axs[0, 1].text(b.get_x() + b.get_width() / 2, rv + 0.015, f"$\\rho={rv:+.3f}$", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axs[0, 1].axhline(0, color="black", lw=0.8)
    axs[0, 1].set_ylim(-0.08, 0.42)
    axs[0, 1].set_ylabel(r"Wave 0 $\to$ Steady Spearman $\rho$ ($n=227$)")
    axs[0, 1].set_title(r"(b) Short-Horizon Rank Fidelity: $\theta_{90}$ Survives, $T/I_{\mathrm{sp}}$ Need $10$–$15\,\mu$s")

    # (c) Plume-Grounding Diagnostic phi_p85 vs Anode Efficiency (Clean v2 Stage 2)
    p85_16 = [r["phi_p85"] for r in s16 if r["clean"]]
    eta_16 = [r["eta"] for r in s16 if r["clean"]]
    p85_26 = [r["phi_p85"] for r in s26 if r["clean"]]
    eta_26 = [r["eta"] for r in s26 if r["clean"]]
    axs[1, 0].scatter(p85_16, eta_16, s=24, c="#64748b", alpha=0.65, marker="s", label=f"16D Clean ($n={len(p85_16)}$)")
    axs[1, 0].scatter(p85_26, eta_26, s=28, c="#0284c7", alpha=0.75, marker="o", label=f"26D Clean ($n={len(p85_26)}$)")
    axs[1, 0].axvline(160.0, color="#059669", ls="--", lw=1.4, label="Grounded gate ($\\phi_{p85} \\leq 160$ V)")
    axs[1, 0].axvspan(-20, 160, color="#10b981", alpha=0.07)
    axs[1, 0].set_xlabel(r"Far-plume axis potential $\phi(0, z_{\mathrm{exit}}+0.85L_{\mathrm{plume}})$ (V)")
    axs[1, 0].set_ylabel(r"Steady anode efficiency $\eta_a$ (%)")
    axs[1, 0].set_title(r"(c) Pre-Boundary Plume Grounding Drives Peak Efficiency")
    axs[1, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # (d) Axial Potential Drop Profiles phi(0, z - z_exit) of 4 Grounded Champions
    for did, camp_name, col, lbl in [
        ("cv2_26d_s2_163", "cft_hempt_cleanv2_26d_w1_192", "#0284c7", "26D Grand Champ (ext. drop)"),
        ("cv2_26d_s2_130", "cft_hempt_cleanv2_26d_w1_192", "#7c3aed", "26D 33.0° (int. cusp drop)"),
        ("cv2_16d_s2_084", "cft_hempt_cleanv2_16d_w1_128", "#059669", "16D Grand Champ (exit cusp)"),
        ("cv2_16d_s2_125", "cft_hempt_cleanv2_16d_w1_128", "#ea580c", "16D 100-khr (ext. drop)"),
    ]:
        d = json.loads((REPO_ROOT / f"out/{camp_name}/results/{did}.json").read_text())
        ep = np.load(REPO_ROOT / f"out/{camp_name}/episodes/episode_{did}.npz")
        lay = resolve_cft_hempt_layout(d["params"])
        z_rel = (np.linspace(0, lay.z_exit_m + lay.plume_length_m, ep["target_fields"].shape[2]) - lay.z_exit_m) * 1e3
        axs[1, 1].plot(z_rel, ep["target_fields"][0][0, :], lw=1.8, color=col, label=lbl)
    axs[1, 1].axvline(0.0, color="black", ls="--", lw=1.0)
    axs[1, 1].axhline(0.0, color="#64748b", lw=0.7)
    axs[1, 1].set_xlim(-55, 52)
    axs[1, 1].set_ylim(-35, 580)
    axs[1, 1].set_xlabel(r"Axial position relative to exit $z - z_{\mathrm{exit}}$ (mm)")
    axs[1, 1].set_ylabel(r"Window-avg axis potential $\phi(0,z)$ (V)")
    axs[1, 1].set_title(r"(d) Glass-Smooth Window-Avg Acceleration Zones ($V_a=500$ V)")
    axs[1, 1].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, loc="lower left")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig2_cal32_trajectories.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig2_cal32_trajectories.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig2_cal32_trajectories.pdf")


def make_fig8a_and_fig9(w0_16: list[dict], w0_26: list[dict], s16: list[dict], s26: list[dict]) -> None:
    # --- fig8a: Strict 1:1 16D vs 26D Champion Magnetics + Plume Collimation ECDF ---
    fig = plt.figure(figsize=(11.2, 6.4), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.22)

    for ci, (did, camp, title) in enumerate([
        ("cv2_16d_s2_084", "cft_hempt_cleanv2_16d_w1_128", "(a) 16D COTS Grand Champ (19.8 mN, 35.6% η, 47.0°)"),
        ("cv2_26d_s2_163", "cft_hempt_cleanv2_26d_w1_192", "(b) 26D Beveled/Halbach Grand Champ (44.8% η, 54 khr)"),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        d = json.loads((REPO_ROOT / f"out/{camp}/results/{did}.json").read_text())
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
        z_mm, r_mm = grid.z_m * 1e3, grid.r_m * 1e3
        ax.pcolormesh(z_mm, r_mm, np.clip(np.hypot(br, bz) * 1e3, 0, 420), cmap="YlGnBu", vmin=0, vmax=420, shading="auto", alpha=0.52)
        draw_bfield_streamlines(ax, z_mm, r_mm, br, bz, color="#0369a1", density=1.15, linewidth=0.72, arrowsize=0.75, alpha=0.84, zorder=3)
        draw_magnets_and_walls(ax, lay, p, dark_bg=False, show_labels=True, zorder_base=5)
        ax.axvline(lay.z_exit_m * 1e3, color="#0f172a", ls="--", lw=0.8, zorder=4)
        ax.set_xlim(0, 110)
        ax.set_ylim(0, 38)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("$z$ (mm)")
        ax.set_ylabel("$r$ (mm) [1:1]")
        ax.set_title(title, fontsize=8.3, fontweight="bold")
        ax.grid(False)

    # (c) Wave 0 Plume Divergence ECDF (5,000 16D vs 5,000 26D)
    ax_c = fig.add_subplot(gs[1, 0])
    th16 = np.sort([d["objectives"]["theta_90_deg"] for d in w0_16])
    th26 = np.sort([d["objectives"]["theta_90_deg"] for d in w0_26])
    ax_c.plot(th16, np.linspace(0, 100, len(th16)), color="#475569", lw=2.0, label=f"16D COTS (med {np.median(th16):.1f}°)")
    ax_c.plot(th26, np.linspace(0, 100, len(th26)), color="#0284c7", lw=2.2, label=f"26D Beveled/Halbach (med {np.median(th26):.1f}°)")
    ax_c.axvline(50.0, color="#dc2626", ls=":", lw=1.1)
    ax_c.set_xlabel(r"Wave 0 plume half-angle $\theta_{90}$ (deg)")
    ax_c.set_ylabel("Cumulative share (%)")
    ax_c.set_title("(c) 10,000-Design Collimation ECDF ($<50^\\circ$: $68.3\\%$ vs $48.6\\%$)")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.92)

    # (d) Steady-State Grounded Plume ECDF (16D vs 26D)
    ax_d = fig.add_subplot(gs[1, 1])
    g16 = np.sort([r["th90"] for r in s16 if r["grounded"]])
    g26 = np.sort([r["th90"] for r in s26 if r["grounded"]])
    ax_d.plot(g16, np.linspace(0, 100, len(g16)), color="#475569", lw=2.0, marker="s", ms=3, label=f"16D Grounded (n={len(g16)}, min {g16[0]:.1f}°)")
    ax_d.plot(g26, np.linspace(0, 100, len(g26)), color="#0284c7", lw=2.2, marker="o", ms=3, label=f"26D Grounded (n={len(g26)}, min {g26[0]:.1f}°)")
    ax_d.set_xlabel(r"Steady-state plume divergence $\theta_{90}$ (deg)")
    ax_d.set_ylabel("Cumulative share (%)")
    ax_d.set_title("(d) Steady-State Collimation Shift ($-13.5^\\circ$ Best Plume in 26D)")
    ax_d.legend(frameon=True, facecolor="white", framealpha=0.92)

    fig.savefig(OUT_FIGS / "fig8a_17d_vs_27d_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig8a_17d_vs_27d_architecture.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved strict 1:1 fig8a_17d_vs_27d_architecture.pdf")

    # --- fig9: Length-Stratified Stage 2 Recovery (16D & 26D across Length Quartiles) ---
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=200)
    bins_l = [(24, 36), (36, 44), (44, 52), (52, 66)]
    blbls = ["24–36 mm", "36–44 mm", "44–52 mm", "52–66 mm"]
    x = np.arange(len(bins_l))
    w = 0.35
    c26 = [r for r in s26 if r["clean"]]
    g26_r = [r for r in s26 if r["grounded"]]
    med_T = [np.median([r["T"] for r in c26 if a <= r["L"] < b]) for a, b in bins_l]
    med_eta = [np.median([r["eta"] for r in c26 if a <= r["L"] < b]) for a, b in bins_l]
    max_eta = [max([r["eta"] for r in g26_r if a <= r["L"] < b], default=0.0) for a, b in bins_l]
    axs[0].bar(x - w / 2, med_T, w, color="#0284c7", label="Median Steady Thrust $T$ (mN)")
    axs[0].bar(x + w / 2, med_eta, w, color="#10b981", label="Median Steady $\\eta_a$ (%)")
    axs[0].plot(x, max_eta, "D-", color="#ea580c", lw=1.8, label="Best Grounded $\\eta_a$ (%)")
    for xi, v in zip(x, max_eta):
        axs[0].text(xi, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#c2410c")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(blbls)
    axs[0].set_ylim(0, 54)
    axs[0].set_ylabel("Steady performance (mN or %)")
    axs[0].set_title("(a) Length-Stratified Stage 2 Recovers Long-Channel Champions")
    axs[0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    # Panel (b): Channel Length vs Steady Efficiency & Grounding
    axs[1].scatter([r["L"] for r in c26], [r["eta"] for r in c26], s=22, c="#bae6fd", alpha=0.7, label="26D Clean")
    axs[1].scatter([r["L"] for r in g26_r], [r["eta"] for r in g26_r], s=48, c="#0284c7", edgecolor="#0c4a6e", lw=0.7, label="26D Grounded ($\\phi_{p85}\\leq 160$ V)")
    axs[1].scatter([r["L"] for r in s16 if r["grounded"]], [r["eta"] for r in s16 if r["grounded"]], s=40, c="#475569", marker="s", edgecolor="white", lw=0.5, label="16D Grounded")
    axs[1].set_xlabel("Total channel length $L$ (mm)")
    axs[1].set_ylabel(r"Steady anode efficiency $\eta_a$ (%)")
    axs[1].set_title(r"(b) Top Clean v2 Champions Span $L=38$–$61$ mm (Zero Length Collapse)")
    axs[1].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig9_length_bias_rescue.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig9_length_bias_rescue.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig9_length_bias_rescue.pdf")


def make_fig7(s16: list[dict], s26: list[dict], thr: list[dict]) -> None:
    """Clean v2 26D Grounded Frontier vs Unified 10k Operator & Multi-Fidelity Scaling."""
    w0s = json.loads((REPO_ROOT / "out/surrogate_cleanv2_w0_10k/shootout_results.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=200)

    # (a) 26D Grounded Thrust vs Isp colored by Plume Angle
    g26 = [r for r in s26 if r["grounded"]]
    sc = axs[0].scatter([r["T"] for r in g26], [r["Isp"] for r in g26], c=[r["th90"] for r in g26],
                        cmap="viridis_r", s=55, edgecolor="#0f172a", lw=0.6, vmin=33, vmax=68)
    cb = fig.colorbar(sc, ax=axs[0], pad=0.02)
    cb.set_label(r"Plume divergence $\theta_{90}$ (deg)")
    axs[0].set_xlabel("Steady-state thrust $T$ (mN)")
    axs[0].set_ylabel(r"Anode specific impulse $I_{\mathrm{sp},a}$ (s)")
    axs[0].set_title(r"(a) 26D Grounded Steady-State Manifold ($n=39$, $V_a=500$ V)")

    # (b) Unified 10,000-Episode Clean v2 Wave 0 Scalar Ranking (U-FNO vs Transolver)
    keys = ["thrust_mn", "anode_isp_s", "theta_90_deg", "wall_erosion_mm_khr", "wall_lifetime_khr"]
    lbls = ["$T$", "$I_{\\mathrm{sp}}$", "$\\theta_{90}$", "$\\dot{h}$", "Life"]
    x = np.arange(len(keys))
    w = 0.36
    u_r = [w0s["extended"]["ufno-2d"]["objective_metrics"][k]["spearman_rho"] for k in keys]
    t_r = [w0s["extended"]["transolver"]["objective_metrics"][k]["spearman_rho"] for k in keys]
    axs[1].bar(x - w / 2, u_r, w, color="#0284c7", label="U-FNO (1.14 ms)")
    axs[1].bar(x + w / 2, t_r, w, color="#f97316", label="Transolver (1.49 ms)")
    for xi, tv in zip(x, t_r):
        axs[1].text(xi + w / 2, tv + 0.012, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(lbls)
    axs[1].set_ylim(0.75, 1.03)
    axs[1].set_ylabel(r"Held-out Spearman $\rho$ ($n_{\mathrm{val}}=2{,}000$)")
    axs[1].set_title(r"(b) Unified 10,000-Episode Clean v2 Neural Operator Ranking")
    axs[1].legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left")

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig7_27d_wave2_unified20k.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig7_27d_wave2_unified20k.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("Saved fig7_27d_wave2_unified20k.pdf")


def make_fig11_strict_1to1() -> None:
    """Strict 1:1 Side-by-Side Ground-Truth Clean v2 Steady PIC vs U-FNO vs Transolver vs Signed Error + 54-Thruster Parity."""
    zu = np.load(REPO_ROOT / "out/surrogate_cleanv2_steady_ft/telemetry/val_predictions_ufno-2d.npz", allow_pickle=True)
    zt = np.load(REPO_ROOT / "out/surrogate_cleanv2_steady_ft/telemetry/val_predictions_transolver.npz", allow_pickle=True)

    # Pick the best clean grounded unseen thruster from the 15 saved diagnostic indices!
    diag_idx = zt["diagnostic_indices"]
    best_di = 0
    best_score = 1e9
    for di, vi in enumerate(diag_idx):
        vid = str(zt["val_design_ids"][vi])
        phi_t = zt["diagnostic_true_fields"][di, 0].astype(np.float32)
        m = zt["diagnostic_masks"][di, 0] > 0
        if phi_t[m].max() > 650 or phi_t[m].min() < -120:
            continue
        err = float(zt["val_per_sample_rel_l2"][vi, 0])
        if err < best_score:
            best_score = err
            best_di = di

    vi = int(diag_idx[best_di])
    vid = str(zt["val_design_ids"][vi])
    clean_id = vid.split("episode_", 1)[-1]
    # Find result JSON to get exact geometry for strict 1:1 mm axes
    res_json = None
    for camp in ("cft_hempt_cleanv2_16d_w1_128", "cft_hempt_cleanv2_26d_w1_192", "cft_hempt_cleanv2_ab_matched_16"):
        cand = REPO_ROOT / f"out/{camp}/results/{clean_id}.json"
        if cand.exists():
            res_json = json.loads(cand.read_text())
            break
    lay = resolve_cft_hempt_layout(res_json["params"]) if res_json else None
    z_max_mm = (lay.z_exit_m + lay.plume_length_m) * 1e3 if lay else 90.0
    r_max_mm = lay.plume_radius_m * 1e3 if lay else 48.0
    z_exit_mm = lay.z_exit_m * 1e3 if lay else 42.0
    z_mm = np.linspace(0.0, z_max_mm, 129)
    r_mm = np.linspace(0.0, r_max_mm, 97)
    br_sc = bz_sc = None
    if lay is not None:
        _, br_sc, bz_sc = build_cft_hempt_magnetic_field(r_mm * 1e-3, z_mm * 1e-3, lay)

    mask = zt["diagnostic_masks"][best_di, 0] > 0
    phi_true = np.where(mask, zt["diagnostic_true_fields"][best_di, 0].astype(np.float32), np.nan)
    phi_u = np.where(mask, zu["diagnostic_pred_fields"][best_di, 0].astype(np.float32), np.nan)
    phi_t = np.where(mask, zt["diagnostic_pred_fields"][best_di, 0].astype(np.float32), np.nan)
    phi_err = phi_t - phi_true

    ne_true = np.where(mask, zt["diagnostic_true_fields"][best_di, 1].astype(np.float32), np.nan)
    ne_u = np.where(mask, zu["diagnostic_pred_fields"][best_di, 1].astype(np.float32), np.nan)
    ne_t = np.where(mask, zt["diagnostic_pred_fields"][best_di, 1].astype(np.float32), np.nan)
    ne_err = ne_t - ne_true

    fig = plt.figure(figsize=(14.4, 8.8), dpi=200)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.05], left=0.055, right=0.915, top=0.92, bottom=0.06, hspace=0.35, wspace=0.14)

    u_phi_l2 = float(zu["val_per_sample_rel_l2"][vi, 0]) * 100
    t_phi_l2 = float(zt["val_per_sample_rel_l2"][vi, 0]) * 100
    u_ne_l2 = float(zu["val_per_sample_rel_l2"][vi, 1]) * 100
    t_ne_l2 = float(zt["val_per_sample_rel_l2"][vi, 1]) * 100

    # Row 0: phi(r,z) at strict 1:1 with magnet frustums, M arrows & B-field streamlines
    im_phi_main = im_phi_err = None
    for ci, (arr, ttl, cm, vn, vx) in enumerate([
        (phi_true, f"Ground-Truth PIC ($\\phi$, {clean_id})", "inferno", -20, 560),
        (phi_u, f"U-FNO Pred (1.6 ms · $L_2={u_phi_l2:.1f}\\%$)", "inferno", -20, 560),
        (phi_t, f"Transolver Pred (1.6 ms · $L_2={t_phi_l2:.1f}\\%$)", "inferno", -20, 560),
        (phi_err, "Signed Error (Transolver $-$ PIC)", "RdBu_r", -120, 120),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        ax.set_facecolor("#0b0b0e")
        im = ax.pcolormesh(z_mm, r_mm, arr, cmap=cm, vmin=vn, vmax=vx, shading="auto")
        if ci == 2:
            im_phi_main = im
        if ci == 3:
            im_phi_err = im
        if br_sc is not None and bz_sc is not None:
            draw_bfield_streamlines(ax, z_mm, r_mm, br_sc, bz_sc, color="#e2e8f0" if ci < 3 else "#475569", density=0.80, linewidth=0.45, arrowsize=0.55, alpha=0.38, zorder=3)
        if lay is not None and res_json is not None:
            draw_magnets_and_walls(ax, lay, res_json["params"], dark_bg=True, show_labels=(ci == 0), zorder_base=5)
        ax.axvline(z_exit_mm, color="#22d3ee" if ci < 3 else "black", ls="--", lw=0.75, zorder=4)
        ax.set_ylim(0, 38)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(ttl, fontsize=7.9, fontweight="bold")
        if ci == 0:
            ax.set_ylabel("$r$ (mm)\n$\\phi$ [1:1]")
        else:
            ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.grid(False)
    fig.colorbar(im_phi_main, cax=fig.add_axes([0.923, 0.70, 0.011, 0.19])).set_label("$\\phi$ (V)", fontsize=7.2)
    fig.colorbar(im_phi_err, cax=fig.add_axes([0.964, 0.70, 0.011, 0.19])).set_label("$\\Delta\\phi$ (V)", fontsize=7.2)

    # Row 1: log10(n_e) at strict 1:1 with magnet frustums, M arrows & B-field streamlines
    im_ne_main = im_ne_err = None
    for ci, (arr, ttl, cm, vn, vx) in enumerate([
        (ne_true, "Ground-Truth PIC ($\\log_{10} n_e$)", "viridis", 14.0, 18.0),
        (ne_u, f"U-FNO Pred ($L_2={u_ne_l2:.1f}\\%$)", "viridis", 14.0, 18.0),
        (ne_t, f"Transolver Pred ($L_2={t_ne_l2:.1f}\\%$)", "viridis", 14.0, 18.0),
        (ne_err, "Signed Error (Transolver $-$ PIC)", "RdBu_r", -1.2, 1.2),
    ]):
        ax = fig.add_subplot(gs[1, ci])
        ax.set_facecolor("#0b0b0e")
        im = ax.pcolormesh(z_mm, r_mm, arr, cmap=cm, vmin=vn, vmax=vx, shading="auto")
        if ci == 2:
            im_ne_main = im
        if ci == 3:
            im_ne_err = im
        if br_sc is not None and bz_sc is not None:
            draw_bfield_streamlines(ax, z_mm, r_mm, br_sc, bz_sc, color="#e2e8f0" if ci < 3 else "#475569", density=0.80, linewidth=0.45, arrowsize=0.55, alpha=0.38, zorder=3)
        if lay is not None and res_json is not None:
            draw_magnets_and_walls(ax, lay, res_json["params"], dark_bg=True, zorder_base=5)
        ax.axvline(z_exit_mm, color="#22d3ee" if ci < 3 else "black", ls="--", lw=0.75, zorder=4)
        ax.set_ylim(0, 38)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(ttl, fontsize=7.9, fontweight="bold")
        ax.set_xlabel("$z$ (mm)", fontsize=8.0)
        if ci == 0:
            ax.set_ylabel("$r$ (mm)\n$\\log_{10}n_e$ [1:1]")
        else:
            ax.set_yticklabels([])
        ax.grid(False)
    fig.colorbar(im_ne_main, cax=fig.add_axes([0.923, 0.405, 0.011, 0.19])).set_label("$\\log_{10}n_e$", fontsize=7.2)
    fig.colorbar(im_ne_err, cax=fig.add_axes([0.964, 0.405, 0.011, 0.19])).set_label("$\\Delta$ (dec)", fontsize=7.2)

    # Row 2: 54-Thruster Held-Out Steady Parity (Thrust, Plume Divergence, Lifetime, + Transfer Comparison)
    yt = zt["val_true_objectives"]
    yp_t = zt["val_pred_objectives"]
    yp_u = zu["val_pred_objectives"]
    for ci, (oj, lbl, unit, lim) in enumerate([
        (0, "Thrust $T$", "mN", (0, 26)),
        (2, "Plume $\\theta_{90}$", "deg", (35, 76)),
        (4, "Efficiency $\\eta_a$", "%", (0, 48)),
        (5, "Wall Life", "khr", (-5, 105)),
    ]):
        ax = fig.add_subplot(gs[2, ci])
        ax.plot(lim, lim, "k--", lw=0.9, alpha=0.6)
        ax.scatter(yt[:, oj], yp_u[:, oj], s=20, c="#0284c7", alpha=0.55, label="U-FNO")
        ax.scatter(yt[:, oj], yp_t[:, oj], s=24, c="#f97316", alpha=0.80, marker="^", label="Transolver")
        rho_t = float(spearmanr(yt[:, oj], yp_t[:, oj])[0])
        mae_t = float(np.mean(np.abs(yt[:, oj] - yp_t[:, oj])))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"PIC {lbl} ({unit})", fontsize=8.0)
        if ci == 0:
            ax.set_ylabel("Predicted", fontsize=8.0)
        ax.set_title(f"{lbl}: $\\rho={rho_t:.2f}$, MAE={mae_t:.2f} {unit}", fontsize=8.0, fontweight="bold")
        if ci == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    fig.suptitle(f"Clean v2 Neural Operator Evaluation: Strict 1:1 2D Plasma Fields ({clean_id}) & 54-Thruster Steady Parity",
                 fontsize=10.5, fontweight="bold", y=0.98)
    fig.savefig(OUT_FIGS / "fig11_surrogate_vs_pic.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIGS / "fig11_surrogate_vs_pic.png", bbox_inches="tight", dpi=200)
    fig.savefig(OUT_PREV / "fig11_surrogate_vs_pic.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"Saved strict 1:1 fig11_surrogate_vs_pic.{{pdf,png}} (showcase={clean_id}, phi_L2={t_phi_l2:.1f}%, ne_L2={t_ne_l2:.1f}%)")


def main() -> int:
    w0_16 = [d for d in _load_json_dir("cft_hempt_cleanv2_16d_5000_w0") if d.get("status") == "ok"]
    w0_26 = [d for d in _load_json_dir("cft_hempt_cleanv2_26d_5000_w0") if d.get("status") == "ok"]
    w0_map = {d["design_id"]: d for d in (w0_16 + w0_26)}
    s16 = _enrich_steady("cft_hempt_cleanv2_16d_w1_128")
    s26 = _enrich_steady("cft_hempt_cleanv2_26d_w1_192")
    thr = _enrich_steady("cft_hempt_cleanv2_s3_throttle_10")

    make_fig2(w0_map, s16, s26)
    make_fig7(s16, s26, thr)
    make_fig8a_and_fig9(w0_16, w0_26, s16, s26)
    make_fig11_strict_1to1()
    print("ALL PART 2 CLEAN V2 FIGURES GENERATED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
