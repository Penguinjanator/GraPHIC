#!/usr/bin/env python3
"""Generate Clean v2 Publication Figures (Part 3 — Final Verification & Causal A/B):
  - fig4_verification_studies.pdf  (Stage 3A 0.50->0.33->0.25 mm Mesh Convergence + Stage 3D 3/3 3D3V Azimuthal Sign-Off with Magnet Frustums & B-Field Direction)
  - fig6_stage4_ab_transfer.pdf    (Causal Matched-Bore 26D vs 16D COTS Grand-Champion A/B + Multi-Fidelity Transfer Learning Epoch Curves)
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
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "MDO", REPO_ROOT / "modern" / "src", REPO_ROOT / "modern", REPO_ROOT / "MDO/paper"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cleanv2_plot_helpers import draw_bfield_streamlines, draw_magnets_and_walls
from problems.cft_hempt import build_cft_hempt_magnetic_field, resolve_cft_hempt_layout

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


def make_fig4() -> None:
    """Stage 3A Fine-Grid Convergence + Stage 3D 3/3 Full 3D3V Azimuthal PIC Sign-Off (alpha=0)."""
    # Collect all completed 0.33mm & 0.25mm runs from finegrid_8 + rescue_dt35
    fg_map: dict[str, dict[str, Any]] = {}
    for camp in ("cft_hempt_cleanv2_s3_finegrid_8", "cft_hempt_cleanv2_s3_rescue_dt35"):
        rdir = REPO_ROOT / f"out/{camp}/results"
        if not rdir.is_dir():
            continue
        for f in sorted(rdir.glob("*.json")):
            d = json.loads(f.read_text())
            if d.get("status") == "ok" and d.get("error") is None:
                fg_map[d["design_id"]] = d

    # Match against 0.50mm Stage 2 baseline
    base_map: dict[str, dict[str, Any]] = {}
    for camp in ("cft_hempt_cleanv2_16d_w1_128", "cft_hempt_cleanv2_26d_w1_192"):
        for f in sorted((REPO_ROOT / f"out/{camp}/results").glob("*.json")):
            d = json.loads(f.read_text())
            if d.get("status") == "ok":
                base_map[d["design_id"]] = d

    # Load 3/3 3D3V sign-off reports + 2D modal snapshot on cv2_26d_s2_163
    d3d = {}
    for f in sorted((REPO_ROOT / "out/cft_hempt_cleanv2_s3_3d3v").glob("*.json")):
        j = json.loads(f.read_text())
        d3d[j["design_id"]] = j
    snap_163 = np.load(REPO_ROOT / "out/cft_hempt_cleanv2_s3_3d3v/cv2_26d_s2_163_3d3v.npz")

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=200)

    # (a) 0.50 mm vs 0.33 mm / 0.25 mm Fine-Grid Parity (Plume Divergence & Thrust)
    pairs = []
    for fid, fd in sorted(fg_map.items()):
        if fid.startswith("fg033_"):
            bid = fid[len("fg033_"):]
            if bid in base_map:
                pairs.append((bid, base_map[bid], fd, "0.33"))
    # Include 0.25 mm ultra-fine anchor on cv2_26d_s2_163 (either as companion or standalone column)
    has_163_033 = any(bid == "cv2_26d_s2_163" for bid, _, _, _ in pairs)
    if "fg025_cv2_26d_s2_163" in fg_map and not has_163_033 and "cv2_26d_s2_163" in base_map:
        pairs.append(("cv2_26d_s2_163", base_map["cv2_26d_s2_163"], fg_map["fg025_cv2_26d_s2_163"], "0.25"))

    if pairs:
        x = np.arange(len(pairs))
        w = 0.35
        th50 = [b["objectives"]["theta_90_deg"] for _, b, _, _ in pairs]
        thfg = [f["objectives"]["theta_90_deg"] for _, _, f, _ in pairs]
        cols_th = ["#f59e0b" if res == "0.25" else "#0284c7" for _, _, _, res in pairs]
        short_lbls = [
            bid.replace("cv2_", "").replace("_s2_", "\n") + ("\n(0.25mm)" if res == "0.25" else "")
            for bid, _, _, res in pairs
        ]
        axs[0, 0].bar(x - w / 2, th50, w, color="#94a3b8", edgecolor="#334155", label="0.50 mm (96×128, 32k pairs)")
        axs[0, 0].bar(x + w / 2, thfg, w, color=cols_th, edgecolor="#0c4a6e", label="0.33 mm (144×192, 72k) / gold: 0.25 mm")
        if "fg025_cv2_26d_s2_163" in fg_map and has_163_033:
            th25 = fg_map["fg025_cv2_26d_s2_163"]["objectives"]["theta_90_deg"]
            for xi, (bid, _, _, _) in enumerate(pairs):
                if bid == "cv2_26d_s2_163":
                    axs[0, 0].scatter([xi + w / 2], [th25], s=95, marker="*", color="#f59e0b", edgecolor="#78350f", zorder=6, label=f"0.25 mm anchor ({th25:.1f}°)")
        for xi, vfg, (_, _, _, res) in zip(x, thfg, pairs):
            axs[0, 0].text(xi + w / 2, vfg + 1.0, f"{vfg:.1f}°", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#b45309" if res == "0.25" else "#0369a1")
        axs[0, 0].set_xticks(x)
        axs[0, 0].set_xticklabels(short_lbls, fontsize=7.0)
        axs[0, 0].set_ylim(0, max(max(th50), max(thfg)) + 13)
    axs[0, 0].set_ylabel(r"Steady plume divergence $\theta_{90}$ (deg)")
    axs[0, 0].set_title(r"(a) Mesh Convergence: $\Delta r=0.50$ vs $0.33/0.25$ mm Plume")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # (b) 0.50 mm vs 0.33 mm vs 0.25 mm Thrust Convergence
    if pairs:
        T50 = [b["objectives"]["thrust_mn"] for _, b, _, _ in pairs]
        Tfg = [f["objectives"]["thrust_mn"] for _, _, f, _ in pairs]
        cols_t = ["#f59e0b" if res == "0.25" else "#10b981" for _, _, _, res in pairs]
        axs[0, 1].bar(x - w / 2, T50, w, color="#94a3b8", edgecolor="#334155", label="0.50 mm")
        axs[0, 1].bar(x + w / 2, Tfg, w, color=cols_t, edgecolor="#065f46", label="0.33 mm (72k) / gold: 0.25 mm (128k)")
        if "fg025_cv2_26d_s2_163" in fg_map and has_163_033:
            t25 = fg_map["fg025_cv2_26d_s2_163"]["objectives"]["thrust_mn"]
            for xi, (bid, _, _, _) in enumerate(pairs):
                if bid == "cv2_26d_s2_163":
                    axs[0, 1].scatter([xi + w / 2], [t25], s=95, marker="*", color="#f59e0b", edgecolor="#78350f", zorder=6, label=f"0.25 mm anchor ({t25:.1f} mN)")
        for xi, vfg, (_, _, _, res) in zip(x, Tfg, pairs):
            axs[0, 1].text(xi + w / 2, vfg + 0.4, f"{vfg:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#b45309" if res == "0.25" else "#047857")
        axs[0, 1].set_xticks(x)
        axs[0, 1].set_xticklabels(short_lbls, fontsize=7.0)
        axs[0, 1].set_ylim(0, max(max(T50), max(Tfg)) * 1.25)
    axs[0, 1].set_ylabel("Steady-state thrust $T$ (mN)")
    axs[0, 1].set_title(r"(b) Mesh Convergence: Absolute Steady Thrust ($15\,\mu$s)")
    axs[0, 1].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # (c) Stage 3D Full 3D3V Azimuthal PIC Sign-Off (3/3 Champions, alpha_prescribed = 0)
    ids3 = ["cv2_26d_s2_163", "cv2_16d_s2_084", "cv2_26d_s2_130"]
    lbl3 = ["26D Grand Champ\n(44.8% η, Al₂O₃)", "16D Grand Champ\n(35.6% η, Al₂O₃)", "26D 33.0° Razor\n(39.2% η, BN)"]
    x3 = np.arange(len(ids3))
    w3 = 0.34
    a_glob = [d3d[k]["late_alpha_eff_global"] for k in ids3]
    a_cusp = [d3d[k]["late_alpha_eff_exit_cusp"] for k in ids3]
    axs[1, 0].axhspan(0.008, 0.16, color="#10b981", alpha=0.12, label="Clean v2 SPT-100 ECDI band [0.008, 0.16]")
    axs[1, 0].axhline(0.008, color="#059669", ls=":", lw=1.0)
    axs[1, 0].axhline(0.16, color="#059669", ls=":", lw=1.0)
    axs[1, 0].bar(x3 - w3 / 2, a_glob, w3, color="#0284c7", edgecolor="#0c4a6e", label=r"3D3V Emergent $\alpha_{\mathrm{eff}}$ (Global)")
    axs[1, 0].bar(x3 + w3 / 2, a_cusp, w3, color="#f97316", edgecolor="#9a3412", label=r"3D3V Emergent $\alpha_{\mathrm{eff}}$ (Exit Cusp)")
    for xi, vg, vc in zip(x3, a_glob, a_cusp):
        axs[1, 0].text(xi - w3 / 2, vg + 0.004, f"{vg:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        axs[1, 0].text(xi + w3 / 2, vc + 0.004, f"{vc:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#c2410c")
    axs[1, 0].set_xticks(x3)
    axs[1, 0].set_xticklabels(lbl3, fontsize=7.8)
    axs[1, 0].set_ylim(0, 0.185)
    axs[1, 0].set_ylabel(r"Effective Bohm parameter $\alpha_{\mathrm{eff}}$")
    axs[1, 0].set_title(r"(c) First-Principles 3D3V Sign-Off ($\alpha_{\mathrm{prescribed}}=0$, $40\mathrm{k}$ st, $10^{-21}$ res)")
    axs[1, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, loc="upper left")

    # (d) 2D Emergent 3D3V Azimuthal Fluctuation Map log10(E_theta,rms) on cv2_26d_s2_163 (Strict 1:1 + B direction)
    axd = axs[1, 1]
    r3_mm = snap_163["r_m"] * 1e3
    z3_mm = snap_163["z_m"] * 1e3
    et_rms = np.maximum(snap_163["et_rms_avg"], 1.0)
    im = axd.pcolormesh(z3_mm, r3_mm, np.log10(et_rms), cmap="magma", vmin=3.0, vmax=5.8, shading="auto")
    p163 = base_map["cv2_26d_s2_163"]["params"]
    lay163 = resolve_cft_hempt_layout(p163)
    _, br3, bz3 = build_cft_hempt_magnetic_field(r3_mm * 1e-3, z3_mm * 1e-3, lay163)
    draw_bfield_streamlines(axd, z3_mm, r3_mm, br3, bz3, color="#e2e8f0", density=0.85, linewidth=0.55, arrowsize=0.60, alpha=0.55, zorder=3)
    axd.axvline(float(snap_163["z_exit_m"]) * 1e3, color="#22d3ee", ls="--", lw=1.0, zorder=4)
    axd.set_aspect("equal", adjustable="box")
    axd.set_xlabel("$z$ (mm)")
    axd.set_ylabel("$r$ (mm) [1:1]")
    axd.set_title(r"(d) 3D3V $\log_{10} E_{\theta,\mathrm{rms}}$ on 26D Grand Champ ($-33\%$ Cusp)", fontsize=8.8)
    axd.grid(False)
    cb = fig.colorbar(im, ax=axd, pad=0.025, shrink=0.52, aspect=14)
    cb.set_label(r"$\log_{10} E_{\theta,\mathrm{rms}}$ [V/m]", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig4_verification_studies.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig4_verification_studies.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"Saved fig4_verification_studies.pdf (matched 0.33mm pairs={len(pairs)}, 0.25mm={'fg025_cv2_26d_s2_163' in fg_map})")


def make_fig6() -> None:
    """Causal Matched-Bore Grand-Champion 26D vs 16D COTS A/B + Multi-Fidelity Transfer Learning Curves."""
    s26 = {json.loads(p.read_text())["design_id"]: json.loads(p.read_text())
           for p in sorted((REPO_ROOT / "out/cft_hempt_cleanv2_26d_w1_192/results").glob("*.json"))}
    twins = {json.loads(p.read_text())["design_id"]: json.loads(p.read_text())
             for p in sorted((REPO_ROOT / "out/cft_hempt_cleanv2_champ_ab_twins_4/results").glob("*.json"))
             if json.loads(p.read_text()).get("status") == "ok"}

    champs = [
        ("cv2_26d_s2_163", "Grand Champ\n(Al₂O₃, 57mm)"),
        ("cv2_26d_s2_130", "33° Razor\n(BN, 47mm)"),
        ("cv2_26d_s2_061", "High-Thrust\n(Al₂O₃, 44mm)"),
        ("cv2_26d_s2_167", "100-khr Life\n(Al₂O₃, 61mm)"),
    ]
    avail = [(cid, lbl) for cid, lbl in champs if f"cots_twin_{cid}" in twins and cid in s26]

    fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.4), dpi=200)
    x = np.arange(len(avail))
    w = 0.36

    # (a) Causal Matched-Bore Efficiency: 16D COTS Twin vs 26D Beveled/Halbach
    e16 = [twins[f"cots_twin_{cid}"]["constraints"]["anode_efficiency_pct"] for cid, _ in avail]
    e26 = [s26[cid]["constraints"]["anode_efficiency_pct"] for cid, _ in avail]
    axs[0, 0].bar(x - w / 2, e16, w, color="#94a3b8", edgecolor="#334155", label="16D COTS Twin (Exact Same Bore/Wall/ṁ)")
    axs[0, 0].bar(x + w / 2, e26, w, color="#0284c7", edgecolor="#0c4a6e", label="26D Beveled/Halbach Champion")
    for xi, v16, v26 in zip(x, e16, e26):
        axs[0, 0].text(xi + w / 2, v26 + 1.0, f"{v26/max(v16,0.1):.1f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0369a1")
    axs[0, 0].set_xticks(x)
    axs[0, 0].set_xticklabels([lbl for _, lbl in avail], fontsize=7.8)
    axs[0, 0].set_ylim(0, max(e26) + 10)
    axs[0, 0].set_ylabel(r"Steady anode efficiency $\eta_a$ (%)")
    axs[0, 0].set_title("(a) Causal Matched-Bore A/B: Bevels+Halbach Boost $\\eta_a$ up to $9.0\\times$")
    axs[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # (b) Causal Matched-Bore Plume Collimation: 16D COTS Twin vs 26D Beveled/Halbach
    th16 = [twins[f"cots_twin_{cid}"]["objectives"]["theta_90_deg"] for cid, _ in avail]
    th26 = [s26[cid]["objectives"]["theta_90_deg"] for cid, _ in avail]
    axs[0, 1].bar(x - w / 2, th16, w, color="#94a3b8", edgecolor="#334155", label="16D COTS Stepped-Ring Twin")
    axs[0, 1].bar(x + w / 2, th26, w, color="#7c3aed", edgecolor="#4c1d95", label="26D Beveled/Halbach Champion")
    for xi, v16, v26 in zip(x, th16, th26):
        axs[0, 1].text(xi + w / 2, v26 + 1.2, f"{v26-v16:+.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#5b21b6")
    axs[0, 1].set_xticks(x)
    axs[0, 1].set_xticklabels([lbl for _, lbl in avail], fontsize=7.8)
    axs[0, 1].set_ylim(0, max(th16) + 14)
    axs[0, 1].set_ylabel(r"Steady plume divergence $\theta_{90}$ (deg)")
    axs[0, 1].set_title("(b) Causal Matched-Bore A/B: Up to $-16.3^\\circ$ Tighter Plume")
    axs[0, 1].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # (c) Multi-Fidelity Transfer Learning Curves (U-FNO & Transolver: Scratch vs Transfer FT from 10k W0)
    def _csv_col(path: Path, col: str):
        ep, val = [], []
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get(col) not in (None, ""):
                    ep.append(float(r["epoch"]))
                    val.append(float(r[col]))
        return np.array(ep), np.array(val)

    for suite, ls, lbl_suf in [("surrogate_cleanv2_steady_scratch", "--", "Scratch"), ("surrogate_cleanv2_steady_ft", "-", "Transfer FT (10k W0)")]:
        for m, col, mn in [("ufno-2d", "#0284c7", "U-FNO"), ("transolver", "#f97316", "Transolver")]:
            ep, v = _csv_col(REPO_ROOT / f"out/{suite}/telemetry/history_{m}.csv", "val_field_rmse")
            axs[1, 0].plot(ep, v, ls=ls, lw=1.8 if ls == "-" else 1.4, color=col, alpha=1.0 if ls == "-" else 0.7, label=f"{mn} {lbl_suf}")
    axs[1, 0].set_xlabel("Fine-tuning epoch (32–66 s on 1× H100)")
    axs[1, 0].set_ylabel("Validation normalized field RMSE")
    axs[1, 0].set_title("(c) Multi-Fidelity Transfer Learning Curves ($-15.8\\%$ RMSE)")
    axs[1, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # (d) Closed-Loop AI Inverse Design: Predicted vs Blind First-Shot H100 PIC Verification
    cands = json.loads((REPO_ROOT / "out/cft_hempt_cleanv2_s3_ai_inverse_5/candidates.json").read_text())["designs"]
    ai_ok = {}
    for camp in ("cft_hempt_cleanv2_s3_ai_inverse_5", "cft_hempt_cleanv2_s3_rescue_dt35"):
        rdir = REPO_ROOT / f"out/{camp}/results"
        if rdir.is_dir():
            for f in rdir.glob("*.json"):
                d = json.loads(f.read_text())
                if d["design_id"].startswith("cv2_ai_") and d.get("status") == "ok":
                    ai_ok[d["design_id"]] = d
    matched_ai = [c for c in cands if c["design_id"] in ai_ok]
    if matched_ai:
        xa = np.arange(len(matched_ai))
        pt = [c["pred_steady_ft"]["thrust_mn"] for c in matched_ai]
        at = [ai_ok[c["design_id"]]["objectives"]["thrust_mn"] for c in matched_ai]
        albls = [c["design_id"].replace("cv2_ai_", "").replace("_", "\n") for c in matched_ai]
        axs[1, 1].bar(xa - w / 2, pt, w, color="#fbbf24", edgecolor="#92400e", label="Surrogate Pred (0 PIC calls)")
        axs[1, 1].bar(xa + w / 2, at, w, color="#10b981", edgecolor="#065f46", label="Blind First-Shot H100 PIC")
        for xi, vp, va in zip(xa, pt, at):
            axs[1, 1].text(xi + w / 2, va + 0.5, f"{va:.1f} mN", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#047857")
        axs[1, 1].set_xticks(xa)
        axs[1, 1].set_xticklabels(albls, fontsize=7.8)
        axs[1, 1].set_ylim(0, max(max(pt), max(at)) * 1.22)
    axs[1, 1].set_ylabel("Steady-state thrust $T$ (mN)")
    axs[1, 1].set_title("(d) Closed-Loop AI Inverse Design: First-Shot H100 PIC Verification")
    axs[1, 1].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig6_stage4_ab_transfer.pdf", bbox_inches="tight")
    fig.savefig(OUT_PREV / "fig6_stage4_ab_transfer.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"Saved fig6_stage4_ab_transfer.pdf (matched A/B champs={len(avail)}, verified AI={len(matched_ai)})")


if __name__ == "__main__":
    make_fig4()
    make_fig6()
