"""Generate Figure 8 (fig7_27d_wave2_unified20k.pdf): 27D Beveled/Halbach Wave 2 & Unified 20k Operator."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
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

    w1_ok = [
        d for d in (json.load(open(p)) for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_w1_256_tier1/results/*.json"))))
        if d.get("status") == "ok" and d["constraints"]["anode_efficiency_pct"] <= 45.0
    ]
    w2_by_id: dict[str, dict] = {}
    for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1/results/*.json"))):
        d = json.load(open(p))
        w2_by_id[str(d["design_id"])] = d
    for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_w2_rescue_dt35/results/*.json"))):
        d = json.load(open(p))
        if d.get("status") == "ok":
            w2_by_id[str(d["design_id"])] = d
    w2_ok = [d for d in w2_by_id.values() if _is_w2_clean(d)]
    s10k = json.load(open(REPO_ROOT / "out/surrogate_w0_9986/shootout_results.json"))
    s20k = json.load(open(REPO_ROOT / "out/surrogate_unified_20k/shootout_results.json"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.93, bottom=0.09, wspace=0.28, hspace=0.36)

    # (a) 17D COTS (Wave 1) vs 27D Beveled/Halbach (Wave 2): Plume Collimation vs Anode Efficiency
    ax = axes[0, 0]
    w1_al = [d for d in w1_ok if d["params"]["wall_eps_r"] > 7 and d["objectives"]["thrust_mn"] >= 2.0]
    w1_bn = [d for d in w1_ok if d["params"]["wall_eps_r"] <= 7 and d["objectives"]["thrust_mn"] >= 2.0]
    w2_al = [d for d in w2_ok if d["params"]["wall_eps_r"] > 7 and d["objectives"]["thrust_mn"] >= 2.0]
    w2_bn = [d for d in w2_ok if d["params"]["wall_eps_r"] <= 7 and d["objectives"]["thrust_mn"] >= 2.0]

    ax.scatter([d["objectives"]["theta_90_deg"] for d in w1_al], [d["constraints"]["anode_efficiency_pct"] for d in w1_al],
               s=22, c="#94a3b8", alpha=0.55, marker="o", label=f"17D COTS Al₂O₃ (Wave 1, n={len(w1_al)})")
    ax.scatter([d["objectives"]["theta_90_deg"] for d in w1_bn], [d["constraints"]["anode_efficiency_pct"] for d in w1_bn],
               s=20, c="#cbd5e1", alpha=0.55, marker="^", label=f"17D COTS BN (Wave 1, n={len(w1_bn)})")
    ax.scatter([d["objectives"]["theta_90_deg"] for d in w2_bn], [d["constraints"]["anode_efficiency_pct"] for d in w2_bn],
               s=30, c="#f97316", alpha=0.75, marker="^", edgecolors="#7c2d12", lw=0.4, label=f"27D Halbach BN (Wave 2, n={len(w2_bn)})")
    ax.scatter([d["objectives"]["theta_90_deg"] for d in w2_al], [d["constraints"]["anode_efficiency_pct"] for d in w2_al],
               s=36, c="#0284c7", alpha=0.88, marker="o", edgecolors="#0c4a6e", lw=0.5, label=f"27D Halbach Al₂O₃ (Wave 2, n={len(w2_al)})")

    by_id = {d["design_id"]: d for d in w2_ok}
    ann_a = [
        ("w27s_d0196", "d0196 (Al₂O₃, 56mm)\n36.5°, 18.0%, 14.2 mN", (10, 14)),
        ("w27s_d0203", "d0203 (Al₂O₃, 57mm)\n41.8°, 8.4%, 13 khr", (-16, -42)),
        ("w27s_d0192", "d0192 (Al₂O₃, 56mm)\n47.6°, 14.0%, 30 khr", (14, 16)),
        ("w27s_d0218", "d0218 (Al₂O₃, 59mm)\n51.4°, 23.7%, 32.6 mN", (10, -4)),
    ]
    for cid, txt, offs in ann_a:
        if cid in by_id:
            d = by_id[cid]
            ax.annotate(txt, (d["objectives"]["theta_90_deg"], d["constraints"]["anode_efficiency_pct"]),
                        xytext=offs, textcoords="offset points", fontsize=6.6, fontweight="bold",
                        color="#0f172a", arrowprops=dict(arrowstyle="->", color="#334155", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", alpha=0.92))
    ax.axvline(54.5, color="#64748b", ls="--", lw=0.9, alpha=0.8)
    ax.text(54.1, 31.5, "17D COTS Floor\n(54.5°)", ha="right", va="top", fontsize=6.8, color="#475569", fontweight="bold")
    ax.set_xlim(33.5, 76.0)
    ax.set_ylim(-0.5, 36.0)
    ax.set_xlabel("Steady-State Plume Divergence $\\theta_{90}$ [deg] (lower is better)")
    ax.set_ylabel("Anode Efficiency $\\eta_a$ [%] (higher is better)")
    ax.set_title("(a) 27D Beveled/Halbach Smashes 17D COTS Frontier", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.7, framealpha=0.92)

    # (b) Length-Stratified Collimation & Thrust Law across 24->66 mm
    ax = axes[0, 1]
    bins = [(24, 35, "24–35\nmm"), (35, 45, "35–45\nmm"), (45, 55, "45–55\nmm"), (55, 67, "55–66\nmm")]
    bx = np.arange(len(bins))
    med_th, min_th, q25_th, q75_th = [], [], [], []
    for lo, hi, _ in bins:
        ths = [d["objectives"]["theta_90_deg"] for d in w2_ok
               if lo <= (d["params"]["l_stage1_mm"] + d["params"]["l_stage2_mm"] + d["params"]["l_stage3_mm"]) < hi]
        med_th.append(float(np.median(ths)))
        min_th.append(float(np.min(ths)))
        q25_th.append(float(np.percentile(ths, 25)))
        q75_th.append(float(np.percentile(ths, 75)))
    ax.fill_between(bx, q25_th, q75_th, color="#bae6fd", alpha=0.55, label="IQR (25th–75th pct)")
    ax.plot(bx, med_th, "o-", color="#0284c7", lw=2.2, ms=6.5, label="Median $\\theta_{90}$")
    ax.plot(bx, min_th, "s--", color="#16a34a", lw=2.0, ms=6.5, label="Best (Min) $\\theta_{90}$")
    for i in range(len(bins)):
        ax.text(bx[i], med_th[i] + 1.3, f"{med_th[i]:.1f}°", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0c4a6e")
        ax.text(bx[i], min_th[i] - 1.8, f"{min_th[i]:.1f}°", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#15803d")
    ax.set_xticks(bx)
    ax.set_xticklabels([b[2] for b in bins], fontsize=8.0)
    ax.set_ylim(31.0, 74.0)
    ax.set_ylabel("Steady-State Plume $\\theta_{90}$ [deg] (8–16 µs)")
    ax.set_title("(b) Channel-Length Collimation Law (24 → 66 mm)", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    # (c) Halbach Exit Canting Map (mag_tilt_m3 vs mag_tilt_aux) colored by theta_90
    ax = axes[1, 0]
    w2_ign = [d for d in w2_ok if d["objectives"]["thrust_mn"] >= 2.0]
    t3 = np.array([d["params"]["mag_tilt_m3_deg"] for d in w2_ign])
    tA = np.array([d["params"]["mag_tilt_aux_deg"] for d in w2_ign])
    th = np.array([d["objectives"]["theta_90_deg"] for d in w2_ign])
    T_sz = np.clip(np.array([d["objectives"]["thrust_mn"] for d in w2_ign]) * 3.5 + 16.0, 18.0, 140.0)
    sc = ax.scatter(t3, tA, c=th, s=T_sz, cmap="viridis_r", vmin=38, vmax=70, edgecolors="#0f172a", lw=0.45, alpha=0.88)
    ax.axvline(0.0, color="#94a3b8", ls=":", lw=0.9)
    ax.axhline(0.0, color="#94a3b8", ls=":", lw=0.9)
    ax.axvspan(-45, -24, color="#dcfce7", alpha=0.35, zorder=0)
    ax.text(
        -34.5, -8, "Inward Halbach\nExit Lens Zone\n(36.5°–48.3°)",
        ha="center", va="center", fontsize=6.7, color="#15803d", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#86efac", alpha=0.92),
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"Plume $\theta_{90}$ [deg]", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    ax.set_xlim(-47, 47)
    ax.set_ylim(-94, 94)
    ax.set_xlabel("Exit Magnet M3 Canting Tilt $\\theta_{M3}$ [deg]")
    ax.set_ylabel("Aux Exit Magnet Tilt $\\theta_{\\mathrm{aux}}$ [deg]")
    ax.set_title("(c) Halbach Exit-Lens Sweet Spot (size ∝ Thrust)", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.4)

    # (d) Unified 19,977-Episode (17D + 27D) Neural Operator vs 9,986 (17D only)
    ax = axes[1, 1]
    metrics = ["Thrust\n$R^2$", "Anode $I_{\\mathrm{sp}}$\n$R^2$", "Plume $\\theta_{90}$\n$R^2$", "Erosion\n$\\rho$", "Wall Life\n$R^2$"]
    e10 = s10k["extended"]["transolver"]["objective_metrics"]
    e20 = s20k["extended"]["transolver"]["objective_metrics"]
    # Handle key naming variations cleanly
    def _g(d, k, sub):
        return d[k].get(sub, d[k].get("spearman", 0.0))
    v10 = [e10["thrust_mn"]["r2"], e10["anode_isp_s"]["r2"], e10["theta_90_deg"]["r2"],
           _g(e10, "wall_erosion_mm_khr", "spearman_rho"), e10["wall_lifetime_khr"]["r2"]]
    v20 = [e20["thrust_mn"]["r2"], e20["anode_isp_s"]["r2"], e20["theta_90_deg"]["r2"],
           _g(e20, "wall_erosion_mm_khr", "spearman_rho"), e20["wall_lifetime_khr"]["r2"]]
    xm = np.arange(len(metrics))
    w = 0.35
    ax.bar(xm - w / 2, v10, w, color="#fdba74", edgecolor="#9a3412", label="17D Only (9,986 eps, n_val=1,997)")
    ax.bar(xm + w / 2, v20, w, color="#ea580c", edgecolor="#7c2d12", label="Unified 17D+27D (19,977 eps, n_val=3,995)")
    for i in range(len(metrics)):
        ax.text(xm[i] - w / 2 - 0.03, v10[i] + 0.012, f"{v10[i]:.3f}", ha="center", va="bottom", fontsize=6.0, color="#9a3412")
        ax.text(xm[i] + w / 2 + 0.03, v20[i] + 0.012, f"{v20[i]:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#7c2d12")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=7.6)
    ax.set_ylim(0.76, 1.05)
    ax.set_ylabel("Held-Out Transolver Score (418K params)")
    ax.set_title("(d) Unified 19,977-Episode Neural Operator Scaling", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.92)

    out_pdf = REPO_ROOT / "MDO/paper/figures/fig7_27d_wave2_unified20k.pdf"
    fig.savefig(out_pdf)
    fig.savefig("/tmp/fig7_27d_preview.png", dpi=150)
    print("Wrote", out_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
