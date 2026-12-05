"""Generate Figure 6 (fig5_wave1_steady_pareto.pdf) for the GraPHIC 17D/27D MDO paper."""

from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "MDO", REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.pareto import hypervolume_mc, pareto_front_indices  # noqa: E402


def main() -> int:
    w1_all = [json.load(open(p)) for p in sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_w1_256_tier1/results/*.json")))]
    w1_ok = [d for d in w1_all if d.get("status") == "ok"]

    s1_map: dict[str, dict] = {}
    for pat in (
        str(REPO_ROOT / "out/cft_hempt_cal32_tier1/results/*.json"),
        str(REPO_ROOT / "out/cft_hempt_pareto125_tier1/results/*.json"),
    ):
        for p in sorted(glob.glob(pat)):
            d = json.load(open(p))
            if d.get("status") == "ok":
                s1_map[d["design_id"]] = d
    s1_ok = list(s1_map.values())

    def to_min_matrix(rows: list[dict]) -> np.ndarray:
        M = np.zeros((len(rows), 4), dtype=np.float64)
        for i, d in enumerate(rows):
            o = d["objectives"]
            M[i, 0] = -float(o["thrust_mn"])
            M[i, 1] = -float(o["anode_isp_s"])
            M[i, 2] = float(o["theta_90_deg"])
            M[i, 3] = float(np.log10(1.0 + max(0.0, float(o["wall_erosion_mm_khr"]))))
        return M

    def norm_hv(M: np.ndarray) -> np.ndarray:
        N = np.zeros_like(M)
        N[:, 0] = np.clip(1.0 - (-M[:, 0]) / 24.0, 0.0, 1.0)
        N[:, 1] = np.clip(1.0 - (-M[:, 1]) / 2400.0, 0.0, 1.0)
        N[:, 2] = np.clip((M[:, 2] - 40.0) / 50.0, 0.0, 1.0)
        N[:, 3] = np.clip(M[:, 3] / 2.0, 0.0, 1.0)
        return N

    M_s1 = to_min_matrix(s1_ok)
    M_w1 = to_min_matrix(w1_ok)
    pf_w1 = set(pareto_front_indices(M_w1, np.zeros(len(w1_ok))))

    hv_s1 = hypervolume_mc(norm_hv(M_s1), np.ones(4), n_samples=120000, seed=42)
    hv_w1 = hypervolume_mc(norm_hv(M_w1), np.ones(4), n_samples=120000, seed=42)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.93, bottom=0.08, wspace=0.28, hspace=0.34)

    # (a) Thrust vs Isp: Stage 1 (4 us) vs Wave 1 (8 us hardened)
    ax = axes[0, 0]
    s1_T = [d["objectives"]["thrust_mn"] for d in s1_ok]
    s1_I = [d["objectives"]["anode_isp_s"] for d in s1_ok]
    ax.scatter(s1_T, s1_I, s=18, c="#94a3b8", alpha=0.55, label=f"Stage 1 (4 µs baseline, n={len(s1_ok)})", zorder=2)

    al_w1 = [(i, d) for i, d in enumerate(w1_ok) if d["params"]["wall_eps_r"] > 7]
    bn_w1 = [(i, d) for i, d in enumerate(w1_ok) if d["params"]["wall_eps_r"] <= 7]
    ax.scatter([d["objectives"]["thrust_mn"] for _, d in bn_w1], [d["objectives"]["anode_isp_s"] for _, d in bn_w1],
               s=24, c="#f97316", alpha=0.65, marker="^", label=f"Wave 1 BN (8 µs, n={len(bn_w1)})", zorder=3)
    ax.scatter([d["objectives"]["thrust_mn"] for _, d in al_w1], [d["objectives"]["anode_isp_s"] for _, d in al_w1],
               s=26, c="#0284c7", alpha=0.75, marker="o", label=f"Wave 1 Al₂O₃ (8 µs, n={len(al_w1)})", zorder=4)

    pf_all = [w1_ok[i] for i in pf_w1]
    ax.scatter([d["objectives"]["thrust_mn"] for d in pf_all], [d["objectives"]["anode_isp_s"] for d in pf_all],
               s=52, facecolors="none", edgecolors="#0f172a", lw=1.1, zorder=5, label=f"Wave 1 4D Pareto (n={len(pf_w1)})")

    by_id = {d["design_id"]: d for d in w1_ok}
    ann = [
        ("w01_d0165", "d0165 (BN)\n22.1 mN, 2270 s\n54.5°", (-98, -22)),
        ("w01_d0155", "d0155 (Al₂O₃)\n14.1 mN, 45 khr", (-82, 34)),
        ("w01_d0250", "d0250 (Al₂O₃)\n11.8 mN, 100 khr", (14, -38)),
    ]
    for cid, txt, offs in ann:
        if cid in by_id:
            d = by_id[cid]
            ax.annotate(txt, (d["objectives"]["thrust_mn"], d["objectives"]["anode_isp_s"]),
                        xytext=offs, textcoords="offset points", fontsize=6.9, fontweight="bold",
                        color="#0f172a", arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.93))
    ax.set_xlim(-0.8, 24.0)
    ax.set_ylim(-50, 2480)
    ax.set_xlabel("Steady-State Thrust $T$ [mN]")
    ax.set_ylabel("Anode Specific Impulse $I_{\\mathrm{sp},a}$ [s]")
    ax.set_title("(a) Wave 1 (8 µs) vs. Stage 1 (4 µs) Performance Leap", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.92)

    # (b) Ceramic Wall Erosion vs. Thrust colored by Plume Divergence theta_90
    ax = axes[0, 1]
    ero_w1 = np.array([max(1e-4, d["objectives"]["wall_erosion_mm_khr"]) for d in w1_ok])
    T_w1 = np.array([d["objectives"]["thrust_mn"] for d in w1_ok])
    th_w1 = np.array([d["objectives"]["theta_90_deg"] for d in w1_ok])
    is_al = np.array([d["params"]["wall_eps_r"] > 7 for d in w1_ok])
    sc1 = ax.scatter(ero_w1[is_al], T_w1[is_al], c=th_w1[is_al], cmap="viridis_r", vmin=52, vmax=74,
                     s=34, marker="o", edgecolors="#0f172a", lw=0.4, label="Al₂O₃ (ε_r=9.8)")
    ax.scatter(ero_w1[~is_al], T_w1[~is_al], c=th_w1[~is_al], cmap="viridis_r", vmin=52, vmax=74,
               s=36, marker="^", edgecolors="#7c2d12", lw=0.4, label="BN (ε_r=4.5)")
    ax.set_xscale("log")
    ax.set_ylim(-0.5, 23.8)
    ax.axvline(0.05, color="#16a34a", ls="--", lw=1.0, alpha=0.8)
    ax.text(0.040, 22.8, "Long-Life Zone\n(≥ 40–100 khr)", ha="right", va="top", fontsize=7.2, color="#15803d", fontweight="bold")
    cb = fig.colorbar(sc1, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"Plume $\theta_{90}$ [deg]", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    for cid, txt, offs in [
        ("w01_d0250", "d0250: 11.8 mN\n100 khr", (-84, 24)),
        ("w01_d0157", "d0157: 9.4 mN\n57.8°, 100 khr", (16, 26)),
    ]:
        if cid in by_id:
            d = by_id[cid]
            ax.annotate(txt, (max(1e-4, d["objectives"]["wall_erosion_mm_khr"]), d["objectives"]["thrust_mn"]),
                        xytext=offs, textcoords="offset points", fontsize=6.8, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cbd5e1", alpha=0.93))
    ax.set_xlabel("Peak Ceramic Wall Erosion Rate $\\dot{h}_{\\mathrm{peak}}$ [mm/khr]")
    ax.set_ylabel("Steady-State Thrust $T$ [mN]")
    ax.set_title("(b) Thrust–Lifetime–Collimation Pareto Bifurcation", fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    # (c) Channel Length vs Thrust
    ax = axes[1, 0]
    L_w1 = np.array([d["params"]["l_stage1_mm"] + d["params"]["l_stage2_mm"] + d["params"]["l_stage3_mm"] for d in w1_ok])
    L_s1 = np.array([d["params"]["l_stage1_mm"] + d["params"]["l_stage2_mm"] + d["params"]["l_stage3_mm"] for d in s1_ok])
    ax.scatter(L_s1, s1_T, s=16, c="#cbd5e1", alpha=0.65, label="Stage 1 (4 µs, L biased short)")
    ax.scatter(L_w1[is_al], T_w1[is_al], s=28, c="#0284c7", alpha=0.78, marker="o", label="Wave 1 Al₂O₃ (8 µs)")
    ax.scatter(L_w1[~is_al], T_w1[~is_al], s=28, c="#f97316", alpha=0.72, marker="^", label="Wave 1 BN (8 µs)")
    ax.axvspan(40.0, 54.0, color="#dbeafe", alpha=0.35, zorder=0)
    ax.text(47.0, 22.6, "Long-Channel\nRecovery Zone\n(L ≥ 40 mm)", ha="center", va="top", fontsize=7.3, color="#1d4ed8", fontweight="bold")
    ax.set_ylim(-0.5, 23.8)
    ax.set_xlabel("Total Channel Length $L = L_1 + L_2 + L_3$ [mm]")
    ax.set_ylabel("Steady-State Thrust $T$ [mN]")
    ax.set_title("(c) Long-Channel Sleeper Recovery Unlocked in Wave 1", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    # (d) Normalized 4D Steady-State Hypervolume & Peak Gains
    ax = axes[1, 1]
    metrics = ["4D Hypervolume\n(×10, norm.)", "Max Thrust\n(mN / 2)", "Max Al₂O₃ T\n(100 khr, mN)", "Max Isp\n(s / 200)"]
    s1_al_100 = [d["objectives"]["thrust_mn"] for d in s1_ok if d["params"]["wall_eps_r"] > 7 and d["constraints"]["wall_lifetime_khr"] >= 99.9]
    w1_al_100 = [d["objectives"]["thrust_mn"] for d in w1_ok if d["params"]["wall_eps_r"] > 7 and d["constraints"]["wall_lifetime_khr"] >= 99.9]
    v_s1 = [hv_s1 * 10.0, max(s1_T) / 2.0, max(s1_al_100), max(s1_I) / 200.0]
    v_w1 = [hv_w1 * 10.0, max(T_w1) / 2.0, max(w1_al_100), max(d["objectives"]["anode_isp_s"] for d in w1_ok) / 200.0]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax.bar(x - w / 2, v_s1, w, color="#94a3b8", edgecolor="#475569", label="Stage 1 (Wave 0 Pareto @ 4 µs)")
    b2 = ax.bar(x + w / 2, v_w1, w, color="#0284c7", edgecolor="#0c4a6e", label="Wave 1 Hardened (8 µs)")
    raw_lbls_s1 = [f"{hv_s1:.3f}", f"{max(s1_T):.1f} mN", f"{max(s1_al_100):.1f} mN", f"{max(s1_I):.0f} s"]
    raw_lbls_w1 = [
        f"{hv_w1:.3f}\n({hv_w1/hv_s1:.1f}×)",
        f"{max(T_w1):.1f} mN\n({max(T_w1)/max(s1_T):.1f}×)",
        f"{max(w1_al_100):.1f} mN\n({max(w1_al_100)/max(s1_al_100):.1f}×)",
        f"{max(d['objectives']['anode_isp_s'] for d in w1_ok):.0f} s",
    ]
    for rect, lbl in zip(b1, raw_lbls_s1):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.25, lbl, ha="center", va="bottom", fontsize=6.8, color="#475569")
    for rect, lbl in zip(b2, raw_lbls_w1):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.25, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0c4a6e")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.6)
    ax.set_ylim(0, max(v_w1) * 1.32)
    ax.set_ylabel("Scaled Metric Value (exact values annotated)")
    ax.set_title("(d) Steady-State 4D Hypervolume & Frontier Gains", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    out_pdf = REPO_ROOT / "MDO/paper/figures/fig5_wave1_steady_pareto.pdf"
    fig.savefig(out_pdf)
    fig.savefig("/tmp/fig5_wave1_preview.png", dpi=150)
    print(f"Wrote {out_pdf} | HV={hv_s1:.4f}->{hv_w1:.4f} ({hv_w1/hv_s1:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
