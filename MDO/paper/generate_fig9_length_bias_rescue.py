#!/usr/bin/env python3
"""Generate Figure 9 (fig9_length_bias_rescue.pdf):
Wave 0 Length-Bias Collapse (17D COTS vs. 27D Halbach) &
Wave 2 Long-Channel Stability Bottleneck + dt=3.5 ps H100 Rescue.

Dynamically merges any completed ``status == "ok"`` results from
``out/cft_hempt_27d_w2_rescue_dt35/results/*.json`` on top of the
256-design Wave 2 baseline (``out/cft_hempt_27d_w2_256_tier1/results/*.json``),
automatically upgrading Panel (b) bars and Panel (c)/(d) rescued gold stars
as soon as the H100 rescue jobs land.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from core.pareto import pareto_front_indices

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = REPO_ROOT / "MDO/paper/figures/fig9_length_bias_rescue.pdf"
OUT_PNG = Path("/tmp/fig9_preview.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.labelsize": 9.2,
    "axes.titlesize": 9.6,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BINS_17D = [(18.0, 28.0), (28.0, 35.0), (35.0, 42.0), (42.0, 55.0)]
BINS_27D = [(24.0, 35.0), (35.0, 45.0), (45.0, 55.0), (55.0, 67.0)]
BIN_LABELS_27D = ["24–35 mm", "35–45 mm", "45–55 mm", "55–66 mm"]


def _total_length_mm(params: dict) -> float:
    return (
        float(params["l_stage1_mm"])
        + float(params["l_stage2_mm"])
        + float(params["l_stage3_mm"])
    )


def _is_voltage_clean(rec: dict) -> bool:
    """Voltage-bounded & physical efficiency clean filter for Wave 2 steady runs."""
    if rec.get("status") != "ok":
        return False
    va = float(rec["params"]["v_anode_v"])
    traj = rec.get("diagnostics", {}).get("trajectory") or []
    if traj:
        pmax = max(float(pt.get("phi_max_v", 0.0)) for pt in traj)
        pmin = min(float(pt.get("phi_min_v", 0.0)) for pt in traj)
    else:
        pmax = 0.0
        pmin = 0.0
    if not (pmax <= max(1800.0, 2.5 * va) and pmin >= -400.0):
        return False
    eta = float(rec.get("constraints", {}).get("anode_efficiency_pct", 0.0))
    if eta > 45.0:
        return False
    return True


def _load_wave0_17d() -> dict:
    rows = []
    with open(REPO_ROOT / "out/cft_hempt_10000_w0/ledger.csv") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok":
                rows.append(r)

    # Compute exact full 137-design 4D Pareto front directly from ledger.csv (matches Fig. 1)
    M17 = np.column_stack(
        [
            -np.array([float(r["obj.thrust_mn"]) for r in rows], dtype=float),
            -np.array([float(r["obj.anode_isp_s"]) for r in rows], dtype=float),
            np.array([float(r["obj.theta_90_deg"]) for r in rows], dtype=float),
            np.array([float(r["obj.wall_erosion_mm_khr"]) for r in rows], dtype=float),
        ]
    )
    pf_idx = pareto_front_indices(M17, np.zeros(len(M17)))
    is_par = np.zeros(len(rows), dtype=bool)
    is_par[pf_idx] = True

    L = np.array(
        [
            float(r["param.l_stage1_mm"])
            + float(r["param.l_stage2_mm"])
            + float(r["param.l_stage3_mm"])
            for r in rows
        ],
        dtype=float,
    )
    th90 = np.array([float(r["obj.theta_90_deg"]) for r in rows], dtype=float)
    return {"L": L, "th90": th90, "is_par": is_par, "n": len(rows)}


def _load_wave0_27d() -> dict:
    paths = sorted(glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_10000_w0/results/*.json")))
    recs = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        if d.get("status") == "ok":
            recs.append(d)

    L = np.array([_total_length_mm(d["params"]) for d in recs], dtype=float)
    ob = np.array(
        [
            [
                float(d["objectives"]["thrust_mn"]),
                float(d["objectives"]["anode_isp_s"]),
                float(d["objectives"]["theta_90_deg"]),
                float(d["objectives"]["wall_erosion_mm_khr"]),
            ]
            for d in recs
        ],
        dtype=float,
    )
    M = np.column_stack([-ob[:, 0], -ob[:, 1], ob[:, 2], ob[:, 3]])
    pf_idx = pareto_front_indices(M, np.zeros(len(M)))
    is_par = np.zeros(len(recs), dtype=bool)
    is_par[pf_idx] = True
    return {"L": L, "th90": ob[:, 2], "is_par": is_par, "n": len(recs)}


def _load_wave2_merged() -> dict:
    base_paths = sorted(
        glob.glob(str(REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1/results/*.json"))
    )
    base_by_id: dict[str, dict] = {}
    for p in base_paths:
        d = json.loads(Path(p).read_text())
        base_by_id[d["design_id"]] = d

    rescue_dir = REPO_ROOT / "out/cft_hempt_27d_w2_rescue_dt35"
    rescue_plan_path = rescue_dir / "plan.json"
    rescue_queued_ids: set[str] = set()
    if rescue_plan_path.exists():
        rplan = json.loads(rescue_plan_path.read_text())
        rescue_queued_ids = {d["design_id"] for d in rplan.get("designs", [])}

    rescue_results_dir = rescue_dir / "results"
    rescue_by_id: dict[str, dict] = {}
    if rescue_results_dir.exists():
        for p in sorted(glob.glob(str(rescue_results_dir / "*.json"))):
            d = json.loads(Path(p).read_text())
            rescue_by_id[d["design_id"]] = d

    merged_list: list[dict] = []
    rescued_ok_ids: set[str] = set()
    for did, base_rec in sorted(base_by_id.items()):
        r_rec = rescue_by_id.get(did)
        if base_rec.get("status") != "ok" and r_rec is not None and r_rec.get("status") == "ok":
            rec = dict(r_rec)
            rec["_rescued"] = True
            rescued_ok_ids.add(did)
        else:
            rec = dict(base_rec)
            rec["_rescued"] = False
        merged_list.append(rec)

    return {
        "base_list": list(base_by_id.values()),
        "merged_list": merged_list,
        "rescue_queued_ids": rescue_queued_ids,
        "rescue_finished_count": len(rescue_by_id),
        "rescued_ok_ids": rescued_ok_ids,
    }


def _compute_survival_ratios(data: dict, bins: list[tuple[float, float]]) -> dict:
    L = data["L"]
    th90 = data["th90"]
    is_par = data["is_par"]
    n_tot = len(L)
    n_par = int(is_par.sum())
    top150_mask = np.zeros(n_tot, dtype=bool)
    top150_mask[np.argsort(th90)[:150]] = True

    par_ratios = []
    top150_ratios = []
    counts = []
    for lo, hi in bins:
        m = (L >= lo) & (L < hi)
        p_sob = float(m.sum()) / n_tot
        p_par = float((m & is_par).sum()) / n_par
        p_150 = float((m & top150_mask).sum()) / 150.0
        par_ratios.append(p_par / p_sob if p_sob > 0 else 0.0)
        top150_ratios.append(p_150 / p_sob if p_sob > 0 else 0.0)
        counts.append((int(m.sum()), int((m & is_par).sum()), int((m & top150_mask).sum())))

    return {
        "par_ratios": np.array(par_ratios, dtype=float),
        "top150_ratios": np.array(top150_ratios, dtype=float),
        "counts": counts,
        "n_par": n_par,
    }


def _pareto_2d_envelope(T: np.ndarray, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower-right 2D Pareto frontier in (maximize T, minimize theta_90)."""
    order = np.argsort(-T)
    front_idx = []
    best_th = np.inf
    for idx in order:
        if th[idx] < best_th:
            front_idx.append(idx)
            best_th = th[idx]
    front_idx = front_idx[::-1]
    return T[front_idx], th[front_idx]


def main() -> int:
    w0_17 = _load_wave0_17d()
    w0_27 = _load_wave0_27d()
    s17 = _compute_survival_ratios(w0_17, BINS_17D)
    s27 = _compute_survival_ratios(w0_27, BINS_27D)

    w2 = _load_wave2_merged()
    base_list = w2["base_list"]
    merged_list = w2["merged_list"]
    rescued_ok_ids = w2["rescued_ok_ids"]
    rescue_queued_ids = w2["rescue_queued_ids"]
    n_rescued = len(rescued_ok_ids)

    # Wave 2 bin survival statistics
    base_ok_bin, base_tot_bin = [], []
    merged_ok_bin, queued_bin = [], []
    for lo, hi in BINS_27D:
        b_sub = [d for d in base_list if lo <= _total_length_mm(d["params"]) < hi]
        m_sub = [d for d in merged_list if lo <= _total_length_mm(d["params"]) < hi]
        base_tot_bin.append(len(b_sub))
        base_ok_bin.append(sum(1 for d in b_sub if d.get("status") == "ok"))
        merged_ok_bin.append(sum(1 for d in m_sub if d.get("status") == "ok"))
        queued_bin.append(sum(1 for d in b_sub if d["design_id"] in rescue_queued_ids))

    base_pct = np.array([100.0 * o / t for o, t in zip(base_ok_bin, base_tot_bin)])
    merged_pct = np.array([100.0 * o / t for o, t in zip(merged_ok_bin, base_tot_bin)])

    # Clean voltage-bounded Wave 2 designs & 4D Pareto frontier
    clean = [d for d in merged_list if _is_voltage_clean(d)]
    ob_c = np.array(
        [
            [
                float(d["objectives"]["thrust_mn"]),
                float(d["objectives"]["anode_isp_s"]),
                float(d["objectives"]["theta_90_deg"]),
                float(d["objectives"]["wall_erosion_mm_khr"]),
            ]
            for d in clean
        ],
        dtype=float,
    )
    L_c = np.array([_total_length_mm(d["params"]) for d in clean], dtype=float)
    is_res_c = np.array([bool(d.get("_rescued", False)) for d in clean], dtype=bool)
    M_c = np.column_stack([-ob_c[:, 0], -ob_c[:, 1], ob_c[:, 2], ob_c[:, 3]])
    pf_idx = set(int(i) for i in pareto_front_indices(M_c, np.zeros(len(M_c))))
    is_pf_c = np.array([i in pf_idx for i in range(len(clean))], dtype=bool)

    # Panel (d) stratified steady-state metrics
    bin_n_clean, bin_n_pf, bin_win_pct = [], [], []
    bin_med_T, bin_min_th = [], []
    for lo, hi in BINS_27D:
        idxs = [i for i in range(len(clean)) if lo <= L_c[i] < hi]
        n_cl = len(idxs)
        n_pf = sum(1 for i in idxs if is_pf_c[i])
        bin_n_clean.append(n_cl)
        bin_n_pf.append(n_pf)
        bin_win_pct.append(100.0 * n_pf / n_cl if n_cl > 0 else 0.0)
        bin_med_T.append(float(np.median([ob_c[i, 0] for i in idxs])) if n_cl > 0 else 0.0)
        bin_min_th.append(float(np.min([ob_c[i, 2] for i in idxs])) if n_cl > 0 else 0.0)

    # ------------------------------------------------------------------
    # Print exact audit summary to stdout
    # ------------------------------------------------------------------
    inv17 = 1.0 / s17["par_ratios"][3]
    inv27 = 1.0 / s27["par_ratios"][3]
    print("=== Panel (a): Wave 0 (0.60 us) Length-Bias Collapse ===")
    print(
        f"  17D COTS (N={w0_17['n']}, Pareto={s17['n_par']}): "
        f"ratios={np.round(s17['par_ratios'], 3).tolist()}, "
        f"Long-tail (>=42 mm) = {s17['par_ratios'][3]:.3f}x ({inv17:.2f}x cut out), "
        f"Top-150 Plume = {s17['top150_ratios'][3]:.3f}x ({s17['counts'][3][2]}/150)"
    )
    print(
        f"  27D Halbach (N={w0_27['n']}, Pareto={s27['n_par']}): "
        f"ratios={np.round(s27['par_ratios'], 3).tolist()}, "
        f"Long-tail (>=55 mm) = {s27['par_ratios'][3]:.3f}x ({inv27:.2f}x), "
        f"Top-150 Plume = {s27['top150_ratios'][3]:.3f}x ({s27['counts'][3][2]}/150)"
    )
    print("=== Panel (b): Wave 2 Survival & dt=3.5 ps Rescue ===")
    print(f"  Rescued OK: {n_rescued}/{len(rescue_queued_ids)} (finished JSONs: {w2['rescue_finished_count']})")
    for lbl, bo, mo, bt, q in zip(BIN_LABELS_27D, base_ok_bin, merged_ok_bin, base_tot_bin, queued_bin):
        print(f"  {lbl}: base={bo}/{bt} ({100*bo/bt:.1f}%), merged={mo}/{bt} ({100*mo/bt:.1f}%), queued={q}")
    print("=== Panel (c) & (d): Clean Steady-State Wave 2 ===")
    print(f"  Clean designs: {len(clean)} (rescued clean: {int(is_res_c.sum())}), 4D Pareto: {int(is_pf_c.sum())}")
    for lbl, ncl, npf, wp, mt, mth in zip(
        BIN_LABELS_27D, bin_n_clean, bin_n_pf, bin_win_pct, bin_med_T, bin_min_th
    ):
        print(f"  {lbl}: n_clean={ncl}, pareto={npf} ({wp:.1f}%), med_T={mt:.2f} mN, min_theta90={mth:.1f} deg")

    # ------------------------------------------------------------------
    # Build 2x2 publication figure (10.6 x 7.6 in)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), dpi=220)
    fig.subplots_adjust(
        left=0.068, right=0.925, top=0.935, bottom=0.095, wspace=0.29, hspace=0.41
    )

    # ==================================================================
    # Panel (a): Wave 0 (0.60 us) Length-Bias Collapse
    # ==================================================================
    ax = axes[0, 0]
    x = np.arange(4)
    w = 0.35

    ax.bar(
        x - w / 2, s17["par_ratios"], w,
        color="#dc2626", edgecolor="#7f1d1d", lw=0.8, alpha=0.88,
        label=f"17D COTS ({s17['n_par']} Pareto)",
        zorder=3,
    )
    ax.bar(
        x + w / 2, s27["par_ratios"], w,
        color="#0284c7", edgecolor="#0c4a6e", lw=0.8, alpha=0.90,
        label=f"27D Halbach ({s27['n_par']} Pareto)",
        zorder=3,
    )
    ax.axhline(1.0, color="#334155", ls="--", lw=1.05, alpha=0.85, zorder=2, label="Unbiased ($1.0\\times$)")

    lbl_halo = dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82)
    for i in range(4):
        v17 = s17["par_ratios"][i]
        v27 = s27["par_ratios"][i]
        ax.text(
            x[i] - w / 2, v17 + 0.08, f"{v17:.2f}$\\times$", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color="#991b1b", bbox=lbl_halo, zorder=5,
        )
        ax.text(
            x[i] + w / 2, v27 + 0.08, f"{v27:.2f}$\\times$", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color="#0c4a6e", bbox=lbl_halo, zorder=5,
        )

    # Callout highlighting 10.4x -> 1.13x collapse on Long Tail (arrow arcs cleanly above 0.95x & 0.10x)
    ax.annotate(
        f"17D: {inv17:.1f}$\\times$ cut out ($L\\geq 42$ mm)\n"
        f"$\\rightarrow$ 27D: {inv27:.2f}$\\times$ (Halbach fixes\n"
        f"0.60 $\\mu$s exit collimation!)",
        xy=(3 - w / 2, s17["par_ratios"][3] + 0.34),
        xytext=(1.75, 1.88),
        fontsize=6.8, fontweight="bold", color="#0f172a",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.05, connectionstyle="arc3,rad=-0.18"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec="#f59e0b", lw=0.9, alpha=0.96),
        zorder=6,
    )

    # Clean inset for Top-150 Plume Long-Tail Enrichment (clear gutter from legend & callout)
    ax_in = ax.inset_axes([0.58, 0.62, 0.40, 0.33])
    t17 = s17["top150_ratios"][3]
    t27 = s27["top150_ratios"][3]
    ax_in.bar(
        [0, 1], [t17, t27], width=0.50,
        color=["#dc2626", "#16a34a"], edgecolor=["#7f1d1d", "#14532d"], lw=0.8, alpha=0.90, zorder=3,
    )
    ax_in.axhline(1.0, color="#334155", ls="--", lw=0.85, zorder=2)
    ax_in.text(0, t17 + 0.07, f"{t17:.2f}$\\times$\n({s17['counts'][3][2]}/150)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#991b1b")
    ax_in.text(1, t27 + 0.07, f"{t27:.2f}$\\times$\n({s27['counts'][3][2]}/150)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#15803d")
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels(["17D\n$L\\geq 42$", "27D\n$L\\geq 55$"], fontsize=6.4)
    ax_in.set_ylim(0.0, 1.72)
    ax_in.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_in.tick_params(axis="y", labelsize=6.2)
    ax_in.set_title("Top-150 Plume Long-Tail", fontsize=6.9, fontweight="bold", pad=3)
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.96)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_in.spines[sp].set_color("#64748b")
        ax_in.spines[sp].set_linewidth(0.75)
    ax_in.grid(True, axis="y", alpha=0.22, ls="--")

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Short\n17D: 18–28\n27D: 24–35",
            "Mid-Low\n17D: 28–35\n27D: 35–45",
            "Mid-High\n17D: 35–42\n27D: 45–55",
            "Long Tail\n17D: $\\geq 42$\n27D: $\\geq 55$",
        ],
        fontsize=7.3,
    )
    ax.set_ylim(0.0, 4.45)
    ax.set_ylabel(r"Survival Ratio $P(\mathrm{Pareto}\mid\mathrm{bin}) / P(\mathrm{Sobol}\mid\mathrm{bin})$")
    ax.set_title(r"(a) Wave 0 ($0.60\ \mu$s) Length-Bias Collapse: 17D vs. 27D", fontweight="bold", pad=6)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5, handlelength=1.5, borderpad=0.32)

    # ==================================================================
    # Panel (b): Wave 2 (8-16 us) Guard Rate & dt = 3.5 ps Rescue
    # ==================================================================
    ax = axes[0, 1]
    xb = np.arange(4)
    wb = 0.36

    def _fmt_pct(val: float) -> str:
        # Standard half-up rounding so 81.25% prints as 81.3%
        return f"{val + 1e-9:.1f}%"

    ax.bar(
        xb - wb / 2, base_pct, wb,
        color="#2563eb", edgecolor="#1e3a8a", lw=0.85, alpha=0.90,
        label=r"Baseline ($dt \approx 7.5$ ps; $209/256$ OK)",
        zorder=3,
    )

    if n_rescued > 0:
        # Auto-switched mode once rescue JSONs exist!
        ax.bar(
            xb + wb / 2, merged_pct, wb,
            color="#16a34a", edgecolor="#14532d", lw=0.85, alpha=0.92,
            label=f"Post-Rescue ($dt=3.5$ ps; {sum(merged_ok_bin)}/256 OK, +{n_rescued})",
            zorder=3,
        )
        for i in range(4):
            ax.text(
                xb[i] - wb / 2, base_pct[i] - 3.0,
                f"{base_ok_bin[i]}/{base_tot_bin[i]}\n{_fmt_pct(base_pct[i])}",
                ha="center", va="top", fontsize=6.4, fontweight="bold", color="white", zorder=5,
            )
            gain = merged_ok_bin[i] - base_ok_bin[i]
            gain_str = f" (+{gain})" if gain > 0 else ""
            ax.text(
                xb[i] + wb / 2, merged_pct[i] + 2.0,
                f"{merged_ok_bin[i]}/{base_tot_bin[i]}{gain_str}\n{_fmt_pct(merged_pct[i])}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#15803d", zorder=5,
            )
    else:
        # Pre-completion mode: baseline + hatched 47x rescue queued target bar
        queued_pct = np.array([100.0 * q / t for q, t in zip(queued_bin, base_tot_bin)])
        ax.bar(
            xb + wb / 2, base_pct, wb,
            color="#dbeafe", edgecolor="#64748b", lw=0.75, alpha=0.72, zorder=3,
        )
        ax.bar(
            xb + wb / 2, queued_pct, wb, bottom=base_pct,
            color="#dcfce7", edgecolor="#15803d", lw=0.9, hatch="///", alpha=0.92,
            label=f"{len(rescue_queued_ids)}$\\times$ H100 $dt=3.5$ ps rescue queued",
            zorder=3,
        )
        for i in range(4):
            ax.text(
                xb[i] - wb / 2, base_pct[i] - 3.0,
                f"{base_ok_bin[i]}/{base_tot_bin[i]}\n{_fmt_pct(base_pct[i])}",
                ha="center", va="top", fontsize=6.5, fontweight="bold", color="white", zorder=5,
            )
            ax.text(
                xb[i] + wb / 2, 102.2,
                f"+{queued_bin[i]}\nqueued",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#15803d", zorder=5,
            )

    ax.axhline(100.0, color="#64748b", ls=":", lw=0.95, zorder=2)

    # Diagnostic callout cleanly separated above legend
    if n_rescued > 0:
        msg_b = (
            f"Long-channel guard bottleneck:\n"
            f"$55$–$66$ mm: {_fmt_pct(base_pct[3])} $\\rightarrow$ {_fmt_pct(merged_pct[3])}\n"
            f"via $dt=3.5$ ps rescue (+{n_rescued} total)"
        )
    else:
        msg_b = (
            "Long-channel guard bottleneck:\n"
            "29/47 trips in 55–66 mm (15–16 $\\mu$s)\n"
            "at $dt\\approx 7.5$ ps $\\rightarrow$ $dt=3.5$ ps rescue"
        )
    ax.text(
        0.025, 0.23, msg_b,
        transform=ax.transAxes, fontsize=6.7, fontweight="bold", color="#0f172a",
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#94a3b8", lw=0.85, alpha=0.96),
        zorder=6,
    )

    ax.set_xticks(xb)
    ax.set_xticklabels([f"{lbl}\n($n={t}$)" for lbl, t in zip(BIN_LABELS_27D, base_tot_bin)], fontsize=7.6)
    ax.set_ylim(0.0, 120.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Wave 2 Guard Survival Rate [%]")
    ax.set_title(r"(b) Wave 2 ($8$–$16\ \mu$s) Stability Bottleneck & $dt=3.5$ ps Rescue", fontweight="bold", pad=6)
    ax.legend(loc="lower left", bbox_to_anchor=(0.015, 0.015), frameon=True, facecolor="white", framealpha=0.96, fontsize=6.8)

    # ==================================================================
    # Panel (c): Steady-State 4D Pareto Frontier (theta_90 vs Thrust)
    # ==================================================================
    ax = axes[1, 0]
    T_all = ob_c[:, 0]
    th_all = ob_c[:, 2]

    mask_base_nonpf = (~is_res_c) & (~is_pf_c)
    mask_base_pf = (~is_res_c) & is_pf_c
    mask_res_all = is_res_c

    # Non-Pareto clean baseline designs
    sc_bg = ax.scatter(
        T_all[mask_base_nonpf], th_all[mask_base_nonpf],
        c=L_c[mask_base_nonpf], cmap="viridis", vmin=24.0, vmax=66.0,
        s=26, alpha=0.68, edgecolors="#334155", lw=0.35, zorder=3,
    )
    # 4D Pareto baseline designs
    ax.scatter(
        T_all[mask_base_pf], th_all[mask_base_pf],
        c=L_c[mask_base_pf], cmap="viridis", vmin=24.0, vmax=66.0,
        s=62, alpha=0.96, edgecolors="#0f172a", lw=1.15, zorder=5,
    )
    # 2D lower-right Pareto envelope guide line
    env_T, env_th = _pareto_2d_envelope(T_all, th_all)
    ax.plot(env_T, env_th, color="#0f172a", ls="--", lw=1.05, alpha=0.65, zorder=4)

    # Rescued dt=3.5 ps clean designs (gold-outlined stars)
    if np.any(mask_res_all):
        ax.scatter(
            T_all[mask_res_all], th_all[mask_res_all],
            c=L_c[mask_res_all], cmap="viridis", vmin=24.0, vmax=66.0,
            marker="*", s=195, alpha=0.98, edgecolors="#f59e0b", lw=1.25, zorder=8,
        )

    x_hi = max(47.5, float(np.max(T_all)) * 1.08)

    # 17D COTS plume floor reference placed in clear right-hand empty region below line
    ax.axhline(54.5, color="#64748b", ls=":", lw=1.05, alpha=0.85, zorder=2)
    ax.text(
        x_hi - 0.6, 53.7, "17D COTS floor\n(54.5°)",
        ha="right", va="top", fontsize=6.4, color="#475569", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
    )

    # Annotate key champions with generous non-overlapping placement
    by_id = {d["design_id"]: i for i, d in enumerate(clean)}
    champ_specs = [
        ("w27s_d0196", "d0196 (55.6 mm)\n36.5°, 14.2 mN", (24, -4), "left"),
        ("w27s_d0203", "d0203 (57.0 mm)\n41.8°, 14.2 mN", (26, -1), "left"),
        ("w27s_d0218", "d0218 (59.4 mm)\n51.4°, 32.6 mN", (18, -36), "left"),
    ]
    for cid, txt, offs, ha_align in champ_specs:
        if cid in by_id:
            idx = by_id[cid]
            ax.annotate(
                txt, (T_all[idx], th_all[idx]),
                xytext=offs, textcoords="offset points",
                fontsize=6.5, fontweight="bold", color="#0f172a", ha=ha_align, va="center",
                arrowprops=dict(arrowstyle="->", color="#334155", lw=0.85, shrinkA=0, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94a3b8", lw=0.7, alpha=0.95),
                zorder=9,
            )

    # Highlight 3 signature dt=3.5 ps rescues in wide-open whitespace (zero overlaps!)
    if np.any(mask_res_all):
        featured_stars = [
            ("w27s_d0245", r"$\star$ d0245 (56 mm)" + "\n45.2°, 7.9 mN", (-14, -32), "center"),
            ("w27s_d0211", r"$\star$ d0211 (55 mm, 100khr)" + "\n58.0°, 5.0 mN", (70, -14), "left"),
            ("w27s_d0090", r"$\star$ d0090 (39 mm, Al$_2$O$_3$)" + "\n64.7°, 9.9 mN", (26, -14), "left"),
        ]
        for cid, txt, offs, ha_align in featured_stars:
            if cid in by_id:
                idx = by_id[cid]
                ax.annotate(
                    txt, (T_all[idx], th_all[idx]),
                    xytext=offs, textcoords="offset points",
                    fontsize=6.3, fontweight="bold", color="#92400e", ha=ha_align, va="center",
                    arrowprops=dict(arrowstyle="->", color="#d97706", lw=0.9, shrinkA=0, shrinkB=4),
                    bbox=dict(boxstyle="round,pad=0.18", fc="#fffbeb", ec="#f59e0b", lw=0.8, alpha=0.96),
                    zorder=10,
                )

    cb = fig.colorbar(sc_bg, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("Channel Length $L$ [mm]", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.3)

    ax.set_xlim(-1.0, x_hi)
    ax.set_ylim(33.0, 75.5)
    ax.set_xlabel("Steady-State Thrust $T$ [mN]")
    ax.set_ylabel(r"Steady-State Plume $\theta_{90}$ [deg] (lower better)")
    ax.set_title(
        f"(c) Steady-State 4D Pareto Frontier (Clean $n={len(clean)}$, {int(is_pf_c.sum())} Pareto)",
        fontweight="bold", pad=6,
    )

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", markeredgecolor="#334155", markersize=5.5, label="Clean Wave 2 (non-Pareto)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#22c55e", markeredgecolor="#0f172a", markeredgewidth=1.1, markersize=7.0, label="4D Pareto optimal"),
        Line2D([0], [0], color="#0f172a", ls="--", lw=1.05, alpha=0.7, label=r"2D $(T,\theta_{90})$ envelope"),
    ]
    if np.any(mask_res_all):
        leg_handles.append(
            Line2D(
                [0], [0], marker="*", color="w", markerfacecolor="#fde047",
                markeredgecolor="#d97706", markeredgewidth=1.0, markersize=9.5,
                label=f"Rescued $dt=3.5$ ps ($n={int(is_res_c.sum())}$)",
            )
        )
    ax.legend(handles=leg_handles, loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)

    # ==================================================================
    # Panel (d): Length-Stratified Steady-State Performance & Win Rate
    # ==================================================================
    ax = axes[1, 1]
    xd = np.arange(4)
    bar_cols = ["#0ea5e9", "#0ea5e9", "#0284c7", "#15803d"]
    bar_edges = ["#0369a1", "#0369a1", "#0c4a6e", "#14532d"]

    ax.bar(
        xd, bin_win_pct, width=0.52,
        color=bar_cols, edgecolor=bar_edges, lw=0.9, alpha=0.86,
        zorder=3,
    )

    win_ymax = max(31.5, max(bin_win_pct) * 1.65)
    ax.set_ylim(0.0, win_ymax)
    ax.set_ylabel("4D Pareto Win Rate [%]", color="#0c4a6e")
    ax.tick_params(axis="y", labelcolor="#0c4a6e")

    for i in range(4):
        ax.text(
            xd[i], bin_win_pct[i] + 0.6,
            f"{bin_win_pct[i]:.1f}%\n({bin_n_pf[i]}/{bin_n_clean[i]})",
            ha="center", va="bottom", fontsize=6.8,
            fontweight="bold", color="#14532d" if i == 3 else "#0c4a6e",
        )

    # Secondary y-axis: Median Steady Thrust (mN)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#c2410c")
    ax2.grid(False)

    ax2.plot(
        xd, bin_med_T, "o-", color="#ea580c", lw=2.2, ms=6.8,
        markerfacecolor="#fb923c", markeredgecolor="#7c2d12", markeredgewidth=1.0,
        zorder=6,
    )
    t_ymax = max(10.8, max(bin_med_T) * 1.82)
    ax2.set_ylim(0.0, t_ymax)
    ax2.set_ylabel("Median Steady Thrust $T_{\\mathrm{med}}$ [mN]", color="#c2410c")
    ax2.tick_params(axis="y", labelcolor="#c2410c")

    # Place all 4 median thrust pills cleanly below their markers (zero overlap with bar labels!)
    for i in range(4):
        ax2.annotate(
            f"{bin_med_T[i]:.2f} mN",
            (xd[i], bin_med_T[i]),
            xytext=(0, -15), textcoords="offset points",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#9a3412",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#fdba74", lw=0.75, alpha=0.94),
            zorder=7,
        )

    # Upper annotation strip: Min Plume theta_90 per stratum
    strip_y = win_ymax * 0.91
    for i in range(4):
        fc_pill = "#dcfce7" if i == 3 else "#f1f5f9"
        ec_pill = "#16a34a" if i == 3 else "#94a3b8"
        tc_pill = "#14532d" if i == 3 else "#334155"
        ax.text(
            xd[i], strip_y,
            f"min $\\theta_{{90}}$:\n{bin_min_th[i]:.1f}°",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=tc_pill,
            bbox=dict(boxstyle="round,pad=0.22", fc=fc_pill, ec=ec_pill, lw=0.85, alpha=0.96),
            zorder=8,
        )

    ax.set_xticks(xd)
    ax.set_xticklabels(
        [f"{lbl}\n($n={ncl}$)" for lbl, ncl in zip(BIN_LABELS_27D, bin_n_clean)],
        fontsize=7.6,
    )
    ax.set_title(r"(d) Length-Stratified Steady Performance ($24 \rightarrow 66$ mm)", fontweight="bold", pad=6)

    # Combined clean legend cleanly placed below the min-theta90 strip, above the bars
    h1 = Patch(facecolor="#0284c7", edgecolor="#0c4a6e", lw=0.8, label="4D Pareto Win Rate [%]")
    h2 = Patch(facecolor="#15803d", edgecolor="#14532d", lw=0.8, label="Ultra-Long Stratum (55–66 mm)")
    h3 = Line2D([0], [0], color="#ea580c", lw=2.2, marker="o", markersize=6.2, markerfacecolor="#fb923c", markeredgecolor="#7c2d12", label="Median Steady Thrust [mN]")
    ax.legend(
        handles=[h1, h2, h3],
        loc="upper left", bbox_to_anchor=(0.01, 0.82),
        frameon=True, facecolor="white", framealpha=0.94, fontsize=6.4,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
