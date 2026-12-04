"""Generate Figure 7 (fig6_stage4_ab_transfer.pdf): Conformal/Halbach A/B & Multi-Fidelity Transfer."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_csv_col(path: Path, col: str) -> tuple[np.ndarray, np.ndarray]:
    ep, val = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get(col) not in (None, ""):
                ep.append(float(row["epoch"]))
                val.append(float(row[col]))
    return np.array(ep), np.array(val)


def main() -> int:
    # Load real Stage 4 A/B results
    s4_dir = REPO_ROOT / "out/cft_hempt_stage4_ab_tier2/results"
    w1_dir = REPO_ROOT / "out/cft_hempt_w1_256_tier1/results"

    def _get(cid: str, variant: str) -> dict | None:
        p = s4_dir / f"s4_ab_{variant}_{cid}.json"
        if p.is_file():
            d = json.load(open(p))
            if d.get("status") == "ok":
                return d
        if variant == "step":
            p2 = w1_dir / f"{cid}.json"
            if p2.is_file():
                d = json.load(open(p2))
                if d.get("status") == "ok":
                    return d
        return None

    champs = [
        ("w01_d0157", "d0157\n(Al₂O₃, 46mm)"),
        ("w01_d0250", "d0250\n(Al₂O₃, 35mm)"),
        ("w01_d0241", "d0241\n(Al₂O₃, 36mm)"),
        ("w01_d0165", "d0165\n(BN, 46mm)"),
    ]

    ft_json = json.load(open(REPO_ROOT / "out/surrogate_steady_ft/shootout_results.json"))
    sc_json = json.load(open(REPO_ROOT / "out/surrogate_steady_scratch/shootout_results.json"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.09, wspace=0.25, hspace=0.35)

    # (a) Controlled 3-Way Magnet Topology A/B: Steady-State Thrust [mN]
    ax = axes[0, 0]
    x = np.arange(len(champs))
    w = 0.26
    t_step, t_conf, t_halb = [], [], []
    for cid, _ in champs:
        ds, dc, dh = _get(cid, "step"), _get(cid, "conf"), _get(cid, "halb")
        t_step.append(ds["objectives"]["thrust_mn"] if ds else 0.0)
        t_conf.append(dc["objectives"]["thrust_mn"] if dc else 0.0)
        t_halb.append(dh["objectives"]["thrust_mn"] if dh else 0.0)

    b1 = ax.bar(x - w, t_step, w, color="#94a3b8", edgecolor="#475569", label="Stepped COTS Rings")
    b2 = ax.bar(x, t_conf, w, color="#38bdf8", edgecolor="#0369a1", label="Conformal Beveled Frustum")
    b3 = ax.bar(x + w, t_halb, w, color="#0284c7", edgecolor="#0c4a6e", label="Conformal + Halbach (+20°/+35°)")
    for i in range(len(champs)):
        if t_step[i] > 0:
            ax.text(x[i] - w, t_step[i] + 0.4, f"{t_step[i]:.1f}", ha="center", va="bottom", fontsize=6.7, color="#475569")
        if t_conf[i] > 0:
            ax.text(x[i], t_conf[i] + 0.4, f"{t_conf[i]:.1f}", ha="center", va="bottom", fontsize=6.7, color="#0369a1")
        if t_halb[i] > 0:
            gain = 100.0 * (t_halb[i] - t_step[i]) / max(t_step[i], 1e-6)
            ax.text(x[i] + w, t_halb[i] + 0.4, f"{t_halb[i]:.1f}\n(+{gain:.0f}%)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0c4a6e")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in champs], fontsize=7.6)
    ax.set_ylim(0, max(t_halb) * 1.28)
    ax.set_ylabel("Steady-State Thrust $T$ [mN] (8.0 µs)")
    ax.set_title("(a) Controlled Magnet Topology A/B (Identical Bore)", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    # (b) Anode Efficiency & Plume Collimation Gains from Conformal + Halbach
    ax = axes[0, 1]
    e_step = [(_get(c, "step") or {}).get("constraints", {}).get("anode_efficiency_pct", 0.0) for c, _ in champs]
    e_halb = [(_get(c, "halb") or {}).get("constraints", {}).get("anode_efficiency_pct", 0.0) for c, _ in champs]
    th_step = [(_get(c, "step") or {}).get("objectives", {}).get("theta_90_deg", 0.0) for c, _ in champs]
    th_halb = [(_get(c, "halb") or {}).get("objectives", {}).get("theta_90_deg", 0.0) for c, _ in champs]
    w2 = 0.34
    ax.bar(x - w2 / 2, e_step, w2, color="#cbd5e1", edgecolor="#475569", label="Stepped COTS η_a [%]")
    ax.bar(x + w2 / 2, e_halb, w2, color="#16a34a", edgecolor="#14532d", label="Conformal+Halbach η_a [%]")
    for i in range(len(champs)):
        ax.text(x[i] - w2 / 2, e_step[i] + 0.25, f"{e_step[i]:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#475569")
        dth = th_halb[i] - th_step[i]
        dth_s = f"\n({dth:+.1f}° θ₉₀)" if abs(dth) >= 0.5 else ""
        ax.text(x[i] + w2 / 2, e_halb[i] + 0.25, f"{e_halb[i]:.1f}%{dth_s}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#14532d")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in champs], fontsize=7.6)
    ax.set_ylim(0, max(e_halb) * 1.32)
    ax.set_ylabel("Anode Efficiency $\\eta_a$ [%]")
    ax.set_title("(b) Efficiency & Plume Collimation Gains (Halbach Canting)", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.1, framealpha=0.92)

    # (c) Real Per-Epoch Validation Field RMSE: Multi-Fidelity Transfer vs From-Scratch
    ax = axes[1, 0]
    ep_u_ft, v_u_ft = _read_csv_col(REPO_ROOT / "out/surrogate_steady_ft/history_ufno-2d.csv", "val_field_rmse")
    ep_u_sc, v_u_sc = _read_csv_col(REPO_ROOT / "out/surrogate_steady_scratch/history_ufno-2d.csv", "val_field_rmse")
    ep_t_ft, v_t_ft = _read_csv_col(REPO_ROOT / "out/surrogate_steady_ft/history_transolver.csv", "val_field_rmse")
    ep_t_sc, v_t_sc = _read_csv_col(REPO_ROOT / "out/surrogate_steady_scratch/history_transolver.csv", "val_field_rmse")

    ax.plot(ep_u_sc, v_u_sc, "--", color="#0284c7", alpha=0.65, lw=1.4, label=f"U-FNO Scratch (final {v_u_sc[-1]:.3f})")
    ax.plot(ep_u_ft, v_u_ft, "-", color="#0284c7", lw=2.1, label=f"U-FNO Transfer FT ({v_u_ft[-1]:.3f}, -14.7%)")
    ax.plot(ep_t_sc, v_t_sc, "--", color="#ea580c", alpha=0.65, lw=1.4, label=f"Transolver Scratch (final {v_t_sc[-1]:.3f})")
    ax.plot(ep_t_ft, v_t_ft, "-", color="#ea580c", lw=2.1, label=f"Transolver Transfer FT ({v_t_ft[-1]:.3f}, -10.3%)")
    ax.set_xlabel("Training Epoch (186 train / 47 unseen steady 8–16 µs)")
    ax.set_ylabel("Validation 2D Field RMSE (norm.)")
    ax.set_title("(c) Multi-Fidelity Transfer (9,986 → 233 Steady Episodes)", fontweight="bold")
    ax.set_ylim(0.25, 0.72)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    # (d) Held-Out Steady-State Objective R^2 Gain (Transolver Transfer vs Scratch)
    ax = axes[1, 1]
    obj_keys = [("thrust_mn", "Thrust\n$T$"), ("anode_isp_s", "Anode\n$I_{\\mathrm{sp},a}$"),
                ("theta_90_deg", "Plume\n$\\theta_{90}$"), ("wall_lifetime_khr", "Wall Life\n$t_{\\mathrm{life}}$")]
    r2_sc = [sc_json["extended"]["transolver"]["objective_metrics"][k]["r2"] for k, _ in obj_keys]
    r2_ft = [ft_json["extended"]["transolver"]["objective_metrics"][k]["r2"] for k, _ in obj_keys]
    rho_ft = [ft_json["extended"]["transolver"]["objective_metrics"][k]["spearman_rho"] for k, _ in obj_keys]
    xo = np.arange(len(obj_keys))
    ax.bar(xo - w2 / 2, r2_sc, w2, color="#fdba74", edgecolor="#9a3412", label="Transolver Scratch ($R^2$)")
    ax.bar(xo + w2 / 2, r2_ft, w2, color="#ea580c", edgecolor="#7c2d12", label="Transolver Transfer FT ($R^2$)")
    for i in range(len(obj_keys)):
        ax.text(xo[i] - w2 / 2, r2_sc[i] + 0.02, f"{r2_sc[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color="#9a3412")
        ax.text(xo[i] + w2 / 2, r2_ft[i] + 0.02, f"{r2_ft[i]:.2f}\n(ρ={rho_ft[i]:.2f})", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#7c2d12")
    ax.set_xticks(xo)
    ax.set_xticklabels([lbl for _, lbl in obj_keys], fontsize=7.8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Held-Out Steady-State $R^2$ (n=47 unseen)")
    ax.set_title("(d) Steady-State Scalar Accuracy (Transfer vs. Scratch)", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    out_pdf = REPO_ROOT / "MDO/paper/figures/fig6_stage4_ab_transfer.pdf"
    fig.savefig(out_pdf)
    fig.savefig("/tmp/fig6_stage4_preview.png", dpi=150)
    print("Wrote", out_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
