#!/usr/bin/env python3
"""Generate Figure 11 (fig11_surrogate_vs_pic.pdf):
Neural Operator Evaluation — Side-by-Side 1:1 Physical 2D Plasma-Field
Reconstruction (Ground-Truth GraPHIC PIC vs. U-FNO vs. Transolver vs. Signed
Error) & Held-Out Steady-State Scalar Parity across 47 Unseen Validation
Thrusters (plus Live Zero-Shot 27D Halbach/Beveled Transfer Check).

Outputs:
  MDO/paper/figures/fig11_surrogate_vs_pic.pdf
  /tmp/fig11_preview.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "surrogate-models"))

from common.dataset import NormalizationStats, apply_normalization, collate_surrogate_batch  # noqa: E402
from common.registry import build_method  # noqa: E402

OUT_PDF = REPO_ROOT / "MDO/paper/figures/fig11_surrogate_vs_pic.pdf"
OUT_PNG = Path("/tmp/fig11_preview.png")

SHOWCASE_VAL_IDX = 11  # p0_episode_w01_d0019 (unseen steady-state 13.88 mN, 1209 s, L=42.4 mm)


def _r2_rho_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1.0e-12)
    rho = float(spearmanr(y_true, y_pred)[0])
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return r2, rho, mae


def _run_live_wave2_zeroshot() -> dict[str, dict[str, np.ndarray]]:
    """Run live PyTorch inference on the 6 unseen 27D beveled/Halbach Wave 2 champions."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ep_paths = sorted((REPO_ROOT / "out/cft_hempt_27d_w2_256_tier1/episodes").glob("episode_*.npz"))
    raw_eps = []
    names = []
    for p in ep_paths:
        z = np.load(p)
        names.append(p.stem.replace("episode_", ""))
        raw_eps.append({
            "grid_inputs": torch.from_numpy(z["grid_inputs"]).float(),
            "plasma_mask": torch.from_numpy(z["plasma_mask"]).float(),
            "target_fields": torch.from_numpy(z["target_fields"]).float(),
            "global_params": torch.from_numpy(z["global_params"]).float(),
            "target_objectives": torch.from_numpy(z["target_objectives"]).float(),
        })

    out_res: dict[str, dict[str, np.ndarray]] = {"names": np.array(names)}
    for suite in ("surrogate_steady_ft", "surrogate_unified_20k"):
        stats = NormalizationStats.load(REPO_ROOT / f"out/{suite}/norm_stats.npz")
        norm_eps = [apply_normalization(s, stats) for s in raw_eps]
        batch = collate_surrogate_batch(norm_eps, fidelity_id="tier0_2d").to(dev)
        ck = torch.load(REPO_ROOT / f"out/{suite}/transolver.pt", map_location=dev, weights_only=False)
        model = build_method(
            ck["method"],
            input_channels=int(ck["input_channels"]),
            output_channels=int(ck["output_channels"]),
            global_param_dim=int(ck["global_param_dim"]),
            num_objectives=int(ck["num_objectives"]),
        ).to(dev)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        with torch.no_grad():
            pred = model(batch, mode="full_field")
        o_std = stats.obj_std.to(dev)[None, :]
        o_mean = stats.obj_mean.to(dev)[None, :]
        pred_o = (pred.objective_mean.float() * o_std + o_mean).cpu().numpy()
        true_o = (batch.target_objectives.float() * o_std + o_mean).cpu().numpy()
        out_res[suite] = {"pred_obj": pred_o, "true_obj": true_o}
    return out_res


def _draw_thruster_overlay(
    ax: plt.Axes,
    z_pts_mm: np.ndarray,
    r_pts_mm: np.ndarray,
    t_wall_mm: float,
    z_exit_mm: float,
    r_max_mm: float,
) -> None:
    """Overlay exact 4-station ceramic channel wall & exit plane on a 1:1 2D field panel."""
    # Ceramic wall cross-section polygon
    poly_z = np.concatenate([z_pts_mm, z_pts_mm[::-1]])
    poly_r = np.concatenate([r_pts_mm, (r_pts_mm + t_wall_mm)[::-1]])
    wall_poly = Polygon(
        np.column_stack([poly_z, poly_r]),
        closed=True,
        facecolor="#94a3b8",
        edgecolor="#0f172a",
        linewidth=0.85,
        alpha=0.85,
        zorder=5,
    )
    ax.add_patch(wall_poly)
    # Crisp inner plasma-wall interface line
    ax.plot(z_pts_mm, r_pts_mm, color="#0f172a", lw=1.05, zorder=6)
    # Outer housing / non-plasma body shading behind wall
    body_z = np.concatenate([z_pts_mm, [z_exit_mm, 0.0]])
    body_r = np.concatenate([r_pts_mm + t_wall_mm, [r_max_mm, r_max_mm]])
    body_poly = Polygon(
        np.column_stack([body_z, body_r]),
        closed=True,
        facecolor="#e2e8f0",
        edgecolor="none",
        alpha=0.92,
        zorder=4,
    )
    ax.add_patch(body_poly)
    # Exit plane vertical dashed reference
    ax.axvline(z_exit_mm, color="#0f172a", ls="--", lw=0.85, alpha=0.75, zorder=7)


def main() -> int:
    # Load held-out steady-state validation predictions (n=47 completely unseen designs)
    u_npz = np.load(REPO_ROOT / "out/surrogate_steady_ft/val_predictions_ufno-2d.npz", allow_pickle=True)
    t_npz = np.load(REPO_ROOT / "out/surrogate_steady_ft/val_predictions_transolver.npz", allow_pickle=True)
    ft_meta = json.loads((REPO_ROOT / "out/surrogate_steady_ft/shootout_results.json").read_text())

    # Showcase unseen design: w01_d0019 (idx=11)
    val_id = str(u_npz["val_design_ids"][SHOWCASE_VAL_IDX])
    design_id = val_id.split("episode_")[-1]
    design_json = json.loads((REPO_ROOT / f"out/cft_hempt_w1_256_tier1/results/{design_id}.json").read_text())
    p = design_json["params"]

    l1, l2, l3 = float(p["l_stage1_mm"]), float(p["l_stage2_mm"]), float(p["l_stage3_mm"])
    z_exit_mm = l1 + l2 + l3
    dz_mm = z_exit_mm / 68.0
    z_max_mm = (68 + 60) * dz_mm
    r_max_mm = 48.0
    t_wall_mm = float(p["wall_thickness_mm"])
    z_pts_mm = np.array([0.0, l1, l1 + l2, z_exit_mm], dtype=np.float64)
    r_pts_mm = np.array([p["r_anode_mm"], p["r_c1_mm"], p["r_c2_mm"], p["r_exit_mm"]], dtype=np.float64)

    iu = int(np.where(u_npz["diagnostic_indices"] == SHOWCASE_VAL_IDX)[0][0])
    it = int(np.where(t_npz["diagnostic_indices"] == SHOWCASE_VAL_IDX)[0][0])
    mask = u_npz["diagnostic_masks"][iu, 0].astype(bool)

    phi_gt = u_npz["diagnostic_true_fields"][iu, 0].astype(np.float64)
    phi_uf = u_npz["diagnostic_pred_fields"][iu, 0].astype(np.float64)
    phi_tr = t_npz["diagnostic_pred_fields"][it, 0].astype(np.float64)
    phi_err = phi_tr - phi_gt

    ne_gt = u_npz["diagnostic_true_fields"][iu, 1].astype(np.float64)
    ne_uf = u_npz["diagnostic_pred_fields"][iu, 1].astype(np.float64)
    ne_tr = t_npz["diagnostic_pred_fields"][it, 1].astype(np.float64)
    ne_err = ne_tr - ne_gt

    def _fmetrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
        diff = pred[mask] - gt[mask]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        rel_l2 = 100.0 * float(np.sqrt(np.sum(diff ** 2) / max(float(np.sum(gt[mask] ** 2)), 1e-12)))
        return rmse, rel_l2

    phi_u_rmse, phi_u_l2 = _fmetrics(phi_uf, phi_gt)
    phi_t_rmse, phi_t_l2 = _fmetrics(phi_tr, phi_gt)
    ne_u_rmse, ne_u_l2 = _fmetrics(ne_uf, ne_gt)
    ne_t_rmse, ne_t_l2 = _fmetrics(ne_tr, ne_gt)

    u_ms = float(ft_meta["extended"]["ufno-2d"]["infer_ms_per_sample"])
    t_ms = float(ft_meta["extended"]["transolver"]["infer_ms_per_sample"])

    # Live PyTorch zero-shot check on 6 unseen 27D Wave 2 champions
    w2_zs = _run_live_wave2_zeroshot()

    # Plotting setup
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
    })

    fig = plt.figure(figsize=(11.6, 8.2), dpi=220)
    fig.patch.set_facecolor("white")

    # Top banner title describing the unseen steady-state showcase design
    mat_lbl = "Al$_2$O$_3$" if float(p["wall_eps_r"]) >= 7.0 else "BN"
    fig.suptitle(
        f"Neural Operator vs. GraPHIC PIC-MCC: Unseen Steady-State Thruster ({design_id}: "
        f"{mat_lbl}, $L={z_exit_mm:.1f}$ mm, $V_a={p['v_anode_v']:.0f}$ V, $T={design_json['objectives']['thrust_mn']:.2f}$ mN, "
        f"$I_{{\\mathrm{{sp}},a}}={design_json['objectives']['anode_isp_s']:.0f}$ s)",
        fontsize=9.8,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )

    # Top section: 2 rows x 4 field panels with exact 1:1 aspect ratio and
    # dedicated spacer gap between Col 3's colorbar and Col 4's Signed Error panel.
    gs_top = GridSpec(
        2, 5,
        figure=fig,
        left=0.052, right=0.922, top=0.925, bottom=0.495,
        width_ratios=[1.0, 1.0, 1.0, 0.30, 1.0],
        wspace=0.10, hspace=0.26,
    )

    z_edges = np.linspace(0.0, z_max_mm, phi_gt.shape[1] + 1)
    r_edges = np.linspace(0.0, r_max_mm, phi_gt.shape[0] + 1)

    def _masked(arr: np.ndarray) -> np.ma.MaskedArray:
        return np.ma.masked_where(~mask, arr)

    # Colormaps with clean neutral background for masked non-plasma cells
    cmap_phi = plt.get_cmap("inferno").copy()
    cmap_phi.set_bad("#f1f5f9")
    cmap_ne = plt.get_cmap("viridis").copy()
    cmap_ne.set_bad("#f1f5f9")
    cmap_err = plt.get_cmap("RdBu_r").copy()
    cmap_err.set_bad("#f1f5f9")

    # ---- ROW 1: 2D Potential phi(r, z) [V] ----
    phi_specs = [
        (0, phi_gt, cmap_phi, 0.0, 750.0, "(a1) Ground-Truth PIC-MCC: $\\phi(r,z)$", "PIC Steady (8.0 µs)"),
        (1, phi_uf, cmap_phi, 0.0, 750.0, f"(a2) U-FNO-2D ({u_ms:.1f} ms)", f"RMSE={phi_u_rmse:.1f} V | $L_2$={phi_u_l2:.1f}%"),
        (2, phi_tr, cmap_phi, 0.0, 750.0, f"(a3) Transolver ({t_ms:.1f} ms)", f"RMSE={phi_t_rmse:.1f} V | $L_2$={phi_t_l2:.1f}%"),
        (4, phi_err, cmap_err, -160.0, 160.0, "(a4) Signed Error (Transolver $-$ PIC)", f"Bias={float(np.mean(phi_err[mask])):+.1f} V"),
    ]
    im_phi_main = None
    im_phi_err = None
    ax_phi_col2 = None
    ax_phi_col4 = None
    for col, field, cm, vmin, vmax, title, badge in phi_specs:
        ax = fig.add_subplot(gs_top[0, col])
        im = ax.pcolormesh(z_edges, r_edges, _masked(field), cmap=cm, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
        _draw_thruster_overlay(ax, z_pts_mm, r_pts_mm, t_wall_mm, z_exit_mm, r_max_mm)
        ax.set_xlim(0.0, z_max_mm)
        ax.set_ylim(0.0, r_max_mm)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=8.2, fontweight="bold", pad=4.0, color="#0f172a")
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xticklabels([])
        ax.set_yticks([0, 15, 30, 45])
        if col == 0:
            ax.set_ylabel("Radius $r$ [mm]", fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.text(
            0.97, 0.93, badge,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", alpha=0.92),
            zorder=9,
        )
        if col == 0:
            ax.text(
                z_exit_mm - 2.2, 26.5, "Exit\nplane", ha="right", va="center",
                fontsize=6.1, fontweight="bold", color="#334155", zorder=8,
            )
            im_phi_main = im
        elif col == 2:
            ax_phi_col2 = ax
        elif col == 4:
            ax_phi_col4 = ax
            im_phi_err = im

    # ---- ROW 2: 2D Electron Density log10(n_e) [m^-3] ----
    ne_specs = [
        (0, ne_gt, cmap_ne, 14.0, 20.0, "(b1) Ground-Truth PIC-MCC: $\\log_{10} n_e$", "Range 14–20.3"),
        (1, ne_uf, cmap_ne, 14.0, 20.0, "(b2) U-FNO-2D Reconstruction", f"RMSE={ne_u_rmse:.2f} dec | $L_2$={ne_u_l2:.1f}%"),
        (2, ne_tr, cmap_ne, 14.0, 20.0, "(b3) Transolver Reconstruction", f"RMSE={ne_t_rmse:.2f} dec | $L_2$={ne_t_l2:.1f}%"),
        (4, ne_err, cmap_err, -1.2, 1.2, "(b4) Signed Error (Transolver $-$ PIC)", f"Bias={float(np.mean(ne_err[mask])):+.2f} dec"),
    ]
    im_ne_main = None
    im_ne_err = None
    ax_ne_col2 = None
    ax_ne_col4 = None
    for col, field, cm, vmin, vmax, title, badge in ne_specs:
        ax = fig.add_subplot(gs_top[1, col])
        im = ax.pcolormesh(z_edges, r_edges, _masked(field), cmap=cm, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
        _draw_thruster_overlay(ax, z_pts_mm, r_pts_mm, t_wall_mm, z_exit_mm, r_max_mm)
        ax.set_xlim(0.0, z_max_mm)
        ax.set_ylim(0.0, r_max_mm)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=8.2, fontweight="bold", pad=4.0, color="#0f172a")
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xlabel("Axial $z$ [mm]", fontsize=8.0, labelpad=2)
        ax.set_yticks([0, 15, 30, 45])
        if col == 0:
            ax.set_ylabel("Radius $r$ [mm]", fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.text(
            0.97, 0.93, badge,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", alpha=0.92),
            zorder=9,
        )
        if col == 0:
            im_ne_main = im
        elif col == 2:
            ax_ne_col2 = ax
        elif col == 4:
            ax_ne_col4 = ax
            im_ne_err = im

    # Render once so exact 1:1 axes bounding boxes are finalized, then place pixel-aligned colorbars!
    fig.canvas.draw()
    for ref_ax, mappable, lbl, ticks in [
        (ax_phi_col2, im_phi_main, "$\\phi$ [V]", [0, 250, 500, 750]),
        (ax_phi_col4, im_phi_err, "$\\Delta\\phi$ [V]", [-160, -80, 0, 80, 160]),
        (ax_ne_col2, im_ne_main, "$\\log_{10} n_e$", [14, 16, 18, 20]),
        (ax_ne_col4, im_ne_err, "$\\Delta\\log_{10} n_e$", [-1.2, -0.6, 0.0, 0.6, 1.2]),
    ]:
        bb = ref_ax.get_position()
        cax = fig.add_axes([bb.x1 + 0.008, bb.y0, 0.011, bb.height])
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label(lbl, fontsize=7.4, labelpad=2)
        cb.ax.tick_params(labelsize=6.7, pad=1.5)
        cb.set_ticks(ticks)

    # ---- ROW 3: 3 Scalar Parity Panels across ALL 47 Unseen Steady-State Validation Designs ----
    gs_bot = GridSpec(
        1, 3,
        figure=fig,
        left=0.068, right=0.968, top=0.400, bottom=0.082,
        wspace=0.28,
    )

    yt = u_npz["val_true_objectives"]
    yp_u = u_npz["val_pred_objectives"]
    yp_t = t_npz["val_pred_objectives"]

    parity_specs = [
        (0, "(c1) Steady-State Thrust $T$ [mN]", "PIC Ground Truth $T$ [mN]", "Predicted $T$ [mN]", (-1.0, 19.2), 2.0, False),
        (1, "(c2) Anode Specific Impulse $I_{\\mathrm{sp},a}$ [s]", "PIC Ground Truth $I_{\\mathrm{sp},a}$ [s]", "Predicted $I_{\\mathrm{sp},a}$ [s]", (-60.0, 1750.0), 200.0, False),
        (2, "(c3) Plume Divergence $\\theta_{90}$ [deg]", "PIC Ground Truth $\\theta_{90}$ [deg]", "Predicted $\\theta_{90}$ [deg]", (34.0, 77.0), 4.0, True),
    ]

    for panel_i, (obj_idx, title, xlabel, ylabel, lims, band_half, show_w2_halbach) in enumerate(parity_specs):
        ax = fig.add_subplot(gs_bot[0, panel_i])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        x_gt = yt[:, obj_idx]
        y_uf = yp_u[:, obj_idx]
        y_tr = yp_t[:, obj_idx]
        r2_u, rho_u, mae_u = _r2_rho_mae(x_gt, y_uf)
        r2_t, rho_t, mae_t = _r2_rho_mae(x_gt, y_tr)

        lo, hi = lims
        grid_x = np.linspace(lo, hi, 100)
        ax.fill_between(grid_x, grid_x - band_half, grid_x + band_half, color="#e2e8f0", alpha=0.55, zorder=0)
        ax.plot([lo, hi], [lo, hi], "--", color="#475569", lw=1.05, zorder=1, label="$y = x$ identity")

        ax.scatter(
            x_gt, y_uf,
            s=22, facecolors="none", edgecolors="#0284c7", linewidths=0.95, alpha=0.78, zorder=3,
            label=f"U-FNO ($R^2$={r2_u:.2f}, $\\rho$={rho_u:.2f})",
        )
        ax.scatter(
            x_gt, y_tr,
            s=26, c="#ea580c", edgecolors="#7c2d12", linewidths=0.45, alpha=0.88, zorder=4,
            label=f"Transolver ($R^2$={r2_t:.2f}, $\\rho$={rho_t:.2f})",
        )
        # Highlight showcased unseen design w01_d0019
        ax.scatter(
            [x_gt[SHOWCASE_VAL_IDX]], [y_tr[SHOWCASE_VAL_IDX]],
            s=95, marker="*", c="#facc15", edgecolors="#0f172a", linewidths=0.75, zorder=6,
            label=f"Shown: {design_id}" if panel_i == 0 else None,
        )

        # On (c3), overlay zero-shot 27D beveled/Halbach Wave 2 champions from unified_20k Transolver
        # demonstrating 27D Halbach exit-lens collimation capture below the 54.5 deg 17D COTS floor!
        if show_w2_halbach:
            w2_true_th = w2_zs["surrogate_unified_20k"]["true_obj"][:, 2]
            w2_u20k_th = w2_zs["surrogate_unified_20k"]["pred_obj"][:, 2]
            ax.scatter(
                w2_true_th, w2_u20k_th,
                s=34, marker="D", c="#16a34a", edgecolors="#14532d", linewidths=0.6, alpha=0.92, zorder=5,
                label="27D Halbach (u20k zero-shot)",
            )
            ax.axvline(54.5, color="#64748b", ls=":", lw=0.95, alpha=0.85, zorder=2)
            ax.text(53.7, 36.2, "17D floor\n(54.5°)", ha="right", va="bottom", fontsize=6.5, color="#475569", fontweight="bold")
            # Annotate sharpest champion d0196 (36.5 -> 48.9 deg)
            idx196 = int(np.where(w2_zs["names"] == "w27s_d0196")[0][0])
            ax.annotate(
                "d0196\n(36.5°→48.9°)",
                (w2_true_th[idx196], w2_u20k_th[idx196]),
                xytext=(12, -22), textcoords="offset points",
                fontsize=6.4, fontweight="bold", color="#14532d",
                arrowprops=dict(arrowstyle="->", color="#15803d", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#86efac", alpha=0.92),
                zorder=8,
            )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel, fontsize=8.0)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=5.0, color="#0f172a")
        ax.grid(True, ls=":", alpha=0.45)

        # Clean summary metric pill in bottom-right with zero overlap
        if panel_i == 0:
            ax.legend(loc="upper left", fontsize=6.0, framealpha=0.94, borderpad=0.28, handletextpad=0.35, handlelength=1.4)
            ax.text(
                0.97, 0.04,
                f"n=47 unseen | $\\pm$2 mN band\nTransolver MAE={mae_t:.2f} mN",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.4, color="#334155",
                bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", alpha=0.93),
            )
        elif panel_i == 1:
            ax.legend(loc="upper left", fontsize=6.0, framealpha=0.94, borderpad=0.28, handletextpad=0.35, handlelength=1.4)
            ax.text(
                0.97, 0.04,
                f"n=47 unseen | $\\pm$200 s band\nTransolver MAE={mae_t:.0f} s",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.4, color="#334155",
                bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", alpha=0.93),
            )
        else:
            ax.legend(loc="upper left", fontsize=6.1, framealpha=0.93, borderpad=0.28, handletextpad=0.32)
            ax.text(
                0.97, 0.04,
                f"$\\pm$4° band | Steady MAE={mae_t:.2f}°",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.4, color="#334155",
                bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", alpha=0.93),
            )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
