#!/usr/bin/env python3
"""Surrogate-Guided 27D Pareto Inverse Design using Trained Neural Operators.

Runs a pure neural-operator evolutionary multi-objective search (Sobol Gen 0 +
3 generations of NSGA-II non-dominated sorting with SBX crossover and polynomial
mutation) across the full 27D Beveled/Halbach CFT/HEMPT design space using ONLY
our trained ~1.5 ms Transolver neural operators:
  - ``out/surrogate_unified_20k/transolver.pt`` (19,977-episode 17D+27D operator:
    captures Halbach exit-lens collimation ``theta_90``, 27D magnetic topology,
    and early-ignition thrust/Isp/erosion rankings)
  - ``out/surrogate_steady_ft/transolver.pt`` (steady-state 8-16 us fine-tuned
    operator: captures steady-state thrust, anode Isp, erosion/lifetime, and
    2D plasma fields phi(r,z), log10 n_e(r,z))

Zero PIC evaluations are executed during search. Exact Amperian (Br, Bz, psi)
and Johansen-Colella cut-cell masks are constructed in parallel on CPU and
scored in mini-batches on MPS/CUDA/CPU.

Outputs:
  out/surrogate_inverse_design/candidates.json
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "surrogate-models"))
sys.path.insert(0, str(REPO_ROOT / "MDO"))
sys.path.insert(0, str(REPO_ROOT / "modern" / "src"))

from common.dataset import NormalizationStats  # noqa: E402
from common.contracts import SurrogateBatch  # noqa: E402
from common.registry import build_method  # noqa: E402
from core.pareto import pareto_front_indices  # noqa: E402
from problems.cft_hempt import (  # noqa: E402
    CFTHempt27DMDOProblem,
    FIXED_PLUME_RADIUS_M,
    _signed_distance_piecewise_channel,
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)
from cft_revival.pic2d.cut_cell import CutCellConfig  # noqa: E402
from cft_revival.pic2d.geometry_mesh_bridge import build_effective_mesh_masks  # noqa: E402
from cft_revival.pic2d.models import ChannelGeometry, DielectricWallConfig, Grid2D  # noqa: E402

CFT_OBJECTIVE_NAMES = (
    "thrust_mn",
    "anode_isp_s",
    "theta_90_deg",
    "wall_erosion_mm_khr",
    "anode_efficiency_pct",
    "wall_lifetime_khr",
)

GLOBAL_PARAM_KEYS = (
    "v_anode_v",
    "mass_flow_sccm",
    "r_anode_mm",
    "r_c1_mm",
    "r_c2_mm",
    "r_exit_mm",
    "l_stage1_mm",
    "l_stage2_mm",
    "l_stage3_mm",
    "wall_thickness_mm",
    "wall_eps_r",
    "b_rem_m1_t",
    "b_rem_m2_t",
    "b_rem_m3_t",
    "magnet_thick_mm",
    "exit_ring_shift_mm",
    "aux_magnet_ratio",
)


def _unit_to_params(u: np.ndarray, problem: CFTHempt27DMDOProblem) -> dict[str, float]:
    out: dict[str, float] = {}
    for j, var in enumerate(problem.space.variables):
        val = float(np.clip(u[j], 0.0, 1.0))
        if var.scale == "choice":
            idx = min(int(val * len(var.choices)), len(var.choices) - 1)
            out[var.name] = float(var.choices[idx])
        else:
            out[var.name] = float(var.low + val * (var.high - var.low))
    return out


def _build_single_input(params: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build bit-exact (grid_inputs[11,97,129], plasma_mask[1,97,129], global_params[17])."""
    layout = resolve_cft_hempt_layout(
        params,
        radial_cells=96,
        channel_axial_cells=68,
        plume_axial_cells=60,
    )
    geom = ChannelGeometry(
        bore_radius_m=layout.wall_profile_rz_m[0][1],
        z_min_m=0.0,
        z_max_m=layout.z_exit_m,
        cone_start_z_m=layout.z_c1_m,
        exit_radius_m=layout.wall_profile_rz_m[-1][1],
        plume_radius_m=layout.plume_radius_m,
        plume_length_m=layout.plume_length_m,
        body_dielectric_radius_m=layout.body_dielectric_radius_m,
        wall_profile_rz_m=layout.wall_profile_rz_m,
    )
    grid = Grid2D(geom, radial_cells=layout.radial_cells, axial_cells=layout.axial_cells)
    masks = build_effective_mesh_masks(
        grid,
        dielectric=DielectricWallConfig(
            enabled=True,
            relative_permittivity=layout.wall_eps_r,
            backing_potential_v=0.0,
            outer_radius_m=layout.diel_outer_radius_m,
        ),
        cut_cell=CutCellConfig(enabled=True),
    ).masks

    r_m = grid.r_m
    z_m = grid.z_m
    psi, br, bz = build_cft_hempt_magnetic_field(r_m, z_m, layout)

    r_norm = ((r_m - r_m.min()) / max(float(r_m.max() - r_m.min()), 1.0e-9)).astype(np.float32)
    z_norm = ((z_m - z_m.min()) / max(float(z_m.max() - z_m.min()), 1.0e-9)).astype(np.float32)
    dr_1d = np.full_like(r_norm, float(r_m[1] - r_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    dz_1d = np.full_like(z_norm, float(z_m[1] - z_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

    pm = masks.plasma_node.astype(np.float32)
    dm = masks.dielectric_node.astype(np.float32)
    eps_r = np.where(dm > 0.5, float(layout.wall_eps_r), 1.0).astype(np.float32)
    sdf = _signed_distance_piecewise_channel(r_m, z_m, layout)

    br32 = br.astype(np.float32)
    bz32 = bz.astype(np.float32)
    b_mag = np.hypot(br32, bz32).astype(np.float32)
    psi32 = psi.astype(np.float32)
    psi_norm = psi32 / max(float(np.max(np.abs(psi32))), 1.0e-12)

    grid_inputs = np.stack([R, Z, DR, DZ, sdf, pm, eps_r, br32, bz32, b_mag, psi_norm], axis=0).astype(np.float32)
    global_params = np.array([float(params[k]) for k in GLOBAL_PARAM_KEYS], dtype=np.float32)
    return grid_inputs, pm[None, ...], global_params


def _load_transolver(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_method(
        ck["method"],
        input_channels=int(ck["input_channels"]),
        output_channels=int(ck["output_channels"]),
        global_param_dim=int(ck["global_param_dim"]),
        num_objectives=int(ck["num_objectives"]),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def _score_batch(
    params_list: list[dict[str, float]],
    model_u20k: torch.nn.Module,
    stats_u20k: NormalizationStats,
    model_sft: torch.nn.Module,
    stats_sft: NormalizationStats,
    device: torch.device,
    executor: concurrent.futures.ProcessPoolExecutor,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Build exact 27D inputs in parallel and run batched neural-operator inference."""
    t0 = time.perf_counter()
    built = list(executor.map(_build_single_input, params_list, chunksize=16))
    t_geom = time.perf_counter() - t0

    gi_all = np.stack([b[0] for b in built], axis=0)
    pm_all = np.stack([b[1] for b in built], axis=0)
    gp_all = np.stack([b[2] for b in built], axis=0)

    n = len(params_list)
    u20k_obj = np.zeros((n, 6), dtype=np.float32)
    sft_obj = np.zeros((n, 6), dtype=np.float32)
    # Also track predicted steady-state field peak log10(ne) and phi_max for physics sanity
    sft_diag = np.zeros((n, 3), dtype=np.float32)  # [max_log10_ne, max_phi_v, min_phi_v]

    u_in_m = stats_u20k.input_mean.to(device)[None, :, None, None]
    u_in_s = stats_u20k.input_std.to(device)[None, :, None, None]
    u_p_m = stats_u20k.param_mean.to(device)[None, :]
    u_p_s = stats_u20k.param_std.to(device)[None, :]
    u_o_m = stats_u20k.obj_mean.to(device)[None, :]
    u_o_s = stats_u20k.obj_std.to(device)[None, :]

    s_in_m = stats_sft.input_mean.to(device)[None, :, None, None]
    s_in_s = stats_sft.input_std.to(device)[None, :, None, None]
    s_p_m = stats_sft.param_mean.to(device)[None, :]
    s_p_s = stats_sft.param_std.to(device)[None, :]
    s_o_m = stats_sft.obj_mean.to(device)[None, :]
    s_o_s = stats_sft.obj_std.to(device)[None, :]
    s_t_m = stats_sft.target_mean.to(device)[None, :, None, None]
    s_t_s = stats_sft.target_std.to(device)[None, :, None, None]

    t1 = time.perf_counter()
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        gi_t = torch.from_numpy(gi_all[i0:i1]).to(device)
        pm_t = torch.from_numpy(pm_all[i0:i1]).to(device)
        gp_t = torch.from_numpy(gp_all[i0:i1]).to(device)

        # Unified 20k Transolver (27D Halbach/bevel geometry + collimation oracle)
        b_u = SurrogateBatch(
            global_params=(gp_t - u_p_m) / u_p_s,
            grid_inputs=(gi_t - u_in_m) / u_in_s,
            plasma_mask=pm_t,
            fidelity_id="tier0_2d",
        )
        out_u = model_u20k(b_u, mode="objective_only")
        u20k_obj[i0:i1] = (out_u.objective_mean.float() * u_o_s + u_o_m).cpu().numpy()

        # Steady-state fine-tuned Transolver (8-16 us steady-state calibration + 2D field sanity)
        b_s = SurrogateBatch(
            global_params=(gp_t - s_p_m) / s_p_s,
            grid_inputs=(gi_t - s_in_m) / s_in_s,
            plasma_mask=pm_t,
            fidelity_id="tier0_2d",
        )
        out_s = model_sft(b_s, mode="full_field")
        sft_obj[i0:i1] = (out_s.objective_mean.float() * s_o_s + s_o_m).cpu().numpy()

        B, _, H, W = gi_t.shape
        fm = out_s.field_mean.float().reshape(B, H, W, 6).permute(0, 3, 1, 2)
        fp = fm * s_t_s + s_t_m
        # Masked max log10_ne, max phi, min phi
        mask_bool = pm_t[:, 0] > 0.5
        phi_f = fp[:, 0]
        ne_f = fp[:, 1]
        for k in range(B):
            mk = mask_bool[k]
            sft_diag[i0 + k, 0] = float(ne_f[k][mk].max())
            sft_diag[i0 + k, 1] = float(phi_f[k][mk].max())
            sft_diag[i0 + k, 2] = float(phi_f[k][mk].min())

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    t_infer = time.perf_counter() - t1
    return u20k_obj, sft_obj, sft_diag, t_geom, t_infer


def _sbx_poly_children(
    parents_u: np.ndarray,
    n_children: int,
    rng: np.random.Generator,
    eta_c: float = 12.0,
    eta_m: float = 16.0,
) -> np.ndarray:
    """Simulated Binary Crossover (SBX) + Polynomial Mutation in [0, 1]^D."""
    n_par, dim = parents_u.shape
    children = np.empty((n_children, dim), dtype=np.float64)
    for i in range(0, n_children, 2):
        p1 = parents_u[rng.integers(0, n_par)]
        p2 = parents_u[rng.integers(0, n_par)]
        c1, c2 = p1.copy(), p2.copy()
        if rng.random() < 0.90:
            u = rng.random(dim)
            beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta_c + 1.0)), (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0)))
            swap = rng.random(dim) < 0.5
            x1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
            x2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
            c1 = np.where(swap, x1, p1)
            c2 = np.where(swap, x2, p2)
        for c in (c1, c2):
            mask = rng.random(dim) < (1.5 / dim)
            r = rng.random(dim)
            delta = np.where(r < 0.5, (2.0 * r) ** (1.0 / (eta_m + 1.0)) - 1.0, 1.0 - (2.0 * (1.0 - r)) ** (1.0 / (eta_m + 1.0)))
            c[mask] = np.clip(c[mask] + 0.35 * delta[mask], 0.0, 1.0)
        children[i] = np.clip(c1, 0.0, 1.0)
        if i + 1 < n_children:
            children[i + 1] = np.clip(c2, 0.0, 1.0)
    return children


def main() -> int:
    t_total0 = time.perf_counter()
    problem = CFTHempt27DMDOProblem()
    dim = len(problem.space.variables)
    rng = np.random.default_rng(20261205)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[inverse-design] Device: {device}, dim={dim}", flush=True)

    stats_u20k = NormalizationStats.load(REPO_ROOT / "out/surrogate_unified_20k/norm_stats.npz")
    stats_sft = NormalizationStats.load(REPO_ROOT / "out/surrogate_steady_ft/norm_stats.npz")
    model_u20k = _load_transolver(REPO_ROOT / "out/surrogate_unified_20k/transolver.pt", device)
    model_sft = _load_transolver(REPO_ROOT / "out/surrogate_steady_ft/transolver.pt", device)

    n_workers = min(8, os.cpu_count() or 4)
    print(f"[inverse-design] Using {n_workers} CPU worker processes for exact Amperian B-field + cut-cell generation", flush=True)

    # Gen 0: 1024 Sobol quasi-random 27D candidates (power of 2 for exact Sobol balance)
    sampler = qmc.Sobol(d=dim, scramble=True, seed=2026)
    u_gen0 = sampler.random_base2(m=10)

    all_u: list[np.ndarray] = []
    all_params: list[dict[str, float]] = []
    all_u20k: list[np.ndarray] = []
    all_sft: list[np.ndarray] = []
    all_diag: list[np.ndarray] = []
    all_gen: list[int] = []

    tot_geom_s = 0.0
    tot_infer_s = 0.0

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        # Generation 0 (Sobol exploration)
        p_gen0 = [_unit_to_params(u, problem) for u in u_gen0]
        o_u, o_s, diag_s, tg, ti = _score_batch(p_gen0, model_u20k, stats_u20k, model_sft, stats_sft, device, executor)
        tot_geom_s += tg
        tot_infer_s += ti
        all_u.append(u_gen0)
        all_params.extend(p_gen0)
        all_u20k.append(o_u)
        all_sft.append(o_s)
        all_diag.append(diag_s)
        all_gen.extend([0] * len(p_gen0))
        print(f"  Gen 0: {len(p_gen0)} Sobol designs | geom={tg:.2f}s, neural_infer={ti:.2f}s ({ti*1000/(2*len(p_gen0)):.2f} ms/eval)", flush=True)

        # Generations 1..3: Multi-objective NSGA-II / SBX refinement (384 children x 3 = 1152 -> 2688 total!)
        for gen in range(1, 4):
            U_cat = np.vstack(all_u)
            O_u = np.vstack(all_u20k)
            O_s = np.vstack(all_sft)
            D_s = np.vstack(all_diag)

            # Combined 4D minimization matrix using BOTH trained neural operators:
            #  1) Maximize thrust (rank blend of steady_ft T & unified_20k T)
            #  2) Maximize Isp (rank blend of steady_ft Isp & unified_20k Isp)
            #  3) Minimize 27D Halbach plume divergence (unified_20k theta_90 — trained on 10k 27D Halbach designs!)
            #  4) Minimize wall erosion (steady_ft erosion + unified_20k erosion)
            T_blend = 0.65 * (O_s[:, 0] / max(float(np.std(O_s[:, 0])), 1e-6)) + 0.35 * (O_u[:, 0] / max(float(np.std(O_u[:, 0])), 1e-6))
            Isp_blend = 0.65 * (O_s[:, 1] / max(float(np.std(O_s[:, 1])), 1e-6)) + 0.35 * (O_u[:, 1] / max(float(np.std(O_u[:, 1])), 1e-6))
            th90_u20k = O_u[:, 2]
            er_blend = 0.50 * (np.maximum(O_s[:, 3], 0.0) / max(float(np.std(O_s[:, 3])), 1e-6)) + 0.50 * (np.maximum(O_u[:, 3], 0.0) / max(float(np.std(O_u[:, 3])), 1e-6))

            # Mild neural-field physics feasibility penalty (avoid non-ignited low-density or unstable-phi predictions)
            cv = np.zeros(len(U_cat), dtype=np.float64)
            cv += np.maximum(0.0, 17.4 - D_s[:, 0]) * 5.0  # require ignited plasma (peak log10 ne >= 17.4)
            cv += np.maximum(0.0, 3.0 - O_s[:, 0]) * 1.0  # require meaningful thrust (>= 3 mN steady)
            cv += np.maximum(0.0, 3.0 - O_s[:, 5]) * 0.5  # require wall lifetime >= 3 khr

            M = np.column_stack([-T_blend, -Isp_blend, th90_u20k, er_blend])
            pf = pareto_front_indices(M, cv)

            # Build parent pool: full Pareto front + top specialists along each axis up to 180 parents
            pool_idx = list(pf)
            for col in range(4):
                order = np.argsort(M[:, col] + 10.0 * cv)
                for idx in order[:40]:
                    if idx not in pool_idx:
                        pool_idx.append(int(idx))
            parents_u = U_cat[pool_idx[:200]]

            u_child = _sbx_poly_children(parents_u, 384, rng)
            p_child = [_unit_to_params(u, problem) for u in u_child]
            o_u, o_s, diag_s, tg, ti = _score_batch(p_child, model_u20k, stats_u20k, model_sft, stats_sft, device, executor)
            tot_geom_s += tg
            tot_infer_s += ti
            all_u.append(u_child)
            all_params.extend(p_child)
            all_u20k.append(o_u)
            all_sft.append(o_s)
            all_diag.append(diag_s)
            all_gen.extend([gen] * len(p_child))
            print(
                f"  Gen {gen}: {len(p_child)} evolved children (PF={len(pf)}) | "
                f"best_sft_T={np.vstack(all_sft)[:,0].max():.2f} mN, "
                f"min_u20k_th90={np.vstack(all_u20k)[:,2].min():.2f} deg | geom={tg:.2f}s, infer={ti:.2f}s",
                flush=True,
            )

    U_all = np.vstack(all_u)
    O_u = np.vstack(all_u20k)
    O_s = np.vstack(all_sft)
    D_s = np.vstack(all_diag)
    G_all = np.asarray(all_gen, dtype=int)
    n_total = len(all_params)

    # Filter to physically healthy, ignited, positive-thrust, long-channel candidates
    # Note: Wave 2 PIC champion d0196 (36.5 deg, 14.15 mN, 1832 s) scores sft_T=4.84 mN,
    # sft_Isp=591 s, u20k_T0=0.36 mN, u20k_th90=48.9 deg due to 17D->27D OOD scaling;
    # keeping thresholds inclusive of this regime preserves ultra-collimated Halbach lenses!
    L_mm = np.array([p["l_stage1_mm"] + p["l_stage2_mm"] + p["l_stage3_mm"] for p in all_params])
    va_v = np.array([p["v_anode_v"] for p in all_params])
    healthy = (
        (D_s[:, 0] >= 17.5)
        & (D_s[:, 1] <= 2.2 * va_v + 250.0)
        & (O_s[:, 0] >= 4.2)
        & (O_s[:, 1] >= 480.0)
        & (O_u[:, 0] >= 0.28)
        & (O_s[:, 5] >= 4.0)
        & (L_mm >= 40.0)
        & (L_mm <= 64.0)
    )
    h_idx = np.where(healthy)[0]
    print(f"\n[inverse-design] Total evaluated: {n_total}, physically healthy pool: {len(h_idx)}", flush=True)

    # Normalize scores within healthy pool for Pareto & knee selection
    def _rank_pct(arr: np.ndarray, higher_better: bool = True) -> np.ndarray:
        order = np.argsort(arr if higher_better else -arr)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(arr))
        return ranks

    r_T = 0.65 * _rank_pct(O_s[h_idx, 0], True) + 0.35 * _rank_pct(O_u[h_idx, 0], True)
    r_Isp = 0.65 * _rank_pct(O_s[h_idx, 1], True) + 0.35 * _rank_pct(O_u[h_idx, 1], True)
    r_th = 0.85 * _rank_pct(O_u[h_idx, 2], False) + 0.15 * _rank_pct(O_s[h_idx, 2], False)
    r_er = 0.50 * _rank_pct(np.maximum(O_s[h_idx, 3], 0.0), False) + 0.50 * _rank_pct(np.maximum(O_u[h_idx, 3], 0.0), False)
    r_life = 0.50 * _rank_pct(O_s[h_idx, 5], True) + 0.50 * _rank_pct(O_u[h_idx, 5], True)

    # Select 4 diverse, non-duplicate Pareto specialists:
    chosen: list[tuple[str, str, int]] = []
    used: set[int] = set()

    def _pick_best(role_id: str, label: str, score: np.ndarray, extra_mask: np.ndarray | None = None) -> None:
        sc = score.copy()
        if extra_mask is not None and np.any(extra_mask):
            sc[~extra_mask] = -1e9
        for loc in np.argsort(-sc):
            if sc[loc] <= -1e8:
                break
            g_idx = int(h_idx[loc])
            if g_idx in used:
                continue
            if any(float(np.linalg.norm(U_all[g_idx] - U_all[u0])) < 0.65 for u0 in used):
                continue
            used.add(g_idx)
            chosen.append((role_id, label, g_idx))
            return

    # 1. Max Thrust champion (highest steady-state & 27D thrust + strong Isp)
    _pick_best(
        "ai_27d_max_thrust",
        "AI Max-Thrust Specialist",
        0.65 * r_T + 0.25 * r_Isp + 0.10 * r_th,
        extra_mask=(O_u[h_idx, 2] <= 63.0) & (O_s[h_idx, 5] >= 6.0),
    )
    # 2. Min Plume Divergence champion (sharpest 27D Halbach exit lens with confirmed ignition)
    _pick_best(
        "ai_27d_min_theta90",
        "AI Ultra-Collimated Halbach Specialist",
        -O_u[h_idx, 2] + 0.8 * r_T + 0.5 * r_Isp,
        extra_mask=(O_s[h_idx, 0] >= 4.5) & (O_u[h_idx, 0] >= 0.32),
    )
    # 3. Min Erosion / Ultra-Long-Life champion (lowest sputter erosion + high lifetime + strong thrust)
    _pick_best(
        "ai_27d_min_erosion",
        "AI Low-Erosion Long-Life Specialist",
        0.48 * r_er + 0.27 * r_life + 0.15 * r_T + 0.10 * r_th,
        extra_mask=(O_s[h_idx, 0] >= 7.5) & (O_u[h_idx, 2] <= 58.0),
    )
    # 4. Balanced Multi-Objective Knee champion (closest to 4D Pareto utopia point across all 4 objectives)
    utopia_dist = np.sqrt((1.0 - r_T) ** 2 + (1.0 - r_Isp) ** 2 + (1.0 - r_th) ** 2 + (1.0 - r_er) ** 2)
    _pick_best(
        "ai_27d_balanced_knee",
        "AI Balanced 4D-Pareto Knee",
        -utopia_dist,
        extra_mask=(r_T >= 0.60) & (r_th >= 0.60),
    )

    total_wall_s = time.perf_counter() - t_total0
    candidates_payload: list[dict[str, Any]] = []
    print("\n=== 4 SURROGATE-DESIGNED 27D PARETO CANDIDATES (ZERO PIC CALLS) ===", flush=True)
    for k, (cid, role_label, idx) in enumerate(chosen):
        p = all_params[idx]
        l_tot = p["l_stage1_mm"] + p["l_stage2_mm"] + p["l_stage3_mm"]
        mat = "Al2O3" if p["wall_eps_r"] >= 7.0 else "BN"
        pred_sft = {CFT_OBJECTIVE_NAMES[j]: round(float(O_s[idx, j]), 4) for j in range(6)}
        pred_u20k = {CFT_OBJECTIVE_NAMES[j]: round(float(O_u[idx, j]), 4) for j in range(6)}
        entry = {
            "design_id": cid,
            "role": role_label,
            "generation": int(G_all[idx]),
            "seed": 31000 + k,
            "source": "surrogate_inverse_design_nsga2_transolver",
            "params": {key: round(float(val), 4) for key, val in p.items()},
            "derived": {
                "total_length_mm": round(float(l_tot), 3),
                "wall_material": mat,
                "predicted_peak_log10_ne": round(float(D_s[idx, 0]), 3),
                "predicted_phi_max_v": round(float(D_s[idx, 1]), 2),
                "predicted_phi_min_v": round(float(D_s[idx, 2]), 2),
            },
            "surrogate_predictions": {
                "steady_ft_transolver": pred_sft,
                "unified_20k_transolver": pred_u20k,
            },
        }
        candidates_payload.append(entry)
        print(
            f"  [{cid}] ({role_label}, gen={G_all[idx]}): "
            f"{mat}, L={l_tot:.1f}mm, Va={p['v_anode_v']:.0f}V, mdot={p['mass_flow_sccm']:.1f}sccm, "
            f"tilt_M3={p['mag_tilt_m3_deg']:+.1f}°, tilt_aux={p['mag_tilt_aux_deg']:+.1f}° | "
            f"steady_ft: T={pred_sft['thrust_mn']:.2f}mN, Isp={pred_sft['anode_isp_s']:.0f}s, "
            f"er={pred_sft['wall_erosion_mm_khr']:.3f}mm/khr, life={pred_sft['wall_lifetime_khr']:.1f}khr | "
            f"u20k: th90={pred_u20k['theta_90_deg']:.2f}°, T0={pred_u20k['thrust_mn']:.3f}mN, er0={pred_u20k['wall_erosion_mm_khr']:.3f}",
            flush=True,
        )

    out_dir = REPO_ROOT / "out/surrogate_inverse_design"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "candidates.json"
    doc = {
        "schema_version": 1,
        "campaign_id": "cft_hempt_27d_surrogate_inverse_design",
        "problem": "cft_hempt_27d",
        "fidelity": "tier1",
        "method": "NSGA-II (Sobol Gen0=1024 + 3x384 SBX/PolyMut = 2176 designs) driven purely by trained Transolver neural operators",
        "models": {
            "unified_20k": "out/surrogate_unified_20k/transolver.pt",
            "steady_ft": "out/surrogate_steady_ft/transolver.pt",
        },
        "search_stats": {
            "n_evaluated": n_total,
            "n_healthy_pool": int(len(h_idx)),
            "device": str(device),
            "geom_build_wall_s": round(tot_geom_s, 3),
            "neural_infer_wall_s": round(tot_infer_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "ms_per_dual_eval": round(tot_infer_s * 1000.0 / max(n_total, 1), 3),
            "pic_evaluations_used": 0,
        },
        "designs": candidates_payload,
    }
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"\n[inverse-design] Saved {len(candidates_payload)} AI-designed 27D Pareto candidates -> {out_path} ({total_wall_s:.1f}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
