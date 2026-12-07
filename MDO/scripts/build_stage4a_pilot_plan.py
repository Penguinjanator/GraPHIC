#!/usr/bin/env python3
"""Build Stage 4A-Pilot (512 full-duration 10-15 us multi-voltage 27D+17D steady-state plan).

Composition (512 designs total, interleaved for balanced H100 shard runtimes):
  - 256 (50%) Sobol-uniform 27D Beveled/Halbach (V_a in [300, 700] V, mdot in [3, 10] sccm, L in [24, 66] mm)
  - 128 (25%) Transolver-guided grounded active-learning 27D (selected from 4,096 multi-voltage pool, phi_p85 <= 160 V)
  - 128 (25%) Sobol-uniform 17D Stepped-Ring COTS (V_a in [300, 700] V, mdot in [3, 10] sccm, L in [18, 54] mm)

Every design uses Clean v2 zero-hardcoding physics (tier1, length-scaled 10-15 us, window-averaged 2D fields).
Output: out/cft_hempt_cleanv2_s4a_pilot_512/plan.json
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "surrogate-models", REPO_ROOT / "MDO", REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.contracts import SurrogateBatch
from common.dataset import NormalizationStats
from common.registry import build_method
from problems.cft_hempt import (
    CFTHempt27DMDOProblem,
    FIXED_PLUME_RADIUS_M,
    _signed_distance_piecewise_channel,
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)
from cft_revival.pic2d.cut_cell import CutCellConfig
from cft_revival.pic2d.geometry_mesh_bridge import build_effective_mesh_masks
from cft_revival.pic2d.models import ChannelGeometry, DielectricWallConfig, Grid2D

GLOBAL_PARAM_KEYS = (
    "v_anode_v", "mass_flow_sccm", "r_anode_mm", "r_c1_mm", "r_c2_mm", "r_exit_mm",
    "l_stage1_mm", "l_stage2_mm", "l_stage3_mm", "wall_thickness_mm", "wall_eps_r",
    "b_rem_m1_t", "b_rem_m2_t", "b_rem_m3_t", "magnet_thick_mm", "exit_ring_shift_mm",
    "aux_magnet_ratio",
)


def _decode_27d(u: np.ndarray, problem: CFTHempt27DMDOProblem, *, is_17d_cots: bool = False) -> dict[str, float]:
    out: dict[str, float] = {}
    for j, var in enumerate(problem.space.variables):
        val = float(np.clip(u[j], 0.0, 1.0))
        if var.name == "v_anode_v":
            out[var.name] = float(300.0 + val * (700.0 - 300.0))
        elif var.name == "mass_flow_sccm":
            out[var.name] = float(3.0 + val * (10.0 - 3.0))
        elif is_17d_cots and var.name in ("l_stage1_mm", "l_stage2_mm", "l_stage3_mm"):
            out[var.name] = float(6.0 + val * (18.0 - 6.0))
        elif var.scale == "choice":
            idx = min(int(val * len(var.choices)), len(var.choices) - 1)
            out[var.name] = float(var.choices[idx])
        else:
            out[var.name] = float(var.low + val * (var.high - var.low))

    if is_17d_cots:
        # Exact stepped COTS cylindrical rings (theta_M = 0, flat r_in clearing stage max bore)
        r0, r1, r2, r3 = out["r_anode_mm"], out["r_c1_mm"], out["r_c2_mm"], out["r_exit_mm"]
        for k, (ra, rb) in enumerate([(r0, r1), (r1, r2), (r2, r3)], start=1):
            rmax_s = max(ra, rb)
            out[f"m{k}_dr_in_a_mm"] = float(max(0.5, (rmax_s - ra) + 0.5))
            out[f"m{k}_dr_in_b_mm"] = float(max(0.5, (rmax_s - rb) + 0.5))
            out[f"mag_tilt_m{k}_deg"] = 0.0
        out["mag_tilt_aux_deg"] = 0.0

    L = out["l_stage1_mm"] + out["l_stage2_mm"] + out["l_stage3_mm"]
    out["_study_target_us"] = round(float(np.clip(4.0 + 0.20 * L, 10.0, 15.0)), 2)
    out["_study_chunk_us"] = 0.5
    return out


def _build_single_input(params: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    layout = resolve_cft_hempt_layout(params, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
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
    r_m, z_m = grid.r_m, grid.z_m
    psi, b_r, b_z = build_cft_hempt_magnetic_field(r_m, z_m, layout)
    r_norm = ((r_m - r_m.min()) / max(float(r_m.max() - r_m.min()), 1.0e-9)).astype(np.float32)
    z_norm = ((z_m - z_m.min()) / max(float(z_m.max() - z_m.min()), 1.0e-9)).astype(np.float32)
    dr_1d = np.full_like(r_norm, float(r_m[1] - r_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    dz_1d = np.full_like(z_norm, float(z_m[1] - z_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")
    pm = masks.plasma_node.astype(np.float32)
    dm = masks.dielectric_node.astype(np.float32)
    eps_r = np.where(dm > 0.5, float(layout.wall_eps_r), 1.0).astype(np.float32)
    sdf = _signed_distance_piecewise_channel(r_m, z_m, layout).astype(np.float32)
    br32, bz32 = b_r.astype(np.float32), b_z.astype(np.float32)
    gi = np.stack([R, Z, DR, DZ, pm, dm, eps_r, sdf, br32, bz32, np.hypot(br32, bz32)], axis=0)
    gp = np.array([float(params[k]) for k in GLOBAL_PARAM_KEYS], dtype=np.float32)
    return gi, pm[None], gp


@torch.no_grad()
def _select_active_128(problem: CFTHempt27DMDOProblem) -> list[dict[str, float]]:
    """Score 2,048 multi-voltage 27D Sobol candidates with Transolver steady_ft and select 128 grounded high-value designs."""
    t0 = time.perf_counter()
    d = len(problem.space.variables)
    sampler = qmc.Sobol(d=d, scramble=True, seed=20260401)
    u_pool = sampler.random_base2(m=11)  # 2,048 candidates
    pool = [_decode_27d(u_pool[i], problem, is_17d_cots=False) for i in range(len(u_pool))]

    # Score with Clean v2 steady_ft Transolver on Apple MPS / CPU
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    sdir = REPO_ROOT / "out" / "surrogate_cleanv2_steady_ft"
    ckpt = torch.load(sdir / "transolver.pt", map_location="cpu", weights_only=False)
    stats = NormalizationStats.load(sdir / "norm_stats.npz")
    model = build_method(
        "transolver",
        input_channels=ckpt["input_channels"],
        output_channels=ckpt["output_channels"],
        global_param_dim=ckpt["global_param_dim"],
        num_objectives=ckpt["num_objectives"],
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        built = list(ex.map(_build_single_input, pool, chunksize=32))
    gi_all = np.stack([b[0] for b in built], axis=0)
    pm_all = np.stack([b[1] for b in built], axis=0)
    gp_all = np.stack([b[2] for b in built], axis=0)
    # Clamp v_anode_v to 500 V strictly for steady_ft surrogate scoring (trained at fixed V_a=500 V where param_std[0]=1e-5)
    # True multi-voltage v_anode_v in [300, 700] V is preserved untouched in pool[i]["v_anode_v"]!
    gp_all[:, 0] = 500.0

    in_m, in_s = stats.input_mean.to(dev)[None, :, None, None], stats.input_std.to(dev)[None, :, None, None]
    p_m, p_s = stats.param_mean.to(dev)[None, :], stats.param_std.to(dev)[None, :]
    o_m, o_s = stats.obj_mean.to(dev)[None, :], stats.obj_std.to(dev)[None, :]
    t_m, t_s = stats.target_mean.to(dev)[None, :, None, None], stats.target_std.to(dev)[None, :, None, None]

    n = len(pool)
    pred_obj = np.zeros((n, 6), dtype=np.float32)
    pred_p85 = np.zeros(n, dtype=np.float32)
    for i0 in range(0, n, 32):
        i1 = min(n, i0 + 32)
        gi_t = torch.from_numpy(gi_all[i0:i1]).to(dev)
        pm_t = torch.from_numpy(pm_all[i0:i1]).to(dev)
        gp_t = torch.from_numpy(gp_all[i0:i1]).to(dev)
        b = SurrogateBatch(global_params=(gp_t - p_m) / p_s, grid_inputs=(gi_t - in_m) / in_s, plasma_mask=pm_t, fidelity_id="tier0_2d")
        out = model(b, mode="full_field")
        pred_obj[i0:i1] = (out.objective_mean.float() * o_s + o_m).cpu().numpy()
        B, _, H, W = gi_t.shape
        fm = out.field_mean.float().reshape(B, H, W, 6).permute(0, 3, 1, 2) * t_s + t_m
        pred_p85[i0:i1] = fm[:, 0, 0, 68 + 51].cpu().numpy()

    # Stratify 128 picks across 4 voltage bins (300-400, 400-500, 500-600, 600-700 V): 32 per bin
    # Preferring grounded plumes (phi_p85 <= 160 V), high efficiency / low divergence / long life diversity
    chosen_idx: list[int] = []
    v_bins = [(300, 400), (400, 500), (500, 600), (600, 701)]
    for vlo, vhi in v_bins:
        in_bin = [i for i in range(n) if vlo <= pool[i]["v_anode_v"] < vhi]
        # Composite score rewarding groundedness, predicted efficiency, tight plume, and inward Halbach coverage
        scored = []
        for i in in_bin:
            p85_pen = max(0.0, float(pred_p85[i]) - 150.0) / 100.0
            eta_s = float(pred_obj[i, 4]) / 25.0
            th_s = (60.0 - float(pred_obj[i, 2])) / 20.0
            life_s = np.clip(float(pred_obj[i, 5]), 0.0, 100.0) / 100.0
            score = eta_s + 0.8 * th_s + 0.5 * life_s - 2.0 * p85_pen
            scored.append((score, i))
        scored.sort(reverse=True)
        # Take top 24 high-value grounded + 8 diverse inward-Halbach picks per voltage bin (=32)
        top24 = [i for _, i in scored[:24]]
        rem = [i for _, i in scored[24:] if pool[i]["mag_tilt_m3_deg"] < -15.0]
        picks = top24 + rem[:8]
        if len(picks) < 32:
            picks += [i for _, i in scored[24:] if i not in picks][: 32 - len(picks)]
        chosen_idx.extend(picks[:32])

    print(
        f"[s4a-active] Scored {n} 27D candidates on {dev} in {time.perf_counter()-t0:.1f}s -> "
        f"selected {len(chosen_idx)} grounded multi-voltage active candidates "
        f"(median pred phi_p85={np.median(pred_p85[chosen_idx]):.1f} V, pred eta={np.median(pred_obj[chosen_idx, 4]):.1f}%)"
    )
    return [pool[i] for i in chosen_idx]


def main() -> int:
    problem = CFTHempt27DMDOProblem()
    d = len(problem.space.variables)

    # 1. 256 Sobol-uniform 27D Beveled/Halbach (300-700 V)
    s27 = qmc.Sobol(d=d, scramble=True, seed=404001).random_base2(m=8)  # 256
    sobol_27d = [_decode_27d(s27[i], problem, is_17d_cots=False) for i in range(256)]

    # 2. 128 Grounded Active-Learning 27D Beveled/Halbach (300-700 V)
    active_27d = _select_active_128(problem)

    # 3. 128 Sobol-uniform 17D Stepped-Ring COTS (300-700 V)
    s17 = qmc.Sobol(d=d, scramble=True, seed=404002).random_base2(m=7)  # 128
    sobol_17d = [_decode_27d(s17[i], problem, is_17d_cots=True) for i in range(128)]

    # Interleave 2x sobol_27d + 1x active_27d + 1x sobol_17d so every 256-GPU shard gets balanced load!
    designs: list[dict[str, Any]] = []
    idx = 0
    for k in range(128):
        for tag, p in [
            ("s4a_sobol27", sobol_27d[2 * k]),
            ("s4a_sobol27", sobol_27d[2 * k + 1]),
            ("s4a_active27", active_27d[k]),
            ("s4a_sobol17", sobol_17d[k]),
        ]:
            designs.append({
                "design_id": f"cv2_s4a_{idx:04d}",
                "wave": 4,
                "source": tag,
                "seed": 60000 + idx,
                "params": p,
            })
            idx += 1

    # Load exact canonical space dict from Stage 2 plan
    ref_plan = json.loads((REPO_ROOT / "out/cft_hempt_cleanv2_26d_w1_192/plan.json").read_text())
    plan = {
        "schema_version": 1,
        "campaign_id": "cft_hempt_cleanv2_s4a_pilot_512",
        "problem": "cft_hempt_27d",
        "fidelity": "tier1",
        "wave": 4,
        "stage": "clean_v2_stage4a_pilot_512_multivoltage",
        "space": ref_plan["space"],
        "designs": designs,
    }
    out_dir = REPO_ROOT / "out" / "cft_hempt_cleanv2_s4a_pilot_512"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "plan.json"
    out_path.write_text(json.dumps(plan, indent=2) + "\n")

    vs = [x["params"]["v_anode_v"] for x in designs]
    ls = [x["params"]["l_stage1_mm"] + x["params"]["l_stage2_mm"] + x["params"]["l_stage3_mm"] for x in designs]
    al = sum(1 for x in designs if x["params"]["wall_eps_r"] > 7.0)
    print(f"[s4a] Wrote {out_path}: {len(designs)} designs | V=[{min(vs):.0f},{max(vs):.0f}] V | L=[{min(ls):.1f},{max(ls):.1f}] mm | Al2O3={al}/512 ({100*al/512:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
