#!/usr/bin/env python3
"""Build Stage 4A Full Scale-Up plan (1,536 full-duration 10-15 us multi-voltage 27D+17D steady-state runs).

Combined with Stage 2 (268) + Stage 3C (10) + Stage 4A-Pilot (413) = ~709 existing steady episodes,
1,536 new runs (~1,250-1,300 valid steady episodes at ~82% pass rate) bring the Clean v2 steady-state
foundation corpus to ~2,000 full-duration episodes spanning the entire 27D multi-voltage (300-700 V) space.

Composition (1,536 designs = 256 H100 Spot shards x 6 designs/shard, interleaved for balanced runtime):
  - 768 (50.0%) Grounding-Balanced Active-Learned 27D (300-700 V, 192 per 100 V bin):
      * 448 (112/bin) High-value grounded Pareto designs (pred phi_p85/V_a <= 0.30, high eta, low th90, long life)
      * 320 ( 80/bin) Bifurcation-boundary + high-uncertainty designs (0.20 <= pred phi_p85/V_a <= 0.48, top sigma_phi)
  - 512 (33.3%) Space-filling Sobol 27D Beveled/Halbach (300-700 V, fresh seed)
  - 256 (16.7%) Space-filling Sobol 17D Stepped-Ring COTS (300-700 V, fresh seed)

Uses the EXACT 11-channel grid_inputs convention from MDO/problems/cft_hempt.py:
  [R, Z, DR, DZ, sdf, plasma_mask, eps_r, br, bz, b_mag, psi_norm]
and natively supports phi/V_a dimensionless scaling + log1p objective transforms.
"""
from __future__ import annotations

import argparse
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
    """Build exact 11-channel grid_inputs matching MDO/problems/cft_hempt.py:536 (pure NumPy, zero Warp)."""
    layout = resolve_cft_hempt_layout(params, radial_cells=96, channel_axial_cells=68, plume_axial_cells=60)
    r_m = np.linspace(0.0, float(layout.plume_radius_m), int(layout.radial_cells) + 1, dtype=np.float64)
    z_m = np.linspace(0.0, float(layout.z_exit_m + layout.plume_length_m), int(layout.axial_cells) + 1, dtype=np.float64)
    psi, b_r, b_z = build_cft_hempt_magnetic_field(r_m, z_m, layout)

    # Exact piecewise-linear ceramic wall profile r_wall(z) for z <= z_exit_m
    prof_z = np.array([pt[0] for pt in layout.wall_profile_rz_m], dtype=np.float64)
    prof_r = np.array([pt[1] for pt in layout.wall_profile_rz_m], dtype=np.float64)
    r_wall_z = np.interp(z_m, prof_z, prof_r)
    R_m, Z_m = np.meshgrid(r_m, z_m, indexing="ij")
    in_ch = Z_m <= float(layout.z_exit_m) + 1.0e-12
    pm = ((~in_ch) | (R_m <= r_wall_z[None, :] + 1.0e-12)).astype(np.float32)
    dm = (in_ch & (R_m > r_wall_z[None, :] + 1.0e-12) & (R_m <= float(layout.diel_outer_radius_m) + 1.0e-12)).astype(np.float32)

    r_norm = ((r_m - r_m.min()) / max(float(r_m.max() - r_m.min()), 1.0e-9)).astype(np.float32)
    z_norm = ((z_m - z_m.min()) / max(float(z_m.max() - z_m.min()), 1.0e-9)).astype(np.float32)
    dr_1d = np.full_like(r_norm, float(r_m[1] - r_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    dz_1d = np.full_like(z_norm, float(z_m[1] - z_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")
    eps_r = np.where(dm > 0.5, float(layout.wall_eps_r), 1.0).astype(np.float32)
    sdf = _signed_distance_piecewise_channel(r_m, z_m, layout).astype(np.float32)
    br32, bz32 = b_r.astype(np.float32), b_z.astype(np.float32)
    b_mag = np.hypot(br32, bz32).astype(np.float32)
    psi32 = psi.astype(np.float32)
    psi_norm = (psi32 / max(float(np.max(np.abs(psi32))), 1.0e-12)).astype(np.float32)
    gi = np.stack([R, Z, DR, DZ, sdf, pm, eps_r, br32, bz32, b_mag, psi_norm], axis=0)
    gp = np.array([float(params[k]) for k in GLOBAL_PARAM_KEYS], dtype=np.float32)
    return gi, pm[None], gp


@torch.no_grad()
def _select_active_768(
    problem: CFTHempt27DMDOProblem,
    surrogate_dir: Path,
    method: str,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Score 8,192 multi-V 27D Sobol candidates; return (448 grounded_pareto, 320 boundary_uncertain)."""
    t0 = time.perf_counter()
    d = len(problem.space.variables)
    sampler = qmc.Sobol(d=d, scramble=True, seed=20261207)
    u_pool = sampler.random_base2(m=13)  # 8,192 candidates
    pool = [_decode_27d(u_pool[i], problem, is_17d_cots=False) for i in range(len(u_pool))]

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(surrogate_dir / f"{method}.pt", map_location="cpu", weights_only=False)
    stats = NormalizationStats.load(surrogate_dir / "norm_stats.npz")
    base_method = ckpt.get("base_method", "transolver" if "transolver" in method else method)
    model_kwargs = ckpt.get("model_kwargs", {})
    model = build_method(
        base_method,
        input_channels=ckpt["input_channels"],
        output_channels=ckpt["output_channels"],
        global_param_dim=ckpt["global_param_dim"],
        num_objectives=ckpt["num_objectives"],
        **model_kwargs,
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[s4a-full] Loaded {surrogate_dir.name}/{method}.pt on {dev} (phi/Va={stats.phi_scale_by_va}, log_obj={stats.log_obj_indices})", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        built = list(ex.map(_build_single_input, pool, chunksize=64))
    gi_all = np.stack([b[0] for b in built], axis=0)
    pm_all = np.stack([b[1] for b in built], axis=0)
    gp_all = np.stack([b[2] for b in built], axis=0)
    print(f"[s4a-full] Built {len(pool)} magnetic/mesh inputs in {time.perf_counter()-t0:.1f}s", flush=True)

    in_m, in_s = stats.input_mean.to(dev)[None, :, None, None], stats.input_std.to(dev)[None, :, None, None]
    p_m, p_s = stats.param_mean.to(dev)[None, :], stats.param_std.to(dev)[None, :]
    o_m, o_s = stats.obj_mean.to(dev)[None, :], stats.obj_std.to(dev)[None, :]
    t_m, t_s = stats.target_mean.to(dev)[None, :, None, None], stats.target_std.to(dev)[None, :, None, None]

    n = len(pool)
    pred_obj = np.zeros((n, 6), dtype=np.float32)
    pred_p85_frac = np.zeros(n, dtype=np.float32)
    pred_phi_unc = np.zeros(n, dtype=np.float32)

    for i0 in range(0, n, 32):
        i1 = min(n, i0 + 32)
        gi_t = torch.from_numpy(gi_all[i0:i1]).to(dev)
        pm_t = torch.from_numpy(pm_all[i0:i1]).to(dev)
        gp_t = torch.from_numpy(gp_all[i0:i1]).to(dev)
        b = SurrogateBatch(
            global_params=(gp_t - p_m) / p_s,
            grid_inputs=(gi_t - in_m) / in_s,
            plasma_mask=pm_t,
            fidelity_id="tier0_2d",
        )
        out = model(b, mode="full_field")
        op = out.objective_mean.float() * o_s + o_m
        if stats.log_obj_indices:
            op = op.clone()
            for li in stats.log_obj_indices:
                if 0 <= li < op.shape[1]:
                    op[:, li] = torch.expm1(op[:, li].clamp(-5.0, 12.0)).clamp_min(0.0)
        pred_obj[i0:i1] = op.cpu().numpy()

        fm_raw = out.field_mean.float()
        if fm_raw.ndim == 3:
            B, _, H, W = gi_t.shape
            fm_raw = fm_raw.reshape(B, H, W, 6).permute(0, 3, 1, 2)
        fm = fm_raw * t_s + t_m
        va_b = gp_t[:, 0].clamp_min(1.0)
        phi_frac = fm[:, 0] if stats.phi_scale_by_va else (fm[:, 0] / va_b.view(-1, 1, 1))
        # Pre-boundary plume columns: exit is col 68, plume is 68..128 -> pre-boundary 68..116
        plume_phi = phi_frac[:, :, 68:116].reshape(i1 - i0, -1)
        pred_p85_frac[i0:i1] = torch.quantile(plume_phi, 0.85, dim=1).cpu().numpy()

        if out.field_logvar is not None:
            lv = out.field_logvar.float()
            if lv.ndim == 3:
                B, _, H, W = gi_t.shape
                lv = lv.reshape(B, H, W, 6).permute(0, 3, 1, 2)
            # Mean predictive std of phi in plume
            pred_phi_unc[i0:i1] = torch.exp(0.5 * lv[:, 0, :, 68:116]).mean(dim=(1, 2)).cpu().numpy()

    pareto_picks: list[int] = []
    boundary_picks: list[int] = []
    used: set[int] = set()
    v_bins = [(300, 400), (400, 500), (500, 600), (600, 701)]

    for vlo, vhi in v_bins:
        in_bin = [i for i in range(n) if vlo <= pool[i]["v_anode_v"] < vhi]

        # A. 112 high-value grounded Pareto designs per voltage bin (56 Al2O3 + 56 BN where available)
        scored_grd = []
        for i in in_bin:
            p85f = float(pred_p85_frac[i])
            # Strong reward for being cleanly grounded (p85/V_a <= 0.30)
            grd_pen = max(0.0, p85f - 0.28) * 6.0
            eta_s = float(np.clip(pred_obj[i, 4], 0.0, 65.0)) / 25.0
            th_s = (60.0 - float(np.clip(pred_obj[i, 2], 25.0, 85.0))) / 20.0
            t_s_val = float(np.clip(pred_obj[i, 0], 0.0, 40.0)) / 20.0
            life_s = float(np.clip(pred_obj[i, 5], 0.0, 100.0)) / 100.0
            score = 1.2 * eta_s + 0.9 * th_s + 0.5 * t_s_val + 0.4 * life_s - grd_pen
            scored_grd.append((score, i))
        scored_grd.sort(reverse=True)

        al_picks = [i for _, i in scored_grd if pool[i]["wall_eps_r"] > 7.0][:56]
        bn_picks = [i for _, i in scored_grd if pool[i]["wall_eps_r"] <= 7.0][:56]
        bin_pareto = al_picks + bn_picks
        if len(bin_pareto) < 112:
            for _, i in scored_grd:
                if i not in bin_pareto:
                    bin_pareto.append(i)
                if len(bin_pareto) == 112:
                    break
        pareto_picks.extend(bin_pareto)
        used.update(bin_pareto)

        # B. 80 grounding-bifurcation boundary + high-uncertainty designs per bin
        scored_bnd = []
        for i in in_bin:
            if i in used:
                continue
            p85f = float(pred_p85_frac[i])
            # Peak weight right on the grounding transition band [0.20, 0.45]
            dist_band = abs(p85f - 0.32)
            band_score = max(0.0, 1.0 - dist_band / 0.18)
            unc_score = float(pred_phi_unc[i])
            eta_bonus = 0.25 * float(np.clip(pred_obj[i, 4], 0.0, 50.0)) / 25.0
            scored_bnd.append((2.0 * band_score + 1.0 * unc_score + eta_bonus, i))
        scored_bnd.sort(reverse=True)
        bin_bnd = [i for _, i in scored_bnd[:80]]
        boundary_picks.extend(bin_bnd)
        used.update(bin_bnd)

    print(
        f"[s4a-full] Scored {n} candidates in {time.perf_counter()-t0:.1f}s:\n"
        f"  Grounded Pareto ({len(pareto_picks)}): med pred phi_p85/Va={np.median(pred_p85_frac[pareto_picks]):.2f}, "
        f"med pred eta={np.median(pred_obj[pareto_picks, 4]):.1f}%, med pred th90={np.median(pred_obj[pareto_picks, 2]):.1f} deg\n"
        f"  Boundary/Uncert ({len(boundary_picks)}): med pred phi_p85/Va={np.median(pred_p85_frac[boundary_picks]):.2f}, "
        f"med pred eta={np.median(pred_obj[boundary_picks, 4]):.1f}%",
        flush=True,
    )
    return [pool[i] for i in pareto_picks], [pool[i] for i in boundary_picks]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrogate-dir", default="out/surrogate_s4a_pilot_v2_ft")
    ap.add_argument("--method", default="transolver")
    ap.add_argument("--out-dir", default="out/cft_hempt_cleanv2_s4a_scale_1536")
    args = ap.parse_args()

    problem = CFTHempt27DMDOProblem()
    d = len(problem.space.variables)

    # 1. 768 Grounding-Balanced Active-Learned 27D (448 grounded Pareto + 320 boundary/uncertainty)
    active_pareto, active_bnd = _select_active_768(problem, REPO_ROOT / args.surrogate_dir, args.method)
    assert len(active_pareto) == 448 and len(active_bnd) == 320

    # 2. 512 Space-Filling Sobol 27D Beveled/Halbach (300-700 V, fresh seed)
    s27 = qmc.Sobol(d=d, scramble=True, seed=404101).random_base2(m=9)  # 512
    sobol_27d = [_decode_27d(s27[i], problem, is_17d_cots=False) for i in range(512)]

    # 3. 256 Space-Filling Sobol 17D Stepped-Ring COTS (300-700 V, fresh seed)
    s17 = qmc.Sobol(d=d, scramble=True, seed=404102).random_base2(m=8)  # 256
    sobol_17d = [_decode_27d(s17[i], problem, is_17d_cots=True) for i in range(256)]

    # Interleave 6 designs per shard across 256 shards (=1,536) for balanced GPU runtimes:
    # Each shard of 6 gets: 2x sobol_27d + 1x sobol_17d + 3x active (mixed pareto/boundary)
    active_interleaved: list[tuple[str, dict[str, float]]] = []
    # Spread 448 pareto + 320 boundary evenly across 768 slots
    ip = ib = 0
    for k in range(768):
        if ib < 320 and (ip >= 448 or (k * 320) // 768 >= ib):
            active_interleaved.append(("s4a_active_bnd27", active_bnd[ib]))
            ib += 1
        else:
            active_interleaved.append(("s4a_active_grd27", active_pareto[ip]))
            ip += 1
    assert ip == 448 and ib == 320

    designs: list[dict[str, Any]] = []
    idx = 0
    for sh in range(256):
        shard_items = [
            ("s4a_sobol27", sobol_27d[2 * sh]),
            active_interleaved[3 * sh],
            ("s4a_sobol17", sobol_17d[sh]),
            active_interleaved[3 * sh + 1],
            ("s4a_sobol27", sobol_27d[2 * sh + 1]),
            active_interleaved[3 * sh + 2],
        ]
        for tag, p in shard_items:
            designs.append({
                "design_id": f"cv2_s4f_{idx:04d}",
                "wave": 4,
                "source": tag,
                "seed": 70000 + idx,
                "params": p,
            })
            idx += 1

    ref_plan = json.loads((REPO_ROOT / "out/cft_hempt_cleanv2_26d_w1_192/plan.json").read_text())
    plan = {
        "schema_version": 1,
        "campaign_id": "cft_hempt_cleanv2_s4a_scale_1536",
        "problem": "cft_hempt_27d",
        "fidelity": "tier1",
        "wave": 4,
        "stage": "clean_v2_stage4a_scale_1536_grounding_balanced",
        "space": ref_plan["space"],
        "designs": designs,
    }
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "plan.json"
    out_path.write_text(json.dumps(plan, indent=2) + "\n")

    vs = [x["params"]["v_anode_v"] for x in designs]
    ls = [x["params"]["l_stage1_mm"] + x["params"]["l_stage2_mm"] + x["params"]["l_stage3_mm"] for x in designs]
    al = sum(1 for x in designs if x["params"]["wall_eps_r"] > 7.0)
    print(
        f"[s4a-full] Wrote {out_path}: {len(designs)} designs | "
        f"V=[{min(vs):.0f},{max(vs):.0f}] V | L=[{min(ls):.1f},{max(ls):.1f}] mm | "
        f"Al2O3={al}/{len(designs)} ({100*al/len(designs):.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
