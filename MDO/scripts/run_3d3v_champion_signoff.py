#!/usr/bin/env python3
"""3D3V Azimuthal-Spoke Sign-Off (Zero Prescribed Alpha) on Exact Clean v2 Pareto Champions.

Loads a Clean v2 26D/16D champion's exact Amperian magnetic field (B_r, B_z, psi)
over its discharge channel + exit cusp, runs GraPHIC's CUDA-graphed
``WarpAzimuthal3DEngine`` (m = 0..M_max, prescribed alpha = 0) with full 3D
self-consistent E_theta fluctuations, and compares first-principles emergent
cross-field transport ``alpha_eff(r, z) = |<delta n_e * delta E_theta>| / (n_e * E_perp)``
directly against the Clean v2 SPT-100 ``LocalECDIConfig(c_ecdi=0.22, alpha_min=0.008, alpha_max=0.16)``
closure on identical self-consistent 3D3V plasma moments.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MDO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import warp as wp  # noqa: E402

from cft_revival.pic2d.ecdi_closure import LocalECDIConfig, compute_local_ecdi_alpha_cpu  # noqa: E402
from cft_revival.pic2d.mesh import build_mesh_masks  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
)
from cft_revival.pic2d.warp_azimuthal_3d import WarpAzimuthal3DConfig, WarpAzimuthal3DEngine  # noqa: E402
from problems.cft_hempt import build_cft_hempt_magnetic_field, resolve_cft_hempt_layout  # noqa: E402


def _upload_gcs(local_path: Path, gcs_uri: str) -> None:
    if gcs_uri.startswith("gs://"):
        fuse_path = Path("/gcs") / gcs_uri[5:]
        if Path("/gcs").exists():
            fuse_path.parent.mkdir(parents=True, exist_ok=True)
            fuse_path.write_bytes(local_path.read_bytes())
            return
    try:
        from google.cloud import storage

        rest = gcs_uri[5:]
        bucket_name, blob_name = rest.split("/", 1)
        storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(str(local_path))
    except Exception:
        subprocess.run(["gcloud", "storage", "cp", str(local_path), gcs_uri], check=True)


def _compute_te_2d(grid: Grid2D, masks: Any, e_parts: dict[str, np.ndarray], fallback_ev: float) -> tuple[np.ndarray, float]:
    alive = e_parts["alive"] > 0
    if not np.any(alive):
        return np.full(grid.node_shape, fallback_ev, dtype=np.float64), fallback_ev
    r = e_parts["r"][alive]
    z = e_parts["z"][alive]
    w = e_parts["w"][alive]
    v2 = e_parts["vr"][alive] ** 2 + e_parts["vt"][alive] ** 2 + e_parts["vz"][alive] ** 2
    ir = np.clip(np.rint((r - grid.r_m[0]) / grid.dr_m).astype(np.int64), 0, grid.radial_cells)
    iz = np.clip(np.rint((z - grid.z_m[0]) / grid.dz_m).astype(np.int64), 0, grid.axial_cells)
    ke_sum = np.zeros(grid.node_shape, dtype=np.float64)
    w_sum = np.zeros(grid.node_shape, dtype=np.float64)
    np.add.at(ke_sum, (ir, iz), w * 0.5 * ELECTRON_MASS_KG * v2)
    np.add.at(w_sum, (ir, iz), w)
    te = np.where(w_sum > 0.0, (2.0 / 3.0) * ke_sum / np.maximum(w_sum * EV_J, 1.0e-30), fallback_ev)
    te = np.clip(te, 0.5, 250.0)
    mean_te = float(np.sum(te * w_sum) / max(float(np.sum(w_sum)), 1.0e-30))
    return te, mean_te


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design-id", required=True)
    ap.add_argument("--params-json", required=True)
    ap.add_argument("--nr", type=int, default=32)
    ap.add_argument("--nz", type=int, default=64)
    ap.add_argument("--max-mode", type=int, default=4)
    ap.add_argument("--particles", type=int, default=128000)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--dt-ps", type=float, default=5.0)
    ap.add_argument("--density-m3", type=float, default=3.0e16)
    ap.add_argument("--te-ev", type=float, default=12.0)
    ap.add_argument("--gcs-out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    params = json.loads(Path(args.params_json).read_text()) if Path(args.params_json).exists() else json.loads(args.params_json)
    wp.init()
    dev = "cuda:0" if wp.is_cuda_available() else "cpu"

    # Build exact Amperian (B_r, B_z, psi) of the Clean v2 champion across channel + near-exit cusp
    lay = resolve_cft_hempt_layout(params)
    r_max = float(max(lay.wall_profile_rz_m[-1][1], lay.wall_profile_rz_m[0][1]))
    # Include channel + 25% exit plume cusp so exit magnetic mirror & azimuthal ExB spoke are fully captured
    z_max = float(lay.z_exit_m + 0.25 * lay.plume_length_m)
    geom = ChannelGeometry(
        bore_radius_m=r_max,
        z_min_m=0.0,
        z_max_m=z_max,
        cone_start_z_m=z_max,
        exit_radius_m=r_max,
    )
    grid = Grid2D(geom, args.nr, args.nz)
    masks = build_mesh_masks(grid)
    psi, b_r, b_z = build_cft_hempt_magnetic_field(grid.r_m, grid.z_m, lay)
    b_mag = np.hypot(b_r, b_z)
    b_peak = float(np.max(b_mag))

    v_anode = float(params.get("v_anode_v", 500.0))
    potentials = BoundaryPotentials(anode_v=v_anode, exit_v=0.0)
    vol = math.pi * (r_max ** 2) * z_max
    macro_weight = max(args.density_m3 * vol / max(args.particles, 1), 1.0)

    is_cuda = dev.startswith("cuda")
    eng_cfg = WarpAzimuthal3DConfig(
        max_mode=args.max_mode,
        sector_fraction=1.0,
        shape_order=1,
        field_gather="nodal",
        poisson_solver="gpu_pcg" if is_cuda else "direct",
        poisson_relative_tolerance=1.0e-11,
        pcg_max_iters=max(200, 6 * (args.nr + args.nz)),
        use_cuda_graph=is_cuda,
        dt_s=args.dt_ps * 1.0e-12,
        macro_weight=macro_weight,
        ion_subcycle=1,
        relativistic=True,
        boundary_mode="absorbing",
        dielectric_wall_charging=False,
        cathode_replenish=True,
        replenish_te_ev=max(0.4 * args.te_ev, 3.0),
        replenish_ti_ev=0.5,
        ionization_z_frac_min=0.15,
        ionization_z_frac_max=0.65,
        mcc_collision_freq_hz=0.0,
        seed=args.seed,
    )
    engine = WarpAzimuthal3DEngine(
        masks,
        eng_cfg,
        potentials=potentials,
        b_r_t=b_r,
        b_z_t=b_z,
        device=dev,
    )

    # Load quasineutral ExB initial plasma
    rng = np.random.default_rng(args.seed)
    n_p = int(args.particles)
    r_p = r_max * np.sqrt(rng.uniform(0.01, 0.94, size=n_p))
    th_p = rng.uniform(0.0, 2.0 * math.pi, size=n_p)
    z_p = rng.uniform(0.02 * z_max, 0.96 * z_max, size=n_p)
    w_p = np.ones(n_p, dtype=np.float64)
    v_th_e = math.sqrt(args.te_ev * EV_J / ELECTRON_MASS_KG)
    v_th_i = math.sqrt(0.5 * EV_J / XENON_MASS_KG)
    e_vr = rng.normal(0.0, v_th_e, size=n_p)
    e_vt = rng.normal(0.0, v_th_e, size=n_p)
    e_vz = rng.normal(0.0, v_th_e, size=n_p)
    # Seed gentle m=1 azimuthal perturbation (2% density) to cleanly nucleate rotating spoke
    th_p = (th_p + 0.02 * np.sin(th_p)) % (2.0 * math.pi)
    i_vr = rng.normal(0.0, v_th_i, size=n_p)
    i_vt = rng.normal(0.0, v_th_i, size=n_p)
    i_vz = rng.normal(0.0, v_th_i, size=n_p)
    engine.load_particles(
        r_p, th_p, z_p, e_vr, e_vt, e_vz, e_w=w_p,
        i_r=r_p, i_theta=th_p, i_z=z_p, i_vr=i_vr, i_vt=i_vt, i_vz=i_vz, i_w=w_p,
    )

    # Exact Clean v2 SPT-100 Local ECDI closure for apples-to-apples comparison on identical 3D3V moments
    ecdi_cfg = LocalECDIConfig(
        enabled=True,
        c_ecdi=0.22,
        mach_saturation=0.5,
        alpha_min=0.008,
        alpha_max=0.16,
        min_density_per_m3=max(1.0e-3 * args.density_m3, 1.0e14),
        min_b_t=max(1.0e-2 * b_peak, 1.0e-3),
        cusp_mirror_suppression=1.0,
        reference_te_ev=args.te_ev,
        relaxation_factor=1.0,
        update_interval_steps=1,
    )
    b_safe = np.maximum(b_mag, ecdi_cfg.min_b_t)
    geom_vol = np.where(masks.plasma_node, masks.geometric_volume_m3, 0.0)
    r_grid_2d = np.broadcast_to(grid.r_m[:, None], grid.node_shape)

    if is_cuda:
        engine.capture_step_graph()
        wp.synchronize_device(engine.device)

    diag_every = max(1, args.steps // 40)
    half_step = max(1, args.steps // 2)
    late_count = 0
    late_alpha_eff_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_alpha_ecdi_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_et_rms_sq_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_ne_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_phi0_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_phase_delta = np.zeros(args.max_mode + 1, dtype=np.float64)
    late_phase_time_s = 0.0
    prev_pc, prev_ps, prev_t = None, None, None
    history: list[dict[str, Any]] = []
    max_poisson_res = 0.0

    t0 = time.perf_counter()
    print(f"[3d3v] Starting {args.design_id}: {args.nr}x{args.nz}, M={args.max_mode}, {n_p} pairs, {args.steps} st ({args.steps*args.dt_ps*1e-3:.1f} ns), B_pk={b_peak*1e3:.1f} mT, Va={v_anode:.0f} V on {dev}", flush=True)
    for step_idx in range(1, args.steps + 1):
        do_diag = (step_idx == 1) or (step_idx % diag_every == 0) or (step_idx == args.steps)
        res = engine.step(compute_diagnostics=do_diag)
        if not do_diag:
            continue
        diag = res.diagnostics
        assert diag is not None
        max_poisson_res = max(max_poisson_res, float(res.max_mode_residual_l2))
        ne_2d = engine.get_electron_density_2d()
        et_rms_2d = engine.get_e_theta_rms_2d(e_theta_cos=res.e_theta_cos, e_theta_sin=res.e_theta_sin)
        e_parts = engine.get_particles("electrons")
        te_2d, te_mean_ev = _compute_te_2d(grid, masks, e_parts, args.te_ev)
        alpha_ecdi_2d = compute_local_ecdi_alpha_cpu(
            ne_2d, res.e_r_cos[0], res.e_z_cos[0], b_r, b_z,
            config=ecdi_cfg, ion_mass_kg=XENON_MASS_KG, t_e_ev=te_2d,
        )
        e_perp_2d = np.abs(res.e_r_cos[0] * b_z - res.e_z_cos[0] * b_r) / b_safe
        # Emergent effective Bohm parameter from 3D fluctuation correlation
        denom = np.maximum(ne_2d * np.maximum(e_perp_2d, 100.0), 1.0e12)
        alpha_eff_2d = np.where(
            masks.plasma_node & (ne_2d >= ecdi_cfg.min_density_per_m3) & (b_mag >= ecdi_cfg.min_b_t),
            np.clip(np.abs(diag.ne_et_corr_2d) / denom, 0.0, 2.0),
            0.0,
        )
        w_modes = np.asarray(diag.mode_energies_j, dtype=np.float64)
        w_non0 = w_modes[1:] if len(w_modes) > 1 else np.array([0.0])
        m_star = int(np.argmax(w_non0) + 1) if float(np.max(w_non0)) > 0.0 else 1

        active = masks.plasma_node & (ne_2d >= ecdi_cfg.min_density_per_m3) & (b_mag >= ecdi_cfg.min_b_t)
        w_vol = np.where(active, geom_vol * ne_2d, 0.0)
        w_tot = max(float(np.sum(w_vol)), 1.0e-30)
        a_eff_mean = float(np.sum(w_vol * alpha_eff_2d) / w_tot)
        a_ecdi_mean = float(np.sum(w_vol * alpha_ecdi_2d) / w_tot)
        et_rms_mean = float(math.sqrt(max(float(np.sum(w_vol * (et_rms_2d ** 2)) / w_tot), 0.0)))

        t_s = float(step_idx * args.dt_ps * 1.0e-12)
        if step_idx >= half_step:
            late_count += 1
            late_alpha_eff_sum += alpha_eff_2d
            late_alpha_ecdi_sum += alpha_ecdi_2d
            late_et_rms_sq_sum += et_rms_2d ** 2
            late_ne_sum += ne_2d
            late_phi0_sum += res.phi_cos[0]
            if prev_pc is not None and prev_ps is not None and prev_t is not None:
                dt_win = t_s - prev_t
                if dt_win > 0.0:
                    late_phase_time_s += dt_win
                    for m in range(1, args.max_mode + 1):
                        re = float(np.sum(geom_vol * (prev_pc[m] * res.phi_cos[m] + prev_ps[m] * res.phi_sin[m])))
                        im = float(np.sum(geom_vol * (prev_pc[m] * res.phi_sin[m] - prev_ps[m] * res.phi_cos[m])))
                        late_phase_delta[m] += math.atan2(im, re)
            prev_pc = res.phi_cos.copy()
            prev_ps = res.phi_sin.copy()
            prev_t = t_s

        history.append({
            "step": step_idx,
            "t_ns": round(t_s * 1.0e9, 3),
            "m_star": m_star,
            "w_modes_j": [float(x) for x in w_modes],
            "non_axisym_frac": float(np.sum(w_non0) / max(float(np.sum(w_modes)), 1.0e-30)),
            "alpha_eff_mean": round(a_eff_mean, 6),
            "alpha_ecdi_mean": round(a_ecdi_mean, 6),
            "et_rms_v_m": round(et_rms_mean, 2),
            "te_mean_ev": round(te_mean_ev, 2),
            "n_e_alive": int(np.count_nonzero(e_parts["alive"] > 0)),
        })
        if step_idx == 1 or step_idx % (diag_every * 5) == 0 or step_idx == args.steps:
            print(
                f"  step={step_idx:5d}/{args.steps} ({t_s*1e9:5.1f} ns): m*={m_star} "
                f"alpha_eff={a_eff_mean:.4f} vs alpha_ecdi={a_ecdi_mean:.4f} "
                f"E_th_rms={et_rms_mean:.0f} V/m Te={te_mean_ev:.1f} eV ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    lc = max(late_count, 1)
    a_eff_avg = late_alpha_eff_sum / lc
    a_ecdi_avg = late_alpha_ecdi_sum / lc
    et_rms_avg = np.sqrt(np.maximum(late_et_rms_sq_sum / lc, 0.0))
    ne_avg = late_ne_sum / lc
    phi0_avg = late_phi0_sum / lc

    # Volume-density-weighted late averages over whole domain and exit cusp region
    active_late = masks.plasma_node & (ne_avg >= ecdi_cfg.min_density_per_m3) & (b_mag >= ecdi_cfg.min_b_t)
    w_late = np.where(active_late, geom_vol * ne_avg, 0.0)
    wt = max(float(np.sum(w_late)), 1.0e-30)
    a_eff_late = float(np.sum(w_late * a_eff_avg) / wt)
    a_ecdi_late = float(np.sum(w_late * a_ecdi_avg) / wt)

    # Exit cusp zone (z >= 0.70 * z_exit)
    z_grid = np.broadcast_to(grid.z_m[None, :], grid.node_shape)
    cusp_mask = active_late & (z_grid >= 0.70 * lay.z_exit_m)
    w_cusp = np.where(cusp_mask, geom_vol * ne_avg, 0.0)
    wc = max(float(np.sum(w_cusp)), 1.0e-30)
    a_eff_cusp = float(np.sum(w_cusp * a_eff_avg) / wc)
    a_ecdi_cusp = float(np.sum(w_cusp * a_ecdi_avg) / wc)

    last_w = np.array(history[-1]["w_modes_j"])
    m_star_final = int(np.argmax(last_w[1:]) + 1) if len(last_w) > 1 else 1
    f_spoke_hz = abs(float(late_phase_delta[m_star_final])) / (2.0 * math.pi * max(late_phase_time_s, 1.0e-12))

    report = {
        "design_id": args.design_id,
        "device": dev,
        "nr": args.nr,
        "nz": args.nz,
        "max_mode": args.max_mode,
        "particles": args.particles,
        "steps": args.steps,
        "dt_ps": args.dt_ps,
        "sim_time_ns": round(args.steps * args.dt_ps * 1.0e-3, 3),
        "wall_s": round(wall_s, 2),
        "ns_per_pstep": round(wall_s * 1.0e9 / max(args.steps * 2 * args.particles, 1), 3),
        "prescribed_alpha": 0.0,
        "b_peak_mt": round(b_peak * 1.0e3, 2),
        "v_anode_v": v_anode,
        "r_max_mm": round(r_max * 1.0e3, 3),
        "z_max_mm": round(z_max * 1.0e3, 3),
        "z_exit_mm": round(lay.z_exit_m * 1.0e3, 3),
        "dominant_spoke_mode": m_star_final,
        "f_spoke_khz": round(f_spoke_hz * 1.0e-3, 2),
        "non_axisym_energy_frac": round(history[-1]["non_axisym_frac"], 6),
        "max_poisson_res_l2": max_poisson_res,
        "late_alpha_eff_global": round(a_eff_late, 5),
        "late_alpha_ecdi_global": round(a_ecdi_late, 5),
        "ratio_3d3v_to_ecdi_global": round(a_eff_late / max(a_ecdi_late, 1.0e-6), 3),
        "late_alpha_eff_exit_cusp": round(a_eff_cusp, 5),
        "late_alpha_ecdi_exit_cusp": round(a_ecdi_cusp, 5),
        "ratio_3d3v_to_ecdi_exit_cusp": round(a_eff_cusp / max(a_ecdi_cusp, 1.0e-6), 3),
        "late_e_theta_rms_v_m": round(float(math.sqrt(max(float(np.sum(w_late * (et_rms_avg ** 2)) / wt), 0.0))), 2),
        "history": history,
    }
    out_json = Path(f"/tmp/{args.design_id}_3d3v.json")
    out_npz = Path(f"/tmp/{args.design_id}_3d3v.npz")
    out_json.write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        out_npz,
        r_m=grid.r_m.astype(np.float32),
        z_m=grid.z_m.astype(np.float32),
        z_exit_m=np.float32(lay.z_exit_m),
        b_mag_mt=(b_mag * 1.0e3).astype(np.float32),
        psi=psi.astype(np.float32),
        phi0_avg=phi0_avg.astype(np.float32),
        ne_avg=ne_avg.astype(np.float32),
        et_rms_avg=et_rms_avg.astype(np.float32),
        alpha_eff_avg=a_eff_avg.astype(np.float32),
        alpha_ecdi_avg=a_ecdi_avg.astype(np.float32),
        phi_cos=prev_pc.astype(np.float32),
        phi_sin=prev_ps.astype(np.float32),
    )
    _upload_gcs(out_json, f"{args.gcs_out.rstrip('/')}/{args.design_id}_3d3v.json")
    _upload_gcs(out_npz, f"{args.gcs_out.rstrip('/')}/{args.design_id}_3d3v.npz")
    print(
        f"[3d3v] DONE {args.design_id}: m*={m_star_final}, f_spoke={report['f_spoke_khz']:.1f} kHz, "
        f"alpha_eff_cusp={a_eff_cusp:.4f} vs alpha_ecdi_cusp={a_ecdi_cusp:.4f} "
        f"(ratio={report['ratio_3d3v_to_ecdi_exit_cusp']:.2f}x) in {wall_s:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
