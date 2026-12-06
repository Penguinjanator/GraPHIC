#!/usr/bin/env python3
"""GPU H100 HD 2D plasma timelapse movie capture for CFT/HEMPT thrusters.

Runs a full hardened unscaled 2D-rz PIC-MCC/DSMC simulation (semi_implicit_c=1.0,
max_weight_ratio=8.0, mg_cycles=16, sync_steps=50, 5 keV ion-MCC) and records
2D plasma field frames (phi_v, log10_ne, log10_ni, te_ev, v_iz_kms) + synchronized
performance waveforms every ``frame_us`` (default 0.10 us) into a compressed
``.npz`` movie cube uploaded to GCS.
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

from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig  # noqa: E402
from cft_revival.pic2d.cut_cell import CutCellConfig, analytic_channel_volume_m3  # noqa: E402
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig  # noqa: E402
from cft_revival.pic2d.fields import MagneticFieldMap  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals_spatial import SpatialNeutralConfig, knudsen_profile_per_m3  # noqa: E402
from cft_revival.pic2d.particle_resampling import ResamplingConfig  # noqa: E402
from cft_revival.pic2d.see import SEEConfig  # noqa: E402
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig  # noqa: E402
from cft_revival.pic2d.simulation import (  # noqa: E402
    CathodeConfig,
    MCCConfig,
    PIC2DConfig,
    PIC2DSimulation,
    SeedPlasmaConfig,
)
from cft_revival.pic2d.sputtering import SputterConfig  # noqa: E402
from cft_revival.pic2d.xe2_physics import Xe2PlusConfig  # noqa: E402
from problems.cft_hempt import (  # noqa: E402
    ATOMS_PER_S_PER_SCCM,
    G0_M_S2,
    _extract_cft_2d_diagnostics,
    build_cft_hempt_magnetic_field,
    resolve_cft_hempt_layout,
)


def _upload_gcs(local_path: Path, gcs_uri: str) -> None:
    if gcs_uri.startswith("gs://"):
        fuse_path = Path("/gcs") / gcs_uri[5:]
        if Path("/gcs").exists():
            fuse_path.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(local_path, fuse_path)
            return
    try:
        from google.cloud import storage

        rest = gcs_uri[5:]
        bucket_name, blob_name = rest.split("/", 1)
        storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(str(local_path))
    except Exception:
        subprocess.run(["gcloud", "storage", "cp", str(local_path), gcs_uri], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design-id", required=True)
    ap.add_argument("--params-json", required=True)
    ap.add_argument("--target-us", type=float, default=16.0)
    ap.add_argument("--frame-us", type=float, default=0.10)
    ap.add_argument("--gcs-out", required=True)
    ap.add_argument("--semi-implicit-c", type=float, default=1.0)
    ap.add_argument("--max-weight-ratio", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=2022)
    args = ap.parse_args()

    params = json.loads(Path(args.params_json).read_text()) if Path(args.params_json).exists() else json.loads(args.params_json)
    t0 = time.perf_counter()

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
    psi, b_r, b_z = build_cft_hempt_magnetic_field(grid.r_m, grid.z_m, layout)
    field_map = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "cft_hempt_movie"})

    feed_atoms_s = float(params["mass_flow_sccm"]) * ATOMS_PER_S_PER_SCCM
    mdot_kg_s = feed_atoms_s * XENON_MASS_KG
    feed_a = feed_atoms_s * ELEMENTARY_CHARGE_C
    v_anode = float(params["v_anode_v"])

    v_e_char = math.sqrt(2.0 * ELEMENTARY_CHARGE_C * (v_anode + 50.0) / ELECTRON_MASS_KG)
    dx_min = min(float(grid.dr_m), float(grid.dz_m))
    dt_s = min(8.0e-12, max(5.0e-12, 0.25 * dx_min / v_e_char))
    series_steps = 1000
    frame_steps = max(series_steps, int(round((args.frame_us * 1.0e-6 / dt_s) / series_steps)) * series_steps)
    n_frames = max(1, int(round(args.target_us / args.frame_us)))
    total_steps = frame_steps * n_frames

    seed_n0 = 4.0e15
    vol_ch = analytic_channel_volume_m3(
        ChannelGeometry(
            bore_radius_m=geom.bore_radius_m,
            z_min_m=geom.z_min_m,
            z_max_m=geom.z_max_m,
            cone_start_z_m=geom.cone_start_z_m,
            exit_radius_m=geom.exit_radius_m,
            wall_profile_rz_m=geom.wall_profile_rz_m,
        )
    )
    vol_plume = math.pi * (layout.plume_radius_m ** 2) * layout.plume_length_m
    macro_weight = max((seed_n0 * (vol_ch + vol_plume)) / 32000.0, 1.0e5)

    knudsen_prof = knudsen_profile_per_m3(geom, grid.z_m, feed_atoms_s, 550.0)
    knudsen_peak = float(np.max(knudsen_prof))
    knudsen_mean = float(np.mean(knudsen_prof[: layout.channel_axial_cells + 1]))
    ng_ceil = max(1.5e20, 4.0 * knudsen_peak)
    neutral_macro_weight = max(max(knudsen_mean * vol_ch, feed_atoms_s * 1.0e-4) / 40000.0, macro_weight * 100.0)

    col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True, energy_max_ev=5000.0)
    xs = col_set.load_electron_cross_sections()
    cath_init_a = max(0.25, min(0.80, 0.90 * feed_a))
    cath_max_a = max(3.0, 4.0 * feed_a)

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=v_anode, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=float(macro_weight),
        seed=int(args.seed),
        max_electron_energy_ev=max(400.0, v_anode * 1.5),
        seed_plasma=SeedPlasmaConfig(density_per_m3=seed_n0, electron_temperature_ev=6.0, ion_temperature_ev=0.1, region="channel"),
        mcc=MCCConfig(neutral_density_per_m3=ng_ceil, neutral_temperature_k=550.0, collision_set=col_set),
        cathode=CathodeConfig(
            r_inner_m=layout.cathode_r_inner_m, r_outer_m=layout.cathode_r_outer_m,
            z_start_m=layout.cathode_z_start_m, z_end_m=layout.cathode_z_end_m,
            electron_temperature_ev=3.0, current_a=cath_init_a,
            current_rule="continuity", max_current_a=cath_max_a, continuity_relaxation_intervals=2.0,
            inward_z=True, continuity_gain=1.05,
        ),
        anomalous=AnomalousCollisionConfig(alpha=0.12, model=ANOMALOUS_MODEL_ROTATION),
        see=SEEConfig(enabled=True, material=layout.wall_material, enforce_space_charge_limit=True, space_charge_limit_yield=0.25),
        neutrals_spatial=SpatialNeutralConfig(
            feed_atoms_per_s=feed_atoms_s, macro_weight=float(neutral_macro_weight),
            substep_steps=50, time_acceleration=20.0, wall_temperature_k=550.0,
            wall_recycling=True, initial_profile="knudsen", max_ceiling_violation_fraction=5.0e-2,
            neutral_neutral_collisions=True,
        ),
        xe2=Xe2PlusConfig(enabled=True, include_direct_double=True, include_stepwise_xe_plus=True, include_xe3=True),
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=layout.wall_eps_r, backing_potential_v=0.0, outer_radius_m=layout.diel_outer_radius_m),
        field_scheme=FieldSchemeConfig(gather="ec", semi_implicit_c=args.semi_implicit_c, relax_explicit_stability_gates=True, exact_ecsim=False, ecsim_solver="mg", shape_order=1, pusher_mode="boris"),
        local_ecdi=LocalECDIConfig(
            enabled=True,
            c_ecdi=0.22,
            mach_saturation=0.5,
            alpha_min=0.008,
            alpha_max=0.16,
            cusp_mirror_suppression=1.0,
            relaxation_factor=0.05,
            update_interval_steps=10,
        ),
        sputtering=SputterConfig(enabled=True, material=layout.wall_material, wall_thickness_m=layout.wall_thickness_m),
        cut_cell=CutCellConfig(enabled=True),
        use_cuda_dsmc=True,
        resampling=ResamplingConfig(target_ppc_min=6, target_ppc_max=96, min_weight=0.25, max_weight_ratio=args.max_weight_ratio, velocity_bins_per_axis=2),
        resampling_interval_steps=2000,
        poisson=PoissonConfig2D(method="device-mg", relative_tolerance=1.0e-9, mg_cycles=16, mg_pre_sweeps=2, mg_post_sweeps=2),
        limits=StabilityLimits(max_omega_pe_dt=20.0, max_omega_ce_dt=6.0, max_cell_debye_ratio=500.0, max_particle_courant=2.5, max_collision_probability=0.95),
        series_interval_steps=series_steps,
        runtime_stability_check_steps=series_steps,
        device_sync_steps=50,
        ion_subcycle=8,
        moment_sample_interval=5,
    )

    sim = PIC2DSimulation(cfg, field_map, cross_sections=xs, backend="warp-cuda", device="cuda:0", step_graph=True)
    mw = float(cfg.macro_weight)
    z_plume = layout.plume_length_m
    slab_z0 = layout.z_exit_m + 0.10 * z_plume
    slab_z1 = layout.z_exit_m + 0.70 * z_plume
    slab_dz = max(slab_z1 - slab_z0, 1.0e-4)

    phi_frames, ne_frames, ni_frames, te_frames, viz_frames = [], [], [], [], []
    scalars: list[dict[str, Any]] = []
    prev_t, prev_ex, prev_pz, prev_ae, prev_ai = 0.0, 0.0, 0.0, 0.0, 0.0

    print(f"[movie] Starting {args.design_id}: {n_frames} frames x {frame_steps} steps ({total_steps} total, dt={dt_s*1e12:.2f} ps, c={args.semi_implicit_c}, wr={args.max_weight_ratio})", flush=True)
    for fi in range(n_frames):
        sim.backend.reset_diagnostics()
        state = sim.run(steps=frame_steps, accumulate_from_step=0)
        diag = _extract_cft_2d_diagnostics(sim.masks, state, field_map, psi, macro_weight=mw)
        wdiag = sim.diagnostic_arrays()
        if "phi_v" in wdiag and np.all(np.isfinite(wdiag["phi_v"])) and float(np.max(np.abs(wdiag["phi_v"]))) > 1.0:
            diag["phi_v"] = np.asarray(wdiag["phi_v"], dtype=np.float64)
        if "n_e_per_m3" in wdiag and np.all(np.isfinite(wdiag["n_e_per_m3"])) and float(np.max(wdiag["n_e_per_m3"])) > 1.0e10:
            diag["n_e_m3"] = np.asarray(wdiag["n_e_per_m3"], dtype=np.float64)
        if "n_i_per_m3" in wdiag and np.all(np.isfinite(wdiag["n_i_per_m3"])) and float(np.max(wdiag["n_i_per_m3"])) > 1.0e10:
            diag["n_i_m3"] = np.asarray(wdiag["n_i_per_m3"], dtype=np.float64)
        if "t_e_ev" in wdiag and np.all(np.isfinite(wdiag["t_e_ev"])) and float(np.max(wdiag["t_e_ev"])) > 0.1:
            diag["t_e_ev"] = np.asarray(wdiag["t_e_ev"], dtype=np.float64)
        phi_frames.append(np.asarray(diag["phi_v"], dtype=np.float16))
        ne_frames.append(np.log10(np.maximum(diag["n_e_m3"], 1.0e10)).astype(np.float16))
        ni_frames.append(np.log10(np.maximum(diag["n_i_m3"], 1.0e10)).astype(np.float16))
        te_frames.append(np.asarray(diag["t_e_ev"], dtype=np.float16))
        viz_frames.append(np.asarray(diag["v_iz_kms"], dtype=np.float16))

        ions = state.ions
        q_c = np.ones(ions.count, dtype=np.int32) if ions.charge_state is None else np.asarray(ions.charge_state, dtype=np.int32)
        w_c = np.ones(ions.count, dtype=np.float64) if ions.weight_mult is None else np.asarray(ions.weight_mult, dtype=np.float64)
        in_sl = (ions.z_m >= slab_z0) & (ions.z_m <= slab_z1) & (ions.vz_m_per_s > 0.0)
        t_slab = float(XENON_MASS_KG * mw / slab_dz * np.sum(w_c[in_sl] * ions.vz_m_per_s[in_sl] ** 2)) if np.any(in_sl) else 0.0
        ib_a = float(ELEMENTARY_CHARGE_C * mw / slab_dz * np.sum(w_c[in_sl] * q_c[in_sl] * ions.vz_m_per_s[in_sl])) if np.any(in_sl) else 0.0
        t_cur = max(float(state.time_s), 1.0e-12)
        cum = state.cumulative
        ex_c = float(cum.get("exit_ions", 0.0))
        pz_c = float(cum.get("pz_exit_ions", 0.0))
        ae_c = float(cum.get("anode_electrons", 0.0))
        ai_c = float(cum.get("anode_ions", 0.0))
        dt_w = max(t_cur - prev_t, 1.0e-12)
        t_exit = max(0.0, (pz_c - prev_pz) / dt_w)
        ia_a = max(((ae_c - prev_ae) - (ai_c - prev_ai)) * ELEMENTARY_CHARGE_C * mw / dt_w, ib_a * 1.15, 0.05)
        t_n = max(t_slab, t_exit) if (ex_c - prev_ex) >= 20 else t_slab
        prev_t, prev_ex, prev_pz, prev_ae, prev_ai = t_cur, ex_c, pz_c, ae_c, ai_c

        isp_s = t_n / max(mdot_kg_s * G0_M_S2, 1.0e-12)
        phi_arr = np.asarray(diag["phi_v"], dtype=np.float64)
        scalars.append({
            "frame": fi,
            "t_us": round(t_cur * 1.0e6, 4),
            "thrust_mn": round(t_n * 1.0e3, 4),
            "thrust_slab_mn": round(t_slab * 1.0e3, 4),
            "anode_isp_s": round(isp_s, 2),
            "beam_current_a": round(ib_a, 4),
            "anode_current_a": round(ia_a, 4),
            "phi_min_v": round(float(phi_arr.min()), 1),
            "phi_max_v": round(float(phi_arr.max()), 1),
            "ne_count": int(state.electrons.count),
            "ni_count": int(state.ions.count),
        })
        if (fi + 1) % 10 == 0 or fi == n_frames - 1:
            sc = scalars[-1]
            print(
                f"[movie] {args.design_id} frame {fi+1:3d}/{n_frames} t={sc['t_us']:5.2f}us | "
                f"T={sc['thrust_mn']:6.2f} mN Isp={sc['anode_isp_s']:6.1f} s Ib={sc['beam_current_a']:.3f}A "
                f"phi=[{sc['phi_min_v']:.0f},{sc['phi_max_v']:.0f}] ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    out_npz = Path(f"/tmp/{args.design_id}_movie.npz")
    np.savez_compressed(
        out_npz,
        design_id=args.design_id,
        params_json=json.dumps(params),
        scalars_json=json.dumps(scalars),
        r_m=grid.r_m.astype(np.float32),
        z_m=grid.z_m.astype(np.float32),
        z_exit_m=np.float32(layout.z_exit_m),
        plasma_mask=diag["plasma_mask"].astype(np.uint8),
        dielectric_mask=diag["dielectric_mask"].astype(np.uint8),
        psi=psi.astype(np.float32),
        b_mag_mt=(np.hypot(b_r, b_z) * 1.0e3).astype(np.float32),
        phi_v=np.stack(phi_frames, axis=0),
        log10_ne=np.stack(ne_frames, axis=0),
        log10_ni=np.stack(ni_frames, axis=0),
        te_ev=np.stack(te_frames, axis=0),
        v_iz_kms=np.stack(viz_frames, axis=0),
    )
    _upload_gcs(out_npz, f"{args.gcs_out.rstrip('/')}/{args.design_id}_movie.npz")
    print(f"[movie] DONE {args.design_id}: {out_npz.stat().st_size/1e6:.1f} MB uploaded in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
