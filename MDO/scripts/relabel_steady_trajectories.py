#!/usr/bin/env python3
"""Retroactively apply first-principles post-ignition + ballistic-TOF trajectory
integration to all existing Stage 2–4A steady-state PIC episodes without re-running
a single GPU step.

Preserves ``grid_inputs``, ``plasma_mask``, ``target_fields``, and ``global_params``
byte-for-byte from the raw ``.npz`` archives, and writes clean physics-derived:
  - ``target_objectives`` (6,): [thrust_mn, anode_isp_s, theta_90_deg,
                                 wall_erosion_mm_khr, anode_efficiency_pct,
                                 wall_lifetime_khr]
  - ``fundamental_objectives`` (4,): [thrust_mn, anode_current_a,
                                      theta_90_deg, wall_erosion_mm_khr]
into a separate clean directory so raw PIC archives are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MDO_ROOT = REPO_ROOT / "MDO"
for p in (str(MDO_ROOT), str(REPO_ROOT / "modern" / "src"), str(REPO_ROOT / "modern")):
    if p not in sys.path:
        sys.path.insert(0, p)

from problems.cft_hempt import integrate_steady_trajectory  # noqa: E402

DEFAULT_SOURCE_DIRS = [
    "out/cft_hempt_cleanv2_16d_w1_128",
    "out/cft_hempt_cleanv2_26d_w1_192",
    "out/cft_hempt_cleanv2_ab_matched_16",
    "out/cft_hempt_cleanv2_s3_throttle_10",
    "out/cft_hempt_cleanv2_s4a_pilot_512",
    "out/cft_hempt_cleanv2_s4a_scale_1536",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dirs", nargs="+", default=DEFAULT_SOURCE_DIRS)
    ap.add_argument("--out-dir", default="out/cft_hempt_cleanv2_s4a_clean_labels")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_ep_dir = out_root / "episodes"
    out_ep_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    skipped = 0
    written = 0

    for pi, src_dir_str in enumerate(args.source_dirs):
        src_dir = Path(src_dir_str)
        ep_dir = src_dir / "episodes"
        res_dir = src_dir / "results"
        if not ep_dir.is_dir():
            print(f"[warn] Missing episode dir: {ep_dir}", flush=True)
            continue

        ep_paths = sorted(ep_dir.glob("*.npz"))
        batch_ok = 0
        for ep_path in ep_paths:
            did = ep_path.stem.removeprefix("episode_")
            rpath = res_dir / f"{did}.json"
            if not rpath.is_file():
                skipped += 1
                continue
            r = json.loads(rpath.read_text())
            diag = r.get("diagnostics", {})
            traj = diag.get("trajectory", [])
            params = r.get("params", {})
            if len(traj) < 4:
                skipped += 1
                continue

            z_exit_m = (
                float(params["l_stage1_mm"])
                + float(params["l_stage2_mm"])
                + float(params["l_stage3_mm"])
            ) * 1.0e-3
            cz = diag.get("cathode_z_mm", [0.0, 0.0])
            if isinstance(cz, list) and len(cz) == 2 and float(cz[1]) * 1.0e-3 > z_exit_m + 0.01:
                plume_length_m = max(float(cz[1]) * 1.0e-3 - z_exit_m, z_exit_m * 0.75)
            else:
                plume_length_m = z_exit_m * (36.0 / 44.0)

            steady = integrate_steady_trajectory(
                traj,
                params,
                z_exit_m=z_exit_m,
                plume_length_m=plume_length_m,
            )

            new_target_obj = np.array(
                [
                    steady["thrust_mn"],
                    steady["anode_isp_s"],
                    steady["theta_90_deg"],
                    steady["wall_erosion_mm_khr"],
                    steady["anode_efficiency_pct"],
                    steady["wall_lifetime_khr"],
                ],
                dtype=np.float32,
            )
            new_fund_obj = np.array(
                [
                    steady["thrust_mn"],
                    steady["anode_current_a"],
                    steady["theta_90_deg"],
                    steady["wall_erosion_mm_khr"],
                ],
                dtype=np.float32,
            )

            with np.load(ep_path) as z:
                payload = {k: z[k] for k in z.files}
            old_target_obj = np.asarray(payload["target_objectives"], dtype=np.float32).copy()
            payload["target_objectives"] = new_target_obj
            payload["fundamental_objectives"] = new_fund_obj
            payload["raw_target_objectives"] = old_target_obj

            dst_name = f"p{pi}_{ep_path.name}"
            np.savez_compressed(out_ep_dir / dst_name, **payload)
            written += 1
            batch_ok += 1

            summary_rows.append(
                {
                    "id": dst_name.removesuffix(".npz"),
                    "design_id": did,
                    "source": src_dir.name,
                    "old_thrust_mn": float(old_target_obj[0]),
                    "new_thrust_mn": float(steady["thrust_mn"]),
                    "old_eta_pct": float(old_target_obj[4]),
                    "new_eta_pct": float(steady["anode_efficiency_pct"]),
                    "new_anode_current_a": float(steady["anode_current_a"]),
                    "new_theta_90_deg": float(steady["theta_90_deg"]),
                    "new_erosion_mm_khr": float(steady["wall_erosion_mm_khr"]),
                    "new_lifetime_uncapped_khr": float(steady["wall_lifetime_uncapped_khr"]),
                    "steady_window_us": float(steady["steady_window_us"]),
                    "tau_plume_us": float(steady["tau_plume_us"]),
                }
            )
        print(f"[relabel] p{pi} {src_dir.name}: {batch_ok}/{len(ep_paths)} episodes relabeled", flush=True)

    summary_path = out_root / "relabel_summary.json"
    old_e = np.array([x["old_eta_pct"] for x in summary_rows])
    new_e = np.array([x["new_eta_pct"] for x in summary_rows])
    old_t = np.array([x["old_thrust_mn"] for x in summary_rows])
    new_t = np.array([x["new_thrust_mn"] for x in summary_rows])
    new_ia = np.array([x["new_anode_current_a"] for x in summary_rows])
    new_er = np.array([x["new_erosion_mm_khr"] for x in summary_rows])

    meta = {
        "n_written": written,
        "n_skipped": skipped,
        "old_eta_gt_90": int((old_e > 90.0).sum()),
        "new_eta_gt_90": int((new_e > 90.0).sum()),
        "old_eta_gt_70": int((old_e > 70.0).sum()),
        "new_eta_gt_70": int((new_e > 70.0).sum()),
        "thrust_corr": round(float(np.corrcoef(old_t, new_t)[0, 1]), 5),
        "thrust_median_abs_diff_mn": round(float(np.median(np.abs(old_t - new_t))), 4),
        "fundamental_ranges": {
            "thrust_mn": [round(float(new_t.min()), 4), round(float(np.median(new_t)), 4), round(float(new_t.max()), 4)],
            "anode_current_a": [round(float(new_ia.min()), 4), round(float(np.median(new_ia)), 4), round(float(new_ia.max()), 4)],
            "wall_erosion_mm_khr": [round(float(new_er.min()), 5), round(float(np.median(new_er)), 5), round(float(new_er.max()), 4)],
        },
        "episodes": summary_rows,
    }
    summary_path.write_text(json.dumps(meta, indent=2))
    print(f"\n[done] Wrote {written} clean episodes to {out_ep_dir} (skipped={skipped})")
    print(f"       eta>90%: {meta['old_eta_gt_90']} -> {meta['new_eta_gt_90']} | eta>70%: {meta['old_eta_gt_70']} -> {meta['new_eta_gt_70']}")
    print(f"       Fundamental [min, med, max]: {meta['fundamental_ranges']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
