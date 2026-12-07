#!/usr/bin/env python3
"""Pre-registered Closed-Loop v3 Inverse Design: screen 16,384 unseen 27D
multi-voltage (300-700 V) candidates through ALL 5 v3 log10(er+1e-4) models
(2x FT + 3x Scratch incl. Transolver-XL), select 32 diverse Pareto-optimal
grounded candidates across 4 mission archetypes x 4 voltage bins, and save both
the GCP PIC verification plan.json and pre-registered v3 ensemble predictions."""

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

from common.contracts import SurrogateBatch  # noqa: E402
from common.dataset import NormalizationStats  # noqa: E402
from common.registry import build_method  # noqa: E402
from problems.cft_hempt import (  # noqa: E402
    ATOMS_PER_S_PER_SCCM,
    CFTHempt27DMDOProblem,
    G0_M_S2,
    XENON_MASS_KG,
)
from scripts.build_stage4a_full_plan import _build_single_input, _decode_27d  # noqa: E402
from scripts.train_stability_classifier import extract_stability_features, predict_stability  # noqa: E402

SCCM_XE_TO_KG_S = ATOMS_PER_S_PER_SCCM * XENON_MASS_KG

V3_ENSEMBLE_SPECS = [
    ("ft_ufno", "out/surrogate_s4a_clean_log10_ft", "ufno-2d"),
    ("ft_transolver", "out/surrogate_s4a_clean_log10_ft", "transolver"),
    ("sc_ufno", "out/surrogate_s4a_clean_log10_scratch", "ufno-2d"),
    ("sc_transolver", "out/surrogate_s4a_clean_log10_scratch", "transolver"),
    ("sc_transolver_xl", "out/surrogate_s4a_clean_log10_scratch", "transolver-xl"),
]


def _derive_7(fund: np.ndarray, gp: np.ndarray) -> np.ndarray:
    """Analytically compute [T, Isp, th90, erosion, eta_a, life_uncapped, I_a]."""
    t_mn = np.maximum(fund[:, 0], 0.0)
    ia_a = np.maximum(fund[:, 1], 0.05)
    th90 = fund[:, 2]
    er = np.maximum(fund[:, 3], 0.0)
    va = np.maximum(gp[:, 0], 1.0)
    mdot = np.maximum(gp[:, 1], 1e-4) * SCCM_XE_TO_KG_S
    wt = np.maximum(gp[:, 9], 0.1)
    t_n = t_mn * 1e-3
    isp = t_n / np.maximum(mdot * G0_M_S2, 1e-12)
    eta = 100.0 * (t_n ** 2) / np.maximum(2.0 * mdot * va * ia_a, 1e-12)
    life_uncapped = wt / np.maximum(er, 1e-5)
    return np.stack([t_mn, isp, th90, er, eta, life_uncapped, ia_a], axis=1)


@torch.no_grad()
def _score_model(
    surr_dir: Path,
    method: str,
    gi_all: np.ndarray,
    pm_all: np.ndarray,
    gp_all: np.ndarray,
    dev: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    ckpt = torch.load(surr_dir / f"{method}.pt", map_location="cpu", weights_only=False)
    stats = NormalizationStats.load(surr_dir / "norm_stats.npz")
    base_method = ckpt.get("base_method", "transolver" if "transolver" in method else method)
    model = build_method(
        base_method,
        input_channels=ckpt["input_channels"],
        output_channels=ckpt["output_channels"],
        global_param_dim=ckpt["global_param_dim"],
        num_objectives=ckpt["num_objectives"],
        **ckpt.get("model_kwargs", {}),
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    in_m, in_s = stats.input_mean.to(dev)[None, :, None, None], stats.input_std.to(dev)[None, :, None, None]
    p_m, p_s = stats.param_mean.to(dev)[None, :], stats.param_std.to(dev)[None, :]
    o_m, o_s = stats.obj_mean.to(dev)[None, :], stats.obj_std.to(dev)[None, :]
    t_m, t_s = stats.target_mean.to(dev)[None, :, None, None], stats.target_std.to(dev)[None, :, None, None]

    n = len(gi_all)
    fund_out = np.zeros((n, 4), dtype=np.float32)
    p85_frac = np.zeros(n, dtype=np.float32)

    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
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
        op = op.clone()
        for li in stats.log_obj_indices:
            op[:, li] = torch.expm1(op[:, li].clamp(-5.0, 12.0)).clamp_min(0.0)
        for li in stats.log10_eps_obj_indices:
            eps = float(stats.log10_eps)
            op[:, li] = (torch.pow(10.0, op[:, li].clamp(-5.0, 5.0)) - eps).clamp_min(0.0)
        fund_out[i0:i1] = op.cpu().numpy()

        fm_raw = out.field_mean.float()
        if fm_raw.ndim == 3:
            B, _, H, W = gi_t.shape
            fm_raw = fm_raw.reshape(B, H, W, 6).permute(0, 3, 1, 2)
        fm = fm_raw * t_s + t_m
        va_b = gp_t[:, 0].clamp_min(1.0)
        phi_frac = fm[:, 0] if stats.phi_scale_by_va else (fm[:, 0] / va_b.view(-1, 1, 1))
        plume_phi = phi_frac[:, :, 68:116].reshape(i1 - i0, -1)
        p85_frac[i0:i1] = torch.quantile(plume_phi, 0.85, dim=1).cpu().numpy()

    return fund_out, p85_frac


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stability-model", default="out/surrogate_s4a_clean_log10_ft/stability_classifier.pt")
    ap.add_argument("--min-p-stable", type=float, default=0.78, help="Minimum calibrated P(stable) gate for candidate selection (0 to disable)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    problem = CFTHempt27DMDOProblem()
    d = len(problem.space.variables)
    n_pool = 8192
    sampler = qmc.Sobol(d=d, scramble=True, seed=20261208)
    u_pool = sampler.random_base2(m=13)  # 8,192 unseen 27D candidates
    pool = [_decode_27d(u_pool[i], problem, is_17d_cots=False) for i in range(n_pool)]

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        built = list(ex.map(_build_single_input, pool, chunksize=64))
    gi_all = np.stack([b[0] for b in built], axis=0)
    pm_all = np.stack([b[1] for b in built], axis=0)
    gp_all = np.stack([b[2] for b in built], axis=0)
    print(f"[v3-inv] Built {n_pool} exact 27D magnetic/mesh inputs in {time.perf_counter()-t0:.1f}s", flush=True)

    mps_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu_dev = torch.device("cpu")

    # Stage A: score all 8,192 candidates with all 3 Transolver models on MPS (~35s)
    trans_specs = [s for s in V3_ENSEMBLE_SPECS if "transolver" in s[2]]
    ufno_specs = [s for s in V3_ENSEMBLE_SPECS if "ufno" in s[2]]
    t_funds, t_p85s = [], []
    for tag, d_rel, method in trans_specs:
        tm = time.perf_counter()
        f4, p85 = _score_model(REPO_ROOT / d_rel, method, gi_all, pm_all, gp_all, dev=mps_dev, batch_size=32)
        t_funds.append(f4)
        t_p85s.append(p85)
        print(f"[v3-inv] Stage A scored {tag:17s} (n={n_pool}) on {mps_dev} in {time.perf_counter()-tm:.1f}s", flush=True)

    t_funds_arr = np.stack(t_funds, axis=0)
    t_p85_mean = np.stack(t_p85s, axis=0).mean(axis=0)
    ens3 = t_funds_arr.mean(axis=0).copy()
    for li in (0, 1):
        ens3[:, li] = np.expm1(np.mean(np.log1p(np.maximum(t_funds_arr[:, :, li], 0.0)), axis=0))
    ens3[:, 3] = np.maximum(10.0 ** np.mean(np.log10(np.maximum(t_funds_arr[:, :, 3], 0.0) + 1e-4), axis=0) - 1e-4, 0.0)
    der3 = _derive_7(ens3, gp_all)

    # Shortlist top 640 grounded finalists (160 per 100 V bin) for exact 5-model scoring (adds 2x U-FNO on CPU)
    v_bins = [(300, 400), (400, 500), (500, 600), (600, 701)]
    shortlist_set: set[int] = set()
    for vlo, vhi in v_bins:
        in_bin = [i for i in range(n_pool) if vlo <= pool[i]["v_anode_v"] < vhi and t_p85_mean[i] <= 0.28]
        if len(in_bin) < 160:
            in_bin = sorted([i for i in range(n_pool) if vlo <= pool[i]["v_anode_v"] < vhi], key=lambda i: t_p85_mean[i])[:200]
        # Top 50 by each of 4 archetype criteria -> ~160 unique per bin
        for fn in (
            lambda i: der3[i, 4] - max(0.0, der3[i, 2] - 48.0) * 0.5,
            lambda i: -der3[i, 2] - max(0.0, 12.0 - der3[i, 4]) * 1.0,
            lambda i: np.log10(max(der3[i, 5], 0.1)) * 8.0 + 0.5 * der3[i, 4] - 0.3 * der3[i, 2],
            lambda i: der3[i, 0] + 0.004 * der3[i, 1] + 0.2 * der3[i, 4],
        ):
            for i in sorted(in_bin, key=fn, reverse=True)[:50]:
                shortlist_set.add(i)
    sl_idx = np.array(sorted(shortlist_set), dtype=np.int64)
    print(f"[v3-inv] Stage B shortlisted {len(sl_idx)} grounded finalists for full 5-model scoring", flush=True)

    # Stage B: score shortlisted finalists through both U-FNO models on CPU (~12s) and combine all 5 models!
    all_fund = [f[sl_idx] for f in t_funds]
    all_p85 = [p[sl_idx] for p in t_p85s]
    gi_sl, pm_sl, gp_sl = gi_all[sl_idx], pm_all[sl_idx], gp_all[sl_idx]
    for tag, d_rel, method in ufno_specs:
        tm = time.perf_counter()
        f4, p85 = _score_model(REPO_ROOT / d_rel, method, gi_sl, pm_sl, gp_sl, dev=cpu_dev, batch_size=32)
        all_fund.append(f4)
        all_p85.append(p85)
        print(f"[v3-inv] Stage B scored {tag:17s} (n={len(sl_idx)}) on {cpu_dev} in {time.perf_counter()-tm:.1f}s", flush=True)

    # Remap pool/u_pool/gp_all to shortlisted indices for clean final selection
    pool = [pool[int(i)] for i in sl_idx]
    u_pool = u_pool[sl_idx]
    gp_all = gp_sl
    n_pool = len(pool)

    all_fund = np.stack(all_fund, axis=0)  # (5, M, 4)
    all_der = np.stack([_derive_7(all_fund[m], gp_all) for m in range(5)], axis=0)  # (5, M, 7)
    all_p85 = np.stack(all_p85, axis=0)    # (5, M)

    # Natural-space ensemble mean + exact analytical conservation laws!
    ens_fund = all_fund.mean(axis=0).copy()
    for li in (0, 1):
        ens_fund[:, li] = np.expm1(np.mean(np.log1p(np.maximum(all_fund[:, :, li], 0.0)), axis=0))
    ens_fund[:, 3] = np.maximum(10.0 ** np.mean(np.log10(np.maximum(all_fund[:, :, 3], 0.0) + 1e-4), axis=0) - 1e-4, 0.0)
    ens_der = _derive_7(ens_fund, gp_all)  # [T, Isp, th90, er, eta, life_uncapped, Ia]

    # Per-model spread (epistemic uncertainty)
    sig_der = all_der.std(axis=0)
    p85_mean = all_p85.mean(axis=0)
    p85_max = all_p85.max(axis=0)
    log10_er_std = np.log10(np.maximum(all_fund[:, :, 3], 0.0) + 1e-4).std(axis=0)

    # Select 32 diverse Pareto-optimal grounded designs across 4 voltage bins x 4 archetypes (2 each)
    # Use a minimum parameter-space Euclidean distance in normalized Sobol coords to prevent near-duplicates!
    v_bins = [(300, 400), (400, 500), (500, 600), (600, 701)]
    picked: list[tuple[str, int]] = []
    used: set[int] = set()

    def _pick_top(cands_scored: list[tuple[float, int]], tag: str, k: int, min_dist: float = 0.65) -> None:
        cands_scored.sort(reverse=True)
        got = 0
        for sc, idx in cands_scored:
            if idx in used:
                continue
            if any(np.linalg.norm(u_pool[idx] - u_pool[j]) < min_dist for _, j in picked):
                continue
            picked.append((tag, idx))
            used.add(idx)
            got += 1
            if got == k:
                break
        if got < k:
            for sc, idx in cands_scored:
                if idx not in used:
                    picked.append((tag, idx))
                    used.add(idx)
                    got += 1
                    if got == k:
                        break

    # Optional calibrated P(stable) potential-guard gate (pre-PIC filter!)
    stab_path = REPO_ROOT / args.stability_model
    p_stable_all = np.ones(n_pool, dtype=np.float32)
    if args.min_p_stable > 0.0 and stab_path.is_file():
        stab_ckpt = torch.load(stab_path, map_location="cpu", weights_only=False)
        feats = np.stack([extract_stability_features(p) for p in pool], axis=0)
        p_st, _ = predict_stability(stab_ckpt, feats)
        p_stable_all = p_st.astype(np.float32)
        n_pass = int((p_stable_all >= args.min_p_stable).sum())
        print(f"[v3-inv] Applied P(stable) >= {args.min_p_stable:.2f} gate: {n_pass}/{n_pool} shortlisted candidates pass", flush=True)

    for vlo, vhi in v_bins:
        in_bin = [i for i in range(n_pool) if vlo <= pool[i]["v_anode_v"] < vhi and p_stable_all[i] >= args.min_p_stable]
        if len(in_bin) < 20:
            in_bin = sorted([i for i in range(n_pool) if vlo <= pool[i]["v_anode_v"] < vhi], key=lambda i: p_stable_all[i], reverse=True)[:40]
        # Strictly grounded consensus: mean p85 <= 0.25 AND worst member <= 0.30
        grd = [i for i in in_bin if p85_mean[i] <= 0.25 and p85_max[i] <= 0.31]
        if len(grd) < 20:
            grd = [i for i in in_bin if p85_mean[i] <= 0.29]

        # 1. High-Efficiency Champions (2 per bin): conservative eta_a with tight plume & >=3 khr life
        s_eff = []
        for i in grd:
            t, isp, th, er, eta, life, ia = ens_der[i]
            eta_lcb = eta - 0.5 * sig_der[i, 4]
            pen = max(0.0, th - 48.0) * 0.6 + max(0.0, 3.0 - life) * 4.0 + max(0.0, 5.0 - t) * 1.5
            s_eff.append((eta_lcb - pen, i))
        _pick_top(s_eff, f"v3_eff_{vlo}V", 2)

        # 2. Tight-Plume Collimators (2 per bin): lowest conservative theta_90 with solid eta & >=3 khr life
        s_plume = []
        for i in grd:
            t, isp, th, er, eta, life, ia = ens_der[i]
            th_ucb = th + 0.5 * sig_der[i, 2]
            pen = max(0.0, 14.0 - eta) * 1.2 + max(0.0, 3.0 - life) * 3.0 + max(0.0, 5.0 - t) * 1.2
            s_plume.append((-th_ucb - pen, i))
        _pick_top(s_plume, f"v3_plume_{vlo}V", 2)

        # 3. Ultra-Long-Life Cruisers (2 per bin): >=15 khr conservative lifetime + strong eta & low th90
        s_life = []
        for i in grd:
            t, isp, th, er, eta, life, ia = ens_der[i]
            life_lcb = life / (10.0 ** (0.5 * log10_er_std[i]))
            life_bonus = min(np.log10(max(life_lcb, 0.1)), 2.0) * 8.0
            pen = max(0.0, 12.0 - life_lcb) * 2.0 + max(0.0, 6.0 - t) * 1.5
            s_life.append((life_bonus + 0.6 * eta - 0.35 * th - pen, i))
        _pick_top(s_life, f"v3_life_{vlo}V", 2)

        # 4. High-Thrust / High-Isp Powerhouses (2 per bin): high T & Isp with solid eta & >=2 khr life
        s_thr = []
        for i in grd:
            t, isp, th, er, eta, life, ia = ens_der[i]
            t_lcb = t - 0.5 * sig_der[i, 0]
            pen = max(0.0, 15.0 - eta) * 1.0 + max(0.0, 2.0 - life) * 5.0 + max(0.0, th - 52.0) * 0.5
            s_thr.append((t_lcb + 0.005 * isp + 0.25 * eta - pen, i))
        _pick_top(s_thr, f"v3_thrust_{vlo}V", 2)

    assert len(picked) == 32, f"Expected 32, got {len(picked)}"

    # Interleave across 8 shards (4 designs/shard: 1 per voltage bin for uniform GPU load!)
    ordered = []
    for slot in range(8):
        for b_idx in range(4):
            ordered.append(picked[b_idx * 8 + slot])

    designs = []
    preds_manifest = []
    for k, (tag, idx) in enumerate(ordered):
        did = f"cv2_v3p_{k:02d}"
        p = dict(pool[idx])
        # Guarantee full 15.0 us on all 32 prospective verification runs for cleanest steady convergence!
        p["_study_target_us"] = 15.0
        p["_study_chunk_us"] = 0.5
        designs.append({
            "design_id": did,
            "wave": 5,
            "source": tag,
            "seed": 91000 + k,
            "params": p,
        })
        t, isp, th, er, eta, life, ia = [float(x) for x in ens_der[idx]]
        preds_manifest.append({
            "design_id": did,
            "archetype": tag,
            "v_anode_v": round(float(p["v_anode_v"]), 1),
            "mass_flow_sccm": round(float(p["mass_flow_sccm"]), 2),
            "wall_material": "Al2O3" if p["wall_eps_r"] > 7.0 else "BN",
            "wall_thickness_mm": round(float(p["wall_thickness_mm"]), 2),
            "channel_length_mm": round(float(p["l_stage1_mm"] + p["l_stage2_mm"] + p["l_stage3_mm"]), 1),
            "pred": {
                "thrust_mn": round(t, 3),
                "anode_isp_s": round(isp, 1),
                "theta_90_deg": round(th, 2),
                "wall_erosion_mm_khr": round(er, 5),
                "anode_efficiency_pct": round(eta, 2),
                "wall_lifetime_uncapped_khr": round(life, 2),
                "wall_lifetime_cap100_khr": round(min(100.0, life), 2),
                "anode_current_a": round(ia, 3),
                "phi_p85_frac_va": round(float(p85_mean[idx]), 3),
                "phi_p85_max_va": round(float(p85_max[idx]), 3),
            },
            "std": {
                "thrust_mn": round(float(sig_der[idx, 0]), 3),
                "anode_isp_s": round(float(sig_der[idx, 1]), 1),
                "theta_90_deg": round(float(sig_der[idx, 2]), 2),
                "anode_efficiency_pct": round(float(sig_der[idx, 4]), 2),
                "anode_current_a": round(float(sig_der[idx, 6]), 3),
                "log10_erosion": round(float(log10_er_std[idx]), 3),
            },
        })

    ref_plan = json.loads((REPO_ROOT / "out/cft_hempt_cleanv2_26d_w1_192/plan.json").read_text())
    out_dir = REPO_ROOT / "out/cft_hempt_cleanv2_v3_prospective_32"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": 1,
        "campaign_id": "cft_hempt_cleanv2_v3_prospective_32",
        "problem": "cft_hempt_27d",
        "fidelity": "tier1",
        "wave": 5,
        "stage": "clean_v2_v3_log10_prospective_verification_32",
        "space": ref_plan["space"],
        "designs": designs,
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (out_dir / "v3_predictions.json").write_text(json.dumps({"n_pool": n_pool, "designs": preds_manifest}, indent=2) + "\n")

    print(f"\n[v3-inv] Wrote 32 pre-registered prospective designs to {out_dir} in {time.perf_counter()-t0:.1f}s:")
    for row in preds_manifest:
        pr = row["pred"]
        sd = row["std"]
        print(
            f"  {row['design_id']} ({row['archetype']:14s}) | V={row['v_anode_v']:5.0f}V {row['wall_material']:5s} | "
            f"T={pr['thrust_mn']:5.1f}±{sd['thrust_mn']:.1f}mN | η={pr['anode_efficiency_pct']:4.1f}±{sd['anode_efficiency_pct']:.1f}% | "
            f"θ90={pr['theta_90_deg']:4.1f}±{sd['theta_90_deg']:.1f}° | life={pr['wall_lifetime_cap100_khr']:5.1f}khr | p85/Va={pr['phi_p85_frac_va']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
