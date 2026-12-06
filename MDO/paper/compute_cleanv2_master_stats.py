#!/usr/bin/env python3
"""Compute verified Clean v2 master analytics across Stages 1–3 into MDO/paper/cleanv2_master_stats.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "MDO"))
from core.pareto import pareto_front_indices


def _load_results(camp: str) -> list[dict[str, Any]]:
    rdir = REPO_ROOT / "out" / camp / "results"
    if not rdir.is_dir():
        return []
    return [json.loads(p.read_text()) for p in sorted(rdir.glob("*.json"))]


def _enrich_steady(camp: str) -> list[dict[str, Any]]:
    rows = _load_results(camp)
    edir = REPO_ROOT / "out" / camp / "episodes"
    src_map = {}
    ppath = REPO_ROOT / "out" / camp / "plan.json"
    if ppath.exists():
        for pd in json.loads(ppath.read_text()).get("designs", []):
            src_map[pd["design_id"]] = pd.get("source")
    out = []
    for d in rows:
        if d.get("status") != "ok" or d.get("error"):
            continue
        did = d["design_id"]
        o, c, p = d["objectives"], d["constraints"], d["params"]
        L = float(p["l_stage1_mm"] + p["l_stage2_mm"] + p["l_stage3_mm"])
        mat = "Al2O3" if float(p["wall_eps_r"]) > 7.0 else "BN"
        tr = d.get("diagnostics", {}).get("trajectory") or []
        pmax_inst = max((float(x.get("phi_max_v", 0.0)) for x in tr), default=0.0)
        pmin_inst = min((float(x.get("phi_min_v", 0.0)) for x in tr), default=0.0)
        ep_p = edir / f"episode_{did}.npz"
        phi_min_avg, phi_max_avg, phi_exit, phi_p50, phi_p85 = 0.0, 0.0, 0.0, 0.0, 999.0
        if ep_p.exists():
            ep = np.load(ep_p)
            phi = ep["target_fields"][0]
            mask = ep["plasma_mask"][0] > 0.5
            pm = phi[mask]
            phi_min_avg = float(np.min(pm))
            phi_max_avg = float(np.max(pm))
            phi_exit = float(phi[0, 68])
            phi_p50 = float(phi[0, 68 + 30])
            phi_p85 = float(phi[0, 68 + 51])
        clean = (
            phi_max_avg <= 680.0
            and phi_min_avg >= -150.0
            and float(c["anode_efficiency_pct"]) <= 48.0
            and float(o["anode_isp_s"]) <= 3200.0
            and pmax_inst <= 1450.0
        )
        grounded = clean and (phi_p85 <= 160.0)
        out.append({
            "design_id": did,
            "source": d.get("source") or src_map.get(did),
            "material": mat,
            "L_mm": round(L, 2),
            "mdot_sccm": round(float(p["mass_flow_sccm"]), 3),
            "v_anode_v": round(float(p["v_anode_v"]), 1),
            "thrust_mn": round(float(o["thrust_mn"]), 3),
            "anode_isp_s": round(float(o["anode_isp_s"]), 1),
            "anode_efficiency_pct": round(float(c["anode_efficiency_pct"]), 2),
            "theta_90_deg": round(float(o["theta_90_deg"]), 2),
            "wall_erosion_mm_khr": round(float(o["wall_erosion_mm_khr"]), 5),
            "wall_lifetime_khr": round(float(c["wall_lifetime_khr"]), 2),
            "phi_min_avg": round(phi_min_avg, 1),
            "phi_max_avg": round(phi_max_avg, 1),
            "phi_exit": round(phi_exit, 1),
            "phi_p50": round(phi_p50, 1),
            "phi_p85": round(phi_p85, 1),
            "clean": clean,
            "grounded": grounded,
            "params": p,
        })
    return out


def main() -> int:
    # 1. Stage 1 Wave 0 (10,000 / 10,000)
    w0_16 = [d for d in _load_results("cft_hempt_cleanv2_16d_5000_w0") if d.get("status") == "ok"]
    w0_26 = [d for d in _load_results("cft_hempt_cleanv2_26d_5000_w0") if d.get("status") == "ok"]
    w0_all = [(d, "16D") for d in w0_16] + [(d, "26D") for d in w0_26]
    M_w0 = np.array([
        [
            -float(d["objectives"]["thrust_mn"]),
            -float(d["objectives"]["anode_isp_s"]),
            float(d["objectives"]["theta_90_deg"]),
            float(np.log10(1.0 + max(0.0, float(d["objectives"]["wall_erosion_mm_khr"])))),
        ]
        for d, _ in w0_all
    ])
    pf_w0 = pareto_front_indices(M_w0, np.zeros(len(w0_all)))
    pf_w0_26 = sum(1 for i in pf_w0 if w0_all[i][1] == "26D")

    def _w0_summary(rows):
        th = np.array([float(d["objectives"]["theta_90_deg"]) for d in rows])
        er_bn = np.array([float(d["objectives"]["wall_erosion_mm_khr"]) for d in rows if float(d["params"]["wall_eps_r"]) < 7])
        er_al = np.array([float(d["objectives"]["wall_erosion_mm_khr"]) for d in rows if float(d["params"]["wall_eps_r"]) >= 7])
        return {
            "n_ok": len(rows),
            "theta90_med": round(float(np.median(th)), 2),
            "theta90_min": round(float(np.min(th)), 2),
            "theta90_lt50_count": int(np.sum(th < 50.0)),
            "bn_med_erosion": round(float(np.median(er_bn)), 5),
            "al2o3_med_erosion": round(float(np.median(er_al)), 5),
            "erosion_ratio_bn_al": round(float(np.median(er_bn) / max(float(np.median(er_al)), 1e-9)), 2),
        }

    # 2. Stage 2 Steady-State (16D 128 + 26D 192 + AB 16)
    s2_16 = _enrich_steady("cft_hempt_cleanv2_16d_w1_128")
    s2_26 = _enrich_steady("cft_hempt_cleanv2_26d_w1_192")
    s2_16_g = [r for r in s2_16 if r["grounded"]]
    s2_26_g = [r for r in s2_26 if r["grounded"]]

    # Joint grounded steady-state Pareto front
    joint_g = [(r, "16D") for r in s2_16_g] + [(r, "26D") for r in s2_26_g]
    M_jg = np.array([[-r["thrust_mn"], -r["anode_isp_s"], r["theta_90_deg"], np.log10(1.0 + max(0.0, r["wall_erosion_mm_khr"]))] for r, _ in joint_g])
    pf_jg = pareto_front_indices(M_jg, np.zeros(len(joint_g)))
    pf_jg_26 = sum(1 for i in pf_jg if joint_g[i][1] == "26D")

    # Wave 0 -> Stage 2 Spearman rank correlation
    w0_map = {d["design_id"]: d for d in (w0_16 + w0_26)}
    pairs_w0_s2 = [(w0_map[r["source"]], r) for r in (s2_16 + s2_26) if r["clean"] and r["source"] in w0_map]
    rank_corr = {}
    for key_w0, key_s2 in [
        ("thrust_mn", "thrust_mn"),
        ("anode_isp_s", "anode_isp_s"),
        ("theta_90_deg", "theta_90_deg"),
        ("wall_erosion_mm_khr", "wall_erosion_mm_khr"),
    ]:
        x = [float(a["objectives"][key_w0]) for a, _ in pairs_w0_s2]
        y = [float(b[key_s2]) for _, b in pairs_w0_s2]
        rho, pval = spearmanr(x, y)
        rank_corr[key_s2] = {"rho": round(float(rho), 4), "p": float(f"{pval:.3e}"), "n": len(pairs_w0_s2)}

    # 3. Stage 3 Suites
    throttle = _enrich_steady("cft_hempt_cleanv2_s3_throttle_10")
    finegrid = _enrich_steady("cft_hempt_cleanv2_s3_finegrid_8") + _enrich_steady("cft_hempt_cleanv2_s3_rescue_dt35")
    ai_inv = _enrich_steady("cft_hempt_cleanv2_s3_ai_inverse_5")
    champ_twins = _enrich_steady("cft_hempt_cleanv2_champ_ab_twins_4")
    ab16 = _enrich_steady("cft_hempt_cleanv2_ab_matched_16")

    # 3D3V
    d3d = {}
    for p in sorted((REPO_ROOT / "out/cft_hempt_cleanv2_s3_3d3v").glob("*.json")):
        j = json.loads(p.read_text())
        j.pop("history", None)
        d3d[j["design_id"]] = j

    # Surrogates
    surr = {}
    for name in ("surrogate_cleanv2_w0_10k", "surrogate_cleanv2_steady_ft", "surrogate_cleanv2_steady_scratch"):
        sp = REPO_ROOT / "out" / name / "shootout_results.json"
        if sp.exists():
            surr[name] = json.loads(sp.read_text())

    stats = {
        "stage1_wave0": {
            "total_ok": len(w0_16) + len(w0_26),
            "16d": _w0_summary(w0_16),
            "26d": _w0_summary(w0_26),
            "joint_pareto_total": int(len(pf_w0)),
            "joint_pareto_26d": int(pf_w0_26),
            "joint_pareto_26d_pct": round(100.0 * pf_w0_26 / max(len(pf_w0), 1), 1),
        },
        "stage2_steady": {
            "16d_total_landed": len(_load_results("cft_hempt_cleanv2_16d_w1_128")),
            "16d_ok": len(s2_16),
            "16d_clean": sum(1 for r in s2_16 if r["clean"]),
            "16d_grounded": len(s2_16_g),
            "26d_total_landed": len(_load_results("cft_hempt_cleanv2_26d_w1_192")),
            "26d_ok": len(s2_26),
            "26d_clean": sum(1 for r in s2_26 if r["clean"]),
            "26d_grounded": len(s2_26_g),
            "joint_grounded_pareto_total": int(len(pf_jg)),
            "joint_grounded_pareto_26d": int(pf_jg_26),
            "joint_grounded_pareto_26d_pct": round(100.0 * pf_jg_26 / max(len(pf_jg), 1), 1),
            "w0_to_s2_rank_corr": rank_corr,
        },
        "stage3_throttle_10": [{k: v for k, v in r.items() if k != "params"} for r in throttle],
        "stage3_finegrid": [{k: v for k, v in r.items() if k != "params"} for r in finegrid],
        "stage3_ai_inverse": [{k: v for k, v in r.items() if k != "params"} for r in ai_inv],
        "stage3_champ_ab_twins": [{k: v for k, v in r.items() if k != "params"} for r in champ_twins],
        "stage2_ab16": [{k: v for k, v in r.items() if k != "params"} for r in ab16],
        "stage3_3d3v": d3d,
        "surrogates_summary": {
            k: {
                "n_total": v["n_total"], "n_train": v["n_train"], "n_val": v["n_val"],
                "ufno": v["extended"]["ufno-2d"], "transolver": v["extended"]["transolver"],
            }
            for k, v in surr.items()
        },
    }
    out_p = REPO_ROOT / "MDO/paper/cleanv2_master_stats.json"
    out_p.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({
        "stage1_wave0": stats["stage1_wave0"],
        "stage2_steady": stats["stage2_steady"],
        "n_throttle": len(throttle),
        "n_finegrid": len(finegrid),
        "n_ai_inv": len(ai_inv),
        "n_champ_twins": len(champ_twins),
        "n_3d3v": len(d3d),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
