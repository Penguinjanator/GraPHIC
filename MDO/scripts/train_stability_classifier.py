#!/usr/bin/env python3
"""Train a calibrated 5-fold ensemble P(stable) potential-guard classifier on all
2,372 Stage 2-4A steady-state runs (zero leakage from the 21 blind prospective runs!)
using purely pre-PIC design parameters + first-principles geometric/scaling ratios.

Evaluates 5-fold out-of-fold ROC-AUC / Brier / calibration on Stage 2-4A AND blind
prospective pass-rate lift on the 21 held-out v3 prospective runs, then saves a
self-contained PyTorch checkpoint for direct gating in build_v3_prospective_plan.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

TRAIN_DIRS = [
    "out/cft_hempt_cleanv2_16d_w1_128",
    "out/cft_hempt_cleanv2_26d_w1_192",
    "out/cft_hempt_cleanv2_ab_matched_16",
    "out/cft_hempt_cleanv2_s3_throttle_10",
    "out/cft_hempt_cleanv2_s4a_pilot_512",
    "out/cft_hempt_cleanv2_s4a_scale_1536",
]
PROSPECTIVE_DIR = "out/cft_hempt_cleanv2_v3_prospective_32"

BASE_27D_KEYS = (
    "v_anode_v", "mass_flow_sccm", "r_anode_mm", "r_c1_mm", "r_c2_mm", "r_exit_mm",
    "l_stage1_mm", "l_stage2_mm", "l_stage3_mm", "wall_thickness_mm", "wall_eps_r",
    "b_rem_m1_t", "b_rem_m2_t", "b_rem_m3_t", "magnet_thick_mm", "exit_ring_shift_mm",
    "aux_magnet_ratio",
    "m1_dr_in_a_mm", "m1_dr_in_b_mm", "m2_dr_in_a_mm", "m2_dr_in_b_mm",
    "m3_dr_in_a_mm", "m3_dr_in_b_mm",
    "mag_tilt_m1_deg", "mag_tilt_m2_deg", "mag_tilt_m3_deg", "mag_tilt_aux_deg",
)


def extract_stability_features(params: dict[str, Any]) -> np.ndarray:
    """Pure pre-PIC feature vector (27D params + 11 physical scaling invariants = 38D)."""
    base = []
    for k in BASE_27D_KEYS:
        if k in params:
            base.append(float(params[k]))
        elif "dr_in" in k:
            base.append(0.5)
        else:
            base.append(0.0)
    va = float(params["v_anode_v"])
    mdot = float(params["mass_flow_sccm"])
    r0, r1, r2, r3 = float(params["r_anode_mm"]), float(params["r_c1_mm"]), float(params["r_c2_mm"]), float(params["r_exit_mm"])
    l1, l2, l3 = float(params["l_stage1_mm"]), float(params["l_stage2_mm"]), float(params["l_stage3_mm"])
    L = l1 + l2 + l3
    r_min = min(r0, r1, r2, r3)
    r_max = max(r0, r1, r2, r3)
    a_exit = math.pi * (r3 ** 2)
    a_min = math.pi * (r_min ** 2)
    is_al2o3 = 1.0 if float(params["wall_eps_r"]) >= 7.0 else 0.0
    b_max = max(abs(float(params["b_rem_m1_t"])), abs(float(params["b_rem_m2_t"])), abs(float(params["b_rem_m3_t"])))
    t3_rad = math.radians(float(params.get("mag_tilt_m3_deg", 0.0)))
    # Physical scaling proxies (neutral flux density, mean E-field, aspect ratio, power density, exit magnetic lens)
    derived = [
        L,
        L / max(r3, 1.0),
        r_min,
        r3 / max(r0, 1.0),
        mdot / max(a_exit, 1.0),         # exit neutral flux density proxy
        mdot / max(a_min, 1.0),          # throat neutral density proxy (key ionization runaway driver!)
        va / max(L, 1.0),                # mean axial electric field V/mm
        (va * mdot) / max(a_min, 1.0),   # throat power density proxy
        is_al2o3,
        b_max,
        math.sin(t3_rad),
    ]
    return np.array(base + derived, dtype=np.float32)


class StabilityMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 96, dropout: float = 0.20) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y_true) + 1, dtype=np.float64)
    # Handle ties with average ranks
    _, inv, counts = np.unique(y_score[order], return_inverse=True, return_counts=True)
    avg_ranks = np.zeros_like(ranks)
    pos = 0
    for c in counts:
        avg_ranks[pos : pos + c] = ranks[pos : pos + c].mean()
        pos += c
    sum_pos_ranks = float(avg_ranks[y_sorted == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_dataset(dirs: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, ids = [], [], []
    for d in dirs:
        rdir = Path(d) / "results"
        if not rdir.is_dir():
            continue
        for f in sorted(rdir.glob("*.json")):
            r = json.loads(f.read_text())
            xs.append(extract_stability_features(r["params"]))
            ys.append(1 if r.get("status") == "ok" else 0)
            ids.append(r["design_id"])
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), ids


def train_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    epochs: int = 120,
) -> tuple[dict[str, torch.Tensor], np.ndarray, float]:
    torch.manual_seed(seed)
    model = StabilityMLP(x_tr.shape[1])
    # Mild class balance weight since ok:fail ~ 4.3:1
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=3.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    xv = torch.from_numpy(x_va)

    best_auc = -1.0
    best_sd = None
    best_logits = None
    bs = 64
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(x_tr))
        for i0 in range(0, len(x_tr), bs):
            idx = perm[i0 : i0 + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            lv = model(xv).numpy()
            auc = roc_auc_score_np(y_va, lv)
            if auc > best_auc:
                best_auc = auc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_logits = lv.copy()

    # Temperature + bias calibration (Platt scaling) on validation fold logits to output true probabilities!
    logits_t = torch.from_numpy(best_logits.astype(np.float32))
    yv_t = torch.from_numpy(y_va.astype(np.float32))
    a_cal = nn.Parameter(torch.ones(1))
    b_cal = nn.Parameter(torch.zeros(1))
    cal_opt = torch.optim.LBFGS([a_cal, b_cal], lr=0.2, max_iter=50)
    bce_raw = nn.BCEWithLogitsLoss()

    def _closure() -> torch.Tensor:
        cal_opt.zero_grad()
        loss = bce_raw(a_cal * logits_t + b_cal, yv_t)
        loss.backward()
        return loss

    cal_opt.step(_closure)
    a_val, b_val = float(a_cal.item()), float(b_cal.item())
    probs = 1.0 / (1.0 + np.exp(-(a_val * best_logits + b_val)))
    best_sd["_cal_a"] = torch.tensor(a_val, dtype=torch.float32)
    best_sd["_cal_b"] = torch.tensor(b_val, dtype=torch.float32)
    return best_sd, probs, best_auc


def predict_stability(ckpt: dict[str, Any], feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = ckpt["feat_mean"].numpy()
    std = ckpt["feat_std"].numpy()
    xn = torch.from_numpy(((feats - mean) / std).astype(np.float32))
    in_dim = int(ckpt["in_dim"])
    ps = []
    for fsd in ckpt["folds"]:
        a = float(fsd["_cal_a"].item())
        b = float(fsd["_cal_b"].item())
        sd = {k: v for k, v in fsd.items() if not k.startswith("_")}
        m = StabilityMLP(in_dim)
        m.load_state_dict(sd)
        m.eval()
        with torch.no_grad():
            logits = m(xn).numpy()
        ps.append(1.0 / (1.0 + np.exp(-(a * logits + b))))
    ps_arr = np.stack(ps, axis=0)
    return ps_arr.mean(axis=0), ps_arr.std(axis=0)


def main() -> int:
    X, y, ids = load_dataset(TRAIN_DIRS)
    Xp, yp, pids = load_dataset([PROSPECTIVE_DIR])
    print(f"[stab] Train corpus (Stage 2-4A): n={len(y)} (ok={y.sum()}, fail={(1-y).sum()}, {100*y.mean():.1f}% ok)")
    print(f"[stab] Blind prospective test   : n={len(yp)} (ok={yp.sum()}, fail={(1-yp).sum()}, {100*yp.mean():.1f}% ok)")

    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-5)
    Xn = (X - mean) / std

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    n_folds = 5
    folds_idx = np.array_split(perm, n_folds)

    oof_prob = np.zeros(len(y), dtype=np.float64)
    fold_sds = []
    fold_aucs = []
    for k in range(n_folds):
        va_i = folds_idx[k]
        tr_i = np.concatenate([folds_idx[j] for j in range(n_folds) if j != k])
        sd, probs, auc = train_fold(Xn[tr_i], y[tr_i], Xn[va_i], y[va_i], seed=100 + k)
        oof_prob[va_i] = probs
        fold_sds.append(sd)
        fold_aucs.append(auc)

    oof_auc = roc_auc_score_np(y, oof_prob)
    brier = float(np.mean((oof_prob - y) ** 2))
    print(f"\n[stab] 5-Fold OOF Stage 2-4A: ROC-AUC = {oof_auc:.4f} (folds={[round(a,4) for a in fold_aucs]}), Brier = {brier:.4f}")
    for thr in (0.70, 0.80, 0.85, 0.90):
        sel = oof_prob >= thr
        if sel.sum() > 0:
            print(f"  OOF gate P(stable)>={thr:.2f}: keeps {sel.sum():4d}/{len(y)} ({100*sel.mean():4.1f}%), pass rate = {100*y[sel].mean():5.1f}% (vs {100*y.mean():.1f}% base)")

    ckpt = {
        "in_dim": int(X.shape[1]),
        "feat_mean": torch.from_numpy(mean.astype(np.float32)),
        "feat_std": torch.from_numpy(std.astype(np.float32)),
        "folds": fold_sds,
        "oof_roc_auc": float(oof_auc),
        "oof_brier": float(brier),
        "n_train": int(len(y)),
    }
    out_path = Path("out/surrogate_s4a_clean_log10_ft/stability_classifier.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)

    # Evaluate STRICTLY BLIND on the 21 prospective runs!
    p_prosp, p_std = predict_stability(ckpt, Xp)
    prosp_auc = roc_auc_score_np(yp, p_prosp)
    print(f"\n[stab] STRICTLY BLIND Prospective Test (n={len(yp)}): ROC-AUC = {prosp_auc:.4f}")
    summary_gates = {}
    for thr in (0.65, 0.75, 0.80, 0.85):
        sel = p_prosp >= thr
        if sel.sum() > 0:
            ok_c = int(yp[sel].sum())
            pr = float(yp[sel].mean())
            summary_gates[f"{thr:.2f}"] = {"kept": int(sel.sum()), "ok": ok_c, "pass_rate": round(pr, 4)}
            print(f"  BLIND gate P(stable)>={thr:.2f}: keeps {sel.sum():2d}/{len(yp)} -> {ok_c}/{sel.sum()} OK ({100*pr:5.1f}% vs {100*yp.mean():.1f}% unfiltered!)")

    print("\n[stab] Per-design blind P(stable) on all 21 prospective runs:")
    rows = []
    for pid, yt_i, pp, ps in sorted(zip(pids, yp, p_prosp, p_std), key=lambda z: -z[2]):
        tag = "OK  " if yt_i == 1 else "FAIL"
        print(f"  {pid:12s} | {tag} | P(stable)={pp:.3f} ± {ps:.3f}")
        rows.append({"design_id": pid, "status": "ok" if yt_i == 1 else "fail", "p_stable": round(float(pp), 4), "p_std": round(float(ps), 4)})

    report = {
        "n_train": int(len(y)),
        "train_ok_rate": round(float(y.mean()), 4),
        "oof_roc_auc": round(float(oof_auc), 4),
        "oof_brier": round(float(brier), 4),
        "oof_gates": {
            f"{thr:.2f}": {
                "kept": int((oof_prob >= thr).sum()),
                "kept_frac": round(float((oof_prob >= thr).mean()), 4),
                "pass_rate": round(float(y[oof_prob >= thr].mean()), 4),
            }
            for thr in (0.70, 0.80, 0.85, 0.90)
            if (oof_prob >= thr).sum() > 0
        },
        "blind_prospective_n": int(len(yp)),
        "blind_prospective_base_ok_rate": round(float(yp.mean()), 4),
        "blind_prospective_roc_auc": round(float(prosp_auc), 4),
        "blind_prospective_gates": summary_gates,
        "blind_prospective_designs": rows,
        "ckpt_path": str(out_path),
    }
    Path("out/stability_classifier_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[stab] Saved {out_path} and out/stability_classifier_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
