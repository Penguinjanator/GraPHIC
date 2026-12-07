#!/usr/bin/env python3
"""Cloud H100 shootout & full-telemetry trainer for GraPHIC neural operator surrogates.

Downloads real Wave 0 / Tier 1 / Tier 2 canonical ``.npz`` episodes from GCS,
trains ``ufno-2d`` and ``transolver`` head-to-head with identical masked
normalization and physics-aware losses, logs rich per-epoch telemetry (loss
components, learning rate, grad norms, per-channel field L2, per-objective R^2 /
Spearman rho / MAE, throughput, VRAM), saves full held-out predictions and
diagnostic 2D field maps (best / median / worst cases), and uploads every
artifact back to GCS for post-hoc analysis.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

SURROGATE_ROOT = Path(__file__).resolve().parent.parent
if str(SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SURROGATE_ROOT))

from common.benchmark import ShootoutResult, format_shootout_markdown  # noqa: E402
from common.contracts import DEFAULT_TARGET_CHANNELS  # noqa: E402
from common.dataset import (  # noqa: E402
    NormalizationStats,
    apply_normalization,
    collate_surrogate_batch,
    fit_normalization,
)
from common.losses import PlasmaLossConfig, PlasmaSurrogateLoss  # noqa: E402
from common.registry import build_method  # noqa: E402

CFT_OBJECTIVE_NAMES = (
    "thrust_mn",
    "anode_isp_s",
    "theta_90_deg",
    "wall_erosion_mm_khr",
    "anode_efficiency_pct",
    "wall_lifetime_khr",
)
CFT_FUNDAMENTAL_NAMES = (
    "thrust_mn",
    "anode_current_a",
    "theta_90_deg",
    "wall_erosion_mm_khr",
)
CFT_DERIVED_EVAL_NAMES = (
    "thrust_mn",
    "anode_isp_s",
    "theta_90_deg",
    "wall_erosion_mm_khr",
    "anode_efficiency_pct",
    "wall_lifetime_khr",
    "anode_current_a",
)

XENON_MASS_KG = 2.1801714e-25
ATOMS_PER_S_PER_SCCM = 4.477962e17
SCCM_XE_TO_KG_S = ATOMS_PER_S_PER_SCCM * XENON_MASS_KG
G0_M_S2 = 9.80665


def _derive_cft_objectives_from_fundamental(
    fund: np.ndarray,
    va_v: np.ndarray,
    mdot_sccm: np.ndarray,
    wall_t_mm: np.ndarray,
) -> np.ndarray:
    """Analytically compute [T, Isp, th90, erosion, eta_a, wall_life, I_a] from
    the 4 fundamental physical observables [T_mn, I_a, th90, erosion_mm_khr] via
    exact conservation laws (momentum, energy, Yamamura sputter breakthrough)."""
    t_mn = np.maximum(fund[:, 0], 0.0)
    ia_a = np.maximum(fund[:, 1], 0.05)
    th90 = fund[:, 2]
    er = np.maximum(fund[:, 3], 0.0)

    mdot_kg_s = np.maximum(mdot_sccm, 1.0e-4) * SCCM_XE_TO_KG_S
    t_n = t_mn * 1.0e-3
    isp_s = t_n / np.maximum(mdot_kg_s * G0_M_S2, 1.0e-12)
    pa_w = np.maximum(np.maximum(va_v, 1.0) * ia_a, 1.0)
    eta_pct = 100.0 * (t_n * t_n) / np.maximum(2.0 * mdot_kg_s * pa_w, 1.0e-12)
    life_capped = np.where(er > 1.0e-9, np.minimum(100.0, wall_t_mm / np.maximum(er, 1.0e-9)), 100.0)
    return np.stack([t_mn, isp_s, th90, er, eta_pct, life_capped, ia_a], axis=1)


class _MemDataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[dict[str, torch.Tensor]], stats: NormalizationStats) -> None:
        self._samples = samples
        self._stats = stats

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return apply_normalization(self._samples[idx], self._stats)


def _is_grounded_sample(sample: dict[str, torch.Tensor], frac_thresh: float = 0.32) -> bool:
    """Return True if pre-boundary plume 85th-percentile potential <= frac_thresh * V_a."""
    va = float(sample["global_params"][0].item())
    phi = sample["target_fields"][0].numpy()
    pm = sample["plasma_mask"][0].numpy() > 0.5
    plume_cols = pm.mean(axis=0) > 0.90
    if int(plume_cols.sum()) >= 5:
        pcols = np.where(plume_cols)[0]
        pcols = pcols[: max(1, int(len(pcols) * 0.80))]
        p85 = float(np.percentile(phi[:, pcols], 85))
    else:
        p85 = float(np.percentile(phi[:, int(phi.shape[1] * 0.65) :], 85))
    return p85 <= frac_thresh * max(va, 1.0)


def _resolve_method_spec(method: str) -> tuple[str, dict[str, Any]]:
    """Map method aliases (e.g. transolver-xl) to registry name + architecture kwargs."""
    if method == "transolver-xl":
        return (
            "transolver",
            {
                "hidden_dim": 128,
                "num_layers": 6,
                "num_heads": 8,
                "num_slices": 48,
                "dropout": 0.05,
                "objective_hidden_dim": 192,
            },
        )
    return method, {}


def _download_gcs_dir(gcs_prefix: str, local_dir: Path) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    prefixes = [p.strip() for p in gcs_prefix.split(",") if p.strip()]
    total = 0
    for pi, pref_uri in enumerate(prefixes):
        # Fast-path GCSFuse mount only for small (<500) datasets; for multi-thousand
        # corpora, 48-thread parallel download to local NVMe avoids sequential FUSE latency!
        if pref_uri.startswith("gs://"):
            fuse_dir = Path("/gcs") / pref_uri[5:].rstrip("/")
            if fuse_dir.is_dir():
                npz_list = sorted(fuse_dir.glob("*.npz"))
                if 0 < len(npz_list) <= 500:
                    print(f"[gcs-fuse] Linking {len(npz_list)} .npz episodes from {fuse_dir}", flush=True)
                    for src in npz_list:
                        dst = local_dir / f"p{pi}_{src.name}"
                        if not dst.exists():
                            dst.symlink_to(src)
                    total += len(npz_list)
                    continue
        try:
            from google.cloud import storage

            assert pref_uri.startswith("gs://")
            rest = pref_uri[5:]
            bucket_name, prefix = rest.split("/", 1)
            prefix = prefix.rstrip("/") + "/"
            client = storage.Client()
            blobs = [b for b in client.list_blobs(bucket_name, prefix=prefix) if b.name.endswith(".npz")]
            print(f"[gcs] Found {len(blobs)} .npz episodes under {pref_uri}", flush=True)

            def _fetch(blob: Any, _pi: int = pi) -> int:
                dst = local_dir / f"p{_pi}_{Path(blob.name).name}"
                if not dst.exists():
                    blob.download_to_filename(str(dst))
                return 1

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                list(ex.map(_fetch, blobs))
            print(f"[gcs] Downloaded {len(blobs)} episodes in {time.perf_counter() - t0:.1f}s", flush=True)
            total += len(blobs)
        except Exception as exc:
            print(f"[gcs] python client fallback ({exc}); trying gcloud storage cp", flush=True)
            sub_dir = local_dir / f"p{pi}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["gcloud", "storage", "cp", f"{pref_uri.rstrip('/')}/*.npz", str(sub_dir) + "/"],
                check=True,
            )
            for f in sub_dir.glob("*.npz"):
                f.rename(local_dir / f"p{pi}_{f.name}")
            total += len(list(local_dir.glob(f"p{pi}_*.npz")))
    return total


def _download_single_file(gcs_uri: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if gcs_uri.startswith("gs://"):
        fuse_path = Path("/gcs") / gcs_uri[5:]
        if fuse_path.is_file():
            dst.write_bytes(fuse_path.read_bytes())
            return True
    try:
        from google.cloud import storage

        rest = gcs_uri[5:]
        bucket_name, blob_name = rest.split("/", 1)
        storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(str(dst))
        return True
    except Exception:
        res = subprocess.run(["gcloud", "storage", "cp", gcs_uri, str(dst)], check=False)
        return res.returncode == 0 and dst.is_file()


def _upload_file(local_path: Path, gcs_uri: str) -> None:
    if gcs_uri.startswith("gs://"):
        fuse_path = Path("/gcs") / gcs_uri[5:]
        try:
            fuse_path.parent.mkdir(parents=True, exist_ok=True)
            fuse_path.write_bytes(local_path.read_bytes())
            return
        except Exception:
            pass
    try:
        from google.cloud import storage

        rest = gcs_uri[5:]
        bucket_name, blob_name = rest.split("/", 1)
        client = storage.Client()
        client.bucket(bucket_name).blob(blob_name).upload_from_filename(str(local_path))
    except Exception:
        subprocess.run(["gcloud", "storage", "cp", str(local_path), gcs_uri], check=True)


def _load_episodes(
    local_dir: Path,
    max_samples: int | None = None,
    *,
    physics_derived_heads: bool = False,
) -> tuple[list[str], list[dict[str, torch.Tensor]]]:
    paths = sorted(local_dir.glob("*.npz"))
    if max_samples is not None:
        paths = paths[:max_samples]
    t0 = time.perf_counter()
    ids: list[str] = []
    samples: list[dict[str, torch.Tensor]] = []
    bad = 0
    obj_key = "fundamental_objectives" if physics_derived_heads else "target_objectives"
    for p in paths:
        try:
            with np.load(p) as z:
                if obj_key not in z.files:
                    bad += 1
                    continue
                item = {
                    "grid_inputs": torch.from_numpy(np.asarray(z["grid_inputs"], dtype=np.float32)),
                    "plasma_mask": torch.from_numpy(np.asarray(z["plasma_mask"], dtype=np.float32)),
                    "target_fields": torch.from_numpy(np.asarray(z["target_fields"], dtype=np.float32)),
                    "global_params": torch.from_numpy(np.asarray(z["global_params"], dtype=np.float32)),
                    "target_objectives": torch.from_numpy(np.asarray(z[obj_key], dtype=np.float32)),
                }
            if all(torch.isfinite(v).all() for v in item.values()):
                ids.append(p.stem)
                samples.append(item)
            else:
                bad += 1
        except Exception:
            bad += 1
    if samples:
        max_gp = max(int(s["global_params"].shape[0]) for s in samples)
        for s in samples:
            cur = int(s["global_params"].shape[0])
            if cur < max_gp:
                pad = torch.zeros(max_gp - cur, dtype=torch.float32)
                s["global_params"] = torch.cat([s["global_params"], pad], dim=0)
    print(f"[data] Loaded {len(samples)} valid episodes ({bad} skipped) in {time.perf_counter() - t0:.1f}s", flush=True)
    return ids, samples


def _to_grid_pred(field_mean: torch.Tensor, target_fields: torch.Tensor) -> torch.Tensor:
    if field_mean.ndim == 4:
        return field_mean
    b, c, h, w = target_fields.shape
    return field_mean.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def _evaluate_full(
    model: torch.nn.Module,
    val_ds: _MemDataset,
    stats: NormalizationStats,
    dev: torch.device,
    batch_size: int,
    *,
    collect_arrays: bool = False,
    physics_derived_heads: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    model.eval()
    loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_surrogate_batch(b, fidelity_id="tier0_2d"),
    )
    t_std = stats.target_std.to(dev)[None, :, None, None]
    t_mean = stats.target_mean.to(dev)[None, :, None, None]
    o_std = stats.obj_std.to(dev)[None, :]
    o_mean = stats.obj_mean.to(dev)[None, :]
    p_std = stats.param_std.to(dev)[None, :]
    p_mean = stats.param_mean.to(dev)[None, :]
    in_std4 = stats.input_std[4].to(dev)
    in_mean4 = stats.input_mean[4].to(dev)
    p_std0 = stats.param_std[0].to(dev)
    p_mean0 = stats.param_mean[0].to(dev)

    c_out = len(DEFAULT_TARGET_CHANNELS)
    err_sq = torch.zeros(c_out, device=dev)
    ref_sq = torch.zeros(c_out, device=dev)
    sq_norm = 0.0
    mask_cnt = 0.0
    sh_sq = 0.0
    sh_cnt = 0.0
    qn_sq = 0.0
    bulk_cnt = 0.0
    obj_abs_norm = 0.0
    n_val = 0

    preds_o: list[np.ndarray] = []
    targs_o: list[np.ndarray] = []
    gparams_phys: list[np.ndarray] = []
    per_sample_rel_l2: list[np.ndarray] = []
    sample_preds_f: list[np.ndarray] = []
    sample_targs_f: list[np.ndarray] = []
    sample_masks: list[np.ndarray] = []

    amp_on = dev.type == "cuda"
    # Warmup
    for b0 in loader:
        b0 = b0.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            _ = model(b0, mode="full_field")
        break
    if amp_on:
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for batch in loader:
        batch = batch.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            out = model(batch, mode="full_field")
        pm = _to_grid_pred(out.field_mean.float(), batch.target_fields.float())
        tm = batch.target_fields.float()
        mask = batch.plasma_mask.float()

        diff_n = pm - tm
        sq_norm += float(((diff_n ** 2) * mask).sum())
        mask_cnt += float(mask.sum() * c_out)

        sdf_raw = batch.grid_inputs[:, 4:5] * in_std4 + in_mean4
        in_sh = mask * (sdf_raw.abs() < 0.12).float()
        in_bk = mask * (sdf_raw.abs() >= 0.12).float()
        sh_sq += float(((diff_n ** 2) * in_sh).sum())
        sh_cnt += float(in_sh.sum() * c_out)

        pred_p = pm * t_std + t_mean
        targ_p = tm * t_std + t_mean
        if stats.phi_scale_by_va:
            va_b = (batch.global_params[:, 0] * p_std0 + p_mean0).clamp_min(1.0).view(-1, 1, 1)
            pred_p = pred_p.clone()
            targ_p = targ_p.clone()
            pred_p[:, 0] = pred_p[:, 0] * va_b
            targ_p[:, 0] = targ_p[:, 0] * va_b
        err_sq += (((pred_p - targ_p) ** 2) * mask).sum(dim=(0, 2, 3))
        ref_sq += ((targ_p ** 2) * mask).sum(dim=(0, 2, 3))

        qn_diff = pred_p[:, 1:2] - pred_p[:, 2:3]
        qn_sq += float(((qn_diff ** 2) * in_bk).sum())
        bulk_cnt += float(in_bk.sum())

        if out.objective_mean is not None:
            on_p = out.objective_mean.float()
            on_t = batch.target_objectives.float()
            obj_abs_norm += float((on_p - on_t).abs().mean(dim=-1).sum())
            op_phys = on_p * o_std + o_mean
            ot_phys = on_t * o_std + o_mean
            if stats.log_obj_indices or stats.log10_eps_obj_indices:
                op_phys = op_phys.clone()
                ot_phys = ot_phys.clone()
                for li in stats.log_obj_indices:
                    if 0 <= li < op_phys.shape[1]:
                        op_phys[:, li] = torch.expm1(op_phys[:, li].clamp(-5.0, 12.0)).clamp_min(0.0)
                        ot_phys[:, li] = torch.expm1(ot_phys[:, li].clamp(-5.0, 12.0)).clamp_min(0.0)
                for li in stats.log10_eps_obj_indices:
                    if 0 <= li < op_phys.shape[1]:
                        eps = float(stats.log10_eps)
                        op_phys[:, li] = (torch.pow(10.0, op_phys[:, li].clamp(-5.0, 5.0)) - eps).clamp_min(0.0)
                        ot_phys[:, li] = (torch.pow(10.0, ot_phys[:, li].clamp(-5.0, 5.0)) - eps).clamp_min(0.0)
            preds_o.append(op_phys.cpu().numpy())
            targs_o.append(ot_phys.cpu().numpy())
            gp_raw = (batch.global_params.float() * p_std + p_mean).cpu().numpy()
            gparams_phys.append(gp_raw)

        if collect_arrays:
            se = (((pred_p - targ_p) ** 2) * mask).sum(dim=(2, 3))
            sr = ((targ_p ** 2) * mask).sum(dim=(2, 3)).clamp_min(1e-12)
            per_sample_rel_l2.append((se / sr).sqrt().cpu().numpy())
            sample_preds_f.append(pred_p.cpu().numpy().astype(np.float16))
            sample_targs_f.append(targ_p.cpu().numpy().astype(np.float16))
            sample_masks.append(mask.cpu().numpy().astype(np.uint8))

        n_val += batch.batch_size

    if amp_on:
        torch.cuda.synchronize(dev)
    infer_ms = ((time.perf_counter() - t0) * 1000.0) / max(n_val, 1)

    per_cell_mask = max(mask_cnt / max(c_out, 1), 1.0)
    per_ch_rmse = {
        DEFAULT_TARGET_CHANNELS[i]: round(float((err_sq[i] / per_cell_mask).sqrt()), 4)
        for i in range(c_out)
    }
    rel_l2 = {
        DEFAULT_TARGET_CHANNELS[i]: round(float((err_sq[i] / ref_sq[i].clamp_min(1e-12)).sqrt()), 5)
        for i in range(c_out)
    }

    yp_raw = np.concatenate(preds_o, axis=0)
    yt_raw = np.concatenate(targs_o, axis=0)
    gp_all = np.concatenate(gparams_phys, axis=0)
    if physics_derived_heads:
        yp = _derive_cft_objectives_from_fundamental(yp_raw, gp_all[:, 0], gp_all[:, 1], gp_all[:, 9])
        yt = _derive_cft_objectives_from_fundamental(yt_raw, gp_all[:, 0], gp_all[:, 1], gp_all[:, 9])
        eval_names = CFT_DERIVED_EVAL_NAMES
    else:
        yp = yp_raw
        yt = yt_raw
        eval_names = CFT_OBJECTIVE_NAMES[: yt.shape[1]]

    obj_metrics: dict[str, dict[str, float]] = {}
    per_obj_mae: dict[str, float] = {}
    for i, name in enumerate(eval_names):
        ss_res = float(np.sum((yt[:, i] - yp[:, i]) ** 2))
        ss_tot = float(np.sum((yt[:, i] - np.mean(yt[:, i])) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        rho, _ = spearmanr(yt[:, i], yp[:, i])
        mae = float(np.mean(np.abs(yt[:, i] - yp[:, i])))
        medae = float(np.median(np.abs(yt[:, i] - yp[:, i])))
        per_obj_mae[name] = round(mae, 5)
        entry: dict[str, float] = {
            "r2": round(float(r2), 4),
            "spearman_rho": round(float(rho), 4),
            "mae": round(mae, 5),
            "medae": round(medae, 5),
        }
        if name == "wall_erosion_mm_khr":
            lt = np.log1p(np.maximum(yt[:, i], 0.0))
            lp = np.log1p(np.maximum(yp[:, i], 0.0))
            entry["log1p_r2"] = round(float(1.0 - np.sum((lt - lp) ** 2) / max(float(np.sum((lt - lt.mean()) ** 2)), 1e-12)), 4)
        if name == "wall_lifetime_khr":
            wt = np.maximum(gp_all[:, 9], 0.1)
            er_t = np.maximum(yt[:, 3], 1.0e-4)
            er_p = np.maximum(yp[:, 3], 1.0e-4)
            lt10 = np.log10(wt / er_t)
            lp10 = np.log10(wt / er_p)
            entry["uncapped_log10_r2"] = round(float(1.0 - np.sum((lt10 - lp10) ** 2) / max(float(np.sum((lt10 - lt10.mean()) ** 2)), 1e-12)), 4)
            entry["pass_2khr_acc"] = round(float(np.mean((wt / er_t >= 2.0) == (wt / er_p >= 2.0))), 4)
            entry["pass_5khr_acc"] = round(float(np.mean((wt / er_t >= 5.0) == (wt / er_p >= 5.0))), 4)
        obj_metrics[name] = entry

    metrics = {
        "infer_ms_per_sample": round(infer_ms, 4),
        "val_field_rmse": round((sq_norm / max(mask_cnt, 1.0)) ** 0.5, 5),
        "val_sheath_rmse": round((sh_sq / max(sh_cnt, 1.0)) ** 0.5, 5),
        "val_objective_mae": round(obj_abs_norm / max(n_val, 1), 5),
        "val_quasineutral_rmse": round((qn_sq / max(bulk_cnt, 1.0)) ** 0.5, 5),
        "per_channel_rmse": per_ch_rmse,
        "field_rel_l2": rel_l2,
        "per_objective_mae": per_obj_mae,
        "objective_metrics": obj_metrics,
    }
    arrays = None
    if collect_arrays:
        rl2_all = np.concatenate(per_sample_rel_l2, axis=0)
        mean_err = rl2_all.mean(axis=1)
        order = np.argsort(mean_err)
        pick = np.unique(
            np.concatenate([
                order[:5],
                order[len(order) // 2 - 2 : len(order) // 2 + 3],
                order[-5:],
            ])
        )
        all_pf = np.concatenate(sample_preds_f, axis=0)
        all_tf = np.concatenate(sample_targs_f, axis=0)
        all_mk = np.concatenate(sample_masks, axis=0)
        arrays = {
            "val_pred_objectives": yp.astype(np.float32),
            "val_true_objectives": yt.astype(np.float32),
            "val_global_params": gp_all.astype(np.float32),
            "val_per_sample_rel_l2": rl2_all.astype(np.float32),
            "diagnostic_indices": pick.astype(np.int32),
            "diagnostic_pred_fields": all_pf[pick],
            "diagnostic_true_fields": all_tf[pick],
            "diagnostic_masks": all_mk[pick],
        }
        if physics_derived_heads:
            arrays["val_pred_fundamental"] = yp_raw.astype(np.float32)
            arrays["val_true_fundamental"] = yt_raw.astype(np.float32)
    return metrics, arrays


def _train_with_full_telemetry(
    method: str,
    train_ds: _MemDataset,
    val_ds: _MemDataset,
    stats: NormalizationStats,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    out_dir: Path,
    gcs_out: str,
    val_ids: list[str],
    eval_every: int = 2,
    init_ckpt_path: Path | None = None,
    phi_channel_weight: float = 1.0,
    warmup_epochs: int = 0,
    save_best: bool = False,
    physics_derived_heads: bool = False,
) -> tuple[torch.nn.Module, ShootoutResult, dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    s0 = train_ds[0]
    base_method, model_kwargs = _resolve_method_spec(method)
    model = build_method(
        base_method,
        input_channels=int(s0["grid_inputs"].shape[0]),
        output_channels=int(s0["target_fields"].shape[0]),
        global_param_dim=int(s0["global_params"].shape[0]),
        num_objectives=int(s0["target_objectives"].shape[0]),
        **model_kwargs,
    ).to(dev)
    if init_ckpt_path is not None and init_ckpt_path.is_file():
        ckpt = torch.load(init_ckpt_path, map_location=dev, weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        cur_sd = model.state_dict()
        compat = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(compat, strict=False)
        print(f"[{method}] Loaded pretrained weights from {init_ckpt_path.name}: {len(compat)}/{len(cur_sd)} tensors matched ({len(missing)} fresh)", flush=True)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = PlasmaSurrogateLoss(PlasmaLossConfig(phi_channel_weight=phi_channel_weight))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if warmup_epochs > 0 and warmup_epochs < epochs:
        def _lr_lambda(ep_idx: int) -> float:
            if ep_idx < warmup_epochs:
                return float(ep_idx + 1) / float(warmup_epochs)
            prog = float(ep_idx - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
            return 0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * prog))
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=lambda b: collate_surrogate_batch(b, fidelity_id="tier0_2d"),
    )

    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()
    last_loss = 0.0
    best_score = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        comp_sums: dict[str, float] = {}
        grad_norms: list[float] = []
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                out = model(batch, mode="full_field")
                loss, loss_dict = criterion(out, batch)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0))
            grad_norms.append(gn)
            optimizer.step()
            loss_sum += float(loss.detach())
            for k, v in loss_dict.items():
                if k != "total":
                    comp_sums[k] = comp_sums.get(k, 0.0) + float(v)
            n_batches += 1

        scheduler.step()
        ep_s = time.perf_counter() - t_ep0
        last_loss = loss_sum / max(n_batches, 1)
        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": round(last_loss, 6),
            "grad_norm_mean": round(float(np.mean(grad_norms)), 4),
            "grad_norm_max": round(float(np.max(grad_norms)), 4),
            "epoch_wall_s": round(ep_s, 3),
            "samples_per_s": round(len(train_ds) / max(ep_s, 1e-6), 1),
            "peak_vram_mb": round((torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if use_cuda else 0.0, 1),
        }
        for k, v in comp_sums.items():
            row[f"train_{k}"] = round(v / max(n_batches, 1), 6)

        if epoch == 1 or epoch % eval_every == 0 or epoch == epochs:
            vm, _ = _evaluate_full(
                model,
                val_ds,
                stats,
                dev,
                batch_size,
                collect_arrays=False,
                physics_derived_heads=physics_derived_heads,
            )
            row["val_field_rmse"] = vm["val_field_rmse"]
            row["val_sheath_rmse"] = vm["val_sheath_rmse"]
            row["val_objective_mae"] = vm["val_objective_mae"]
            row["val_quasineutral_rmse"] = vm["val_quasineutral_rmse"]
            for ck, cv in vm["field_rel_l2"].items():
                row[f"val_rel_l2_{ck}"] = cv
            for ok, ov in vm["objective_metrics"].items():
                row[f"val_r2_{ok}"] = ov["r2"]
                row[f"val_rho_{ok}"] = ov["spearman_rho"]
            print(
                f"[{method}] ep {epoch:3d}/{epochs} | loss={last_loss:.4f} | "
                f"val_rmse={vm['val_field_rmse']:.4f} | phi_L2={vm['field_rel_l2']['phi_v']:.4f} | "
                f"T_R2={vm['objective_metrics']['thrust_mn']['r2']:.4f} | "
                f"eta_R2={vm['objective_metrics']['anode_efficiency_pct']['r2']:.4f} | "
                f"er_rho={vm['objective_metrics']['wall_erosion_mm_khr']['spearman_rho']:.4f} | "
                f"{row['samples_per_s']:.0f} samp/s",
                flush=True,
            )
            if save_best:
                score = 0.5 * vm["val_field_rmse"] + 0.5 * vm["val_objective_mae"]
                if score < best_score:
                    best_score = score
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)

    train_wall_s = time.perf_counter() - t_train0
    if save_best and best_state is not None:
        model.load_state_dict(best_state)
        print(f"[{method}] Restored best validation checkpoint from epoch {best_epoch} (score={best_score:.5f})", flush=True)
    final_metrics, arrays = _evaluate_full(
        model,
        val_ds,
        stats,
        dev,
        batch_size,
        collect_arrays=True,
        physics_derived_heads=physics_derived_heads,
    )
    final_metrics["best_epoch"] = best_epoch
    peak_vram_mb = (torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if use_cuda else 0.0

    res = ShootoutResult(
        method=method,
        device=str(dev),
        param_count=param_count,
        epochs=epochs,
        train_wall_s=round(train_wall_s, 3),
        infer_ms_per_sample=final_metrics["infer_ms_per_sample"],
        peak_vram_mb=round(peak_vram_mb, 1),
        val_field_rmse=final_metrics["val_field_rmse"],
        val_sheath_rmse=final_metrics["val_sheath_rmse"],
        val_objective_mae=final_metrics["val_objective_mae"],
        val_quasineutral_rmse=final_metrics["val_quasineutral_rmse"],
        per_channel_rmse=final_metrics["per_channel_rmse"],
        per_objective_mae=final_metrics["per_objective_mae"],
        final_train_loss=round(last_loss, 5),
    )

    # Save rich per-epoch telemetry (JSONL + CSV) and upload to GCS
    hist_jsonl = out_dir / f"history_{method}.jsonl"
    hist_jsonl.write_text("\n".join(json.dumps(r) for r in history) + "\n")
    _upload_file(hist_jsonl, f"{gcs_out.rstrip('/')}/telemetry/history_{method}.jsonl")

    all_keys: list[str] = []
    for r in history:
        for k in r:
            if k not in all_keys:
                all_keys.append(k)
    hist_csv = out_dir / f"history_{method}.csv"
    with hist_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(history)
    _upload_file(hist_csv, f"{gcs_out.rstrip('/')}/telemetry/history_{method}.csv")

    if arrays is not None:
        # Compute grounded vs ungrounded validation sub-metrics for transparency
        grd_flags = np.array([_is_grounded_sample(s) for s in val_ds._samples], dtype=bool)
        rl2_all = arrays["val_per_sample_rel_l2"]
        yt_all = arrays["val_true_objectives"]
        yp_all = arrays["val_pred_objectives"]
        for tag, mask_arr in (("grounded_val", grd_flags), ("ungrounded_val", ~grd_flags)):
            cnt = int(mask_arr.sum())
            if cnt >= 5:
                sub_t_rho, _ = spearmanr(yt_all[mask_arr, 0], yp_all[mask_arr, 0])
                sub_th_rho, _ = spearmanr(yt_all[mask_arr, 2], yp_all[mask_arr, 2])
                sub_eta_rho, _ = spearmanr(yt_all[mask_arr, 4], yp_all[mask_arr, 4])
                final_metrics[tag] = {
                    "n": cnt,
                    "phi_rel_l2_median": round(float(np.median(rl2_all[mask_arr, 0])), 5),
                    "phi_rel_l2_mean": round(float(np.mean(rl2_all[mask_arr, 0])), 5),
                    "log10_ne_rel_l2_median": round(float(np.median(rl2_all[mask_arr, 1])), 5),
                    "thrust_spearman_rho": round(float(sub_t_rho), 4),
                    "theta90_spearman_rho": round(float(sub_th_rho), 4),
                    "eta_spearman_rho": round(float(sub_eta_rho), 4),
                }
        pred_npz = out_dir / f"val_predictions_{method}.npz"
        np.savez_compressed(
            pred_npz,
            val_design_ids=np.array(val_ids),
            objective_names=np.array(CFT_DERIVED_EVAL_NAMES if physics_derived_heads else CFT_OBJECTIVE_NAMES),
            fundamental_names=np.array(CFT_FUNDAMENTAL_NAMES),
            channel_names=np.array(DEFAULT_TARGET_CHANNELS),
            val_is_grounded=grd_flags,
            **arrays,
        )
        _upload_file(pred_npz, f"{gcs_out.rstrip('/')}/telemetry/val_predictions_{method}.npz")

    return model, res, final_metrics, model_kwargs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcs-episodes", required=True)
    ap.add_argument("--gcs-out", required=True)
    ap.add_argument("--methods", nargs="+", default=["ufno-2d", "transolver"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--init-ckpt-dir", default=None, help="Optional GCS dir with pretrained {method}.pt for multi-fidelity transfer")
    ap.add_argument("--normalize-phi-by-va", action="store_true", help="Train on dimensionless phi/V_a and invert to Volts at eval")
    ap.add_argument("--log-skewed-objectives", action="store_true", help="Apply log1p to wall_erosion (3) and wall_lifetime (5)")
    ap.add_argument("--grounded-weight", type=float, default=1.0, help="Upweight grounded steady episodes (phi_p85 <= 0.32 V_a) in loss")
    ap.add_argument("--phi-channel-weight", type=float, default=1.0, help="Relative field loss weight on channel 0 (phi)")
    ap.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warmup epochs before cosine decay")
    ap.add_argument("--save-best", action="store_true", help="Restore best validation checkpoint before final eval/save")
    ap.add_argument("--physics-derived-heads", action="store_true", help="Train on 4 fundamental observables [T, Ia, th90, erosion] and derive Isp, eta_a, wall_life analytically")
    ap.add_argument("--erosion-log10-eps", type=float, default=None, help="If set (e.g. 1e-4), transform wall erosion with log10(er + eps) instead of log1p(er) for full multi-decade resolution")
    args = ap.parse_args()

    work = Path("/tmp/surrogate_work")
    ep_dir = work / "episodes"
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    _download_gcs_dir(args.gcs_episodes, ep_dir)
    ids, samples = _load_episodes(
        ep_dir,
        max_samples=args.max_samples,
        physics_derived_heads=bool(args.physics_derived_heads),
    )

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(samples))
    n_val = max(32, int(round(len(samples) * args.val_fraction)))
    n_train = len(samples) - n_val
    train_idx = order[:n_train]
    val_idx = order[n_train:]
    train_ids = [ids[i] for i in train_idx]
    val_ids = [ids[i] for i in val_idx]
    train_raw = [samples[i] for i in train_idx]
    val_raw = [samples[i] for i in val_idx]
    print(f"[split] train={n_train}, val={n_val}", flush=True)

    split_manifest = {
        "gcs_episodes": args.gcs_episodes,
        "seed": args.seed,
        "n_total": len(samples),
        "n_train": n_train,
        "n_val": n_val,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "hyperparams": vars(args),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    sp_path = out_dir / "split_manifest.json"
    sp_path.write_text(json.dumps(split_manifest, indent=2))
    _upload_file(sp_path, f"{args.gcs_out.rstrip('/')}/telemetry/split_manifest.json")

    log10_eps_obj_indices: tuple[int, ...] = ()
    log10_eps = 1.0e-4
    if args.physics_derived_heads:
        if args.erosion_log10_eps is not None:
            log_obj_indices: tuple[int, ...] = (0, 1)
            log10_eps_obj_indices = (3,)
            log10_eps = float(args.erosion_log10_eps)
        else:
            log_obj_indices = (0, 1, 3)
    elif args.log_skewed_objectives:
        log_obj_indices = (3, 5)
    else:
        log_obj_indices = ()
    if args.grounded_weight != 1.0:
        n_grd = 0
        for s in train_raw:
            is_g = _is_grounded_sample(s)
            if is_g:
                n_grd += 1
            s["sample_weight"] = torch.tensor(float(args.grounded_weight if is_g else 1.0), dtype=torch.float32)
        print(f"[weights] Grounded train episodes: {n_grd}/{len(train_raw)} ({100.0*n_grd/max(len(train_raw),1):.1f}%), grounded_weight={args.grounded_weight}", flush=True)

    stats = fit_normalization(
        train_raw,
        phi_scale_by_va=bool(args.normalize_phi_by_va),
        log_obj_indices=log_obj_indices,
        log10_eps_obj_indices=log10_eps_obj_indices,
        log10_eps=log10_eps,
    )
    stats_path = out_dir / "norm_stats.npz"
    stats.save(stats_path)
    _upload_file(stats_path, f"{args.gcs_out.rstrip('/')}/norm_stats.npz")

    train_ds = _MemDataset(train_raw, stats)
    val_ds = _MemDataset(val_raw, stats)

    results: list[ShootoutResult] = []
    extended: dict[str, Any] = {}
    for method in args.methods:
        init_ckpt: Path | None = None
        if args.init_ckpt_dir:
            base_m, _ = _resolve_method_spec(method)
            cand = out_dir / f"init_{method}.pt"
            if _download_single_file(f"{args.init_ckpt_dir.rstrip('/')}/{method}.pt", cand):
                init_ckpt = cand
            elif base_m != method and _download_single_file(f"{args.init_ckpt_dir.rstrip('/')}/{base_m}.pt", cand):
                init_ckpt = cand
        print(f"\n=== Training {method} ({args.epochs} epochs, bs={args.batch_size}, init={init_ckpt is not None}, phi/Va={args.normalize_phi_by_va}, grd_w={args.grounded_weight}) ===", flush=True)
        model, res, ext, model_kwargs = _train_with_full_telemetry(
            method,
            train_ds,
            val_ds,
            stats,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            out_dir=out_dir,
            gcs_out=args.gcs_out,
            val_ids=val_ids,
            eval_every=args.eval_every,
            init_ckpt_path=init_ckpt,
            phi_channel_weight=args.phi_channel_weight,
            warmup_epochs=args.warmup_epochs,
            save_best=args.save_best,
            physics_derived_heads=bool(args.physics_derived_heads),
        )
        results.append(res)
        extended[method] = ext
        print(f"[{method}] rel_l2={ext['field_rel_l2']}", flush=True)
        print(f"[{method}] obj={ext['objective_metrics']}", flush=True)

        base_method, _ = _resolve_method_spec(method)
        ckpt_path = out_dir / f"{method}.pt"
        torch.save(
            {
                "method": method,
                "base_method": base_method,
                "model_kwargs": model_kwargs,
                "state_dict": model.state_dict(),
                "input_channels": int(train_raw[0]["grid_inputs"].shape[0]),
                "output_channels": int(train_raw[0]["target_fields"].shape[0]),
                "global_param_dim": int(train_raw[0]["global_params"].shape[0]),
                "num_objectives": int(train_raw[0]["target_objectives"].shape[0]),
                "phi_scale_by_va": bool(args.normalize_phi_by_va),
                "log_obj_indices": list(log_obj_indices),
                "log10_eps_obj_indices": list(log10_eps_obj_indices),
                "log10_eps": float(log10_eps),
                "physics_derived_heads": bool(args.physics_derived_heads),
                "result": res.to_dict(),
                "extended": ext,
            },
            ckpt_path,
        )
        _upload_file(ckpt_path, f"{args.gcs_out.rstrip('/')}/{method}.pt")

    md = format_shootout_markdown(results)
    payload = {
        "gcs_episodes": args.gcs_episodes,
        "n_total": len(samples),
        "n_train": n_train,
        "n_val": n_val,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "results": [r.to_dict() for r in results],
        "extended": extended,
        "markdown": md,
    }
    json_path = out_dir / "shootout_results.json"
    md_path = out_dir / "shootout_results.md"
    json_path.write_text(json.dumps(payload, indent=2))
    md_path.write_text(md + "\n")
    _upload_file(json_path, f"{args.gcs_out.rstrip('/')}/shootout_results.json")
    _upload_file(md_path, f"{args.gcs_out.rstrip('/')}/shootout_results.md")
    print("\n=== FINAL SHOOTOUT TABLE ===", flush=True)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
