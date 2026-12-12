"""One-line Python inference & dataset loader for the GraPHIC Stage 4A v3
5-model physics-informed neural operator ensemble + calibrated P(stable) guard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SURR_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _SURR_ROOT.parent
for _p in (_REPO_ROOT, _SURR_ROOT, _REPO_ROOT / "MDO", _REPO_ROOT / "modern" / "src", _REPO_ROOT / "modern"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.contracts import SurrogateBatch  # noqa: E402
from common.dataset import NormalizationStats  # noqa: E402
from common.registry import build_method  # noqa: E402

XENON_MASS_KG = 2.1801714e-25
SCCM_XE_TO_KG_S = 4.477962e17 * XENON_MASS_KG
G0_M_S2 = 9.80665


def load_clean_episode(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load one canonical Stage 4A clean-TOF .npz episode into NumPy arrays."""
    with np.load(npz_path) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def _derive_analytical(fund: np.ndarray, gp: np.ndarray) -> np.ndarray:
    """Exact conservation laws: [T, Ia, th90, er] -> [T, Isp, th90, er, eta_a, life_uncapped, Ia]."""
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
    life = wt / np.maximum(er, 1e-5)
    return np.stack([t_mn, isp, th90, er, eta, life, ia_a], axis=1)


class Stage4AV3Ensemble:
    """5-model v3 (log10 erosion + 4 fundamental heads) ensemble with exact analytical
    conservation laws and optional calibrated P(stable) guard scoring."""

    def __init__(
        self,
        members: list[tuple[str, torch.nn.Module, NormalizationStats]],
        *,
        stability_ckpt: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        self.members = members
        self.stability_ckpt = stability_ckpt
        self.device = torch.device(device)

    @torch.no_grad()
    def predict_tensors(
        self,
        grid_inputs: np.ndarray,
        plasma_mask: np.ndarray,
        global_params: np.ndarray,
        *,
        batch_size: int = 32,
    ) -> dict[str, np.ndarray]:
        """Predict ensemble means, 1-sigma epistemic uncertainties, and phi_p85/V_a."""
        n = len(grid_inputs)
        all_fund, all_der, all_p85 = [], [], []
        for name, model, stats in self.members:
            # U-FNO complex FFT einsum falls back cleanly to CPU on Apple MPS
            dev = torch.device("cpu") if (self.device.type == "mps" and "ufno" in name) else self.device
            model = model.to(dev).eval()
            in_m, in_s = stats.input_mean.to(dev)[None, :, None, None], stats.input_std.to(dev)[None, :, None, None]
            p_m, p_s = stats.param_mean.to(dev)[None, :], stats.param_std.to(dev)[None, :]
            o_m, o_s = stats.obj_mean.to(dev)[None, :], stats.obj_std.to(dev)[None, :]
            t_m, t_s = stats.target_mean.to(dev)[None, :, None, None], stats.target_std.to(dev)[None, :, None, None]

            f_out = np.zeros((n, 4), dtype=np.float32)
            p85_out = np.zeros(n, dtype=np.float32)
            for i0 in range(0, n, batch_size):
                i1 = min(n, i0 + batch_size)
                gi_t = torch.from_numpy(grid_inputs[i0:i1]).to(dev)
                pm_t = torch.from_numpy(plasma_mask[i0:i1]).to(dev)
                gp_t = torch.from_numpy(global_params[i0:i1]).to(dev)
                b = SurrogateBatch(
                    global_params=(gp_t - p_m) / p_s,
                    grid_inputs=(gi_t - in_m) / in_s,
                    plasma_mask=pm_t,
                    fidelity_id="tier0_2d",
                )
                out = model(b, mode="full_field")
                op = (out.objective_mean.float() * o_s + o_m).clone()
                for li in stats.log_obj_indices:
                    op[:, li] = torch.expm1(op[:, li].clamp(-5.0, 12.0)).clamp_min(0.0)
                for li in stats.log10_eps_obj_indices:
                    eps = float(stats.log10_eps)
                    op[:, li] = (torch.pow(10.0, op[:, li].clamp(-5.0, 5.0)) - eps).clamp_min(0.0)
                f_out[i0:i1] = op.cpu().numpy()

                fm = out.field_mean.float()
                if fm.ndim == 3:
                    B, _, H, W = gi_t.shape
                    fm = fm.reshape(B, H, W, 6).permute(0, 3, 1, 2)
                fm = fm * t_s + t_m
                va_b = gp_t[:, 0].clamp_min(1.0)
                phi_frac = fm[:, 0] if stats.phi_scale_by_va else (fm[:, 0] / va_b.view(-1, 1, 1))
                p85_out[i0:i1] = torch.quantile(phi_frac[:, :, 68:116].reshape(i1 - i0, -1), 0.85, dim=1).cpu().numpy()

            all_fund.append(f_out)
            all_der.append(_derive_analytical(f_out, global_params))
            all_p85.append(p85_out)

        all_fund_a = np.stack(all_fund, axis=0)
        all_der_a = np.stack(all_der, axis=0)
        all_p85_a = np.stack(all_p85, axis=0)

        ens_f = all_fund_a.mean(axis=0).copy()
        for li in (0, 1):
            ens_f[:, li] = np.expm1(np.mean(np.log1p(np.maximum(all_fund_a[:, :, li], 0.0)), axis=0))
        ens_f[:, 3] = np.maximum(10.0 ** np.mean(np.log10(np.maximum(all_fund_a[:, :, 3], 0.0) + 1e-4), axis=0) - 1e-4, 0.0)
        ens_d = _derive_analytical(ens_f, global_params)
        return {
            "mean": ens_d,
            "std": all_der_a.std(axis=0),
            "phi_p85_frac_va": all_p85_a.mean(axis=0),
            "phi_p85_frac_va_max": all_p85_a.max(axis=0),
        }

    def predict_from_params(self, params_list: list[dict[str, Any]]) -> list[dict[str, float]]:
        """End-to-end physics synthesis + 5-model v3 inference + P(stable) scoring from raw 27D dicts."""
        from MDO.scripts.build_stage4a_full_plan import _build_single_input
        from MDO.scripts.train_stability_classifier import extract_stability_features, predict_stability

        built = [_build_single_input(p) for p in params_list]
        gi = np.stack([b[0] for b in built], axis=0)
        pm = np.stack([b[1] for b in built], axis=0)
        gp = np.stack([b[2] for b in built], axis=0)
        res = self.predict_tensors(gi, pm, gp)

        p_stab = np.full(len(params_list), float("nan"), dtype=np.float32)
        if self.stability_ckpt is not None:
            feats = np.stack([extract_stability_features(p) for p in params_list], axis=0)
            p_stab, _ = predict_stability(self.stability_ckpt, feats)

        cols = ("thrust_mn", "anode_isp_s", "theta_90_deg", "wall_erosion_mm_khr", "anode_efficiency_pct", "wall_lifetime_uncapped_khr", "anode_current_a")
        out = []
        for i in range(len(params_list)):
            row = {cols[j]: round(float(res["mean"][i, j]), 4) for j in range(len(cols))}
            row["wall_lifetime_cap100_khr"] = round(min(100.0, row["wall_lifetime_uncapped_khr"]), 3)
            row["thrust_std_mn"] = round(float(res["std"][i, 0]), 3)
            row["theta_90_std_deg"] = round(float(res["std"][i, 2]), 2)
            row["eta_std_pct"] = round(float(res["std"][i, 4]), 2)
            row["phi_p85_frac_va"] = round(float(res["phi_p85_frac_va"][i]), 3)
            if np.isfinite(p_stab[i]):
                row["p_stable"] = round(float(p_stab[i]), 4)
            out.append(row)
        return out


def load_v3_ensemble(
    ft_dir: str | Path = "out/surrogate_s4a_clean_log10_ft",
    scratch_dir: str | Path = "out/surrogate_s4a_clean_log10_scratch",
    stability_ckpt: str | Path | None = "out/surrogate_s4a_clean_log10_ft/stability_classifier.pt",
    device: str = "cpu",
) -> Stage4AV3Ensemble:
    """Load all 5 v3 checkpoints (2x FT + 3x Scratch) + optional P(stable) classifier."""
    if ft_dir == "out/surrogate_s4a_clean_log10_ft" and scratch_dir == "out/surrogate_s4a_clean_log10_scratch":
        from cft_revival.studio.models import FT, SCRATCH, model_root

        root = model_root(_REPO_ROOT)
        ft_dir, scratch_dir = root / FT, root / SCRATCH
        if stability_ckpt == "out/surrogate_s4a_clean_log10_ft/stability_classifier.pt":
            stability_ckpt = ft_dir / "stability_classifier.pt"
    specs = [
        ("ft_ufno", Path(ft_dir), "ufno-2d"),
        ("ft_transolver", Path(ft_dir), "transolver"),
        ("sc_ufno", Path(scratch_dir), "ufno-2d"),
        ("sc_transolver", Path(scratch_dir), "transolver"),
        ("sc_transolver_xl", Path(scratch_dir), "transolver-xl"),
    ]
    members = []
    for tag, d, m in specs:
        ckpt = torch.load(d / f"{m}.pt", map_location="cpu", weights_only=True)
        stats = NormalizationStats.load(d / "norm_stats.npz")
        base = ckpt.get("base_method", "transolver" if "transolver" in m else m)
        model = build_method(
            base,
            input_channels=ckpt["input_channels"],
            output_channels=ckpt["output_channels"],
            global_param_dim=ckpt["global_param_dim"],
            num_objectives=ckpt["num_objectives"],
            **ckpt.get("model_kwargs", {}),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        members.append((tag, model, stats))

    stab = None
    if stability_ckpt is not None and Path(stability_ckpt).is_file():
        stab = torch.load(stability_ckpt, map_location="cpu", weights_only=True)
    return Stage4AV3Ensemble(members, stability_ckpt=stab, device=device)
