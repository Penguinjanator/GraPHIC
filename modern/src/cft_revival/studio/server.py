"""Local-first HTTP + SSE backend for ``graphic studio``.

The server uses ``http.server.ThreadingHTTPServer``. For CFT/HEMPT inference,
run ``python -m pip install --upgrade "graphic-pic[studio]"`` followed by
``graphic models download`` before starting Studio. See HOW_TO_USE.md for the
validation workflow.

Endpoints:
  GET  /                         Studio workbench or backend status page
  GET  /api/health               Engine version, CUDA/MPS/CPU status, surrogate & champion info
  GET  /api/presets              Verified champion thruster designs (disk + bundled fallback)
  POST /api/predict              Stage 4A v3 5-model ensemble + P(stable) + 2D fields + pre-PIC audit
  POST /api/diagnose             Autonomous physics diagnostic copilot (``diagnose_run``)
  POST /api/sim/plan             Preview physical duration, step count and wall time
  POST /api/sim/check            Check Vertex AI or forwarded CUDA access
  GET  /api/sim/active           List current jobs for reconnecting clients
  POST /api/sim/start            Dispatch local, tunneled CUDA or Vertex AI PIC
  GET  /api/sim/stream?job_id=.. Server-Sent Events (SSE) live telemetry + 2D field snapshots
  POST /api/sim/stop             Cancel a running simulation job
  GET  /api/validation           List saved run summaries
  GET  /api/validation?job_id=.. Read one saved prediction and its PIC comparison
  POST /api/validation/vertex    List saved Studio jobs in the configured bucket
  POST /api/validation/recover   Recover a completed Vertex run into local history
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import importlib.util
import json
import math
import platform
import statistics
import sys
import threading
import time
import types
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

import numpy as np

from cft_revival._version import __version__ as ENGINE_VERSION

from . import models, paths, validation
from .planning import plan_run, rate_key

# --------------------------------------------------------------------------- Constants & Repo Paths

CHAMPION_PRESET_IDS = (
    "cv2_v3p_05",
    "cv2_26d_s2_163",
    "cv2_26d_s2_130",
    "cv2_16d_s2_084",
)

_THIS_FILE = Path(__file__).resolve()
_MODERN_SRC = _THIS_FILE.parents[2]
_REPO_ROOT = paths.repo_root()

# Verified real champion parameter dicts (exact copies of Clean v2 H100 PIC runs)
_BUNDLED_CHAMPIONS: dict[str, dict[str, Any]] = {
    "cv2_v3p_05": {
        "design_id": "cv2_v3p_05",
        "label": "cv2_v3p_05 — All-Time Record Balanced Champion (401 V Al2O3, 48.4% eta, 94 khr)",
        "category": "prospective_champion",
        "disk_relpath": "out/cft_hempt_cleanv2_v3_prospective_32/results/cv2_v3p_05.json",
        "params": {
            "v_anode_v": 401.1020015925169,
            "mass_flow_sccm": 4.505030593834817,
            "r_anode_mm": 12.98914653249085,
            "r_c1_mm": 5.242063176818192,
            "r_c2_mm": 12.547107480466366,
            "r_exit_mm": 9.468880152329803,
            "l_stage1_mm": 18.00381851568818,
            "l_stage2_mm": 20.53063528239727,
            "l_stage3_mm": 18.754809698089957,
            "wall_thickness_mm": 3.338381413836032,
            "wall_eps_r": 9.8,
            "b_rem_m1_t": 0.8386429882608354,
            "b_rem_m2_t": 0.9646033296827228,
            "b_rem_m3_t": 1.231090746028349,
            "magnet_thick_mm": 9.13082274235785,
            "exit_ring_shift_mm": 0.14425350911915302,
            "aux_magnet_ratio": 0.4718057222664357,
            "m1_dr_in_a_mm": 3.1997714210301638,
            "m1_dr_in_b_mm": 6.239402354229242,
            "m2_dr_in_a_mm": 5.567854463122785,
            "m2_dr_in_b_mm": 4.9352733343839645,
            "m3_dr_in_a_mm": 5.895950763486326,
            "m3_dr_in_b_mm": 1.7769055063836277,
            "mag_tilt_m1_deg": 18.58711000531912,
            "mag_tilt_m2_deg": 14.496545288711786,
            "mag_tilt_m3_deg": -26.97821231558919,
            "mag_tilt_aux_deg": -55.99790956825018,
        },
        "verified_pic": {
            "thrust_mn": 12.0142,
            "anode_isp_s": 2785.52,
            "theta_90_deg": 42.21,
            "anode_efficiency_pct": 48.39,
            "wall_erosion_mm_khr": 0.03552,
            "wall_lifetime_khr": 93.99,
            "ceramic": "Al2O3",
        },
    },
    "cv2_26d_s2_163": {
        "design_id": "cv2_26d_s2_163",
        "label": "cv2_26d_s2_163 — Stage 2 Halbach Long-Life Champion (500 V Al2O3, 44.8% eta, 54.3 khr)",
        "category": "stage2_champion",
        "disk_relpath": "out/cft_hempt_cleanv2_26d_w1_192/results/cv2_26d_s2_163.json",
        "params": {
            "v_anode_v": 500.0,
            "mass_flow_sccm": 4.244218,
            "r_anode_mm": 14.219606313854456,
            "r_c1_mm": 6.537721987813711,
            "r_c2_mm": 12.719199430197477,
            "r_exit_mm": 15.048667658120394,
            "l_stage1_mm": 21.32548558153212,
            "l_stage2_mm": 21.59081146866083,
            "l_stage3_mm": 14.506478764116764,
            "wall_thickness_mm": 1.5980865629389882,
            "wall_eps_r": 9.8,
            "b_rem_m1_t": 1.345063610142097,
            "b_rem_m2_t": 1.1300616736058147,
            "b_rem_m3_t": 1.2754573853686453,
            "magnet_thick_mm": 8.834993097931147,
            "exit_ring_shift_mm": 1.4314184729009867,
            "aux_magnet_ratio": -0.5747268933802843,
            "m1_dr_in_a_mm": 2.599693769123405,
            "m1_dr_in_b_mm": 0.737492579035461,
            "m2_dr_in_a_mm": 2.711175065021962,
            "m2_dr_in_b_mm": 6.48129341378808,
            "m3_dr_in_a_mm": 6.825311167165637,
            "m3_dr_in_b_mm": 5.256059302017093,
            "mag_tilt_m1_deg": -41.566280610859394,
            "mag_tilt_m2_deg": 3.5347789898514748,
            "mag_tilt_m3_deg": -35.048590740188956,
            "mag_tilt_aux_deg": 62.13259952142835,
        },
        "verified_pic": {
            "thrust_mn": 11.0014,
            "anode_isp_s": 2707.44,
            "theta_90_deg": 49.95,
            "anode_efficiency_pct": 44.82,
            "wall_erosion_mm_khr": 0.02945,
            "wall_lifetime_khr": 54.26,
            "ceramic": "Al2O3",
        },
    },
    "cv2_26d_s2_130": {
        "design_id": "cv2_26d_s2_130",
        "label": "cv2_26d_s2_130 — Narrow-Plume Benchmark (500 V BN, 32.95 deg, 2904 s Isp)",
        "category": "narrow_plume",
        "disk_relpath": "out/cft_hempt_cleanv2_26d_w1_192/results/cv2_26d_s2_130.json",
        "params": {
            "v_anode_v": 500.0,
            "mass_flow_sccm": 4.236907,
            "r_anode_mm": 5.09894554503262,
            "r_c1_mm": 10.70242715254426,
            "r_c2_mm": 15.046101536601782,
            "r_exit_mm": 16.445000293664634,
            "l_stage1_mm": 19.97996045462787,
            "l_stage2_mm": 18.98582300916314,
            "l_stage3_mm": 8.30125761218369,
            "wall_thickness_mm": 2.844470656476915,
            "wall_eps_r": 4.5,
            "b_rem_m1_t": 0.9865583273582161,
            "b_rem_m2_t": 1.1600428618490697,
            "b_rem_m3_t": 1.3498973580077291,
            "magnet_thick_mm": 7.923495002090931,
            "exit_ring_shift_mm": -2.4311005026102066,
            "aux_magnet_ratio": 0.08341407291591163,
            "m1_dr_in_a_mm": 2.1016875952482224,
            "m1_dr_in_b_mm": 4.745144571177661,
            "m2_dr_in_a_mm": 4.193249702919275,
            "m2_dr_in_b_mm": 2.051060222554952,
            "m3_dr_in_a_mm": 5.251677997410297,
            "m3_dr_in_b_mm": 5.063916067127138,
            "mag_tilt_m1_deg": 1.6871967259794474,
            "mag_tilt_m2_deg": 38.60976283438504,
            "mag_tilt_m3_deg": -32.17330408282578,
            "mag_tilt_aux_deg": 30.520362351089716,
        },
        "verified_pic": {
            "thrust_mn": 11.7804,
            "anode_isp_s": 2904.15,
            "theta_90_deg": 32.95,
            "anode_efficiency_pct": 39.18,
            "wall_erosion_mm_khr": 8.82739,
            "wall_lifetime_khr": 0.322,
            "ceramic": "BN",
        },
    },
    "cv2_16d_s2_084": {
        "design_id": "cv2_16d_s2_084",
        "label": "cv2_16d_s2_084 — High-Thrust COTS Stepped-Ring Baseline (500 V Al2O3, 19.8 mN, m*=3 trefoil)",
        "category": "cots_high_thrust",
        "disk_relpath": "out/cft_hempt_cleanv2_16d_w1_128/results/cv2_16d_s2_084.json",
        "params": {
            "v_anode_v": 500.0,
            "mass_flow_sccm": 9.039935,
            "r_anode_mm": 7.0516835153102875,
            "r_c1_mm": 8.100871774367988,
            "r_c2_mm": 8.52949995547533,
            "r_exit_mm": 12.167560961097479,
            "l_stage1_mm": 12.843194793909788,
            "l_stage2_mm": 15.954116977751255,
            "l_stage3_mm": 9.935863338410854,
            "wall_thickness_mm": 3.0670134034007788,
            "wall_eps_r": 9.8,
            "b_rem_m1_t": 0.7647388937417418,
            "b_rem_m2_t": 1.2199910170398653,
            "b_rem_m3_t": 1.1359326135367156,
            "magnet_thick_mm": 9.880538428202271,
            "exit_ring_shift_mm": 2.872540636919439,
            "aux_magnet_ratio": 0.17927923388779166,
            "m1_dr_in_a_mm": 1.5491882590577005,
            "m1_dr_in_b_mm": 0.5,
            "m2_dr_in_a_mm": 0.928628181107342,
            "m2_dr_in_b_mm": 0.5,
            "m3_dr_in_a_mm": 4.138061005622149,
            "m3_dr_in_b_mm": 0.5,
            "mag_tilt_m1_deg": 0.0,
            "mag_tilt_m2_deg": 0.0,
            "mag_tilt_m3_deg": 0.0,
            "mag_tilt_aux_deg": 0.0,
        },
        "verified_pic": {
            "thrust_mn": 19.7550,
            "anode_isp_s": 2282.55,
            "theta_90_deg": 46.99,
            "anode_efficiency_pct": 35.63,
            "wall_erosion_mm_khr": 12.03003,
            "wall_lifetime_khr": 0.255,
            "ceramic": "Al2O3",
        },
    },
}

_PLACEHOLDER_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GraPHIC Studio Backend</title>
  <style>
    body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin: 2rem; line-height: 1.55; color: #e2e8f0; background: #0b1120; }
    code { background: #1e293b; padding: 0.15rem 0.4rem; border-radius: 4px; }
    a { color: #38bdf8; }
    ul { padding-left: 1.25rem; }
  </style>
</head>
<body>
  <h1>GraPHIC Studio Backend (v__VERSION__)</h1>
  <p>Local-first HTTP &amp; SSE API is running. Drop a <code>studio_ui.html</code> alongside <code>server.py</code> to mount the full frontend UI.</p>
  <h2>Endpoints</h2>
  <ul>
    <li><code>GET</code> <a href="/api/health">/api/health</a> — Engine, GPU, surrogate, and champion status</li>
    <li><code>GET</code> <a href="/api/presets">/api/presets</a> — Verified Clean v2 champion presets</li>
    <li><code>POST /api/predict</code> — Stage 4A v3 5-model ensemble + calibrated P(stable) + 2D fields</li>
    <li><code>POST /api/diagnose</code> — Autonomous physics diagnostic copilot</li>
    <li><code>POST /api/sim/plan</code> — Preview step count and wall time</li>
    <li><code>POST /api/sim/check</code> — Check remote access</li>
    <li><a href="/api/sim/active"><code>GET /api/sim/active</code></a> — List active jobs</li>
    <li><code>POST /api/sim/start</code> — Start local or remote PIC</li>
    <li><a href="/api/validation"><code>GET /api/validation</code></a> — List saved comparisons or append <code>?job_id=...</code> for one report</li>
    <li><code>GET /api/sim/stream?job_id=...</code> — Live Server-Sent Events (SSE) telemetry &amp; 2D field snapshots</li>
    <li><code>POST /api/sim/stop</code> — Stop a running simulation job</li>
  </ul>
</body>
</html>
"""


# --------------------------------------------------------------------------- Safe Dynamic Imports


def _load_diagnostics_module() -> Any:
    """Import diagnostics_copilot cleanly whether or not Warp is installed."""
    try:
        from cft_revival.pic2d import diagnostics_copilot as dc  # type: ignore[import-not-found]

        return dc
    except Exception:
        mod_path = _MODERN_SRC / "cft_revival" / "pic2d" / "diagnostics_copilot.py"
        spec = importlib.util.spec_from_file_location("_graphic_diagnostics_copilot", mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load diagnostics_copilot from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _ensure_pic2d_cpu_importable() -> bool:
    """Ensure pure-NumPy cft_revival.pic2d.simulation can be imported even without Warp."""
    if str(_MODERN_SRC) not in sys.path:
        sys.path.insert(0, str(_MODERN_SRC))
    try:
        import cft_revival.pic2d.simulation  # noqa: F401

        return True
    except ImportError:
        pass

    # If Warp is absent, cft_revival/__init__.py eagerly imports ecsim_exact -> warp_backend.
    # Register lightweight namespace packages pointing to the real source dirs so pure-NumPy
    # PIC2DSimulation(backend="cpu") remains usable without touching unowned __init__.py files.
    for pkg_name, rel in (
        ("cft_revival", "cft_revival"),
        ("cft_revival.pic2d", "cft_revival/pic2d"),
        ("cft_revival.orbit_mc", "cft_revival/orbit_mc"),
    ):
        pkg_dir = _MODERN_SRC / rel
        if pkg_dir.is_dir():
            m = types.ModuleType(pkg_name)
            m.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            m.__package__ = pkg_name
            sys.modules[pkg_name] = m
    try:
        import cft_revival.pic2d.simulation  # noqa: F401

        return True
    except Exception:
        return False


def _normalize_27d_params(raw: Mapping[str, Any]) -> dict[str, float]:
    """Normalize a 16D/17D/27D thruster design dict into a complete 27D float dict."""
    base = dict(_BUNDLED_CHAMPIONS["cv2_v3p_05"]["params"])
    out: dict[str, float] = {}
    for k, default_val in base.items():
        if k in raw and raw[k] is not None:
            out[k] = float(raw[k])
        else:
            out[k] = float(default_val)
    # Handle 16D/17D COTS designs where dr_in / mag_tilt are omitted
    if "mag_tilt_m3_deg" not in raw and "m3_dr_in_a_mm" not in raw:
        r0, r1, r2, r3 = out["r_anode_mm"], out["r_c1_mm"], out["r_c2_mm"], out["r_exit_mm"]
        for k_idx, (ra, rb) in enumerate([(r0, r1), (r1, r2), (r2, r3)], start=1):
            rmax_s = max(ra, rb)
            out[f"m{k_idx}_dr_in_a_mm"] = float(max(0.5, (rmax_s - ra) + 0.5))
            out[f"m{k_idx}_dr_in_b_mm"] = float(max(0.5, (rmax_s - rb) + 0.5))
            out[f"mag_tilt_m{k_idx}_deg"] = 0.0
        out["mag_tilt_aux_deg"] = 0.0
    return out


def _downsample_2d(arr: np.ndarray, stride: int = 3, ndigits: int = 2) -> list[list[float]]:
    sub = np.asarray(arr[::stride, ::stride], dtype=np.float64)
    sub = np.where(np.isfinite(sub), np.round(sub, ndigits), 0.0)
    return sub.tolist()


# --------------------------------------------------------------------------- Surrogate Manager


class _SurrogateService:
    """Lazy-loaded Stage 4A v3 5-model ensemble + calibrated P(stable) guard."""

    def __init__(self, repo_root: Path, model_dir: Path | None = None) -> None:
        self.repo_root = repo_root
        root = Path(model_dir).resolve() if model_dir else models.model_root(repo_root)
        self.bundle = root.name if model_dir or root.name == models.TAG else "local-v3"
        self.ft_dir = root / models.FT
        self.scratch_dir = root / models.SCRATCH
        self.stability_ckpt_path = self.ft_dir / "stability_classifier.pt"
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: str | None = None
        self._prepared_members: list[tuple[str, Any, Any, Any, dict[str, Any]]] = []
        self._stability_ckpt: dict[str, Any] | None = None
        self._device_label = "cpu"
        self._build_single_input: Any = None
        self._extract_stability_features: Any = None
        self._predict_stability: Any = None
        self._derive_analytical: Any = None
        self._SurrogateBatch: Any = None
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="v3-surr")

    def checkpoints_present(self) -> bool:
        req = [
            self.ft_dir / "ufno-2d.pt",
            self.ft_dir / "transolver.pt",
            self.ft_dir / "norm_stats.npz",
            self.scratch_dir / "ufno-2d.pt",
            self.scratch_dir / "transolver.pt",
            self.scratch_dir / "transolver-xl.pt",
            self.scratch_dir / "norm_stats.npz",
        ]
        return all(p.is_file() for p in req)

    def status(self) -> dict[str, Any]:
        torch_ok = False
        try:
            import torch  # noqa: F401

            torch_ok = True
        except Exception:
            torch_ok = False
        return {
            "available": bool(torch_ok and self.checkpoints_present()),
            "loaded": self._loaded,
            "device": self._device_label,
            "checkpoints_present": self.checkpoints_present(),
            "stability_classifier_present": self.stability_ckpt_path.is_file(),
            "n_members": len(self._prepared_members) if self._loaded else (5 if self.checkpoints_present() else 0),
            "load_error": self._load_error,
        }

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not self.checkpoints_present():
                raise RuntimeError(
                    f"Stage 4A v3 checkpoints not found under {self.ft_dir} and {self.scratch_dir}"
                )
            import torch

            surr_root = self.repo_root / "surrogate-models"
            mdo_root = self.repo_root / "MDO"
            for p in (surr_root, mdo_root, self.repo_root):
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))

            from common.contracts import SurrogateBatch  # type: ignore[import-not-found]
            from graphic_foundation_loader import (  # type: ignore[import-not-found]
                _derive_analytical,
                load_v3_ensemble,
            )
            # Both surrogate-models and MDO define a top-level scripts package.
            from MDO.scripts.build_stage4a_full_plan import _build_single_input  # type: ignore[import-not-found]
            from MDO.scripts.train_stability_classifier import (  # type: ignore[import-not-found]
                extract_stability_features,
                predict_stability,
            )

            if torch.cuda.is_available():
                dev_str = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                dev_str = "mps"
            else:
                dev_str = "cpu"

            ens = load_v3_ensemble(
                ft_dir=self.ft_dir,
                scratch_dir=self.scratch_dir,
                stability_ckpt=self.stability_ckpt_path if self.stability_ckpt_path.is_file() else None,
                device=dev_str,
            )
            prepared = []
            for name, model, stats in ens.members:
                dev = torch.device("cpu") if (dev_str == "mps" and "ufno" in name) else torch.device(dev_str)
                model = model.to(dev).eval()
                tensors = {
                    "in_m": stats.input_mean.to(dev)[None, :, None, None],
                    "in_s": stats.input_std.to(dev)[None, :, None, None],
                    "p_m": stats.param_mean.to(dev)[None, :],
                    "p_s": stats.param_std.to(dev)[None, :],
                    "o_m": stats.obj_mean.to(dev)[None, :],
                    "o_s": stats.obj_std.to(dev)[None, :],
                    "t_m": stats.target_mean.to(dev)[None, :, None, None],
                    "t_s": stats.target_std.to(dev)[None, :, None, None],
                }
                prepared.append((name, model, stats, dev, tensors))

            self._prepared_members = prepared
            self._stability_ckpt = ens.stability_ckpt
            self._device_label = dev_str
            self._build_single_input = _build_single_input
            self._extract_stability_features = extract_stability_features
            self._predict_stability = predict_stability
            self._derive_analytical = _derive_analytical
            self._SurrogateBatch = SurrogateBatch
            self._loaded = True
            self._load_error = None

    def predict(
        self,
        params: Mapping[str, Any],
        *,
        return_fields: bool = True,
        field_stride: int = 3,
    ) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        self._ensure_loaded()
        norm_params = _normalize_27d_params(params)

        gi, pm, gp = self._build_single_input(norm_params)
        gi_np = gi[None].astype(np.float32, copy=False)
        pm_np = pm[None].astype(np.float32, copy=False)
        gp_np = gp[None].astype(np.float32, copy=False)

        def _run_subset(subset: list[tuple[str, Any, Any, Any, dict[str, Any]]]) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]:
            results = []
            with torch.no_grad():
                for _name, model, stats, dev, tens in subset:
                    gi_t = torch.from_numpy(gi_np).to(dev)
                    pm_t = torch.from_numpy(pm_np).to(dev)
                    gp_t = torch.from_numpy(gp_np).to(dev)
                    b = self._SurrogateBatch(
                        global_params=(gp_t - tens["p_m"]) / tens["p_s"],
                        grid_inputs=(gi_t - tens["in_m"]) / tens["in_s"],
                        plasma_mask=pm_t,
                        fidelity_id="tier0_2d",
                    )
                    out = model(b, mode="full_field")
                    op = (out.objective_mean.float() * tens["o_s"] + tens["o_m"]).clone()
                    for li in stats.log_obj_indices:
                        op[:, li] = torch.expm1(op[:, li].clamp(-5.0, 12.0)).clamp_min(0.0)
                    for li in stats.log10_eps_obj_indices:
                        eps = float(stats.log10_eps)
                        op[:, li] = (torch.pow(10.0, op[:, li].clamp(-5.0, 5.0)) - eps).clamp_min(0.0)
                    f_np = op.cpu().numpy()[0]

                    fm = out.field_mean.float()
                    if fm.ndim == 3:
                        B, _, H, W = gi_t.shape
                        fm = fm.reshape(B, H, W, 6).permute(0, 3, 1, 2)
                    fm = fm * tens["t_s"] + tens["t_m"]
                    va_val = max(float(gp_np[0, 0]), 1.0)
                    phi_raw = fm[0, 0] * va_val if stats.phi_scale_by_va else fm[0, 0]
                    phi_frac = phi_raw / va_val
                    p85_frac = float(torch.quantile(phi_frac[:, 68:116].reshape(-1), 0.85).cpu().item())
                    phi_2d = phi_raw.cpu().numpy()
                    log_ne_2d = fm[0, 1].cpu().numpy()
                    results.append((f_np, p85_frac, phi_2d, log_ne_2d))
            return results

        # Overlap CPU U-FNO and MPS Transolver passes when running hybrid MPS+CPU
        cpu_members = [m for m in self._prepared_members if m[3].type == "cpu"]
        accel_members = [m for m in self._prepared_members if m[3].type != "cpu"]
        if cpu_members and accel_members:
            fut_cpu = self._pool.submit(_run_subset, cpu_members)
            accel_out = _run_subset(accel_members)
            cpu_out = fut_cpu.result()
            member_outputs = cpu_out + accel_out
        else:
            member_outputs = _run_subset(self._prepared_members)

        all_fund = np.stack([m[0] for m in member_outputs], axis=0)[:, None, :]  # (M, 1, 4)
        all_der = np.stack([self._derive_analytical(all_fund[k], gp_np) for k in range(len(member_outputs))], axis=0)
        all_p85 = np.array([m[1] for m in member_outputs], dtype=np.float64)

        ens_f = all_fund.mean(axis=0).copy()
        for li in (0, 1):
            ens_f[:, li] = np.expm1(np.mean(np.log1p(np.maximum(all_fund[:, :, li], 0.0)), axis=0))
        ens_f[:, 3] = np.maximum(
            10.0 ** np.mean(np.log10(np.maximum(all_fund[:, :, 3], 0.0) + 1e-4), axis=0) - 1e-4,
            0.0,
        )
        ens_d = self._derive_analytical(ens_f, gp_np)[0]
        ens_std = all_der.std(axis=0)[0]

        p_stable: float | None = None
        if self._stability_ckpt is not None:
            feats = self._extract_stability_features(norm_params)[None, :]
            p_arr, _ = self._predict_stability(self._stability_ckpt, feats)
            if np.isfinite(p_arr[0]):
                p_stable = round(float(p_arr[0]), 4)

        va_v = float(norm_params["v_anode_v"])
        phi_p85_frac = float(np.mean(all_p85))
        predictions: dict[str, Any] = {
            "thrust_mn": round(float(ens_d[0]), 4),
            "anode_isp_s": round(float(ens_d[1]), 2),
            "theta_90_deg": round(float(ens_d[2]), 3),
            "wall_erosion_mm_khr": round(float(ens_d[3]), 5),
            "anode_efficiency_pct": round(float(ens_d[4]), 3),
            "wall_lifetime_uncapped_khr": round(float(ens_d[5]), 3),
            "wall_lifetime_cap100_khr": round(min(100.0, float(ens_d[5])), 3),
            "anode_current_a": round(float(ens_d[6]), 4),
            "phi_p85_frac_va": round(phi_p85_frac, 4),
            "phi_p85_v": round(phi_p85_frac * va_v, 2),
            "p_stable": p_stable,
        }
        uncertainty: dict[str, float] = {
            "thrust_std_mn": round(float(ens_std[0]), 3),
            "anode_isp_std_s": round(float(ens_std[1]), 2),
            "theta_90_std_deg": round(float(ens_std[2]), 3),
            "wall_erosion_std_mm_khr": round(float(ens_std[3]), 5),
            "eta_std_pct": round(float(ens_std[4]), 2),
            "anode_current_std_a": round(float(ens_std[6]), 4),
            "phi_p85_frac_va_max": round(float(np.max(all_p85)), 4),
        }

        fields_payload: dict[str, Any] | None = None
        if return_fields:
            stride = max(1, min(int(field_stride), 8))
            mask2d = pm[0] > 0.5
            phi_mean = np.mean(np.stack([m[2] for m in member_outputs], axis=0), axis=0) * mask2d
            log_ne_mean = np.mean(np.stack([m[3] for m in member_outputs], axis=0), axis=0) * mask2d
            phi_vals = phi_mean[mask2d] if np.any(mask2d) else phi_mean.ravel()
            ne_vals = log_ne_mean[mask2d] if np.any(mask2d) else log_ne_mean.ravel()
            phi_ds = _downsample_2d(phi_mean, stride=stride, ndigits=2)
            ne_ds = _downsample_2d(log_ne_mean, stride=stride, ndigits=3)
            mask_ds = (mask2d[::stride, ::stride]).astype(int).tolist()
            fields_payload = {
                "nr": len(phi_ds),
                "nz": len(phi_ds[0]) if phi_ds else 0,
                "stride": stride,
                "phi_v": phi_ds,
                "log10_ne": ne_ds,
                "plasma_mask": mask_ds,
                "phi_min_v": round(float(np.min(phi_vals)), 2),
                "phi_max_v": round(float(np.max(phi_vals)), 2),
                "log10_ne_min": round(float(np.min(ne_vals)), 3),
                "log10_ne_max": round(float(np.max(ne_vals)), 3),
            }

        dc = _load_diagnostics_module()
        pre_pic_diag = dc.diagnose_pre_pic_design(norm_params, predictions)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "model": "stage4a_v3_5model_ensemble",
            "bundle": self.bundle,
            "device": self._device_label,
            "n_members": len(self._prepared_members),
            "latency_ms": latency_ms,
            "params": norm_params,
            "predictions": predictions,
            "uncertainty": uncertainty,
            "diagnostics": pre_pic_diag,
            "fields": fields_payload,
        }


# --------------------------------------------------------------------------- Live PIC Simulation Runner


class _SimJob:
    """Lock-free ring-buffer telemetry holder for one live background PIC simulation."""

    def __init__(
        self,
        job_id: str,
        preset: str,
        device: str,
        total_steps: int,
        diag_interval: int,
        quick: bool,
        params: Mapping[str, Any] | None = None,
        ring_capacity: int = 256,
        dt_ps: float | None = None,
    ) -> None:
        self.dt_ps = dt_ps
        self.phase = "Initializing solver"
        self.remote_id = ""
        self.plan: dict[str, Any] = {}
        self.job_id = job_id
        self.preset = preset
        self.device = device
        self.total_steps = total_steps
        self.diag_interval = diag_interval
        self.quick = quick
        self.params = dict(params) if params else {}
        self.created_at = time.time()

        self.status: str = "running"
        self.error: str | None = None
        self.stop_event = threading.Event()
        self._cond = threading.Condition()
        self._ring: collections.deque[tuple[int, dict[str, Any]]] = collections.deque(maxlen=ring_capacity)
        self._seq = 0
        self._done = False
        self.on_finish = None
        self.validation_error = None
        self._thread: threading.Thread | None = None

    def publish_frame(self, frame: dict[str, Any]) -> None:
        """Non-blocking O(1) ring append from the PIC worker thread."""
        with self._cond:
            self._seq += 1
            self._ring.append((self._seq, frame))
            self._cond.notify_all()

    def mark_finished(self, status: str, error: str | None = None) -> None:
        if self.on_finish:
            try:
                self.on_finish(self, status)
            except Exception as exc:
                self.validation_error = f"Validation could not be saved: {exc}"
        with self._cond:
            self.status = status
            self.error = error
            self._done = True
            self._cond.notify_all()

    def wait_next_frames(self, after_seq: int, timeout_s: float = 15.0) -> tuple[list[tuple[int, dict[str, Any]]], bool]:
        with self._cond:
            if not any(s > after_seq for s, _ in self._ring) and not self._done:
                self._cond.wait(timeout=timeout_s)
            frames = [(s, f) for s, f in self._ring if s > after_seq]
            return frames, self._done


def _build_cft_hempt_studio_sim(
    params: Mapping[str, Any],
    *,
    quick: bool,
    use_cuda: bool,
    repo_root: Path,
    dt_ps: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a real 27D CFT/HEMPT PIC2DSimulation directly from Studio's active thruster geometry."""
    mdo_dir = repo_root / "MDO"
    if str(mdo_dir) not in sys.path:
        sys.path.insert(0, str(mdo_dir))

    from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig
    from cft_revival.pic2d.cut_cell import CutCellConfig, analytic_channel_volume_m3
    from cft_revival.pic2d.ecdi_closure import LocalECDIConfig
    from cft_revival.pic2d.fields import MagneticFieldMap
    from cft_revival.pic2d.models import (
        BoundaryPotentials,
        ChannelGeometry,
        DielectricWallConfig,
        FieldSchemeConfig,
        Grid2D,
        PoissonConfig2D,
        StabilityLimits,
    )
    from cft_revival.pic2d.neutrals_spatial import SpatialNeutralConfig, knudsen_profile_per_m3
    from cft_revival.pic2d.particle_resampling import ResamplingConfig
    from cft_revival.pic2d.see import SEEConfig
    from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig
    from cft_revival.pic2d.simulation import (
        CathodeConfig,
        MCCConfig,
        PIC2DConfig,
        PIC2DSimulation,
        SeedPlasmaConfig,
    )
    from cft_revival.pic2d.sputtering import SputterConfig
    from cft_revival.pic2d.xe2_physics import Xe2PlusConfig
    from problems.cft_hempt import (
        ATOMS_PER_S_PER_SCCM,
        ELECTRON_MASS_KG,
        ELEMENTARY_CHARGE_C,
        build_cft_hempt_magnetic_field,
        resolve_cft_hempt_layout,
    )

    norm = _normalize_27d_params(params)
    # Use conformal bevels whenever any free bevel offset is present (all 27D Studio designs)
    norm_with_flags: dict[str, Any] = dict(norm)
    norm_with_flags["conformal_magnets"] = True

    if quick and not use_cuda:
        # Exact 1/4 scale of the canonical 96 x (68+60) Clean v2 grid -> identical z_max_mm & r_max_mm
        nr_cells, nz_ch, nz_plume = 24, 17, 15
        target_pairs = 400
        ion_subcycle = 4
    else:
        # Exact 1/2 scale of the canonical 96 x (68+60) Clean v2 grid -> identical z_max_mm & r_max_mm
        nr_cells, nz_ch, nz_plume = 48, 34, 30
        target_pairs = 4000
        ion_subcycle = 8

    layout = resolve_cft_hempt_layout(
        norm_with_flags,
        radial_cells=nr_cells,
        channel_axial_cells=nz_ch,
        plume_axial_cells=nz_plume,
    )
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
    field_map = MagneticFieldMap(
        grid=grid,
        b_r_t=b_r,
        b_z_t=b_z,
        provenance={"source": "cft_hempt_27d_studio", "n_rings": len(layout.magnet_rings)},
    )

    feed_atoms_s = float(norm["mass_flow_sccm"]) * ATOMS_PER_S_PER_SCCM
    feed_a = feed_atoms_s * ELEMENTARY_CHARGE_C
    v_anode = float(norm["v_anode_v"])

    v_e_char = math.sqrt(2.0 * ELEMENTARY_CHARGE_C * (v_anode + 50.0) / ELECTRON_MASS_KG)
    dx_min = min(float(grid.dr_m), float(grid.dz_m))
    dt_s = dt_ps * 1e-12 if dt_ps is not None else min(1.0e-11, max(5.0e-12, 0.25 * dx_min / v_e_char))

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
    seed_n0 = 2.0e16
    macro_weight = max((seed_n0 * vol_ch) / float(target_pairs), 1.0e5)

    knudsen_prof = knudsen_profile_per_m3(geom, grid.z_m, feed_atoms_s, 550.0)
    knudsen_peak = float(np.max(knudsen_prof))
    knudsen_mean = float(np.mean(knudsen_prof[: layout.channel_axial_cells + 1]))
    ng_ceil = max(1.5e20, 4.0 * knudsen_peak)

    col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True, energy_max_ev=5000.0)
    xs = col_set.load_electron_cross_sections()

    cath_init_a = max(0.25, min(0.80, 0.90 * feed_a))
    cathode_cfg = CathodeConfig(
        r_inner_m=layout.cathode_r_inner_m,
        r_outer_m=layout.cathode_r_outer_m,
        z_start_m=layout.cathode_z_start_m,
        z_end_m=layout.cathode_z_end_m,
        electron_temperature_ev=2.0,
        current_a=cath_init_a,
        current_rule="continuity",
        max_current_a=max(15.0, 25.0 * feed_a),
        continuity_relaxation_intervals=2.0,
        inward_z=True,
        continuity_gain=1.05,
    )

    neutrals_spatial = None
    if not (quick and not use_cuda):
        n_atoms_init_est = max(knudsen_mean * vol_ch, feed_atoms_s * 1.0e-4)
        neutral_macro_weight = max(n_atoms_init_est / 12000.0, float(macro_weight) * 100.0)
        neutrals_spatial = SpatialNeutralConfig(
            feed_atoms_per_s=feed_atoms_s,
            macro_weight=float(neutral_macro_weight),
            substep_steps=50,
            time_acceleration=20.0,
            wall_temperature_k=550.0,
            wall_recycling=True,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-2,
            neutral_neutral_collisions=True,
        )

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=v_anode, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=float(macro_weight),
        seed=42,
        max_electron_energy_ev=max(400.0, v_anode * 1.5),
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=seed_n0,
            electron_temperature_ev=6.0,
            ion_temperature_ev=0.1,
            region="channel",
        ),
        mcc=MCCConfig(
            neutral_density_per_m3=ng_ceil if neutrals_spatial is not None else max(knudsen_mean, 1.0e18),
            neutral_temperature_k=550.0,
            collision_set=col_set,
        ),
        cathode=cathode_cfg,
        anomalous=AnomalousCollisionConfig(alpha=0.05, model=ANOMALOUS_MODEL_ROTATION),
        see=SEEConfig(
            enabled=True,
            material=layout.wall_material,
            enforce_space_charge_limit=True,
            space_charge_limit_yield=0.25,
        ),
        neutrals_spatial=neutrals_spatial,
        xe2=Xe2PlusConfig(
            enabled=True,
            include_direct_double=True,
            include_stepwise_xe_plus=True,
            include_xe3=True,
        ),
        dielectric=DielectricWallConfig(
            enabled=True,
            relative_permittivity=layout.wall_eps_r,
            backing_potential_v=0.0,
            outer_radius_m=layout.diel_outer_radius_m,
        ),
        field_scheme=FieldSchemeConfig(
            gather="ec",
            semi_implicit_c=0.5,
            relax_explicit_stability_gates=True,
            exact_ecsim=False,
            shape_order=1,
            pusher_mode="boris",
        ),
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
        sputtering=SputterConfig(
            enabled=True,
            material=layout.wall_material,
            wall_thickness_m=layout.wall_thickness_m,
        ),
        cut_cell=CutCellConfig(enabled=True),
        use_cuda_dsmc=use_cuda,
        resampling=ResamplingConfig(
            target_ppc_min=6,
            target_ppc_max=96,
            min_weight=0.25,
            max_weight_ratio=8.0,
            velocity_bins_per_axis=2,
        ),
        resampling_interval_steps=2000,
        poisson=PoissonConfig2D(
            method="device-mg" if use_cuda else "direct",
            relative_tolerance=1.0e-5,
            mg_cycles=8,
            mg_pre_sweeps=2,
            mg_post_sweeps=2,
        ),
        limits=StabilityLimits(
            max_omega_pe_dt=20.0,
            max_omega_ce_dt=6.0,
            max_cell_debye_ratio=500.0,
            max_particle_courant=2.5,
            max_collision_probability=0.95,
        ),
        series_interval_steps=250 if neutrals_spatial else 5,
        runtime_stability_check_steps=1000,
        device_sync_steps=50 if neutrals_spatial else 5,
        ion_subcycle=ion_subcycle,
        moment_sample_interval=5,
    )

    backend = "warp-cuda" if use_cuda else "cpu"
    device_str = "cuda:0" if use_cuda else "cpu"
    sim = PIC2DSimulation(
        cfg,
        field_map,
        cross_sections=xs,
        backend=backend,
        device=device_str,
        step_graph=use_cuda,
    )

    z_max_m = float(layout.z_exit_m + layout.plume_length_m)
    meta = {
        "layout": layout, "psi": psi, "params": norm, "field_map": field_map,
        "solver_model": "cft_hempt_27d",
        "backend": backend,
        "z_exit_m": float(layout.z_exit_m),
        "plume_length_m": float(layout.plume_length_m),
        "channel_axial_cells": int(layout.channel_axial_cells),
        "domain": {
            "solver_model": "cft_hempt_27d",
            "r_max_mm": round(float(layout.plume_radius_m) * 1.0e3, 3),
            "z_max_mm": round(z_max_m * 1.0e3, 3),
            "z_exit_mm": round(float(layout.z_exit_m) * 1.0e3, 3),
            "dr_mm": round(float(grid.dr_m) * 1.0e3, 4),
            "dz_mm": round(float(grid.dz_m) * 1.0e3, 4),
            "nr_grid": int(grid.radial_cells + 1),
            "nz_grid": int(grid.axial_cells + 1),
            "wall_material": layout.wall_material,
            "v_anode_v": round(v_anode, 2),
        },
    }
    return sim, meta


def _run_pic_job_worker(job: _SimJob) -> None:
    """Execute a real GraPHIC PIC simulation in chunks, publishing live frames every diag_interval."""
    t_wall0 = time.perf_counter()
    try:
        if not _ensure_pic2d_cpu_importable():
            raise RuntimeError("GraPHIC pic2d solver modules could not be imported.")

        from cft_revival.pic2d import kernels
        from cft_revival.pic2d.models import FieldSchemeConfig, electron_species
        from cft_revival.pic2d.simulation import PIC2DSimulation

        warp_available = False
        cuda_available = False
        try:
            import warp as wp  # type: ignore[import-not-found]

            wp.init()
            warp_available = True
            cuda_available = bool(wp.is_cuda_available())
        except Exception:
            warp_available = False
            cuda_available = False

        use_cuda = job.device == "cuda"
        if use_cuda and not cuda_available:
            raise RuntimeError("CUDA requested but NVIDIA Warp cannot see a CUDA device")
        if job.preset.lower() != "spt100":
            merged_params = dict(_BUNDLED_CHAMPIONS.get(job.preset, {}).get("params", {}))
            merged_params.update(job.params)
            sim, meta = _build_cft_hempt_studio_sim(
                merged_params, quick=job.quick, use_cuda=use_cuda,
                repo_root=_REPO_ROOT, dt_ps=job.dt_ps,
            )
        else:
            from cft_revival.pic2d.annular_hall import (
                SPT100Spec,
                build_spt100_pic_config,
                load_spt100_cross_sections,
            )

            spec = SPT100Spec()
            if "v_anode_v" in job.params:
                va_override = float(job.params["v_anode_v"])
                if 50.0 <= va_override <= 1200.0:
                    if hasattr(spec, "discharge_voltage_v"):
                        spec = dataclasses.replace(spec, discharge_voltage_v=va_override)
                    elif hasattr(spec, "anode_potential_v"):
                        spec = dataclasses.replace(spec, anode_potential_v=va_override)

            target_pairs = 300 if job.quick else 4000
            cfg, field_map, _ = build_spt100_pic_config(
                spec,
                grid_scale=1.0,
                dt_s=(job.dt_ps or 10.0) * 1e-12,
                target_pairs=target_pairs,
                seed=42,
            )
            if not warp_available:
                cfg = dataclasses.replace(
                    cfg,
                    field_scheme=FieldSchemeConfig(
                        gather="ec",
                        semi_implicit_c=0.5,
                        relax_explicit_stability_gates=True,
                        exact_ecsim=False,
                    ),
                )

            backend = "warp-cuda" if use_cuda else "cpu"
            device_str = "cuda:0" if use_cuda else "cpu"
            sim = PIC2DSimulation(
                cfg,
                field_map,
                cross_sections=load_spt100_cross_sections(),
                backend=backend,
                device=device_str,
                step_graph=use_cuda,
            )
            grid0 = cfg.grid
            z_exit_m = float(getattr(grid0.geometry, "z_max_m", 0.025))
            plume_len_m = float(getattr(grid0.geometry, "plume_length_m", 0.025))
            meta = {
                "solver_model": "spt100",
                "backend": backend,
                "z_exit_m": z_exit_m,
                "plume_length_m": plume_len_m,
                "channel_axial_cells": max(1, grid0.axial_cells // 2),
                "domain": {
                    "solver_model": "spt100",
                    "r_max_mm": round(float(grid0.radial_cells) * float(grid0.dr_m) * 1.0e3, 3),
                    "z_max_mm": round(float(grid0.axial_cells) * float(grid0.dz_m) * 1.0e3, 3),
                    "z_exit_mm": round(z_exit_m * 1.0e3, 3),
                    "dr_mm": round(float(grid0.dr_m) * 1.0e3, 4),
                    "dz_mm": round(float(grid0.dz_m) * 1.0e3, 4),
                    "nr_grid": int(grid0.radial_cells + 1),
                    "nz_grid": int(grid0.axial_cells + 1),
                },
            }

        cfg = sim.config
        backend = str(meta["backend"])
        solver_model = str(meta["solver_model"])
        domain_info = dict(meta["domain"])
        z_exit_m = float(meta["z_exit_m"])
        plume_length_m = float(meta["plume_length_m"])
        z_plume0 = max(1, int(meta["channel_axial_cells"]))
        slab_z0 = z_exit_m + 0.10 * plume_length_m
        slab_z1 = z_exit_m + 0.70 * plume_length_m
        slab_dz = max(slab_z1 - slab_z0, 1.0e-4)

        # Precompute cylindrical node volumes for real n_e(r,z) density deposition
        grid = cfg.grid
        dr = float(grid.dr_m)
        dz = float(grid.dz_m)
        r_nodes = np.linspace(0.0, float(grid.radial_cells) * dr, grid.radial_cells + 1, dtype=np.float64)
        node_vol = np.maximum(2.0 * math.pi * np.maximum(r_nodes, 0.5 * dr) * dr * dz, 1.0e-18)[:, None]
        elem_q = 1.602176634e-19
        xe_mass_kg = 2.1801714e-25
        mw = float(cfg.macro_weight)
        e_species = electron_species(mw)

        job.phase = "Advancing PIC"
        measurements = validation.Measurements(sim, meta, job.total_steps) if solver_model == "cft_hempt_27d" else None
        steps_done = 0
        samples = collections.deque([(0, time.perf_counter())], maxlen=9)
        while steps_done < job.total_steps and not job.stop_event.is_set():
            chunk = min(job.diag_interval, job.total_steps - steps_done)
            frame_end = steps_done + chunk
            if measurements:
                frame_end = min(frame_end, (steps_done // measurements.interval + 1) * measurements.interval)
            while steps_done < frame_end and not job.stop_event.is_set():
                batch = min(250 if use_cuda else 25, frame_end - steps_done)
                sim.advance(batch, record_final=steps_done + batch == job.total_steps,
                            accumulate_from_step=measurements.average_from if measurements else None)
                steps_done += batch
                # Only the last record is used by Studio and the solver's interval accounting.
                if len(sim.series) > 512:
                    del sim.series[:-1]
            if job.stop_event.is_set():
                break

            st = sim.export_state()
            phi_v = np.asarray(st.phi_v, dtype=np.float64)
            nr_p1, nz_p1 = phi_v.shape
            n_e = int(len(st.electrons.r_m))
            n_i = int(len(st.ions.r_m))
            n_p = n_e + n_i

            # Real bilinear electron density deposition on the (nr+1, nz+1) grid
            q_e = kernels.deposit_node_charge(
                sim.masks,
                e_species,
                st.electrons,
                fixed_point=False,
            )
            ne_grid = np.maximum(-q_e / (elem_q * node_vol), 1.0e10)
            log10_ne = np.log10(ne_grid)

            # Plume phi_p85 strictly downstream of the exit plane
            z_p0 = min(max(1, z_plume0), max(1, nz_p1 - 1))
            phi_p85 = float(np.quantile(phi_v[:, z_p0:], 0.85))
            phi_max = float(np.max(phi_v))
            phi_min = float(np.min(phi_v))

            t_mn = 0.0
            i_a = 0.0
            if sim.series:
                rec = sim.series[-1]
                mom = getattr(rec, "momentum", None) or {}
                cur = getattr(rec, "currents_a", None) or {}
                t_n = float(mom.get("thrust_total_n") or 0.0)
                if abs(t_n) < 1.0e-12:
                    t_n = abs(float(mom.get("field_impulse_rate_n") or 0.0))
                t_mn = t_n * 1.0e3
                i_a = float(cur.get("discharge_a", 0.0) or cur.get("anode_electron_a", 0.0))

            # Fallback to instantaneous exit-slab ion momentum flux before series diagnostics settle
            if abs(t_mn) < 1.0e-6 and st.ions.count > 0:
                ions_c = st.ions
                in_sl = (ions_c.z_m >= slab_z0) & (ions_c.z_m <= slab_z1) & (ions_c.vz_m_per_s > 0.0)
                if np.any(in_sl):
                    vz_s = ions_c.vz_m_per_s[in_sl]
                    ws = (
                        np.ones(ions_c.count, dtype=np.float64)[in_sl]
                        if ions_c.weight_mult is None
                        else np.asarray(ions_c.weight_mult, dtype=np.float64)[in_sl]
                    )
                    t_mn = float(xe_mass_kg * mw / slab_dz * np.sum(ws * vz_s * vz_s)) * 1.0e3

            stride = 2 if max(nr_p1, nz_p1) > 45 else 1
            phi_ds = _downsample_2d(phi_v, stride=stride, ndigits=2)
            ne_ds = _downsample_2d(log10_ne, stride=stride, ndigits=3)

            now = time.perf_counter()
            samples.append((steps_done, now))
            first_step, first_time = samples[0]
            rate = (steps_done - first_step) / max(now - first_time, 1e-9)
            frame = {
                "job_id": job.job_id,
                "dt_ps": float(cfg.dt_s) * 1e12,
                "steps_per_s": rate,
                "eta_s": (job.total_steps - steps_done) / rate,
                "actual_us": job.total_steps * float(cfg.dt_s) * 1e6,
                "preset": job.preset,
                "solver_model": solver_model,
                "backend": backend,
                "step": int(steps_done),
                "total_steps": int(job.total_steps),
                "progress": round(steps_done / max(job.total_steps, 1), 4),
                "t_us": float(st.time_s * 1.0e6),
                "T_mN": round(t_mn, 4),
                "I_a": round(i_a, 4),
                "phi_p85": round(phi_p85, 2),
                "phi_max": round(phi_max, 2),
                "phi_min": round(phi_min, 2),
                "N_p": int(n_p),
                "n_e": int(n_e),
                "n_i": int(n_i),
                "elapsed_s": round(time.perf_counter() - t_wall0, 3),
                "domain": domain_info,
                "fields": {
                    "nr": len(phi_ds),
                    "nz": len(phi_ds[0]) if phi_ds else 0,
                    "stride": stride,
                    "phi": phi_ds,
                    "log10_ne": ne_ds,
                },
            }
            if measurements:
                try:
                    if steps_done % measurements.interval == 0 or steps_done == job.total_steps:
                        measurements.sample(st)
                    frame["convergence"] = measurements.check()
                    if steps_done == job.total_steps:
                        frame["validation"] = measurements.finish(st, job.quick)
                        json.dumps(frame["validation"], allow_nan=False)
                except Exception as exc:
                    frame.pop("validation", None)
                    job.validation_error = f"Diagnostics unavailable: {exc}"
                    measurements = None
            if job.validation_error:
                frame["validation_error"] = job.validation_error
            job.publish_frame(frame)
            if use_cuda and first_step == 0:
                # The first advance may compile CUDA modules. Exclude it from later rates.
                samples.popleft()

        final_status = "stopped" if job.stop_event.is_set() else "completed"
        job.mark_finished(final_status)
    except Exception as exc:
        job.mark_finished("error", error=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- Studio Engine State


class StudioEngine:
    """Shared backend state for GraPHIC Studio endpoints."""

    def __init__(self, repo_root: Path | None = None, gpu_port: int | None = None, model_dir: Path | None = None) -> None:
        self.gpu_port = gpu_port
        self.rates: dict = {}
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
        self.surrogate = _SurrogateService(self.repo_root, model_dir)
        self.history = validation.History(validation.data_dir(self.repo_root))
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, _SimJob] = {}
        self._presets_cache: list[dict[str, Any]] | None = None

    def get_health(self) -> dict[str, Any]:
        torch_ok = False
        cuda_ok = False
        mps_ok = False
        warp_ok = False
        pic_cuda = False
        try:
            import torch

            torch_ok = True
            cuda_ok = bool(torch.cuda.is_available())
            mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        except Exception:
            pass
        try:
            import warp as wp  # type: ignore[import-not-found]

            wp.init()
            warp_ok = True
            pic_cuda = bool(wp.is_cuda_available())
            cuda_ok = cuda_ok or pic_cuda
        except Exception:
            pass

        with self._jobs_lock:
            active_jobs = sum(1 for j in self._jobs.values() if j.status == "running")

        return {
            "status": "ok",
            "engine_version": ENGINE_VERSION,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_available": cuda_ok,
            "pic_cuda": pic_cuda,
            "gpu_port": self.gpu_port,
            "vertex_configured": (self.repo_root / "MDO/gcp/campaign_launcher.py").is_file(),
            "mps_available": mps_ok,
            "warp_available": warp_ok,
            "torch_available": torch_ok,
            "compute_device": "cuda" if cuda_ok else ("mps" if mps_ok else "cpu"),
            "surrogate": self.surrogate.status(),
            "champions": list(CHAMPION_PRESET_IDS),
            "active_sim_jobs": active_jobs,
        }

    def get_presets(self) -> list[dict[str, Any]]:
        if self._presets_cache is not None:
            return self._presets_cache

        presets: list[dict[str, Any]] = []
        for cid in CHAMPION_PRESET_IDS:
            entry = _BUNDLED_CHAMPIONS[cid]
            disk_path = paths.output_root(self.repo_root) / Path(entry["disk_relpath"]).relative_to("out")
            params = dict(entry["params"])
            verified = dict(entry["verified_pic"])
            source = "bundled"
            if disk_path.is_file():
                try:
                    raw = json.loads(disk_path.read_text(encoding="utf-8"))
                    if isinstance(raw.get("params"), Mapping):
                        params = _normalize_27d_params(raw["params"])
                    obj = raw.get("objectives") or {}
                    con = raw.get("constraints") or {}
                    if obj:
                        verified = {
                            "thrust_mn": round(float(obj.get("thrust_mn", verified["thrust_mn"])), 4),
                            "anode_isp_s": round(float(obj.get("anode_isp_s", verified["anode_isp_s"])), 2),
                            "theta_90_deg": round(float(obj.get("theta_90_deg", verified["theta_90_deg"])), 2),
                            "anode_efficiency_pct": round(
                                float(con.get("anode_efficiency_pct", verified["anode_efficiency_pct"])), 2
                            ),
                            "wall_erosion_mm_khr": round(
                                float(obj.get("wall_erosion_mm_khr", verified["wall_erosion_mm_khr"])), 5
                            ),
                            "wall_lifetime_khr": round(
                                float(con.get("wall_lifetime_khr", verified["wall_lifetime_khr"])), 3
                            ),
                            "ceramic": "Al2O3" if float(params.get("wall_eps_r", 9.8)) >= 7.0 else "BN",
                        }
                    source = "disk"
                except Exception:
                    source = "bundled"
            presets.append(
                {
                    "design_id": cid,
                    "label": entry["label"],
                    "category": entry["category"],
                    "source": source,
                    "params": params,
                    "verified_pic": verified,
                }
            )
        self._presets_cache = presets
        return presets

    def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if "preset_id" in payload and "params" not in payload:
            pid = str(payload["preset_id"])
            preset = next((p for p in self.get_presets() if p["design_id"] == pid), None)
            if preset is None:
                raise KeyError(f"Unknown preset_id: {pid}")
            params = preset["params"]
        elif isinstance(payload.get("params"), Mapping):
            params = payload["params"]
        else:
            params = payload

        return_fields = bool(payload.get("return_fields", True))
        field_stride = int(payload.get("field_stride", 3))
        return self.surrogate.predict(params, return_fields=return_fields, field_stride=field_stride)

    def diagnose(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        dc = _load_diagnostics_module()
        if isinstance(payload.get("path"), str) and payload["path"].strip():
            raw_p = Path(payload["path"].strip())
            if raw_p.is_relative_to("out"):
                target = paths.output_root(self.repo_root) / raw_p.relative_to("out")
            else:
                base = Path.cwd() if paths.is_wheel(self.repo_root) else self.repo_root
                target = base / raw_p
            if not target.exists() and raw_p.exists():
                target = raw_p
            return dc.diagnose_run(target)
        if isinstance(payload.get("run"), Mapping):
            return dc.diagnose_run(payload["run"])
        return dc.diagnose_run(payload)

    def plan_sim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        plan = plan_run(payload, self.rates)
        if plan["device"] == "vertex":
            from .cloud import vertex_settings
            plan.update(vertex_settings(self.repo_root, plan["gpu"], payload.get("timeout_min", 60)))
        return plan

    def start_sim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        plan = self.plan_sim(payload)
        if plan["cpu_limit_exceeded"]:
            raise ValueError("Use a GPU for more than 10,000 steps or shorten the CPU run")
        device = plan["device"]
        if device == "tunnel" and not self.gpu_port:
            raise ValueError("Start local Studio with --gpu-port pointing at the SSH tunnel")
        params = payload.get("params", {})
        if not isinstance(params, Mapping):
            raise TypeError("params must be a JSON object")
        if plan["solver_model"] == "cft_hempt_27d":
            params = _normalize_27d_params({**_BUNDLED_CHAMPIONS.get(plan["preset"], {}).get("params", {}), **params})
            if not all(math.isfinite(v) for v in params.values()):
                raise ValueError("Design parameters must be finite")
        job_id = uuid.uuid4().hex[:12]
        job = _SimJob(job_id, plan["preset"], device, plan["steps"], plan["diag_interval"],
                      plan["quick"], params=params, dt_ps=plan["dt_ps"])
        job.plan = plan
        job._thread = threading.Thread(target=self._dispatch, args=(job,), name=f"pic-sim-{job_id}", daemon=True)
        with self._jobs_lock:
            if any(j.status == "running" and not j.stop_event.is_set() and j.device == device for j in self._jobs.values()):
                raise ValueError("A PIC run is already active on this target")
            finished = [k for k, j in self._jobs.items() if j.status != "running"]
            for k in finished[:-3]:
                del self._jobs[k]
            self._jobs[job_id] = job
        job._thread.start()
        return self.job_info(job)

    @staticmethod
    def job_info(job: _SimJob) -> dict[str, Any]:
        return {**job.plan, "job_id": job.job_id, "status": "running",
                "phase": job.phase, "remote_id": job.remote_id, "created_at": job.created_at,
                "stream_url": f"/api/sim/stream?job_id={job.job_id}"}

    def _dispatch(self, job: _SimJob) -> None:
        try:
            if job.plan["solver_model"] == "cft_hempt_27d":
                job.phase = "Capturing AI Twin"
                twin, warning = {}, None
                if self.surrogate.checkpoints_present():
                    try:
                        twin = self.surrogate.predict(job.params, field_stride=1)
                    except Exception as exc:
                        warning = f"Twin unavailable: {exc}"
                else:
                    warning = "Install the Twin with graphic models download and restart Studio."
                try:
                    self.history.freeze(job, twin, warning)
                    job.on_finish = self.history.finish
                except OSError as exc:
                    job.validation_error = f"Cannot save run: {exc}"
                if job.stop_event.is_set():
                    job.mark_finished("stopped")
                    return
            if job.device == "vertex":
                from .cloud import run_vertex
                run_vertex(job, self.repo_root)
            elif job.device == "tunnel":
                from .cloud import run_tunnel
                run_tunnel(job, self.gpu_port)
            else:
                _run_pic_job_worker(job)
            if job.status == "completed" and job._ring:
                # A single final frame can include a one-off kernel compilation.
                rates = [f["steps_per_s"] for _, f in job._ring]
                self.rates[rate_key(job.plan)] = statistics.median(rates[1:] or rates)
        except Exception as exc:
            job.mark_finished("error", f"{type(exc).__name__}: {exc}")

    def get_job(self, job_id: str) -> _SimJob | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def stop_sim(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        job.stop_event.set()
        return {"job_id": job_id, "status": "stopping" if job.status == "running" else job.status}

    def shutdown(self) -> None:
        with self._jobs_lock:
            jobs = list(self._jobs.values())
        for j in jobs:
            j.stop_event.set()
        for j in jobs:
            if j.device in ("vertex", "tunnel") and j._thread and j._thread.is_alive():
                j._thread.join(timeout=90)
        self.surrogate._pool.shutdown(wait=False)


# --------------------------------------------------------------------------- HTTP Request Handler


class StudioServer(ThreadingHTTPServer):
    """Multi-threaded stdlib HTTP server carrying a shared StudioEngine."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        engine: StudioEngine,
    ) -> None:
        self.engine = engine
        super().__init__(server_address, handler_class)

    def server_close(self) -> None:
        try:
            self.engine.shutdown()
        finally:
            super().server_close()


class _StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            # Closing or refreshing a tab can also drop an idle keep-alive connection.
            return

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console output clean unless verbose logging is explicitly requested
        return

    @property
    def engine(self) -> StudioEngine:
        return self.server.engine  # type: ignore[attr-defined]

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")

    def _send_json(self, status: int, data: Any) -> None:
        raw = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > 20 * 1024 * 1024:
            raise ValueError("Request body exceeds 20 MB limit")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._serve_root_html()
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, self.engine.get_health())
            return
        if path == "/api/presets":
            self._send_json(HTTPStatus.OK, {"presets": self.engine.get_presets()})
            return
        if path == "/api/validation":
            if self.headers.get("Origin") not in (None, "http://" + self.headers.get("Host", "")):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the same Studio origin"})
                return
            try:
                job_id = query.get("job_id", [""])[0]
                result = self.engine.history.read(job_id) if job_id else {"runs": self.engine.history.list()}
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, FileNotFoundError):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
            return
        if path == "/api/sim/active":
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the same Studio origin"})
                return
            with self.engine._jobs_lock:
                active = [{**self.engine.job_info(j), "params": j.params} for j in self.engine._jobs.values()
                          if j.status == "running"]
            self._send_json(HTTPStatus.OK, {"jobs": active})
            return
        if path == "/api/sim/stream":
            job_id = (query.get("job_id") or [""])[0].strip()
            if not job_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing required query parameter: job_id"})
                return
            self._serve_sse_stream(job_id)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
            return

        if path == "/api/predict":
            try:
                result = self.engine.predict(body)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Prediction failed: {exc}"})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if path == "/api/diagnose":
            try:
                report = self.engine.diagnose(body)
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Diagnosis failed: {exc}"})
                return
            self._send_json(HTTPStatus.OK, report)
            return

        if path == "/api/sim/plan":
            try:
                self._send_json(HTTPStatus.OK, self.engine.plan_sim(body))
            except (ValueError, RuntimeError, ImportError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        target = str(body.get("device")).lower()
        if path == "/api/sim/stop":
            existing = self.engine.get_job(str(body.get("job_id") or (query.get("job_id") or [""])[0]).strip())
            if existing:
                target = existing.device
        recovery = path in ("/api/validation/vertex", "/api/validation/recover")
        if recovery or (
            path in ("/api/sim/check", "/api/sim/start", "/api/sim/stop")
            and target in ("vertex", "tunnel")
        ):
            # Never let another website use local gcloud credentials or a forwarded port.
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if (self.client_address[0] != "127.0.0.1" or host.split(":")[0] not in ("127.0.0.1", "localhost")
                    or (origin and origin != "http://" + host) or self.headers.get("X-Studio-Cloud") != "1"):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Open Studio on localhost to use cloud GPUs"})
                return
            if recovery:
                try:
                    from .recovery import list_vertex_runs, recover_vertex
                    if path.endswith("/vertex"):
                        result = {"runs": list_vertex_runs(self.engine.repo_root)}
                    else:
                        report = recover_vertex(self.engine, str(body.get("job_id", "")))
                        result = {"job_id": report["job_id"]}
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/sim/check":
                try:
                    from .cloud import check_connection
                    result = check_connection(body, self.engine.repo_root, self.engine.gpu_port)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

        if path == "/api/sim/start":
            try:
                info = self.engine.start_sim(body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to start simulation: {exc}"})
                return
            self._send_json(HTTPStatus.OK, info)
            return

        if path == "/api/sim/stop":
            job_id = str(body.get("job_id") or (query.get("job_id") or [""])[0]).strip()
            if not job_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing required field: job_id"})
                return
            try:
                res = self.engine.stop_sim(job_id)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, res)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def _serve_root_html(self) -> None:
        ui_candidates = (
            _THIS_FILE.parent / "studio_ui.html",
            self.engine.repo_root / "modern" / "visualization" / "studio_ui.html",
        )
        html_bytes: bytes | None = None
        for cand in ui_candidates:
            if cand.is_file():
                html_bytes = cand.read_bytes()
                break
        if html_bytes is None:
            html_bytes = _PLACEHOLDER_HTML.replace("__VERSION__", ENGINE_VERSION).encode("utf-8")

        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def _serve_sse_stream(self, job_id: str) -> None:
        job = self.engine.get_job(job_id)
        if job is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown job_id: {job_id}"})
            return

        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        last_id = self.headers.get("Last-Event-ID", "")
        last_seq = int(last_id) if last_id.isdigit() and len(last_id) <= 12 else 0
        previous = None
        try:
            while True:
                phase = (job.phase, job.remote_id)
                if previous != phase:
                    data = json.dumps({"phase": phase[0], "remote_id": phase[1]})
                    self.wfile.write(f"event: phase\ndata: {data}\n\n".encode())
                    self.wfile.flush()
                    previous = phase
                frames, is_done = job.wait_next_frames(last_seq, timeout_s=2.0)
                if frames:
                    for seq, frame in frames:
                        msg = (
                            f"id: {seq}\n"
                            f"event: frame\n"
                            f"data: {json.dumps(frame, allow_nan=False)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                        last_seq = seq
                elif not is_done:
                    # SSE keep-alive comment
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()

                if is_done:
                    done_payload = {
                        "job_id": job.job_id,
                        "status": job.status,
                        "error": job.error,
                        "frames_emitted": last_seq,
                        "validation_error": job.validation_error,
                    }
                    evt = "error" if job.status == "error" else "done"
                    msg = (
                        f"event: {evt}\n"
                        f"data: {json.dumps(done_payload, allow_nan=False)}\n\n"
                    ).encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


# --------------------------------------------------------------------------- Public Server Factory


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    repo_root: Path | None = None,
    gpu_port: int | None = None,
    model_dir: Path | None = None,
) -> StudioServer:
    """Create a configured ``StudioServer`` bound to ``(host, port)`` (supports ``port=0``)."""
    engine = StudioEngine(repo_root=repo_root, gpu_port=gpu_port, model_dir=model_dir)
    return StudioServer((host, int(port)), _StudioRequestHandler, engine=engine)


def run_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    repo_root: Path | None = None,
    open_browser: bool = False,
    gpu_port: int | None = None,
    model_dir: Path | None = None,
) -> int:
    """Start the local GraPHIC Studio HTTP/SSE server and block until Ctrl+C."""
    server = create_studio_server(host=host, port=port, repo_root=repo_root, gpu_port=gpu_port, model_dir=model_dir)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"GraPHIC Studio v{ENGINE_VERSION} listening on {url}")
    print("  Studio API  /api/health  /api/presets  /api/predict  /api/diagnose  /api/validation")
    print("  PIC API     /api/sim/plan  /api/sim/check  /api/sim/start  /api/sim/active  /api/sim/stream  /api/sim/stop")
    print("  Press Ctrl+C to stop.")
    if open_browser:
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GraPHIC Studio...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_studio_server())
