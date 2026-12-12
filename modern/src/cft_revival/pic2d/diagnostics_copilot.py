"""Autonomous Physics Diagnostic Copilot for GraPHIC kinetic plasma simulations.

Provides deterministic, first-principles diagnostics across four core analyzers:
  1. Plume Grounding & Potential-Guard Analyzer (phi_p85/V_a, phi_max, phi_min, guard trips)
  2. Oscillation & Mode Classifier (FFT breathing modes 10-100 kHz, ballistic-TOF corr(I_a, T_exit),
     and 3D3V azimuthal spoke mode m* + alpha_eff vs. Clean v2 ECDI band [0.008, 0.16])
  3. Wall Erosion & Lifetime Attribution (uncapped L_wall, Al2O3 vs. BN ceramic classification,
     and physics-grounded geometric fix recommendations)
  4. Health Score, Verdict & Markdown Report Synthesis

Accepts real GraPHIC run JSON files, Clean v2 episode/3D3V NPZ files, run directories,
or in-memory Python dicts. Zero Warp or PyTorch dependencies at import time.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# Physical constants (exact match to MDO/problems/cft_hempt.py)
ELEMENTARY_CHARGE_C = 1.602176634e-19
XENON_MASS_KG = 2.1801714e-25
ATOMS_PER_S_PER_SCCM = 4.477962e17
G0_M_S2 = 9.80665

# Clean v2 verified physical thresholds
UNGROUNDED_PHI_P85_V = 160.0
UNGROUNDED_PHI_P85_FRAC_VA = 0.35
MARGINAL_PHI_P85_FRAC_VA = 0.25
GUARD_PHI_MAX_V = 1800.0
GUARD_PHI_MIN_CRITICAL_V = -600.0
GUARD_PHI_MIN_GUARD_V = -400.0
BREATHING_BAND_KHZ = (10.0, 100.0)
ECDI_ALPHA_BAND = (0.008, 0.16)
HALBACH_M3_INWARD_BAND_DEG = (-42.0, -25.0)

_GUARD_ERR_RE = re.compile(
    r"guard\s+tripped(?:\s+at\s+t\s*=\s*([0-9.eE+-]+)\s*us)?"
    r".*?phi\s*=\s*\[\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]\s*V"
    r"(?:.*?bounds\s*=\s*\[\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]\s*V)?",
    re.IGNORECASE,
)

_GLOBAL_PARAM_KEYS_17D = (
    "v_anode_v",
    "mass_flow_sccm",
    "r_anode_mm",
    "r_c1_mm",
    "r_c2_mm",
    "r_exit_mm",
    "l_stage1_mm",
    "l_stage2_mm",
    "l_stage3_mm",
    "wall_thickness_mm",
    "wall_eps_r",
    "b_rem_m1_t",
    "b_rem_m2_t",
    "b_rem_m3_t",
    "magnet_thick_mm",
    "exit_ring_shift_mm",
    "aux_magnet_ratio",
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _round_opt(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _extract_plume_phi_stats_from_npz(npz_path: Path) -> dict[str, Any]:
    """Extract plume phi_p85, field extrema, and optional 3D3V arrays from an NPZ file."""
    info: dict[str, Any] = {"npz_path": str(npz_path)}
    with np.load(npz_path, allow_pickle=False) as z:
        files = set(z.files)
        if "target_fields" in files:
            tf = np.asarray(z["target_fields"], dtype=np.float64)
            if tf.ndim == 3 and tf.shape[0] >= 1:
                phi = tf[0]
                nz = phi.shape[1]
                # Match Clean v2 canonical plume slice z_idx 68:116 on nz=129 (0.527..0.900)
                z0 = 68 if nz == 129 else max(1, int(round(0.527 * nz)))
                z1 = 116 if nz == 129 else max(z0 + 1, int(round(0.900 * nz)))
                plume_slice = phi[:, z0:z1]
                if "plasma_mask" in files:
                    pm = np.asarray(z["plasma_mask"], dtype=np.float64)
                    pm2d = pm[0] if pm.ndim == 3 else pm
                    pm_plume = pm2d[:, z0:z1] > 0.5
                    vals = plume_slice[pm_plume] if np.any(pm_plume) else plume_slice.ravel()
                    all_plasma = phi[pm2d > 0.5] if np.any(pm2d > 0.5) else phi.ravel()
                else:
                    vals = plume_slice.ravel()
                    all_plasma = phi.ravel()
                info["phi_p85_v"] = float(np.quantile(vals, 0.85))
                info["phi_p50_v"] = float(np.quantile(vals, 0.50))
                info["phi_max_field_v"] = float(np.max(all_plasma))
                info["phi_min_field_v"] = float(np.min(all_plasma))
        if "global_params" in files:
            gp = np.asarray(z["global_params"], dtype=np.float64).ravel()
            if gp.size >= len(_GLOBAL_PARAM_KEYS_17D):
                info["params_from_npz"] = {
                    k: float(gp[i]) for i, k in enumerate(_GLOBAL_PARAM_KEYS_17D)
                }
        if "target_objectives" in files:
            to = np.asarray(z["target_objectives"], dtype=np.float64).ravel()
            if to.size >= 6:
                info["objectives_from_npz"] = {
                    "thrust_mn": float(to[0]),
                    "anode_isp_s": float(to[1]),
                    "theta_90_deg": float(to[2]),
                    "wall_erosion_mm_khr": float(to[3]),
                    "anode_efficiency_pct": float(to[4]),
                    "wall_lifetime_khr": float(to[5]),
                }
        elif "fundamental_objectives" in files:
            fo = np.asarray(z["fundamental_objectives"], dtype=np.float64).ravel()
            if fo.size >= 4:
                info["objectives_from_npz"] = {
                    "thrust_mn": float(fo[0]),
                    "anode_current_a": float(fo[1]),
                    "theta_90_deg": float(fo[2]),
                    "wall_erosion_mm_khr": float(fo[3]),
                }

        # 3D3V azimuthal mode NPZ schema
        if "phi_cos" in files and "phi_sin" in files:
            pc = np.asarray(z["phi_cos"], dtype=np.float64)
            ps = np.asarray(z["phi_sin"], dtype=np.float64)
            mode_power = np.sum(pc ** 2 + ps ** 2, axis=tuple(range(1, pc.ndim)))
            info["mode_energies"] = [float(x) for x in mode_power]
            if mode_power.size > 1:
                non_ax = mode_power[1:]
                total_e = float(np.sum(mode_power))
                info["dominant_spoke_mode"] = int(np.argmax(non_ax) + 1)
                info["non_axisym_energy_frac"] = (
                    float(np.sum(non_ax) / total_e) if total_e > 0.0 else 0.0
                )
        if "alpha_eff_avg" in files:
            ae = np.asarray(z["alpha_eff_avg"], dtype=np.float64)
            finite = ae[np.isfinite(ae) & (ae > 0.0)]
            if finite.size > 0:
                info["late_alpha_eff_global"] = float(np.mean(finite))
        if "phi0_avg" in files:
            p0 = np.asarray(z["phi0_avg"], dtype=np.float64)
            info["phi_max_field_v"] = float(np.max(p0))
            info["phi_min_field_v"] = float(np.min(p0))
    return info


def _load_run_bundle(run_path_or_dict: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, str]:
    """Load primary run dict, optional NPZ field bundle, optional companion 3D3V dict, and source label."""
    if isinstance(run_path_or_dict, Mapping):
        return dict(run_path_or_dict), {}, None, "dict"

    p = Path(run_path_or_dict)
    if not p.exists():
        raise FileNotFoundError(f"GraPHIC run artifact not found: {p}")

    npz_info: dict[str, Any] = {}
    companion_3d3v: dict[str, Any] | None = None

    if p.is_dir():
        # Prefer primary 2D-rz result JSON over 3D3V JSON if both exist
        json_candidates = sorted(
            list(p.glob("*.json")) + list((p / "results").glob("*.json"))
        )
        primary_json: Path | None = None
        for cand in json_candidates:
            name = cand.name.lower()
            if name in ("plan.json", "manifest.json", "gcp_manifest.json", "v3_predictions.json"):
                continue
            if name.startswith("params_"):
                continue
            if "_3d3v" in name:
                if companion_3d3v is None:
                    companion_3d3v = json.loads(cand.read_text(encoding="utf-8"))
                continue
            if primary_json is None:
                primary_json = cand
        if primary_json is not None:
            data = json.loads(primary_json.read_text(encoding="utf-8"))
            source = str(primary_json)
            p_ref = primary_json
        elif companion_3d3v is not None:
            data = companion_3d3v
            companion_3d3v = None
            source = str(p)
            p_ref = p
        else:
            npz_candidates = sorted(
                list(p.glob("*.npz")) + list((p / "episodes").glob("*.npz"))
            )
            if not npz_candidates:
                raise FileNotFoundError(f"No GraPHIC result JSON or NPZ files found in directory: {p}")
            npz_info = _extract_plume_phi_stats_from_npz(npz_candidates[0])
            data = {
                "design_id": npz_candidates[0].stem,
                "status": "ok",
                "params": npz_info.get("params_from_npz", {}),
                "objectives": npz_info.get("objectives_from_npz", {}),
            }
            return data, npz_info, None, str(npz_candidates[0])
    elif p.suffix.lower() == ".npz":
        npz_info = _extract_plume_phi_stats_from_npz(p)
        data = {
            "design_id": p.stem.removeprefix("episode_"),
            "status": "ok",
            "params": npz_info.get("params_from_npz", {}),
            "objectives": npz_info.get("objectives_from_npz", {}),
        }
        return data, npz_info, None, str(p)
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        source = str(p)
        p_ref = p

    # Discover companion episode NPZ (e.g. ../episodes/episode_<id>.npz or sibling .npz)
    design_id = str(data.get("design_id") or p_ref.stem)
    ep_name = data.get("episode_file")
    search_npz: list[Path] = []
    if isinstance(ep_name, str) and ep_name:
        search_npz.extend(
            [
                p_ref.parent / ep_name,
                p_ref.parent.parent / "episodes" / ep_name,
                p_ref.parent / "episodes" / ep_name,
            ]
        )
    search_npz.extend(
        [
            p_ref.with_suffix(".npz"),
            p_ref.parent.parent / "episodes" / f"episode_{design_id}.npz",
        ]
    )
    for cand in search_npz:
        if cand.is_file():
            try:
                npz_info = _extract_plume_phi_stats_from_npz(cand)
            except Exception:
                npz_info = {}
            break

    # Discover companion 3D3V sign-off JSON if this isn't already a 3D3V report
    if companion_3d3v is None and "dominant_spoke_mode" not in data:
        cand_3d_list: list[Path] = [
            p_ref.parent / f"{design_id}_3d3v.json",
            p_ref.parent.parent / "signoff_3d3v" / "results" / f"{design_id}_3d3v.json",
            p_ref.parent.parent / f"{design_id}_3d3v.json",
        ]
        # Also search sibling Clean v2 3D3V campaign directories under out/
        for anc in p_ref.parents:
            if anc.name == "out":
                cand_3d_list.extend(
                    [
                        anc / "cft_hempt_cleanv2_s3_3d3v" / f"{design_id}_3d3v.json",
                        anc / "cft_hempt_cleanv2_s3_3d3v_modes" / f"{design_id}_3d3v.json",
                        anc / "cft_hempt_cleanv2_v3_prospective_32" / "signoff_3d3v" / "results" / f"{design_id}_3d3v.json",
                    ]
                )
                break
        for cand_3d in cand_3d_list:
            if cand_3d.is_file():
                try:
                    companion_3d3v = json.loads(cand_3d.read_text(encoding="utf-8"))
                except Exception:
                    companion_3d3v = None
                if companion_3d3v is not None:
                    break

    return data, npz_info, companion_3d3v, source


def _integrate_steady_metrics(
    trajectory: list[dict[str, Any]],
    params: Mapping[str, Any],
) -> dict[str, float]:
    """Causal ballistic-TOF steady trajectory integrator (mirrors MDO/problems/cft_hempt.py)."""
    if not trajectory:
        return {}
    t = np.array([float(pt.get("t_us", 0.0)) for pt in trajectory], dtype=np.float64)
    if t.size < 2 or float(t[-1] - t[0]) <= 0.0:
        return {}

    t_exit = np.array(
        [float(pt.get("thrust_exit_mn", pt.get("thrust_mn", 0.0))) for pt in trajectory],
        dtype=np.float64,
    )
    t_slab = np.array(
        [float(pt.get("thrust_slab_mn", pt.get("thrust_mn", 0.0))) for pt in trajectory],
        dtype=np.float64,
    )
    ia = np.array([float(pt.get("anode_current_a", 0.0)) for pt in trajectory], dtype=np.float64)
    th90 = np.array([float(pt.get("theta_90_deg", 0.0)) for pt in trajectory], dtype=np.float64)

    dt = np.maximum(np.diff(np.concatenate([[0.0], t])), 1.0e-9)
    t_starts = t - dt
    t_ends = t
    t_end = float(t[-1])

    tail_mask = t >= (t_end - 2.0 - 1.0e-6)
    if int(tail_mask.sum()) < 2:
        tail_mask[-min(4, len(t)) :] = True

    use_exit = float(np.mean(t_exit[tail_mask])) >= 1.0e-3
    t_series = t_exit if use_exit else t_slab
    t_tail_ref = float(np.mean(t_series[tail_mask]))

    if t_tail_ref > 1.0e-3:
        above = np.where(t_series >= 0.5 * t_tail_ref)[0]
        t_ign = float(t_starts[above[0]]) if above.size > 0 else max(0.0, t_end - 2.0)
    else:
        t_ign = max(0.0, t_end - 2.0)

    t0 = min(max(t_ign, t_end - 6.0), max(0.0, t_end - 2.0))

    def _win_avg(vals: np.ndarray, a: float, b: float) -> float:
        if b <= a + 1.0e-9:
            return float(vals[-1])
        ov = np.maximum(0.0, np.minimum(t_ends, b) - np.maximum(t_starts, a))
        wsum = float(ov.sum())
        return float(np.dot(vals, ov) / wsum) if wsum > 1.0e-9 else float(vals[-1])

    z_exit_m = (
        float(params.get("l_stage1_mm", 15.0))
        + float(params.get("l_stage2_mm", 15.0))
        + float(params.get("l_stage3_mm", 15.0))
    ) * 1.0e-3
    plume_length_m = z_exit_m * (36.0 / 44.0)
    v_anode = max(float(params.get("v_anode_v", 400.0)), 50.0)
    v_beam = math.sqrt(2.0 * ELEMENTARY_CHARGE_C * v_anode / XENON_MASS_KG)
    tau_plume_us = (plume_length_m / v_beam) * 1.0e6

    ia_b = max(0.5, t_end - tau_plume_us)
    ia_a = max(0.0, t0 - tau_plume_us)
    if ia_b <= ia_a + 0.5:
        ia_a = max(0.0, ia_b - max(2.0, t_end - t0))

    thrust_mn = _win_avg(t_series, t0, t_end)
    i_anode_a = max(_win_avg(ia, ia_a, ia_b), 0.05)
    theta_90_deg = _win_avg(th90, t0, t_end)
    mdot_sccm = float(params.get("mass_flow_sccm", 4.5))
    mdot_kg_s = max(mdot_sccm, 1e-4) * ATOMS_PER_S_PER_SCCM * XENON_MASS_KG
    thrust_n = thrust_mn * 1.0e-3
    anode_isp_s = thrust_n / max(mdot_kg_s * G0_M_S2, 1.0e-12)
    p_anode_w = max(v_anode * i_anode_a, 1.0)
    anode_eff_pct = 100.0 * (thrust_n * thrust_n) / max(2.0 * mdot_kg_s * p_anode_w, 1.0e-12)

    return {
        "steady_t0_us": t0,
        "steady_t_end_us": t_end,
        "steady_window_us": max(t_end - t0, 0.0),
        "t_ignition_us": t_ign,
        "tau_plume_us": tau_plume_us,
        "v_beam_kms": v_beam * 1.0e-3,
        "thrust_mn": thrust_mn,
        "anode_current_a": i_anode_a,
        "anode_isp_s": anode_isp_s,
        "anode_efficiency_pct": anode_eff_pct,
        "theta_90_deg": theta_90_deg,
    }


def _fft_series_analysis(t_us: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute dominant oscillation frequency (kHz) and modulation depth via windowed rFFT."""
    mask = np.isfinite(t_us) & np.isfinite(y)
    t_us = t_us[mask]
    y = y[mask]
    if t_us.size < 6 or float(t_us[-1] - t_us[0]) <= 0.0:
        return {
            "n_samples": int(t_us.size),
            "dominant_freq_khz": None,
            "nyquist_khz": None,
            "modulation_cv": None,
            "peak_to_peak_rel": None,
            "in_breathing_band": False,
        }

    diffs = np.diff(t_us)
    pos_diffs = diffs[diffs > 1.0e-9]
    dt_us = float(np.median(pos_diffs)) if pos_diffs.size > 0 else float((t_us[-1] - t_us[0]) / max(t_us.size - 1, 1))
    n_u = max(int(round((t_us[-1] - t_us[0]) / dt_us)) + 1, t_us.size)
    n_u = min(n_u, 4096)
    t_u = np.linspace(float(t_us[0]), float(t_us[-1]), n_u, dtype=np.float64)
    dt_eff = float(t_u[1] - t_u[0])
    y_u = np.interp(t_u, t_us, y)

    mean_y = float(np.mean(y_u))
    std_y = float(np.std(y_u))
    ptp_y = float(np.max(y_u) - np.min(y_u))
    denom = max(abs(mean_y), 1.0e-9)
    mod_cv = std_y / denom
    ptp_rel = ptp_y / denom

    y_detrend = y_u - mean_y
    win = np.hanning(n_u)
    n_fft = max(4 * n_u, 256)
    spec = np.abs(np.fft.rfft(y_detrend * win, n=n_fft)) ** 2
    # Frequencies in kHz when dt is in microseconds (1 / us = 1 MHz = 1000 kHz)
    freqs_khz = np.fft.rfftfreq(n_fft, d=dt_eff) * 1000.0
    nyquist_khz = float(freqs_khz[-1]) if freqs_khz.size > 0 else None

    if spec.size <= 1 or float(np.max(spec[1:])) <= 1.0e-30:
        return {
            "n_samples": int(t_us.size),
            "dominant_freq_khz": 0.0,
            "nyquist_khz": _round_opt(nyquist_khz, 2),
            "modulation_cv": _round_opt(mod_cv, 4),
            "peak_to_peak_rel": _round_opt(ptp_rel, 4),
            "spectral_purity": 0.0,
            "in_breathing_band": False,
        }

    ac_spec = spec[1:]
    ac_freqs = freqs_khz[1:]
    idx = int(np.argmax(ac_spec))
    f_dom = float(ac_freqs[idx])
    purity = float(ac_spec[idx] / max(float(np.sum(ac_spec)), 1.0e-30))

    # Also check peak energy specifically inside the 10-100 kHz breathing band
    band_mask = (ac_freqs >= BREATHING_BAND_KHZ[0]) & (ac_freqs <= BREATHING_BAND_KHZ[1])
    band_power_frac = float(np.sum(ac_spec[band_mask]) / max(float(np.sum(ac_spec)), 1.0e-30)) if np.any(band_mask) else 0.0
    band_peak_khz = float(ac_freqs[band_mask][int(np.argmax(ac_spec[band_mask]))]) if np.any(band_mask) else None

    in_band = bool(
        (BREATHING_BAND_KHZ[0] <= f_dom <= BREATHING_BAND_KHZ[1] or band_power_frac >= 0.45)
        and mod_cv >= 0.12
    )
    return {
        "n_samples": int(t_us.size),
        "dominant_freq_khz": _round_opt(f_dom, 2),
        "breathing_band_peak_khz": _round_opt(band_peak_khz, 2),
        "breathing_band_power_frac": _round_opt(band_power_frac, 4),
        "nyquist_khz": _round_opt(nyquist_khz, 2),
        "modulation_cv": _round_opt(mod_cv, 4),
        "peak_to_peak_rel": _round_opt(ptp_rel, 4),
        "spectral_purity": _round_opt(purity, 4),
        "in_breathing_band": in_band,
    }


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if a.size < 4:
        return None
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1.0e-12 or sb < 1.0e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _classify_spoke_mode(m_star: int) -> tuple[str, str]:
    if m_star == 1:
        return (
            "core_azimuthal_spoke",
            "m* = 1 core azimuthal rotating spoke (diocotron / bulk E×B plasma column oscillation)",
        )
    if m_star == 2:
        return (
            "quadrupole_azimuthal_mode",
            "m* = 2 quadrupole azimuthal drift mode",
        )
    if m_star == 3:
        return (
            "exit_rim_trefoil_spoke",
            "m* = 3 exit-rim trefoil spoke (characteristic cusp-lip shear mode on stepped-ring magnets)",
        )
    if m_star >= 4:
        return (
            "high_m_ecdi_drift_cascade",
            f"m* = {m_star} short-wavelength azimuthal drift / ECDI cascade",
        )
    return ("axisymmetric_m0", "m* = 0 axisymmetric equilibrium (no dominant azimuthal spoke)")


def _analyze_grounding_and_guard(
    data: Mapping[str, Any],
    npz_info: Mapping[str, Any],
    params: Mapping[str, Any],
    trajectory: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], list[str]]:
    flags: list[dict[str, Any]] = []
    causes: list[str] = []
    actions: list[str] = []

    v_anode = _safe_float(params.get("v_anode_v") or data.get("v_anode_v"))
    err_str = str(data.get("error") or "")
    status = str(data.get("status") or "ok").lower()

    guard_tripped = False
    guard_trip_t_us: float | None = None
    guard_bounds: list[float] | None = None
    phi_min_v: float | None = None
    phi_max_v: float | None = None

    m = _GUARD_ERR_RE.search(err_str)
    if m:
        guard_tripped = True
        guard_trip_t_us = _safe_float(m.group(1))
        phi_min_v = _safe_float(m.group(2))
        phi_max_v = _safe_float(m.group(3))
        b_lo = _safe_float(m.group(4))
        b_hi = _safe_float(m.group(5))
        if b_lo is not None and b_hi is not None:
            guard_bounds = [b_lo, b_hi]
    elif "guard" in err_str.lower() and "potential" in err_str.lower():
        guard_tripped = True

    # Pull phi_min / phi_max from trajectory, diagnostics, summary, or NPZ
    diag = data.get("diagnostics") if isinstance(data.get("diagnostics"), Mapping) else {}
    summary = data.get("summary") if isinstance(data.get("summary"), Mapping) else {}

    traj_phi_max = [_safe_float(pt.get("phi_max_v")) for pt in trajectory]
    traj_phi_max = [x for x in traj_phi_max if x is not None]
    traj_phi_min = [_safe_float(pt.get("phi_min_v")) for pt in trajectory]
    traj_phi_min = [x for x in traj_phi_min if x is not None]

    if traj_phi_max:
        t_max = max(traj_phi_max)
        phi_max_v = max(phi_max_v, t_max) if phi_max_v is not None else t_max
    if traj_phi_min:
        t_min = min(traj_phi_min)
        phi_min_v = min(phi_min_v, t_min) if phi_min_v is not None else t_min

    for src in (diag, summary, data):
        if phi_max_v is None:
            phi_max_v = _safe_float(src.get("phi_max_v") or src.get("phi_max"))
        if phi_min_v is None:
            phi_min_v = _safe_float(src.get("phi_min_v") or src.get("phi_min"))

    if phi_max_v is None:
        phi_max_v = _safe_float(npz_info.get("phi_max_field_v"))
    if phi_min_v is None:
        phi_min_v = _safe_float(npz_info.get("phi_min_field_v"))

    # Plume phi_p85
    phi_p85_v = _safe_float(npz_info.get("phi_p85_v"))
    if phi_p85_v is None:
        for src in (diag, summary, data):
            phi_p85_v = _safe_float(src.get("phi_p85_v") or src.get("phi_p85"))
            if phi_p85_v is not None:
                break
    if phi_p85_v is None and trajectory:
        traj_p85 = [_safe_float(pt.get("phi_p85_v") or pt.get("phi_p85")) for pt in trajectory]
        traj_p85 = [x for x in traj_p85 if x is not None]
        if traj_p85:
            tail_n = max(1, len(traj_p85) // 4)
            phi_p85_v = float(np.mean(traj_p85[-tail_n:]))

    phi_p85_frac_va: float | None = None
    if phi_p85_v is not None and v_anode is not None and v_anode > 1.0:
        phi_p85_frac_va = phi_p85_v / v_anode
    elif _safe_float(data.get("phi_p85_frac_va")) is not None:
        phi_p85_frac_va = _safe_float(data.get("phi_p85_frac_va"))
        if phi_p85_v is None and phi_p85_frac_va is not None and v_anode is not None:
            phi_p85_v = phi_p85_frac_va * v_anode

    # Evaluate guard excursion flags
    high_excursion = phi_max_v is not None and phi_max_v >= GUARD_PHI_MAX_V
    low_excursion = phi_min_v is not None and (
        phi_min_v <= GUARD_PHI_MIN_CRITICAL_V
        or (guard_tripped and phi_min_v <= GUARD_PHI_MIN_GUARD_V)
    )
    if high_excursion or low_excursion or guard_tripped:
        excursion_parts = []
        if low_excursion and phi_min_v is not None:
            excursion_parts.append(f"phi_min = {phi_min_v:.1f} V (<= {GUARD_PHI_MIN_CRITICAL_V:.0f} V / guard floor)")
        if high_excursion and phi_max_v is not None:
            excursion_parts.append(f"phi_max = {phi_max_v:.1f} V (>= {GUARD_PHI_MAX_V:.0f} V)")
        if not excursion_parts:
            excursion_parts.append(err_str or "Potential stability guard tripped")
        t_note = f" at t = {guard_trip_t_us:.3f} us" if guard_trip_t_us is not None else ""
        flags.append(
            {
                "code": "POTENTIAL_GUARD_EXCURSION",
                "severity": "critical",
                "analyzer": "grounding_guard",
                "title": "Electrostatic Potential-Guard Excursion",
                "detail": f"Stability guard triggered{t_note}: {'; '.join(excursion_parts)}.",
            }
        )
        if low_excursion:
            va_note = f" at low V_a = {v_anode:.0f} V" if (v_anode is not None and v_anode <= 350.0) else ""
            causes.append(
                f"Negative potential-well collapse (phi_min = {phi_min_v:.1f} V{va_note}): over-confined exit magnetic cusp "
                "traps neutralizing cathode electrons outside the separatrix, building a deep virtual-cathode negative space-charge "
                "well that trips the potential stability guard."
            )
            if v_anode is not None and v_anode < 380.0:
                actions.append(
                    f"Operate at V_a >= 400 V (current {v_anode:.0f} V) or reduce exit-cusp B_rem_m3 / throat neutral density "
                    "to prevent virtual-cathode electron trapping; pre-screen with the calibrated v3 P(stable) guard before H100 PIC."
                )
            else:
                actions.append(
                    "Pre-screen candidate with the calibrated v3 P(stable) classifier (require P(stable) >= 0.70) and relax "
                    "exit-cusp magnetic mirror strength (B_rem_m3 or exit_ring_shift_mm) before dispatching H100 PIC."
                )
        if high_excursion:
            causes.append(
                f"Positive potential runaway (phi_max = {phi_max_v:.1f} V >= {GUARD_PHI_MAX_V:.0f} V): rapid ionization avalanche "
                "in a high neutral-flux throat produces positive ion space-charge buildup faster than cross-field electron drainage."
            )
            actions.append(
                "Lower throat neutral flux density (reduce mass_flow_sccm or widen r_c1_mm / r_anode_mm) and verify P(stable) >= 0.70 "
                "prior to full-duration PIC."
            )
    elif status == "error":
        flags.append(
            {
                "code": "SIMULATION_ERROR",
                "severity": "critical",
                "analyzer": "grounding_guard",
                "title": "Simulation Terminated With Error",
                "detail": err_str or "Run exited with status='error'.",
            }
        )
        causes.append(f"Run failed before steady-state completion: {err_str or 'unknown error'}.")

    # Evaluate plume grounding (independently report UNGROUNDED_PLUME even when guard also tripped)
    grounding_status = "UNKNOWN"
    if phi_p85_v is not None or phi_p85_frac_va is not None:
        is_ungrounded = (
            (phi_p85_v is not None and phi_p85_v > UNGROUNDED_PHI_P85_V)
            or (phi_p85_frac_va is not None and phi_p85_frac_va > UNGROUNDED_PHI_P85_FRAC_VA)
        )
        is_marginal = (
            not is_ungrounded
            and phi_p85_frac_va is not None
            and phi_p85_frac_va > MARGINAL_PHI_P85_FRAC_VA
        )
        if is_ungrounded:
            grounding_status = "UNGROUNDED"
            p85_txt = f"{phi_p85_v:.1f} V" if phi_p85_v is not None else "n/a"
            frac_txt = f"{phi_p85_frac_va:.3f} V_a" if phi_p85_frac_va is not None else "n/a"
            flags.append(
                {
                    "code": "UNGROUNDED_PLUME",
                    "severity": "critical",
                    "analyzer": "grounding_guard",
                    "title": "Ungrounded Plume Potential",
                    "detail": (
                        f"Plume 85th-percentile potential phi_p85 = {p85_txt} ({frac_txt}) exceeds "
                        f"grounding limits (> {UNGROUNDED_PHI_P85_V:.0f} V or > {UNGROUNDED_PHI_P85_FRAC_VA:.2f} V_a)."
                    ),
                }
            )
            causes.append(
                f"Ungrounded plume (phi_p85 = {p85_txt}, {frac_txt}): strong magnetic-mirror impedance between the external "
                "neutralizer and the exit separatrix starves the plume of neutralizing electrons, elevating far-field potential "
                "and reducing net accelerating voltage drop."
            )
            actions.append(
                "Improve plume electron coupling by tuning exit_ring_shift_mm / aux_magnet_ratio or operating at moderate "
                "anode voltage (400-550 V) where the exit separatrix bridges cleanly to the neutralizer."
            )
        elif is_marginal:
            grounding_status = "MARGINAL"
            flags.append(
                {
                    "code": "MARGINAL_PLUME_GROUNDING",
                    "severity": "warning",
                    "analyzer": "grounding_guard",
                    "title": "Marginal Plume Grounding",
                    "detail": (
                        f"phi_p85/V_a = {phi_p85_frac_va:.3f} sits in the bifurcation transition band "
                        f"({MARGINAL_PHI_P85_FRAC_VA:.2f}–{UNGROUNDED_PHI_P85_FRAC_VA:.2f})."
                    ),
                }
            )
        else:
            grounding_status = "GROUNDED"
    elif status == "ok" and phi_max_v is not None and phi_min_v is not None:
        # No episode NPZ field available, but trajectory bounds stayed nominal
        grounding_status = "NOMINAL_BOUNDS"

    if guard_tripped or high_excursion or low_excursion:
        grounding_status = "GUARD_TRIPPED"

    metrics = {
        "status": grounding_status,
        "v_anode_v": _round_opt(v_anode, 2),
        "phi_p85_v": _round_opt(phi_p85_v, 2),
        "phi_p85_frac_va": _round_opt(phi_p85_frac_va, 4),
        "phi_max_v": _round_opt(phi_max_v, 2),
        "phi_min_v": _round_opt(phi_min_v, 2),
        "guard_tripped": bool(guard_tripped or high_excursion or low_excursion),
        "guard_trip_time_us": _round_opt(guard_trip_t_us, 4),
        "guard_bounds_v": guard_bounds,
    }
    return metrics, flags, causes, actions


def _analyze_oscillations_and_modes(
    data: Mapping[str, Any],
    npz_info: Mapping[str, Any],
    companion_3d3v: Mapping[str, Any] | None,
    params: Mapping[str, Any],
    trajectory: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, float], list[dict[str, Any]], list[str], list[str]]:
    flags: list[dict[str, Any]] = []
    causes: list[str] = []
    actions: list[str] = []

    steady = _integrate_steady_metrics(trajectory, params) if trajectory else {}

    osc_metrics: dict[str, Any] = {
        "available": False,
        "breathing_mode_detected": False,
        "tau_plume_us": _round_opt(steady.get("tau_plume_us"), 3),
        "corr_ia_texit_zero_lag": None,
        "corr_ia_texit_tof_aligned": None,
        "fft_ia": None,
        "fft_t_exit": None,
        "fft_phi": None,
    }

    if len(trajectory) >= 6:
        t_all = np.array([float(pt.get("t_us", 0.0)) for pt in trajectory], dtype=np.float64)
        ia_all = np.array([float(pt.get("anode_current_a", np.nan)) for pt in trajectory], dtype=np.float64)
        te_all = np.array(
            [float(pt.get("thrust_exit_mn", pt.get("thrust_mn", np.nan))) for pt in trajectory],
            dtype=np.float64,
        )
        # Prefer phi_p85_v if present in trajectory, else phi_max_v
        has_p85_traj = any("phi_p85_v" in pt or "phi_p85" in pt for pt in trajectory)
        phi_key = "phi_p85_v" if has_p85_traj else "phi_max_v"
        phi_all = np.array(
            [float(pt.get(phi_key, pt.get("phi_p85", np.nan))) for pt in trajectory],
            dtype=np.float64,
        )

        # Restrict FFT & correlation to active post-ignition segment when enough points exist
        t_ign = float(steady.get("t_ignition_us", 0.0))
        active_mask = t_all >= max(t_ign - 0.5, 0.0)
        if int(np.sum(active_mask)) < 6:
            active_mask = np.ones_like(t_all, dtype=bool)

        t_act = t_all[active_mask]
        ia_act = ia_all[active_mask]
        te_act = te_all[active_mask]
        phi_act = phi_all[active_mask]

        fft_ia = _fft_series_analysis(t_act, ia_act)
        fft_te = _fft_series_analysis(t_act, te_act)
        fft_phi = _fft_series_analysis(t_act, phi_act)

        corr_zero = _pearson_corr(ia_act, te_act)
        corr_tof: float | None = None
        tau_us = steady.get("tau_plume_us")
        if tau_us is not None and tau_us > 0.0 and t_all.size >= 6:
            # Interpolate I_a(t - tau_plume) onto active timestamps where t - tau >= t_all[0]
            t_ret = t_act - tau_us
            valid_ret = t_ret >= float(t_all[0])
            if int(np.sum(valid_ret)) >= 4:
                ia_ret = np.interp(t_ret[valid_ret], t_all, ia_all)
                corr_tof = _pearson_corr(ia_ret, te_act[valid_ret])

        breathing = bool(fft_ia["in_breathing_band"] or fft_te["in_breathing_band"])
        dom_f = fft_ia["dominant_freq_khz"] if fft_ia["in_breathing_band"] else fft_te["dominant_freq_khz"]
        osc_metrics = {
            "available": True,
            "active_window_us": [_round_opt(float(t_act[0]), 3), _round_opt(float(t_act[-1]), 3)],
            "breathing_mode_detected": breathing,
            "dominant_breathing_khz": dom_f,
            "tau_plume_us": _round_opt(tau_us, 3),
            "corr_ia_texit_zero_lag": _round_opt(corr_zero, 4),
            "corr_ia_texit_tof_aligned": _round_opt(corr_tof, 4),
            "tof_correlation_gain": (
                _round_opt(corr_tof - corr_zero, 4)
                if (corr_tof is not None and corr_zero is not None)
                else None
            ),
            "fft_ia": fft_ia,
            "fft_t_exit": fft_te,
            "fft_phi": {**fft_phi, "signal": phi_key},
        }

        if breathing:
            mod_ia = fft_ia.get("modulation_cv") or 0.0
            mod_te = fft_te.get("modulation_cv") or 0.0
            sev = "warning" if max(mod_ia, mod_te) >= 0.30 else "info"
            flags.append(
                {
                    "code": "AXIAL_BREATHING_MODE",
                    "severity": sev,
                    "analyzer": "oscillation_mode",
                    "title": "Axial Breathing-Mode Oscillation (10–100 kHz)",
                    "detail": (
                        f"Detected axial ionization breathing oscillation at f = {dom_f} kHz "
                        f"(I_a CV = {mod_ia:.2f}, T_exit CV = {mod_te:.2f}; ballistic TOF tau = "
                        f"{osc_metrics['tau_plume_us']} us)."
                    ),
                }
            )
            if corr_tof is not None and corr_zero is not None and corr_tof > corr_zero + 0.15:
                causes.append(
                    f"Ballistic-TOF phase lag between anode current I_a(t) and far-field thrust T_exit(t) "
                    f"(tau_plume = {osc_metrics['tau_plume_us']} us shifts corr from {corr_zero:.2f} to {corr_tof:.2f}): "
                    "predator-prey neutral depletion cycle causes instantaneous eta_a to oscillate unless TOF-aligned."
                )

    # 3D3V azimuthal mode & alpha_eff analysis
    src_3d: Mapping[str, Any] | None = None
    if any(k in data for k in ("dominant_spoke_mode", "late_alpha_eff_global", "late_alpha_eff_exit_cusp")):
        src_3d = data
    elif companion_3d3v is not None:
        src_3d = companion_3d3v
    elif "dominant_spoke_mode" in npz_info or "late_alpha_eff_global" in npz_info:
        src_3d = npz_info

    modes_3d3v: dict[str, Any] | None = None
    if src_3d is not None:
        m_star_raw = src_3d.get("dominant_spoke_mode")
        w_modes_latest: list[float] | None = None
        hist = src_3d.get("history")
        if isinstance(hist, list) and hist:
            # Average mode energies over final quarter of 3D3V history
            tail = hist[-max(1, len(hist) // 4) :]
            w_rows = [h["w_modes_j"] for h in tail if isinstance(h, Mapping) and isinstance(h.get("w_modes_j"), list)]
            if w_rows:
                w_arr = np.mean(np.asarray(w_rows, dtype=np.float64), axis=0)
                w_modes_latest = [float(x) for x in w_arr]
                if m_star_raw is None and w_arr.size > 1:
                    m_star_raw = int(np.argmax(w_arr[1:]) + 1)
        elif isinstance(src_3d.get("mode_energies"), list):
            w_modes_latest = [float(x) for x in src_3d["mode_energies"]]

        m_star = int(m_star_raw) if m_star_raw is not None else 0
        spoke_class, spoke_desc = _classify_spoke_mode(m_star)
        f_spoke = _safe_float(src_3d.get("f_spoke_khz"))
        non_ax = _safe_float(src_3d.get("non_axisym_energy_frac"))
        alpha_g = _safe_float(src_3d.get("late_alpha_eff_global"))
        alpha_c = _safe_float(src_3d.get("late_alpha_eff_exit_cusp"))
        alpha_ref = alpha_c if alpha_c is not None else alpha_g

        ecdi_status = "UNKNOWN"
        if alpha_ref is not None:
            if ECDI_ALPHA_BAND[0] <= alpha_ref <= ECDI_ALPHA_BAND[1]:
                ecdi_status = "IN_CLEAN_V2_BAND"
            elif alpha_ref < ECDI_ALPHA_BAND[0]:
                ecdi_status = "BELOW_ECDI_FLOOR"
                flags.append(
                    {
                        "code": "ALPHA_EFF_BELOW_ECDI_BAND",
                        "severity": "warning",
                        "analyzer": "oscillation_mode",
                        "title": "Sub-Floor 3D3V Anomalous Mobility",
                        "detail": (
                            f"Self-consistent 3D3V alpha_eff = {alpha_ref:.4f} falls below the Clean v2 "
                            f"ECDI band [{ECDI_ALPHA_BAND[0]}, {ECDI_ALPHA_BAND[1]}]."
                        ),
                    }
                )
            else:
                ecdi_status = "ABOVE_ECDI_CEILING"
                flags.append(
                    {
                        "code": "ALPHA_EFF_ABOVE_ECDI_BAND",
                        "severity": "warning",
                        "analyzer": "oscillation_mode",
                        "title": "Elevated 3D3V Anomalous Electron Transport",
                        "detail": (
                            f"Self-consistent 3D3V alpha_eff = {alpha_ref:.4f} exceeds the Clean v2 "
                            f"ECDI ceiling {ECDI_ALPHA_BAND[1]} (strong azimuthal spoke-driven cross-field transport)."
                        ),
                    }
                )
                causes.append(
                    f"Elevated azimuthal turbulence ({spoke_desc}, alpha_eff = {alpha_ref:.4f} > {ECDI_ALPHA_BAND[1]}) "
                    "drives excess cross-field electron leakage."
                )

        if m_star == 3:
            flags.append(
                {
                    "code": "TREFOIL_EXIT_RIM_SPOKE",
                    "severity": "info",
                    "analyzer": "oscillation_mode",
                    "title": "m* = 3 Exit-Rim Trefoil Spoke Detected",
                    "detail": (
                        f"{spoke_desc} at f = {f_spoke:.1f} kHz (non-axisym energy = {(non_ax or 0.0)*100:.1f}%)."
                        if f_spoke is not None
                        else spoke_desc
                    ),
                }
            )

        modes_3d3v = {
            "dominant_spoke_mode": m_star,
            "spoke_classification": spoke_class,
            "spoke_description": spoke_desc,
            "f_spoke_khz": _round_opt(f_spoke, 2),
            "non_axisym_energy_frac": _round_opt(non_ax, 5),
            "late_alpha_eff_global": _round_opt(alpha_g, 5),
            "late_alpha_eff_exit_cusp": _round_opt(alpha_c, 5),
            "ecdi_band": list(ECDI_ALPHA_BAND),
            "ecdi_band_status": ecdi_status,
            "late_w_modes_j": w_modes_latest,
        }

    return osc_metrics, modes_3d3v, steady, flags, causes, actions


def _analyze_erosion_and_lifetime(
    data: Mapping[str, Any],
    params: Mapping[str, Any],
    objectives: Mapping[str, Any],
    constraints: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], list[str]]:
    flags: list[dict[str, Any]] = []
    causes: list[str] = []
    actions: list[str] = []

    wall_eps_r = _safe_float(params.get("wall_eps_r"))
    if wall_eps_r is None:
        ceramic = "unknown"
    elif wall_eps_r >= 7.0:
        ceramic = "Al2O3"
    else:
        ceramic = "BN"

    t_wall_mm = _safe_float(params.get("wall_thickness_mm"))
    erosion_mm_khr = _safe_float(objectives.get("wall_erosion_mm_khr"))
    if erosion_mm_khr is None:
        # Check last trajectory point
        diag = data.get("diagnostics") if isinstance(data.get("diagnostics"), Mapping) else {}
        traj = diag.get("trajectory") if isinstance(diag.get("trajectory"), list) else []
        if traj:
            erosion_mm_khr = _safe_float(traj[-1].get("wall_erosion_mm_khr"))

    life_uncapped_khr: float | None = None
    life_capped_khr: float | None = _safe_float(constraints.get("wall_lifetime_khr"))
    if t_wall_mm is not None and erosion_mm_khr is not None:
        if erosion_mm_khr > 1.0e-9:
            life_uncapped_khr = t_wall_mm / erosion_mm_khr
            life_capped_khr = min(100.0, life_uncapped_khr)
        else:
            life_uncapped_khr = 1000.0
            life_capped_khr = 100.0
    elif life_capped_khr is not None:
        life_uncapped_khr = life_capped_khr

    mag_tilt_m3 = _safe_float(params.get("mag_tilt_m3_deg"))
    m3_bevel_a = _safe_float(params.get("m3_dr_in_a_mm"))
    m3_bevel_b = _safe_float(params.get("m3_dr_in_b_mm"))
    has_inward_cant = (
        mag_tilt_m3 is not None
        and HALBACH_M3_INWARD_BAND_DEG[0] <= mag_tilt_m3 <= HALBACH_M3_INWARD_BAND_DEG[1]
    )

    regime = "UNKNOWN"
    if life_uncapped_khr is not None:
        if life_uncapped_khr < 1.0 or (erosion_mm_khr is not None and erosion_mm_khr >= 3.0):
            regime = "CRITICAL_HIGH_EROSION"
        elif life_uncapped_khr < 10.0:
            regime = "HIGH_EROSION"
        elif life_uncapped_khr < 50.0:
            regime = "MODERATE_EROSION"
        else:
            regime = "FLIGHT_GRADE_LONG_LIFE"

    if regime in ("CRITICAL_HIGH_EROSION", "HIGH_EROSION"):
        sev = "critical" if regime == "CRITICAL_HIGH_EROSION" else "warning"
        flags.append(
            {
                "code": "HIGH_WALL_EROSION",
                "severity": sev,
                "analyzer": "erosion_lifetime",
                "title": "High Ceramic Wall Erosion / Short Lifetime",
                "detail": (
                    f"Uncapped wall lifetime L_wall = {life_uncapped_khr:.2f} khr "
                    f"(erosion = {erosion_mm_khr:.4f} mm/khr on {ceramic} wall, t_wall = {t_wall_mm:.2f} mm)."
                    if (erosion_mm_khr is not None and t_wall_mm is not None)
                    else f"Uncapped wall lifetime L_wall = {life_uncapped_khr:.2f} khr ({ceramic})."
                ),
            }
        )
        cause_parts = [f"Elevated exit-cusp ion sputtering ({erosion_mm_khr:.3f} mm/khr on {ceramic})" if erosion_mm_khr is not None else f"Elevated sputtering on {ceramic}"]
        if not has_inward_cant:
            tilt_str = f"{mag_tilt_m3:.1f} deg" if mag_tilt_m3 is not None else "0 deg (stepped COTS ring)"
            cause_parts.append(f"exit magnet tilt theta_M3 = {tilt_str} sits outside the inward Halbach shielding band [-42 deg, -25 deg]")
        if ceramic == "BN":
            cause_parts.append("boron nitride (eps_r = 4.5) exhibits higher Xe+ sputter yield and weaker dielectric sheath shielding than Al2O3 (eps_r = 9.8)")
        causes.append("; ".join(cause_parts) + ".")

        if not has_inward_cant:
            actions.append(
                "Apply inward exit Halbach canting theta_M3 in [-42 deg, -25 deg] to tilt the exit-cusp separatrix "
                "away from the ceramic lip (reduces exit-cusp ion leakage by ~33%)."
            )
        if ceramic == "BN":
            actions.append(
                "Switch discharge chamber ceramic from BN (eps_r = 4.5) to Al2O3 (eps_r = 9.8) and add an asymmetric "
                "exit magnet bevel standoff (m3_dr_in_a_mm > m3_dr_in_b_mm) to push wall lifetime above 50 khr."
            )
        elif m3_bevel_a is None or m3_bevel_b is None or abs(m3_bevel_a - m3_bevel_b) < 1.5:
            actions.append(
                "Introduce an asymmetric exit-stage magnet bevel standoff (e.g., m3_dr_in_a_mm ~ 5-6 mm, m3_dr_in_b_mm ~ 1.5-2.5 mm) "
                "and increase wall_thickness_mm >= 3.0 mm for >50 khr lifetime."
            )
    elif regime == "MODERATE_EROSION" and ceramic == "BN":
        actions.append(
            "Consider migrating from BN (eps_r = 4.5) to Al2O3 (eps_r = 9.8) to extend wall lifetime from "
            f"{life_uncapped_khr:.1f} khr beyond 50 khr."
        )

    metrics = {
        "ceramic": ceramic,
        "wall_eps_r": _round_opt(wall_eps_r, 2),
        "wall_thickness_mm": _round_opt(t_wall_mm, 3),
        "erosion_mm_khr": _round_opt(erosion_mm_khr, 5),
        "wall_lifetime_uncapped_khr": _round_opt(life_uncapped_khr, 3),
        "wall_lifetime_cap100_khr": _round_opt(life_capped_khr, 3),
        "mag_tilt_m3_deg": _round_opt(mag_tilt_m3, 2),
        "has_inward_halbach_cant": bool(has_inward_cant),
        "regime": regime,
    }
    return metrics, flags, causes, actions


def diagnose_pre_pic_design(
    params: Mapping[str, Any],
    prediction: Mapping[str, Any],
) -> dict[str, Any]:
    """Synthesize fast pre-PIC diagnostic warnings from a 27D design + v3 surrogate prediction."""
    warnings: list[dict[str, Any]] = []
    actions: list[str] = []

    p_stable = _safe_float(prediction.get("p_stable"))
    phi_p85_frac = _safe_float(prediction.get("phi_p85_frac_va"))
    va = _safe_float(params.get("v_anode_v")) or 400.0
    phi_p85_v = (phi_p85_frac * va) if phi_p85_frac is not None else None
    life_uncapped = _safe_float(prediction.get("wall_lifetime_uncapped_khr"))
    erosion = _safe_float(prediction.get("wall_erosion_mm_khr"))
    wall_eps_r = _safe_float(params.get("wall_eps_r"))
    ceramic = "Al2O3" if (wall_eps_r is not None and wall_eps_r >= 7.0) else "BN"
    tilt_m3 = _safe_float(params.get("mag_tilt_m3_deg"))

    if p_stable is not None and p_stable < 0.55:
        warnings.append(
            {
                "code": "LOW_P_STABLE",
                "severity": "critical",
                "title": "High Potential-Guard Trip Risk",
                "detail": f"Calibrated P(stable) = {p_stable:.3f} (< 0.55); likely to trip electrostatic guard in full PIC.",
            }
        )
        actions.append("Raise V_a into 400-550 V or reduce throat neutral flux density (mdot / A_min) until P(stable) >= 0.70.")
    elif p_stable is not None and p_stable < 0.70:
        warnings.append(
            {
                "code": "MODERATE_P_STABLE",
                "severity": "warning",
                "title": "Marginal Potential-Guard Margin",
                "detail": f"Calibrated P(stable) = {p_stable:.3f} (recommended gate >= 0.70 before H100 PIC dispatch).",
            }
        )

    if (phi_p85_frac is not None and phi_p85_frac > UNGROUNDED_PHI_P85_FRAC_VA) or (
        phi_p85_v is not None and phi_p85_v > UNGROUNDED_PHI_P85_V
    ):
        warnings.append(
            {
                "code": "PREDICTED_UNGROUNDED_PLUME",
                "severity": "critical",
                "title": "Predicted Ungrounded Plume",
                "detail": f"Predicted phi_p85 = {phi_p85_v:.1f} V ({phi_p85_frac:.3f} V_a) exceeds grounding threshold.",
            }
        )
        actions.append("Tune exit_ring_shift_mm / aux_magnet_ratio or lower V_a to bring predicted phi_p85/V_a <= 0.30.")
    elif phi_p85_frac is not None and phi_p85_frac > MARGINAL_PHI_P85_FRAC_VA:
        warnings.append(
            {
                "code": "PREDICTED_MARGINAL_GROUNDING",
                "severity": "warning",
                "title": "Predicted Plume Near Grounding Bifurcation",
                "detail": f"Predicted phi_p85/V_a = {phi_p85_frac:.3f} is inside the 0.25-0.35 transition zone.",
            }
        )

    if life_uncapped is not None and life_uncapped < 5.0:
        warnings.append(
            {
                "code": "PREDICTED_SHORT_LIFETIME",
                "severity": "critical" if life_uncapped < 1.0 else "warning",
                "title": "Predicted Short Wall Lifetime",
                "detail": f"Predicted uncapped L_wall = {life_uncapped:.2f} khr (erosion = {erosion:.4f} mm/khr, {ceramic}).",
            }
        )
        if tilt_m3 is None or not (HALBACH_M3_INWARD_BAND_DEG[0] <= tilt_m3 <= HALBACH_M3_INWARD_BAND_DEG[1]):
            actions.append("Cant exit magnet inward (mag_tilt_m3_deg in [-42, -25] deg) to cut exit-cusp ion leakage by ~33%.")
        if ceramic == "BN":
            actions.append("Switch wall_eps_r to 9.8 (Al2O3) with exit bevel standoff for >50 khr wall life.")

    verdict = "READY_FOR_PIC"
    if any(w["severity"] == "critical" for w in warnings):
        verdict = "BLOCK_BEFORE_PIC"
    elif warnings:
        verdict = "CAUTION"

    return {
        "verdict": verdict,
        "ceramic": ceramic,
        "predicted_phi_p85_v": _round_opt(phi_p85_v, 2),
        "warnings": warnings,
        "recommended_actions": actions,
    }


def format_diagnosis_markdown(report: Mapping[str, Any]) -> str:
    """Format a structured diagnostic report into concise, engineer-ready Markdown."""
    design_id = report.get("design_id", "unknown")
    verdict = report.get("verdict", "UNKNOWN")
    score = report.get("health_score", 0)
    metrics = report.get("metrics", {})
    perf = metrics.get("performance", {})
    grd = metrics.get("grounding", {})
    osc = metrics.get("oscillation", {})
    m3d = metrics.get("modes_3d3v")
    ero = metrics.get("erosion", {})
    flags = report.get("severity_flags", [])
    causes = report.get("root_causes", [])
    actions = report.get("recommended_actions", [])

    lines = [
        f"# GraPHIC Physics Diagnostic Report — `{design_id}`",
        "",
        f"**Verdict:** `{verdict}` | **Health Score:** `{score}/100`",
        "",
        "## Key Metrics",
        "| Metric | Value |",
        "| :--- | :--- |",
    ]
    if perf.get("thrust_mn") is not None:
        lines.append(f"| Thrust / Anode Isp | {perf['thrust_mn']:.2f} mN / {perf.get('anode_isp_s', 0.0):.0f} s |")
    if perf.get("anode_efficiency_pct") is not None:
        lines.append(f"| Anode Efficiency / Beam Divergence | {perf['anode_efficiency_pct']:.2f}% / {perf.get('theta_90_deg', 0.0):.2f} deg |")
    if grd.get("v_anode_v") is not None:
        p85_s = (
            f"{grd['phi_p85_v']:.1f} V ({grd['phi_p85_frac_va']:.3f} V_a)"
            if grd.get("phi_p85_v") is not None and grd.get("phi_p85_frac_va") is not None
            else "n/a"
        )
        lines.append(f"| Plume Grounding (`phi_p85`) | `{grd.get('status')}` — {p85_s} |")
    if grd.get("phi_min_v") is not None or grd.get("phi_max_v") is not None:
        lines.append(f"| Potential Extrema `[phi_min, phi_max]` | `[{grd.get('phi_min_v')}, {grd.get('phi_max_v')}] V` |")
    if ero.get("wall_lifetime_uncapped_khr") is not None:
        lines.append(
            f"| Wall Erosion / Uncapped Life ({ero.get('ceramic')}) | "
            f"{ero.get('erosion_mm_khr')} mm/khr -> **{ero['wall_lifetime_uncapped_khr']:.2f} khr** (`{ero.get('regime')}`) |"
        )
    if osc.get("available"):
        lines.append(
            f"| Breathing Mode / Ballistic TOF | "
            f"`{'ACTIVE' if osc.get('breathing_mode_detected') else 'QUIET'}` "
            f"(f={osc.get('dominant_breathing_khz')} kHz, tau={osc.get('tau_plume_us')} us, "
            f"corr0={osc.get('corr_ia_texit_zero_lag')}, corr_TOF={osc.get('corr_ia_texit_tof_aligned')}) |"
        )
    if isinstance(m3d, Mapping):
        lines.append(
            f"| 3D3V Azimuthal Spoke / `alpha_eff` | "
            f"`m* = {m3d.get('dominant_spoke_mode')}` ({m3d.get('spoke_classification')}), "
            f"alpha_eff={m3d.get('late_alpha_eff_exit_cusp') or m3d.get('late_alpha_eff_global')} (`{m3d.get('ecdi_band_status')}`) |"
        )

    if flags:
        lines.extend(["", "## Diagnostic Flags"])
        for fl in flags:
            lines.append(f"- **[{fl['severity'].upper()}] {fl['title']}** (`{fl['code']}`): {fl['detail']}")

    if causes:
        lines.extend(["", "## Root-Cause Attribution"])
        for c in causes:
            lines.append(f"- {c}")

    if actions:
        lines.extend(["", "## Recommended Physics & Geometric Actions"])
        for a in actions:
            lines.append(f"- {a}")
    else:
        lines.extend(["", "## Recommended Actions", "- No corrective geometric changes required; design meets Clean v2 grounding, lifetime, and stability criteria."])

    return "\n".join(lines)


def diagnose_run(run_path_or_dict: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Run all autonomous physics diagnostics on a GraPHIC result JSON, NPZ, directory, or dict."""
    data, npz_info, companion_3d3v, source = _load_run_bundle(run_path_or_dict)

    design_id = str(data.get("design_id") or data.get("preset") or Path(source).stem)
    params = data.get("params") if isinstance(data.get("params"), Mapping) else {}
    objectives = data.get("objectives") if isinstance(data.get("objectives"), Mapping) else {}
    constraints = data.get("constraints") if isinstance(data.get("constraints"), Mapping) else {}
    diag = data.get("diagnostics") if isinstance(data.get("diagnostics"), Mapping) else {}
    trajectory = diag.get("trajectory") if isinstance(diag.get("trajectory"), list) else []

    grounding_metrics, f_grd, c_grd, a_grd = _analyze_grounding_and_guard(data, npz_info, params, trajectory)
    osc_metrics, modes_3d3v, steady, f_osc, c_osc, a_osc = _analyze_oscillations_and_modes(
        data, npz_info, companion_3d3v, params, trajectory
    )
    erosion_metrics, f_ero, c_ero, a_ero = _analyze_erosion_and_lifetime(data, params, objectives, constraints)

    severity_flags = f_grd + f_osc + f_ero
    root_causes = c_grd + c_osc + c_ero
    # Deduplicate recommendations while preserving order
    recommended_actions: list[str] = []
    for rec in a_grd + a_osc + a_ero:
        if rec not in recommended_actions:
            recommended_actions.append(rec)

    # Assemble clean performance summary
    perf = {
        "status": str(data.get("status") or "ok"),
        "feasible": data.get("feasible"),
        "thrust_mn": _round_opt(_safe_float(objectives.get("thrust_mn")) or steady.get("thrust_mn"), 4),
        "anode_isp_s": _round_opt(_safe_float(objectives.get("anode_isp_s")) or steady.get("anode_isp_s"), 2),
        "theta_90_deg": _round_opt(_safe_float(objectives.get("theta_90_deg")) or steady.get("theta_90_deg"), 3),
        "anode_efficiency_pct": _round_opt(
            _safe_float(constraints.get("anode_efficiency_pct")) or steady.get("anode_efficiency_pct"), 3
        ),
        "anode_current_a": _round_opt(_safe_float(diag.get("anode_current_a")) or steady.get("anode_current_a"), 4),
        "beam_current_a": _round_opt(_safe_float(diag.get("beam_current_a")), 4),
        "anode_power_w": _round_opt(_safe_float(diag.get("anode_power_w")), 2),
        "time_us": _round_opt(_safe_float(diag.get("time_us")), 4),
        "steps": int(diag["steps"]) if "steps" in diag and diag["steps"] is not None else None,
    }

    # Compute deterministic 0-100 health score
    score = 100.0
    flag_codes = {fl["code"] for fl in severity_flags}
    if "POTENTIAL_GUARD_EXCURSION" in flag_codes or "SIMULATION_ERROR" in flag_codes:
        score -= 65.0
    if "UNGROUNDED_PLUME" in flag_codes:
        score -= 35.0
    elif "MARGINAL_PLUME_GROUNDING" in flag_codes:
        score -= 10.0

    if erosion_metrics["regime"] == "CRITICAL_HIGH_EROSION":
        score -= 35.0
    elif erosion_metrics["regime"] == "HIGH_EROSION":
        score -= 18.0
    elif erosion_metrics["regime"] == "MODERATE_EROSION":
        score -= 5.0

    if "AXIAL_BREATHING_MODE" in flag_codes:
        b_sev = next(fl["severity"] for fl in severity_flags if fl["code"] == "AXIAL_BREATHING_MODE")
        score -= 10.0 if b_sev == "warning" else 3.0

    if "ALPHA_EFF_ABOVE_ECDI_BAND" in flag_codes or "ALPHA_EFF_BELOW_ECDI_BAND" in flag_codes:
        score -= 10.0

    if data.get("feasible") is False and "POTENTIAL_GUARD_EXCURSION" not in flag_codes and erosion_metrics["regime"] not in ("CRITICAL_HIGH_EROSION", "HIGH_EROSION"):
        score -= 15.0

    health_score = int(max(0, min(100, round(score))))
    has_critical = any(fl["severity"] == "critical" for fl in severity_flags)
    has_warning = any(fl["severity"] == "warning" for fl in severity_flags)

    if has_critical or health_score < 40:
        verdict = "CRITICAL"
    elif health_score < 65:
        verdict = "DEGRADED"
    elif has_warning or health_score < 85:
        verdict = "WARNING"
    else:
        verdict = "HEALTHY"

    report: dict[str, Any] = {
        "design_id": design_id,
        "source": source,
        "health_score": health_score,
        "verdict": verdict,
        "severity_flags": severity_flags,
        "metrics": {
            "performance": perf,
            "grounding": grounding_metrics,
            "oscillation": osc_metrics,
            "modes_3d3v": modes_3d3v,
            "erosion": erosion_metrics,
        },
        "root_causes": root_causes,
        "recommended_actions": recommended_actions,
    }
    report["markdown_summary"] = format_diagnosis_markdown(report)
    return report
