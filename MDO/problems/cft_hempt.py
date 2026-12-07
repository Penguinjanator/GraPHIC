"""Downscaled Microsatellite Cusped-Field / HEMP Thruster (CFT/HEMPT) 17D MDO Problem.

Extends Yeo & Ogawa (2022, Acta Astronautica & J. Propulsion and Power) from
power-balance surrogates to direct unscaled 2D-rz kinetic PIC-MCC/DSMC via GraPHIC's
Exact ECsim-MG + Johansen-Colella cut-cell engine:
  * 17 geometric, ceramic-wall, magnetic-topology, and operating variables:
      - Operating (2D): v_anode_v, mass_flow_sccm (anode current emerges self-consistently)
      - 4-Station Piecewise-Linear Cut-Cell Channel + Ceramic (9D):
          r_anode_mm, r_c1_mm, r_c2_mm, r_exit_mm,
          l_stage1_mm, l_stage2_mm, l_stage3_mm,
          wall_thickness_mm (couples breakthrough lifetime, capacitance, and magnet standoff),
          wall_eps_r (4.5 BN vs. 9.8 Al2O3: sets eps_r, SCL-SEE, and Yamamura sputtering)
      - 3-Stage Alternating + Yeo & Ogawa Auxiliary Exit Magnetics (6D):
          b_rem_m1_t, b_rem_m2_t, b_rem_m3_t, magnet_thick_mm,
          exit_ring_shift_mm, aux_magnet_ratio
  * Realistic hardware side-mounted cathode placed radially outside the engine
    housing and exhaust plume (never sitting inside the ion beam)
  * Exact C^infinity divergence-free multi-ring Amperian magnetic field (div B ~ 1e-16)
  * 4 competing objectives: maximize thrust_mn & anode_isp_s, minimize theta_90_deg
    and wall_erosion_mm_khr; 2 constraints: anode_efficiency_pct >= 5%, wall_lifetime_khr >= 1.0
  * Emits canonical 11-input / 6-target surrogate-models/ .npz episodes with fixed
    (Nr, Nz) grid shape across arbitrary continuous stage lengths & wall radii!
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluator import EvaluationResult
from core.space import ConstraintSpec, DesignSpace, DesignVariable, ObjectiveSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MU_0_H_PER_M = 4.0e-7 * math.pi
G0_M_S2 = 9.80665
ELEMENTARY_CHARGE_C = 1.602176634e-19
ELECTRON_MASS_KG = 9.1093837139e-31
XENON_MASS_KG = 2.1801714e-25  # 131.293 u
EV_J = ELEMENTARY_CHARGE_C
# 1 sccm of ideal gas at STP (273.15 K, 101325 Pa) = 4.477962e17 atoms/s
ATOMS_PER_S_PER_SCCM = 4.477962e17

# 4-point Gauss-Legendre nodes & weights on [-1, 1] for axial current-sheet quadrature
_GL4_NODES: tuple[float, ...] = (
    -0.8611363115940526,
    -0.3399810435848563,
    0.3399810435848563,
    0.8611363115940526,
)
_GL4_WEIGHTS: tuple[float, ...] = (
    0.3478548451374538,
    0.6521451548625461,
    0.6521451548625461,
    0.3478548451374538,
)

# Fixed outer hardware envelope shared across all designs (identical boundary conditions)
FIXED_PLUME_RADIUS_M = 0.048  # 48.0 mm radial far-field boundary


@dataclass(frozen=True)
class CFTHemptLayout:
    """Resolved physical dimensions, magnet rings, and side-mounted cathode coordinates."""

    wall_profile_rz_m: tuple[tuple[float, float], ...]
    z_c1_m: float
    z_c2_m: float
    z_exit_m: float
    wall_thickness_m: float
    wall_material: str
    wall_eps_r: float
    plume_radius_m: float
    plume_length_m: float
    body_dielectric_radius_m: float
    diel_outer_radius_m: float
    housing_outer_radius_m: float
    cathode_r_inner_m: float
    cathode_r_outer_m: float
    cathode_z_start_m: float
    cathode_z_end_m: float
    magnet_rings: tuple[dict[str, float], ...]
    radial_cells: int
    axial_cells: int
    channel_axial_cells: int
    plume_axial_cells: int


def _agm_ellip_ke(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complete elliptic integrals ``K(m), E(m)`` for ``0 <= m < 1`` to FP64 precision."""
    a = np.ones_like(m, dtype=np.float64)
    b = np.sqrt(np.maximum(1.0 - m, 1.0e-300))
    c_sum = 0.5 * m
    pow2 = 0.5
    for _ in range(9):
        an = 0.5 * (a + b)
        bn = np.sqrt(a * b)
        cn = 0.5 * (a - b)
        pow2 *= 2.0
        c_sum = c_sum + pow2 * (cn * cn)
        a = an
        b = bn
    k_val = (0.5 * math.pi) / a
    e_val = k_val * (1.0 - c_sum)
    return k_val, e_val


def _circular_loop_flux_and_field(
    r: np.ndarray,
    z: np.ndarray,
    loop_radius_m: float,
    loop_z_m: float,
    current_a: float,
    *,
    soften_m: float = 1.0e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vacuum ``(psi, B_r, B_z)`` of a circular Amperian loop ``(a, z0, I)``.

    Uses tiny ``soften_m`` regularization strictly inside non-plasma solid magnet
    regions so no node ever hits ``0/0`` when a grid point coincides with a magnet face,
    while remaining exact ``C^infinity`` divergence-free throughout plasma & plume.
    """
    dz = z - float(loop_z_m)
    a = float(loop_radius_m)
    eps2 = float(soften_m) ** 2
    rho2 = (a + r) ** 2 + dz * dz + eps2
    rho = np.sqrt(rho2)
    alpha2 = (a - r) ** 2 + dz * dz + eps2
    m = np.clip((4.0 * a * r) / rho2, 0.0, 1.0 - 1.0e-15)
    k_val, e_val = _agm_ellip_ke(m)

    pref = (MU_0_H_PER_M * float(current_a)) / (2.0 * math.pi)
    small = m < 1.0e-5

    term_psi_small = (math.pi / 32.0) * (m * m) * (1.0 + 0.5 * m + (45.0 / 128.0) * (m * m))
    term_psi = np.where(small, term_psi_small, (1.0 - 0.5 * m) * k_val - e_val)
    psi = np.where(r == 0.0, 0.0, pref * rho * term_psi)

    bz = (pref / rho) * (k_val + ((a * a - r * r - dz * dz) / alpha2) * e_val)

    r_safe = np.where(r == 0.0, 1.0, r)
    br_gen = (pref * dz / (r_safe * rho)) * (-k_val + ((a * a + r * r + dz * dz) / alpha2) * e_val)
    d02 = a * a + dz * dz + eps2
    br_small = (3.0 * MU_0_H_PER_M * float(current_a) * a * a * dz / (4.0 * (d02**2.5))) * r
    br = np.where(r == 0.0, 0.0, np.where(small, br_small, br_gen))
    return psi, br, bz


def resolve_cft_hempt_layout(
    params: dict[str, Any],
    *,
    radial_cells: int = 48,
    channel_axial_cells: int = 44,
    plume_axial_cells: int = 36,
) -> CFTHemptLayout:
    """Resolve 17D design parameters into exact multi-stage channel, magnets & side cathode."""
    r_anode = float(params["r_anode_mm"]) * 1.0e-3
    r_c1 = float(params["r_c1_mm"]) * 1.0e-3
    r_c2 = float(params["r_c2_mm"]) * 1.0e-3
    r_exit = float(params["r_exit_mm"]) * 1.0e-3

    l1 = float(params["l_stage1_mm"]) * 1.0e-3
    l2 = float(params["l_stage2_mm"]) * 1.0e-3
    l3 = float(params["l_stage3_mm"]) * 1.0e-3
    z_c1 = l1
    z_c2 = l1 + l2
    z_exit = l1 + l2 + l3

    t_cer = float(params["wall_thickness_mm"]) * 1.0e-3
    wall_eps_r = float(params["wall_eps_r"])
    wall_material = "Al2O3" if wall_eps_r >= 7.0 else "BN"

    b1 = float(params["b_rem_m1_t"])
    b2 = float(params["b_rem_m2_t"])
    b3 = float(params["b_rem_m3_t"])
    t_mag = float(params["magnet_thick_mm"]) * 1.0e-3
    dz_m3 = float(params["exit_ring_shift_mm"]) * 1.0e-3
    aux_ratio = float(params["aux_magnet_ratio"])

    wall_profile = (
        (0.0, r_anode),
        (z_c1, r_c1),
        (z_c2, r_c2),
        (z_exit, r_exit),
    )

    # Exact axial grid spacing so z_exit lands identically on column channel_axial_cells
    dz_m = z_exit / float(channel_axial_cells)
    plume_length_m = float(plume_axial_cells) * dz_m
    axial_cells = channel_axial_cells + plume_axial_cells
    plume_radius_m = FIXED_PLUME_RADIUS_M
    dr_m = plume_radius_m / float(radial_cells)

    # Conformal or stepped 3-stage alternating Sm2Co17 permanent magnet stack (+z, -z, +z)
    # wrapped outside each stage's ceramic wall with 0.5 mm assembly clearance.
    # When ``conformal_magnets`` is enabled (or ``_study_conformal_magnets``), each stage
    # ring is modeled as an exact beveled/conical frustum whose inner face follows
    # R_wall(z) + t_cer + clearance at arbitrary bevel angles (e.g. 45 deg), optionally
    # with per-stage magnetization tilt angles (Halbach/canting) via ``mag_tilt_m{1,2,3}_deg``.
    clearance = 0.5e-3
    spacer_half = 0.4e-3
    conformal = bool(params.get("conformal_magnets", params.get("_study_conformal_magnets", False)))
    tilt1 = float(params.get("mag_tilt_m1_deg", params.get("_study_mag_tilt_m1_deg", 0.0)))
    tilt2 = float(params.get("mag_tilt_m2_deg", params.get("_study_mag_tilt_m2_deg", 0.0)))
    tilt3 = float(params.get("mag_tilt_m3_deg", params.get("_study_mag_tilt_m3_deg", 0.0)))
    tilt_aux = float(params.get("mag_tilt_aux_deg", params.get("_study_mag_tilt_aux_deg", 0.0)))

    z1_a = spacer_half
    z1_b = max(z1_a + 2.0e-3, z_c1 - spacer_half)
    z2_a = z_c1 + spacer_half
    z2_b = max(z2_a + 2.0e-3, z_c2 - spacer_half)
    z3_a = max(z_c2 + spacer_half, z_c2 + spacer_half + dz_m3)
    z3_b = min(z_exit - 0.3e-3, z_exit - spacer_half + dz_m3)
    if z3_b - z3_a < 2.5e-3:
        z3_b = min(z_exit - 0.3e-3, z3_a + 2.5e-3)
        z3_a = max(z_c2 + spacer_half, z3_b - 2.5e-3)

    wp_z_arr = np.array([p[0] for p in wall_profile], dtype=np.float64)
    wp_r_arr = np.array([p[1] for p in wall_profile], dtype=np.float64)

    def _stage_ring(
        stage_id: float,
        za: float,
        zb: float,
        r_flat: float,
        b_rem: float,
        tilt_deg: float,
        dr_a_key: str,
        dr_b_key: str,
    ) -> dict[str, float]:
        has_free_dr = (dr_a_key in params) or (dr_b_key in params)
        if conformal or has_free_dr:
            off_a = max(float(params.get(dr_a_key, clearance * 1.0e3)) * 1.0e-3, clearance)
            off_b = max(float(params.get(dr_b_key, clearance * 1.0e3)) * 1.0e-3, clearance)
            ra = float(np.interp(za, wp_z_arr, wp_r_arr)) + t_cer + off_a
            rb = float(np.interp(zb, wp_z_arr, wp_r_arr)) + t_cer + off_b
            # Enforce >= 3.0 mm minimum radial thickness at thin end for Sm2Co17 grindability
            # while keeping all magnets strictly inside the outer housing & side-mounted cathode.
            max_rin = plume_radius_m - 12.5e-3
            max_rout = plume_radius_m - 9.5e-3
            ra = min(ra, max_rin)
            rb = min(rb, max_rin)
            r_out_a = min(max(ra + t_mag, ra + 3.0e-3), max_rout)
            r_out_b = min(max(rb + t_mag, rb + 3.0e-3), max_rout)
            return {
                "stage": stage_id,
                "r_in_m": 0.5 * (ra + rb),
                "r_out_m": max(r_out_a, r_out_b),
                "r_in_a_m": ra,
                "r_in_b_m": rb,
                "r_out_a_m": r_out_a,
                "r_out_b_m": r_out_b,
                "z_a_m": za,
                "z_b_m": zb,
                "b_rem_t": b_rem,
                "tilt_deg": tilt_deg,
            }
        return {
            "stage": stage_id,
            "r_in_m": r_flat,
            "r_out_m": r_flat + t_mag,
            "r_in_a_m": r_flat,
            "r_in_b_m": r_flat,
            "r_out_a_m": r_flat + t_mag,
            "r_out_b_m": r_flat + t_mag,
            "z_a_m": za,
            "z_b_m": zb,
            "b_rem_t": b_rem,
            "tilt_deg": tilt_deg,
        }

    r_in_1 = max(r_anode, r_c1) + t_cer + clearance
    r_in_2 = max(r_c1, r_c2) + t_cer + clearance
    r_in_3 = max(r_c2, r_exit) + t_cer + clearance

    rings: list[dict[str, float]] = [
        _stage_ring(1.0, z1_a, z1_b, r_in_1, +b1, tilt1, "m1_dr_in_a_mm", "m1_dr_in_b_mm"),
        _stage_ring(2.0, z2_a, z2_b, r_in_2, -b2, tilt2, "m2_dr_in_a_mm", "m2_dr_in_b_mm"),
        _stage_ring(3.0, z3_a, z3_b, r_in_3, +b3, tilt3, "m3_dr_in_a_mm", "m3_dr_in_b_mm"),
    ]

    # Yeo & Ogawa (2022) auxiliary exit shaping permanent magnet ring (outside M3 near exit face)
    r_aux_in = rings[2]["r_out_m"] + 0.8e-3
    r_aux_out = min(r_aux_in + 4.0e-3, plume_radius_m - 9.5e-3)
    if abs(aux_ratio) > 1.0e-4 and r_aux_out > r_aux_in + 1.0e-3:
        z_aux_b = z_exit - 0.3e-3
        z_aux_a = max(z_c2 + spacer_half, z_aux_b - 4.0e-3)
        rings.append(
            {
                "stage": 4.0,
                "r_in_m": r_aux_in,
                "r_out_m": r_aux_out,
                "r_in_a_m": r_aux_in,
                "r_in_b_m": r_aux_in,
                "r_out_a_m": r_aux_out,
                "r_out_b_m": r_aux_out,
                "z_a_m": z_aux_a,
                "z_b_m": z_aux_b,
                "b_rem_t": aux_ratio * b3,
                "tilt_deg": tilt_aux,
            }
        )

    max_ch_r = max(r_anode, r_c1, r_c2, r_exit)
    body_diel_r = min(r_exit + t_cer, plume_radius_m - 2.0 * dr_m)
    # Ensure solid dielectric cells back the widest channel stage as well as the exit lip
    diel_outer_r = min(max(max_ch_r + t_cer, body_diel_r) + 0.5 * dr_m, plume_radius_m - dr_m)

    # Outer mechanical housing envelope (magnets + 1.5 mm iron yoke / shell)
    max_mag_r = max(rg["r_out_m"] for rg in rings)
    housing_r = min(max_mag_r + 1.5e-3, plume_radius_m - 8.0e-3)

    # Cathode neutralizer placement modes (default: Clean v2 Brandt far-field reservoir).
    cathode_mode = str(params.get("_study_cathode_mode", "brandt_reservoir"))
    if cathode_mode == "brandt_reservoir":
        # Exact Brandt (2016) far-field thermal reservoir BC:
        # Flush against z_max (zero downstream space for virtual-cathode pullback),
        # radially scoped to the open exit-plume flux tube so neutralizing electrons
        # concentrate across the exhaust beam rather than outer corners.
        cath_r_in = max(0.5e-3, dr_m)
        cath_r_out = min(max(2.2 * r_exit, 25.0e-3), plume_radius_m - 2.0 * dr_m)
        cath_z_end = z_exit + plume_length_m - 0.5 * dz_m
        cath_z_start = max(z_exit + 4.0 * dz_m, cath_z_end - max(2.5e-3, 3.0 * dz_m))
    elif cathode_mode == "spt100_midplume":
        # SPT-100-validated mid-plume neutralizer plane spanning the open exhaust beam.
        cath_r_in = max(0.5e-3, dr_m)
        cath_r_out = min(max(2.2 * r_exit, 28.0e-3), plume_radius_m - 2.0 * dr_m)
        cath_z_start = z_exit + 0.40 * plume_length_m
        cath_z_end = min(z_exit + 0.52 * plume_length_m, z_exit + plume_length_m - 2.0 * dz_m)
    elif cathode_mode == "farfield_boundary":
        # Brandt (2016) / Charoy (2019) style far-field boundary neutralizer:
        # flush against z_max (zero downstream space for virtual-cathode pullback)
        # spanning the full open plume flux tube so cold electrons follow B directly
        # into the exit cusp and pin the plume near 0 V.
        cath_r_in = max(1.0e-3, 2.0 * dr_m)
        cath_r_out = plume_radius_m - 2.0 * dr_m
        cath_z_end = z_exit + plume_length_m - 0.5 * dz_m
        cath_z_start = max(z_exit + 4.0 * dz_m, cath_z_end - max(2.5e-3, 3.0 * dz_m))
    elif cathode_mode == "side_plume_coupled":
        # External side-mounted cathode placed further downstream where the open
        # exit-plume flux cone expands past the housing radius and |B| weakens.
        cath_r_in = min(max(housing_r + 1.0e-3, max_ch_r + 8.0e-3, 24.0e-3), plume_radius_m - 7.0e-3)
        cath_r_out = min(cath_r_in + 4.5e-3, plume_radius_m - 2.5e-3)
        cath_z_start = z_exit + 0.55 * plume_length_m
        cath_z_end = min(z_exit + 0.75 * plume_length_m, z_exit + plume_length_m - 2.0 * dz_m)
    else:
        # Legacy side-mounted hollow cathode neutralizer (Wave 0-2 baseline).
        cath_r_in = min(max(housing_r + 1.0e-3, max_ch_r + 8.0e-3, 24.0e-3), plume_radius_m - 7.0e-3)
        cath_r_out = min(cath_r_in + 4.5e-3, plume_radius_m - 2.5e-3)
        cath_z_start = z_exit + max(4.0e-3, 3.0 * dz_m)
        cath_z_end = min(cath_z_start + max(5.0e-3, 4.0 * dz_m), z_exit + plume_length_m - 2.0 * dz_m)

    return CFTHemptLayout(
        wall_profile_rz_m=wall_profile,
        z_c1_m=z_c1,
        z_c2_m=z_c2,
        z_exit_m=z_exit,
        wall_thickness_m=t_cer,
        wall_material=wall_material,
        wall_eps_r=wall_eps_r,
        plume_radius_m=plume_radius_m,
        plume_length_m=plume_length_m,
        body_dielectric_radius_m=body_diel_r,
        diel_outer_radius_m=diel_outer_r,
        housing_outer_radius_m=housing_r,
        cathode_r_inner_m=cath_r_in,
        cathode_r_outer_m=cath_r_out,
        cathode_z_start_m=cath_z_start,
        cathode_z_end_m=cath_z_end,
        magnet_rings=tuple(rings),
        radial_cells=radial_cells,
        axial_cells=axial_cells,
        channel_axial_cells=channel_axial_cells,
        plume_axial_cells=plume_axial_cells,
    )


def build_cft_hempt_magnetic_field(
    r_m: np.ndarray,
    z_m: np.ndarray,
    layout: CFTHemptLayout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact ``C^infinity`` divergence-free 3-stage + auxiliary ``(psi, B_r, B_z)``.

    Each axially magnetized permanent magnet ring ``[r_in, r_out] x [z_a, z_b]`` with
    remanence ``B_rem`` is represented exactly by two coaxial cylindrical Amperian
    surface-current sheets ``K_theta = +/- B_rem / mu_0`` integrated via 4-point
    Gauss-Legendre axial quadrature.
    """
    r_grid, z_grid = np.meshgrid(
        np.asarray(r_m, dtype=np.float64),
        np.asarray(z_m, dtype=np.float64),
        indexing="ij",
    )
    psi = np.zeros_like(r_grid, dtype=np.float64)
    b_r = np.zeros_like(r_grid, dtype=np.float64)
    b_z = np.zeros_like(r_grid, dtype=np.float64)

    for ring in layout.magnet_rings:
        r_in_a = ring.get("r_in_a_m", ring["r_in_m"])
        r_in_b = ring.get("r_in_b_m", ring["r_in_m"])
        r_out_a = ring.get("r_out_a_m", ring["r_out_m"])
        r_out_b = ring.get("r_out_b_m", ring["r_out_m"])
        z_a = ring["z_a_m"]
        z_b = ring["z_b_m"]
        b_rem = ring["b_rem_t"]
        tilt_rad = math.radians(float(ring.get("tilt_deg", 0.0)))
        if abs(b_rem) <= 1.0e-12 or z_b <= z_a:
            continue
        m_mag = b_rem / MU_0_H_PER_M
        m_z = m_mag * math.cos(tilt_rad)
        m_r = m_mag * math.sin(tilt_rad)

        half_len = 0.5 * (z_b - z_a)
        mid_z = 0.5 * (z_a + z_b)
        dr_out_dz = (r_out_b - r_out_a) / (z_b - z_a)
        dr_in_dz = (r_in_b - r_in_a) / (z_b - z_a)
        # Exact Amperian bound surface currents K_b ds = (M x n) ds on outer & inner conical faces:
        # Outer: +(m_z + m_r * dr_out/dz) dz; Inner: -(m_z + m_r * dr_in/dz) dz
        for xi, wi in zip(_GL4_NODES, _GL4_WEIGHTS):
            t_frac = 0.5 * (xi + 1.0)
            zq = mid_z + half_len * xi
            dz_w = half_len * wi
            r_oq = r_out_a + t_frac * (r_out_b - r_out_a)
            r_iq = r_in_a + t_frac * (r_in_b - r_in_a)
            iq_out = +(m_z + m_r * dr_out_dz) * dz_w
            iq_in = -(m_z + m_r * dr_in_dz) * dz_w
            if abs(iq_out) > 0.0:
                p_o, br_o, bz_o = _circular_loop_flux_and_field(r_grid, z_grid, r_oq, zq, iq_out)
                psi += p_o
                b_r += br_o
                b_z += bz_o
            if abs(iq_in) > 0.0:
                p_i, br_i, bz_i = _circular_loop_flux_and_field(r_grid, z_grid, r_iq, zq, iq_in)
                psi += p_i
                b_r += br_i
                b_z += bz_i

        # If radial magnetization component m_r != 0 (variable tilt / Halbach canting),
        # integrate exact bound currents on upstream (z_a, +m_r dr) and downstream (z_b, -m_r dr) faces.
        if abs(m_r) > 1.0e-12:
            for z_face, r0_f, r1_f, sign in ((z_a, r_in_a, r_out_a, +1.0), (z_b, r_in_b, r_out_b, -1.0)):
                if r1_f <= r0_f:
                    continue
                half_dr = 0.5 * (r1_f - r0_f)
                mid_r = 0.5 * (r0_f + r1_f)
                for xi, wi in zip(_GL4_NODES, _GL4_WEIGHTS):
                    rq = mid_r + half_dr * xi
                    iq_f = sign * m_r * (half_dr * wi)
                    p_f, br_f, bz_f = _circular_loop_flux_and_field(r_grid, z_grid, rq, z_face, iq_f)
                    psi += p_f
                    b_r += br_f
                    b_z += bz_f

    b_r[0, :] = 0.0

    # Cap non-physical filament spikes strictly at SOLID non-plasma nodes inside
    # the magnet blocks (never touching plasma, cut-cell wall, or plume nodes),
    # so global max(|B|) stability checks reflect the true plasma magnetic field.
    z_pts = np.asarray([p[0] for p in layout.wall_profile_rz_m], dtype=np.float64)
    r_pts = np.asarray([p[1] for p in layout.wall_profile_rz_m], dtype=np.float64)
    r_wall_grid = np.interp(np.clip(z_grid, z_pts[0], z_pts[-1]), z_pts, r_pts)
    dr_g = float(r_m[1] - r_m[0]) if len(r_m) > 1 else 1.0e-3
    dz_g = float(z_m[1] - z_m[0]) if len(z_m) > 1 else 1.0e-3
    plasma_or_wall = (z_grid >= layout.z_exit_m - 0.5 * dz_g) | (r_grid <= r_wall_grid + dr_g)
    b_mag = np.hypot(b_r, b_z)
    b_cap = max(float(np.max(b_mag[plasma_or_wall])) * 1.25, 0.8)
    solid_spike = (~plasma_or_wall) & (b_mag > b_cap)
    if np.any(solid_spike):
        scale = b_cap / np.maximum(b_mag, 1.0e-30)
        b_r = np.where(solid_spike, b_r * scale, b_r)
        b_z = np.where(solid_spike, b_z * scale, b_z)

    return (
        np.ascontiguousarray(psi, dtype=np.float64),
        np.ascontiguousarray(b_r, dtype=np.float64),
        np.ascontiguousarray(b_z, dtype=np.float64),
    )


def _signed_distance_piecewise_channel(
    r_m: np.ndarray,
    z_m: np.ndarray,
    layout: CFTHemptLayout,
) -> np.ndarray:
    """Normalized signed distance to the 4-station ceramic channel + front face."""
    R, Z = np.meshgrid(r_m, z_m, indexing="ij")
    z_pts = np.asarray([p[0] for p in layout.wall_profile_rz_m], dtype=np.float64)
    r_pts = np.asarray([p[1] for p in layout.wall_profile_rz_m], dtype=np.float64)
    r_wall = np.interp(np.clip(Z, z_pts[0], z_pts[-1]), z_pts, r_pts)
    in_ch = Z <= layout.z_exit_m
    d_ch = r_wall - R  # >0 in plasma, <0 in ceramic/body
    d_plume = np.hypot(np.maximum(0.0, R - layout.wall_profile_rz_m[-1][1]), np.maximum(0.0, Z - layout.z_exit_m))
    # Inside plume, distance to front face is Z - z_exit when R > r_exit, else distance to exit lip
    sdf_m = np.where(in_ch, d_ch, np.where(R > layout.wall_profile_rz_m[-1][1], Z - layout.z_exit_m, d_plume))
    scale = max(layout.plume_radius_m, 1.0e-6)
    return (sdf_m / scale).astype(np.float32)


def integrate_steady_trajectory(
    trajectory: list[dict[str, Any]],
    params: dict[str, Any],
    *,
    z_exit_m: float | None = None,
    plume_length_m: float | None = None,
) -> dict[str, float]:
    """First-principles post-ignition steady-state trajectory integrator.

    Eliminates three systematic measurement artifacts using universal conservation laws:
    1. Far-field momentum flux: uses pure right-boundary ``thrust_exit_mn`` once populated
       (falling back to ``thrust_slab_mn`` only if the exit boundary is unpopulated),
       removing the upward-biased ``max(t_slab, t_exit)`` discontinuous switch.
    2. Post-ignition steady window ``[t0, t_end]``: gates on the first crossing of 50% of
       the late-time (final 2.0 us) thrust level, clamped to ``[t_end - 6.0, t_end - 2.0]``
       so breathing-mode runs average over up to 6 us without diluting slow igniters.
    3. Causal ballistic time-of-flight (TOF) phase alignment: pairs far-field ``T_exit``
       over ``[t0, t_end]`` with anode current ``I_a`` over the retarded window
       ``[t0 - tau_plume, t_end - tau_plume]``, where ``tau_plume = L_plume / sqrt(2 e V_a / m_Xe)``
       is the exact parameter-free Xe+ ballistic transit time across the plume.
    """
    t = np.array([float(pt["t_us"]) for pt in trajectory], dtype=np.float64)
    t_exit = np.array([float(pt.get("thrust_exit_mn", pt["thrust_mn"])) for pt in trajectory], dtype=np.float64)
    t_slab = np.array([float(pt.get("thrust_slab_mn", pt["thrust_mn"])) for pt in trajectory], dtype=np.float64)
    ia = np.array([float(pt["anode_current_a"]) for pt in trajectory], dtype=np.float64)
    ib = np.array([float(pt.get("beam_current_a", 0.0)) for pt in trajectory], dtype=np.float64)
    th90 = np.array([float(pt["theta_90_deg"]) for pt in trajectory], dtype=np.float64)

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
        if wsum <= 1.0e-9:
            return float(vals[-1])
        return float(np.dot(vals, ov) / wsum)

    if z_exit_m is None:
        z_exit_m = (
            float(params.get("l_stage1_mm", 15.0))
            + float(params.get("l_stage2_mm", 15.0))
            + float(params.get("l_stage3_mm", 15.0))
        ) * 1.0e-3
    if plume_length_m is None:
        plume_length_m = z_exit_m * (36.0 / 44.0)

    v_anode = float(params["v_anode_v"])
    v_beam = math.sqrt(2.0 * ELEMENTARY_CHARGE_C * max(v_anode, 50.0) / XENON_MASS_KG)
    tau_plume_us = (plume_length_m / v_beam) * 1.0e6

    ia_b = max(0.5, t_end - tau_plume_us)
    ia_a = max(0.0, t0 - tau_plume_us)
    if ia_b <= ia_a + 0.5:
        ia_a = max(0.0, ia_b - max(2.0, t_end - t0))

    thrust_mn = _win_avg(t_series, t0, t_end)
    i_anode_a = max(_win_avg(ia, ia_a, ia_b), 0.05)
    i_beam_a = _win_avg(ib, t0, t_end)
    theta_90_deg = _win_avg(th90, t0, t_end)
    erosion_mm_khr = max(0.0, float(trajectory[-1].get("wall_erosion_mm_khr", 0.0)))

    mdot_kg_s = float(params["mass_flow_sccm"]) * ATOMS_PER_S_PER_SCCM * XENON_MASS_KG
    thrust_n = thrust_mn * 1.0e-3
    anode_isp_s = thrust_n / max(mdot_kg_s * G0_M_S2, 1.0e-12)
    p_anode_w = max(v_anode * i_anode_a, 1.0)
    anode_eff_pct = 100.0 * (thrust_n * thrust_n) / max(2.0 * mdot_kg_s * p_anode_w, 1.0e-12)

    wall_t_mm = float(params.get("wall_thickness_mm", 3.0))
    lifetime_khr = min(100.0, wall_t_mm / erosion_mm_khr) if erosion_mm_khr > 1.0e-9 else 100.0
    lifetime_uncapped_khr = wall_t_mm / max(erosion_mm_khr, 1.0e-6)

    return {
        "thrust_mn": thrust_mn,
        "anode_current_a": i_anode_a,
        "beam_current_a": i_beam_a,
        "anode_power_w": p_anode_w,
        "anode_isp_s": anode_isp_s,
        "anode_efficiency_pct": anode_eff_pct,
        "theta_90_deg": theta_90_deg,
        "wall_erosion_mm_khr": erosion_mm_khr,
        "wall_lifetime_khr": lifetime_khr,
        "wall_lifetime_uncapped_khr": lifetime_uncapped_khr,
        "steady_t0_us": t0,
        "steady_window_us": t_end - t0,
        "tau_plume_us": tau_plume_us,
    }


def _build_surrogate_episode_cft(
    diag: dict[str, Any],
    layout: CFTHemptLayout,
    params: dict[str, Any],
    all_obj: dict[str, float],
    *,
    anode_current_a: float | None = None,
) -> dict[str, np.ndarray]:
    r_m = np.asarray(diag["r_m"], dtype=np.float64)
    z_m = np.asarray(diag["z_m"], dtype=np.float64)
    r_norm = ((r_m - r_m.min()) / max(float(r_m.max() - r_m.min()), 1.0e-9)).astype(np.float32)
    z_norm = ((z_m - z_m.min()) / max(float(z_m.max() - z_m.min()), 1.0e-9)).astype(np.float32)
    # Encode true physical cell metrics normalized to the fixed 48 mm envelope
    dr_1d = np.full_like(r_norm, float(r_m[1] - r_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    dz_1d = np.full_like(z_norm, float(z_m[1] - z_m[0]) / FIXED_PLUME_RADIUS_M, dtype=np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

    plasma_mask = np.asarray(diag["plasma_mask"], dtype=np.float32)
    diel_mask = np.asarray(diag["dielectric_mask"], dtype=np.float32)
    eps_r = np.where(diel_mask > 0.5, float(layout.wall_eps_r), 1.0).astype(np.float32)
    sdf = _signed_distance_piecewise_channel(r_m, z_m, layout)

    br = np.asarray(diag["b_r_t"], dtype=np.float32)
    bz = np.asarray(diag["b_z_t"], dtype=np.float32)
    b_mag = np.hypot(br, bz).astype(np.float32)
    psi = np.asarray(diag["psi"], dtype=np.float32)
    psi_norm = psi / max(float(np.max(np.abs(psi))), 1.0e-12)

    grid_inputs = np.stack(
        [R, Z, DR, DZ, sdf, plasma_mask, eps_r, br, bz, b_mag, psi_norm],
        axis=0,
    ).astype(np.float32)

    phi = np.asarray(diag["phi_v"], dtype=np.float32) * plasma_mask
    log_ne = np.log10(np.maximum(np.asarray(diag["n_e_m3"], dtype=np.float64), 1.0e10)).astype(np.float32) * plasma_mask
    log_ni = np.log10(np.maximum(np.asarray(diag["n_i_m3"], dtype=np.float64), 1.0e10)).astype(np.float32) * plasma_mask
    te = np.asarray(diag["t_e_ev"], dtype=np.float32) * plasma_mask
    v_ir = np.asarray(diag["v_ir_kms"], dtype=np.float32) * plasma_mask
    v_iz = np.asarray(diag["v_iz_kms"], dtype=np.float32) * plasma_mask
    target_fields = np.stack([phi, log_ne, log_ni, te, v_ir, v_iz], axis=0).astype(np.float32)

    global_params = np.array(
        [
            float(params["v_anode_v"]),
            float(params["mass_flow_sccm"]),
            float(params["r_anode_mm"]),
            float(params["r_c1_mm"]),
            float(params["r_c2_mm"]),
            float(params["r_exit_mm"]),
            float(params["l_stage1_mm"]),
            float(params["l_stage2_mm"]),
            float(params["l_stage3_mm"]),
            float(params["wall_thickness_mm"]),
            float(params["wall_eps_r"]),
            float(params["b_rem_m1_t"]),
            float(params["b_rem_m2_t"]),
            float(params["b_rem_m3_t"]),
            float(params["magnet_thick_mm"]),
            float(params["exit_ring_shift_mm"]),
            float(params["aux_magnet_ratio"]),
        ],
        dtype=np.float32,
    )
    target_objectives = np.array(
        [
            float(all_obj["thrust_mn"]),
            float(all_obj["anode_isp_s"]),
            float(all_obj["theta_90_deg"]),
            float(all_obj["wall_erosion_mm_khr"]),
            float(all_obj["anode_efficiency_pct"]),
            float(all_obj["wall_lifetime_khr"]),
        ],
        dtype=np.float32,
    )
    out: dict[str, np.ndarray] = {
        "grid_inputs": grid_inputs,
        "plasma_mask": plasma_mask[None, ...],
        "target_fields": target_fields,
        "global_params": global_params,
        "target_objectives": target_objectives,
    }
    if anode_current_a is not None:
        out["fundamental_objectives"] = np.array(
            [
                float(all_obj["thrust_mn"]),
                float(anode_current_a),
                float(all_obj["theta_90_deg"]),
                float(all_obj["wall_erosion_mm_khr"]),
            ],
            dtype=np.float32,
        )
    return out


def _extract_cft_2d_diagnostics(
    masks: Any,
    state: Any,
    field_map: Any,
    psi: np.ndarray,
    *,
    macro_weight: float,
) -> dict[str, Any]:
    from cft_revival.pic2d import kernels

    grid = masks.grid
    shape = grid.node_shape
    vol = masks.shape_volume_m3
    valid_v = masks.plasma_node & (vol > 0.0)

    def _deposit_species(particles: Any, mass_kg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if particles.count == 0:
            z0 = np.zeros(shape, dtype=np.float64)
            return z0, z0.copy(), z0.copy(), z0.copy()
        w = np.ones(particles.count, dtype=np.float64) if particles.weight_mult is None else particles.weight_mult
        w_sum = kernels.deposit_node_moment(masks, particles, w)
        vr_sum = kernels.deposit_node_moment(masks, particles, w * particles.vr_m_per_s)
        vz_sum = kernels.deposit_node_moment(masks, particles, w * particles.vz_m_per_s)
        v2_sum = kernels.deposit_node_moment(masks, particles, w * particles.speed_squared())
        n_m3 = np.zeros(shape, dtype=np.float64)
        n_m3[valid_v] = w_sum[valid_v] * macro_weight / vol[valid_v]
        has_p = valid_v & (w_sum > 0.0)
        vr_mean = np.zeros(shape, dtype=np.float64)
        vz_mean = np.zeros(shape, dtype=np.float64)
        t_ev = np.zeros(shape, dtype=np.float64)
        vr_mean[has_p] = vr_sum[has_p] / w_sum[has_p]
        vz_mean[has_p] = vz_sum[has_p] / w_sum[has_p]
        v2_mean = np.zeros(shape, dtype=np.float64)
        v2_mean[has_p] = v2_sum[has_p] / w_sum[has_p]
        v_drift2 = vr_mean**2 + vz_mean**2
        t_ev[has_p] = np.maximum(v2_mean[has_p] - v_drift2[has_p], 0.0) * (mass_kg / (3.0 * EV_J))
        return n_m3, vr_mean, vz_mean, t_ev

    n_e_m3, _, _, t_e_ev = _deposit_species(state.electrons, ELECTRON_MASS_KG)
    n_i_m3, v_ir_m_s, v_iz_m_s, _ = _deposit_species(state.ions, XENON_MASS_KG)

    return {
        "r_m": grid.r_m,
        "z_m": grid.z_m,
        "plasma_mask": masks.plasma_node.astype(np.float32),
        "dielectric_mask": masks.dielectric_node.astype(np.float32),
        "b_r_t": field_map.b_r_t,
        "b_z_t": field_map.b_z_t,
        "psi": psi,
        "phi_v": np.asarray(state.phi_v, dtype=np.float64),
        "n_e_m3": n_e_m3,
        "n_i_m3": n_i_m3,
        "t_e_ev": t_e_ev,
        "v_ir_kms": v_ir_m_s * 1.0e-3,
        "v_iz_kms": v_iz_m_s * 1.0e-3,
    }


class CFTHemptMDOProblem:
    """17D Complete-Freedom Yeo & Ogawa Microsatellite CFT / HEMPT MDO Problem."""

    name = "cft_hempt"

    def __init__(self) -> None:
        self.space = DesignSpace(
            name=self.name,
            variables=(
                # Operating (2D) — anode current emerges self-consistently in PIC
                DesignVariable("v_anode_v", 250.0, 750.0, "linear", units="V", description="Anode discharge voltage"),
                DesignVariable("mass_flow_sccm", 2.0, 12.0, "linear", units="sccm", description="Anode xenon propellant flow"),
                # 4-Station Piecewise-Linear Cut-Cell Channel Geometry + Ceramic Wall (9D)
                DesignVariable("r_anode_mm", 5.0, 15.0, "linear", units="mm", description="Channel radius at anode (z = 0)"),
                DesignVariable("r_c1_mm", 5.0, 16.0, "linear", units="mm", description="Channel radius at Cusp 1 (z = L1)"),
                DesignVariable("r_c2_mm", 5.0, 17.0, "linear", units="mm", description="Channel radius at Cusp 2 (z = L1 + L2)"),
                DesignVariable("r_exit_mm", 5.0, 18.0, "linear", units="mm", description="Channel radius at exit plane (z = L1 + L2 + L3)"),
                DesignVariable("l_stage1_mm", 6.0, 18.0, "linear", units="mm", description="Stage 1 axial length (Anode -> C1)"),
                DesignVariable("l_stage2_mm", 6.0, 18.0, "linear", units="mm", description="Stage 2 axial length (C1 -> C2)"),
                DesignVariable("l_stage3_mm", 6.0, 18.0, "linear", units="mm", description="Stage 3 axial length (C2 -> Exit)"),
                DesignVariable("wall_thickness_mm", 1.5, 4.0, "linear", units="mm", description="Ceramic wall thickness (couples lifetime, eps_r & magnet standoff)"),
                DesignVariable("wall_eps_r", scale="choice", choices=(4.5, 9.8), description="Wall ceramic material (4.5 = BN, 9.8 = Al2O3)"),
                # 3-Stage Alternating + Yeo & Ogawa (2022) Auxiliary Magnetic Topology (6D)
                DesignVariable("b_rem_m1_t", 0.60, 1.35, "linear", units="T", description="Stage 1 (+z) permanent magnet ring remanence"),
                DesignVariable("b_rem_m2_t", 0.60, 1.35, "linear", units="T", description="Stage 2 (-z) permanent magnet ring remanence"),
                DesignVariable("b_rem_m3_t", 0.60, 1.35, "linear", units="T", description="Stage 3 (+z) permanent magnet ring remanence"),
                DesignVariable("magnet_thick_mm", 4.0, 10.0, "linear", units="mm", description="Permanent magnet radial thickness (R_out - R_in)"),
                DesignVariable("exit_ring_shift_mm", -4.0, 3.0, "linear", units="mm", description="Axial shift of exit magnet ring M3 relative to exit lip"),
                DesignVariable("aux_magnet_ratio", -0.60, 0.60, "linear", units="ratio", description="Yeo & Ogawa (2022) auxiliary exit shaping magnet ratio vs M3"),
            ),
            objectives=(
                ObjectiveSpec("thrust_mn", "maximize", units="mN", ref_worst=0.5),
                ObjectiveSpec("anode_isp_s", "maximize", units="s", ref_worst=250.0),
                ObjectiveSpec("theta_90_deg", "minimize", units="deg", ref_worst=85.0),
                ObjectiveSpec("wall_erosion_mm_khr", "minimize", units="mm/khr", ref_worst=2.0),
            ),
            constraints=(
                ConstraintSpec("anode_efficiency_pct", lower=5.0, units="%"),
                ConstraintSpec("wall_lifetime_khr", lower=1.0, units="khr"),
            ),
            metadata={
                "thruster": "Microsatellite CFT / HEMPT (Yeo & Ogawa 2022 class, 17D full-freedom)",
                "solver": "PIC2DSimulation (Exact ECsim-MG + Cut-Cell + SCL-SEE + DSMC + Sputtering)",
                "cathode_placement": "Side-mounted outside thruster housing and exhaust plume",
            },
        )
        # Nominal Yeo & Ogawa (2022) microsatellite CFT baseline (~21 mm bore, 34 mm length, 450 V, 5 sccm)
        self.nominal: dict[str, Any] = {
            "v_anode_v": 450.0,
            "mass_flow_sccm": 5.0,
            "r_anode_mm": 10.5,
            "r_c1_mm": 10.5,
            "r_c2_mm": 10.5,
            "r_exit_mm": 13.5,
            "l_stage1_mm": 10.0,
            "l_stage2_mm": 12.0,
            "l_stage3_mm": 12.0,
            "wall_thickness_mm": 2.0,
            "wall_eps_r": 4.5,
            "b_rem_m1_t": 1.08,
            "b_rem_m2_t": 1.08,
            "b_rem_m3_t": 1.08,
            "magnet_thick_mm": 7.0,
            "exit_ring_shift_mm": 0.0,
            "aux_magnet_ratio": 0.0,
        }

    def evaluate(
        self,
        design_id: str,
        params: dict[str, Any],
        *,
        fidelity: str = "tier0",
        device: str = "cuda",
        seed: int = 2022,
    ) -> EvaluationResult:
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

        t0 = time.perf_counter()
        presets: dict[str, dict[str, Any]] = {
            "quick": {
                "nr": 32, "nz_ch": 28, "nz_plume": 20, "steps": 250, "pairs": 8000,
                "dt_s": 8.0e-12, "target_us": None, "min_steps": 250, "max_steps": 250,
                "chunk_us": None, "sync_steps": 50, "series_steps": 250, "mg_cycles": 16, "rtol": 1.0e-9,
            },
            "tier0": {
                "nr": 96, "nz_ch": 68, "nz_plume": 60, "steps": 75000, "pairs": 32000,
                "dt_s": 8.0e-12, "target_us": 0.60, "min_steps": 55000, "max_steps": 85000,
                "chunk_us": None, "sync_steps": 50, "series_steps": 500, "mg_cycles": 16, "rtol": 1.0e-9,
            },
            "tier1": {
                "nr": 96, "nz_ch": 68, "nz_plume": 60, "steps": 1000000, "pairs": 32000,
                "dt_s": 8.0e-12, "target_us": 8.00, "min_steps": 800000, "max_steps": 1400000,
                "chunk_us": 0.50, "sync_steps": 50, "series_steps": 2000, "mg_cycles": 16, "rtol": 1.0e-9,
            },
            "tier1_4us": {
                "nr": 96, "nz_ch": 68, "nz_plume": 60, "steps": 500000, "pairs": 32000,
                "dt_s": 8.0e-12, "target_us": 4.00, "min_steps": 400000, "max_steps": 640000,
                "chunk_us": 0.25, "sync_steps": 50, "series_steps": 1000, "mg_cycles": 16, "rtol": 1.0e-9,
            },
            "tier2": {
                "nr": 96, "nz_ch": 68, "nz_plume": 60, "steps": 1500000, "pairs": 32000,
                "dt_s": 8.0e-12, "target_us": 12.00, "min_steps": 1200000, "max_steps": 2100000,
                "chunk_us": 0.50, "sync_steps": 50, "series_steps": 2000, "mg_cycles": 16, "rtol": 1.0e-9,
            },
            "tier2_16": {
                "nr": 96, "nz_ch": 68, "nz_plume": 60, "steps": 2000000, "pairs": 32000,
                "dt_s": 8.0e-12, "target_us": 16.00, "min_steps": 1600000, "max_steps": 2800000,
                "chunk_us": 0.50, "sync_steps": 50, "series_steps": 2000, "mg_cycles": 16, "rtol": 1.0e-9,
            },
            "tier2_20": {
                "nr": 96, "nz_ch": 68, "nz_plume": 60, "steps": 2500000, "pairs": 32000,
                "dt_s": 8.0e-12, "target_us": 20.00, "min_steps": 2000000, "max_steps": 3500000,
                "chunk_us": 0.50, "sync_steps": 50, "series_steps": 2000, "mg_cycles": 16, "rtol": 1.0e-9,
            },
        }
        pr = dict(presets.get(fidelity, presets["tier0"]))
        # Optional convergence / ablation overrides (underscore-prefixed, outside 17D space)
        if "_study_nr" in params:
            pr["nr"] = int(params["_study_nr"])
        if "_study_nz_ch" in params:
            pr["nz_ch"] = int(params["_study_nz_ch"])
        if "_study_nz_plume" in params:
            pr["nz_plume"] = int(params["_study_nz_plume"])
        if "_study_pairs" in params:
            pr["pairs"] = int(params["_study_pairs"])
        if "_study_target_us" in params:
            pr["target_us"] = float(params["_study_target_us"])
            pr["min_steps"] = 10000
            pr["max_steps"] = 6000000
        if "_study_chunk_us" in params:
            pr["chunk_us"] = float(params["_study_chunk_us"])
        if "_study_dt_ps" in params:
            pr["dt_s"] = float(params["_study_dt_ps"]) * 1.0e-12
        study_semi_implicit_c = float(params.get("_study_semi_implicit_c", 1.0))
        study_max_weight_ratio = float(params.get("_study_max_weight_ratio", 8.0))
        study_force_dt = "_study_dt_ps" in params
        sim: Any = None

        try:
            layout = resolve_cft_hempt_layout(
                params,
                radial_cells=int(pr["nr"]),
                channel_axial_cells=int(pr["nz_ch"]),
                plume_axial_cells=int(pr["nz_plume"]),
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
                provenance={"source": "cft_hempt_amperian_3ring_aux", "n_rings": len(layout.magnet_rings)},
            )

            feed_atoms_s = float(params["mass_flow_sccm"]) * ATOMS_PER_S_PER_SCCM
            mdot_kg_s = feed_atoms_s * XENON_MASS_KG
            feed_a = feed_atoms_s * ELEMENTARY_CHARGE_C
            v_anode = float(params["v_anode_v"])

            # Adaptive Courant-safe electron timestep across the full 17D voltage (250-750 V)
            # and axial stage length (18-54 mm) envelope so tail electrons stay well under CFL < 1.
            v_e_char = math.sqrt(2.0 * ELEMENTARY_CHARGE_C * (v_anode + 50.0) / ELECTRON_MASS_KG)
            dx_min = min(float(grid.dr_m), float(grid.dz_m))
            if study_force_dt:
                dt_s = float(pr["dt_s"])
            else:
                dt_s = min(float(pr["dt_s"]), max(5.0e-12, 0.25 * dx_min / v_e_char))
            series_steps = int(pr["series_steps"])
            sync_steps = int(pr["sync_steps"])
            if pr["target_us"] is not None:
                raw_steps = int(round((float(pr["target_us"]) * 1.0e-6 / dt_s) / float(series_steps))) * series_steps
                n_steps = max(int(pr["min_steps"]), min(int(pr["max_steps"]), raw_steps))
            else:
                n_steps = int(pr["steps"])

            cathode_mode = str(params.get("_study_cathode_mode", "brandt_reservoir"))
            seed_region = str(
                params.get(
                    "_study_seed_region",
                    "channel" if cathode_mode in ("brandt_reservoir", "farfield_boundary", "side_plume_coupled") else "all",
                )
            )
            seed_n0 = float(
                params.get(
                    "_study_seed_n0",
                    2.0e16 if seed_region == "channel" else 4.0e15,
                )
            )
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
            vol_seed = vol_ch if seed_region == "channel" else (vol_ch + vol_plume)
            macro_weight = max((seed_n0 * vol_seed) / float(pr["pairs"]), 1.0e5)

            knudsen_prof = knudsen_profile_per_m3(geom, grid.z_m, feed_atoms_s, 550.0)
            knudsen_peak = float(np.max(knudsen_prof))
            knudsen_mean = float(np.mean(knudsen_prof[: layout.channel_axial_cells + 1]))
            ng_ceil = max(1.5e20, 4.0 * knudsen_peak)
            # Size DSMC neutral macro_weight to target ~40,000 neutral macro-particles
            # regardless of channel volume or mass flow (prevents multi-GB neutral allocations!).
            n_atoms_init_est = max(knudsen_mean * vol_ch, feed_atoms_s * 1.0e-4)
            target_neutral_parts = 12000.0 if fidelity == "quick" else 40000.0
            neutral_macro_weight = max(n_atoms_init_est / target_neutral_parts, float(macro_weight) * 100.0)

            col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True, energy_max_ev=5000.0)
            xs = col_set.load_electron_cross_sections()
            use_cuda = str(device).lower() != "cpu"

            cath_init_a = max(0.25, min(0.80, 0.90 * feed_a))
            if cathode_mode == "brandt_reservoir":
                # Brandt (2016) flush far-field thermal reservoir with inward half-Maxwellian
                # emission and continuity-scaled gain: starts gently at cath_init_a (zero t=0
                # vacuum virtual cathode) and ramps smoothly to gain * I_a of strictly inward
                # (-v_z) cold electrons at z_max so the plume pins cleanly near 0 V.
                cath_gain = float(params.get("_study_continuity_gain", 1.05))
                cath_inward = bool(params.get("_study_cathode_inward_z", True))
                cath_max_a = float(params.get("_study_cathode_max_a", max(15.0, 25.0 * feed_a)))
                cathode_cfg = CathodeConfig(
                    r_inner_m=layout.cathode_r_inner_m,
                    r_outer_m=layout.cathode_r_outer_m,
                    z_start_m=layout.cathode_z_start_m,
                    z_end_m=layout.cathode_z_end_m,
                    electron_temperature_ev=2.0,
                    current_a=cath_init_a,
                    current_rule="continuity",
                    max_current_a=cath_max_a,
                    continuity_relaxation_intervals=2.0,
                    inward_z=cath_inward,
                    continuity_gain=cath_gain,
                )
            elif cathode_mode == "spt100_midplume":
                cath_gain = float(params.get("_study_continuity_gain", 2.0))
                cath_inward = bool(params.get("_study_cathode_inward_z", False))
                cath_max_a = float(params.get("_study_cathode_max_a", max(15.0, 20.0 * feed_a)))
                cathode_cfg = CathodeConfig(
                    r_inner_m=layout.cathode_r_inner_m,
                    r_outer_m=layout.cathode_r_outer_m,
                    z_start_m=layout.cathode_z_start_m,
                    z_end_m=layout.cathode_z_end_m,
                    electron_temperature_ev=2.0,
                    current_a=cath_init_a,
                    current_rule="continuity",
                    max_current_a=cath_max_a,
                    continuity_relaxation_intervals=2.0,
                    inward_z=cath_inward,
                    continuity_gain=cath_gain,
                )
            else:
                if cathode_mode in ("farfield_boundary", "side_plume_coupled"):
                    cath_max_a = max(10.0, 15.0 * feed_a)
                else:
                    cath_max_a = max(3.0, 4.0 * feed_a)
                cathode_cfg = CathodeConfig(
                    r_inner_m=layout.cathode_r_inner_m,
                    r_outer_m=layout.cathode_r_outer_m,
                    z_start_m=layout.cathode_z_start_m,
                    z_end_m=layout.cathode_z_end_m,
                    electron_temperature_ev=3.0,
                    current_a=cath_init_a,
                    current_rule="continuity",
                    max_current_a=cath_max_a,
                    continuity_relaxation_intervals=2.0,
                )

            base_alpha = float(params.get("_study_bohm_alpha", 0.05 if cathode_mode == "brandt_reservoir" else 0.12))
            if "_study_plume_alpha" in params or cathode_mode == "side_plume_coupled":
                plume_alpha = float(params.get("_study_plume_alpha", 0.60))
                z_end_m = layout.z_exit_m + layout.plume_length_m
                z_ramp0 = min(layout.z_exit_m + float(params.get("_study_plume_ramp_start_mm", 8.0)) * 1.0e-3, z_end_m)
                z_ramp1 = min(z_ramp0 + 6.0e-3, z_end_m)
                if cathode_mode == "side_plume_coupled" and "_study_plume_ramp_start_mm" not in params:
                    z_ramp0 = layout.z_exit_m
                    z_ramp1 = min(layout.z_exit_m + 5.0e-3, z_end_m)
                anomalous_cfg = AnomalousCollisionConfig(
                    alpha=base_alpha,
                    model=ANOMALOUS_MODEL_ROTATION,
                    alpha_z_profile=(
                        (0.0, base_alpha),
                        (z_ramp0, base_alpha),
                        (z_ramp1, plume_alpha),
                        (z_end_m, plume_alpha),
                    ),
                )
            else:
                anomalous_cfg = AnomalousCollisionConfig(alpha=base_alpha, model=ANOMALOUS_MODEL_ROTATION)

            use_exact_ecsim = bool(params.get("_study_exact_ecsim", False))
            if use_exact_ecsim:
                field_scheme_cfg = FieldSchemeConfig(
                    gather="ec",
                    semi_implicit_c=0.0,
                    relax_explicit_stability_gates=True,
                    exact_ecsim=True,
                    implicit_theta=float(params.get("_study_implicit_theta", 0.85)),
                    ecsim_solver="mg",
                    shape_order=int(params.get("_study_shape_order", 2)),  # type: ignore[arg-type]
                    pusher_mode="boris",
                )
            else:
                field_scheme_cfg = FieldSchemeConfig(
                    gather="ec",
                    semi_implicit_c=study_semi_implicit_c,
                    relax_explicit_stability_gates=True,
                    exact_ecsim=False,
                    ecsim_solver="mg",
                    shape_order=1,
                    pusher_mode="boris",
                )

            ecdi_mode = str(params.get("_study_ecdi_mode", "spt100"))
            if ecdi_mode == "off":
                local_ecdi_cfg = None
            elif ecdi_mode == "spt100":
                local_ecdi_cfg = LocalECDIConfig(
                    enabled=True,
                    c_ecdi=float(params.get("_study_ecdi_c", 0.22)),
                    mach_saturation=0.5,
                    alpha_min=float(params.get("_study_ecdi_alpha_min", 0.008)),
                    alpha_max=float(params.get("_study_ecdi_alpha_max", 0.16)),
                    cusp_mirror_suppression=1.0,
                    relaxation_factor=0.05,
                    update_interval_steps=10,
                )
            else:
                local_ecdi_cfg = LocalECDIConfig(enabled=True, c_ecdi=2.0, alpha_min=0.10, update_interval_steps=10)

            cfg = PIC2DConfig(
                grid=grid,
                potentials=BoundaryPotentials(anode_v=v_anode, exit_v=0.0),
                dt_s=dt_s,
                macro_weight=float(macro_weight),
                seed=int(seed),
                max_electron_energy_ev=max(400.0, v_anode * 1.5),
                seed_plasma=SeedPlasmaConfig(
                    density_per_m3=seed_n0,
                    electron_temperature_ev=6.0,
                    ion_temperature_ev=0.1,
                    region=seed_region,  # type: ignore[arg-type]
                ),
                mcc=MCCConfig(
                    neutral_density_per_m3=ng_ceil,
                    neutral_temperature_k=550.0,
                    collision_set=col_set,
                ),
                cathode=cathode_cfg,
                anomalous=anomalous_cfg,
                see=SEEConfig(
                    enabled=True,
                    material=layout.wall_material,
                    enforce_space_charge_limit=True,
                    # Campanell et al. (2012) inverse-sheath retarding limit: when a magnetized
                    # cusp wall inverts positive (E . n_inward > 0), cold true secondaries return
                    # to the wall and only the ~25% backscattered/tail fraction escapes,
                    # preventing unphysical +1000 V dielectric wall runaway on 0.50 mm cells.
                    space_charge_limit_yield=0.25,
                ),
                neutrals_spatial=SpatialNeutralConfig(
                    feed_atoms_per_s=feed_atoms_s,
                    macro_weight=float(neutral_macro_weight),
                    substep_steps=50,
                    time_acceleration=20.0,
                    wall_temperature_k=550.0,
                    wall_recycling=True,
                    initial_profile="knudsen",
                    max_ceiling_violation_fraction=5.0e-2,
                    neutral_neutral_collisions=True,
                ),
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
                field_scheme=field_scheme_cfg,
                local_ecdi=local_ecdi_cfg,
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
                    max_weight_ratio=study_max_weight_ratio,
                    velocity_bins_per_axis=2,
                ),
                resampling_interval_steps=2000,
                poisson=PoissonConfig2D(
                    method="device-mg" if use_cuda else "direct",
                    relative_tolerance=float(pr["rtol"]),
                    mg_cycles=int(pr["mg_cycles"]),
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
                series_interval_steps=series_steps,
                runtime_stability_check_steps=max(1000, series_steps),
                device_sync_steps=sync_steps,
                ion_subcycle=8,
                moment_sample_interval=5,
            )

            sim = PIC2DSimulation(
                cfg,
                field_map,
                cross_sections=xs,
                backend="warp-cuda" if use_cuda else "cpu",
                device="cuda:0" if use_cuda else "cpu",
                step_graph=use_cuda,
            )
            mw = float(cfg.macro_weight)
            z_plume = layout.plume_length_m
            slab_z0 = layout.z_exit_m + 0.10 * z_plume
            slab_z1 = layout.z_exit_m + 0.70 * z_plume
            slab_dz = max(slab_z1 - slab_z0, 1.0e-4)

            def _snapshot_metrics(st_cur: Any, prev_snap: dict[str, float] | None) -> dict[str, Any]:
                ions_c = st_cur.ions
                q_c = np.ones(ions_c.count, dtype=np.int32) if ions_c.charge_state is None else np.asarray(ions_c.charge_state, dtype=np.int32)
                w_c = np.ones(ions_c.count, dtype=np.float64) if ions_c.weight_mult is None else np.asarray(ions_c.weight_mult, dtype=np.float64)
                in_sl = (ions_c.z_m >= slab_z0) & (ions_c.z_m <= slab_z1) & (ions_c.vz_m_per_s > 0.0)
                t_slab = 0.0
                ib_a = 0.0
                if np.any(in_sl):
                    vz_s = ions_c.vz_m_per_s[in_sl]
                    ws = w_c[in_sl]
                    qs = q_c[in_sl].astype(np.float64)
                    t_slab = float(XENON_MASS_KG * mw / slab_dz * np.sum(ws * vz_s * vz_s))
                    ib_a = float(ELEMENTARY_CHARGE_C * mw / slab_dz * np.sum(ws * qs * vz_s))
                t_cur = max(float(st_cur.time_s), 1.0e-12)
                cum_c = st_cur.cumulative
                ex_ions_c = float(cum_c.get("exit_ions", 0.0))
                pz_ex_c = float(cum_c.get("pz_exit_ions", 0.0))
                an_e_c = float(cum_c.get("anode_electrons", 0.0))
                an_i_c = float(cum_c.get("anode_ions", 0.0))
                if prev_snap is not None and (t_cur - prev_snap["time_s"]) > 1.0e-12:
                    dt_win = t_cur - prev_snap["time_s"]
                    d_ex_ions = ex_ions_c - prev_snap["exit_ions"]
                    t_exit = max(0.0, (pz_ex_c - prev_snap["pz_exit_ions"]) / dt_win)
                    ia_win = max(((an_e_c - prev_snap["anode_electrons"]) - (an_i_c - prev_snap["anode_ions"])) * ELEMENTARY_CHARGE_C * mw / dt_win, 0.0)
                else:
                    d_ex_ions = ex_ions_c
                    t_exit = max(0.0, pz_ex_c / t_cur)
                    ia_win = max((an_e_c - an_i_c) * ELEMENTARY_CHARGE_C * mw / t_cur, 0.0)
                t_n = t_exit if d_ex_ions >= 20 else t_slab
                ia_a = max(ia_win, ib_a * 1.15, 0.05)
                pa_w = max(v_anode * ia_a, 1.0)
                eta_p = 100.0 * (t_n * t_n) / max(2.0 * mdot_kg_s * pa_w, 1.0e-12)
                plume_mask = (ions_c.z_m > layout.z_exit_m + 0.15 * z_plume) & (ions_c.vz_m_per_s > 0.0)
                if np.any(plume_mask):
                    vp = np.hypot(ions_c.vr_m_per_s[plume_mask], ions_c.vt_m_per_s[plume_mask])
                    ang = np.degrees(np.arctan2(vp, np.maximum(ions_c.vz_m_per_s[plume_mask], 1.0e-30)))
                    pw = w_c[plume_mask] * q_c[plume_mask].astype(np.float64) * ions_c.vz_m_per_s[plume_mask]
                    ord_i = np.argsort(ang)
                    cdf_v = np.cumsum(pw[ord_i]) / max(float(np.sum(pw)), 1.0e-30)
                    th90 = float(ang[ord_i[min(int(np.searchsorted(cdf_v, 0.90)), ord_i.size - 1)]])
                else:
                    th90 = 85.0
                er_cur = 0.0
                lf_cur = 100.0
                sp_cur = sim.erosion_summary()
                if sp_cur is not None:
                    er_cur = max(0.0, float(sp_cur.get("peak_erosion_mm_khr", 0.0)))
                    rl = float(sp_cur.get("lifetime_hr", float("inf")))
                    if math.isfinite(rl) and rl > 0.0:
                        lf_cur = min(100.0, rl / 1000.0)
                    elif er_cur > 1.0e-9:
                        lf_cur = min(100.0, float(params["wall_thickness_mm"]) / er_cur)
                phi_c = np.asarray(st_cur.phi_v, dtype=np.float64)
                return {
                    "t_us": round(t_cur * 1.0e6, 4),
                    "step": int(st_cur.step),
                    "thrust_mn": round(t_n * 1.0e3, 4),
                    "thrust_slab_mn": round(t_slab * 1.0e3, 4),
                    "thrust_exit_mn": round(t_exit * 1.0e3, 4),
                    "anode_isp_s": round(t_n / max(mdot_kg_s * G0_M_S2, 1.0e-12), 2),
                    "anode_current_a": round(ia_a, 4),
                    "beam_current_a": round(ib_a, 4),
                    "anode_efficiency_pct": round(eta_p, 4),
                    "theta_90_deg": round(th90, 3),
                    "wall_erosion_mm_khr": round(er_cur, 5),
                    "wall_lifetime_khr": round(lf_cur, 3),
                    "phi_min_v": round(float(phi_c.min()), 2),
                    "phi_max_v": round(float(phi_c.max()), 2),
                    "ne_count": int(st_cur.electrons.count),
                    "ni_count": int(st_cur.ions.count),
                    "_raw": {
                        "time_s": t_cur,
                        "exit_ions": ex_ions_c,
                        "pz_exit_ions": pz_ex_c,
                        "anode_electrons": an_e_c,
                        "anode_ions": an_i_c,
                        "thrust_n": t_n,
                    },
                }

            trajectory: list[dict[str, Any]] = []
            chunk_us = pr.get("chunk_us")
            window_avg_fields = bool(params.get("_study_window_avg_fields", cathode_mode in ("brandt_reservoir", "spt100_midplume")))
            win_reset_done = False
            if chunk_us is not None:
                chunk_steps = max(
                    series_steps,
                    int(round((float(chunk_us) * 1.0e-6 / dt_s) / float(series_steps))) * series_steps,
                )
                done_steps = 0
                prev_raw: dict[str, float] | None = None
                state: Any = None
                while done_steps < n_steps:
                    if window_avg_fields and (not win_reset_done) and (n_steps - done_steps <= 2 * chunk_steps):
                        sim.backend.reset_diagnostics()
                        win_reset_done = True
                    step_this = min(chunk_steps, n_steps - done_steps)
                    state = sim.run(steps=step_this, accumulate_from_step=(0 if win_reset_done else None))
                    done_steps += step_this
                    snap = _snapshot_metrics(state, prev_raw)
                    prev_raw = snap.pop("_raw")
                    trajectory.append(snap)
                    phi_hi_lim = max(2.2 * v_anode + 400.0, 1800.0)
                    phi_lo_lim = -(0.5 * v_anode + 250.0)
                    if snap["phi_max_v"] > phi_hi_lim or snap["phi_min_v"] < phi_lo_lim:
                        raise RuntimeError(
                            f"Potential stability guard tripped at t={snap['t_us']:.3f} us: "
                            f"phi=[{snap['phi_min_v']:.1f}, {snap['phi_max_v']:.1f}] V "
                            f"(bounds=[{phi_lo_lim:.0f}, {phi_hi_lim:.0f}] V)"
                        )
            else:
                if window_avg_fields and n_steps >= 4:
                    acc_start = int(round(0.75 * n_steps))
                    sim.backend.reset_diagnostics()
                    win_reset_done = True
                    state = sim.run(steps=n_steps, accumulate_from_step=acc_start)
                else:
                    state = sim.run(steps=n_steps)

            diag = _extract_cft_2d_diagnostics(
                sim.masks,
                state,
                field_map,
                psi,
                macro_weight=mw,
            )
            if window_avg_fields and win_reset_done:
                wdiag = sim.diagnostic_arrays()
                if "phi_v" in wdiag and np.all(np.isfinite(wdiag["phi_v"])):
                    diag["phi_v"] = np.asarray(wdiag["phi_v"], dtype=np.float64)
                if "n_e_per_m3" in wdiag and np.all(np.isfinite(wdiag["n_e_per_m3"])):
                    diag["n_e_m3"] = np.asarray(wdiag["n_e_per_m3"], dtype=np.float64)
                if "n_i_per_m3" in wdiag and np.all(np.isfinite(wdiag["n_i_per_m3"])):
                    diag["n_i_m3"] = np.asarray(wdiag["n_i_per_m3"], dtype=np.float64)
                if "t_e_ev" in wdiag and np.all(np.isfinite(wdiag["t_e_ev"])):
                    diag["t_e_ev"] = np.asarray(wdiag["t_e_ev"], dtype=np.float64)

            # For multi-microsecond tier1/tier2 runs, integrate pure far-field T_exit over the
            # post-ignition steady window paired with ballistic TOF-aligned anode current I_a.
            if len(trajectory) >= 4:
                steady = integrate_steady_trajectory(
                    trajectory,
                    params,
                    z_exit_m=layout.z_exit_m,
                    plume_length_m=layout.plume_length_m,
                )
                thrust_mn = steady["thrust_mn"]
                thrust_n = thrust_mn * 1.0e-3
                anode_isp_s = steady["anode_isp_s"]
                i_anode_a = steady["anode_current_a"]
                i_beam_a = steady["beam_current_a"]
                p_anode_w = steady["anode_power_w"]
                anode_eff_pct = steady["anode_efficiency_pct"]
                theta_90_deg = steady["theta_90_deg"]
                erosion_mm_khr = steady["wall_erosion_mm_khr"]
                lifetime_khr = steady["wall_lifetime_khr"]
            else:
                # Extract plume thrust, beam current, anode Isp, efficiency, and theta_90 divergence
                ions = state.ions
                q_arr = np.ones(ions.count, dtype=np.int32) if ions.charge_state is None else np.asarray(ions.charge_state, dtype=np.int32)
                w_i = np.ones(ions.count, dtype=np.float64) if ions.weight_mult is None else np.asarray(ions.weight_mult, dtype=np.float64)

                in_slab = (ions.z_m >= slab_z0) & (ions.z_m <= slab_z1) & (ions.vz_m_per_s > 0.0)

                thrust_slab_n = 0.0
                i_beam_a = 0.0
                if np.any(in_slab):
                    vz_s = ions.vz_m_per_s[in_slab]
                    ws = w_i[in_slab]
                    qs = q_arr[in_slab].astype(np.float64)
                    thrust_slab_n = float(XENON_MASS_KG * mw / slab_dz * np.sum(ws * vz_s * vz_s))
                    i_beam_a = float(ELEMENTARY_CHARGE_C * mw / slab_dz * np.sum(ws * qs * vz_s))

                elapsed_s = max(float(state.time_s), 1.0e-12)
                cum = state.cumulative
                exit_ions_cum = float(cum.get("exit_ions", 0.0))
                thrust_exit_n = float(cum.get("pz_exit_ions", 0.0)) / elapsed_s
                thrust_n = max(thrust_slab_n, thrust_exit_n) if exit_ions_cum >= 20 else thrust_slab_n

                # Fallback Eulerian plume exit plane integral if plume slab is still filling (e.g. --quick)
                if thrust_n <= 0.0:
                    n_i = diag["n_i_m3"]
                    v_iz = diag["v_iz_kms"] * 1.0e3
                    r_m = diag["r_m"]
                    j_ex = min(n_i.shape[1] - 2, layout.channel_axial_cells + max(2, layout.plume_axial_cells // 4))
                    d_area = 2.0 * math.pi * r_m * grid.dr_m
                    flux_i = np.maximum(n_i[:, j_ex] * np.maximum(v_iz[:, j_ex], 0.0), 0.0) * d_area
                    thrust_n = float(np.sum(flux_i * XENON_MASS_KG * np.maximum(v_iz[:, j_ex], 0.0)))
                    i_beam_a = max(i_beam_a, float(np.sum(flux_i) * ELEMENTARY_CHARGE_C))

                thrust_mn = thrust_n * 1.0e3
                anode_isp_s = thrust_n / max(mdot_kg_s * G0_M_S2, 1.0e-12)

                i_anode_cum = max(
                    (float(cum.get("anode_electrons", 0.0)) - float(cum.get("anode_ions", 0.0)))
                    * ELEMENTARY_CHARGE_C * mw / elapsed_s,
                    0.0,
                )
                i_anode_a = max(i_anode_cum, i_beam_a * 1.15, 0.05)
                p_anode_w = max(v_anode * i_anode_a, 1.0)
                anode_eff_pct = min(99.0, 100.0 * (thrust_n * thrust_n) / max(2.0 * mdot_kg_s * p_anode_w, 1.0e-12))

                # Plume 90%-current divergence half-angle theta_90
                plume_m = (ions.z_m > layout.z_exit_m + 0.15 * z_plume) & (ions.vz_m_per_s > 0.0)
                if np.any(plume_m):
                    v_perp = np.hypot(ions.vr_m_per_s[plume_m], ions.vt_m_per_s[plume_m])
                    pm_ang = np.degrees(np.arctan2(v_perp, np.maximum(ions.vz_m_per_s[plume_m], 1.0e-30)))
                    pm_w = w_i[plume_m] * q_arr[plume_m].astype(np.float64) * ions.vz_m_per_s[plume_m]
                    order = np.argsort(pm_ang)
                    cdf = np.cumsum(pm_w[order]) / max(float(np.sum(pm_w)), 1.0e-30)
                    idx90 = int(np.searchsorted(cdf, 0.90))
                    theta_90_deg = float(pm_ang[order[min(idx90, order.size - 1)]])
                else:
                    theta_90_deg = 85.0

                # Ceramic wall sputter erosion rate & breakthrough lifetime (coupled to wall_thickness_mm!)
                erosion_mm_khr = 0.0
                lifetime_khr = 100.0
                sput_sum = sim.erosion_summary()
                if sput_sum is not None:
                    erosion_mm_khr = max(0.0, float(sput_sum.get("peak_erosion_mm_khr", 0.0)))
                    raw_life_hr = float(sput_sum.get("lifetime_hr", float("inf")))
                    if math.isfinite(raw_life_hr) and raw_life_hr > 0.0:
                        lifetime_khr = min(100.0, raw_life_hr / 1000.0)
                    elif erosion_mm_khr > 1.0e-9:
                        lifetime_khr = min(100.0, float(params["wall_thickness_mm"]) / erosion_mm_khr)

            all_obj = {
                "thrust_mn": thrust_mn,
                "anode_isp_s": anode_isp_s,
                "theta_90_deg": theta_90_deg,
                "wall_erosion_mm_khr": erosion_mm_khr,
                "anode_efficiency_pct": anode_eff_pct,
                "wall_lifetime_khr": lifetime_khr,
            }
            constraints = {
                "anode_efficiency_pct": anode_eff_pct,
                "wall_lifetime_khr": lifetime_khr,
            }
            cv = self.space.total_constraint_violation(constraints)
            episode = _build_surrogate_episode_cft(diag, layout, params, all_obj, anode_current_a=i_anode_a)

            diag_out: dict[str, Any] = {
                "steps": n_steps,
                "dt_ps": round(dt_s * 1.0e12, 3),
                "time_us": float(state.time_s) * 1.0e6,
                "anode_current_a": i_anode_a,
                "beam_current_a": i_beam_a,
                "anode_power_w": p_anode_w,
                "cathode_r_mm": [round(layout.cathode_r_inner_m * 1e3, 2), round(layout.cathode_r_outer_m * 1e3, 2)],
                "cathode_z_mm": [round(layout.cathode_z_start_m * 1e3, 2), round(layout.cathode_z_end_m * 1e3, 2)],
                "peak_axis_b_t": float(np.max(np.abs(b_z[0, :]))),
            }
            if trajectory:
                diag_out["trajectory"] = trajectory

            return EvaluationResult(
                design_id=design_id,
                problem=self.name,
                fidelity=fidelity,
                params=dict(params),
                objectives={
                    "thrust_mn": thrust_mn,
                    "anode_isp_s": anode_isp_s,
                    "theta_90_deg": theta_90_deg,
                    "wall_erosion_mm_khr": erosion_mm_khr,
                },
                constraints=constraints,
                constraint_violation=cv,
                feasible=(cv <= 0.0),
                wall_time_s=time.perf_counter() - t0,
                device="cuda:0" if use_cuda else "cpu",
                status="ok",
                surrogate_episode=episode,
                diagnostics=diag_out,
            )
        except Exception as exc:
            return EvaluationResult(
                design_id=design_id,
                problem=self.name,
                fidelity=fidelity,
                params=dict(params),
                objectives={},
                constraints={},
                constraint_violation=1.0e6,
                feasible=False,
                wall_time_s=time.perf_counter() - t0,
                device=device,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if sim is not None:
                del sim
            if str(device).lower() != "cpu":
                try:
                    import gc
                    import warp as wp

                    gc.collect()
                    wp.synchronize()
                except Exception:
                    pass


class CFTHempt27DMDOProblem(CFTHemptMDOProblem):
    """27D Free-Magnet Beveled/Halbach Frustum CFT/HEMPT MDO Problem.

    Incorporates every lesson from Wave 0 & our 16 us channel-length / convergence studies:
      * Stage lengths shifted to [8, 22] mm (L in [24, 66] mm) — eliminates non-igniting
        18 mm dead zone while exploring past the 54 mm peak!
      * 6 independent per-stage inner-bevel radial standoffs (m{1,2,3}_dr_in_{a,b}_mm in
        [0.5, 8.0] mm) enabling arbitrary conical/45-deg beveled Sm2Co17 frustums with
        zero ceramic interference and >=3.0 mm grindable thickness.
      * 4 independent magnetization tilt angles (mag_tilt_m{1,2,3}_deg in [-45, +45] deg,
        mag_tilt_aux_deg in [-90, +90] deg) for full Halbach / canted magnetic topologies.
      * Length-adaptive steady-state horizon in tier1: t_target(L) = clamp(4 + 0.20*L_mm, 8, 16) us.
      * Hardened c=1.0, wr=8, mg_cycles=16, sync_steps=50, 5 keV ion-MCC, and identical
        11-channel 2D episode schema so 17D and 27D episodes train one unified 20k neural operator!
    """

    name = "cft_hempt_27d"

    def __init__(self) -> None:
        super().__init__()
        self.space = DesignSpace(
            name=self.name,
            variables=(
                # Operating (2D)
                DesignVariable("v_anode_v", 250.0, 750.0, "linear", units="V", description="Anode discharge voltage"),
                DesignVariable("mass_flow_sccm", 2.0, 12.0, "linear", units="sccm", description="Anode xenon propellant flow"),
                # 4-Station Cut-Cell Bore & Longer Channel Range (9D: L in [24, 66] mm!)
                DesignVariable("r_anode_mm", 5.0, 15.0, "linear", units="mm", description="Channel radius at anode (z = 0)"),
                DesignVariable("r_c1_mm", 5.0, 16.0, "linear", units="mm", description="Channel radius at Cusp 1 (z = L1)"),
                DesignVariable("r_c2_mm", 5.0, 17.0, "linear", units="mm", description="Channel radius at Cusp 2 (z = L1 + L2)"),
                DesignVariable("r_exit_mm", 5.0, 18.0, "linear", units="mm", description="Channel radius at exit plane (z = L1 + L2 + L3)"),
                DesignVariable("l_stage1_mm", 8.0, 22.0, "linear", units="mm", description="Stage 1 axial length (Anode -> C1)"),
                DesignVariable("l_stage2_mm", 8.0, 22.0, "linear", units="mm", description="Stage 2 axial length (C1 -> C2)"),
                DesignVariable("l_stage3_mm", 8.0, 22.0, "linear", units="mm", description="Stage 3 axial length (C2 -> Exit)"),
                DesignVariable("wall_thickness_mm", 1.5, 4.0, "linear", units="mm", description="Ceramic wall thickness"),
                DesignVariable("wall_eps_r", scale="choice", choices=(4.5, 9.8), description="Wall ceramic (4.5 = BN, 9.8 = Al2O3)"),
                # Base 3-Stage + Aux Magnetics (6D)
                DesignVariable("b_rem_m1_t", 0.60, 1.35, "linear", units="T", description="Stage 1 (+z) magnet remanence"),
                DesignVariable("b_rem_m2_t", 0.60, 1.35, "linear", units="T", description="Stage 2 (-z) magnet remanence"),
                DesignVariable("b_rem_m3_t", 0.60, 1.35, "linear", units="T", description="Stage 3 (+z) magnet remanence"),
                DesignVariable("magnet_thick_mm", 4.0, 10.0, "linear", units="mm", description="Magnet radial thickness"),
                DesignVariable("exit_ring_shift_mm", -4.0, 3.0, "linear", units="mm", description="Exit ring M3 axial shift"),
                DesignVariable("aux_magnet_ratio", -0.60, 0.60, "linear", units="ratio", description="Yeo-Ogawa auxiliary exit magnet ratio"),
                # NEW 10D Free Beveled/Conical Inner Radii + Variable Magnetization Tilt Angles (Halbach)
                DesignVariable("m1_dr_in_a_mm", 0.5, 8.0, "linear", units="mm", description="M1 upstream radial standoff outside ceramic"),
                DesignVariable("m1_dr_in_b_mm", 0.5, 8.0, "linear", units="mm", description="M1 downstream radial standoff outside ceramic"),
                DesignVariable("m2_dr_in_a_mm", 0.5, 8.0, "linear", units="mm", description="M2 upstream radial standoff outside ceramic"),
                DesignVariable("m2_dr_in_b_mm", 0.5, 8.0, "linear", units="mm", description="M2 downstream radial standoff outside ceramic"),
                DesignVariable("m3_dr_in_a_mm", 0.5, 8.0, "linear", units="mm", description="M3 upstream radial standoff outside ceramic"),
                DesignVariable("m3_dr_in_b_mm", 0.5, 8.0, "linear", units="mm", description="M3 downstream radial standoff outside ceramic"),
                DesignVariable("mag_tilt_m1_deg", -45.0, 45.0, "linear", units="deg", description="M1 magnetization canting tilt angle"),
                DesignVariable("mag_tilt_m2_deg", -45.0, 45.0, "linear", units="deg", description="M2 magnetization canting tilt angle"),
                DesignVariable("mag_tilt_m3_deg", -45.0, 45.0, "linear", units="deg", description="M3 magnetization canting tilt angle"),
                DesignVariable("mag_tilt_aux_deg", -90.0, 90.0, "linear", units="deg", description="Auxiliary exit magnet tilt angle"),
            ),
            objectives=self.space.objectives,
            constraints=self.space.constraints,
            metadata={
                "thruster": "27D Free-Magnet Beveled/Halbach Frustum CFT/HEMPT (L in [24, 66] mm)",
                "solver": "Hardened PIC2DSimulation (c=1.0, wr=8, mg=16, Cut-Cell + SCL-SEE + DSMC + 5keV Ion-MCC)",
            },
        )
        self.nominal = {
            **self.nominal,
            "l_stage1_mm": 14.0,
            "l_stage2_mm": 14.0,
            "l_stage3_mm": 14.0,
            "wall_eps_r": 9.8,
            "aux_magnet_ratio": 0.30,
            "m1_dr_in_a_mm": 0.5,
            "m1_dr_in_b_mm": 0.5,
            "m2_dr_in_a_mm": 0.5,
            "m2_dr_in_b_mm": 0.5,
            "m3_dr_in_a_mm": 0.5,
            "m3_dr_in_b_mm": 0.5,
            "mag_tilt_m1_deg": 0.0,
            "mag_tilt_m2_deg": 0.0,
            "mag_tilt_m3_deg": 0.0,
            "mag_tilt_aux_deg": 0.0,
        }

    def evaluate(
        self,
        design_id: str,
        params: dict[str, Any],
        *,
        fidelity: str = "tier0",
        device: str = "cuda",
        seed: int = 2022,
    ) -> EvaluationResult:
        eval_params = dict(params)
        # Length-adaptive steady-state horizon for tier1 so long 48-66 mm channels ALWAYS reach steady state!
        if fidelity == "tier1" and "_study_target_us" not in eval_params:
            l_tot = (
                float(eval_params["l_stage1_mm"])
                + float(eval_params["l_stage2_mm"])
                + float(eval_params["l_stage3_mm"])
            )
            eval_params["_study_target_us"] = round(max(8.0, min(16.0, 4.0 + 0.20 * l_tot)), 2)
        return super().evaluate(design_id, eval_params, fidelity=fidelity, device=device, seed=seed)
