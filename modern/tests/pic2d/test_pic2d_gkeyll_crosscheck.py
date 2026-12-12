"""Automated verification tests for the GraPHIC vs. Gkeyll continuum-Vlasov cross-check suite.

Verifies all three published Gkeyll DG Vlasov-Poisson benchmarks against GraPHIC's
kinetic PIC solvers in fast deterministic mode (< 15 s on CPU):
  1. Cagas et al. (2017) 1D1V Hydrogen kinetic plasma sheath (m_i/m_e = 1836)
  2. Juno et al. (2018) 1D1V collisionless two-stream instability (Exact ECsim vs Explicit)
  3. Juno et al. (2018) 1D1V weakly damped linear Landau damping & 1/sqrt(N_p) PIC noise floor
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "modern" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_paper_gkeyll_crosscheck as gk  # noqa: E402


def test_exact_kinetic_dispersion_roots() -> None:
    """Faddeeva kinetic dispersion roots match published Gkeyll analytical values."""
    omega_ld, gamma_ld = gk.exact_landau_dispersion_root(0.5)
    assert math.isclose(omega_ld, 1.4156618886, abs_tol=1.0e-5)
    assert math.isclose(gamma_ld, -0.1533594669, abs_tol=1.0e-5)

    omega_ts, gamma_ts = gk.exact_two_stream_dispersion_root(v0_over_vth=5.0, k_v0_over_wpe=0.5)
    assert abs(omega_ts) < 1.0e-10
    assert math.isclose(gamma_ts, 0.3199435094, abs_tol=1.0e-5)


def test_graphic_core_solver_parity() -> None:
    """1D planar projection matches GraPHIC Poisson2D(method='direct') and ExactECsimSolver2D."""
    par = gk.verify_graphic_core_parity(nz=32)
    assert par["parity_verified"] is True
    assert par["poisson2d_vs_thomas1d_rel_diff"] < 1.0e-12
    assert par["boris_push_vs_nonrel_rel_diff_at_1ev"] < 1.0e-4
    if par["exact_ecsim_2d_10step_max_rel_energy_drift"] is not None:
        assert par["exact_ecsim_2d_10step_max_rel_energy_drift"] < 1.0e-11


def test_cagas2017_hydrogen_sheath_quick() -> None:
    """Cagas et al. (2017) Hydrogen sheath: potential drop, Bohm crossing, quasineutrality, wall f_e cutoff."""
    res = gk.run_benchmark_sheath(quick=True, seed=12345)
    params = res["params"]
    m = res["metrics"]

    # Non-negotiable physical invariants: real H+ mass ratio, zero artificial permittivity scaling
    assert params["mass_ratio_mi_me"] == 1836.0
    assert params["epsilon_0_scaling"] == 1.0
    assert m["poisson2d_parity_rel_diff"] < 1.0e-12

    # Wall-to-center potential drop matches Emmert/Cagas kinetic H+ range (~2.8-3.3 T_e/e)
    assert 2.6 <= m["e_dphi_over_te_center"] <= 3.6, f"Unexpected e*dphi/Te(0)={m['e_dphi_over_te_center']}"

    # Ambipolar flux balance & core quasineutrality
    assert 0.85 <= m["ambipolar_loss_ratio_e_over_i"] <= 1.15
    assert m["core_quasineutrality_err_pct"] < 3.0

    # Bohm criterion: ions approach/exceed c_s entering the sheath and are supersonic at the wall
    assert m["ui_over_cs_kin_at_sheath_edge"] >= 0.85
    assert m["ui_over_cs_kin_at_wall"] >= 1.20
    assert 0.0 < m["sheath_thickness_ld"] < params["half_width_ld"] * 0.5

    # Truncated-Maxwellian electron VDF near the wall (empty returning loss cone v < -v_cut)
    assert m["wall_probe_v_cut_over_vte0"] > 0.8
    assert m["wall_vdf_frac_returning_below_minus_vcut"] < 0.02
    assert m["wall_vdf_loss_cone_asymmetry"] > 4.0


def test_juno2018_two_stream_ecsim_vs_explicit_quick() -> None:
    """Juno et al. (2018) two-stream: exact growth rate, vortex saturation, Exact ECsim |dE/E0| < 1e-11."""
    res = gk.run_benchmark_two_stream(quick=True)
    assert res["params"]["epsilon_0_scaling"] == 1.0

    ecsim = res["exact_ecsim"]
    explicit = res["explicit_leapfrog"]

    # Growth rates match exact kinetic dispersion / Gkeyll DG within 3%
    assert ecsim["gamma_rel_err_pct"] < 3.0, f"ECsim growth err={ecsim['gamma_rel_err_pct']:.2f}%"
    assert explicit["gamma_rel_err_pct"] < 3.0, f"Explicit growth err={explicit['gamma_rel_err_pct']:.2f}%"

    # Exact ECsim conserves total energy to machine precision (< 1e-11), beating explicit by orders of magnitude
    assert ecsim["max_rel_energy_drift"] < 1.0e-11
    assert ecsim["max_rel_energy_drift"] < explicit["max_rel_energy_drift"] * 1.0e-6

    # Nonlinear saturation peak and phase-space vortex recorded
    assert 0.08 < ecsim["peak_ef_over_etot0"] < 0.25
    assert 0.08 < explicit["peak_ef_over_etot0"] < 0.25
    assert "phase_space" in ecsim and len(ecsim["phase_space"]["counts"]) > 10


def test_juno2018_landau_damping_and_noise_floor_quick() -> None:
    """Juno et al. (2018) Landau damping (k*lD=0.5): omega_r, gamma_L, and 1/sqrt(N_p) PIC noise floor."""
    res = gk.run_benchmark_landau(quick=True)
    assert res["params"]["k_lambda_d"] == 0.5
    assert res["params"]["epsilon_0_scaling"] == 1.0

    sob = res["sobol_pic"]
    # Oscillation frequency and damping rate match exact / Gkeyll DG reference
    assert sob["omega_r_rel_err_pct"] < 2.5, f"omega_r err={sob['omega_r_rel_err_pct']:.2f}%"
    assert sob["gamma_l_rel_err_pct"] < 12.0, f"gamma_L err={sob['gamma_l_rel_err_pct']:.2f}%"

    # Standard Monte Carlo PIC thermal noise floor drops monotonically with N_p (~ N_p^{-1/2})
    mc = res["mc_noise_floor_sweep"]
    assert len(mc) >= 3
    assert mc[0]["noise_floor_over_e0"] > mc[-1]["noise_floor_over_e0"] * 1.8
    assert -0.75 <= res["mc_noise_floor_scaling_exponent"] <= -0.25


if __name__ == "__main__":
    import time

    tests = [
        test_exact_kinetic_dispersion_roots,
        test_graphic_core_solver_parity,
        test_cagas2017_hydrogen_sheath_quick,
        test_juno2018_two_stream_ecsim_vs_explicit_quick,
        test_juno2018_landau_damping_and_noise_floor_quick,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(f"ALL {len(tests)} TESTS PASSED in {time.perf_counter() - t0:.2f}s")
