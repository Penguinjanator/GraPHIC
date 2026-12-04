"""Regression tests for Stage 5 high-voltage / high-density PIC-MCC hardening.

Covers the four failure modes surfaced during the 10,000-design 17D CFT/HEMPT
H100 MDO campaign and the permanent fixes merged into the core engine:
  1. Pre-sync birth-bound cap in ``WarpBackend._projected_bound`` at large
     ``device_sync_steps`` (prevents exponential int32/VRAM overflow on cold starts).
  2. Extended 5 keV ion-neutral MCC table range so Xe3+ accelerated across
     750 V (2,250 eV) never clips the legacy 2,000 eV ceiling.
  3. Hobbs-Wesson space-charge-limited SEE yield clamp configuration for
     low-permittivity BN walls under high-voltage discharge.
  4. Hardened Brackbill-Forslund (``semi_implicit_c=1.0, max_weight_ratio=8.0``)
     end-to-end step on the Wave 0 hardest torture corner (``w00_d5438``:
     749 V, 11.95 sccm, BN ceramic wall) with finite bounded potentials.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cft_revival.pic2d.ion_mcc import IonNeutralCrossSections
from cft_revival.pic2d.mcc import UniformSigmaTable
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.warp_backend import WarpBackend


def test_projected_bound_caps_exponential_cold_start_growth() -> None:
    """Large device_sync_steps (e.g. 250) must never compound past int32/VRAM before first obs."""
    fake_e = SimpleNamespace(bound=16_384)
    fake_i = SimpleNamespace(bound=16_384)
    dummy = SimpleNamespace(
        emission_enabled=True,
        max_inject_per_step=128,
        species={"e": fake_e, "i": fake_i},
        config=SimpleNamespace(ion_subcycle=10),
        ionization_probability=0.05,
        mcc=object(),
        multispecies=SimpleNamespace(direct_probability=0.02),
        see_active=True,
        _has_obs_growth=False,
        step_graph=True,
        _obs_e_growth=0,
        _obs_i_growth=0,
    )
    bound_250 = WarpBackend._projected_bound(dummy, fake_e, True, 250)
    # Without the steps > 64 cap, 250 compounding steps overflows int32 (> 2^31)!
    assert bound_250 < 500_000
    assert bound_250 >= fake_e.bound + 65_536


def test_ion_mcc_5kev_table_handles_xe3_at_750v() -> None:
    """Xe3+ accelerated across a 750 V anode drop reaches 2,250 eV > legacy 2,000 eV cap."""
    spec_path = Path(__file__).resolve().parents[2] / "spec" / "pic2d" / "xenon-ion-neutral-cross-sections-v1.json"
    cs = IonNeutralCrossSections.from_file(spec_path)
    table = UniformSigmaTable.build(cs, energy_step_ev=0.5, energy_max_ev=5000.0)  # type: ignore[arg-type]
    assert table.energy_max_ev == pytest.approx(5000.0)
    # Verify finite positive CEX cross sections up through 4,500 eV (covers 750 V Xe3+ = 2,250 eV)
    for e_ev in (1.0, 300.0, 2250.0, 4500.0):
        idx = min(int(round(e_ev / table.energy_step_ev)), table.table_m2.shape[1] - 1)
        sig_cex = float(table.table_m2[0, idx])
        sig_mex = float(table.table_m2[1, idx])
        assert math.isfinite(sig_cex) and sig_cex > 0.0
        assert math.isfinite(sig_mex) and sig_mex >= 0.0


def test_see_config_supports_bn_inverse_sheath_scl_clamp() -> None:
    """SEEConfig exposes explicit Hobbs-Wesson space-charge-limited yield clamping."""
    cfg = SEEConfig(
        enabled=True,
        material="BN",
        enforce_space_charge_limit=True,
        space_charge_limit_yield=0.25,
    )
    assert cfg.enabled is True
    assert cfg.enforce_space_charge_limit is True
    assert cfg.space_charge_limit_yield == pytest.approx(0.25)


def test_hardened_torture_corner_749v_12sccm_bn_step() -> None:
    """Wave 0 torture corner (749 V, 11.95 sccm, BN) runs cleanly under hardened c=1.0, wr=8."""
    import sys

    mdo_root = Path(__file__).resolve().parents[3] / "MDO"
    if str(mdo_root) not in sys.path:
        sys.path.insert(0, str(mdo_root))

    from problems.registry import get_problem

    prob = get_problem("cft_hempt")
    torture_params = dict(prob.nominal)
    torture_params.update(
        {
            "v_anode_v": 749.0,
            "mass_flow_sccm": 11.95,
            "wall_eps_r": 4.5,  # BN
            "l_stage1_mm": 14.0,
            "l_stage2_mm": 14.0,
            "l_stage3_mm": 14.0,
            "r_anode_mm": 6.5,
            "r_c1_mm": 11.0,
            "r_c2_mm": 7.5,
            "r_exit_mm": 13.5,
        }
    )
    res = prob.evaluate(
        "torture_d5438_unit",
        torture_params,
        fidelity="quick",
        device="cpu",
        seed=5438,
    )
    assert res.status == "ok", f"Hardened torture corner failed: {res.error}"
    assert res.surrogate_episode is not None
    phi = res.surrogate_episode["target_fields"][0]
    assert np.all(np.isfinite(phi))
    assert float(np.max(np.abs(phi))) < 5000.0
