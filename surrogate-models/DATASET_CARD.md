---
license: mit
task_categories:
  - other
tags:
  - plasma-physics
  - electric-propulsion
  - pic-mcc
  - neural-operator
  - surrogate-modeling
  - hall-thruster
  - hempt
  - cusped-field-thruster
pretty_name: GraPHIC Clean v2 Stage 4A Multi-Voltage Kinetic Thruster Foundation Corpus & v3 Surrogates
size_categories:
  - 1K<n<10K
---

# GraPHIC Clean v2 Stage 4A — Unscaled Kinetic Plasma Thruster Corpus & v3 Surrogates

The [AI Twin v3 release](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3) contains inference weights, normalization statistics and a classifier. Training episodes are separate.

This card describes the **1,926 full-duration ($\SI{10}{}$--$\SI{15}{\micro s}$) unscaled 2D-$rz$ PIC-MCC steady-state thruster episodes** across the 27-dimensional multi-voltage ($300$--$700\,\mathrm{V}$) cusped-field / HEMP thruster (CFT/HEMPT) design space alongside the **5-model v3 physics-informed neural operator ensemble** (`U-FNO`, `Transolver`, `Transolver-XL`) and calibrated **`P(stable)` potential-guard classifier**.

## Key Physics & Data Guarantees
- **Zero artificial scaling:** True vacuum permittivity ($\varepsilon_0$) and true xenon ion mass ($m_{\mathrm{Xe}}$) across every simulation.
- **Zero hardcoded spatial transport ramps:** Uniform SPT-100-calibrated local ECDI anomalous transport ($\alpha \in [0.008, 0.16]$), Johansen--Colella cut-cell ceramic walls ($4.2\times 10^{-16}$ volume accuracy), exact Amperian permanent magnets ($\nabla\cdot\mathbf{B}\sim 10^{-16}$), flush external Brandt neutralizer reservoir, spatial DSMC neutrals, multi-charge $\mathrm{Xe}^{2+}/\mathrm{Xe}^{3+}$, Campanell inverse-sheath SEE, and Yamamura sputtering.
- **First-principles ballistic-TOF trajectory integration:** Closed far-field outer-boundary momentum flux $T_{\mathrm{exit}} = \Delta P_{z,\mathrm{exit}}/\Delta t$ over a post-ignition steady window $[t_0, t_{\mathrm{end}}]$ paired with anode current $I_a$ integrated over $[t_0 - \tau_{\mathrm{plume}}, t_{\mathrm{end}} - \tau_{\mathrm{plume}}]$, where $\tau_{\mathrm{plume}} = L_{\mathrm{plume}} / \sqrt{2eV_a / m_{\mathrm{Xe}}}$ (lifting within-run $\mathrm{corr}(I_a, T_{\mathrm{exit}})$ from $0.665 \to 0.848$).
- **Exact analytical conservation at surrogate inference:** Models predict only the **4 fundamental observables** $[T_{\mathrm{exit}}, I_a, \theta_{90}, \dot{e}_{\mathrm{wall}}]$ (with $\log(1+x)$ on $T, I_a$ and multi-decade $\log_{10}(\dot{e}_{\mathrm{wall}}+10^{-4})$ on wall erosion); $I_{\mathrm{sp},a} = T/(\dot{m}g_0)$, $\eta_a = T^2/(2\dot{m}V_a I_a)$, and uncapped wall breakthrough lifetime $t_{\mathrm{wall}}/\dot{e}_{\mathrm{wall}}$ are evaluated analytically to machine precision.

## Episode `.npz` Tensor Schema (`1,926` episodes)

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `grid_inputs` | `(11, 97, 129)` | `float32` | `[R, Z, DR, DZ, sdf, plasma_mask, eps_r, B_r, B_z, |B|, psi_norm]` |
| `plasma_mask` | `(1, 97, 129)` | `float32` | Binary plasma-domain mask (`1` = plasma, `0` = wall/solid) |
| `target_fields` | `(6, 97, 129)` | `float32` | Window-averaged `[phi_v, log10_ne, log10_ni, t_e_ev, v_ir_kms, v_iz_kms]` |
| `global_params` | `(17,)` | `float32` | `[v_anode_v, mass_flow_sccm, r_anode, r_c1, r_c2, r_exit, l1, l2, l3, wall_t, eps_r, b1, b2, b3, mag_t, exit_shift, aux_ratio]` |
| `fundamental_objectives` | `(4,)` | `float32` | Clean TOF `[thrust_mn, anode_current_a, theta_90_deg, wall_erosion_mm_khr]` |
| `target_objectives` | `(6,)` | `float32` | Clean TOF `[thrust_mn, anode_isp_s, theta_90_deg, wall_erosion_mm_khr, anode_efficiency_pct, wall_lifetime_khr]` |

## 5-Model v3 Deep Ensemble Accuracy (`n_val = 385` unseen steady designs)

| Observable | v3 Source | 95%-Inlier $R^2$ | Spearman $\rho$ | MedAE | MAE |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Plume $\theta_{90}$ (deg) | Fundamental head | **0.909** | **0.931** | **±1.79°** | 2.41° |
| Wall Lifetime (khr) | Analytic $t_{\mathrm{wall}}/\dot{e}$ | **0.878** ($\log_{10}$ 0.877) | 0.909 | **±0.45 khr** | 10.3 khr (`≥5khr` 91.2%) |
| Anode Current $I_a$ (A) | Fundamental head | **0.873** | **0.941** | **±0.18 A** | 0.48 A |
| Thrust $T$ (mN) | Fundamental head | **0.845** | 0.911 | **±1.20 mN** | 2.63 mN |
| Anode $I_{\mathrm{sp},a}$ (s) | Analytic $T/(\dot{m}g_0)$ | **0.799** | 0.874 | **±196 s** | 382 s |
| Anode $\eta_a$ (%) | Analytic $T^2/(2\dot{m}V_a I_a)$ | **0.712** | 0.829 | **±2.01%** | 4.22% |
| `P(stable)` Guard Classifier | 5-fold calibrated MLP | OOF AUC **0.780** | Blind AUC **0.818** | `≥0.80` → **88.9% OK** | `≥0.85` → **100% OK** |

## Quickstart Python Usage

From a source checkout, install `python -m pip install -e ".[studio]"` and run `graphic models download`. Use a complete 27D design as `params_dict`.

```python
import sys
sys.path.insert(0, "surrogate-models")
from graphic_foundation_loader import load_v3_ensemble

ens = load_v3_ensemble()
result = ens.predict_from_params([params_dict])
print(result[0])  # exact analytical T, Ia, Isp, eta_a, theta_90, wall_life, phi_p85/Va, P_stable (+ 1-sigma!)
```

## Citation
```bibtex
@article{Muffatti2026GraPHIC,
  author  = {Angus Muffatti},
  title   = {Direct 16D-to-27D Unscaled Kinetic Multi-Fidelity Optimization, 3D3V Azimuthal Sign-Off, and Neural Operator Modeling of Cusped-Field Plasma Thrusters},
  year    = {2026},
  url     = {https://github.com/terrorproforma/GraPHIC}
}
```
