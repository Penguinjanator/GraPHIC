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

The original corpus contains **1,926 steady-state 2D PIC-MCC episodes** with 10–15 µs of simulated time across a 27-parameter, 300–700 V CFT/HEMPT design space. The five trained members comprise two U-FNO models, two Transolvers and one Transolver-XL. A separate classifier estimates `P(stable)`.

## Key Physics & Data Guarantees
- **Zero artificial scaling:** True vacuum permittivity ($\varepsilon_0$) and true xenon ion mass ($m_{\mathrm{Xe}}$) across every simulation.
- **Zero hardcoded spatial transport ramps:** Uniform SPT-100-calibrated local ECDI anomalous transport ($\alpha \in [0.008, 0.16]$), Johansen--Colella cut-cell ceramic walls ($4.2\times 10^{-16}$ volume accuracy), exact Amperian permanent magnets ($\nabla\cdot\mathbf{B}\sim 10^{-16}$), flush external Brandt neutralizer reservoir, spatial DSMC neutrals, multi-charge $\mathrm{Xe}^{2+}/\mathrm{Xe}^{3+}$, Campanell inverse-sheath SEE, and Yamamura sputtering.
- **First-principles ballistic-TOF trajectory integration:** Closed far-field outer-boundary momentum flux $T_{\mathrm{exit}} = \Delta P_{z,\mathrm{exit}}/\Delta t$ over a post-ignition steady window $[t_0, t_{\mathrm{end}}]$ paired with anode current $I_a$ integrated over $[t_0 - \tau_{\mathrm{plume}}, t_{\mathrm{end}} - \tau_{\mathrm{plume}}]$, where $\tau_{\mathrm{plume}} = L_{\mathrm{plume}} / \sqrt{2eV_a / m_{\mathrm{Xe}}}$ (lifting within-run $\mathrm{corr}(I_a, T_{\mathrm{exit}})$ from $0.665 \to 0.848$).
- **Derived performance metrics.** Alongside their field outputs, the models predict **four fundamental observables** $[T_{\mathrm{exit}}, I_a, \theta_{90}, \dot{e}_{\mathrm{wall}}]$ (with $\log(1+x)$ on $T, I_a$ and multi-decade $\log_{10}(\dot{e}_{\mathrm{wall}}+10^{-4})$ on wall erosion); $I_{\mathrm{sp},a} = T/(\dot{m}g_0)$, $\eta_a = T^2/(2\dot{m}V_a I_a)$, and wall breakthrough lifetime $t_{\mathrm{wall}}/\dot{e}_{\mathrm{wall}}$ are calculated from those predictions. The loader floors current at 0.05 A and erosion in the lifetime denominator at $10^{-5}$ mm/khr. It returns both the resulting lifetime and a version capped at 100 khr.

## Original corpus tensor schema

These shapes describe the original training and evaluation data. For a custom design, pass all 27 parameters in the `params` mapping to `StudioEngine.predict`. The design builder encodes the magnet offsets and tilt angles in the field grid, so the global vector contains just 17 values. Studio saves new qualified episodes on their native PIC grid, typically 49 × 65 nodes. Those files also carry `design_id` and `params_json`. Fine-tuning evaluates field predictions at matching measured nodes.

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `grid_inputs` | `(11, 97, 129)` | `float32` | `[R, Z, DR, DZ, sdf, plasma_mask, eps_r, B_r, B_z, B_mag, psi_norm]` |
| `plasma_mask` | `(1, 97, 129)` | `float32` | Binary plasma-domain mask (`1` = plasma, `0` = wall/solid) |
| `target_fields` | `(6, 97, 129)` | `float32` | `[phi_v, log10_ne, log10_ni, t_e_ev, v_ir_kms, v_iz_kms]`. Window averaging applies to the first four channels when enabled. Ion velocities use the final state. |
| `global_params` | `(17,)` | `float32` | `[v_anode_v, mass_flow_sccm, r_anode_mm, r_c1_mm, r_c2_mm, r_exit_mm, l_stage1_mm, l_stage2_mm, l_stage3_mm, wall_thickness_mm, wall_eps_r, b_rem_m1_t, b_rem_m2_t, b_rem_m3_t, magnet_thick_mm, exit_ring_shift_mm, aux_magnet_ratio]` |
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

The numbers above describe the original evaluation. Studio reports mean absolute errors across the latest qualified run per design and model bundle. A 95%-inlier score does not bound the error for a particular design. The ensemble’s σ measures disagreement among members. It does not give a guaranteed coverage probability.

## Quickstart Python Usage

Install the GraPHIC 1.2.0 wheel and download the models in a fresh Python environment. This example needs no checkout, web server or PIC simulation. The `studio` extra adds PyTorch. SciPy ships with the core package.

```bash
python -m pip install --upgrade "graphic-pic[studio] @ https://github.com/terrorproforma/GraPHIC/releases/download/v1.2.0/graphic_pic-1.2.0-py3-none-any.whl"
graphic models download
```

The wheel installs the models in `~/.graphic/ai-twin-v3/` by default. Editable source installs use `out/ai-twin-v3/`. To choose another data root, set `GRAPHIC_HOME` for both the download and the Python process.

```python
from graphic.studio import StudioEngine

studio = StudioEngine()
try:
    design = "cv2_v3p_05"
    result = studio.predict({"preset_id": design, "return_fields": False})
    preset = next(p for p in studio.get_presets() if p["design_id"] == design)
    thrust = result["predictions"]["thrust_mn"]
    spread = result["uncertainty"]["thrust_std_mn"]
    print(f"Twin thrust {thrust:.2f} ± {spread:.2f} mN")
    print(f"Reference PIC thrust {preset['verified_pic']['thrust_mn']:.2f} mN")
finally:
    studio.shutdown()
```

For the unmodified preset, expect approximately **6.63 ± 0.38 mN** from v3 and **12.01 mN** from the reference PIC run. To predict an edited design, copy `preset["params"]`, change the desired values and call `studio.predict({"params": params})` before shutdown. The saved reference still describes the original preset. Use **Run PIC** in Studio to validate an edited design.

## Citation
```bibtex
@article{Muffatti2026GraPHIC,
  author  = {Angus Muffatti},
  title   = {Direct 16D-to-27D Unscaled Kinetic Multi-Fidelity Optimization, 3D3V Azimuthal Sign-Off, and Neural Operator Modeling of Cusped-Field Plasma Thrusters},
  year    = {2026},
  url     = {https://github.com/terrorproforma/GraPHIC}
}
```
