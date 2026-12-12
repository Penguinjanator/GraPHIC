# `ufno-2d` — Multi-Scale 2D U-FNO Plasma Surrogate

Grid-native neural operator combining a local 2D U-Net encoder/decoder with an FP32-safe 2D Fourier spectral bottleneck (`SpectralConv2d`), operating-point FiLM conditioning (`GlobalParamFiLM`), and masked Avg+Max objective pooling (`DualPoolObjectiveHead`).

## Best Fit
- Uniform or coordinate-stretched 2D-$(r,z)$ GraPHIC domains (SPT-100, CFT/Brandt, NSTAR ion optics, Magnetic Nozzle).
- 3D3V modal-envelope fields packed as $(2M+1)$ azimuthal Fourier harmonic channels on a 2D $(r,z)$ grid.
- Fast Bayesian Optimization / CMA-ES inner loops via `mode="objective_only"` (skips the spatial decoder).

## Pretrained weights

The [AI Twin v3 bundle](../README.md#ai-twin-v3) includes two U-FNO checkpoints for 2D CFT/HEMPT designs. Use the [ensemble loader](../DATASET_CARD.md#quickstart-python-usage) for predictions with the released weights.

## Construct an untrained model

Run this example from the `surrogate-models/` directory with the `studio` extra installed. The example dimensions are for architecture experiments.

```python
from common.registry import build_method

model = build_method(
    "ufno-2d",
    input_channels=11,
    output_channels=6,
    global_param_dim=6,
    num_objectives=6,
    base_channels=32,
    spectral_blocks=2,
    modes_h=12,
    modes_w=12,
)
```
