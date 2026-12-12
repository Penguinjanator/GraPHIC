# GraPHIC Surrogate Models

## AI Twin v3

Run the five-model [AI Twin v3 ensemble](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3) locally on 27-parameter CFT/HEMPT designs. Install the GraPHIC 1.2.0 wheel in a fresh Python environment. No repository clone is required. SciPy comes with the core package. The `studio` extra adds PyTorch for inference and fine-tuning.

```bash
python -m pip install --upgrade "graphic-pic[studio] @ https://github.com/terrorproforma/GraPHIC/releases/download/v1.2.0/graphic_pic-1.2.0-py3-none-any.whl"
graphic models download
graphic studio --open
```

The downloader verifies the 159 MiB archive against its pinned SHA-256 before installation. Rerun `graphic models download` to check the installed files. Inference runs locally. The archive excludes the 1,926 training and validation episodes.

The wheel stores data under `~/.graphic/` by default. An editable source installation uses `out/` in the checkout. Set `GRAPHIC_HOME` before downloading and launching Studio to choose a different root.

- `ai-twin-v3/` holds the models listed below.
- `studio/` holds reports in `runs/`, summaries in `index/`, training data in `episodes/` and fine-tuned bundles in `candidates/`. Set `GRAPHIC_STUDIO_DATA` to override only this directory. Use the same environment for Studio and the training command.

| Directory under `ai-twin-v3/` | Model checkpoints | Other files |
| --- | --- | --- |
| `surrogate_s4a_clean_log10_ft/` | `ufno-2d.pt` and `transolver.pt`, both fine-tuned | `norm_stats.npz` and `stability_classifier.pt` |
| `surrogate_s4a_clean_log10_scratch/` | `ufno-2d.pt`, `transolver.pt` and `transolver-xl.pt`, all trained from scratch | `norm_stats.npz` |

Each member predicts thrust, anode current, divergence and wall erosion. The loader derives specific impulse, anode efficiency and wall lifetime. The separate classifier estimates the probability of passing the campaign stability check. Ensemble spread measures disagreement among the five members. They can agree and still miss the PIC measurement.

- [Run Python inference on a bundled design](DATASET_CARD.md#quickstart-python-usage).
- [Run PIC and inspect Validation](../HOW_TO_USE.md#ai-twin-and-pic-validation). Studio freezes a prediction before starting the solver.
- [Compare a completed CFT campaign](../MDO/README.md#compare-a-cft-campaign-in-studio). Imported results remain separate from training.

### Fine-tune a candidate

Qualified Studio runs save `episodes/episode_<job_id>.npz` in the Studio data directory. The training command needs at least three distinct designs. It holds out about 20% of designs (at least one), keeping repeated runs of a design together. Each member starts from its v3 weights.

```bash
graphic models retrain --epochs 1 --device cpu
```

Use `--device cuda` for a local NVIDIA GPU. To choose another dataset, pass `--dataset PATH` pointing directly to the episode directory. Every `.npz` there must follow the [CFT schema](DATASET_CARD.md#original-corpus-tensor-schema) with four `fundamental_objectives`. Supported grids are 97 × 129 nodes or Studio’s 49 × 65 nodes with `params_json`.

Review each member’s before and after holdout loss in `report.json` in the printed candidate directory. A three-design run only verifies the workflow. To test independent designs, replace `CANDIDATE_DIR` with the printed directory and launch a second Studio instance.

```bash
graphic studio --model-dir "CANDIDATE_DIR" --port 8766 --open
```

The original weights, normalization and stability classifier remain unchanged.

## Source checkout for architecture benchmarks

The benchmark scripts and tests below use a full checkout. In a separate Python environment, run the following commands.

```bash
git clone https://github.com/terrorproforma/GraPHIC.git
cd GraPHIC
python -m pip install -e ".[studio,test]"
```

### Folder structure

```text
surrogate-models/
├── graphic_foundation_loader.py # Five-model v3 inference and episode loading
├── DATASET_CARD.md             # Corpus schema, evaluation and Python example
├── common/                     # Shared contracts, heads, losses, multi-fidelity DAG, benchmark harness
│   ├── contracts.py            # SurrogateBatch (2D grids + 2D/3D point clouds) & SurrogateOutput
│   ├── heads.py                # GlobalParamFiLM + DualPoolObjectiveHead (masked Avg + Max)
│   ├── losses.py               # PlasmaSurrogateLoss (masked MSE, sheath weighting, NLL, PINO quasi-neutrality)
│   ├── multifidelity.py        # MultiFidelitySurrogate (tier0_2d -> tier1_3d3v -> tier2_exp DAG)
│   ├── dynamics.py             # MacroStepRolloutWrapper + breathing-mode/spoke transient rollout benchmark
│   ├── dataset.py              # GraphicSurrogateDataset + SyntheticPlasmaBenchmarkDataset
│   ├── registry.py             # Auto-discovers surrogate-models/<method>/model.py
│   └── benchmark.py            # Apples-to-apples shootout trainer + physical-unit evaluator
├── ufno-2d/                    # Multi-scale 2D U-Net + FP32-safe 2D Fourier spectral bottleneck
│   ├── model.py
│   └── README.md
├── transolver/                 # ICML 2024/2025 linear O(N*G) Physics-Attention (2D grids + full 3D point clouds)
│   ├── model.py
│   └── README.md
├── scripts/
│   ├── package_studio_models.py # Build the GitHub inference archive from local training outputs
│   ├── run_shootout.py         # Steady-state head-to-head benchmark CLI across all discovered methods
│   ├── run_dynamic_shootout.py # Open-loop macro-step dynamic rollout shootout (breathing/spoke/throttle transients)
│   └── export_graphic_dataset.py  # Converts GraPHIC .npz/.json snapshots into canonical shards
└── tests/
    └── test_surrogate_models.py   # Automated verification suite
```

## Benchmark commands

The scripts train architectures from scratch and write evaluation reports. Without `--dataset`, the two shootouts use synthetic data. Run these commands from the repository root. No model download is required.

### 1. Run the Head-to-Head Shootout (`ufno-2d` vs. `transolver`)
```bash
# Short CPU check on synthetic 2D plasma grids
python surrogate-models/scripts/run_shootout.py --quick --device cpu --epochs 1 --num-samples 12

# Longer comparison with JSON + Markdown reports
python surrogate-models/scripts/run_shootout.py \
    --methods ufno-2d transolver \
    --epochs 40 \
    --num-samples 128 \
    --nr 32 --nz 64 \
    --device cuda \
    --output-json out/shootout.json \
    --output-md out/shootout.md
```

### 2. Run the Dynamic Macro-Step Rollout Shootout (Breathing Modes, Spokes & Throttle Steps)
```bash
python surrogate-models/scripts/run_dynamic_shootout.py \
    --methods ufno-2d transolver \
    --num-trajectories 96 --num-steps 20 --epochs 40 \
    --device cuda \
    --output-json out/dynamic_shootout.json \
    --output-md out/dynamic_shootout.md
```

### 3. Export GraPHIC snapshots for benchmarking

Replace `out/graphic_runs/` with your snapshot directory. The exporter can fill missing fields with defaults, so check inputs before interpreting scores. It omits `fundamental_objectives`. Keep original CFT episodes for v3 fine-tuning.
```bash
python surrogate-models/scripts/export_graphic_dataset.py \
    --input-dir out/graphic_runs/ \
    --output-dir out/graphic_surrogate_ds \
    --fidelity-id tier0_2d

python surrogate-models/scripts/run_shootout.py \
    --dataset out/graphic_surrogate_ds \
    --epochs 60 \
    --device cuda
```

### 4. Run Verification Tests

```bash
pytest surrogate-models/tests/test_surrogate_models.py -v
```

## Adding a New Surrogate Method

Create `surrogate-models/<your-method>/model.py` exposing:
```python
def build_model(
    input_channels: int = 11,
    output_channels: int = 6,
    global_param_dim: int = 6,
    num_objectives: int = 6,
    **kwargs,
) -> nn.Module:
    ...
```
whose `forward(batch: SurrogateBatch, mode: SurrogateMode = "full_field") -> SurrogateOutput` conforms to `common/contracts.py`. `common/registry.py` and `scripts/run_shootout.py` will automatically discover and benchmark it alongside `ufno-2d` and `transolver`.
