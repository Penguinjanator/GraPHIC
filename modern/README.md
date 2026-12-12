# GraPHIC Core Simulator Package

This directory contains the standalone **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*) GPU-native kinetic plasma simulator, runnable thruster examples, verification suite, interactive 3D showcase, and publication manuscript.

> See [`../HOW_TO_USE.md`](../HOW_TO_USE.md) for setup, runnable CLI commands, and verified Python API examples, and [`../AGENTS.md`](../AGENTS.md) for AI coding agents.

## Directory Layout

- `src/graphic/` — Public `import graphic` entrypoint (`graphic.pic2d`)
- `src/cft_revival/pic2d/` — Core NVIDIA Warp + native CUDA (`.cu`) solvers: Exact ECsim-MG, fused electron super-kernels, cut-cell embedded boundaries, stretched wall-sheath meshes, Darwin EM, Bird NTC VHS DSMC, 3D3V spectral-azimuthal spokes, FFT/DST-I Hall & Penning engines, NSTAR ion optics & ring-cusp chamber, magnetic nozzle, and hybrid 3D GPU P3M electrospray
- `src/cft_revival/studio/` — Studio desktop workbench, AI Twin inference, local and remote PIC runs, validation and fine-tuning
- `src/cft_revival/orbit_mc/` — Bicubic magnetic-flux (`PsiBicubicField`) and SHA-256 provenance utilities used by `pic2d`
- `spec/pic2d/` — SHA-256-pinned atomic cross-section tables (LXCat Biagi, Phelps, Miller CEX/MEX) and benchmark protocol specifications
- `scripts/` — Runnable GPU/CPU benchmarks (`bench_paper_*.py`), figure generators, 4K Warp 3D ray-marchers, and cloud GPU fanout harness
- `examples/` — Quickstart simulation commands across all electric-propulsion thruster families
- `tests/pic2d/` — Automated CPU and CUDA verification suite
- `paper/` — Publication manuscript (`GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf`, `.tex`, `.md`, `references.bib`, and figures)
- `visualization/` — Self-contained 60 FPS interactive WebGL2 3D thruster showcase (`graphic_3d_showcase.html`)

## Install & Run

From the repository root, install the visualization and test extras to run the simulator verification suite.

```bash
python -m pip install -e ".[viz,test]"
python -m pytest modern/tests/pic2d -q
```

## Studio and the AI Twin

Install the GraPHIC 1.2.0 wheel without cloning the repository, then download the [AI Twin v3 release](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3). SciPy is a core dependency. The `studio` extra adds PyTorch.

```bash
python -m pip install --upgrade "graphic-pic[studio] @ https://github.com/terrorproforma/GraPHIC/releases/download/v1.2.0/graphic_pic-1.2.0-py3-none-any.whl"
graphic models download
graphic studio --open
```

For editable development, replace the wheel command with `python -m pip install -e ".[studio]"` from the repository root. The default data directory is `~/.graphic` for the wheel and `out/` for editable installs. Set `GRAPHIC_HOME` to change it.

The 159 MiB archive contains five CFT/HEMPT models, normalization statistics and the stability classifier. See the [first-run guide](../HOW_TO_USE.md#ai-twin-and-pic-validation) to check inference and compare it with PIC. The [model guide](../surrogate-models/README.md#ai-twin-v3) covers local fine-tuning.
