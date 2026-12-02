# GraPHIC Core Simulator Package

This directory contains the standalone **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*) GPU-native kinetic plasma simulator, runnable thruster examples, verification suite, interactive 3D showcase, and publication manuscript.

> See [`../HOW_TO_USE.md`](../HOW_TO_USE.md) for setup, runnable CLI commands, and verified Python API examples, and [`../AGENTS.md`](../AGENTS.md) for AI coding agents.

## Directory Layout

- `src/graphic/` — Public `import graphic` entrypoint (`graphic.pic2d`)
- `src/cft_revival/pic2d/` — Core NVIDIA Warp + native CUDA (`.cu`) solvers: Exact ECsim-MG, fused electron super-kernels, cut-cell embedded boundaries, stretched wall-sheath meshes, Darwin EM, Bird NTC VHS DSMC, 3D3V spectral-azimuthal spokes, FFT/DST-I Hall & Penning engines, NSTAR ion optics & ring-cusp chamber, magnetic nozzle, and hybrid 3D GPU P3M electrospray
- `src/cft_revival/orbit_mc/` — Bicubic magnetic-flux (`PsiBicubicField`) and SHA-256 provenance utilities used by `pic2d`
- `spec/pic2d/` — SHA-256-pinned atomic cross-section tables (LXCat Biagi, Phelps, Miller CEX/MEX) and benchmark protocol specifications
- `scripts/` — Runnable GPU/CPU benchmarks (`bench_paper_*.py`), figure generators, 4K Warp 3D ray-marchers, and cloud GPU fanout harness
- `examples/` — Quickstart simulation commands across all electric-propulsion thruster families
- `tests/pic2d/` — Automated CPU and CUDA verification suite (`1,083` core tests)
- `paper/` — Publication manuscript (`GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf`, `.tex`, `.md`, `references.bib`, and figures)
- `visualization/` — Self-contained 60 FPS interactive WebGL2 3D thruster showcase (`graphic_3d_showcase.html`)

## Install & Run

```bash
pip install -e ".[gpu,viz,test]"
pytest tests/pic2d -q
```
