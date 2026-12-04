# GraPHIC — Graph-Captured Plasma Hybrid-Implicit Code

**A sub-nanosecond-per-particle, CUDA-graph-captured energy-conserving semi-implicit PIC-MCC/DSMC and hybrid 3D P3M architecture for low-temperature and partially magnetized plasmas, validated across RF capacitive, Penning, and electric-propulsion regimes.**

[![PyPI](https://img.shields.io/pypi/v/graphic-pic.svg)](https://pypi.org/project/graphic-pic/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](modern/pyproject.toml)
[![Custom CUDA C++ & Warp](https://img.shields.io/badge/GPU-Custom%20CUDA%20C%2B%2B%20%2B%20Warp-76b900.svg)](modern/pyproject.toml)
[![Verification Tests](https://img.shields.io/badge/PIC2D%20Tests-1%2C448%20tests-0b7a0b.svg)](modern/tests/pic2d)

```bash
pip install graphic-pic
graphic info
graphic run git-optics --quick --device cuda
```

> **Quickstart & AI Agent Docs:** Read [`HOW_TO_USE.md`](HOW_TO_USE.md) for the complete setup, CLI benchmark, and verified Python API guide, and [`AGENTS.md`](AGENTS.md) for the machine-scannable AI coding-agent contract.

> **Companion CFT Archive:** Legacy 2017 RMIT FYP code and historical cusped-field thruster simulation datasets remain preserved at [`terrorproforma/open-cft`](https://github.com/terrorproforma/open-cft).

---

## Live Real-Data GPU Simulation: Powis et al. (2025) Rotating Penning Spoke

100% real `256×256` (`~17.5M` live particles, `Δt = 40 ps`, exact FP64 Boris + exact discrete FD DST-I Poisson) frames captured directly from GraPHIC's `TileSmem2DEngine` on a single RTX 5090 (`35.4 ps/particle-step`), resolving the spontaneous `m = 1` rotating spiral spoke (`~43 kHz`) and fine-scale density-shedding filaments driving collisionless cross-field electron transport:

![GraPHIC Real GPU Simulation: Powis et al. (2025) Rotating Penning Spoke Animation](modern/paper/figures/powis2025_spoke_animation.gif)

---

## 4K GPU-Ray-Marched 3D Showcase (100% Real NVIDIA H100 Simulation Data)

Every volumetric plasma cloud, magnetic flux ribbon, and discrete electrospray ion below is ray-marched directly on RTX 5090 CUDA from the actual NVIDIA H100 simulation outputs — plus an offline **60 FPS Interactive 9-Scene WebGL2 3D Viewer** in [`modern/visualization/graphic_3d_showcase.html`](modern/visualization/graphic_3d_showcase.html).

![GraPHIC 3D Showcase: SPT-100, Charoy ECDI, Brandt HEMPT, 3D3V Spoke](modern/paper/figures/fig10_3d_thruster_showcase.png)

![GraPHIC Universal EP 3D Showcase: NSTAR Optics, NSTAR 30 cm Chamber, Penning Spoke, Magnetic Nozzle, Electrospray P3M + ToF](modern/paper/figures/fig11_universal_ep_3d_showcase.png)

---

## Orders-of-Magnitude Faster *and* Tighter Conservation (H100 vs. Literature Baselines)

| Benchmark / Thruster Family | GraPHIC (1× H100) | Exact Matched Baseline & Speedup | Key Validated Physics & Conservation |
| :--- | :--- | :--- | :--- |
| **Powis et al. (2025) 500 µs He-4 Penning** (`256×256`, `12.5M` st, `18.4M` p) | **1.17 h** (`1× H100`, `19.9 ps/p-st`) · **30.16 min** (`8× H100 Mega`, `8.38 ps/p-st`) · **1.96 h** (`1× A100`) | **5.09× faster than PICASO-G on identical `1× A100`** (`10.0 h`) · **8.53×** (`1× H100`) · **19.9×** (`8× H100 Mega`, **163×** vs. LTP-PIC `4× V100` `82 h`) · **2.65 h** (`2.15 h` uncontended) on desktop `1× RTX 5090` | Consensus `f_spoke = 42.2–43.7 kHz`, `n_i,0 = 5.40–5.62e15 m⁻³`, `φ_0 = -2.13..-2.27 V`, `T_e,2 = 15.0 eV`; **`78.95%` Compute SOL** (`ncu`), `2.58×` vs. Warp (`0` charge diff) |
| **Energy Conservation** ($10^5$ st, $\Delta x/\lambda_D = 30$) | $\|\Delta E/E_0\| = \mathbf{2.60 \times 10^{-12}}$ | Explicit CIC: $+7.52 \times 10^4$ (**$10^{16}\times$ tighter**) | Zero finite-grid heating ($T_e = 0.988\,\mathrm{eV}$ vs.\ $74{,}669\,\mathrm{eV}$) |
| **Turner et al. (2013)** He RF Exact Table I (Cases 1–2) | **17.6 min** (4.61M st, $>5.24\times 10^9$ coll.) | Hours–days CPU clusters | **$-0.40\%$**, **$-0.82\%$** vs.\ ref ($\le 3\%$ band), exact **$0.00\,\mathrm{C}$** error |
| **Charoy et al. (2019)** LANDMARK 2D Hall ($20\,\mu\mathrm{s}$, 4M st) | **1.10 h** (`0.148 ns/p-st` @ 25.5M p; **`49.0 ps/p-st`** @ **131.3M p** via `TileSmem2DEngine`) | **39× faster** than WarpX H100 (`43.2 h`) · **55×–458×** vs.\ 7-code CPU MPI (`2.5–21 d`) | $n_{i,\max} = 3.70 \times 10^{17}\,\mathrm{m}^{-3}$ (**$-0.08\%$**), $T_e = 52.6\,\mathrm{eV}$, exact cathode neutrality |
| **LANDMARK 2D Penning Spoke** (Villafana 2021) | **23.5 min** (`40 µs`, 16.1M p, **`43.7 ps/p-st`** via `TileSmem2DEngine`; `8.59 min` / `10 µs` baseline) | **418×–1,334× p-step** vs.\ 24-core Ultra 9 285K CPU (`58.3 ns/p-st`) | Spontaneous $m=1$ spoke @ **$42.5\,\mathrm{kHz}$** (ref `15–45`), $v_s = 3.47\,\mathrm{km/s}$, $\|\phi_0\| = 50.6\,\mathrm{V}$ |
| **SPT-100 Annular Hall 2D-$rz$** ($120\times 100$, $10\,\mu\mathrm{s}$, unscaled) | **28.3 min** (`633 st/s`, true $\varepsilon_0$ & $m_{\mathrm{Xe}}$) | Unscaled explicit 2D-$rz$ CPU PIC: weeks–months | Peak $v_{iz} = 16.36\,\mathrm{km/s}$ (**$-4.9\%$** vs.\ LIF), **MAE $1.81\,\mathrm{km/s}$**, `1.03e-16` Gauss |
| **Brandt (2016) Micro-HEMPT** ($10\,\mu\mathrm{s}$, full stack, 4 cases) | **1.4 h/case** (**`0.954 ns/p-st`** `L8` / **`1.345`** `L9`) | **9.1×–15.7× faster** than ungraphed ECsim (`L1`) · Multi-day CPU sweeps | Cut-cells expose $+37.7\%$ exit-lip erosion; $\theta_{90}: 61.6^\circ \to 42.6^\circ$ |
| **3D3V Azimuthal Spokes** ($m=0\dots 4$, prescribed $\alpha = 0$) | **10.6 min** (`1/0/40,000` CUDA graph) | **$10^2$–$10^3\times$ fewer DoFs** than 3D Cartesian PIC | Emergent cusp $\alpha_{\mathrm{eff}} = 1.53 \times 10^{-2}$ ($4.97\times$ above 2D local ECDI) |
| **NSTAR GIT Ion Optics + CEX** (Polk 1999; Goebel & Katz 2008) | **38.3 s** (`48×322`, $4\,\mu\mathrm{s}$, `93k` p) | **15.9× step / 17.1× p-st** vs.\ 24-core Ultra 9 CPU (`10.1 min`); CEX2D: min/pt, `>2–10 h` wear | $v_{iz} = 40.61\,\mathrm{km/s}$ (`-0.25%`), `0.000%` direct imp., `-58.0 V` saddle, `0.0138 mm/khr` Mo |
| **NSTAR Unscaled 30 cm Chamber** (Wirz & Katz 2005) | **97.1 s** (`60×64`, $10\,\mu\mathrm{s}$, `26.5k` p) | **7.8×–25.5×** vs.\ 24-core Ultra 9 CPU (`12.6–41.2 min`); 1-core explicit `~30 d/µs` | True `30 cm`, $\nabla\cdot\mathbf{B} = 6.9\times 10^{-17}$, $\mathrm{Xe}^{2+}/\mathrm{Xe}^+ = 0.156$, $F_r = 0.588$, $I_d = 12.4\,\mathrm{A}$ |
| **Magnetic Nozzle Plume** (Ahedo & Merino 2010; Takahashi 2019) | **1.81 min** (`14 µs`, `175k` st, `1,608 st/s` via multi-SM axial PCR; **`4.33×` faster** than initial `7.85 min`) | **13.1×–56.7×** vs.\ 24-core Ultra 9 CPU (`1.72 h`); explicit fine full-PIC: `10³–10⁴` HPC core-h | $\nabla\cdot\mathbf{B} = 9.2\times 10^{-17}$, $M_{\mathrm{pk}} = 3.23$, $F = 1.107\,F_0$, **$+5.56^\circ$ inward detachment**, `1.01e-13` Poisson res |
| **Electrospray ILIS Hybrid P3M** (Lozano 2005; Miller 2020) | **67.0 s** P3M / **17.8 s** PM-only (`100 ns`) | **5.03×** vs.\ 24-core Ultra 9 spatial-hash P3M (`5.63 min`); direct O(N²) CPU: hours–days | $E_{\mathrm{tip}} = 1.21\times 10^8\,\mathrm{V/m}$, $I_{\mathrm{sp}} = 2{,}885\,\mathrm{s}$, **$\theta_{95} = 20.2^\circ$ vs.\ $3.1^\circ$ PM-only ($6.61\times$)** |

---

## Core Architecture

- **General-Purpose `TileSmem2DEngine` (`tile_smem_2d_kernels.cu`):** Library-wide native CUDA 2D engine combining 3-kernel shared-memory twiddle-cached FFT/DST-I + $O(\log_2 N_x)$ multi-SM Parallel Cyclic Reduction (PCR), multi-SM variable-coefficient axial PCR + warp-shuffle PCG, adaptive dual-path push+deposit (`__match_any_sync` warp aggregation for `<1.5M` p/species; `32×32` Tile-SMEM with SMEM-preloaded FP64 `(Ex, Ey)` for `>=1.5M` p/species, verified at **78.95% Compute SOL** in NVIDIA Nsight Compute), concurrent species streams, and NVLink multi-GPU scaling.
- **CUDA-Graph-Captured Exact ECsim-MG:** Full-step CUDA graph capture, hybrid multi-SM fused fine-level (`L0`) + single-block persistent dynamic-shared-memory coarse multigrid V-cycles ($9.5 \times 10^{-16}$ parity), quadratic TSC B-splines, and deterministic `int64` fixed-point charge deposition.
- **Bare-Metal Native `.cu` Particle Fusion & Mixed-Precision SoA:** Single-pass CUDA electron super-kernel supporting CIC/TSC, 16-level excitation/ionization MCC, Xe(6s) metastables, direct/stepwise Xe$^{2+}$/Xe$^{3+}$, local ECDI, operator-split radix-hash Coulomb collisions, and FP32 SoA particle storage over strictly FP64 fields.
- **Universal Multi-Topology Physics Stack:** Johansen–Colella cut-cell embedded boundaries with analytic GPU ray-cone wall impacts, closed-form $O(1)$ stretched wall-sheath meshes, Darwin magneto-inductive EM, GPU 3D3V Fourier-mode azimuthal spokes ($m=0\dots M$), pure-Warp FFT/DST-I 2D spectral Poisson solvers, GPU spatial-hash 3D P3M + Ewald splitting, real multi-GPU NCCL/Gloo Schur-complement domain decomposition, Bird NTC VHS 2D DSMC neutrals, Hobbs–Wesson space-charge-limited SEE (both inner `+r` and outer `-r` ceramic walls), RLC/hollow-cathode circuits, and view-factor sputter redeposition.

---

## Quickstart

```bash
git clone https://github.com/terrorproforma/GraPHIC.git
cd GraPHIC
pip install -e "modern[gpu,numerics,test]"
```

Run automated verification suites (**`1,448` automated CPU & CUDA tests**):

```bash
pytest modern/tests/pic2d -v
```

Run flagship GPU benchmarks across every electric-propulsion family:

```bash
# Powis et al. (2025) 500 us He-4 LANDMARK Penning (1x-8x GPU)
python modern/scripts/bench_paper_powis2025.py --quick --device cuda

# Hall Thrusters (Charoy 2019 LANDMARK 2D & Unscaled SPT-100 2D-rz)
python modern/scripts/bench_paper_charoy2019.py --quick --device cuda
python modern/scripts/bench_paper_spt100.py --quick --device cuda

# Gridded Ion Thrusters (NSTAR Ion Optics + CEX & Unscaled 30 cm Ring-Cusp Chamber)
python modern/scripts/bench_paper_git_optics.py --quick --device cuda
python modern/scripts/bench_paper_git_discharge.py --quick --device cuda

# Penning Spoke, Magnetic Nozzle Detachment, & Electrospray Hybrid P3M
python modern/scripts/bench_paper_penning_spoke.py --quick --device cuda
python modern/scripts/bench_paper_magnetic_nozzle.py --quick --device cuda
python modern/scripts/bench_paper_electrospray.py --quick --device cuda

# 10-rung (L0..L9) 3-GPU performance ablation ladder
python modern/scripts/bench_paper_ablation_ladder.py --device cuda
```

Python imports work via either `graphic` or the underlying `cft_revival` namespace:

```python
import graphic
from graphic.pic2d.annular_hall import build_spt100_pic_config
from graphic.pic2d.landmark_penning_2d import LandmarkPenning2DConfig, LandmarkPenning2DSolver
from graphic.pic2d.electrospray_p3m import ElectrosprayP3MConfig, ElectrosprayP3MEngine
```

---

## Manuscript, Interactive 3D & Reproducibility

- **Compiled 29-Page Publication PDF (13 Figures, 0 Overfulls):** [`modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf)
- **Paper Sources (LaTeX & Markdown):** [`modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.tex`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.tex) · [`modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.md`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.md)
- **Interactive 60 FPS WebGL2 3D Thruster Showcase (9 Real H100 Scenes):** [`modern/visualization/graphic_3d_showcase.html`](modern/visualization/graphic_3d_showcase.html)
- **RTX 5090 / CUDA Warp 4K 3D Ray-Marchers:** [`modern/scripts/render_3d_thruster_showcase.py`](modern/scripts/render_3d_thruster_showcase.py) · [`modern/scripts/render_3d_universal_ep.py`](modern/scripts/render_3d_universal_ep.py)
- **Runnable Thruster Examples Gallery:** [`modern/examples/README.md`](modern/examples/README.md)
- **Live Engineering & Verification Tracker:** [`PHYSICS_TRACKER.html`](PHYSICS_TRACKER.html)
- **Cross-Section Provenance Tables (SHA-256 pinned):** [`modern/spec/`](modern/spec)

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
