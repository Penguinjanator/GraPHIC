# GraPHIC — Graph-Captured Plasma Hybrid-Implicit Code

**A sub-nanosecond-per-particle, CUDA-graph-captured energy-conserving semi-implicit PIC-MCC/DSMC and hybrid 3D P3M architecture for low-temperature and partially magnetized plasmas, validated across RF capacitive, Penning, and electric-propulsion regimes.**

[![PyPI](https://img.shields.io/pypi/v/graphic-pic.svg)](https://pypi.org/project/graphic-pic/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](modern/pyproject.toml)
[![Custom CUDA C++ & Warp](https://img.shields.io/badge/GPU-Custom%20CUDA%20C%2B%2B%20%2B%20Warp-76b900.svg)](modern/pyproject.toml)
[![AI Twin v3](https://img.shields.io/badge/AI%20Twin-v3%20%C2%B7%20159%20MiB-0b7a0b.svg)](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3)

## GraPHIC Studio and the AI Twin

Predict a CFT/HEMPT design locally, then compare the prediction with a kinetic PIC simulation. The [AI Twin v3 release](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3) includes five trained models, their normalization statistics and a separate stability classifier. The 159 MiB download excludes training episodes.

Install the [GraPHIC 1.2.0 wheel](https://github.com/terrorproforma/GraPHIC/releases/tag/v1.2.0) in a fresh Python 3.10+ environment. No clone or cloud account is required.

```bash
python -m pip install --upgrade "graphic-pic[studio] @ https://github.com/terrorproforma/GraPHIC/releases/download/v1.2.0/graphic_pic-1.2.0-py3-none-any.whl"
graphic models download
graphic studio --open
```

The wheel stores weights under `~/.graphic/ai-twin-v3` and run history under `~/.graphic/studio`. Set `GRAPHIC_HOME` before downloading to use another location. For development, replace the install command with `python -m pip install -e ".[studio]"` from the repository root. Editable installs default to `out/`.

Open [Studio](http://127.0.0.1:8765/), choose a design and edit a parameter. The Twin runs locally on CPU, Apple MPS with CPU, or CUDA. **Run PIC** saves the design and prediction before the solver starts. **Validation** shows field maps, residuals and convergence. Qualifying runs also show performance errors and supply local training episodes. Cloud GPU runs are optional and billable.

[First run and troubleshooting](HOW_TO_USE.md#ai-twin-and-pic-validation) · [Python inference](surrogate-models/DATASET_CARD.md#quickstart-python-usage) · [Model files and fine-tuning](surrogate-models/README.md#ai-twin-v3)

### Core simulator from PyPI

The simulator CLI can run benchmarks without a checkout. This example uses CPU. On an NVIDIA GPU, replace `--device cpu` with `--device cuda`. For the AI Twin, use the Studio installation above.

```bash
python -m pip install graphic-pic
graphic info
graphic run git-optics --quick --device cpu
```

> **Quickstart & AI Agent Docs:** Read [`HOW_TO_USE.md`](HOW_TO_USE.md) for the complete setup, CLI benchmark, and verified Python API guide, and [`AGENTS.md`](AGENTS.md) for the machine-scannable AI coding-agent contract.

> **Companion CFT Archive:** Legacy 2017 RMIT FYP code and historical cusped-field thruster simulation datasets remain preserved at [`terrorproforma/open-cft`](https://github.com/terrorproforma/open-cft).

https://github.com/user-attachments/assets/05042c14-2ca1-40c6-be57-a02b1a0a2fef

---

## Paper Abstract

> **Title:** *GraPHIC: Sub-Nanosecond GPU-Native Kinetic Simulation of Low-Temperature and Partially Magnetized Plasmas*  
> **Manuscript:** [`GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf) (29 pages, 13 figures) · [`LaTeX`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.tex) · [`Markdown`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.md)

Unscaled kinetic particle-in-cell with Monte Carlo collisions (PIC-MCC) simulations of low-temperature and partially magnetized plasmas (spanning radio-frequency capacitive discharges for semiconductor processing, magnetron/Penning crossed-field discharges, ion sources, and electric-propulsion thrusters including Hall-effect, cusped-field (CFT/HEMPT), gridded-ion, magnetic-nozzle, and ionic-liquid electrospray devices) face severe Debye-length ($\Delta x \lesssim \lambda_D$) and plasma-frequency ($\omega_{pe}\Delta t \lesssim 0.2$) barriers requiring days to weeks ($40{,}000$–$60{,}000$ CPU core-hours) on clusters, and up to $43.2\,\mathrm{h}$ even on a single NVIDIA H100 in recent explicit GPU ports. This runtime wall has historically forced artificial permittivity or mass scaling, constrained multi-objective design optimization, and blocked the generation of large kinetic datasets needed to train generalist plasma surrogates.

This paper presents **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*), a unified GPU-native kinetic architecture spanning axisymmetric 2D3V, 2D Cartesian, spectral-azimuthal 3D3V, and hybrid 3D particle–particle/particle–mesh (P3M) topologies. GraPHIC co-designs six core advances: (i) full-step CUDA graph capture of exact energy-conserving semi-implicit (ECsim) operators with quadratic TSC B-splines and deterministic `int64` charge accumulation; (ii) hybrid multi-SM fused fine-level plus single-block persistent dynamic-shared-memory multigrid ($9.5\times 10^{-16}$ parity); (iii) single-pass native CUDA fused particle super-kernels with mixed-precision FP32 SoA storage over strictly FP64 fields, multi-level excitation/Xe(6s)/Xe²⁺/Xe³⁺ MCC, and radix-hash Coulomb collisions; (iv) asynchronous device telemetry rings; (v) Johansen–Colella cut-cell curved walls, $O(1)$ stretched sheaths, radiation-free Darwin EM, and zero-parameter 3D3V Fourier spokes ($m=0\dots M$); and (vi) coupled Bird VHS DSMC neutrals, space-charge-limited SEE, RLC/cathode circuits, view-factor ceramic redeposition, and GPU spatial-hash 3D P3M.

Validated across ten community and thruster benchmarks ($1{,}448$ automated tests) on H100, A100, and RTX 5090 GPUs, GraPHIC reaches **8.38–33.3 ps/particle-step** on explicit 2D3V spectral-tiled workloads and **0.954–1.345 ns/particle-step** on full semi-implicit multi-physics ECsim-MG+MCC+DSMC+SEE workloads while tightening conservation by orders of magnitude: it holds $|\Delta E/E_0| \le 2.60\times 10^{-12}$ over $10^5$ steps at $\Delta x/\lambda_D = 30$ (**$10^{16}\times$ tighter** than explicit CIC); reproduces Turner et al. (2013) Helium RF to $-0.40\%$/$-0.82\%$ ($0$ charge error); completes the full $500\,\mu\mathrm{s}$ ($12.5\times 10^6$-step, $18.4\mathrm{M}$-particle) Powis et al. (2025) LANDMARK He-4 Penning benchmark in **1.96 h on 1× A100** ($5.09\times$ shorter than the $10\,\mathrm{h}$ reported for PICASO-G on the same A100 GPU model), **1.17 h on 1× H100** (**19.9 ps/p-step**), **30.16 min on 8× H100 Mega** (**8.38 ps/p-step**), and **2.65 h** ($2.15\,\mathrm{h}$ uncontended) on a desktop 1× RTX 5090 with exact consensus physics ($f_{\mathrm{spoke}} = 42.2$–$43.7\,\mathrm{kHz}$); completes the $20\,\mu\mathrm{s}$ Charoy et al. (2019) Hall benchmark in **1.10 h** (**39× faster** than WarpX H100 at $43.2\,\mathrm{h}$, scaling to $131.3\mathrm{M}$ live particles at **49.0 ps/p-step** under the general `TileSmem2DEngine`); validates unscaled 2D-$rz$ SPT-100 LIF ($1.81\,\mathrm{km/s}$ MAE) in **28.3 min**, 3D3V cusp spokes ($\alpha_{\mathrm{eff}} = 1.53\times 10^{-2}$) in **10.6 min**, and full-stack Brandt HEMPT sweeps in **1.4 h** (**9.1×–15.7×** vs. ungraphed ECsim); and accelerates NSTAR ion optics + CEX Mo erosion ($38.3\,\mathrm{s}$), an unscaled $30\,\mathrm{cm}$ NSTAR ring-cusp chamber ($97.1\,\mathrm{s}$), magnetic-nozzle detachment (**1.81 min** on H100 with multi-SM axial PCR, **4.33× faster** than the initial Warp PCG solver), and hybrid P3M electrospray fragmentation + ToF ($67.0\,\mathrm{s}$, $6.61\times$ Coulomb expansion vs. PM-only). By collapsing unscaled multi-physics kinetic runs from weeks to seconds–minutes at dollars per cloud GPU trajectory, GraPHIC enables both orders-of-magnitude faster direct design optimization across low-temperature plasma devices and electric propulsion and the high-throughput kinetic data factory required to train generalist neural-operator surrogates, learned 3D-to-2D transport closures, and real-time plasma digital twins.

**Keywords:** *Low-temperature plasmas, Partially magnetized $\mathbf{E}\times\mathbf{B}$ plasmas, Particle-in-cell (PIC-MCC), Energy-Conserving Semi-Implicit Method (ECsim), CUDA graphs, Shared-memory GPU multigrid, Tile-SMEM PIC, Electric propulsion, Spectral-azimuthal 3D3V PIC, Hybrid 3D P3M, Neural-operator surrogates.*

---

## Live Real-Data GPU Simulation: Powis et al. (2025) Rotating Penning Spoke

100% real `256×256` (`~17.5M` live particles, `Δt = 40 ps`, exact FP64 Boris + exact discrete FD DST-I Poisson) frames captured directly from GraPHIC's `TileSmem2DEngine` on a single RTX 5090 (`35.4 ps/particle-step`), resolving the spontaneous `m = 1` rotating spiral spoke (`~43 kHz`) and fine-scale density-shedding filaments driving collisionless cross-field electron transport:

![GraPHIC Real GPU Simulation: Powis et al. (2025) Rotating Penning Spoke Animation](modern/paper/figures/powis2025_spoke_animation.gif)

---

## Direct 16D-to-27D Unscaled Kinetic MDO, 3D3V Sign-Off & Physics-Clean Neural Operator Inverse Design

> **Companion Manuscript:** *Direct 16D-to-26D Unscaled Kinetic Multi-Fidelity Optimization, 3D3V Azimuthal Sign-Off, and Neural Operator Modeling of Cusped-Field Plasma Thrusters*  
> **PDF & Sources:** [`GraPHIC_17D_Kinetic_MDO_Surrogate.pdf`](MDO/paper/GraPHIC_17D_Kinetic_MDO_Surrogate.pdf) (24 pages, 16 figures, Zero-Hardcoding Clean v2 + Stage 4A v3) · [`LaTeX`](MDO/paper/GraPHIC_17D_Kinetic_MDO_Surrogate.tex) · [`arXiv Bundler`](MDO/paper/build_arxiv_bundles.py) · [`HF/Zenodo Dataset Card`](surrogate-models/DATASET_CARD.md) · [`v3 Ensemble Loader`](surrogate-models/graphic_foundation_loader.py) · [`Interactive Dashboard`](MDO/viewer/mdo_dashboard.html)

Powered by GraPHIC `v1.1.0` across multi-region **NVIDIA H100 GPUs** with **zero hardcoded spatial $\alpha(z)$ profiles** (uniform SPT-100-calibrated local ECDI closure + flush external Brandt neutralizer + window-averaged 2D field export), our Clean v2 campaign spans **`10,000/10,000` (`100.00%`)** Wave 0 designs, **`1,926` full-duration (`10–15 µs`) multi-voltage (`300–700 V`) steady-state episodes**, `4/4` causal matched-bore A/B twins, `300–700 V` voltage throttle sweeps, fine-grid `0.33 mm` verification, blind prospective inverse-design verification, and **`6/6` first-principles 3D3V azimuthal PIC sign-off** runs ($\alpha_{\mathrm{prescribed}} = 0$):

- **26D Beveled/Halbach Frontier & Causal A/B:** Freeing magnet inner bevels and Halbach tilts captures **`70.0%`** (`14/20`) of the joint pre-boundary grounded ($\phi_{p85} \le 160\,\mathrm{V}$) 4D steady-state Pareto front. Exact matched-bore COTS twins prove **`2.2×–9.0×` higher efficiency** and up to **`-16.3°` tighter plumes** from magnet bevels & Halbach tilts alone, while zero-parameter 3D3V sign-off (`40k` steps, `128k` pairs, `10⁻²¹–10⁻²³` Poisson residual) confirms self-consistent emergent $\alpha_{\mathrm{eff}} = 0.032\text{–}0.123$ squarely inside the Clean v2 ECDI band (`[0.008, 0.16]`) and **`-33%` lower exit-cusp turbulent leakage** than 16D COTS rings.
- **Stage 4A `1,926`-Episode Scaling & Physics-Clean v3 Conservation Surrogates:** Grounding-balanced 27D active learning hits **`70.5%` grounded-plume yield** across `300–700 V` (**`3.9×`** 27D Sobol, **`6.4×`** 17D COTS). Pairing closed far-field boundary thrust $T_{\mathrm{exit}}$ with parameter-free ballistic plume-TOF retarded $I_a(t - \tau_{\mathrm{plume}})$ lifts within-run $\mathrm{corr}(I_a, T_{\mathrm{exit}})$ from `0.665 → 0.848`. Training a 5-model **v3** Deep Ensemble (`U-FNO`, `Transolver`, `Transolver-XL`) purely on the **4 fundamental observables** $[T_{\mathrm{exit}}, I_a, \theta_{90}, \dot{e}_{\mathrm{wall}}]$ with multi-decade $\log_{10}(\dot{e}_{\mathrm{wall}} + 10^{-4})$ erosion scaling and **exact analytical conservation laws** ($I_{\mathrm{sp},a}$, $\eta_a$, uncapped $t_{\mathrm{wall}}/\dot{e}_{\mathrm{wall}}$) reaches held-out 95%-inlier **$R^2 = 0.909$** on $\theta_{90}$ (`±1.79°` MedAE), **`0.878`** on wall life (`±0.45 khr` MedAE, `91.2%` `≥5 khr` accuracy), **`0.873`** on $I_a$ (`±0.18 A`), **`0.845`** on thrust (`±1.20 mN`), and **`0.712`** on $\eta_a$ (`±2.01%`), paired with a calibrated pre-PIC **`P(stable)` guard classifier** (**`0.818` blind ROC-AUC**, `100%` pass rate at `P ≥ 0.85`).
- **Blind Prospective Verification & New Record Champion (`cv2_v3p_05`):** Pre-registered zero-PIC v3 screening (`8,192` unseen 27D designs) was followed by full-duration `15 µs` PIC runs across `332–661 V` (**$\theta_{90}\ R^2 = 0.872$**, `±1.57°` MedAE, `9/11` grounded, `90.9%` `≥5/10 khr` accuracy), discovered new all-time efficiency champion **`cv2_v3p_05`** (`401 V` $\mathrm{Al_2O_3}$: **`48.4%` $\eta_a$**, **`94.0 khr`**, **`42.2°`**, `12.0 mN`; fresh-seed `400 V` repeat **`40.8%` / `98.4 khr` / `42.7°`**; throttling cleanly to **`42.4%` $\eta_a$ / `2,993 s` $I_{\mathrm{sp}}$ / `24.8 khr`** at `700 V`), and passed **`3/3` zero-parameter 3D3V azimuthal sign-offs** ($\alpha_{\mathrm{eff,cusp}} = 0.059\text{–}0.097$).

The reported benchmark scores summarize a group of designs. For `cv2_v3p_05`, the released ensemble predicts **6.63 mN** of thrust, while the reference PIC run measured **12.01 mN**. Use PIC to check individual designs. The [model card](surrogate-models/DATASET_CARD.md) explains how to interpret ensemble spread.

**Strict `1:1` mm-per-mm Real H100 Plasma Timelapse — Clean v2 26D Grand Champion (`cv2_26d_s2_163`, `L = 57.4 mm`, $\mathrm{Al_2O_3}$, `44.8% η`, `54.3 khr`, `0 → 14.4 µs`, with Beveled/Halbach Magnet Frustums, $\mathbf{M}$ Vectors & Directional $\mathbf{B}$-Field Streamlines):**

![GraPHIC 1:1 Real H100 Plasma Timelapse of Clean v2 26D Grand Champion cv2_26d_s2_163](MDO/paper/figures/cv2_26d_s2_163_1to1_animation.gif)

<table>
  <tr>
    <td colspan="2" align="center">
      <a href="MDO/paper/figures/fig12_cleanv2_3d_showcase.png">
        <img src="MDO/paper/figures/fig12_cleanv2_3d_showcase.png" width="100%" alt="GraPHIC Clean v2 Physics-Accurate 3D Volumetric Ray-Marched Cutaway Showcase"/>
      </a><br/>
      <b>Physics-Accurate 3D Volumetric Ray-Marched Cutaway Showcase (100% Real Clean v2 H100 Data)</b><br/>
      <sub>Exact 4-station cut-cell ceramic walls, CNC-beveled &amp; Halbach-tilted Sm<sub>2</sub>Co<sub>17</sub> frustums (+z crimson / &minus;z cobalt / aux gold), flush external neutralizer, ray-marched volumetric xenon plumes (<code>cv2_26d_s2_163</code>, <code>cv2_26d_s2_130</code>, <code>cv2_16d_s2_084</code>), and first-principles 3D3V azimuthal turbulence (&alpha; = 0).</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <a href="MDO/paper/figures/fig13_cleanv2_3d_cartesian_spoke.png">
        <img src="MDO/paper/figures/fig13_cleanv2_3d_cartesian_spoke.png" width="100%" alt="Exact 3D Cartesian Spoke Potential Reconstruction: 26D Halbach vs 16D COTS"/>
      </a><br/>
      <b>Exact 3D Cartesian Reconstruction of Cusp Spoke Potential &delta;&phi;(<i>x</i>,<i>y</i>,<i>z</i>) (&alpha;<sub>prescribed</sub> = 0, 200 ns)</b><br/>
      <sub>26D beveled/Halbach Grand Champ (<code>cv2_26d_s2_163</code>, top) damps exit-cusp turbulence (&minus;33% leakage, &alpha;<sub>eff,cusp</sub> = 0.043), whereas 16D stepped-ring COTS (<code>cv2_16d_s2_084</code>, bottom) excites an intense <i>m</i>* = 3 trefoil spoke (470 kHz) around the exit rim (&alpha;<sub>eff,cusp</sub> = 0.064).</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="MDO/paper/figures/fig10_pareto_archetypes.png">
        <img src="MDO/paper/figures/fig10_pareto_archetypes.png" width="100%" alt="Clean v2 26D 4D Pareto-Front Archetypes (Strict 1:1 Scale with Magnet Frustums &amp; B-Field Direction)"/>
      </a><br/>
      <b>Clean v2 26D 4D Pareto-Front Archetypes (Strict 1:1 Scale)</b><br/>
      <sub>Four grounded 500 V champions with magnet frustums, <b>M</b> arrows &amp; directional <b>B</b> streamlines: Grand Champ (44.8% &eta;, 54.3 khr), 33.0&deg; Razor Plume (39.2%), High-Thrust (17.0 mN, 43.0%), and 100-khr Ultra-Low Erosion.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="MDO/paper/figures/fig11_surrogate_vs_pic.png">
        <img src="MDO/paper/figures/fig11_surrogate_vs_pic.png" width="100%" alt="Clean v2 Neural Operator vs. Ground-Truth Steady PIC-MCC Evaluation"/>
      </a><br/>
      <b>Neural Operator vs. Ground-Truth Steady PIC-MCC (1:1 Fields &amp; Parity)</b><br/>
      <sub>Unseen steady-state <code>cv2_26d_s2_097</code> (Transolver 1.60 ms: 9.9% &phi; L<sub>2</sub>, 2.4% log<sub>10</sub> <i>n<sub>e</sub></i> L<sub>2</sub> with magnet outlines &amp; <b>B</b> arrows) plus 54-thruster steady validation parity.</sub>
    </td>
  </tr>
</table>

---

## Orders-of-Magnitude Faster *and* Tighter Conservation (H100 vs. Literature Baselines)

| Benchmark / Thruster Family | GraPHIC (1× H100) | Exact Matched Baseline & Speedup | Key Validated Physics & Conservation |
| :--- | :--- | :--- | :--- |
| **Powis et al. (2025) 500 µs He-4 Penning** (`256×256`, `12.5M` st, `18.4M` p) | **1.17 h** (`1× H100`, `19.9 ps/p-st`) · **30.16 min** (`8× H100 Mega`, `8.38 ps/p-st`) · **1.96 h** (`1× A100`) · **2.16 h** (`4× V100`) / **2.88 h** (`1× V100`) | **5.09× shorter wall time than PICASO-G on the same `1× A100` GPU model** (`10.0 h` reported) · **2.16 h on matched `4× V100`** vs. `82 h` reported for LTP-PIC *(span not stated)* · **2.65 h** (`2.15 h` uncontended) on desktop `1× RTX 5090` | Consensus `f_spoke = 42.2–43.9 kHz`, `n_i,0 = 5.16–5.63e15 m⁻³`, `φ_0 = -2.09..-2.27 V`, `T_e,2 = 15.0–15.1 eV`; **`78.95%` Compute SOL** (`ncu`), `2.58×` vs. Warp (`0` charge diff) |
| **Energy Conservation** ($10^5$ st, $\Delta x/\lambda_D = 30$) | $\|\Delta E/E_0\| = \mathbf{2.60 \times 10^{-12}}$ | Explicit CIC: $+7.52 \times 10^4$ (**$10^{16}\times$ tighter**) | Zero finite-grid heating ($T_e = 0.988\,\mathrm{eV}$ vs. $74{,}669\,\mathrm{eV}$) |
| **Turner et al. (2013)** He RF Exact Table I (Cases 1–2) | **17.6 min** (4.61M st, $>5.24\times 10^9$ coll.) | Hours–days CPU clusters | **$-0.40\%$**, **$-0.82\%$** vs. ref ($\le 3\%$ band), exact **$0.00\,\mathrm{C}$** error |
| **Charoy et al. (2019)** LANDMARK 2D Hall ($20\,\mu\mathrm{s}$, 4M st) | **1.10 h** (`0.148 ns/p-st` @ 25.5M p; **`49.0 ps/p-st`** @ **131.3M p** via `TileSmem2DEngine`) | **39× faster** than WarpX H100 (`43.2 h`) · **55×–458×** vs. 7-code CPU MPI (`2.5–21 d`) | $n_{i,\max} = 3.70 \times 10^{17}\,\mathrm{m}^{-3}$ (**$-0.08\%$**), $T_e = 52.6\,\mathrm{eV}$, exact cathode neutrality |
| **LANDMARK 2D Penning Spoke** (Villafana 2021) | **23.5 min** (`40 µs`, 16.1M p, **`43.7 ps/p-st`** via `TileSmem2DEngine`; `8.59 min` / `10 µs` baseline) | **418×–1,334× p-step** vs. 24-core Ultra 9 285K CPU (`58.3 ns/p-st`) | Spontaneous $m=1$ spoke @ **$42.5\,\mathrm{kHz}$** (ref `15–45`), $v_s = 3.47\,\mathrm{km/s}$, $\|\phi_0\| = 50.6\,\mathrm{V}$ |
| **SPT-100 Annular Hall 2D-$rz$** ($120\times 100$, $10\,\mu\mathrm{s}$, unscaled) | **28.3 min** (`633 st/s`, true $\varepsilon_0$ & $m_{\mathrm{Xe}}$) | Unscaled explicit 2D-$rz$ CPU PIC: weeks–months | Peak $v_{iz} = 16.36\,\mathrm{km/s}$ (**$-4.9\%$** vs. LIF), **MAE $1.81\,\mathrm{km/s}$**, `1.03e-16` Gauss |
| **Brandt (2016) Micro-HEMPT** ($10\,\mu\mathrm{s}$, full stack, 4 cases) | **1.4 h/case** (**`0.954 ns/p-st`** `L8` / **`1.345`** `L9`) | **9.1×–15.7× faster** than ungraphed ECsim (`L1`) · Multi-day CPU sweeps | Cut-cells expose $+37.7\%$ exit-lip erosion; $\theta_{90}: 61.6^\circ \to 42.6^\circ$ |
| **3D3V Azimuthal Spokes** ($m=0\dots 4$, prescribed $\alpha = 0$) | **10.6 min** (`1/0/40,000` CUDA graph) | **$10^2$–$10^3\times$ fewer DoFs** than 3D Cartesian PIC | Emergent cusp $\alpha_{\mathrm{eff}} = 1.53 \times 10^{-2}$ ($4.97\times$ above 2D local ECDI) |
| **NSTAR GIT Ion Optics + CEX** (Polk 1999; Goebel & Katz 2008) | **38.3 s** (`48×322`, $4\,\mu\mathrm{s}$, `93k` p) | **15.9× step / 17.1× p-st** vs. 24-core Ultra 9 CPU (`10.1 min`); CEX2D: min/pt, `>2–10 h` wear | $v_{iz} = 40.61\,\mathrm{km/s}$ (`-0.25%`), `0.000%` direct imp., `-58.0 V` saddle, `0.0138 mm/khr` Mo |
| **NSTAR Unscaled 30 cm Chamber** (Wirz & Katz 2005) | **97.1 s** (`60×64`, $10\,\mu\mathrm{s}$, `26.5k` p) | **7.8×–25.5×** vs. 24-core Ultra 9 CPU (`12.6–41.2 min`); 1-core explicit `~30 d/µs` | True `30 cm`, $\nabla\cdot\mathbf{B} = 6.9\times 10^{-17}$, $\mathrm{Xe}^{2+}/\mathrm{Xe}^+ = 0.156$, $F_r = 0.588$, $I_d = 12.4\,\mathrm{A}$ |
| **Magnetic Nozzle Plume** (Ahedo & Merino 2010; Takahashi 2019) | **1.81 min** (`14 µs`, `175k` st, `1,608 st/s` via multi-SM axial PCR; **`4.33×` faster** than initial `7.85 min`) | **13.1×–56.7×** vs. 24-core Ultra 9 CPU (`1.72 h`); explicit fine full-PIC: `10³–10⁴` HPC core-h | $\nabla\cdot\mathbf{B} = 9.2\times 10^{-17}$, $M_{\mathrm{pk}} = 3.23$, $F = 1.107\,F_0$, **$+5.56^\circ$ inward detachment**, `1.01e-13` Poisson res |
| **Electrospray ILIS Hybrid P3M** (Lozano 2005; Miller 2020) | **67.0 s** P3M / **17.8 s** PM-only (`100 ns`) | **5.03×** vs. 24-core Ultra 9 spatial-hash P3M (`5.63 min`); direct O(N²) CPU: hours–days | $E_{\mathrm{tip}} = 1.21\times 10^8\,\mathrm{V/m}$, $I_{\mathrm{sp}} = 2{,}885\,\mathrm{s}$, **$\theta_{95} = 20.2^\circ$ vs. $3.1^\circ$ PM-only ($6.61\times$)** |

---

## Benchmark Figures Gallery (All 13 Manuscript Figures)

Every benchmark plot below is generated directly from verified GPU runs in [`modern/paper/figures/`](modern/paper/figures/) (click any figure to open full resolution).

<table>
  <tr>
    <td colspan="2" align="center">
      <a href="modern/paper/figures/fig13_powis2025_spoke_snapshots.png">
        <img src="modern/paper/figures/fig13_powis2025_spoke_snapshots.png" width="100%" alt="Powis et al. (2025) Penning Geometry and 500 us Spoke Snapshots"/>
      </a><br/>
      <b>Powis et al. (2025) 500 &mu;s He-4 Penning Cavity &amp; Instantaneous <i>m</i> = 1 Spiral Spoke Snapshots</b><br/>
      <sub>257&times;257 grid, 12.5M steps, ~18.4M live particles across independent 1&times; A100, 8&times; H100 Mega, and 1&times; RTX 5090 runs.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig12_powis2025_cross_gpu.png">
        <img src="modern/paper/figures/fig12_powis2025_cross_gpu.png" width="100%" alt="Powis et al. (2025) Cross-GPU Verification and Strong Scaling"/>
      </a><br/>
      <b>Powis et al. (2025) Cross-GPU Verification &amp; Strong Scaling</b><br/>
      <sub>Inside the Powis et al. reference band (<i>n<sub>i</sub></i>, &phi;, <i>T<sub>e</sub></i> to &lt;0.04 eV); 1.96 h on 1&times; A100 vs. 10.0 h reported for PICASO-G on the same GPU model (<b>5.09&times;</b>), and 30.2 min on 8&times; H100 Mega.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig8_charoy2019_hall.png">
        <img src="modern/paper/figures/fig8_charoy2019_hall.png" width="100%" alt="Charoy et al. (2019) LANDMARK 2D Hall Thruster Benchmark"/>
      </a><br/>
      <b>Charoy et al. (2019) LANDMARK 2D Hall Thruster</b><br/>
      <sub>20 &mu;s (4M steps) in <b>1.10 h</b> on 1&times; H100 (<b>39&times;</b> vs. WarpX H100); <i>n</i><sub><i>i</i>,max</sub> within &minus;0.08% and <i>T</i><sub><i>e</i>,max</sub> = 52.6 eV inside the 7-code consensus band.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig1_energy_conservation.png">
        <img src="modern/paper/figures/fig1_energy_conservation.png" width="100%" alt="Community Benchmark 1: 100k-Step Energy Conservation"/>
      </a><br/>
      <b>Community Benchmark #1: 10<sup>5</sup>-Step Energy Conservation</b><br/>
      <sub>Exact ECsim-MG holds |&Delta;<i>E</i>/<i>E</i><sub>0</sub>| &le; 2.60&times;10<sup>&minus;12</sup> up to &Delta;<i>x</i>/&lambda;<sub><i>D</i></sub> = 30 (<b>10<sup>16</sup>&times; tighter</b> than Explicit CIC, zero finite-grid heating).</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig2_turner2013_profiles.png">
        <img src="modern/paper/figures/fig2_turner2013_profiles.png" width="100%" alt="Community Benchmark 2: Turner et al. (2013) Helium RF-CCP"/>
      </a><br/>
      <b>Community Benchmark #2: Turner et al. (2013) He RF-CCP</b><br/>
      <sub>Exact Table I Cases 1 &amp; 2 on 1&times; H100 (4.61M steps in 17.6 min), matching published midplane targets within <b>&minus;0.40%</b> and <b>&minus;0.82%</b> (&le;3% band, 0.00 C error).</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig3_ablation_3gpu.png">
        <img src="modern/paper/figures/fig3_ablation_3gpu.png" width="100%" alt="10-Rung Cross-GPU Performance Ablation Ladder"/>
      </a><br/>
      <b>10-Rung (L0–L9) Cross-GPU Ablation Ladder</b><br/>
      <sub>RTX 5090, A100, and H100 (~1.6M particles): crosses sub-nanosecond latency at L8 (<b>0.954 ns/p-step</b> H100) and achieves <b>9.1&times;–15.7&times;</b> speedup over ungraphed ECsim-MG.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig4_sheath_and_brandt10us.png">
        <img src="modern/paper/figures/fig4_sheath_and_brandt10us.png" width="100%" alt="Stretched-Mesh Sheath Convergence and Brandt Micro-HEMPT Pareto"/>
      </a><br/>
      <b>Stretched-Mesh Sheaths &amp; Brandt (2016) Micro-HEMPT Pareto</b><br/>
      <sub>7.71&times;–25.56&times; L2 sheath error reduction (0.048% wall <i>E<sub>r</sub></i> error) and 4&times; H100 10 &mu;s thrust vs. divergence (&theta;<sub>90</sub>) vs. ceramic breakthrough lifetime trade-off.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig5_3d3v_spokes_alpha_eff.png">
        <img src="modern/paper/figures/fig5_3d3v_spokes_alpha_eff.png" width="100%" alt="First-Principles 3D3V Azimuthal Spokes Emergent Mobility"/>
      </a><br/>
      <b>First-Principles 3D3V Azimuthal Spokes (&alpha; = 0)</b><br/>
      <sub>2&times; H100 (<i>m</i> = 0..4, 10.6 min): spontaneous <i>m</i> = 1 burst yields emergent &alpha;<sub>eff</sub> = 1.53&times;10<sup>&minus;2</sup> inside the empirical Hall/CFT band (5&times;–6&times; above 2D local ECDI).</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig6_3d_cartesian_spoke.png">
        <img src="modern/paper/figures/fig6_3d_cartesian_spoke.png" width="100%" alt="Exact 3D Cartesian Reconstruction of Cusp Spoke Potential"/>
      </a><br/>
      <b>3D Cartesian Reconstruction of Cusp Spoke Potential</b><br/>
      <sub>Saturated &delta;&phi;(<i>x</i>,<i>y</i>,<i>z</i>) at <i>t</i> = 200 ns revealing spontaneous transition from an upstream <i>m</i> = 1 dipole spoke to a downstream <i>m</i> = 3 trefoil across the cusp midplane.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig7_2d_thruster_fields.png">
        <img src="modern/paper/figures/fig7_2d_thruster_fields.png" width="100%" alt="Brandt (2016) Micro-HEMPT 2D-rz Plasma Fields"/>
      </a><br/>
      <b>Brandt (2016) Micro-HEMPT 2D-<i>rz</i> Cut-Cell Fields</b><br/>
      <sub>10 &mu;s (2.5M steps) Straight 0&deg; vs. Diverging +8.1&deg; Al<sub>2</sub>O<sub>3</sub> nozzles: &phi;(<i>r</i>,<i>z</i>), log<sub>10</sub> <i>n<sub>e</sub></i> cusp trapping, and |<i>v<sub>i</sub></i>| exit-cusp acceleration.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig9_spt100_annular_hall.png">
        <img src="modern/paper/figures/fig9_spt100_annular_hall.png" width="100%" alt="Unscaled 2D-rz SPT-100 Annular Hall Thruster and LIF Validation"/>
      </a><br/>
      <b>Unscaled 2D-<i>rz</i> SPT-100 Annular Hall &amp; Xe<sup>+</sup> LIF Validation</b><br/>
      <sub>10 &mu;s (1M steps) in <b>28.3 min</b> on 1&times; H100 (true &varepsilon;<sub>0</sub>, <i>m</i><sub>Xe</sub>): magnetic-lens potential, center-pole plume convergence jet, and <b>1.81 km/s MAE</b> vs. experimental LIF.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig10_nstar_git_cross_sections.png">
        <img src="modern/paper/figures/fig10_nstar_git_cross_sections.png" width="100%" alt="NSTAR 30 cm Gridded Ion Thruster Ion Optics and Discharge Chamber"/>
      </a><br/>
      <b>NSTAR 30 cm Gridded Ion Thruster: Optics + CEX &amp; Chamber</b><br/>
      <sub>Ion optics (38.3 s: 40.61 km/s beamlet, &minus;58.0 V saddle, 0.0138 mm/khr Mo wear) and unscaled 30 cm 3-ring-cusp chamber (97.1 s: <i>F<sub>r</sub></i> = 0.588, Xe<sup>2+</sup>/Xe<sup>+</sup> = 0.156).</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig11_penning_nozzle_electrospray.png">
        <img src="modern/paper/figures/fig11_penning_nozzle_electrospray.png" width="100%" alt="Universal EP Cross-Sections: Penning Spoke, Magnetic Nozzle, and Electrospray P3M"/>
      </a><br/>
      <b>Universal EP: Penning Spoke, Magnetic Nozzle &amp; Electrospray P3M</b><br/>
      <sub>LANDMARK Penning (42.5 kHz spoke), magnetic nozzle (1.81 min PCR, <i>M</i><sub>pk</sub> = 3.23, <b>+5.56&deg;</b> detachment), and ILIS P3M + ToF (67.0 s, <b>6.61&times;</b> Coulomb expansion vs. PM-only).</sub>
    </td>
  </tr>
</table>

---

## 4K GPU-Ray-Marched 3D Showcase (100% Real NVIDIA H100 Simulation Data)

Every volumetric plasma cloud, magnetic flux ribbon, and discrete electrospray ion below is ray-marched directly on RTX 5090 CUDA from the actual NVIDIA H100 simulation outputs — plus an offline **60 FPS Interactive 9-Scene WebGL2 3D Viewer** in [`modern/visualization/graphic_3d_showcase.html`](modern/visualization/graphic_3d_showcase.html).

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig10_3d_thruster_showcase.png">
        <img src="modern/paper/figures/fig10_3d_thruster_showcase.png" width="100%" alt="GraPHIC 3D Showcase: SPT-100, Charoy ECDI, Brandt HEMPT, 3D3V Spoke"/>
      </a><br/>
      <b>Hall, HEMPT &amp; 3D3V Spoke 4K Showcase</b><br/>
      <sub>SPT-100 annular Hall, Charoy ECDI, Brandt micro-HEMPT, and 3D3V magnetic-cusp spoke.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <a href="modern/paper/figures/fig11_universal_ep_3d_showcase.png">
        <img src="modern/paper/figures/fig11_universal_ep_3d_showcase.png" width="100%" alt="GraPHIC Universal EP 3D Showcase: NSTAR Optics, NSTAR 30 cm Chamber, Penning Spoke, Magnetic Nozzle, Electrospray P3M + ToF"/>
      </a><br/>
      <b>Universal Electric Propulsion 4K Showcase</b><br/>
      <sub>NSTAR ion optics &amp; 30 cm chamber, Penning spoke, magnetic nozzle detachment, and electrospray ILIS P3M + ToF.</sub>
    </td>
  </tr>
</table>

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
python -m pip install -e ".[viz,test]"
```

Run the CPU and CUDA verification suite.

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
from graphic.pic2d.electrospray_p3m import ElectrosprayConfig, ElectrosprayP3MSimulation, P3MConfig
```

---

## Manuscript, Interactive 3D & Reproducibility

- **Compiled 29-Page Engine Manuscript (13 Figures, 0 Overfulls):** [`modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.pdf)
- **Compiled 24-Page 17D-to-27D Kinetic MDO & Surrogate Manuscript (13 Figures, 0 Overfulls):** [`MDO/paper/GraPHIC_17D_Kinetic_MDO_Surrogate.pdf`](MDO/paper/GraPHIC_17D_Kinetic_MDO_Surrogate.pdf) · [`LaTeX`](MDO/paper/GraPHIC_17D_Kinetic_MDO_Surrogate.tex) · [`arXiv Packager`](MDO/paper/build_arxiv_bundles.py)
- **Paper Sources (LaTeX & Markdown):** [`modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.tex`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.tex) · [`modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.md`](modern/paper/GraPHIC_GPU_Kinetic_Plasma_Simulation.md)
- **Interactive 60 FPS WebGL2 3D Thruster Showcase (9 Real H100 Scenes):** [`modern/visualization/graphic_3d_showcase.html`](modern/visualization/graphic_3d_showcase.html)
- **RTX 5090 / CUDA Warp 4K 3D Ray-Marchers:** [`modern/scripts/render_3d_thruster_showcase.py`](modern/scripts/render_3d_thruster_showcase.py) · [`modern/scripts/render_3d_universal_ep.py`](modern/scripts/render_3d_universal_ep.py)
- **Runnable Thruster Examples Gallery:** [`modern/examples/README.md`](modern/examples/README.md)
- **Live Engineering & Verification Tracker:** [`PHYSICS_TRACKER.html`](PHYSICS_TRACKER.html)
- **Cross-Section Provenance Tables (SHA-256 pinned):** [`modern/spec/`](modern/spec)

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
