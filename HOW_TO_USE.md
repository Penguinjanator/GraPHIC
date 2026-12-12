# How to Set Up, Use, and Run Simulations with GraPHIC

**GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*) is a GPU-native, CUDA-graph-captured kinetic plasma simulator (PIC-MCC/DSMC, Exact ECsim-MG, 3D3V spectral-azimuthal spokes, and hybrid 3D GPU P3M) spanning the electric-propulsion spectrum.

This guide is written for **both humans and AI agents** so you can install, verify, run any built-in thruster benchmark, write custom parameter sweeps or new thruster simulations in Python, visualize outputs, and scale out to cloud GPUs without guesswork.

> **AI Agents:** For a compact, machine-scannable contract of repository paths, exact APIs, invariants, and test gates, also read [`AGENTS.md`](AGENTS.md).

---

For **Studio and the five pretrained models**, go to [AI Twin and PIC validation](#ai-twin-and-pic-validation). For **local CUDA, Vertex AI or an SSH tunnel**, see [Studio PIC runs](#studio-pic-runs-from-a-local-desktop).

## 1. Prerequisites

| Component | Recommended (Production GPU) | Minimum (CPU / Smoke Testing) |
| :--- | :--- | :--- |
| **OS** | Linux (Ubuntu 22.04+) or Windows 10/11 | Linux, Windows, or macOS |
| **Python** | 3.10 – 3.12 | 3.10+ |
| **GPU** | NVIDIA CUDA GPU (RTX 3090/4090/5090, L4, A100, H100; CUDA 12+) | None required for CPU inference or quick CPU PIC runs |
| **Core packages** | `numpy>=1.24,<3`, `warp-lang>=1.14,<2`, `scipy>=1.11` | Same dependencies |
| **AI Twin** | The `studio` extra installs `torch>=2.2` | Same installation on CPU or Apple Silicon, no cloud account required |
| **Optional** | `matplotlib` (figures), `pytest` (tests), `nvcc` (compiles custom native CUDA C++ `.cu` hot-path kernels: `TileSmem2DEngine`, super-particle, ECsim-MG, DSMC) | `pytest>=8` |

---

## 2. Quick Install & Verification

### Option 1 · Core simulator CLI from PyPI

The core package includes SHA-256-pinned cross sections and CUDA C++ kernel sources. For the five-model AI Twin, use the [Studio install](#ai-twin-and-pic-validation).

```bash
python -m pip install --upgrade graphic-pic

# Verify GPU visibility, bundled cross sections, and CLI presets
graphic info

# Run a short CPU check. Use --device cuda for an NVIDIA GPU.
graphic run git-optics --quick --device cpu
```

### Option 2 · Source checkout for benchmarks, tests and visualization

**Linux / macOS (`bash`):**
```bash
git clone https://github.com/terrorproforma/GraPHIC.git
cd GraPHIC
pip install -e ".[viz,test]"
```

**Windows (`PowerShell`):**
```powershell
git clone https://github.com/terrorproforma/GraPHIC.git
cd GraPHIC
pip install -e ".[viz,test]"
```

### AI Twin and PIC validation

The [GraPHIC package on PyPI](https://pypi.org/project/graphic-pic/) includes Studio, the CFT design builder and the model architectures. In a fresh Python 3.10+ environment on Linux, macOS or Windows PowerShell, install the wheel and download the [public v3 weights](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3). No repository clone is required.

```bash
python -m pip install --upgrade "graphic-pic[studio]"
graphic models download
graphic studio --open
```

For version 1.2.1, use `python -m pip install "graphic-pic[studio]==1.2.1"`. The [GitHub release](https://github.com/terrorproforma/GraPHIC/releases/tag/v1.2.1) includes the wheel, source archive and SHA-256 checksums.

For development, replace the first command with `python -m pip install -e ".[studio]"` from the root of a current checkout. The download and launch commands are the same.

**First check without cloud charges.** Open [Studio](http://127.0.0.1:8765/). Select `cv2_v3p_05`, wait for the five models to load and change the anode voltage. Open the settings next to **Stop** and select CFT/HEMPT, local CPU and quick mode. At Δt = 8 ps, a duration of 0.00048 µs gives 60 steps. Run PIC and open **Validation**. Expect the final transient readings and field maps. Percentage errors stay hidden until the run qualifies. This checks the workflow in a short run.

For a scriptable inference check, see the [Python example](surrogate-models/DATASET_CARD.md#quickstart-python-usage). The [model guide](surrogate-models/README.md#ai-twin-v3) lists the files and the [campaign guide](MDO/README.md#compare-a-cft-campaign-in-studio) covers importing existing results.

The downloader checks the 159 MiB archive against a pinned SHA-256 before installing the model files. Running it again checks the installed files. The release contains two fine-tuned models, three trained from scratch, both sets of normalization statistics and the separate stability classifier. Training data and user runs stay out of the release. Restart Studio after installing weights.

| Data | Wheel default | Editable checkout default |
| --- | --- | --- |
| Model bundle | `~/.graphic/ai-twin-v3` | `out/ai-twin-v3` |
| Reports and summaries | `~/.graphic/studio/runs` and `index` | `out/studio/runs` and `index` |
| Training episodes | `~/.graphic/studio/episodes` | `out/studio/episodes` |
| Candidates | `~/.graphic/studio/candidates` | `out/studio/candidates` |

Here `~` means your user home directory. Set `GRAPHIC_HOME` to replace `~/.graphic` or the checkout’s `out/` directory. Set `GRAPHIC_STUDIO_DATA` to override only the `studio/` directory. Use consistent settings for download, launch, campaign import and training. Studio uses `--model-dir` when supplied. Otherwise it looks for `ai-twin-v3` under the data root and uses local training outputs directly under that root only when the bundle directory is absent.

**Design and simulate.** Change a CFT/HEMPT design in the inspector. The Twin runs locally on CUDA, Apple MPS plus CPU, or CPU. Starting PIC freezes the exact 27 inputs, ensemble prediction, field grids and member spread before dispatch. Changing the editor later leaves this record intact. Without weights, PIC can still run and collect eligible data. The Twin does not cover SPT-100.

**Compare a saved run.** Click **Compare** beside Live PIC or open **Validation**. A completed CFT run opens this view automatically. Select a run under **Run history**. The left inspector shows its saved inputs and highlights differences from the preset. The center shows the matching prediction, PIC readings and field maps. Copy the browser address to reopen that report on the same Studio server. **Load design** restores the inputs for editing. **Export report** downloads the comparison as JSON.

**Read a short run.** Last PIC shows the final available thrust, current and plume potential. Older histories may only have interval diagnostics. These readings describe startup and can use different estimators than steady performance. Dashes mean unavailable data. Studio keeps these readings out of accuracy statistics and training. **Set up 15 µs run** restores the design and opens settings for a fresh full run. Check the GPU and runtime cap before starting. The estimate and optional cap adjustment do not launch a job.

**Recover a cloud result.** From localhost, choose **Find Vertex runs**, pick a timestamp and job ID, then **Open saved result**. Studio reads the configured GCS bucket using local gcloud credentials. It checks the saved request and final CFT frame and opens the local record if one exists. If the original prediction is unavailable, Studio labels its new local inference **Recomputed Twin**. Legacy snapshots without all 27 inputs cannot be matched safely. Recovery never submits a GPU job.

**Score a qualified run.** The performance table compares thrust, specific impulse, anode efficiency, divergence, erosion and current. Signed relative error is 100 × (Twin − PIC) / |PIC| and is undefined for zero PIC. Within σ means the absolute difference fits inside one standard deviation across the five models. Ensemble spread can underestimate error. It is not a calibrated confidence interval.

The maps share a scale for the two sources and use a zero-centered scale for Twin minus PIC. They compare potential and log₁₀ electron density at common plasma nodes. The 97 × 129 Twin grid is sampled at matching PIC coordinates, usually 49 × 65 on CUDA and 25 × 33 in CPU quick mode. Hover to inspect values. Coarse PIC resolution can contribute to discrepancies.

**Read convergence.** The worker samples exit momentum and net anode charge at 0.5 µs intervals and completion. At 8 ps, reaching 10 µs takes 1,250,000 steps, so use a GPU for this check. The default screening heuristic requires a completed, non-quick run of at least 10 µs, populated plume and exit, available erosion, valid potential and field diagnostics, and ≤20% change in mean thrust and current between the last two 2 µs windows, relative to the larger mean. It also excludes weak beams, current-floor values and efficiencies outside (0, 100]%. Passing this screen alone cannot establish physical convergence. Accepted runs use the campaign post-ignition integrator with plume transit delay for current. Field averages cover the final 1 µs for potential, densities and electron temperature. Ion velocities use the final state. Short runs display transient maps without scoring against steady-state targets.

#### Run history and retraining

Validation uses the latest qualified run per design and model bundle. [Imported campaigns](MDO/README.md#compare-a-cft-campaign-in-studio) have separate retrospective scores and never enter the training pool.

Qualified new runs automatically save native-grid episodes in the Studio `episodes/` directory. Once there are at least three distinct designs, train and review a separate candidate.

```bash
graphic models retrain --epochs 1 --device cpu
graphic studio --model-dir "CANDIDATE_PATH" --port 8766 --open
```

Replace `CANDIDATE_PATH` with the candidate path printed by the training command. Use `--device cuda` on an available CUDA machine. Fine-tuning starts from v3, groups repeated designs for a deterministic holdout, and trains each member against measured targets only. Coarse-grid episodes use canonical geometry inputs with model outputs sampled on the native nodes. The classifier and normalization remain fixed. Check each member’s before/after holdout loss in `report.json`, then evaluate on independent PIC designs before adopting a candidate. The minimum dataset size only supports a pipeline check. No candidate is promoted automatically.

#### Troubleshooting the Twin

| Symptom | What to check |
| --- | --- |
| `graphic models` is missing | Activate the environment where you installed Studio. Check `python -m graphic --version` and `python -m graphic models --help`. If needed, repeat the Studio install above. |
| Studio shows “AI Twin unavailable” | Run `graphic models download` in the same Python environment, then restart the server. Check `torch_available` and `surrogate.checkpoints_present` at [local health](http://127.0.0.1:8765/api/health). |
| Download or verification fails | Check access to the [release assets](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3). If installed files fail verification, move the reported `ai-twin-v3` directory aside and rerun the downloader. Keep any locally trained models separate. |
| Validation shows no scores | Check the run status and the convergence reason. Short or interrupted runs cannot supply steady-state scores. A run without a frozen prediction cannot supply prediction errors. |
| The campaign viewer is already using port 8765 | Run `graphic studio --port 8766 --open`. |

### Studio PIC runs from a local desktop

Start `graphic studio` and open [Studio](http://127.0.0.1:8765/). Open the settings button next to **Stop**. Choose the solver and compute target, then enter **Δt in picoseconds** and **duration in microseconds**. An 8 ps timestep over 15 µs gives 1,875,000 steps. Studio rounds fractional counts up to the next whole step and shows the resulting duration. Leave **Steps per frame** empty for automatic sampling.

- **Local CPU** supports short checks up to 10,000 steps. Start with the default 60-step quick case. **Local CUDA** requires a CUDA device visible to NVIDIA Warp. Apple MPS accelerates the AI Twin only.
- **GCP · Vertex AI Spot** runs a new, billable single-GPU job on the project's existing Vertex infrastructure. Sign in with `gcloud auth login` and select **Check access** to check read access to Vertex and GCS. This check allocates no GPU and does not verify launch quota. Choose A100 or H100 and a runtime cap in minutes. Confirm the launch after reviewing the project and settings. Studio uses the project, bucket and pinned image from [the campaign launcher](MDO/gcp/campaign_launcher.py) in `us-central1`. Each job uploads the solver and design and writes the latest available field snapshot under `gs://<bucket>/studio/<job_id>/`. Existing campaigns are independent. Spot capacity can be interrupted. Studio does not automatically resubmit jobs.
- **GPU VM · SSH tunnel** connects to an existing CUDA machine running the same Studio version. Run `graphic studio --host 127.0.0.1 --port 8765` on the VM. On your desktop, use the commands below in separate terminals. Replace `INSTANCE` and `ZONE` with the Compute Engine VM name and zone. Keep the tunnel open. The desktop records the prediction before sending the design to the VM. The VM can run PIC without model weights.

```bash
gcloud compute ssh INSTANCE --zone ZONE -- -N -L 127.0.0.1:18765:127.0.0.1:8765
graphic studio --gpu-port 18765
```

For CFT on a Vertex A100, the wall estimate includes a rough allowance from one cold run of about 150 seconds for provisioning, 160 seconds for initial compilation and another 66 seconds at the first resampling step (2,000). Spot waits vary. Other targets show solver time only. The first estimate uses short local CPU measurements or a rough GPU reference of 135 steps/s from the warm portion of a short Studio CFT run on an A100. Machine, grid, particle population and sampling interval can change performance considerably. Later estimates use the latest completed run on that target with the same solver and quick setting. While running, Studio reports the worker's measured steps per second over up to eight frame intervals and divides remaining steps by that rate. Vertex startup, queue time and first-time CUDA compilation can take several minutes. Vertex samples the latest GCS frame every few seconds, so intermediate frames may be skipped.

Refreshing Studio reattaches to a running job while the local server stays up. Closing a tab leaves the solver running. Use **Stop** to request cancellation. If your local server is lost, check the job ID in the Vertex console or run `gcloud ai custom-jobs list --region us-central1` and look for `graphic-studio-<job_id>`. **Export Design JSON** includes the run plan, remote ID and last received frame.

#### Studio API

| Request | Result |
| --- | --- |
| `GET /api/health` | Check runtime, GPU availability and model installation |
| `GET /api/presets` | Available designs with their full parameter sets and reference PIC metrics |
| `POST /api/predict` | Submit `{"preset_id":"cv2_v3p_05"}` or `{"params":{...}}` for local inference. Send the full edited parameter set to reproduce a design. |
| `POST /api/diagnose` | Analyze an existing simulation result by supplying a file path or a run object |
| `POST /api/sim/plan` | Preview steps, simulated duration and estimated wall time without submitting a job |
| `POST /api/sim/check` | Check remote access with `{"device":"vertex"}` or `{"device":"tunnel"}` without launching a GPU |
| `POST /api/sim/start` | Start the requested simulation and return the job ID and stream URL |
| `GET /api/sim/active` | List active jobs on this Studio server |
| `GET /api/sim/stream?job_id=<id>` | Stream phases, frames and completion events |
| `POST /api/sim/stop` | Request cancellation with `{"job_id":"<id>"}` |
| `GET /api/validation` | List saved summaries |
| `GET /api/validation?job_id=<id>` | Read the saved prediction and, after completion, the comparison report |

Use `preset` for simulation requests and `preset_id` for predictions. Plan and start accept the same JSON. For a fixed step count, supply `steps`. For a physical duration, supply `duration_us` and exactly one of `dt_ps` or `dt_s`. Remote start, check and stop requests require local access with the `X-Studio-Cloud: 1` header. The following example previews 2,000 steps with `POST /api/sim/plan`. Sending it to `/api/sim/start` would incur cloud charges.

```json
{"preset":"cv2_v3p_05","device":"vertex","gpu":"a100","timeout_min":10,"dt_ps":8,"duration_us":0.016}
```

### Verify Your Installation & GPU

```bash
# 1. Confirm CLI, package import, CUDA device visibility, and Xenon SHA-256 integrity
graphic info
graphic list

# 2. Run the smoke tests from a checkout with the test extra installed
pytest modern/tests/pic2d/test_pic2d_git_optics.py modern/tests/pic2d/test_pic2d_electrospray_p3m.py -q
```

If you don't want to editable-install the package yet, you can run directly from the repo root by setting `PYTHONPATH`:
- **Linux/macOS:** `export PYTHONPATH=modern/src:modern`
- **Windows PowerShell:** `$env:PYTHONPATH = "modern\src;modern"`

> **First-run Warp JIT note:** The very first time you execute a solver on a fresh machine, NVIDIA Warp compiles its CUDA/LLVM kernels to a local cache (`~/.cache/warp` or `%LOCALAPPDATA%\NVIDIA\warp`). That one-time compile takes ~10–30 s; every subsequent run reuses the cached PTX/LLVM binaries immediately.

---

## 3. Running Built-In Thruster Benchmarks (CLI)

Every electric-propulsion regime in GraPHIC ships with a turnkey CLI script under `modern/scripts/bench_paper_*.py`.

**Rule of thumb:**
- Pass **`--quick`** for a fast 5–30 s smoke run to verify setup, inspect JSON schema, or iterate on code.
- Omit `--quick` for the **full publication-fidelity run** (measured on NVIDIA H100 / RTX 5090).
- Pass **`--device cuda`** (default on GPU machines) or **`--device cpu`** (multi-core LLVM Warp fallback).
- Pass **`--output-json path/to/out.json`** (and optionally **`--output-md path/to/out.md`** and **`--output-snapshot path/to/snap.npz`**) to save structured diagnostics and 2D/3D field snapshots for post-processing or plotting.

| Thruster Family / Benchmark | Script (`modern/scripts/...`) | Quick Smoke (`--quick`) | Full Run (`1× H100` wall-clock) |
| :--- | :--- | :--- | :--- |
| **Powis (2025) 500 µs He-4 Penning (1×–8× GPU)** | `bench_paper_powis2025.py` | `python modern/scripts/bench_paper_powis2025.py --quick --device cuda` | **1.17 h** (1× H100, `19.9 ps/p-st`) / **30.16 min** (8× H100 Mega, `8.38 ps/p-st`) / **1.96 h** (1× A100, `5.09×` vs. PICASO-G) |
| **Hall Thruster 2D Axial-Azimuthal ECDI (Charoy 2019)** | `bench_paper_charoy2019.py` | `python modern/scripts/bench_paper_charoy2019.py --quick --device cuda` | **1.10 h** (`20 µs`, `39×` vs. WarpX H100; **`49.0 ps/p-step`** at `131.3M` p via `TileSmem2DEngine`) |
| **Annular Hall Thruster 2D-rz (SPT-100 vs. LIF)** | `bench_paper_spt100.py` | `python modern/scripts/bench_paper_spt100.py --quick --device cuda` | **28.3 min** (`10 µs`, `120×100`, Exact ECsim-MG) |
| **Cusped-Field / HEMPT 10-Rung GPU Ablation** | `bench_paper_ablation_ladder.py` | `python modern/scripts/bench_paper_ablation_ladder.py --quick --device cuda` | ~3 min (all 10 ablation rungs, `0.954 ns/p-step` at `L8`) |
| **Gridded Ion Thruster — NSTAR Single-Aperture Optics + CEX** | `bench_paper_git_optics.py` | `python modern/scripts/bench_paper_git_optics.py --quick --device cuda` | **38.3 s** (`4 µs`, `48×322`, `0.0%` imp.) |
| **Gridded Ion Thruster — Unscaled 30 cm Ring-Cusp Chamber** | `bench_paper_git_discharge.py` | `python modern/scripts/bench_paper_git_discharge.py --quick --device cuda` | **97.1 s** (`10 µs`, Xe/Xe⁺/Xe²⁺) |
| **Penning Crossed-Field Spoke (LANDMARK 2D)** | `bench_paper_penning_spoke.py` | `python modern/scripts/bench_paper_penning_spoke.py --quick --device cuda` | **23.5 min** (`40 µs`, `16.1M` p, **`43.7 ps/p-step`** via `TileSmem2DEngine`; `8.59 min` / `10 µs` baseline) |
| **Magnetic Nozzle / Helicon Plume & Detachment** | `bench_paper_magnetic_nozzle.py` | `python modern/scripts/bench_paper_magnetic_nozzle.py --quick --device cuda` | **1.81 min** (`14 µs`, `175k` st, **`4.33×` faster** via multi-SM axial PCR, Ar⁺, `M_pk = 3.23`) |
| **Electrospray / ILIS Hybrid 3D GPU P3M + 0.50 m ToF** | `bench_paper_electrospray.py` | `python modern/scripts/bench_paper_electrospray.py --quick --device cuda` | **67.0 s** (`100 ns`, P3M) / **17.8 s** (PM-only) |
| **3D3V Spectral-Azimuthal Spokes (Zero Tunable $\alpha$)** | `bench_paper_3d3v_spokes.py` | `python modern/scripts/bench_paper_3d3v_spokes.py --quick --device cuda` | **10.6 min** (`1×` or `2× H100` NCCL) |
| **100k-Step Energy Conservation (ECsim vs. Explicit)** | `bench_paper_energy_conservation.py` | `python modern/scripts/bench_paper_energy_conservation.py --quick --device cuda` | ~90 s (`100,000` steps) |
| **Turner et al. (2013) 1D3V Helium RF-CCP** | `bench_paper_turner2013.py` | `python modern/scripts/bench_paper_turner2013.py --quick --device cuda` | ~2 min (Cases 1–4) |

### Example: Full NSTAR Ion Optics Run with JSON + 2D Snapshot Export

```bash
python modern/scripts/bench_paper_git_optics.py \
  --device cuda \
  --duration-us 4.0 \
  --v-screen 1100 \
  --v-accel -180 \
  --output-json out/nstar_optics.json \
  --output-md out/nstar_optics.md \
  --output-snapshot out/nstar_optics_snap.npz
```

To discover all available CLI options on any script, run:

```bash
python modern/scripts/bench_paper_<name>.py --help
```

---

## 4. Choosing the Right Solver Engine

| Physics / Geometry Problem | Recommended Python Entrypoint | Key Capabilities |
| :--- | :--- | :--- |
| **General axisymmetric 2D-rz thruster** (Hall, CFT/HEMPT, custom channel + ceramic walls + magnetic topology) | `graphic.pic2d.simulation.PIC2DSimulation` (or `annular_hall.build_spt100_pic_config`) | Exact ECsim-MG, stretched meshes, cut-cell boundaries, Vaughan SEE, sputtering, spatial neutrals, MCC, Coulomb collisions, CUDA-graph capture |
| **2D axial-azimuthal ($x$–$y$) Hall ECDI** (periodic in $y$) | `graphic.pic2d.landmark_hall_2d.LandmarkHall2DSolver` | Shared-memory FFT + multi-SM PCR (`TileSmem2DEngine`), explicit or Exact ECsim, CUDA-graph super-step, **`49.0 ps/p-step`** at `131.3M` p on H100 |
| **2D crossed-field Penning spoke** ($x$–$y$ grounded box) | `graphic.pic2d.landmark_penning_2d.LandmarkPenning2DSolver` / `graphic.pic2d.powis2025_tile.Powis2025TileSolver` | 2D SMEM DST-I + PCR (`TileSmem2DEngine`), `43.7 ps/p-step` general exact-`int64`; `8.38–33.3 ps/p-step` (`5.09×–19.9×` vs. PICASO-G) on 1× A100 / 1×–8× H100 Mega |
| **Reusable 2D GPU PIC/Poisson primitives** | `graphic.pic2d.cuda_tile_engine.TileSmem2DEngine` | Arbitrary-grid `32×32` Tile-SMEM exact `int64` CIC, SMEM FFT/DST-I + $O(\log_2 N)$ multi-SM PCR, variable-coeff axial PCR + warp-shuffle PCG, adaptive dual-path native CUDA push+deposit |
| **Ion optics / electrostatic accelerator grids** | `graphic.pic2d.git_ion_optics.NSTAROpticsSolver` | Cylindrical MG + Boltzmann electrons, Clausing neutral gas, CEX erosion, `~1e-15` FP64 Poisson residual |
| **Ring-cusp gridded-ion discharge chamber** | `graphic.pic2d.git_discharge.GITDischargeSolver` | Biot-Savart exact $\nabla\cdot\mathbf{B}=0$ ring cusps, Xe/Xe⁺/Xe²⁺, primary + thermal electrons, Exact ECsim-MG |
| **Magnetic nozzle / helicon expanding plume** | `graphic.pic2d.magnetic_nozzle.MagneticNozzleSolver` | Biot-Savart solenoid, ambipolar potential drop, diamagnetic $J_\theta$, ion detachment angle |
| **Electrospray / ILIS colloid & ionic-liquid plumes** | `graphic.pic2d.electrospray_p3m.ElectrosprayP3MSimulation` | Hybrid 3D GPU P3M (exact short-range Coulomb + axisymmetric PM), EMI-BF₄ dimer/trimer fragmentation, 0.50 m ToF |
| **First-principles 3D3V azimuthal spokes** | `graphic.pic2d.warp_azimuthal_3d.WarpAzimuthal3DEngine` | Spectral-azimuthal modes $m=0\dots M$ coupled to $(r,z)$ particles, zero tunable Bohm $\alpha$, multi-GPU NCCL support |

---

## 5. Writing Custom Simulations in Python (Verified Examples)

All snippets below use the exact `graphic.pic2d` API and run directly on CUDA (`device="cuda"`) or CPU (`device="cpu"`). Note: `graphic.pic2d` is a clean public alias of `cft_revival.pic2d` — both import paths work identically.

### Example A: Parametric Voltage Sweep on NSTAR Ion Optics (GPU)

```python
from graphic.pic2d.git_ion_optics import NSTAROpticsConfig, NSTAROpticsSolver

for v_accel in (-150.0, -180.0, -250.0):
    cfg = NSTAROpticsConfig(
        nr=32,
        nz=160,
        v_screen_v=1100.0,
        v_accel_v=v_accel,
        enable_cex=True,
        use_cuda_graph=True,
        device="cuda",  # use "cpu" if no NVIDIA GPU is available
        seed=42,
    )
    solver = NSTAROpticsSolver(cfg)
    result = solver.run(total_steps=400, diag_interval=100)
    print(
        f"V_accel={v_accel:6.1f} V | "
        f"throughput={result.steps_per_sec:7.1f} st/s | "
        f"ns/p-step={result.ns_per_particle_step:.3f} | "
        f"summary keys={list(result.summary.keys())[:6]}"
    )
```

### Example B: Custom Magnetic Nozzle Plume Simulation (Argon or Xenon)

```python
from graphic.pic2d.magnetic_nozzle import MagneticNozzleConfig, MagneticNozzleSolver

cfg = MagneticNozzleConfig(
    nr=32,
    nz=64,
    b0_t=0.05,          # 50 mT throat magnetic field
    te0_ev=10.0,        # 10 eV throat electrons
    n0_m3=5e16,         # throat plasma density
    propellant="Ar",    # "Ar" or "Xe"
    ppc_throat=16,
    use_cuda_graph=True,
    device="cuda",
    seed=7,
)
solver = MagneticNozzleSolver(cfg)
res = solver.run(total_steps=400, diag_interval=100)
print("Elapsed (s):", round(res.elapsed_s, 2))
print("div(B) check:", res.magnetic_divergence)
print("Summary:", res.summary)
```

### Example C: Electrospray ILIS Hybrid 3D P3M vs. PM-Only Ablation

```python
from graphic.pic2d.electrospray_p3m import (
    ElectrosprayConfig,
    ElectrosprayP3MSimulation,
    P3MConfig,
)

for enable_pp in (True, False):
    cfg = ElectrosprayConfig(
        p3m=P3MConfig(nr=100, nz=240, enable_pp=enable_pp, enable_pm_space_charge=True),
        current_na=250.0,
        dt_ps=0.25,
        duration_ns=20.0,    # use 100.0 ns for full steady-state ToF & plume statistics
        steady_start_ns=10.0,
        macro_weight=4.0,
        device="cuda",
        seed=1,
    )
    out = ElectrosprayP3MSimulation(cfg).run(verbose=False)
    mode = "Hybrid P3M" if enable_pp else "PM-only   "
    perf = out["performance"]
    prop = out["propulsion"]
    print(
        f"{mode} | wall={perf['wall_s']:.2f} s | "
        f"steps/s={perf['steps_per_sec']:.0f} | "
        f"theta_95={prop['theta_95_deg']:.2f} deg | "
        f"Isp={prop['isp_s']:.0f} s"
    )
```

### Example D: General Axisymmetric 2D-rz Hall Thruster (`PIC2DSimulation`)

```python
from graphic.pic2d.annular_hall import (
    SPT100Spec,
    build_spt100_pic_config,
    load_spt100_cross_sections,
)
from graphic.pic2d.simulation import PIC2DSimulation

# Customize thruster geometry, voltage, mass flow, or magnetic field
spec = SPT100Spec(
    discharge_voltage_v=300.0,
    anode_mass_flow_kg_s=5.0e-6,
    peak_br_t=0.020,
)
cfg, field_map, _ = build_spt100_pic_config(
    spec,
    grid_scale=1.0,        # integer cell alignment with inner/outer bore radii (60x50)
    dt_s=1.0e-11,
    target_pairs=12_000,
    use_exact_ecsim=True,  # unconditionally energy-conserving semi-implicit
    enable_see=True,
    enable_local_ecdi=True,
    seed=100,
)

sim = PIC2DSimulation(
    cfg,
    field_map,
    cross_sections=load_spt100_cross_sections(),  # required when MCC is enabled
    backend="warp-cuda",   # "warp-cuda", "warp-cpu", or "cpu"
    device="cuda:0",
    step_graph=True,       # CUDA-graph capture for zero launch overhead
)
state = sim.run(steps=200)
print(
    f"grid={cfg.grid.radial_cells}x{cfg.grid.axial_cells} | "
    f"t={state.time_s*1e9:.2f} ns | "
    f"Ne={len(state.electrons.r_m)} | "
    f"Ni={len(state.ions.r_m)} | "
    f"phi_max={float(state.phi_v.max()):.1f} V"
)
```

---

## 6. Inspecting Outputs & Visualizing Results

### JSON & NPZ Outputs
- Every `bench_paper_*.py` script writes a **self-describing JSON report** (`--output-json`) containing:
  - `config`: exact grid, timestep, potentials, magnetic field, and seed
  - `performance`: `elapsed_s`, `steps_per_sec`, `ns_per_particle_step`, `mean_total_particles`, `graph_captures`
  - `summary`: thruster-specific physical observables (thrust, $I_{\mathrm{sp}}$, beam current, peak velocity, sheath potential, erosion rate, spoke frequency, detachment angle, energy drift)
  - `history`: time-series diagnostics sampled every `--diag-interval` steps
- When `--output-snapshot out.npz` is passed, 2D arrays (`phi_v`, `n_e_m3`, `n_i_m3`, `t_e_ev`, `b_r_t`, `b_z_t`, coordinates) are saved in standard NumPy `.npz` format.

### Interactive 60 FPS WebGL2 3D Showcase
Open [`modern/visualization/graphic_3d_showcase.html`](modern/visualization/graphic_3d_showcase.html) directly in any modern browser (Chrome, Edge, Firefox, Safari) — no web server or internet connection required. It displays all 9 NVIDIA H100 thruster simulations with orbit/zoom controls, cutaway views, and particle/field toggles.

### Regenerating Paper Figures & 4K GPU Renders
```bash
# Publication white-background cross-sections & quantitative figures
python modern/scripts/generate_paper_figures.py
python modern/scripts/generate_universal_ep_figures.py

# 4K GPU-ray-marched 3D volumetric renders (requires CUDA GPU)
python modern/scripts/render_3d_thruster_showcase.py
python modern/scripts/render_3d_universal_ep.py
```

---

## 7. Multi-GPU & Cloud GPU Fanout (GCP H100 / L4 / A100)

### Multi-GPU 3D3V Spokes (NCCL)
```bash
python modern/scripts/bench_paper_3d3v_spokes.py \
  --ranks 2 --comm-backend nccl --device cuda \
  --output-json out/spokes_2gpu.json
```

### Parallel Cloud GPU Campaigns (`gcp_fanout.py`)
To launch multiple independent thruster simulations in parallel across Spot/On-Demand GCP GPU VMs, write a JSON job list (each entry specifies `name`, `script`, and `args: list[str]`) and run:

```bash
# Always preview cost and commands first with --dry-run
python modern/scripts/gcp_fanout.py batch \
  --gpu h100 --region us-central1 \
  --jobs-json my_jobs.json --dry-run
```

---

## 8. Running the Verification Test Suite

Run the verification suite from the repository root with the `test` extra installed.

```bash
# Collect CPU and CUDA tests without executing them
pytest modern/tests/pic2d --collect-only -q

# Fast targeted verification across thruster families (~1 min on GPU)
pytest modern/tests/pic2d/test_pic2d_git_optics.py \
       modern/tests/pic2d/test_pic2d_electrospray_p3m.py \
       modern/tests/pic2d/test_pic2d_magnetic_nozzle.py \
       modern/tests/pic2d/test_pic2d_spt100_annular.py -q

# Full verification suite
pytest modern/tests/pic2d -q
```

---

## 9. Common Pitfalls & Troubleshooting

1. **`--device cuda` vs. `backend="warp-cuda"`:**
   - The 6 specialized thruster configs (`NSTAROpticsConfig`, `GITDischargeConfig`, `LandmarkHall2DConfig`, `LandmarkPenning2DConfig`, `MagneticNozzleConfig`, `ElectrosprayConfig`) take `device="cuda"` or `device="cpu"`.
   - The general `PIC2DSimulation` constructor takes `backend="warp-cuda"` (with `device="cuda:0"`), `"warp-cpu"`, or `"cpu"`.
2. **CUDA Graph Capture (`use_cuda_graph=True` / `step_graph=True`):**
   - Enabled by default on CUDA for maximum throughput (sub-nanosecond/particle-step).
   - If you are debugging a custom kernel or hit a driver/WSL capture quirk, disable capture via `--no-cuda-graph` (or `use_cuda_graph=False` / `step_graph=False`) to get exact per-kernel tracebacks.
3. **Particle Buffer Capacity (`capacity_factor`):**
   - CUDA-graph-captured runs pre-allocate fixed-size device particle buffers. If your custom high-density/high-ionization simulation grows dramatically in particle count, increase `capacity_factor` (e.g., `2.5` or `3.0`) or shorten `compact_interval`.
4. **CPU Mode Timing Expectations:**
   - `--device cpu` compiles the same Warp kernels to multi-core LLVM CPU code. Use `--quick` (or reduced grid/particle counts) when iterating on CPU; reserve full multi-microsecond campaigns for a CUDA GPU (H100 runs `5×–418×` faster than a 24-core workstation CPU).
5. **Reproducibility & Provenance:**
   - Always pass an explicit `seed=<int>`. Atomic cross-section tables in `modern/spec/pic2d/` are SHA-256 hash-verified at load time — do not edit those JSON files without updating their build scripts and hashes.
