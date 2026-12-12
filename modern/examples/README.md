# GraPHIC Thruster Examples

## CFT/HEMPT AI Twin and PIC

Follow the [Studio installation guide](../../HOW_TO_USE.md#ai-twin-and-pic-validation) to install the 1.2.1 wheel and download the five models without cloning the repository. Run `graphic studio --open`, select `cv2_v3p_05` and change the anode voltage. Select **Active 27D CFT/HEMPT**, **Local CPU** and **Quick case** in PIC run settings. With 8 ps and 0.00048 µs, **Run PIC** advances 60 steps. Open **Compare** to inspect the last PIC readings and transient field maps. Steady-state scoring needs a longer, qualified run.

For CPU inference alone, use the [Python example](../../surrogate-models/DATASET_CARD.md#quickstart-python-usage). The other families below use their own PIC solvers.

## Solver examples

Every electric-propulsion thruster family supported by **GraPHIC** can be run out of the box on NVIDIA CUDA GPUs (or multi-core CPU via `--device cpu`):

| Thruster Family | Example Command (`--quick` GPU smoke) |
| :--- | :--- |
| **Hall Thruster (2D Axial-Azimuthal ECDI — Charoy 2019)** | `python modern/scripts/bench_paper_charoy2019.py --quick --device cuda` |
| **Annular Hall Thruster (2D-rz SPT-100 vs. LIF)** | `python modern/scripts/bench_paper_spt100.py --quick --device cuda` |
| **Cusped-Field / HEMPT (Brandt 2016 + 10-Rung GPU Ablation)** | `python modern/scripts/bench_paper_ablation_ladder.py --device cuda` |
| **Gridded Ion Thruster — NSTAR Single-Aperture Optics + CEX** | `python modern/scripts/bench_paper_git_optics.py --quick --device cuda` |
| **Gridded Ion Thruster — Unscaled 30 cm Ring-Cusp Chamber** | `python modern/scripts/bench_paper_git_discharge.py --quick --device cuda` |
| **Penning Crossed-Field Spoke (LANDMARK 2D)** | `python modern/scripts/bench_paper_penning_spoke.py --quick --device cuda` |
| **Magnetic Nozzle / Helicon Plume & Detachment** | `python modern/scripts/bench_paper_magnetic_nozzle.py --quick --device cuda` |
| **Electrospray / ILIS Hybrid GPU P3M + 0.50 m ToF** | `python modern/scripts/bench_paper_electrospray.py --quick --device cuda` |
| **3D3V Azimuthal Spokes (Zero Tunable alpha)** | `python modern/scripts/bench_paper_3d3v_spokes.py --quick --device cuda` |
| **100k-Step Energy Conservation (ECsim vs. Explicit)** | `python modern/scripts/bench_paper_energy_conservation.py --quick --device cuda` |
| **Turner et al. (2013) Helium RF-CCP Benchmark** | `python modern/scripts/bench_paper_turner2013.py --quick --device cuda` |
