# GraPHIC

GraPHIC is a kinetic plasma simulator for electric propulsion. The Python package includes the PIC solvers, CUDA kernel sources, verified xenon cross sections and the Studio workbench. The optional AI Twin predicts performance and plasma fields for 27-parameter CFT/HEMPT designs.

## Run Studio with the five-model AI Twin

Use Python 3.10 or newer in a fresh environment. No repository checkout or cloud account is required.

```bash
python -m pip install --upgrade "graphic-pic[studio]"
graphic models download
graphic studio --open
```

The downloader verifies the [159 MiB v3 release](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3) by SHA-256. It installs five models, normalization statistics and a stability classifier in `~/.graphic/ai-twin-v3`. Set `GRAPHIC_HOME` to choose another writable directory. Training episodes are separate.

Studio runs inference locally on CPU, Apple MPS with CPU, or CUDA. Change a design, then use **Run PIC** and **Compare** to compare the saved prediction with the actual simulation. Short runs show startup readings and transient maps. Reopen saved local runs or recover completed Vertex results from Studio. Only runs that pass the convergence checks get steady-state scores. Use PIC to check individual predictions, as the ensemble spread can underestimate errors.

## Run a simulator benchmark

For a CPU check without PyTorch or the model download, install the base package.

```bash
python -m pip install --upgrade graphic-pic
graphic info --json
graphic list
graphic run git-optics --quick --device cpu
```

Use `--device cuda` on an NVIDIA system with CUDA available. Cloud GPU launches are optional and billable.

[Studio and simulation guide](https://github.com/terrorproforma/GraPHIC/blob/main/HOW_TO_USE.md) · [Python inference](https://github.com/terrorproforma/GraPHIC/blob/main/surrogate-models/DATASET_CARD.md#quickstart-python-usage) · [Source and benchmarks](https://github.com/terrorproforma/GraPHIC)
