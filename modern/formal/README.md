# GraPHIC Formal Verification Suite (`GraPHICFormal`)

Standalone, zero-`sorry`, zero-external-dependency Lean 4 formal verification package proving the four core mathematical pillars of **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*).

## Requirements & Build

- Lean 4 toolchain pinned in [`lean-toolchain`](lean-toolchain) (`leanprover/lean4:v4.36.0`).
- Pure Lean 4 Core + `Std` (no Mathlib download required; builds offline in ~6–7 s).

```bash
cd modern/formal
lake build
```

## Proved Modules (47 Public Theorems, 0 `sorry`, 0 Custom `axiom`)

1. **`GraPHICFormal/ECsimEnergy.lean`** (`modern/src/cft_revival/pic2d/ecsim_exact.py`)
   - Single-particle & macro-particle implicit-midpoint kinetic energy identities
   - 3D magnetized Boris Lorentz zero-work (`v_bar · (v_bar × B) = 0`) and full 3D magnetized energy identity
   - Orthogonal meridional coordinate rotation speed-squared conservation
   - Strict positive definiteness of the 2D poloidal Boris inverse-rotation tensor `alpha_{p,(r,z)}`
   - Multi-particle adjoint gather/scatter work sum over arbitrary finite particle lists and grids `Fin n`
   - Exact discrete energy conservation `ΔK + ΔU = 0` in both direct `E`-field form and symmetric cylindrical potential `A_vac` form
   - Symmetry and positive semi-definiteness (`v^T M_imp v ≥ 0`) of the implicit particle mass matrix `M_imp`

2. **`GraPHICFormal/Int64Charge.lean`** (`modern/src/cft_revival/pic2d/kernels.py`, `cuda/tile_smem_2d_kernels.cu`)
   - Exact permutation / thread-scheduling invariance of integer fixed-point charge sums and per-node grid accumulation (`List.Perm`)
   - Partition-of-unity & non-negativity for 2D bilinear CIC and 1D/2D quadratic TSC weights
   - Exact zero-drift total charge conservation of GraPHIC's CUDA residual-corner rule (`q11 = S - q00 - q10 - q01`) vs. the `±2` ULP bound of independent 4-corner rounding
   - Signed `Int64` overflow safety across ALL intermediate prefix sums when `|w_p| ≤ S` and `N * S < 2^63`
   - Exact verified per-node particle limits for `FIXED_POINT_BITS = 40` (`S = 2^40`): `N_max = 8,388,607` (`Z = 1`), `N_max = 4,194,303` (`Z = 2`)

3. **`GraPHICFormal/DSTI5Point.lean`** (`modern/src/cft_revival/pic2d/powis2025_penning.py`, `cuda/powis2025_penning_kernels.cu`)
   - Exact 1D discrete summation-by-parts quadratic form `v^T (-L_h v) = (1/h^2) sum (Δv)^2 ≥ 0`
   - Strict positive definiteness & invertibility of 1D and 2D 5-point Dirichlet FD Laplacians
   - Exact algebraic Chebyshev/DST-I recurrence eigenvector proof for 1D 3-point and 2D 5-point stencils (`λ = (4 sin^2(θ_x/2) + 4 sin^2(θ_y/2)) / h^2`)
   - Discrete FD vs. continuous spectral bound `4 sin^2(θ/2) ≤ θ^2` and rational Nyquist ratio `4 / π^2 < 41/100 < 1`
   - Exact Powis 2025 `N = 256` 2D DST-I normalization constant `4 / 256^2 = 1 / 16384`

4. **`GraPHICFormal/SurrogateLaws.lean`** (`surrogate-models/graphic_foundation_loader.py`)
   - Specific impulse positivity `Isp = T / (mdot * g0) > 0`
   - Exact anode efficiency conservation identity `eta_a = T^2 / (2 * mdot * Va * Ia) = (g0 * Isp * T) / (2 * Va * Ia)` (fractional and percentage)
   - Strict anti-monotonicity of uncapped wall lifetime `L_wall = t_wall / e_wall`
   - Guarded denominator positivity (`NaN`/`Inf`-freedom), exact identity above clamp floors, and formal proof of the clamp-floor asymmetry at minimum inputs (`mdot = 1e-4 sccm, Va = 1 V, Ia = 0.05 A`)

## Empirical Audit

Run the before-vs-after formal + empirical verification audit:

```bash
PYTHONPATH=modern/src:modern .venv/bin/python modern/scripts/audit_formal_invariants.py
```
