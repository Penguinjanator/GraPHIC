/-
  Pillar 2: Deterministic Int64 Fixed-Point Charge Deposition, Partition of Unity,
            and Signed 64-Bit Overflow Safety Bounds
  ================================================================================
  Formalizes GraPHIC's GPU-deterministic fixed-point integer charge deposition
  (`modern/src/cft_revival/pic2d/kernels.py` lines 26-27 & 80-88,
   `modern/src/cft_revival/pic2d/cuda/tile_smem_2d_kernels.cu` lines 35-36 & 344-347):

    (a) Exact permutation / thread-scheduling invariance of integer fixed-point
        charge sums (`List.Perm l1 l2 → l1.sum = l2.sum`, plus per-node grid
        accumulation invariance), proving bit-exact determinism of GPU
        `atomicAdd(int64)` regardless of warp scheduling order.
    (b) Exact partition-of-unity charge conservation for bilinear CIC (4-corner)
        and quadratic TSC (1D 3-point & 2D 9-point) shape functions, plus exact
        zero-drift integer conservation of GraPHIC's residual-corner CUDA rule
        `q11 = S - q00 - q10 - q01` (`tile_smem_2d_kernels.cu` line 347) contrasted
        with the ±2 ULP bound of independent corner rounding (`kernels.py` line 84).
    (c) Explicit signed `Int64` overflow-safety proof for EVERY intermediate prefix
        sum (under arbitrary GPU thread arrival order) when `|w_p| ≤ S` and
        `N * S < 2^63`, plus the exact verified particle limits for GraPHIC's
        `FIXED_POINT_SCALE_INT = 2^40 = 1,099,511,627,776` (`N_max = 8,388,607` for
        singly charged `Z = 1`, `N_max = 4,194,303` for doubly charged `Z = 2`).
-/
import Std

namespace GraPHICFormal.Int64Charge

/-- Signed 64-bit integer lower bound `-2^63`. -/
def INT64_MIN : Int := -(2 ^ 63)

/-- Signed 64-bit integer upper bound `2^63 - 1 = 9,223,372,036,854,775,807`. -/
def INT64_MAX : Int := (2 ^ 63) - 1

/-- GraPHIC's fixed-point integer scale `FIXED_POINT_SCALE_INT = 2^40 = 1,099,511,627,776`
    (`FIXED_POINT_BITS = 40` in `kernels.py`, `T2D_FP_ONE` in `tile_smem_2d_kernels.cu`). -/
def GRAPHIC_FP40_SCALE : Int := 2 ^ 40

/-- Exact integer list sum via left fold (matching sequential/atomic accumulation). -/
def intSum (xs : List Int) : Int :=
  xs.foldl (fun acc x => acc + x) 0

private theorem intSum_cons (a : Int) (xs : List Int) :
    intSum (a :: xs) = a + intSum xs := by
  unfold intSum
  have hshift : ∀ (ys : List Int) (init : Int),
      ys.foldl (fun acc x => acc + x) init = init + ys.foldl (fun acc x => acc + x) 0 := by
    intro ys
    induction ys with
    | nil => intro init; simp only [List.foldl_nil]; omega
    | cons b t ih =>
      intro init
      simp only [List.foldl_cons]
      rw [ih (init + b), ih (0 + b)]
      omega
  simp only [List.foldl_cons]
  rw [hshift xs (0 + a)]
  omega

-- =============================================================================
-- (a) Exact Permutation / Thread-Scheduling Invariance
-- =============================================================================

/-- Theorem 1a: Exact permutation invariance of integer charge accumulation.
    Any reordering of particle contributions (`List.Perm l1 l2`) yields the
    exact same integer sum, proving GPU `atomicAdd(int64)` is bit-exact and
    invariant under arbitrary warp/thread execution orders. -/
theorem int_sum_perm_invariant {l1 l2 : List Int} (h : List.Perm l1 l2) :
    intSum l1 = intSum l2 := by
  induction h with
  | nil => rfl
  | cons x _ ih =>
    rw [intSum_cons, intSum_cons, ih]
  | swap x y l =>
    rw [intSum_cons, intSum_cons, intSum_cons, intSum_cons]
    omega
  | trans _ _ ih1 ih2 =>
    exact ih1.trans ih2

/-- A fixed-point deposit event targeting grid node `node` with integer charge `q`. -/
structure DepositEvent where
  node : Nat
  q : Int

/-- Total integer charge accumulated on a specific grid node `k` from a stream of
    deposit events. -/
def accumulateNode (events : List DepositEvent) (k : Nat) : Int :=
  intSum (events.map (fun e => if e.node = k then e.q else 0))

/-- Theorem 1b: Per-node permutation invariance of fixed-point grid deposition.
    Reordering particle/corner deposit events arbitrarily leaves every single
    grid node's accumulated `int64` charge identically unchanged. -/
theorem grid_deposit_perm_invariant
    {ev1 ev2 : List DepositEvent} (h : List.Perm ev1 ev2) (k : Nat) :
    accumulateNode ev1 k = accumulateNode ev2 k := by
  unfold accumulateNode
  exact int_sum_perm_invariant (h.map (fun e => if e.node = k then e.q else 0))

-- =============================================================================
-- (b) Exact Partition-of-Unity Charge Conservation (CIC & TSC + Residual Corner)
-- =============================================================================

/-- Theorem 2a: Exact partition of unity for 2D bilinear Cloud-In-Cell (CIC) weights
    (`kernels.py` lines 38-41): `(1-s)(1-t) + s(1-t) + (1-s)t + s*t = 1`. -/
theorem bilinear_cic_partition_of_unity (s t : Rat) :
    (1 - s) * (1 - t) + s * (1 - t) + (1 - s) * t + s * t = 1 := by
  grind

/-- Theorem 2b: Exact non-negativity of all four bilinear CIC weights for `s, t ∈ [0, 1]`. -/
theorem bilinear_cic_weights_nonneg (s t : Rat)
    (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    0 ≤ (1 - s) * (1 - t) ∧
    0 ≤ s * (1 - t) ∧
    0 ≤ (1 - s) * t ∧
    0 ≤ s * t := by
  have homs : 0 ≤ 1 - s := by grind
  have homt : 0 ≤ 1 - t := by grind
  exact ⟨Rat.mul_nonneg homs homt, Rat.mul_nonneg hs0 homt,
         Rat.mul_nonneg homs ht0, Rat.mul_nonneg hs0 ht0⟩

/-- Theorem 2c: Exact partition of unity for 1D quadratic Triangular-Shaped-Cloud (TSC)
    weights: `(1/2)(1/2 - d)^2 + (3/4 - d^2) + (1/2)(1/2 + d)^2 = 1`. -/
theorem quadratic_tsc_1d_partition_of_unity (d : Rat) :
    (1 / 2 : Rat) * ((1 / 2 : Rat) - d) * ((1 / 2 : Rat) - d) +
    ((3 / 4 : Rat) - d * d) +
    (1 / 2 : Rat) * ((1 / 2 : Rat) + d) * ((1 / 2 : Rat) + d) = 1 := by
  grind

/-- Theorem 2d: Exact partition of unity for 2D tensor-product quadratic TSC (9-point)
    weights over arbitrary fractional offsets `(dx, dy)`. -/
theorem quadratic_tsc_2d_partition_of_unity (dx dy : Rat) :
    let wxm := (1 / 2 : Rat) * ((1 / 2 : Rat) - dx) * ((1 / 2 : Rat) - dx)
    let wx0 := (3 / 4 : Rat) - dx * dx
    let wxp := (1 / 2 : Rat) * ((1 / 2 : Rat) + dx) * ((1 / 2 : Rat) + dx)
    let wym := (1 / 2 : Rat) * ((1 / 2 : Rat) - dy) * ((1 / 2 : Rat) - dy)
    let wy0 := (3 / 4 : Rat) - dy * dy
    let wyp := (1 / 2 : Rat) * ((1 / 2 : Rat) + dy) * ((1 / 2 : Rat) + dy)
    wxm * wym + wxm * wy0 + wxm * wyp +
    wx0 * wym + wx0 * wy0 + wx0 * wyp +
    wxp * wym + wxp * wy0 + wxp * wyp = 1 := by
  grind

/-- Theorem 2e: Exact zero-drift integer charge conservation of GraPHIC's CUDA
    Tile-SMEM residual-corner quantization (`tile_smem_2d_kernels.cu` lines 344-347):
    setting `q11 = S - q00 - q10 - q01` guarantees `q00 + q10 + q01 + q11 = S`
    identically for any rounded integers `q00, q10, q01`. -/
theorem fixed_point_residual_corner_exact (S q00 q10 q01 : Int) :
    q00 + q10 + q01 + (S - q00 - q10 - q01) = S := by
  omega

/-- Multi-particle exact total charge conservation for residual-corner fixed-point CIC:
    summing `N` particles each quantized with scale `S` conserves total charge `= N * S`
    with identically zero rounding drift. -/
theorem fixed_point_total_charge_conservation (S : Int) (particles : List (Int × Int × Int)) :
    intSum (particles.map (fun p => p.1 + p.2.1 + p.2.2 + (S - p.1 - p.2.1 - p.2.2))) =
      (particles.length : Int) * S := by
  induction particles with
  | nil =>
    simp [intSum]
  | cons p ps ih =>
    simp only [List.map_cons, List.length_cons]
    rw [intSum_cons, ih]
    have h1 : p.1 + p.2.1 + p.2.2 + (S - p.1 - p.2.1 - p.2.2) = S := by omega
    rw [h1]
    grind

/-- Theorem 2f: Quantization drift bound for independent 4-corner rounding
    (matching CPU `kernels.py` lines 82-87, where each corner is independently
    rounded to nearest integer with `|q_c - w_c * S| ≤ 1/2`):
    the per-particle sum error is bounded by at most `2` fixed-point ticks (`±2 * 2^-40`),
    contrasting with `0` ticks for the residual-corner CUDA kernel. -/
theorem independent_corner_rounding_drift_bound
    (S w00 w10 w01 w11 : Rat) (q00 q10 q01 q11 : Int)
    (h_unity : w00 + w10 + w01 + w11 = 1)
    (h00 : -(1 / 2 : Rat) ≤ (q00 : Rat) - w00 * S ∧ (q00 : Rat) - w00 * S ≤ 1 / 2)
    (h10 : -(1 / 2 : Rat) ≤ (q10 : Rat) - w10 * S ∧ (q10 : Rat) - w10 * S ≤ 1 / 2)
    (h01 : -(1 / 2 : Rat) ≤ (q01 : Rat) - w01 * S ∧ (q01 : Rat) - w01 * S ≤ 1 / 2)
    (h11 : -(1 / 2 : Rat) ≤ (q11 : Rat) - w11 * S ∧ (q11 : Rat) - w11 * S ≤ 1 / 2) :
    (-2 : Rat) ≤ ((q00 + q10 + q01 + q11 : Int) : Rat) - S ∧
    ((q00 + q10 + q01 + q11 : Int) : Rat) - S ≤ 2 := by
  have hcast : ((q00 + q10 + q01 + q11 : Int) : Rat) =
      (q00 : Rat) + (q10 : Rat) + (q01 : Rat) + (q11 : Rat) := by
    rw [Rat.intCast_add, Rat.intCast_add, Rat.intCast_add]
  have hsum : w00 * S + w10 * S + w01 * S + w11 * S = S := by
    grind
  rw [hcast]
  grind

-- =============================================================================
-- (c) Explicit Int64 Overflow-Safety Bounds (All Partial Prefix Sums!)
-- =============================================================================

/-- Inductive bound on `intSum`: if every element of `xs` satisfies `-S ≤ x ≤ S` (`S ≥ 0`),
    then `-(xs.length * S) ≤ intSum xs ≤ xs.length * S`. -/
theorem intSum_abs_bound (xs : List Int) (S : Int) (_hS : 0 ≤ S)
    (h_elem : ∀ x ∈ xs, -S ≤ x ∧ x ≤ S) :
    -((xs.length : Int) * S) ≤ intSum xs ∧ intSum xs ≤ (xs.length : Int) * S := by
  induction xs with
  | nil =>
    simp [intSum]
  | cons a t ih =>
    simp only [List.length_cons]
    rw [intSum_cons]
    have ha := h_elem a (List.Mem.head t)
    have ht := ih (fun x hx => h_elem x (List.Mem.tail a hx))
    have hmul : (((t.length + 1 : Nat) : Int) * S) = (t.length : Int) * S + S := by
      grind
    omega

/-- Theorem 3a: Full `Int64` overflow-safety theorem (final sum AND every intermediate
    prefix sum `xs.take k` for `0 ≤ k ≤ xs.length`).
    Crucial for GPU atomics: even if all positive contributions arrive before all
    negative contributions (worst-case thread schedule), NO intermediate partial
    sum can ever overflow signed 64-bit integer arithmetic when `N * S < 2^63`. -/
theorem int64_all_prefixes_no_overflow
    (xs : List Int) (S : Int)
    (hS : 0 ≤ S)
    (h_elem : ∀ x ∈ xs, -S ≤ x ∧ x ≤ S)
    (h_budget : (xs.length : Int) * S < 2 ^ 63)
    (k : Nat) :
    INT64_MIN ≤ intSum (xs.take k) ∧ intSum (xs.take k) ≤ INT64_MAX := by
  have h_sub : ∀ x ∈ xs.take k, -S ≤ x ∧ x ≤ S := fun x hx =>
    h_elem x (List.mem_of_mem_take hx)
  have h_bnd := intSum_abs_bound (xs.take k) S hS h_sub
  have h_len : (xs.take k).length ≤ xs.length := by
    rw [List.length_take]
    omega
  have h_le : ((xs.take k).length : Int) * S ≤ (xs.length : Int) * S := by
    have hlen_int : ((xs.take k).length : Int) ≤ (xs.length : Int) := by omega
    have hdiff : 0 ≤ ((xs.length : Int) - ((xs.take k).length : Int)) * S :=
      Int.mul_nonneg (by omega) hS
    grind
  unfold INT64_MIN INT64_MAX
  omega

/-- Corollary 3b: Signed `Int64` overflow safety of the full accumulated sum. -/
theorem int64_sum_no_overflow
    (xs : List Int) (S : Int)
    (hS : 0 ≤ S)
    (h_elem : ∀ x ∈ xs, -S ≤ x ∧ x ≤ S)
    (h_budget : (xs.length : Int) * S < 2 ^ 63) :
    INT64_MIN ≤ intSum xs ∧ intSum xs ≤ INT64_MAX := by
  have h := int64_all_prefixes_no_overflow xs S hS h_elem h_budget xs.length
  simpa [List.take_length] using h

/-- Theorem 3c: Exact verified particle-count threshold for GraPHIC's `FIXED_POINT_BITS = 40`
    (`GRAPHIC_FP40_SCALE = 2^40 = 1,099,511,627,776`):
    - Singly-charged (`Z = 1`): `N = 8,388,607 = 2^23 - 1` is SAFE (`N * 2^40 < 2^63`),
      while `N = 8,388,608 = 2^23` hits `2^63 > INT64_MAX` (EXACT OVERFLOW THRESHOLD).
    - Doubly-charged (`Z = 2`, e.g., `Xe2+`): `N = 4,194,303 = 2^22 - 1` is SAFE,
      while `N = 4,194,304 = 2^22` overflows. -/
theorem graphic_fp40_exact_overflow_thresholds :
    (8388607 : Int) * GRAPHIC_FP40_SCALE ≤ INT64_MAX ∧
    INT64_MAX < (8388608 : Int) * GRAPHIC_FP40_SCALE ∧
    (4194303 : Int) * (2 * GRAPHIC_FP40_SCALE) ≤ INT64_MAX ∧
    INT64_MAX < (4194304 : Int) * (2 * GRAPHIC_FP40_SCALE) := by
  decide

end GraPHICFormal.Int64Charge
