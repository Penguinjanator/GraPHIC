/-
  Pillar 3: Exact 5-Point Finite-Difference Dirichlet Laplacian & DST-I Eigenvalue Theory
  =======================================================================================
  Formalizes the mathematical guarantees of GraPHIC's exact 5-point discrete FD
  2D Dirichlet Poisson solver via paired-row shared-memory DST-I
  (`modern/src/cft_revival/pic2d/powis2025_penning.py` line 420 &
   `modern/src/cft_revival/pic2d/cuda/powis2025_penning_kernels.cu` lines 180-255):

    (a) Exact 1D discrete summation-by-parts quadratic form identity:
        `v^T (-L_h v) = (1 / h^2) * (v(0)^2 + sum_{i=0}^{n-2} (v(i+1) - v(i))^2 + v(n-1)^2) ≥ 0`
        for arbitrary interior grid length `n` and grid spacing `h ≠ 0`.
    (b) Strict positive definiteness of `-L_h` under homogeneous Dirichlet BCs:
        `v^T (-L_h v) = 0 ↔ ∀ i, v(i) = 0` (proving invertibility of the 1D and 2D
        discrete Poisson operators on all nonzero fields).
    (c) Exact 2D 5-point separable Dirichlet Laplacian SPD & additive eigenvalue
        structure `λ_{kx, ky} = λ_{kx} + λ_{ky} > 0` (`ex + eig_1d[ky0]` in
        `powis2025_penning_kernels.cu` line 225).
    (d) Exact algebraic Chebyshev / trigonometric-recurrence eigenvector proof:
        whenever a discrete mode satisfies `s(j+1) + s(j-1) = 2 * cos_θ * s(j)` and
        `1 - cos_θ = 2 * sin_half^2`, applying the 3-point FD stencil yields
        `-(s(j+1) - 2*s(j) + s(j-1)) / h^2 = (4 * sin_half^2 / h^2) * s(j)` identically
        (and the 2D 5-point stencil yields `(4 sin^2(θ_x/2) + 4 sin^2(θ_y/2)) / h^2`).
    (e) Exact discrete-vs-continuous spectral eigenvalue inequality
        `4 * sin_half^2 ≤ θ^2` whenever `|sin_half| ≤ θ/2` (and rational Nyquist bound
        `4 / π^2 < 41/100 < 1`), proving why exact 5-point FD eigenvalues never exceed
        continuous spectral `k^2` and never over-amplify high-k electric-field noise.
    (f) Exact Powis 2025 `N = 256` 2D DST-I normalization constant `4 / 256^2 = 1 / 16384`.
-/
import Std

namespace GraPHICFormal.DSTI5Point

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hnx hnx
    have heq : (-x) * (-x) = x * x := by grind
    rw [heq] at hmul
    exact hmul

private theorem rat_sq_pos_of_ne_zero {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases hgt : 0 < x
  · exact Rat.mul_pos hgt hgt
  · have hnx : 0 < -x := by grind
    have hmul : 0 < (-x) * (-x) := Rat.mul_pos hnx hnx
    have heq : (-x) * (-x) = x * x := by grind
    rw [heq] at hmul
    exact hmul

private theorem rat_sq_eq_zero {x : Rat} (h : x * x = 0) : x = 0 := by
  by_cases hne : x = 0
  · exact hne
  · have hpos := rat_sq_pos_of_ne_zero hne
    grind

-- =============================================================================
-- (a) Exact 1D Discrete Dirichlet Laplacian Quadratic Form (Summation by Parts)
-- =============================================================================

/-- Value of a 1D Dirichlet field on interior indices `0..n-1`, extended by `0`
    at the homogeneous Dirichlet boundary nodes (`i < 0` or `i ≥ n`). -/
def dirichletVal (n : Nat) (v : Nat → Rat) (i : Nat) : Rat :=
  if i < n then v i else 0

/-- Negative 1D 3-point discrete finite-difference Laplacian `(-L_h v)_i` at interior
    index `i` (`0 ≤ i < n`) with homogeneous Dirichlet boundaries `v_{-1} = v_n = 0`:
    `(-L_h v)_i = (2 v_i - v_{i-1} - v_{i+1}) / h^2`. -/
def negLap1D (n : Nat) (h : Rat) (v : Nat → Rat) (i : Nat) : Rat :=
  let vL := if i = 0 then 0 else dirichletVal n v (i - 1)
  let vC := dirichletVal n v i
  let vR := dirichletVal n v (i + 1)
  (2 * vC - vL - vR) / (h * h)

/-- Sum of `f 0 + f 1 + ... + f (k - 1)`. -/
def natSum (k : Nat) (f : Nat → Rat) : Rat :=
  match k with
  | 0 => 0
  | k' + 1 => natSum k' f + f k'

/-- Unscaled Dirichlet energy `v^T (-L_1 v)` over `n` interior nodes:
    `sum_{i=0}^{n-1} v_i * (2 v_i - v_{i-1} - v_{i+1})`. -/
def lapQuadUnscaled (n : Nat) (v : Nat → Rat) : Rat :=
  natSum n (fun i =>
    let vL := if i = 0 then 0 else dirichletVal n v (i - 1)
    let vC := dirichletVal n v i
    let vR := dirichletVal n v (i + 1)
    vC * (2 * vC - vL - vR))

/-- Sum of squared first differences across all `n + 1` edges (including both
    Dirichlet boundary edges `0 ↔ v_0` and `v_{n-1} ↔ 0`):
    `sum_{e=0}^{n} (v_e - v_{e-1})^2`. -/
def gradEnergyUnscaled (n : Nat) (v : Nat → Rat) : Rat :=
  natSum (n + 1) (fun e =>
    let vL := if e = 0 then 0 else dirichletVal n v (e - 1)
    let vR := dirichletVal n v e
    (vR - vL) * (vR - vL))

/-- Scaled 1D quadratic form `v^T (-L_h v)`. -/
def lapQuad1D (n : Nat) (h : Rat) (v : Nat → Rat) : Rat :=
  natSum n (fun i => dirichletVal n v i * negLap1D n h v i)

private theorem natSum_div (k : Nat) (c : Rat) (f : Nat → Rat) :
    natSum k (fun i => f i / c) = natSum k f / c := by
  induction k with
  | zero =>
    simp only [natSum]
    grind
  | succ k' ih =>
    simp only [natSum]
    rw [ih]
    grind

private theorem natSum_congr (k : Nat) (f g : Nat → Rat) (h : ∀ i < k, f i = g i) :
    natSum k f = natSum k g := by
  induction k with
  | zero => rfl
  | succ k' ih =>
    simp only [natSum]
    rw [ih (fun i hi => h i (by omega)), h k' (by omega)]

private theorem natSum_nonneg (k : Nat) (f : Nat → Rat) (h : ∀ i < k, 0 ≤ f i) :
    0 ≤ natSum k f := by
  induction k with
  | zero =>
    simp only [natSum]
    exact Rat.le_refl
  | succ k' ih =>
    simp only [natSum]
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h k' (by omega)
    grind

private theorem natSum_eq_zero_iff (k : Nat) (f : Nat → Rat) (h : ∀ i < k, 0 ≤ f i) :
    natSum k f = 0 ↔ ∀ i < k, f i = 0 := by
  induction k with
  | zero =>
    simp [natSum]
  | succ k' ih =>
    simp only [natSum]
    have h1 : 0 ≤ natSum k' f := natSum_nonneg k' f (fun i hi => h i (by omega))
    have h2 : 0 ≤ f k' := h k' (by omega)
    constructor
    · intro hsum i hi
      have hboth : natSum k' f = 0 ∧ f k' = 0 := by grind
      by_cases hik : i < k'
      · exact (ih (fun j hj => h j (by omega))).mp hboth.1 i hik
      · have heq : i = k' := by omega
        rw [heq]
        exact hboth.2
    · intro hall
      have hp : natSum k' f = 0 := (ih (fun j hj => h j (by omega))).mpr (fun i hi => hall i (by omega))
      have hk : f k' = 0 := hall k' (by omega)
      grind

/-- Key partial-sum telescoping invariant for discrete summation by parts on prefix `m ≤ n`. -/
private theorem sbp_prefix (n m : Nat) (hm : m ≤ n) (v : Nat → Rat) :
    natSum m (fun i =>
      let vL := if i = 0 then 0 else dirichletVal n v (i - 1)
      let vC := dirichletVal n v i
      let vR := dirichletVal n v (i + 1)
      vC * (2 * vC - vL - vR)) +
    (if m = 0 then 0 else dirichletVal n v (m - 1) * dirichletVal n v m) =
    natSum m (fun e =>
      let vL := if e = 0 then 0 else dirichletVal n v (e - 1)
      let vR := dirichletVal n v e
      (vR - vL) * (vR - vL)) +
    (if m = 0 then 0 else dirichletVal n v (m - 1) * dirichletVal n v (m - 1)) := by
  induction m with
  | zero =>
    simp [natSum]
  | succ m' ih =>
    have hm' : m' ≤ n := by omega
    have hih := ih hm'
    simp only [natSum]
    cases m' with
    | zero =>
      simp only [natSum]
      grind
    | succ m'' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel] at hih ⊢
      grind

/-- Theorem 1a: Exact 1D discrete summation-by-parts identity for homogeneous Dirichlet BC:
    `v^T (-L_h v) = (1 / h^2) * sum_{e=0}^{n} (v_e - v_{e-1})^2` (with `v_{-1} = v_n = 0`). -/
theorem laplacian_1d_quadratic_form (n : Nat) (h : Rat) (v : Nat → Rat) :
    lapQuad1D n h v = gradEnergyUnscaled n v / (h * h) := by
  have hscale : lapQuad1D n h v = lapQuadUnscaled n v / (h * h) := by
    unfold lapQuad1D lapQuadUnscaled negLap1D
    rw [← natSum_div]
    apply natSum_congr
    intro i _
    grind
  rw [hscale]
  have hsbp := sbp_prefix n n (Nat.le_refl n) v
  have hvn : dirichletVal n v n = 0 := by
    unfold dirichletVal
    simp
  have hgrad : gradEnergyUnscaled n v =
      natSum n (fun e =>
        let vL := if e = 0 then 0 else dirichletVal n v (e - 1)
        let vR := dirichletVal n v e
        (vR - vL) * (vR - vL)) +
      (if n = 0 then 0 else dirichletVal n v (n - 1) * dirichletVal n v (n - 1)) := by
    unfold gradEnergyUnscaled
    simp only [natSum, hvn]
    cases n with
    | zero => simp only [natSum, ↓reduceIte]; grind
    | succ n' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
      grind
  have hlap : lapQuadUnscaled n v = gradEnergyUnscaled n v := by
    unfold lapQuadUnscaled
    rw [hgrad]
    cases n with
    | zero => simp only [natSum, ↓reduceIte]; grind
    | succ n' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, hvn] at hsbp ⊢
      grind
  rw [hlap]

/-- Theorem 1b: Positive semi-definiteness of `-L_h`: `v^T (-L_h v) ≥ 0` for all `v` and `h`. -/
theorem laplacian_1d_psd (n : Nat) (h : Rat) (v : Nat → Rat) :
    0 ≤ lapQuad1D n h v := by
  rw [laplacian_1d_quadratic_form]
  have hnum : 0 ≤ gradEnergyUnscaled n v := by
    unfold gradEnergyUnscaled
    apply natSum_nonneg
    intro e _
    exact rat_sq_nonneg _
  by_cases hh : h = 0
  · rw [hh]
    have h0 : gradEnergyUnscaled n v / ((0 : Rat) * 0) = 0 := by grind
    rw [h0]
    exact Rat.le_refl
  · rw [Rat.div_def]
    have hden : 0 < h * h := rat_sq_pos_of_ne_zero hh
    have hinv : 0 < (h * h)⁻¹ := Rat.inv_pos.mpr hden
    exact Rat.mul_nonneg hnum (by grind)

/-- Theorem 1c: Strict positive definiteness of the 1D Dirichlet FD Laplacian `-L_h`:
    for `h ≠ 0`, `v^T (-L_h v) = 0 ↔ ∀ i < n, v i = 0`. -/
theorem laplacian_1d_strictly_positive_definite (n : Nat) (h : Rat) (hh : h ≠ 0) (v : Nat → Rat) :
    lapQuad1D n h v = 0 ↔ ∀ i < n, v i = 0 := by
  rw [laplacian_1d_quadratic_form]
  have hh2 : h * h ≠ 0 := by
    have hpos := rat_sq_pos_of_ne_zero hh
    grind
  have hdiv_zero : gradEnergyUnscaled n v / (h * h) = 0 ↔ gradEnergyUnscaled n v = 0 := by
    constructor
    · intro hz
      have hmul : (gradEnergyUnscaled n v / (h * h)) * (h * h) = gradEnergyUnscaled n v := by grind
      rw [hz] at hmul
      grind
    · intro hz
      rw [hz]
      grind
  rw [hdiv_zero]
  unfold gradEnergyUnscaled
  rw [natSum_eq_zero_iff (n + 1) _ (fun e _ => rat_sq_nonneg _)]
  constructor
  · intro hall i hi
    -- Prove by induction on `i` that `dirichletVal n v i = 0`
    have hrec : ∀ k, k < n → dirichletVal n v k = 0 := by
      intro k
      induction k with
      | zero =>
        intro h0
        have he := hall 0 (by omega)
        simp only [↓reduceIte] at he
        have hd := rat_sq_eq_zero he
        grind
      | succ k' ih =>
        intro hk
        have hprev := ih (by omega)
        have he := hall (k' + 1) (by omega)
        simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel] at he
        have hd := rat_sq_eq_zero he
        rw [hprev] at hd
        grind
    have hvi := hrec i hi
    unfold dirichletVal at hvi
    simp only [hi, ↓reduceIte] at hvi
    exact hvi
  · intro hv e _
    have hdv : ∀ k, dirichletVal n v k = 0 := by
      intro k
      unfold dirichletVal
      split
      · next hk => exact hv k hk
      · rfl
    cases e with
    | zero =>
      simp only [↓reduceIte, hdv]
      grind
    | succ e' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, hdv]
      grind

-- =============================================================================
-- (b) Exact 2D 5-Point Dirichlet Laplacian SPD & Separable Eigenvalues
-- =============================================================================

/-- 2D 5-point discrete Dirichlet Laplacian quadratic form `u^T (-L_{2D} u)` on an
    `nx × ny` interior grid: sum of 1D x-energies across rows plus 1D y-energies across columns. -/
def lapQuad2D (nx ny : Nat) (hx hy : Rat) (u : Nat → Nat → Rat) : Rat :=
  natSum ny (fun j => lapQuad1D nx hx (fun i => u i j)) +
  natSum nx (fun i => lapQuad1D ny hy (fun j => u i j))

/-- Theorem 2a: Strict positive definiteness of the 2D 5-point discrete Dirichlet
    Laplacian `-L_{2D}`: `u^T (-L_{2D} u) ≥ 0`, and `u^T (-L_{2D} u) = 0 ↔ u = 0`. -/
theorem laplacian_2d_5pt_spd (nx ny : Nat) (hx hy : Rat)
    (hhx : hx ≠ 0) (hhy : hy ≠ 0) (u : Nat → Nat → Rat) :
    0 ≤ lapQuad2D nx ny hx hy u ∧
    (lapQuad2D nx ny hx hy u = 0 ↔ ∀ i < nx, ∀ j < ny, u i j = 0) := by
  have hx_nn : 0 ≤ natSum ny (fun j => lapQuad1D nx hx (fun i => u i j)) :=
    natSum_nonneg ny _ (fun j _ => laplacian_1d_psd nx hx (fun i => u i j))
  have hy_nn : 0 ≤ natSum nx (fun i => lapQuad1D ny hy (fun j => u i j)) :=
    natSum_nonneg nx _ (fun i _ => laplacian_1d_psd ny hy (fun j => u i j))
  refine ⟨by unfold lapQuad2D; grind, ?_⟩
  constructor
  · intro hz i hi j hj
    unfold lapQuad2D at hz
    have hrx : natSum ny (fun j => lapQuad1D nx hx (fun i => u i j)) = 0 := by grind
    have hrow := (natSum_eq_zero_iff ny _ (fun j _ => laplacian_1d_psd nx hx (fun i => u i j))).mp hrx j hj
    exact (laplacian_1d_strictly_positive_definite nx hx hhx (fun i => u i j)).mp hrow i hi
  · intro hall
    unfold lapQuad2D
    have hrx : natSum ny (fun j => lapQuad1D nx hx (fun i => u i j)) = 0 := by
      apply (natSum_eq_zero_iff ny _ (fun j _ => laplacian_1d_psd nx hx (fun i => u i j))).mpr
      intro j hj
      exact (laplacian_1d_strictly_positive_definite nx hx hhx (fun i => u i j)).mpr (fun i hi => hall i hi j hj)
    have hry : natSum nx (fun i => lapQuad1D ny hy (fun j => u i j)) = 0 := by
      apply (natSum_eq_zero_iff nx _ (fun i _ => laplacian_1d_psd ny hy (fun j => u i j))).mpr
      intro i hi
      exact (laplacian_1d_strictly_positive_definite ny hy hhy (fun j => u i j)).mpr (fun j hj => hall i hi j hj)
    grind

-- =============================================================================
-- (c) Exact Algebraic Chebyshev / DST-I Stencil Eigenvalue Recurrence
-- =============================================================================

/-- Theorem 3a: Exact 1D 3-point FD stencil eigenvalue identity via Chebyshev /
    trigonometric three-term recurrence.
    For any mode `s` obeying `s(j+1) + s(j-1) = 2 * cos_θ * s(j)` (e.g. DST-I basis
    `s(j) = sin(j * k * π / N)`) and half-angle identity `1 - cos_θ = 2 * sin_half^2`,
    the 3-point FD operator satisfies:
    `(2 s(j) - s(j-1) - s(j+1)) / h^2 = (4 * sin_half^2 / h^2) * s(j)`. -/
theorem stencil_1d_dst1_eigenvalue
    (s_prev s_curr s_next cos_theta sin_half h : Rat)
    (h_rec : s_next + s_prev = 2 * cos_theta * s_curr)
    (h_half : 1 - cos_theta = 2 * (sin_half * sin_half)) :
    (2 * s_curr - s_prev - s_next) / (h * h) =
      (4 * (sin_half * sin_half) / (h * h)) * s_curr := by
  grind

/-- Theorem 3b: Exact 2D 5-point FD stencil eigenvalue identity for tensor-product
    DST-I modes `u(i, j) = sx(i) * sy(j)` (`powis2025_penning_kernels.cu` line 225):
    `-L_{5pt} (sx ⊗ sy) = (λ_x + λ_y) * (sx ⊗ sy)` where
    `λ_x = 4 sin^2(θ_x/2) / hx^2` and `λ_y = 4 sin^2(θ_y/2) / hy^2`. -/
theorem stencil_2d_5pt_dst1_eigenvalue
    (sx_m sx_0 sx_p sy_m sy_0 sy_p cx cy shx shy hx hy : Rat)
    (h_rec_x : sx_p + sx_m = 2 * cx * sx_0)
    (h_rec_y : sy_p + sy_m = 2 * cy * sy_0)
    (h_half_x : 1 - cx = 2 * (shx * shx))
    (h_half_y : 1 - cy = 2 * (shy * shy)) :
    (2 * (sx_0 * sy_0) - (sx_m * sy_0) - (sx_p * sy_0)) / (hx * hx) +
    (2 * (sx_0 * sy_0) - (sx_0 * sy_m) - (sx_0 * sy_p)) / (hy * hy) =
      (4 * (shx * shx) / (hx * hx) + 4 * (shy * shy) / (hy * hy)) * (sx_0 * sy_0) := by
  grind

/-- Theorem 3c: Strict positivity of the 2D separable DST-I 5-point eigenvalue
    `λ_x + λ_y > 0` whenever `sin(θ_x/2) ≠ 0`, `sin(θ_y/2) ≠ 0`, and `hx, hy ≠ 0`
    (guaranteeing zero division-by-zero in `powis_dst1_cols_solve` line 225). -/
theorem dst1_2d_eigenvalue_pos
    (shx shy hx hy : Rat)
    (hshx : shx ≠ 0) (hshy : shy ≠ 0) (hhx : hx ≠ 0) (hhy : hy ≠ 0) :
    0 < 4 * (shx * shx) / (hx * hx) + 4 * (shy * shy) / (hy * hy) := by
  have h1 : 0 < 4 * (shx * shx) := Rat.mul_pos (by decide) (rat_sq_pos_of_ne_zero hshx)
  have h2 : 0 < hx * hx := rat_sq_pos_of_ne_zero hhx
  have h3 : 0 < 4 * (shy * shy) := Rat.mul_pos (by decide) (rat_sq_pos_of_ne_zero hshy)
  have h4 : 0 < hy * hy := rat_sq_pos_of_ne_zero hhy
  have hd1 : 0 < 4 * (shx * shx) / (hx * hx) := by
    rw [Rat.div_def]; exact Rat.mul_pos h1 (Rat.inv_pos.mpr h2)
  have hd2 : 0 < 4 * (shy * shy) / (hy * hy) := by
    rw [Rat.div_def]; exact Rat.mul_pos h3 (Rat.inv_pos.mpr h4)
  grind

-- =============================================================================
-- (d) Discrete FD vs. Continuous Spectral Eigenvalue Bound (Noise Non-Amplification)
-- =============================================================================

/-- Theorem 4a: Exact discrete FD vs. continuous spectral eigenvalue inequality:
    Since `|sin(θ/2)| ≤ θ/2` for `θ ≥ 0`, we have `4 * sin^2(θ/2) ≤ θ^2` identically,
    and hence `λ_FD(k) = 4 sin^2(k h / 2) / h^2 ≤ k^2 = λ_spectral(k)`.
    This proves why exact 5-point FD eigenvalues match the discrete stencil and
    never over-amplify high-k electric-field modes relative to continuous `k^2`. -/
theorem discrete_fd_le_continuous_spectral
    (theta sin_half : Rat)
    (h_lower : -(theta / 2) ≤ sin_half)
    (h_upper : sin_half ≤ theta / 2) :
    4 * (sin_half * sin_half) ≤ theta * theta := by
  have h1 : 0 ≤ theta / 2 - sin_half := by grind
  have h2 : 0 ≤ theta / 2 + sin_half := by grind
  have hprod : 0 ≤ (theta / 2 - sin_half) * (theta / 2 + sin_half) := Rat.mul_nonneg h1 h2
  grind

/-- Theorem 4b: Exact rational Nyquist ratio bound:
    At the grid Nyquist wavenumber `θ = π` (`sin(π/2) = 1`), the exact 5-point FD
    eigenvalue is `4 / h^2` while the continuous spectral eigenvalue is `π^2 / h^2`.
    For any rational `pi_approx > 314/100`, `4 / pi_approx^2 < 41/100 < 1`
    (specifically `4 / π^2 ≈ 0.4053`), quantifying the exact 2.47× high-k damping gap. -/
theorem nyquist_fd_to_spectral_ratio_bound (pi_val : Rat) (hpi : (314 / 100 : Rat) < pi_val) :
    4 / (pi_val * pi_val) < (41 / 100 : Rat) := by
  have hpi_pos : 0 < pi_val := by grind
  have hpi2_pos : 0 < pi_val * pi_val := Rat.mul_pos hpi_pos hpi_pos
  have hpi2_gt : (314 / 100 : Rat) * (314 / 100 : Rat) < pi_val * pi_val := by
    have hdiff : pi_val * pi_val - (314 / 100 : Rat) * (314 / 100 : Rat) =
        (pi_val - 314 / 100) * (pi_val + 314 / 100) := by grind
    have hp1 : 0 < pi_val - 314 / 100 := by grind
    have hp2 : 0 < pi_val + 314 / 100 := by grind
    have hm := Rat.mul_pos hp1 hp2
    grind
  rw [Rat.lt_iff_sub_pos]
  have hsub : (41 / 100 : Rat) - 4 / (pi_val * pi_val) =
      ((41 / 100 : Rat) * (pi_val * pi_val) - 4) / (pi_val * pi_val) := by
    have hne : pi_val * pi_val ≠ 0 := by grind
    grind
  rw [hsub, Rat.div_def]
  have hnum_pos : 0 < (41 / 100 : Rat) * (pi_val * pi_val) - 4 := by
    have hchk : (4 : Rat) < (41 / 100 : Rat) * ((314 / 100 : Rat) * (314 / 100 : Rat)) := by grind
    have h41 : (0 : Rat) < 41 / 100 := by grind
    have hmul := Rat.mul_pos h41 (by grind : 0 < pi_val * pi_val - (314 / 100 : Rat) * (314 / 100 : Rat))
    grind
  exact Rat.mul_pos hnum_pos (Rat.inv_pos.mpr hpi2_pos)

/-- Theorem 4c: Exact Powis et al. (2025) `N = 256` 2D DST-I inverse normalization
    constant (`powis2025_penning_kernels.cu` line 223: `norm2d = 4 / (256 * 256) = 1 / 16384`). -/
theorem powis2025_dst1_2d_norm_exact :
    (4 : Rat) / (256 * 256) = (1 / 16384 : Rat) := by
  grind

end GraPHICFormal.DSTI5Point
