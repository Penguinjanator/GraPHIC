/-
  Pillar 1: Exact Discrete ECsim Energy Conservation & Implicit Mass-Matrix SPD
  =============================================================================
  Formalizes the exact discrete energy conservation proof of GraPHIC's Full ECsim
  solver (`modern/src/cft_revival/pic2d/ecsim_exact.py`, Lapenta 2017 / Chen & Chacon /
  Barnes 2021 / Marks & Gorodetsky 2025):

    (a) Single-particle implicit-midpoint kinetic energy identity (unmagnetized &
        3D poloidally-magnetized Boris rotation where `v_bar · (v_bar × B) = 0`).
    (b) Exact orthogonal meridional rotation preservation `v_r'^2 + v_t'^2 = v_r^2 + v_t^2`.
    (c) Multi-particle adjoint gather/scatter work identity over arbitrary finite
        particle lists and arbitrary finite grid node sets `Fin n`.
    (d) Exact discrete energy conservation `ΔK + ΔU = 0` in both direct electric-field
        form (`eps0 * (E_new - E_old) = -dt * J_bar`) and cylindrical electrostatic
        potential form (`A_vac (phi_new - phi_old) = dt * sum_p q_p W_p G_p^T v_bar_p`,
        matching `ecsim_exact.py` lines 50-66).
    (e) Symmetry and positive semi-definiteness (`v^T M_imp v ≥ 0`) of the implicit
        particle mass matrix `M_imp = sum_p c_p * G_p * G_p^T`, as well as strict
        positive definiteness of the 2D poloidal Boris inverse-rotation tensor
        `alpha_{p,(r,z)}` (`ecsim_exact.py` lines 224-236).
-/
import Std

namespace GraPHICFormal.ECsimEnergy

/-- Exact finite sum of a function over `Fin n`. -/
def finSum {n : Nat} (f : Fin n → Rat) : Rat :=
  (List.finRange n).foldl (fun acc j => acc + f j) 0

/-- Exact sum of a list of rationals. -/
def ratSum (xs : List Rat) : Rat :=
  xs.foldl (fun acc x => acc + x) 0

private theorem foldl_add_shift {α : Type} (xs : List α) (f : α → Rat) (init : Rat) :
    xs.foldl (fun acc x => acc + f x) init = init + xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs generalizing init with
  | nil => grind
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [ih (init + f a), ih (0 + f a)]
    grind

private theorem foldl_sum_add {α : Type} (xs : List α) (f g : α → Rat) :
    xs.foldl (fun acc x => acc + (f x + g x)) 0 =
      xs.foldl (fun acc x => acc + f x) 0 + xs.foldl (fun acc x => acc + g x) 0 := by
  induction xs with
  | nil => grind
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift t (fun x => f x + g x), foldl_add_shift t f, foldl_add_shift t g, ih]
    grind

private theorem foldl_sum_mul_left {α : Type} (xs : List α) (c : Rat) (f : α → Rat) :
    xs.foldl (fun acc x => acc + c * f x) 0 = c * xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs with
  | nil => grind
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift t (fun x => c * f x), foldl_add_shift t f, ih]
    grind

private theorem foldl_sum_mul_right {α : Type} (xs : List α) (c : Rat) (f : α → Rat) :
    xs.foldl (fun acc x => acc + f x * c) 0 = xs.foldl (fun acc x => acc + f x) 0 * c := by
  induction xs with
  | nil => grind
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift t (fun x => f x * c), foldl_add_shift t f, ih]
    grind

private theorem foldl_sum_congr {α : Type} (xs : List α) (f g : α → Rat)
    (h : ∀ x ∈ xs, f x = g x) :
    xs.foldl (fun acc x => acc + f x) 0 = xs.foldl (fun acc x => acc + g x) 0 := by
  induction xs with
  | nil => rfl
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift t f, foldl_add_shift t g]
    have ha : f a = g a := h a (List.Mem.head t)
    have ht : ∀ x ∈ t, f x = g x := fun x hx => h x (List.Mem.tail a hx)
    rw [ha, ih ht]

private theorem foldl_sum_comm {α β : Type} (xs : List α) (ys : List β) (f : α → β → Rat) :
    xs.foldl (fun acc x => acc + ys.foldl (fun acc2 y => acc2 + f x y) 0) 0 =
      ys.foldl (fun acc y => acc + xs.foldl (fun acc2 x => acc2 + f x y) 0) 0 := by
  induction xs with
  | nil =>
    simp only [List.foldl_nil]
    have hz : ys.foldl (fun acc _ => acc + (0 : Rat)) 0 = 0 := by
      induction ys with
      | nil => rfl
      | cons b tb ihb =>
        simp only [List.foldl_cons]
        rw [foldl_add_shift tb (fun _ => (0 : Rat)), ihb]
        grind
    exact hz.symm
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift t (fun x => ys.foldl (fun acc2 y => acc2 + f x y) 0)]
    rw [ih]
    have hstep :
        ys.foldl (fun acc y => acc + (f a y + t.foldl (fun acc2 x => acc2 + f x y) 0)) 0 =
          ys.foldl (fun acc y => acc + f a y) 0 +
            ys.foldl (fun acc y => acc + t.foldl (fun acc2 x => acc2 + f x y) 0) 0 :=
      foldl_sum_add ys (fun y => f a y) (fun y => t.foldl (fun acc2 x => acc2 + f x y) 0)
    have hcongr :
        ys.foldl (fun acc y => acc + t.foldl (fun acc2 x => acc2 + f x y) (0 + f a y)) 0 =
          ys.foldl (fun acc y => acc + (f a y + t.foldl (fun acc2 x => acc2 + f x y) 0)) 0 := by
      apply foldl_sum_congr
      intro y _
      rw [foldl_add_shift t (fun x => f x y) (0 + f a y)]
      grind
    rw [hcongr, hstep]
    grind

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

private theorem foldl_sum_nonneg {α : Type} (xs : List α) (f : α → Rat)
    (h : ∀ x ∈ xs, 0 ≤ f x) :
    0 ≤ xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift t f (0 + f a)]
    have ha : 0 ≤ f a := h a (List.Mem.head t)
    have ht : 0 ≤ t.foldl (fun acc x => acc + f x) 0 := ih (fun x hx => h x (List.Mem.tail a hx))
    grind

theorem finSum_add {n : Nat} (f g : Fin n → Rat) :
    finSum (fun j => f j + g j) = finSum f + finSum g :=
  foldl_sum_add (List.finRange n) f g

theorem finSum_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum (fun j => c * f j) = c * finSum f :=
  foldl_sum_mul_left (List.finRange n) c f

theorem finSum_mul_right {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum (fun j => f j * c) = finSum f * c :=
  foldl_sum_mul_right (List.finRange n) c f

theorem finSum_congr {n : Nat} (f g : Fin n → Rat) (h : ∀ j, f j = g j) :
    finSum f = finSum g :=
  foldl_sum_congr (List.finRange n) f g (fun j _ => h j)

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) :=
  foldl_sum_comm (List.finRange m) (List.finRange n) f

-- =============================================================================
-- (a) Single-Particle Implicit-Midpoint Energy Identities (Unmagnetized & 3D Boris)
-- =============================================================================

/-- Theorem 1a: Exact single-particle implicit-midpoint kinetic energy identity.
    When `v_new - v_old = (q * dt / m) * E_bar` with `m ≠ 0`, the exact change in
    quadratic kinetic energy equals the midpoint electric work `q * dt * v_bar * E_bar`. -/
theorem single_particle_midpoint_energy_identity
    (m q dt v_old v_new E_bar : Rat)
    (hm : m ≠ 0)
    (h_push : v_new - v_old = (q * dt / m) * E_bar) :
    (1 / 2 : Rat) * m * (v_new * v_new - v_old * v_old) =
      q * dt * ((v_new + v_old) / 2) * E_bar := by
  grind

/-- Weighted macro-particle version of the single-particle midpoint energy identity. -/
theorem single_macroparticle_midpoint_energy_identity
    (m q W dt v_old v_new E_bar : Rat)
    (hm : m ≠ 0)
    (h_push : v_new - v_old = (q * dt / m) * E_bar) :
    (1 / 2 : Rat) * m * W * (v_new * v_new - v_old * v_old) =
      q * W * dt * ((v_new + v_old) / 2) * E_bar := by
  grind

/-- Exact algebraic orthogonality of the magnetic Lorentz force: `v · (v × B) = 0`. -/
theorem magnetic_lorentz_zero_work
    (vr vt vz br bt bz : Rat) :
    vr * (vt * bz - vz * bt) + vt * (vz * br - vr * bz) + vz * (vr * bt - vt * br) = 0 := by
  grind

/-- Theorem 1b: Full 3D magnetized implicit-midpoint energy identity
    (matches `ecsim_exact.py` lines 26-27 & 51-54).
    Even with arbitrary 3D magnetic field `B = (Br, Bt, Bz)`, the magnetic Lorentz force
    performs identically zero discrete work at the midpoint, so `ΔK` depends strictly on
    `E_bar = (Er, Et, Ez)`. -/
theorem single_particle_3d_magnetized_energy_identity
    (m q W dt vr0 vt0 vz0 vr1 vt1 vz1 er et ez br bt bz : Rat)
    (hm : m ≠ 0)
    (h_r : vr1 - vr0 = (q * dt / m) * (er + ((vt1 + vt0) / 2) * bz - ((vz1 + vz0) / 2) * bt))
    (h_t : vt1 - vt0 = (q * dt / m) * (et + ((vz1 + vz0) / 2) * br - ((vr1 + vr0) / 2) * bz))
    (h_z : vz1 - vz0 = (q * dt / m) * (ez + ((vr1 + vr0) / 2) * bt - ((vt1 + vt0) / 2) * br)) :
    (1 / 2 : Rat) * m * W *
        ((vr1 * vr1 + vt1 * vt1 + vz1 * vz1) - (vr0 * vr0 + vt0 * vt0 + vz0 * vz0)) =
      q * W * dt *
        (((vr1 + vr0) / 2) * er + ((vt1 + vt0) / 2) * et + ((vz1 + vz0) / 2) * ez) := by
  grind

/-- Exact speed-squared conservation of the cylindrical meridional coordinate rotation
    (`ecsim_exact.py` lines 715-716: `vr_rot = vr*c + vt*s, vt_rot = -vr*s + vt*c`). -/
theorem meridional_rotation_preserves_speed_sq
    (vr vt c s : Rat) (h_unit : c * c + s * s = 1) :
    (vr * c + vt * s) * (vr * c + vt * s) + (-vr * s + vt * c) * (-vr * s + vt * c) =
      vr * vr + vt * vt := by
  grind

/-- Strict positive definiteness of the 2D poloidal Boris inverse-rotation sub-block
    `alpha_{p,(r,z)} = (1 / (1 + β_r^2 + β_z^2)) * [[1 + β_r^2, β_r β_z], [β_r β_z, 1 + β_z^2]]`
    implemented in `boris_rotation_components` (`ecsim_exact.py` lines 224-236). -/
theorem poloidal_boris_alpha_spd
    (beta_r beta_z u_r u_z : Rat)
    (hu : u_r ≠ 0 ∨ u_z ≠ 0) :
    let denom := 1 + beta_r * beta_r + beta_z * beta_z
    let a_rr := (1 + beta_r * beta_r) / denom
    let a_rz := (beta_r * beta_z) / denom
    let a_zz := (1 + beta_z * beta_z) / denom
    0 < u_r * (a_rr * u_r + a_rz * u_z) + u_z * (a_rz * u_r + a_zz * u_z) := by
  intro denom a_rr a_rz a_zz
  have hbr : 0 ≤ beta_r * beta_r := rat_sq_nonneg beta_r
  have hbz : 0 ≤ beta_z * beta_z := rat_sq_nonneg beta_z
  have hdenom_pos : 0 < denom := by
    change 0 < 1 + beta_r * beta_r + beta_z * beta_z
    grind
  have hdenom_ne : denom ≠ 0 := by grind
  have hnum_eq :
      u_r * (a_rr * u_r + a_rz * u_z) + u_z * (a_rz * u_r + a_zz * u_z) =
        (u_r * u_r + u_z * u_z + (beta_r * u_r + beta_z * u_z) * (beta_r * u_r + beta_z * u_z)) / denom := by
    dsimp only [a_rr, a_rz, a_zz]
    grind
  rw [hnum_eq, Rat.div_def]
  have hcross : 0 ≤ (beta_r * u_r + beta_z * u_z) * (beta_r * u_r + beta_z * u_z) :=
    rat_sq_nonneg (beta_r * u_r + beta_z * u_z)
  have hu2_pos : 0 < u_r * u_r + u_z * u_z := by
    rcases hu with hur | huz
    · have h1 : 0 < u_r * u_r := rat_sq_pos_of_ne_zero hur
      have h2 : 0 ≤ u_z * u_z := rat_sq_nonneg u_z
      grind
    · have h1 : 0 ≤ u_r * u_r := rat_sq_nonneg u_r
      have h2 : 0 < u_z * u_z := rat_sq_pos_of_ne_zero huz
      grind
  have hnum_pos : 0 < u_r * u_r + u_z * u_z + (beta_r * u_r + beta_z * u_z) * (beta_r * u_r + beta_z * u_z) := by
    grind
  exact Rat.mul_pos hnum_pos (Rat.inv_pos.mpr hdenom_pos)

-- =============================================================================
-- (b) Multi-Particle Adjoint Gather/Scatter Work Sum
-- =============================================================================

/-- An ECsim macro-particle with mass `m`, charge `q`, weight `W`, old/new velocities,
    and nodal gather/scatter stencil `G : Fin n → Rat`. -/
structure ECsimParticle (n : Nat) where
  m : Rat
  q : Rat
  W : Rat
  v_old : Rat
  v_new : Rat
  G : Fin n → Rat

/-- Midpoint velocity `v_bar = (v_new + v_old) / 2`. -/
def ECsimParticle.vBar {n : Nat} (p : ECsimParticle n) : Rat :=
  (p.v_new + p.v_old) / 2

/-- Gathered midpoint electric field at particle `p`: `E_bar_p = sum_j G_p(j) * E_bar(j)`. -/
def gatherField {n : Nat} (G : Fin n → Rat) (E_bar : Fin n → Rat) : Rat :=
  finSum (fun j => G j * E_bar j)

/-- Scattered nodal midpoint current `J_bar(j) = sum_p q_p * W_p * v_bar_p * G_p(j)`. -/
def scatterCurrent {n : Nat} (ps : List (ECsimParticle n)) (j : Fin n) : Rat :=
  ps.foldl (fun acc p => acc + p.q * p.W * p.vBar * p.G j) 0

/-- Total discrete particle kinetic energy change `ΔK`. -/
def deltaK {n : Nat} (ps : List (ECsimParticle n)) : Rat :=
  ps.foldl (fun acc p => acc + (1 / 2 : Rat) * p.m * p.W * (p.v_new * p.v_new - p.v_old * p.v_old)) 0

/-- Total discrete field energy change `ΔU` for uniform permittivity `eps0`. -/
def deltaU {n : Nat} (eps0 : Rat) (E_old E_new : Fin n → Rat) : Rat :=
  finSum (fun j => (1 / 2 : Rat) * eps0 * (E_new j * E_new j - E_old j * E_old j))

/-- Theorem 2: Exact multi-particle work adjoint identity over arbitrary finite
    particle lists and arbitrary finite grids under exact transpose gather/scatter `G_p^T`. -/
theorem multi_particle_work_adjoint_identity {n : Nat}
    (ps : List (ECsimParticle n))
    (E_bar : Fin n → Rat)
    (dt : Rat) :
    ps.foldl (fun acc p => acc + p.q * p.W * dt * p.vBar * gatherField p.G E_bar) 0 =
      dt * finSum (fun j => scatterCurrent ps j * E_bar j) := by
  unfold gatherField scatterCurrent finSum
  have h1 :
      ps.foldl (fun acc p =>
          acc + p.q * p.W * dt * p.vBar *
            (List.finRange n).foldl (fun a j => a + p.G j * E_bar j) 0) 0 =
      ps.foldl (fun acc p =>
          acc + (List.finRange n).foldl
            (fun a j => a + (p.q * p.W * dt * p.vBar) * (p.G j * E_bar j)) 0) 0 := by
    apply foldl_sum_congr
    intro p _
    exact (foldl_sum_mul_left (List.finRange n) (p.q * p.W * dt * p.vBar) (fun j => p.G j * E_bar j)).symm
  rw [h1]
  rw [foldl_sum_comm ps (List.finRange n) (fun p j => (p.q * p.W * dt * p.vBar) * (p.G j * E_bar j))]
  rw [← foldl_sum_mul_left (List.finRange n) dt]
  apply foldl_sum_congr
  intro j _
  have h2 :
      dt * (ps.foldl (fun acc p => acc + p.q * p.W * p.vBar * p.G j) 0 * E_bar j) =
        (dt * E_bar j) * ps.foldl (fun acc p => acc + p.q * p.W * p.vBar * p.G j) 0 := by
    grind
  rw [h2, ← foldl_sum_mul_left ps (dt * E_bar j)]
  apply foldl_sum_congr
  intro p _
  grind

-- =============================================================================
-- (c) Exact Discrete Energy Cancellation ΔK + ΔU = 0
-- =============================================================================

/-- Theorem 3a: Exact discrete ECsim energy conservation (`ΔK + ΔU = 0`) over arbitrary
    particle lists, arbitrary grid size `n`, arbitrary `dt`, `eps0`, masses, charges,
    macro-weights, and stencils `G_p` when the discrete Ampère law
    `eps0 * (E_new j - E_old j) = -dt * J_bar j` holds. -/
theorem ecsim_exact_energy_conservation {n : Nat}
    (ps : List (ECsimParticle n))
    (eps0 dt : Rat)
    (E_old E_new : Fin n → Rat)
    (h_mass : ∀ p ∈ ps, p.m ≠ 0)
    (h_push : ∀ p ∈ ps,
      p.v_new - p.v_old =
        (p.q * dt / p.m) * gatherField p.G (fun j => (E_new j + E_old j) / 2))
    (h_ampere : ∀ j : Fin n,
      eps0 * (E_new j - E_old j) = -dt * scatterCurrent ps j) :
    deltaK ps + deltaU eps0 E_old E_new = 0 := by
  let E_bar : Fin n → Rat := fun j => (E_new j + E_old j) / 2
  have hK : deltaK ps = dt * finSum (fun j => scatterCurrent ps j * E_bar j) := by
    unfold deltaK
    have h_each :
        ps.foldl (fun acc p => acc + (1 / 2 : Rat) * p.m * p.W * (p.v_new * p.v_new - p.v_old * p.v_old)) 0 =
        ps.foldl (fun acc p => acc + p.q * p.W * dt * p.vBar * gatherField p.G E_bar) 0 := by
      apply foldl_sum_congr
      intro p hp
      exact single_macroparticle_midpoint_energy_identity p.m p.q p.W dt p.v_old p.v_new
        (gatherField p.G E_bar) (h_mass p hp) (h_push p hp)
    rw [h_each]
    exact multi_particle_work_adjoint_identity ps E_bar dt
  have hU : deltaU eps0 E_old E_new = -(dt * finSum (fun j => scatterCurrent ps j * E_bar j)) := by
    unfold deltaU
    have h_node :
        finSum (fun j => (1 / 2 : Rat) * eps0 * (E_new j * E_new j - E_old j * E_old j)) =
        finSum (fun j => (-dt) * (scatterCurrent ps j * E_bar j)) := by
      apply finSum_congr
      intro j
      have ha := h_ampere j
      dsimp only [E_bar]
      grind
    rw [h_node, finSum_mul_left]
    grind
  rw [hK, hU]
  grind

/-- Quadratic form `u^T A v = sum_{j,k} u_j * A(j,k) * v_k`. -/
def quadForm {n : Nat} (A : Fin n → Fin n → Rat) (u v : Fin n → Rat) : Rat :=
  finSum (fun j => u j * finSum (fun k => A j k * v k))

/-- Symmetry identity for discrete electrostatic field energy change (`ecsim_exact.py` lines 56-59):
    For any symmetric operator `A`,
    `(1/2) phi_new^T A phi_new - (1/2) phi_old^T A phi_old = phi_bar^T A (phi_new - phi_old)`. -/
theorem symmetric_field_energy_difference {n : Nat}
    (A : Fin n → Fin n → Rat)
    (h_sym : ∀ j k, A j k = A k j)
    (phi_old phi_new : Fin n → Rat) :
    (1 / 2 : Rat) * quadForm A phi_new phi_new - (1 / 2 : Rat) * quadForm A phi_old phi_old =
      quadForm A (fun j => (phi_new j + phi_old j) / 2) (fun k => phi_new k - phi_old k) := by
  unfold quadForm
  have hcross :
      finSum (fun j => phi_new j * finSum (fun k => A j k * phi_old k)) =
      finSum (fun j => phi_old j * finSum (fun k => A j k * phi_new k)) := by
    have hL :
        finSum (fun j => phi_new j * finSum (fun k => A j k * phi_old k)) =
        finSum (fun j => finSum (fun k => phi_new j * (A j k * phi_old k))) := by
      apply finSum_congr
      intro j
      exact (finSum_mul_left (phi_new j) (fun k => A j k * phi_old k)).symm
    have hR :
        finSum (fun j => phi_old j * finSum (fun k => A j k * phi_new k)) =
        finSum (fun j => finSum (fun k => phi_old j * (A j k * phi_new k))) := by
      apply finSum_congr
      intro j
      exact (finSum_mul_left (phi_old j) (fun k => A j k * phi_new k)).symm
    rw [hL, hR, finSum_comm (fun j k => phi_new j * (A j k * phi_old k))]
    apply finSum_congr
    intro k
    apply finSum_congr
    intro j
    rw [h_sym j k]
    grind
  have hexpand :
      finSum (fun j => ((phi_new j + phi_old j) / 2) * finSum (fun k => A j k * (phi_new k - phi_old k))) =
      (1 / 2 : Rat) * finSum (fun j => phi_new j * finSum (fun k => A j k * phi_new k)) -
      (1 / 2 : Rat) * finSum (fun j => phi_old j * finSum (fun k => A j k * phi_old k)) +
      (1 / 2 : Rat) * finSum (fun j => phi_old j * finSum (fun k => A j k * phi_new k)) -
      (1 / 2 : Rat) * finSum (fun j => phi_new j * finSum (fun k => A j k * phi_old k)) := by
    have hstep1 :
        ∀ j, finSum (fun k => A j k * (phi_new k - phi_old k)) =
          finSum (fun k => A j k * phi_new k) + finSum (fun k => -(A j k * phi_old k)) := by
      intro j
      rw [← finSum_add]
      apply finSum_congr
      intro k
      grind
    have hneg :
        ∀ j, finSum (fun k => -(A j k * phi_old k)) = -finSum (fun k => A j k * phi_old k) := by
      intro j
      have hmul : finSum (fun k => (-1 : Rat) * (A j k * phi_old k)) =
          (-1 : Rat) * finSum (fun k => A j k * phi_old k) :=
        finSum_mul_left (-1) (fun k => A j k * phi_old k)
      have hcon : finSum (fun k => -(A j k * phi_old k)) =
          finSum (fun k => (-1 : Rat) * (A j k * phi_old k)) := by
        apply finSum_congr; intro k; grind
      rw [hcon, hmul]; grind
    have hinner :
        finSum (fun j => ((phi_new j + phi_old j) / 2) * finSum (fun k => A j k * (phi_new k - phi_old k))) =
        finSum (fun j =>
          ((1 / 2 : Rat) * (phi_new j * finSum (fun k => A j k * phi_new k)) +
           (1 / 2 : Rat) * (phi_old j * finSum (fun k => A j k * phi_new k))) +
          ((-1 / 2 : Rat) * (phi_new j * finSum (fun k => A j k * phi_old k)) +
           (-1 / 2 : Rat) * (phi_old j * finSum (fun k => A j k * phi_old k)))) := by
      apply finSum_congr
      intro j
      rw [hstep1 j, hneg j]
      grind
    rw [hinner, finSum_add, finSum_add, finSum_add,
        finSum_mul_left, finSum_mul_left, finSum_mul_left, finSum_mul_left]
    grind
  rw [hexpand, hcross]
  grind

/-- Theorem 3b: Exact cylindrical electrostatic potential-form ECsim energy conservation
    (directly matching `ecsim_exact.py` lines 53-65).
    When `E_p = -G_p phi_bar` and the symmetric vacuum operator `A_vac` satisfies
    `(A_vac (phi_new - phi_old))_j = dt * sum_p q_p W_p v_bar_p G_p(j)`,
    we have `ΔK + ΔU_phi = 0` identically. -/
theorem ecsim_potential_form_energy_conservation {n : Nat}
    (ps : List (ECsimParticle n))
    (A_vac : Fin n → Fin n → Rat)
    (h_sym : ∀ j k, A_vac j k = A_vac k j)
    (dt : Rat)
    (phi_old phi_new : Fin n → Rat)
    (h_mass : ∀ p ∈ ps, p.m ≠ 0)
    (h_push : ∀ p ∈ ps,
      p.v_new - p.v_old =
        (p.q * dt / p.m) * (-gatherField p.G (fun j => (phi_new j + phi_old j) / 2)))
    (h_gauss_ampere : ∀ j : Fin n,
      finSum (fun k => A_vac j k * (phi_new k - phi_old k)) = dt * scatterCurrent ps j) :
    deltaK ps +
      ((1 / 2 : Rat) * quadForm A_vac phi_new phi_new -
       (1 / 2 : Rat) * quadForm A_vac phi_old phi_old) = 0 := by
  let phi_bar : Fin n → Rat := fun j => (phi_new j + phi_old j) / 2
  have hU :
      (1 / 2 : Rat) * quadForm A_vac phi_new phi_new -
      (1 / 2 : Rat) * quadForm A_vac phi_old phi_old =
      dt * finSum (fun j => scatterCurrent ps j * phi_bar j) := by
    rw [symmetric_field_energy_difference A_vac h_sym phi_old phi_new]
    unfold quadForm
    have hcon :
        finSum (fun j => phi_bar j * finSum (fun k => A_vac j k * (phi_new k - phi_old k))) =
        finSum (fun j => dt * (scatterCurrent ps j * phi_bar j)) := by
      apply finSum_congr
      intro j
      rw [h_gauss_ampere j]
      grind
    rw [hcon, finSum_mul_left]
  have hK : deltaK ps = -(dt * finSum (fun j => scatterCurrent ps j * phi_bar j)) := by
    unfold deltaK
    have h_each :
        ps.foldl (fun acc p => acc + (1 / 2 : Rat) * p.m * p.W * (p.v_new * p.v_new - p.v_old * p.v_old)) 0 =
        ps.foldl (fun acc p => acc + (-1 : Rat) * (p.q * p.W * dt * p.vBar * gatherField p.G phi_bar)) 0 := by
      apply foldl_sum_congr
      intro p hp
      have hsingle := single_macroparticle_midpoint_energy_identity p.m p.q p.W dt p.v_old p.v_new
        (-gatherField p.G phi_bar) (h_mass p hp) (h_push p hp)
      unfold ECsimParticle.vBar
      grind
    rw [h_each, foldl_sum_mul_left, multi_particle_work_adjoint_identity ps phi_bar dt]
    grind
  rw [hK, hU]
  grind

-- =============================================================================
-- (d) Implicit Particle Mass Matrix M_imp Symmetry & Positive Semi-Definiteness
-- =============================================================================

/-- Entry `(j, k)` of the implicit particle mass matrix
    `M_imp(j, k) = sum_p c_p * G_p(j) * G_p(k)`. -/
def massMatrixEntry {n : Nat} (terms : List (Rat × (Fin n → Rat))) (j k : Fin n) : Rat :=
  terms.foldl (fun acc t => acc + t.1 * t.2 j * t.2 k) 0

/-- Theorem 4a: Exact symmetry of the implicit particle mass matrix `M_imp`. -/
theorem mass_matrix_symmetric {n : Nat}
    (terms : List (Rat × (Fin n → Rat))) (j k : Fin n) :
    massMatrixEntry terms j k = massMatrixEntry terms k j := by
  unfold massMatrixEntry
  apply foldl_sum_congr
  intro t _
  grind

/-- Exact quadratic-form factorization of `v^T M_imp v`:
    `v^T M_imp v = sum_p c_p * (sum_j G_p(j) * v(j))^2`. -/
theorem mass_matrix_quad_form_eq {n : Nat}
    (terms : List (Rat × (Fin n → Rat))) (v : Fin n → Rat) :
    quadForm (massMatrixEntry terms) v v =
      terms.foldl (fun acc t => acc + t.1 * (gatherField t.2 v) * (gatherField t.2 v)) 0 := by
  unfold quadForm massMatrixEntry gatherField finSum
  -- Move v(j) and v(k) inside the inner sums
  have hL1 :
      (List.finRange n).foldl (fun acc j =>
        acc + v j * (List.finRange n).foldl (fun acc2 k =>
          acc2 + terms.foldl (fun a t => a + t.1 * t.2 j * t.2 k) 0 * v k) 0) 0 =
      (List.finRange n).foldl (fun acc j =>
        acc + (List.finRange n).foldl (fun acc2 k =>
          acc2 + terms.foldl (fun a t => a + t.1 * (t.2 j * v j) * (t.2 k * v k)) 0) 0) 0 := by
    apply foldl_sum_congr
    intro j _
    rw [← foldl_sum_mul_left (List.finRange n) (v j)]
    apply foldl_sum_congr
    intro k _
    rw [← foldl_sum_mul_right terms (v k), ← foldl_sum_mul_left terms (v j)]
    apply foldl_sum_congr
    intro t _
    grind
  rw [hL1]
  -- Swap sum_k and sum_t inside each j
  have hL2 :
      (List.finRange n).foldl (fun acc j =>
        acc + (List.finRange n).foldl (fun acc2 k =>
          acc2 + terms.foldl (fun a t => a + t.1 * (t.2 j * v j) * (t.2 k * v k)) 0) 0) 0 =
      (List.finRange n).foldl (fun acc j =>
        acc + terms.foldl (fun a t =>
          a + (List.finRange n).foldl (fun acc2 k => acc2 + t.1 * (t.2 j * v j) * (t.2 k * v k)) 0) 0) 0 := by
    apply foldl_sum_congr
    intro j _
    exact foldl_sum_comm (List.finRange n) terms (fun k t => t.1 * (t.2 j * v j) * (t.2 k * v k))
  rw [hL2]
  -- Swap sum_j and sum_t
  rw [foldl_sum_comm (List.finRange n) terms
    (fun j t => (List.finRange n).foldl (fun acc2 k => acc2 + t.1 * (t.2 j * v j) * (t.2 k * v k)) 0)]
  apply foldl_sum_congr
  intro t _
  have hinner :
      (List.finRange n).foldl (fun acc j =>
        acc + (List.finRange n).foldl (fun acc2 k => acc2 + t.1 * (t.2 j * v j) * (t.2 k * v k)) 0) 0 =
      (List.finRange n).foldl (fun acc j =>
        acc + (t.1 * (t.2 j * v j)) * (List.finRange n).foldl (fun acc2 k => acc2 + t.2 k * v k) 0) 0 := by
    apply foldl_sum_congr
    intro j _
    exact foldl_sum_mul_left (List.finRange n) (t.1 * (t.2 j * v j)) (fun k => t.2 k * v k)
  rw [hinner]
  rw [foldl_sum_mul_right (List.finRange n) ((List.finRange n).foldl (fun acc2 k => acc2 + t.2 k * v k) 0)
        (fun j => t.1 * (t.2 j * v j))]
  rw [foldl_sum_mul_left (List.finRange n) t.1 (fun j => t.2 j * v j)]

/-- Theorem 4b: Positive semi-definiteness of the implicit particle mass matrix `M_imp`:
    `v^T M_imp v ≥ 0` for all nodal potential vectors `v` whenever every particle weight
    `c_p = (θ dt^2 / 2) * (q_p^2 W_p / m_p) ≥ 0`. -/
theorem mass_matrix_psd {n : Nat}
    (terms : List (Rat × (Fin n → Rat)))
    (hc : ∀ t ∈ terms, 0 ≤ t.1)
    (v : Fin n → Rat) :
    0 ≤ quadForm (massMatrixEntry terms) v v := by
  rw [mass_matrix_quad_form_eq]
  apply foldl_sum_nonneg
  intro t ht
  have hsq : 0 ≤ gatherField t.2 v * gatherField t.2 v := rat_sq_nonneg (gatherField t.2 v)
  have hmul : 0 ≤ t.1 * (gatherField t.2 v * gatherField t.2 v) := Rat.mul_nonneg (hc t ht) hsq
  have heq : t.1 * gatherField t.2 v * gatherField t.2 v =
      t.1 * (gatherField t.2 v * gatherField t.2 v) := by grind
  rw [heq]
  exact hmul

end GraPHICFormal.ECsimEnergy
