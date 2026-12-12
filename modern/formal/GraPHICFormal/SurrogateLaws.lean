/-
  Pillar 4: GraPHIC Stage 4A v3 Surrogate Analytical Conservation Laws
  ====================================================================
  Formalizes the exact analytical conservation laws enforced in GraPHIC's
  Stage 4A v3 5-model physics-informed neural operator ensemble
  (`surrogate-models/graphic_foundation_loader.py`, lines 23-47 `_derive_analytical`):

    (a) Specific impulse positivity: `Isp = T / (mdot * g0) > 0` for `T, mdot, g0 > 0`.
    (b) Exact anode efficiency conservation identity:
        `eta_a = T^2 / (2 * mdot * Va * Ia) = (g0 * Isp * T) / (2 * Va * Ia)`,
        and percentage form `eta_pct = 100 * eta_a`.
    (c) Strict anti-monotonicity of uncapped wall lifetime `L_wall = t_wall / e_wall`:
        `0 < e1 < e2 → L_wall(e2) < L_wall(e1)` for `t_wall > 0`.
    (d) Exact guard-epsilon denominator safety analysis for `_derive_analytical`:
        proves all guarded denominators (`max(mdot * g0, 1e-12)`,
        `max(2 * mdot * Va * Ia, 1e-12)`, `max(er, 1e-5)`) are strictly positive
        and characterizes the exact regime where clamping does vs. does not distort
        the analytical conservation identity.
-/
import Std

namespace GraPHICFormal.SurrogateLaws

/-- Standard gravity `g0 = 9.80665 m/s^2` as an exact rational (`G0_M_S2` in `graphic_foundation_loader.py`). -/
def G0_M_S2 : Rat := 980665 / 100000

/-- Exact xenon mass flow conversion `SCCM_XE_TO_KG_S = 4.477962e17 * 2.1801714e-25 kg/s/sccm`. -/
def SCCM_XE_TO_KG_S : Rat := (4477962 * 21801714 : Rat) / (10^21 : Rat)

/-- Specific impulse `Isp = T / (mdot * g0)`. -/
def specificImpulse (T mdot g0 : Rat) : Rat :=
  T / (mdot * g0)

/-- Anode efficiency (fractional) `eta_a = T^2 / (2 * mdot * Va * Ia)`. -/
def anodeEfficiency (T mdot Va Ia : Rat) : Rat :=
  (T * T) / (2 * mdot * Va * Ia)

/-- Anode efficiency in percent (`eta_pct = 100 * eta_a`, matching `_derive_analytical` line 45). -/
def anodeEfficiencyPct (T mdot Va Ia : Rat) : Rat :=
  100 * (T * T) / (2 * mdot * Va * Ia)

/-- Uncapped channel wall lifetime `L_wall = t_wall / e_wall`. -/
def wallLifetime (t_wall e_wall : Rat) : Rat :=
  t_wall / e_wall

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  have hinv : 0 < b⁻¹ := Rat.inv_pos.mpr hb
  exact Rat.mul_nonneg ha (by grind)

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hnx hnx
    have heq : (-x) * (-x) = x * x := by grind
    rw [heq] at hmul
    exact hmul

/-- Standard gravity `G0_M_S2 = 9.80665` is strictly positive. -/
theorem g0_pos : 0 < G0_M_S2 := by
  unfold G0_M_S2
  grind

/-- Xenon sccm-to-kg/s conversion constant is strictly positive. -/
theorem sccm_xe_to_kg_s_pos : 0 < SCCM_XE_TO_KG_S := by
  unfold SCCM_XE_TO_KG_S
  grind

/-- Theorem 1: Specific impulse positivity `Isp = T / (mdot * g0) > 0`
    whenever `T > 0`, `mdot > 0`, and `g0 > 0`. -/
theorem isp_pos (T mdot g0 : Rat)
    (hT : 0 < T) (hmdot : 0 < mdot) (hg0 : 0 < g0) :
    0 < specificImpulse T mdot g0 := by
  unfold specificImpulse
  exact rat_div_pos hT (Rat.mul_pos hmdot hg0)

/-- Theorem 2a: Exact analytical anode efficiency conservation identity:
    `eta_a = T^2 / (2 * mdot * Va * Ia) = (g0 * Isp * T) / (2 * Va * Ia)`. -/
theorem eta_anode_conservation_identity
    (T mdot Va Ia g0 : Rat)
    (hmdot : mdot ≠ 0) (hVa : Va ≠ 0) (hIa : Ia ≠ 0) (hg0 : g0 ≠ 0) :
    anodeEfficiency T mdot Va Ia =
      (g0 * specificImpulse T mdot g0 * T) / (2 * Va * Ia) := by
  unfold anodeEfficiency specificImpulse
  grind

/-- Theorem 2b: Percentage form of the exact anode efficiency identity
    (`_derive_analytical` line 45 in `graphic_foundation_loader.py`). -/
theorem eta_anode_pct_conservation_identity
    (T mdot Va Ia g0 : Rat)
    (hmdot : mdot ≠ 0) (hVa : Va ≠ 0) (hIa : Ia ≠ 0) (hg0 : g0 ≠ 0) :
    anodeEfficiencyPct T mdot Va Ia =
      100 * ((g0 * specificImpulse T mdot g0 * T) / (2 * Va * Ia)) := by
  unfold anodeEfficiencyPct specificImpulse
  grind

/-- Theorem 2c: Non-negativity of anode efficiency for all thrusts `T`
    when `mdot, Va, Ia > 0`. -/
theorem eta_anode_nonneg (T mdot Va Ia : Rat)
    (hmdot : 0 < mdot) (hVa : 0 < Va) (hIa : 0 < Ia) :
    0 ≤ anodeEfficiency T mdot Va Ia := by
  unfold anodeEfficiency
  have hden : 0 < 2 * mdot * Va * Ia := by
    have h2 : (0 : Rat) < 2 := by decide
    exact Rat.mul_pos (Rat.mul_pos (Rat.mul_pos h2 hmdot) hVa) hIa
  exact rat_div_nonneg (rat_sq_nonneg T) hden

/-- Theorem 2d: Strict positivity of anode efficiency when `T, mdot, Va, Ia > 0`. -/
theorem eta_anode_pos (T mdot Va Ia : Rat)
    (hT : 0 < T) (hmdot : 0 < mdot) (hVa : 0 < Va) (hIa : 0 < Ia) :
    0 < anodeEfficiency T mdot Va Ia := by
  unfold anodeEfficiency
  have hden : 0 < 2 * mdot * Va * Ia := by
    have h2 : (0 : Rat) < 2 := by decide
    exact Rat.mul_pos (Rat.mul_pos (Rat.mul_pos h2 hmdot) hVa) hIa
  exact rat_div_pos (Rat.mul_pos hT hT) hden

/-- Theorem 3: Strict anti-monotonicity of uncapped channel wall lifetime
    `L_wall = t_wall / e_wall`: for `t_wall > 0` and `0 < e1 < e2`,
    `L_wall(t_wall, e2) < L_wall(t_wall, e1)`. -/
theorem wall_lifetime_strict_antitone
    (t_wall e1 e2 : Rat)
    (ht : 0 < t_wall) (he1 : 0 < e1) (h12 : e1 < e2) :
    wallLifetime t_wall e2 < wallLifetime t_wall e1 := by
  unfold wallLifetime
  have he2 : 0 < e2 := by grind
  have he1_ne : e1 ≠ 0 := by grind
  have he2_ne : e2 ≠ 0 := by grind
  rw [Rat.lt_iff_sub_pos]
  have hdiff : t_wall / e1 - t_wall / e2 = (t_wall * (e2 - e1)) / (e1 * e2) := by
    grind
  rw [hdiff]
  have hsub : 0 < e2 - e1 := (Rat.lt_iff_sub_pos e1 e2).mp h12
  exact rat_div_pos (Rat.mul_pos ht hsub) (Rat.mul_pos he1 he2)

-- =============================================================================
-- Guarded `_derive_analytical` Denominator Safety & Clamp-Activation Analysis
-- =============================================================================

/-- Guarded specific impulse matching line 44 of `graphic_foundation_loader.py`. -/
def guardedIsp (T mdot g0 : Rat) : Rat :=
  T / max (mdot * g0) (1 / 10^12)

/-- Guarded anode efficiency matching line 45 of `graphic_foundation_loader.py`. -/
def guardedEtaPct (T mdot Va Ia : Rat) : Rat :=
  100 * (T * T) / max (2 * mdot * Va * Ia) (1 / 10^12)

/-- Guarded wall lifetime matching line 46 of `graphic_foundation_loader.py`. -/
def guardedWallLifetime (wt er : Rat) : Rat :=
  wt / max er (1 / 10^5)

/-- Theorem 4a: All three guarded denominators in `_derive_analytical` are strictly
    positive for arbitrary (even negative or zero) inputs, guaranteeing NaN/Inf-free
    division safety. -/
theorem guarded_denominators_strictly_pos (mdot g0 Va Ia er : Rat) :
    0 < max (mdot * g0) (1 / 10^12) ∧
    0 < max (2 * mdot * Va * Ia) (1 / 10^12) ∧
    0 < max er (1 / 10^5) := by
  have h12 : (0 : Rat) < 1 / 10^12 := by grind
  have h5 : (0 : Rat) < 1 / 10^5 := by grind
  refine ⟨?_, ?_, ?_⟩ <;> grind

/-- Theorem 4b: Exact regime theorem — whenever `mdot * g0 ≥ 1e-12` and
    `2 * mdot * Va * Ia ≥ 1e-12`, the guarded surrogate outputs satisfy the exact
    unclamped analytical conservation law identically (zero clamp distortion). -/
theorem guarded_surrogate_exact_identity_above_floor
    (T mdot Va Ia g0 : Rat)
    (h_isp_floor : (1 / 10^12 : Rat) ≤ mdot * g0)
    (h_eta_floor : (1 / 10^12 : Rat) ≤ 2 * mdot * Va * Ia)
    (hVa : Va ≠ 0) (hIa : Ia ≠ 0) (hg0 : g0 ≠ 0) :
    guardedEtaPct T mdot Va Ia =
      100 * ((g0 * guardedIsp T mdot g0 * T) / (2 * Va * Ia)) := by
  unfold guardedEtaPct guardedIsp
  have h12 : (0 : Rat) < 1 / 10^12 := by grind
  have hmax1 : max (mdot * g0) (1 / 10^12) = mdot * g0 := by grind
  have hmax2 : max (2 * mdot * Va * Ia) (1 / 10^12) = 2 * mdot * Va * Ia := by grind
  rw [hmax1, hmax2]
  have hmdot_ne : mdot ≠ 0 := by grind
  grind

/-- Theorem 4c: Formal discovery of the clamp-floor asymmetry in `_derive_analytical`:
    At the minimum clamped inputs (`mdot_sccm = 1e-4`, `Va = 1.0 V`, `Ia = 0.05 A`),
    the `Isp` denominator `mdot_min * G0` stays strictly ABOVE `1e-12`, whereas the
    `eta` denominator `2 * mdot_min * Va_min * Ia_min` dips BELOW `1e-12`! -/
theorem guarded_floor_asymmetry_at_min_inputs :
    let mdot_min := (1 / 10^4 : Rat) * SCCM_XE_TO_KG_S
    (1 / 10^12 : Rat) < mdot_min * G0_M_S2 ∧
    2 * mdot_min * 1 * (5 / 100 : Rat) < (1 / 10^12 : Rat) := by
  unfold SCCM_XE_TO_KG_S G0_M_S2
  grind

end GraPHICFormal.SurrogateLaws
