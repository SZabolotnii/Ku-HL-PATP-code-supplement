import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import PATP.Param

/-!
# HLPATP.Basis

Deterministic half-line basis underlying HL-PATP. Centering constants are
omitted here because the structural support and midpoint identities are
pointwise statements.
-/

namespace HLPATP

/-- Positive part `max ξ 0`. -/
def positivePart (ξ : ℝ) : ℝ := max ξ 0

/-- Magnitude of the negative part `max (-ξ) 0`. -/
def negativePart (ξ : ℝ) : ℝ := max (-ξ) 0

/-- Raw right-half PATP rung. -/
noncomputable def plusBasis (i : ℕ) (α ξ : ℝ) : ℝ :=
  positivePart ξ ^ PATP.piAlpha i α

/-- Raw left-half PATP rung with the Form-B sign convention. -/
noncomputable def minusBasis (i : ℕ) (α ξ : ℝ) : ℝ :=
  -(negativePart ξ ^ PATP.piAlpha i α)

/-- Every real is its positive part minus its negative magnitude. -/
theorem positivePart_sub_negativePart (ξ : ℝ) :
    positivePart ξ - negativePart ξ = ξ := by
  rcases le_total 0 ξ with h | h
  · rw [positivePart, negativePart, max_eq_left h,
        max_eq_right (neg_nonpos.mpr h)]
    ring
  · rw [positivePart, negativePart, max_eq_right h,
        max_eq_left (neg_nonneg.mpr h)]
    ring

/-- At the midpoint every right-half rung collapses to the positive part. -/
theorem plusBasis_at_half (i : ℕ) (hi : i ≠ 0) (ξ : ℝ) :
    plusBasis i (1 / 2) ξ = positivePart ξ := by
  unfold plusBasis
  rw [PATP.piAlpha_at_half i hi, Real.rpow_one]

/-- At the midpoint every left-half rung collapses to minus the negative part. -/
theorem minusBasis_at_half (i : ℕ) (hi : i ≠ 0) (ξ : ℝ) :
    minusBasis i (1 / 2) ξ = -negativePart ξ := by
  unfold minusBasis
  rw [PATP.piAlpha_at_half i hi, Real.rpow_one]

/-- The two midpoint half-line directions reconstruct the linear anchor. -/
theorem midpoint_sum_eq_linear (i j : ℕ) (hi : i ≠ 0) (hj : j ≠ 0) (ξ : ℝ) :
    plusBasis i (1 / 2) ξ + minusBasis j (1 / 2) ξ = ξ := by
  rw [plusBasis_at_half i hi ξ, minusBasis_at_half j hj ξ]
  exact positivePart_sub_negativePart ξ

end HLPATP
