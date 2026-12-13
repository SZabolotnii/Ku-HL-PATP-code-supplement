import Mathlib.Tactic

/-!
# HLPATP.Information

Pure scalar algebra behind the Schur-complement information increment. Matrix
positive-definiteness and probabilistic moment assumptions remain explicit
manuscript hypotheses.
-/

namespace HLPATP

noncomputable def schurIncrement (residual denominator : ℝ) : ℝ :=
  residual ^ 2 / denominator

theorem schurIncrement_nonneg
    (residual denominator : ℝ) (hDenominator : 0 < denominator) :
    0 ≤ schurIncrement residual denominator := by
  unfold schurIncrement
  positivity

theorem information_monotone
    (base residual denominator : ℝ) (hDenominator : 0 < denominator) :
    base ≤ base + schurIncrement residual denominator := by
  have h := schurIncrement_nonneg residual denominator hDenominator
  linarith

theorem schurIncrement_eq_zero_iff
    (residual denominator : ℝ) (hDenominator : denominator ≠ 0) :
    schurIncrement residual denominator = 0 ↔ residual = 0 := by
  unfold schurIncrement
  constructor
  · intro h
    have hsq : residual ^ 2 = 0 := by
      apply (div_eq_zero_iff).mp h |>.resolve_right hDenominator
    exact sq_eq_zero_iff.mp hsq
  · intro h
    subst residual
    simp

end HLPATP
