import Mathlib.Tactic
import HLPATP.Basis

/-!
# HLPATP.Degeneracy

The exact double midpoint has only two distinct half-line directions for every
ladder order. This corrects the historical `2S-2` statement, which happened to
agree with the truth only when `S=2`.
-/

namespace HLPATP

/-- Any two right-half rungs coincide pointwise at the midpoint. -/
theorem plusBasis_pair_eq_at_half
    (i j : ℕ) (hi : i ≠ 0) (hj : j ≠ 0) (ξ : ℝ) :
    plusBasis i (1 / 2) ξ = plusBasis j (1 / 2) ξ := by
  rw [plusBasis_at_half i hi ξ, plusBasis_at_half j hj ξ]

/-- Any two left-half rungs coincide pointwise at the midpoint. -/
theorem minusBasis_pair_eq_at_half
    (i j : ℕ) (hi : i ≠ 0) (hj : j ≠ 0) (ξ : ℝ) :
    minusBasis i (1 / 2) ξ = minusBasis j (1 / 2) ξ := by
  rw [minusBasis_at_half i hi ξ, minusBasis_at_half j hj ξ]

/-- The midpoint linear anchor is pointwise redundant. -/
theorem midpoint_anchor_redundant
    (i j : ℕ) (hi : i ≠ 0) (hj : j ≠ 0) (ξ : ℝ) :
    ξ - plusBasis i (1 / 2) ξ - minusBasis j (1 / 2) ξ = 0 := by
  have h := midpoint_sum_eq_linear i j hi hj ξ
  linarith

end HLPATP
