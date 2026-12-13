import Mathlib.Tactic

/-!
# HLPATP.BlockStructure

Algebraic core of the cross-half covariance identity. If the uncentred
right/left product vanishes because the supports are disjoint, centering turns
the cross entry into the product of the two one-sided means.
-/

namespace HLPATP

theorem centeredCross_of_disjoint
    (mPlus mMinus rawCross : ℝ) (hDisjoint : rawCross = 0) :
    rawCross - mPlus * (-mMinus) = mPlus * mMinus := by
  rw [hDisjoint]
  ring

/-- Every `2 × 2` minor of an abstract outer-product block vanishes. -/
theorem outerProduct_minor_zero
    (a₁ a₂ b₁ b₂ : ℝ) :
    (a₁ * b₁) * (a₂ * b₂) - (a₁ * b₂) * (a₂ * b₁) = 0 := by
  ring

end HLPATP
