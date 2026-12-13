import Mathlib.Tactic
import HLPATP.Basis

/-!
# HLPATP.Reflection

Reflection swaps the two half-line dictionaries and therefore provides the
algebraic basis for mirror-pair invariance after the controls are exchanged.
-/

namespace HLPATP

theorem positivePart_neg (ξ : ℝ) : positivePart (-ξ) = negativePart ξ := by
  unfold positivePart negativePart
  ring_nf

theorem negativePart_neg (ξ : ℝ) : negativePart (-ξ) = positivePart ξ := by
  unfold positivePart negativePart
  ring_nf

theorem plusBasis_neg (i : ℕ) (α ξ : ℝ) :
    plusBasis i α (-ξ) = -(minusBasis i α ξ) := by
  unfold plusBasis minusBasis
  rw [positivePart_neg]
  ring

theorem minusBasis_neg (i : ℕ) (α ξ : ℝ) :
    minusBasis i α (-ξ) = -(plusBasis i α ξ) := by
  unfold plusBasis minusBasis
  rw [negativePart_neg]

end HLPATP
