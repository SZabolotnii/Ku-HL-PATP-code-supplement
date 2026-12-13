import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import HLPATP.Basis

/-!
# HLPATP.Nesting — точна вкладеність Form-B PATP у HL-PATP

Формалізує поточкову частину теореми T1 рукопису: на діагоналі `α₊ = α₋ = α` сума
двох півосьових щаблин дорівнює знакозбережній Form-B функції

`φ_i⁺(ξ) + φ_i⁻(ξ) = sign(ξ) |ξ|^{p_i(α)}`  (без центрувальних констант).

Саме ця тотожність робить centred Form-B PATP-простір статті
arXiv:2605.14610 **точним підпростором** простору HL-PATP.

Гіпотеза `0 < p` суттєва: при `p = 0` обидві частини розходяться в нулі,
бо `0 ^ (0 : ℝ) = 1` у Mathlib. Це не технічна дрібниця, а межа
застосовності — вона відповідає вимозі `p_i(α) > 1/2 > 0` регулярної
області (`HLPATP.RegularDomain`).

Рівень: **algebraic only**. Твердження про span і про інформаційну
нерівність `κ_HL-PATP ≥ κ_PATP` живуть у population-шарі й тут не
формалізовані.
-/

namespace HLPATP

/-- Знакозбережна Form-B функція `sign(ξ)|ξ|^p`, записана через півосі. -/
noncomputable def signedBasis (p ξ : ℝ) : ℝ :=
  positivePart ξ ^ p - negativePart ξ ^ p

/-- На додатній півосі від'ємна частина зникає. -/
theorem negativePart_eq_zero_of_nonneg {ξ : ℝ} (h : 0 ≤ ξ) : negativePart ξ = 0 := by
  rw [negativePart, max_eq_right (neg_nonpos.mpr h)]

/-- На від'ємній півосі додатна частина зникає. -/
theorem positivePart_eq_zero_of_nonpos {ξ : ℝ} (h : ξ ≤ 0) : positivePart ξ = 0 := by
  rw [positivePart, max_eq_right h]

/-- **T1 (поточкова форма).** Сума правої та лівої щаблини HL-PATP
на діагоналі дорівнює знакозбережній Form-B функції того самого показника. -/
theorem plusBasis_add_minusBasis (i : ℕ) (α ξ : ℝ) :
    plusBasis i α ξ + minusBasis i α ξ = signedBasis (PATP.piAlpha i α) ξ := by
  unfold plusBasis minusBasis signedBasis
  ring

/-- На додатній півосі знакозбережна функція дорівнює `|ξ|^p`. -/
theorem signedBasis_of_nonneg {p : ℝ} (hp : 0 < p) {ξ : ℝ} (h : 0 ≤ ξ) :
    signedBasis p ξ = |ξ| ^ p := by
  unfold signedBasis
  rw [negativePart_eq_zero_of_nonneg h, positivePart, max_eq_left h,
    Real.zero_rpow (ne_of_gt hp), abs_of_nonneg h]
  ring

/-- На від'ємній півосі знакозбережна функція дорівнює `-|ξ|^p`. -/
theorem signedBasis_of_nonpos {p : ℝ} (hp : 0 < p) {ξ : ℝ} (h : ξ ≤ 0) :
    signedBasis p ξ = -(|ξ| ^ p) := by
  unfold signedBasis
  rw [positivePart_eq_zero_of_nonpos h, negativePart, max_eq_left (neg_nonneg.mpr h),
    Real.zero_rpow (ne_of_gt hp), abs_of_nonpos h]
  ring

/-- Знакозбережність: функція непарна відносно заміни `ξ ↦ -ξ`. -/
theorem signedBasis_neg (p ξ : ℝ) : signedBasis p (-ξ) = -signedBasis p ξ := by
  unfold signedBasis positivePart negativePart
  rw [neg_neg]
  ring

/-- **T1, зібрана форма.** Для строго додатного показника діагональна сума
щаблин HL-PATP збігається з Form-B базисом статті-попередниці:
`|ξ|^p` праворуч і `-|ξ|^p` ліворуч. -/
theorem nesting_identity (i : ℕ) (α ξ : ℝ) (hp : 0 < PATP.piAlpha i α) :
    plusBasis i α ξ + minusBasis i α ξ
      = if 0 ≤ ξ then |ξ| ^ PATP.piAlpha i α else -(|ξ| ^ PATP.piAlpha i α) := by
  rw [plusBasis_add_minusBasis]
  by_cases h : 0 ≤ ξ
  · rw [if_pos h, signedBasis_of_nonneg hp h]
  · rw [if_neg h, signedBasis_of_nonpos hp (le_of_not_ge h)]

/-- У точці подвійного midpoint вкладеність вироджується в лінійний якір:
сума щаблин дорівнює самому `ξ`. Це поточкова частина T5. -/
theorem nesting_at_half (i : ℕ) (hi : i ≠ 0) (ξ : ℝ) :
    plusBasis i (1 / 2) ξ + minusBasis i (1 / 2) ξ = ξ :=
  midpoint_sum_eq_linear i i hi hi ξ

end HLPATP
