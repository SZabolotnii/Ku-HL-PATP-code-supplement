import Mathlib.Tactic
import PATP.Param

/-!
# HLPATP.RegularDomain — точна область root-`N` регулярності

Формалізує алгебраїчну частину теореми про регулярну область
(рукопис, розділ 5).

Root-`N` plug-in оцінювання похідного моменту `ν_{p-1}` потребує
`p > 1/2`. Ключовий факт: різниця `p_i(α) - 1/2`
факторизується **точно**, бо дискримінант відповідного квадратного
рівняння є повним квадратом:

* `piAlpha_sub_half_factor` — точна факторизація;
* `half_lt_piAlpha_iff` — `p_i(α) > 1/2 ↔ α > (i-2)/(2(i-1))` на `α ≥ 0`;
* `regularThreshold_lt_half` — поріг завжди строго менший за `1/2`, тому
  регулярна область ніколи не порожня;
* `regularThreshold_strictMono` — поріг строго зростає з `i`, тому
  зв'язною є остання щаблина драбини.

Рівень: **algebraic only**. Тут немає ані моментів, ані ймовірнісних мір.
-/

namespace HLPATP

/-- Поріг регулярності `t_i = (i-2)/(2(i-1))`. -/
noncomputable def regularThreshold (i : ℕ) : ℝ :=
  ((i : ℝ) - 2) / (2 * ((i : ℝ) - 1))

/-- **Точна факторизація.** Дискримінант `p_i(α) = 1/2` є повним квадратом,
тому корені раціональні: `(i-2)/(2(i-1))` та `-1/(2(i-1))`. -/
theorem piAlpha_sub_half_factor (i : ℕ) (hi : 2 ≤ i) (α : ℝ) :
    PATP.piAlpha i α - 1 / 2
      = (2 * ((i : ℝ) - 1) ^ 2 / (i : ℝ))
        * (α - regularThreshold i)
        * (α + 1 / (2 * ((i : ℝ) - 1))) := by
  have hi0 : (i : ℝ) ≠ 0 := by
    have : (0 : ℝ) < (i : ℝ) := by exact_mod_cast Nat.lt_of_lt_of_le (by norm_num) hi
    exact ne_of_gt this
  have hi1 : (i : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ (i : ℝ) := by exact_mod_cast hi
    nlinarith
  unfold PATP.piAlpha regularThreshold
  field_simp
  ring

/-- Другий корінь строго від'ємний, тому на `α ≥ 0` він не заважає. -/
theorem shifted_root_pos (i : ℕ) (hi : 2 ≤ i) {α : ℝ} (hα : 0 ≤ α) :
    0 < α + 1 / (2 * ((i : ℝ) - 1)) := by
  have h1 : (1 : ℝ) ≤ (i : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (i : ℝ) := by exact_mod_cast hi
    linarith
  have : (0 : ℝ) < 2 * ((i : ℝ) - 1) := by linarith
  have := div_pos (by norm_num : (0 : ℝ) < 1) this
  linarith

/-- Провідний коефіцієнт додатний. -/
theorem leading_pos (i : ℕ) (hi : 2 ≤ i) :
    0 < 2 * ((i : ℝ) - 1) ^ 2 / (i : ℝ) := by
  have hi2 : (2 : ℝ) ≤ (i : ℝ) := by exact_mod_cast hi
  have hpos : (0 : ℝ) < (i : ℝ) := by linarith
  have hne : ((i : ℝ) - 1) ≠ 0 := by nlinarith
  have : (0 : ℝ) < ((i : ℝ) - 1) ^ 2 := by positivity
  positivity

/-- **Точна характеризація регулярної області.**
Для `i ≥ 2` та `α ≥ 0`: `p_i(α) > 1/2 ↔ α > (i-2)/(2(i-1))`. -/
theorem half_lt_piAlpha_iff (i : ℕ) (hi : 2 ≤ i) {α : ℝ} (hα : 0 ≤ α) :
    1 / 2 < PATP.piAlpha i α ↔ regularThreshold i < α := by
  have hfac := piAlpha_sub_half_factor i hi α
  have hlead := leading_pos i hi
  have hshift := shifted_root_pos i hi hα
  constructor
  · intro h
    by_contra hcon
    push_neg at hcon
    have hle : α - regularThreshold i ≤ 0 := by linarith
    have hAx : (2 * ((i : ℝ) - 1) ^ 2 / (i : ℝ)) * (α - regularThreshold i) ≤ 0 := by
      nlinarith [hlead, hle]
    have hprod : PATP.piAlpha i α - 1 / 2 ≤ 0 := by
      rw [hfac]; nlinarith [hAx, hshift]
    linarith
  · intro h
    have hgap : 0 < α - regularThreshold i := by linarith
    have hprod : 0 < PATP.piAlpha i α - 1 / 2 := by
      rw [hfac]; exact mul_pos (mul_pos hlead hgap) hshift
    linarith

/-- Поріг завжди строго менший за `1/2`: регулярна область містить `(1/2, 1]`
для будь-якого порядку драбини, тому вона ніколи не порожня. -/
theorem regularThreshold_lt_half (i : ℕ) (hi : 2 ≤ i) :
    regularThreshold i < 1 / 2 := by
  have hi2 : (2 : ℝ) ≤ (i : ℝ) := by exact_mod_cast hi
  have hpos : (0 : ℝ) < 2 * ((i : ℝ) - 1) := by linarith
  rw [regularThreshold, div_lt_iff₀ hpos]
  linarith

/-- Поріг строго зростає з `i`, тому в'яжучою є остання щаблина `i = S`. -/
theorem regularThreshold_strictMono (i j : ℕ) (hi : 2 ≤ i) (hij : i < j) :
    regularThreshold i < regularThreshold j := by
  have hi2 : (2 : ℝ) ≤ (i : ℝ) := by exact_mod_cast hi
  have hij' : (i : ℝ) < (j : ℝ) := by exact_mod_cast hij
  have hposi : (0 : ℝ) < 2 * ((i : ℝ) - 1) := by linarith
  have hposj : (0 : ℝ) < 2 * ((j : ℝ) - 1) := by linarith
  rw [regularThreshold, regularThreshold, div_lt_div_iff₀ hposi hposj]
  nlinarith

/-- `S = 2`: поріг нульовий, тобто регулярна область — уся `(0, 1]`. -/
example : regularThreshold 2 = 0 := by
  unfold regularThreshold; norm_num

/-- `S = 3`: поріг `1/4`, як і стверджує рукопис. -/
example : regularThreshold 3 = 1 / 4 := by
  unfold regularThreshold; norm_num

/-- `S = 4`: поріг `1/3`; зокрема заморожений конфігураційний floor `0.15`
для `S ≥ 4` **недопустимий**. -/
example : regularThreshold 4 = 1 / 3 := by
  unfold regularThreshold; norm_num

end HLPATP
