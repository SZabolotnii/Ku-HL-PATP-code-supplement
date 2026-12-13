import PATP.Param
import PATP.Basis
import PATP.ExponentSeparation
import PATP.Degeneracy
import PATP.Entropy
import PATP.G2Algebra

/-!
# PATP — Parametrically-Adaptive Transition Polynomial

Точка входу для Lean-формалізації PATP-апарату. Усі імпорти —
load-bearing для статті `paper_cstat` (Springer Computational Statistics);
перелік відповідає таблиці `tab:lean-structural` в
`paper_cstat/sections/appx_technical_notes.tex`.

* `PATP.Param` — функція показників `p_i(α)` та теореми про три
  граничні випадки $\alpha \in \{0, 1/2, 1\}$ (закриває §3.2-§3.3 paper).
* `PATP.Basis` — знакозбережна сім'я $\varphi_i(\xi; \alpha)$
  (midpoint, oddness леми).
* `PATP.ExponentSeparation` — алгебраїчна факторизація `p_i(α)-p_j(α)`.
* `PATP.Degeneracy` — попарний колапс Form-B базису при `α=1/2`.
* `PATP.Entropy` — алгебра ентропійного коефіцієнта `k`.
* `PATP.G2Algebra` — алгебраїчний крок формули $g_2(\alpha)$ (§4.2,
  лема `g2Formula_eq_from_bFb`).

Паралельний research-track (Mellin-transform reduction, T2/T3/T4 з
`Derivation-A1-Mellin-PATP.md`) ведеться в окремому проєкті і не
завантажується тут, щоб скоуп цього репо співпадав з тим, що цитує
paper_cstat.
-/
