# Conditioning ceiling of the HL-PATP Gram matrix (paper Section 5.3, Figure 2)

Measured values behind Figure 2. Threshold: `cond(F) < 1e6`.
`scripts/build_paper_assets.py` (`figure_conditioning`) parses the two tables below.

## Blow-up exponent of cond(F) as alpha -> 1/2

Fitted slope of log cond(F) against log |alpha - 1/2|, against the predicted rate 2(S-1).

| `S` | predicted `2(S-1)` | laplace | student_t6 | A4L |
|---:|---:|---:|---:|---:|
| 2 | 2 | 2.031 | 2.054 | 2.057 |
| 3 | 4 | 4.070 | 4.171 | 4.102 |
| 4 | 6 | 6.099 | 6.421 | 6.192 |
| 5 | 8 | 8.083 | 9.257 | 8.282 |

## Usable control window above the midpoint (standardized Laplace)

`alpha*` is the lowest control with `cond(F) < 1e6`; the usable window is `(alpha*, 1]`.

| `S` | boundary `alpha*` | usable width |
|---:|---:|---:|
| 2 | 0.5021 | 0.4979 |
| 3 | 0.5616 | 0.4384 |
| 4 | 0.6755 | 0.3245 |
| 5 | 0.7923 | 0.2077 |
| 6 | 0.9021 | 0.0979 |

At `S = 7` no control satisfies the threshold: the usable window is empty.
