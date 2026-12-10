# Scheduler comparison (30 held-out user drops, N=20 users, M=24 RBs)

Mean ± std across drops. SE = cell spectral efficiency (bit/s/Hz). p5 = 5th-percentile user throughput, the cell edge. Log utility = mean log user throughput (PF's objective).

| scheduler | cell SE | Jain | p5 user | log utility |
|---|---|---|---|---|
| round robin | 0.550 ± 0.184 | 0.422 ± 0.082 | 0.0032 ± 0.0010 | -4.237 ± 0.239 |
| max C/I | 3.023 ± 1.214 | 0.102 ± 0.034 | 0.0000 ± 0.0000 | -6.845 ± 0.543 |
| PF | 1.230 ± 0.301 | 0.522 ± 0.075 | 0.0101 ± 0.0033 | -3.252 ± 0.198 |
| learned (fair0.7) | 1.019 ± 0.196 | 0.705 ± 0.051 | 0.0102 ± 0.0039 | -3.280 ± 0.188 |
| learned (fair0.7_seed1) | 0.982 ± 0.192 | 0.725 ± 0.050 | 0.0117 ± 0.0039 | -3.276 ± 0.190 |
| learned (pf) | 1.282 ± 0.308 | 0.510 ± 0.075 | 0.0096 ± 0.0034 | -3.241 ± 0.199 |
| learned (pf_seed1) | 1.274 ± 0.303 | 0.521 ± 0.072 | 0.0094 ± 0.0034 | -3.241 ± 0.199 |

## PF exponent sweep (metric = rate / avg^beta)

| beta | cell SE | Jain | p5 user | log utility |
|---|---|---|---|---|
| 0 | 3.023 ± 1.214 | 0.102 ± 0.034 | 0.0000 ± 0.0000 | -6.845 ± 0.543 |
| 0.25 | 2.698 ± 1.059 | 0.173 ± 0.058 | 0.0005 ± 0.0006 | -4.348 ± 0.320 |
| 0.5 | 2.002 ± 0.669 | 0.285 ± 0.077 | 0.0036 ± 0.0019 | -3.478 ± 0.185 |
| 0.75 | 1.517 ± 0.424 | 0.410 ± 0.080 | 0.0073 ± 0.0028 | -3.279 ± 0.195 |
| 1 | 1.230 ± 0.301 | 0.522 ± 0.075 | 0.0101 ± 0.0033 | -3.252 ± 0.198 |
| 1.5 | 0.932 ± 0.190 | 0.683 ± 0.059 | 0.0136 ± 0.0036 | -3.316 ± 0.194 |
| 2 | 0.784 ± 0.145 | 0.780 ± 0.046 | 0.0154 ± 0.0037 | -3.397 ± 0.189 |
| 3 | 0.639 ± 0.115 | 0.876 ± 0.030 | 0.0171 ± 0.0039 | -3.529 ± 0.189 |
| 5 | 0.524 ± 0.101 | 0.943 ± 0.017 | 0.0179 ± 0.0041 | -3.687 ± 0.198 |

## Number of users (12 drops each)

Cell spectral efficiency (bit/s/Hz); Jain's index in brackets.

| scheduler | N=5 | N=10 | N=20 | N=40 | N=80 |
|---|---|---|---|---|---|
| round robin | 0.63 (0.58) | 0.54 (0.49) | 0.49 (0.43) | 0.54 (0.41) | 0.54 (0.39) |
| max C/I | 1.86 (0.34) | 2.15 (0.22) | 2.63 (0.11) | 3.71 (0.06) | 4.39 (0.03) |
| PF | 1.11 (0.61) | 1.13 (0.55) | 1.13 (0.52) | 1.29 (0.54) | 1.32 (0.55) |
| learned (fair0.7) | 0.86 (0.72) | 0.92 (0.70) | 0.94 (0.68) | 1.15 (0.72) | 1.26 (0.69) |
| learned (fair0.7_seed1) | 0.87 (0.72) | 0.91 (0.71) | 0.90 (0.71) | 1.08 (0.76) | 1.13 (0.76) |
| learned (pf) | 1.18 (0.59) | 1.19 (0.53) | 1.18 (0.51) | 1.34 (0.55) | 1.40 (0.57) |
| learned (pf_seed1) | 1.15 (0.60) | 1.18 (0.54) | 1.17 (0.51) | 1.33 (0.56) | 1.39 (0.58) |

Learned schedulers were trained at N=20; other N tests how far they transfer.

## Paired difference vs PF, same 30 drops (mean ± standard error)

| scheduler | cell SE | Jain | log utility |
|---|---|---|---|
| learned (fair0.7) | -0.211 ± 0.022 | +0.183 ± 0.010 | -0.028 ± 0.002 |
| learned (fair0.7_seed1) | -0.248 ± 0.022 | +0.202 ± 0.009 | -0.024 ± 0.002 |
| learned (pf) | +0.052 ± 0.003 | -0.013 ± 0.001 | +0.011 ± 0.000 |
| learned (pf_seed1) | +0.044 ± 0.003 | -0.001 ± 0.002 | +0.012 ± 0.000 |

## Matched fairness: throughput at the same Jain index

For each learned scheduler, the PF-exponent curve (beta swept finely, same drops) is interpolated at the learned scheduler's Jain index. 'gain' = learned SE / curve SE - 1. 30 drops at N=20, 12 otherwise.

| scheduler | N | Jain | learned SE | PF-exponent SE at same Jain | gain |
|---|---|---|---|---|---|
| learned (fair0.7) | 5 | 0.72 | 0.86 | 0.83 | +3.8% |
| learned (fair0.7) | 10 | 0.70 | 0.92 | 0.84 | +9.4% |
| learned (fair0.7) | 20 | 0.71 | 1.02 | 0.90 | +13.6% |
| learned (fair0.7) | 40 | 0.72 | 1.15 | 0.99 | +15.9% |
| learned (fair0.7) | 80 | 0.69 | 1.26 | 1.06 | +19.6% |
| learned (fair0.7_seed1) | 5 | 0.72 | 0.87 | 0.83 | +4.3% |
| learned (fair0.7_seed1) | 10 | 0.71 | 0.91 | 0.83 | +8.8% |
| learned (fair0.7_seed1) | 20 | 0.72 | 0.98 | 0.87 | +13.3% |
| learned (fair0.7_seed1) | 40 | 0.76 | 1.08 | 0.93 | +16.1% |
| learned (fair0.7_seed1) | 80 | 0.76 | 1.13 | 0.94 | +21.1% |
| learned (pf) | 5 | 0.59 | 1.18 | 1.19 | -0.8% |
| learned (pf) | 10 | 0.53 | 1.19 | 1.19 | +0.1% |
| learned (pf) | 20 | 0.51 | 1.28 | 1.26 | +1.6% |
| learned (pf) | 40 | 0.55 | 1.34 | 1.28 | +4.7% |
| learned (pf) | 80 | 0.57 | 1.40 | 1.28 | +9.0% |
| learned (pf_seed1) | 5 | 0.60 | 1.15 | 1.14 | +0.3% |
| learned (pf_seed1) | 10 | 0.54 | 1.18 | 1.16 | +1.4% |
| learned (pf_seed1) | 20 | 0.52 | 1.27 | 1.23 | +3.3% |
| learned (pf_seed1) | 40 | 0.56 | 1.33 | 1.26 | +5.7% |
| learned (pf_seed1) | 80 | 0.58 | 1.39 | 1.27 | +9.9% |
