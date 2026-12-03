
## Palette EB

| Method | TMM evaluations | R_mean % (median over seeds) | best R_mean % | best design |
|---|---|---|---|---|
| Exhaustive enumeration + 16-start L-BFGS | 1,709,426 | - | 0.221 | MgF2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB |
| Top-3 pairs, 64-start L-BFGS | 1,071,971 | - | 0.224 | MgF2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB |
| Needle, all pairs | 255,794 | - | 0.272 | MgF2-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB |
| TT + material-set automaton (20 seeds) | 40,000/seed | 0.815 (IQR 0.782-1.694) | 0.248 | MgF2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB |

CVaR_0.9 thickness design, sequence MgF2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB/HfO2-EB/Al2O3-EB, budget 320,000 TMM, 5 seeds; out-of-sample (2000 draws):

| Method | CVaR test median | CVaR test best | R_mean p90 % (median) | yield R<0.5% (median) |
|---|---|---|---|---|
| Nominal optimum (no robust search) | 0.00539 | - | 0.333 | 0.998 |
| TT | 0.00876 | 0.00609 | 0.554 | 0.750 |
| DA | 0.00655 | 0.00490 | 0.448 | 0.969 |
| CMA-ES | 0.00682 | 0.00672 | 0.531 | 0.814 |
| NM-from-nominal | 0.00509 | 0.00509 | 0.356 | 0.998 |

## Palette MS

| Method | TMM evaluations | R_mean % (median over seeds) | best R_mean % | best design |
|---|---|---|---|---|
| Exhaustive enumeration + 16-start L-BFGS | 507,903 | - | 0.512 | SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS |
| Top-3 pairs, 64-start L-BFGS | 570,892 | - | 0.541 | SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS |
| Needle, all pairs | 157,896 | - | 0.512 | SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS |
| TT + material-set automaton (20 seeds) | 40,000/seed | 1.098 (IQR 0.861-2.066) | 0.386 | SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS |

CVaR_0.9 thickness design, sequence SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS/SiO2-MS/Ta2O5-MS, budget 320,000 TMM, 6 seeds; out-of-sample (2000 draws):

| Method | CVaR test median | CVaR test best | R_mean p90 % (median) | yield R<0.5% (median) |
|---|---|---|---|---|
| Nominal optimum (no robust search) | 0.01215 | - | 0.694 | 0.435 |
| TT | 0.01867 | 0.01456 | 1.293 | 0.000 |
| DA | 0.01163 | 0.01098 | 0.837 | 0.000 |
| CMA-ES | 0.03849 | 0.01181 | 2.915 | 0.000 |
| NM-from-nominal | 0.01096 | 0.01096 | 0.741 | 0.148 |

## Constraint handling (EB, 20 seeds, no-repeat + 450 nm total)

| Arm | feasible fraction | median merit |
|---|---|---|
| tensor | 1.00 | 0.00692 |
| penalty mu=0.1 | 0.90 | 0.00717 |
| penalty mu=1 | 0.95 | 0.00911 |
| penalty mu=10 | 0.95 | 0.01248 |
| unconstrained | 0.20 | 0.00807 |
## Merit-tensor effective rank, measured film data (4 layers, 2 bits, eps=1e-2)

| Palette | max effective rank | max for permuted control | max possible |
|---|---|---|---|
| EB | 19 | 524 | 576 |
| MS | 17 | 230 | 256 |