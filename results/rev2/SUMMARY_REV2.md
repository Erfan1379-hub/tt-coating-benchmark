## 1. Admissibility audit (rules i-v)
- EB enumeration_best+top10: 11 designs, 0 violating
- EB enumeration_64start: 25 designs, 0 violating
- EB needle_per_pair: 10 designs, 4 violating (['N'])
- EB tt_cross_nominal: 20 designs, 0 violating
- EB cvar_designs: 25 designs, 0 violating
- MS enumeration_best+top10: 11 designs, 0 violating
- MS enumeration_64start: 13 designs, 0 violating
- MS needle_per_pair: 6 designs, 2 violating (['N'])
- MS tt_cross_nominal: 20 designs, 0 violating
- MS cvar_designs: 30 designs, 0 violating

## 2. Accuracy of the sample-average CVaR_0.9 estimator (reference: 20000 draws; 200 repeats)
| Palette | design | CVaR ref (1e-3) | n | bias % | rel. SD % |
|---|---|---|---|---|---|
| EB | nominal | 5.39 | 32 | -3.9 | 10.1 |
| EB | nominal | 5.39 | 64 | -1.1 | 7.7 |
| EB | nominal | 5.39 | 128 | +0.1 | 6.0 |
| EB | nominal | 5.39 | 256 | -0.2 | 4.1 |
| EB | nominal | 5.39 | 512 | +0.2 | 2.8 |
| EB | NM | 5.07 | 32 | -3.0 | 7.7 |
| EB | NM | 5.07 | 64 | -0.5 | 6.1 |
| EB | NM | 5.07 | 128 | +0.3 | 4.8 |
| EB | NM | 5.07 | 256 | +0.1 | 3.3 |
| EB | NM | 5.07 | 512 | +0.5 | 2.2 |
- EB: over all 17 designs at n=32: bias -4.8..-1.9 %, rel. SD 4.1..10.1 % (median 5.7)
- EB n=32: P(estimate ranks NM below nominal)=0.84; P(best DA below NM)=0.57
- EB n=64: P(estimate ranks NM below nominal)=0.92; P(best DA below NM)=0.65
- EB n=128: P(estimate ranks NM below nominal)=0.98; P(best DA below NM)=0.64
- EB n=256: P(estimate ranks NM below nominal)=0.99; P(best DA below NM)=0.71
- EB n=512: P(estimate ranks NM below nominal)=1.00; P(best DA below NM)=0.80
- search-vs-test gap (median relative): TT 10%, DA 15%, CMA-ES 11%, NM-from-nominal 4%
| MS | nominal | 12.19 | 32 | -5.7 | 13.2 |
| MS | nominal | 12.19 | 64 | -2.4 | 10.1 |
| MS | nominal | 12.19 | 128 | -0.6 | 7.8 |
| MS | nominal | 12.19 | 256 | -0.5 | 5.2 |
| MS | nominal | 12.19 | 512 | -0.5 | 3.7 |
| MS | NM | 11.08 | 32 | -4.3 | 10.2 |
| MS | NM | 11.08 | 64 | -1.7 | 7.9 |
| MS | NM | 11.08 | 128 | -0.4 | 5.6 |
| MS | NM | 11.08 | 256 | -0.4 | 3.8 |
| MS | NM | 11.08 | 512 | -0.3 | 2.7 |
- MS: over all 20 designs at n=32: bias -5.7..-1.4 %, rel. SD 2.5..13.2 % (median 7.2)
- MS n=32: P(estimate ranks NM below nominal)=0.78; P(best DA below NM)=0.45
- MS n=64: P(estimate ranks NM below nominal)=0.84; P(best DA below NM)=0.51
- MS n=128: P(estimate ranks NM below nominal)=0.95; P(best DA below NM)=0.47
- MS n=256: P(estimate ranks NM below nominal)=1.00; P(best DA below NM)=0.43
- MS n=512: P(estimate ranks NM below nominal)=1.00; P(best DA below NM)=0.41
- search-vs-test gap (median relative): TT 14%, DA 15%, CMA-ES 4%, NM-from-nominal 21%

## 3. Nelder-Mead from different starts, start cost inside the 3.2e5-TMM budget
| Palette | start | n seeds | start cost (median TMM) | total (median TMM) | CVaR test median (1e-3) | IQR | min | max |
|---|---|---|---|---|---|---|---|---|
| EB | rand | 10 | 0 | 180096 | 10.32 | 9.12-15.37 | 6.41 | 21.07 |
| EB | lb1 | 10 | 706 | 124984 | 15.03 | 13.12-20.83 | 6.83 | 45.44 |
| EB | lb16 | 10 | 11550 | 113304 | 7.19 | 6.61-7.58 | 4.91 | 8.05 |
| EB | lb64 | 10 | 49984 | 121102 | 5.09 | 5.09-5.09 | 5.09 | 6.58 |
| EB | original nominal start (stored) | 1 | see text | - | 5.09 | - | - | - |
| MS | rand | 10 | 0 | 147904 | 36.89 | 30.58-40.58 | 26.30 | 92.02 |
| MS | lb1 | 10 | 944 | 94616 | 28.35 | 15.42-66.52 | 10.99 | 189.52 |
| MS | lb16 | 10 | 13361 | 125998 | 12.62 | 11.22-16.86 | 10.96 | 23.42 |
| MS | lb64 | 10 | 53903 | 192306 | 11.01 | 10.96-11.75 | 10.96 | 15.35 |
| MS | original nominal start (stored) | 1 | see text | - | 10.96 | - | - | - |

## 4. Warm-started CMA-ES and dual annealing (same nominal start as NM)
| Palette | method | n | CVaR test median (1e-3) | IQR | min | max | NM-from-nominal (1e-3) |
|---|---|---|---|---|---|---|---|
| EB | CMA-ES warm (sigma0=5nm) | 10 | 5.09 | 5.09-5.09 | 5.09 | 5.09 | 5.09 |
| EB | DA warm (x0=nominal) | 10 | 5.20 | 5.20-5.20 | 4.91 | 5.91 | 5.09 |
| MS | CMA-ES warm (sigma0=5nm) | 10 | 10.96 | 10.96-10.96 | 10.96 | 10.96 | 10.96 |
| MS | DA warm (x0=nominal) | 10 | 10.97 | 10.97-10.97 | 10.97 | 10.97 | 10.96 |

## 5. Main CVaR study with all available seeds (random-start methods; NM deterministic)
| Palette | method | n runs | median (1e-3) | 95% bootstrap CI of median | IQR | min | max | runs below nominal | runs below NM |
|---|---|---|---|---|---|---|---|---|---|
| EB | nominal (no robust search) | - | 5.39 | - | - | - | - | - | - |
| EB | Nelder-Mead from nominal | - | 5.09 | - | - | - | - | - | - |
| EB | DA | 20 | 5.95 | 4.92-6.27 | 4.91-6.31 | 4.89 | 7.00 | 9/20 | 8/20 |
| EB | CMA-ES | 20 | 9.65 | 8.37-10.45 | 7.94-10.68 | 6.72 | 14.59 | 0/20 | 0/20 |
| EB | TT | 20 | 8.38 | 7.47-9.27 | 7.37-9.37 | 5.54 | 11.51 | 0/20 | 0/20 |
| MS | nominal (no robust search) | - | 12.15 | - | - | - | - | - | - |
| MS | Nelder-Mead from nominal | - | 10.96 | - | - | - | - | - | - |
| MS | DA | 20 | 12.44 | 11.73-14.64 | 11.66-14.72 | 10.98 | 32.76 | 9/20 | 0/20 |
| MS | CMA-ES | 20 | 26.85 | 24.34-33.75 | 22.74-37.01 | 11.81 | 48.94 | 1/20 | 0/20 |
| MS | TT | 20 | 18.84 | 16.93-21.38 | 16.80-21.90 | 14.56 | 30.57 | 0/20 | 0/20 |
