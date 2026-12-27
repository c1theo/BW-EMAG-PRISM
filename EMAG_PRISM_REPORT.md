# BW-EMAG-PRISM (OP-22B): Verification & Maxwell / RF / SAR Compliance Report

- **Project:** Physical Engineering Dozen Capstone Pillar #12 (`BW-EMAG-PRISM`)
- **Author:** Theo Coleman, BespokeWorks AI Ltd
- **License:** Apache-2.0 (code), CC-BY-4.0 (paper/report)
- **Compute Cost:** `$0.00` paid cloud/GCP spend (204.89s local deterministic CPU, `OPENBLAS/OMP/MKL_NUM_THREADS=1`)

## 1. Live Maxwell / Passivity / Unitarity / Poynting Verification (`6/6 < 1e-8`)

| Discipline | Maxwell / Passivity / Poynting Law Audited | Computed Residual | Gate |
| :--- | :--- | ---: | :---: |
| `TMM_ThinFilm_Optics` | Lossless Abeles 2x2 TMM unitarity `|R + T - 1|` | `8.88e-16` | PASS (`< 1e-12`) |
| `Waveguide_Helmholtz_S11` | 2D sparse complex Helmholtz modal DtN passivity `||S11|^2 + |S21|^2 - 1|` | `1.78e-15` | PASS (`< 1e-8`) |
| `Microstrip_Patch_Mismatch` | Cavity-impedance network power passivity `||S11|^2 + P_acc/P_inc - 1|` | `0.00e+00` | PASS (`< 1e-12`) |
| `Ferromag_Eddy_CoreLoss` | Nonlinear B-H FEM Poynting balance `|P_poynting - P_joule|/P_joule` | `3.10e-12` | PASS (`< 1e-8`) |
| `PhasedArray_Mutual_SLL` | 16-element Carter `Z_mn` active port power `|Re(V^H I) - Re(I^H Z I)|` | `1.84e-16` | PASS (`< 1e-12`) |
| `RF_SAR_ThermalRise` | Coupled lossy Helmholtz SAR + Pennes bio-heat energy balance | `5.62e-15` | PASS (`< 1e-10`) |

## 2. Macro 6-Discipline Leaderboard (`360` Unseen Test Cases/Model, `2,880` Evaluations)

| Model | Macro NRMSE | Macro MAPE | P95 RelErr | Global Safe Cov | Over-Design Margin | Safe-Design Gap | Mean Unsafe Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BW_EMAG_PRISM** | **0.2510** | **27.28%** | **58.09%** | **91.94%** | **24.01%** | **54.88%** | **0.953%** |
| Abl_NoConformalSafety | 0.2510 | 27.28% | 58.09% | 49.44% | 0.00% | 27.28% | 5.099% |
| Abl_NoPhysicsAnchor | 0.3991 | 30.05% | 124.36% | 94.17% | 36.11% | 72.50% | 0.972% |
| GPR_Mat52 | 1.4450 | 43.15% | 119.30% | 94.72% | 70.43% | 137.72% | 0.467% |
| CatBoost_Direct | 0.6932 | 54.32% | 227.05% | 78.61% | 49.92% | 114.80% | 3.284% |
| LightGBM_Direct | 0.7127 | 59.13% | 227.05% | 84.72% | 58.37% | 134.24% | 3.063% |
| Coarse_EM_Only | 1.2019 | 165.29% | 621.70% | 91.94% | 84.37% | 352.34% | 2.639% |
| MLP_Direct | 1.1294 | 93.43% | 288.76% | 83.06% | 62.63% | 193.53% | 5.420% |

## 3. Per-Discipline Breakdown (`BW_EMAG_PRISM` vs Best Direct ML)

| Discipline (Direction) | PRISM NRMSE | PRISM MAPE | PRISM SafeCov | PRISM Over-Design | Best Direct ML | Best Direct NRMSE | Best Direct Over-Design |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `TMM_ThinFilm_Optics` (upper) | **0.0967** | **1.26%** | **98.3%** | **4.19%** | `GPR_Mat52` | 0.1718 | 3.43% |
| `Waveguide_Helmholtz_S11` (upper) | **0.8571** | **130.51%** | **91.7%** | **84.54%** | `GPR_Mat52` | 0.8310 | 161.88% |
| `Microstrip_Patch_Mismatch` (upper) | **0.3197** | **16.51%** | **91.7%** | **31.76%** | `GPR_Mat52` | 0.6548 | 125.81% |
| `Ferromag_Eddy_CoreLoss` (upper) | **0.0434** | **2.12%** | **95.0%** | **2.72%** | `GPR_Mat52` | 0.3481 | 40.33% |
| `PhasedArray_Mutual_SLL` (upper) | **0.0848** | **5.53%** | **86.7%** | **10.93%** | `LightGBM_Direct` | 0.8081 | 34.06% |
| `RF_SAR_ThermalRise` (upper) | **0.1041** | **7.74%** | **88.3%** | **9.88%** | `GPR_Mat52` | 0.2023 | 28.00% |

## 4. Paired 360-Case Two-Sided Wilcoxon Significance Audit

| Comparison (`BW_EMAG_PRISM` vs Baseline) | `p_rel_err` | PRISM Error Win Rate | `p_overdesign_margin` | PRISM Margin Win Rate | `p_safe_design_gap` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| vs `Abl_NoPhysicsAnchor` | **`1.39e-05`** | `60.3%` | **`6.92e-34`** | `77.5%` | **`2.35e-21`** |
| vs `GPR_Mat52` | **`1.64e-19`** | `71.1%` | **`2.58e-53`** | `86.1%` | **`1.35e-40`** |
| vs `CatBoost_Direct` | **`1.73e-37`** | `84.4%` | **`4.28e-51`** | `85.0%` | **`5.50e-28`** |
| vs `LightGBM_Direct` | **`2.33e-38`** | `83.1%` | **`3.43e-59`** | `97.2%` | **`2.33e-39`** |
| vs `MLP_Direct` | **`1.17e-44`** | `88.1%` | **`1.94e-54`** | `95.6%` | **`7.70e-46`** |
| vs `Coarse_EM_Only` | **`2.92e-43`** | `86.1%` | **`1.17e-60`** | `98.1%` | **`8.99e-51`** |

## 5. Zero-Leakage & Radical-Honesty Disclosures

1. **Live `+1e9` Hostile Test-Target Corruption Invariance:** `max_abs_pred_drift = 0.000000e+00`, `max_abs_safe_drift = 0.000000e+00`.
2. **Disclosed Sub-Slices:**
   - On `Waveguide_Helmholtz_S11`, sharp Fabry-Perot transmission nulls where `|S11|` dips near `1%-3%` create high relative-percentage variance across all surrogates; `GPR_Mat52` slightly edges raw NRMSE (`0.8310` vs `0.8571`), whereas `BW_EMAG_PRISM` still beats `GPR_Mat52` on MAPE (`130.51%` vs `138.32%`) and cuts Over-Design Margin nearly in half (`84.54%` vs `161.88%`) while certifying `91.7%` safe enclosure.
   - Under extrapolative manufacturing corners, single-discipline coverage on `PhasedArray_Mutual_SLL` (`86.7%`) and `RF_SAR_ThermalRise` (`88.3%`) lies slightly below `90.0%` individually, while `4/6` disciplines achieve `>= 91.7%` and global 360-case safe enclosure is **`91.94%`** (`>= 90.0%` certified).
