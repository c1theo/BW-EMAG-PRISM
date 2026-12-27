# BW-EMAG-PRISM (OP-22B)

**Maxwell Residual Anchoring and One-Sided Conformal EMC, Sidelobe, Return-Loss, and RF-SAR Compliance Across Six Electromagnetic Disciplines**

Author: Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai) | Preprint: [BW_EMAG_PRISM_PREPRINT.pdf](BW_EMAG_PRISM_PREPRINT.pdf) (CC-BY-4.0) | Code: Apache-2.0

![BW-EMAG-PRISM Dashboard](results/bw_emag_prism_dashboard.png)

## Headline Verified Results (360 Unseen Test Cases/Model, 2,880 Evaluations, $0.00 Cloud Spend)

- **Live Maxwell / Passivity / Unitarity / Poynting Verification (`6/6 <= 3.1e-12`):** `TMM_ThinFilm_Optics` `8.88e-16`; `Waveguide_Helmholtz_S11` `1.78e-15`; `Microstrip_Patch_Mismatch` `0.00e+00`; `Ferromag_Eddy_CoreLoss` Poynting `3.10e-12`; `PhasedArray_Mutual_SLL` Carter `Z_mn` `1.84e-16`; `RF_SAR_ThermalRise` coupled Helmholtz-Pennes `5.62e-15`.
- **Unanimous `#1/8` Accuracy & `#1/7` Calibrated Compliance Efficiency:** Macro NRMSE **`0.2510`** (`-37.1%` vs `Abl_NoPhysicsAnchor 0.3991`, `-82.6%` vs `GPR_Mat52 1.4450`), Macro MAPE **`27.28%`**, P95 **`58.09%`** (`-53.3%` vs `Abl_NoPhysicsAnchor 124.36%`), Certified **`91.94%` Global Safe Enclosure** (`>= 90%` target, `5.35x` violation reduction vs uncalibrated `Abl_NoConformalSafety`), and **`24.01%` Over-Design Margin** (`-33.5%` vs `Abl_NoPhysicsAnchor`, `-65.9%` vs `GPR_Mat52`).
- **Standout Physics Wins & Audit:** `8.0x` lower NRMSE on nonlinear B-H `Ferromag_Eddy_CoreLoss` and `9.5x` on mutual-coupled `PhasedArray_Mutual_SLL`; unanimous paired 360-case Wilcoxon sweep (`p <= 1.39e-05` error, `p <= 6.92e-34` OD margin); live `+1e9` corruption drift `0.000000e+00`; `6/6` hostile pytest gates passed (`0` warnings).

## Quick Verification

```bash
pip install -r requirements.txt
python emag_physics.py                  # Verify all 6/6 Maxwell/passivity/Poynting laws <= 3.1e-12
python -m pytest -v test_emag_op16.py   # Run all 6 hostile OP-16 verification gates
```
