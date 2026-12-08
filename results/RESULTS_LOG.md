# Results Log

## Setup
- Dataset: CS2CD Context_window_256, original windows only: 90,707 (18,423 cheater, 72,284 non-cheater); _aug files excluded
- Split: StratifiedGroupKFold, group key = file_id (477 groups), 5 folds, leakage assert in every fold
- Threshold and XGBoost early stopping chosen on inner match-grouped validation split
- Kill tick index = 223 (verified: attacker_kill = 1.0 at that tick)
- Features: 21 behavioural columns (positions and map flags removed); v1 = 54 features, v2 = 79 features
- Seeds: 42, 43, 44 (5 folds each = 15 folds)

## RQ1: classical models, 3 seeds x 5 folds, mean±std

| Model | Features | F1 | ROC-AUC | PR-AUC | FPR@R90 |
|---|---|---|---|---|---|
| XGBoost | v1 | 0.698±0.034 | 0.883±0.016 | 0.707±0.049 | 0.376±0.059 |
| XGBoost | v2 | 0.707±0.032 | 0.890±0.015 | 0.720±0.047 | 0.351±0.053 |
| RF | v1 | 0.692±0.030 | 0.881±0.014 | 0.705±0.043 | 0.393±0.052 |
| RF | v2 | 0.699±0.030 | 0.886±0.013 | 0.711±0.045 | 0.368±0.051 |
| SVM | v1 | 0.671±0.028 | 0.870±0.015 | 0.674±0.041 | 0.418±0.050 |
| SVM | v2 | 0.679±0.027 | 0.876±0.013 | 0.685±0.042 | 0.394±0.051 |
| Rule (best single aim feature) | v1/v2 | 0.337±0.010 | 0.559±0.012 | 0.265±0.021 | 0.907±0.035 |

Note: rule baseline recall is unstable (0.935±0.174), report its ROC-AUC, not F1.

## Paired comparison v2 vs v1 (15 folds)

| Model | Metric | Mean diff | v2 better in | p-value |
|---|---|---|---|---|
| XGBoost | ROC-AUC | +0.0070 | 14/15 | <0.001 |
| XGBoost | PR-AUC | +0.0129 | 13/15 | <0.001 |
| RF | ROC-AUC | +0.0049 | 15/15 | <0.001 |
| RF | PR-AUC | +0.0060 | 15/15 | <0.001 |
| SVM | ROC-AUC | +0.0059 | 15/15 | <0.001 |
| SVM | PR-AUC | +0.0102 | 15/15 | <0.001 |

Caveat: folds from 3 seeds share the same 90,707 windows, so pairs are not fully independent; p-values may be optimistic.

Decision: v2 is the final feature set (consistent small gains). No further tuning.

## RQ1 final (3 seeds x 5 folds, mean±std) -> results/tables/rq1_summary.csv

| Model | F1 | ROC-AUC | PR-AUC | FPR@R90 |
|---|---|---|---|---|
| XGBoost v2 | 0.707±0.032 | 0.890±0.015 | 0.720±0.047 | 0.351±0.053 |
| RF v2 | 0.699±0.030 | 0.886±0.013 | 0.711±0.045 | 0.368±0.051 |
| 1D-CNN | 0.697±0.031 | 0.885±0.014 | 0.710±0.045 | 0.370±0.048 |
| SVM v2 | 0.679±0.027 | 0.876±0.013 | 0.685±0.042 | 0.394±0.051 |
| Autoencoder | 0.337±0.003 | 0.533±0.030 | 0.275±0.016 | 0.906±0.033 |
| Rule | 0.337±0.010 | 0.559±0.012 | 0.265±0.021 | 0.907±0.035 |

CNN vs XGBoost (paired, n=15): ROC-AUC -0.0053 (cnn better in 1/15, Wilcoxon p=0.0009); PR-AUC -0.0106 (1/15, p=0.0034); F1 -0.0101 (1/15, p=0.0002); FPR@R90 +0.0188 (cnn better 2/15, p=0.0125).
Conclusion: XGBoost best, RF/CNN close; autoencoder and rule near chance. XGBoost vs RF not tested.
Note: fit_s of seed 43 autoencoder (11404 s) is invalid (laptop slept); do not use fit_s for latency.

## RQ2: humanisation sweep (seed 42, 5 folds, mean±std) -> results/tables/rq2_degradation_seed42_raw.csv

| Detector | alpha | Recall | ROC-AUC |
|---|---|---|---|
| CNN | 0.00 / 0.25 / 0.50 / 0.75 | 0.679 / 0.670 / 0.666 / 0.662 | 0.887 / 0.878 / 0.875 / 0.873 |
| XGBoost v2 | 0.00 / 0.25 / 0.50 / 0.75 | 0.687 / 0.664 / 0.656 / 0.642 | 0.890 / 0.880 / 0.878 / 0.872 |

FPR unchanged across alpha (non-cheater windows not perturbed). Recall measured at the threshold chosen on the inner validation split.
Perturbation: smoothing (5/9/13 ticks), delay (2/4/6 ticks), noise (alpha*0.5*std) on 4 aim columns, clipped to 0.5-99.5 percentile of train non-cheater windows; features recomputed.
Finding: mild degradation (AUC about -0.015 to -0.018; recall -1.7 pts CNN, -4.5 pts XGBoost). Trained models in results/models/ (not in git).

## RQ2: search-based adaptive cheater (seed 42, 5 folds, 40 trials/window, mean±std)
-> results/tables/rq2_search_seed42_raw.csv

| Detector | attack target | Recall | ROC-AUC |
|---|---|---|---|
| XGBoost | none | 0.687±0.036 | 0.890±0.015 |
| XGBoost | xgb | 0.456±0.066 | 0.786±0.038 |
| XGBoost | cnn (transfer) | 0.628±0.042 | 0.867±0.024 |
| CNN | none | 0.679±0.048 | 0.887±0.015 |
| CNN | cnn | 0.564±0.046 | 0.811±0.014 |
| CNN | xgb (transfer) | 0.680±0.041 | 0.883±0.016 |

FPR 0.067 unchanged across all attacks.
Finding: search attack degrades recall by 23.1 pts (XGBoost) and 11.5 pts (CNN) vs 4.5 / 1.7 pts for plain humanisation at alpha 0.75. XGB-attack does not transfer to CNN; CNN-attack costs XGBoost 5.9 pts.
Caveat: random search (40 trials) is a weak optimiser, so this is a lower bound on vulnerability; perturbations are feature-level simulation, not real cheat software.

## RQ2: one-sided adversarial hardening (seed 42, 5 folds, 2 rounds, 40 trials, mean±std) -> results/tables/rq2_hardening_seed42_5fold.csv

| Detector | Stage | Original recall | Original AUC | Adaptive recall | Adaptive AUC | FPR |
|---|---|---|---|---|---|---|
| XGBoost | round0 | 0.687±0.036 | 0.890 | 0.456±0.066 | 0.786 | 0.067 |
| XGBoost | round1 | 0.676±0.059 | 0.882 | 0.664±0.061 | 0.878 | 0.068 |
| XGBoost | round2 | 0.696±0.037 | 0.891 | 0.693±0.036 | 0.890 | 0.068 |
| CNN | round0 | 0.679±0.048 | 0.887 | 0.564±0.046 | 0.811 | 0.067 |
| CNN | round1 | 0.696±0.046 | 0.888 | 0.671±0.040 | 0.874 | 0.076 |
| CNN | round2 | 0.683±0.035 | 0.887 | 0.671±0.036 | 0.881 | 0.068 |

Apparent finding: adaptive-attack recall recovers (+23.7 pts XGBoost, +10.7 pts CNN) with no loss on clean data. BUT see the honest-player FPR control below: this recovery is NOT behavioural robustness (artifact detection).
Only cheater windows were perturbed and labelled cheater (one-sided). Single seed (42); about 2.5 h per seed.
Fold-0 test run (earlier): XGBoost adaptive recall 0.389 -> 0.652, CNN 0.515 -> 0.645 (results/tables/rq2_hardening_seed42_fold0_test.csv).
Models: results/models/xgb_hard_*, cnn_hard_* (not in git; keep as evidence for the artifact finding; do not use for SHAP).

## RQ2: held-out mimicry evaluation (seed 42, 5 folds, mean) -> results/tables/rq2_heldout_seed42_raw.csv

Recall (mimic lambda = share of aim columns replaced by a random non-cheater window; 1.0 = fully replaced):

| Detector | Version | original | lam 0.25 | lam 0.5 | lam 0.75 | lam 1.0 | humanise_0.75 |
|---|---|---|---|---|---|---|---|
| CNN | baseline | 0.679 | 0.672 | 0.666 | 0.660 | 0.660 | 0.662 |
| CNN | hardened (one-sided) | 0.683 | 0.692 | 0.690 | 0.685 | 0.674 | 0.999 |
| XGBoost | baseline | 0.687 | 0.655 | 0.643 | 0.630 | 0.626 | 0.642 |
| XGBoost | hardened (one-sided) | 0.696 | 0.675 | 0.664 | 0.655 | 0.782 | 1.000 |

ROC-AUC:

| Detector | Version | original | lam 0.25 | lam 0.5 | lam 0.75 | lam 1.0 | humanise_0.75 |
|---|---|---|---|---|---|---|---|
| CNN | baseline | 0.887 | 0.880 | 0.877 | 0.877 | 0.881 | 0.873 |
| CNN | hardened (one-sided) | 0.887 | 0.891 | 0.889 | 0.889 | 0.888 | 0.999 |
| XGBoost | baseline | 0.890 | 0.873 | 0.866 | 0.863 | 0.869 | 0.872 |
| XGBoost | hardened (one-sided) | 0.891 | 0.883 | 0.876 | 0.874 | 0.930 | 1.000 |

FPR on clean honest windows: 0.067 baseline / 0.068 hardened (both detectors).
Findings: (1) mimicry of the 4 aim columns lowers baseline recall little (lam 1.0: CNN -1.9 pts, XGBoost -6.1 pts): detectors probably rely mostly on non-aim features (ablation and SHAP pending). (2) one-sided hardened models are about +1 AUC point better for lam <= 0.75; but hardened XGBoost at lam 1.0 (recall 0.782, AUC 0.930 > original 0.891) and all hardened models at humanise_0.75 (about 1.0) are artifact detection (see control below).

## RQ2: honest-player FPR control for one-sided hardened models (seed 42, 5 folds, mean±std) -> results/tables/rq2_fp_control_seed42_raw.csv

FPR on non-cheater test windows after perturbing them:

| Detector | Version | original | humanise 0.25 | humanise 0.5 | humanise 0.75 | random perturb |
|---|---|---|---|---|---|---|
| CNN | baseline | 0.067 | 0.067 | 0.067 | 0.067 | 0.072 |
| CNN | hardened (one-sided) | 0.068 | 0.541 | 0.945 | 0.991 | 0.964 |
| XGBoost | baseline | 0.067 | 0.081 | 0.082 | 0.078 | 0.074 |
| XGBoost | hardened (one-sided) | 0.068 | 0.918 | 0.988 | 0.998 | 0.995 |

Finding: one-sided adversarial training taught the models to flag perturbation artifacts: perturbed honest windows are flagged 54% to 99.8% of the time. Earlier hardening results (adaptive recall recovery, humanise_0.75 recall about 1.0, mimic_1.0 for XGBoost) are NOT evidence of behavioural robustness. Paper point: report honest-window FPR under the same perturbation, not recall under attack alone.
Fix: symmetric adversarial training (perturbed honest windows added with label 0): src/run_harden2.py; models saved as *_hard2_*; per-fold CSVs results/tables/rq2_hardening2_seed42_fold*.csv; summary via src/summarise_hardening2.py.

## Still to do
1. Run symmetric hardening: python src\run_harden2.py 42 0 1 2 40 (fold 0 test, about 40 min), then folds 1 to 4 (python src\run_harden2.py 42 1 5 2 40); then python src\summarise_hardening2.py
2. Per-fold check of one-sided hardening (optional)
3. Feature-group ablation: python src\ablate_groups.py
4. SHAP stability (RQ3) on baseline and *_hard2_* models only
5. Latency and model size (RQ4)
6. AntiCheatPT baseline (optional)
7. Paper