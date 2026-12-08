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

## RQ2: adversarial hardening (seed 42, fold 0 test run, 2 rounds, 40 trials) -> results/tables/rq2_hardening_seed42_fold0_test.csv

| Detector | Stage | Original recall | Search-adaptive recall | Search-adaptive AUC | FPR |
|---|---|---|---|---|---|
| XGBoost | round0 | 0.645 | 0.389 | 0.771 | 0.039 |
| XGBoost | round1 | 0.653 | 0.638 | 0.885 | 0.044 |
| XGBoost | round2 | 0.654 | 0.652 | 0.889 | 0.044 |
| CNN | round0 | 0.640 | 0.515 | 0.799 | 0.042 |
| CNN | round1 | 0.682 | 0.653 | 0.876 | 0.055 |
| CNN | round2 | 0.661 | 0.645 | 0.883 | 0.046 |

Finding: hardening recovers adaptive-attack recall (+26.3 pts XGBoost, +13.0 pts CNN) at small cost (original AUC unchanged, FPR +0.4 to 0.5 pts). Round 1 gives most of the gain.
Warning: humanise_0.75 recall/AUC became ~1.000 after hardening, probably detecting perturbation artifacts (smoothing/delay/clipping), not behaviour. The test attack is from the same family as the training attack. Needs a held-out attack family (mimicry), see src/run_heldout.py.
Time: fold 0 took 2374 s (XGBoost about 6 min, CNN about 34 min); 5 folds would take about 3.3 h.

## Still to do
Held-out mimicry evaluation of hardened models (src/run_heldout.py, fold 0 first), then decide on 5-fold hardening run (seed 42); SHAP stability (RQ3); latency and model size (RQ4); AntiCheatPT baseline (optional); paper.