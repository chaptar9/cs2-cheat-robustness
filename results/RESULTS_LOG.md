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

## Still to do
CNN, autoencoder, AntiCheatPT baseline, adaptive attack, hardening, SHAP stability, latency, paper.


## RQ2: search-based adaptive cheater (seed 42, fold 0 test run, 40 trials/window)

| Detector | attack target | Recall | ROC-AUC |
|---|---|---|---|
| XGBoost | none | 0.645 | 0.890 |
| XGBoost | xgb | 0.389 | 0.771 |
| XGBoost | cnn (transfer) | 0.553 | 0.866 |
| CNN | none | 0.640 | 0.889 |
| CNN | cnn | 0.515 | 0.799 |
| CNN | xgb (transfer) | 0.639 | 0.887 |

Finding: adaptive search attack is far stronger than plain humanisation (recall -25.6 pts XGBoost, -12.5 pts CNN). XGB-attack does not transfer to CNN, CNN-attack partly transfers to XGBoost. FPR unchanged.
Caveat: random search is a weak optimiser (lower bound on vulnerability); perturbations are feature-level simulation.