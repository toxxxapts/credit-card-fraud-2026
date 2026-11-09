# Model Card — Credit Card Fraud Detection

## Intended use

Estimate a transaction-level fraud probability for the Kaggle Playground Series S6E11 dataset and support educational analysis of imbalanced binary classification.

## Not intended for

- real banking decisions;
- automatically blocking customer transactions;
- deployment without fairness, privacy, calibration, drift, and security reviews;
- inferring criminal behavior about real individuals.

## Model

Primary baseline: CatBoost gradient-boosted decision trees with native categorical-feature support.

## Validation

Stratified K-fold cross-validation with out-of-fold predictions. Main metric: ROC AUC. Secondary metric: PR AUC.

## Threshold policy

Kaggle submissions use continuous probabilities. A separate cost-sensitive threshold is calculated from out-of-fold predictions for educational business analysis. It must not be treated as a production policy.

## Risks and limitations

1. Playground data are synthetically generated and may contain patterns unlike real payment systems.
2. Random stratified validation may overestimate performance when real deployment has temporal drift.
3. Class weighting can improve minority learning but does not guarantee calibrated probabilities.
4. Feature importance describes model behavior, not causality.
5. Fraud strategies evolve; production systems require monitoring and frequent retraining.

## Next validation step

Add a chronological holdout if a reliable transaction-time variable is present, then compare it with random stratified CV to quantify temporal generalization loss.
