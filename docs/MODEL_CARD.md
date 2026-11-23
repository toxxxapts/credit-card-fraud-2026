# Credit Card Fraud Model Card

## Scope

This repository is an educational study of imbalanced classification and validation. Its executed real-data benchmark uses the historical Worldline/ULB Credit Card Fraud Detection dataset obtained from the public URL in TensorFlow's official tutorial. It is separate from the Kaggle Playground S6E11 workflow.

## Data

The verified CSV has 284,807 rows, 492 fraud labels and 31 columns. SHA-256 is recorded in the README and metrics. There are no missing values in the downloaded file. The benchmark removes 1,081 exact full-row duplicates before splitting, leaving 283,726 observations and 473 fraud labels. No raw records or trained model binaries are committed.

Features are V1–V28 plus log1p(Amount). Time determines the split and is excluded from model inputs. The supplied PCA transformation is already part of the source data; it cannot be refit using training data alone. There are no card identifiers to verify independence between customers.

## Protocol fixed before test evaluation

Sort by Time. Approximate 60/20/20 split; retain equal Time values in the same partition:

| Partition | Time range in seconds | Rows | Fraud labels |
|---|---:|---:|---:|
| Training | 0–120392 | 170235 | 342 |
| Validation | 120393–145233 | 56745 | 57 |
| Test | 145234–172792 | 56746 | 74 |

Fit two prespecified models on training only. Logistic regression uses a StandardScaler fitted only on training. Histogram gradient boosting uses 150 iterations, learning rate 0.05, at most 15 leaves, minimum leaf size 40, L2 regularization 2 and no early stopping. Select the model with highest validation average precision. For each model, select a decision threshold minimizing validation FP + 20×FN; freeze that choice before predicting test data.

No source rebalancing, SMOTE, target encoding or test-based hyperparameter tuning is used. Reporting both fixed models on test is a comparison; the selected model remains the one chosen on validation.

## Results

Histogram gradient boosting was selected on validation AP 0.7618. Test ROC AUC is 0.9829 and AP is 0.7859. The test prevalence, and therefore AP of the constant-score baseline, is 0.001304. Logistic regression gives test ROC AUC 0.9714 and AP 0.6946.

At the frozen threshold 0.0967235687, HGB produces TP 56, FP 15, FN 18 and TN 56657. Precision is 78.87% and recall 75.68%. At the generic threshold 0.5 it produces TP 51, FP 9, FN 23 and TN 56663. Lowering the threshold catches 5 additional frauds and adds 6 false alerts on this test set.

Illustrative cost is 375 at the validation-selected threshold, 469 at 0.5 and 1480 if every transaction is labelled non-fraud. These are abstract units from a stated hypothetical cost ratio. They are not savings estimates, money or production economics.

Only 74 positive test events are available. The independent-binomial Wilson interval for recall is approximately 64.8%–84.0%, and for precision approximately 68.0%–86.8%. Transactions may be dependent, so these intervals can understate uncertainty. AP and ROC AUC are point estimates; no bootstrap interval is claimed.

## Practical limits

Historical European data does not show present-day performance in Kazakhstan. Exact deduplication does not remove every related transaction. Upstream anonymization prevents auditing the original feature transformation. Cost-based threshold selection can overfit the 57 positive validation events; the test evaluation is therefore essential. Scores are not guaranteed calibrated probabilities. No live bank integration, fraud investigation or automated blocking has been implemented.

## Kaggle S6E11 workflow

The separate CLI uses a random stratified holdout and development-only stratified CV. Numerical imputation and scaling are learned inside each training fold. CatBoost preserves native numerical missing values rather than computing global medians. Thresholds are selected on development OOF scores and assessed on untouched holdout predictions. After reporting holdout results, a separate final fit uses all supplied labels to produce the Kaggle test submission. No authenticated competition data was available in this session; no real S6E11 score is claimed.

## Reproducibility

Run `python -m src.reference_benchmark`. Full parameters, dataset digest, package versions, split counts, thresholds, confusion counts and metrics are recorded in `docs/reference/metrics.json`. The executable source and the generated standalone notebook share the same functions.
