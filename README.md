# Beyond Accuracy: Credit Card Fraud Detection

A reproducible machine-learning project for Kaggle **Playground Series – Season 6, Episode 11: Predicting Credit Card Fraud**.

The project focuses on more than a leaderboard score. It studies class imbalance, feature interactions, cross-validation, explainability, and the difference between ranking quality and business decisions.

## Competition

- **Task:** binary classification — estimate the probability that a transaction is fraudulent
- **Target:** `is_fraud`
- **Official metric:** ROC AUC
- **Competition slug:** `playground-series-s6e11`
- **Expected output:** `id,is_fraud`

## Project goals

1. Build a leakage-aware, reproducible baseline.
2. Engineer behavior- and risk-based interaction features.
3. Compare validation ROC AUC and PR AUC.
4. Explain predictions using feature importance and SHAP.
5. Produce a valid `submission.csv` for Kaggle.
6. Study a cost-sensitive decision threshold separately from the leaderboard metric.

## Repository structure

```text
.
├── notebooks/
│   └── 01_eda_and_catboost_baseline.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   └── train.py
├── scripts/
│   └── download_data.py
├── tests/
│   └── test_features.py
├── docs/
│   ├── MODEL_CARD.md
│   └── RU_GUIDE.md
├── data/                 # ignored by Git
├── models/               # ignored by Git
├── outputs/              # local reports and plots
└── submissions/          # generated Kaggle files
```

## Quick start

### Option A — Kaggle Notebook

1. Join the competition and accept its rules.
2. Open the competition page, go to **Code → New Notebook**.
3. Upload `notebooks/01_eda_and_catboost_baseline.ipynb` or copy its cells.
4. Make sure the competition data source is attached.
5. Run all cells.
6. Save a version and submit the generated `submission.csv`.

### Option B — Local machine

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python scripts/download_data.py
python -m src.train --data-dir data/raw --folds 3 --iterations 800
```

The data downloader requires a configured Kaggle account and prior acceptance of the competition rules.

## Main modeling approach

The primary model is **CatBoost**, because the dataset combines numerical, categorical, and boolean variables. CatBoost handles categorical variables directly and can learn non-linear feature interactions without one-hot encoding every category.

Engineered examples:

- transaction amount relative to account balance;
- transaction frequency per elapsed hour;
- amount × merchant-risk interaction;
- distance × velocity interaction;
- count of suspicious binary signals;
- night-time, high-distance, and repeated-CVV flags.

## Validation strategy

The training script uses stratified K-fold cross-validation and reports:

- ROC AUC — official Kaggle metric;
- PR AUC — more informative when fraud is rare;
- fold-by-fold scores;
- a cost-sensitive threshold estimated only from out-of-fold predictions.

The threshold analysis is **not** used to create the Kaggle submission, because Kaggle expects probabilities and evaluates ranking by ROC AUC.

## Reproducibility

- fixed random seed;
- data and model artifacts excluded from Git;
- automated feature tests;
- configuration stored in code;
- predictions averaged across folds.

## Planned experiments

- [x] CatBoost cross-validation baseline
- [x] interaction features
- [x] cost-sensitive threshold analysis
- [ ] compare raw features vs engineered features
- [ ] Optuna hyperparameter search
- [ ] LightGBM / XGBoost comparison
- [ ] probability calibration
- [ ] SHAP error analysis
- [ ] rank averaging ensemble

## Important privacy note

Never commit Kaggle credentials, raw competition data, trained model binaries, or API tokens. The supplied `.gitignore` excludes common sensitive and heavy files.
