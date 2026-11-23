# Credit Card Fraud Evaluation Study

A reproducible ML portfolio project with two clearly separated workflows:

1. **Executed reference benchmark:** real, anonymized Worldline/ULB transactions, chronological validation, logistic regression and histogram gradient boosting.
2. **Kaggle S6E11 workflow:** a reusable training pipeline for the competition data supplied by the user. No competition or leaderboard result is claimed in this repository.

## Verified reference result

The source has 284,807 transactions and 492 fraud labels. After removing 1,081 exact duplicate rows, the chronological partitions contain 170,235 training rows, 56,745 validation rows and 56,746 test rows. Equal timestamps stay in one partition.

| Model | Validation AP | Test ROC AUC | Test average precision |
|---|---:|---:|---:|
| Constant training prevalence | — | 0.5000 | 0.0013 |
| Logistic regression | 0.6236 | 0.9714 | 0.6946 |
| Histogram gradient boosting | 0.7618 | 0.9829 | 0.7859 |

The gradient boosting model was selected by **validation average precision before test evaluation**. Average precision (AP) is the scikit-learn non-interpolated metric; it is not trapezoidal PR-curve area.

A threshold of 0.0967235687 was selected on validation only, with illustrative false-negative:false-positive costs of 20:1. On the temporal test set it produces:

- 56 true positives, 15 false positives, 18 false negatives and 56,657 true negatives;
- precision **78.87%**, recall **75.68%**;
- 71 alerts among 56,746 transactions;
- illustrative cost 375, compared with 1,480 for always predicting non-fraud.

The cost units are assumptions, not measured money. There are only 74 fraud cases in the test set; the Wilson 95% interval for recall is approximately 64.8%–84.0% under independent-event assumptions. The result is not evidence of current bank performance in Kazakhstan or elsewhere.

![Reference test curves](docs/reference/evaluation.png)

Machine-readable evidence: [metrics](docs/reference/metrics.json). Detailed protocol: [model card](docs/MODEL_CARD.md).

## Run the real-data benchmark

Python 3.10+ is required. The saved run used Python 3.12.14, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0; see the exact environment in the metrics file.

```bash
python -m venv .venv
```

Activate it using `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS/Linux. Then:

```bash
python -m pip install -r requirements-core.txt
python -m src.reference_benchmark
```

The command downloads the approximately 151 MB public CSV from the URL used in the official TensorFlow tutorial, verifies its SHA-256, trains both fixed models, freezes the validation-selected model and threshold, evaluates the test partition and writes:

- `outputs/reference/metrics.json` and `frozen_selection.json`;
- `outputs/reference/test_predictions.csv`;
- `outputs/reference/evaluation.png`;
- `outputs/reference/model.joblib`.

Raw data and generated models are excluded from Git. Internet is needed only for the first data download. To use an existing copy:

```bash
python -m src.reference_benchmark --data-file /path/to/creditcard.csv
```

### Standalone notebook

Open [02_temporal_reference_benchmark.ipynb](notebooks/02_temporal_reference_benchmark.ipynb) in Jupyter or Colab and run all cells. It includes the reference workflow and does not need access to this private repository. The notebook downloads public data; it does not need Kaggle credentials. Its source is generated from the tested modules with `python scripts/build_notebooks.py`.

## Run the Kaggle S6E11 pipeline

The competition data must be obtained through your authorized Kaggle account after accepting its rules. Place `train.csv`, `test.csv`, and optionally `sample_submission.csv` in `data/raw`.

```bash
python -m src.train --data-dir data/raw --model logistic --features engineered
```

For CatBoost, install the optional dependency and select it explicitly:

```bash
python -m pip install 'catboost>=1.2.7,<2.0'
python -m src.train --data-dir data/raw --model catboost --iterations 800
```

For Windows shells, double quotes may be used around the version constraint.

The pipeline reserves a stratified holdout, fits learned preprocessing inside development CV folds, selects a threshold from development OOF scores, then evaluates the frozen model/threshold on the holdout. After this evaluation is frozen it refits on all labelled rows for the unlabelled competition submission. Model selection beyond these runs requires a fresh evaluation design; repeatedly optimizing against the same holdout invalidates its role.

`sample_submission` is aligned by ID, so changing row order does not silently assign scores to the wrong transactions. Input validation rejects nonbinary labels, duplicate IDs, overlapping train/test IDs and mismatched schemas. Random CV does not establish future-time or customer-disjoint performance.

Default outputs are in `outputs/competition`. Change `--output-dir` for comparisons, and use `--features raw` for a no-engineering baseline. Numerical, row-level feature definitions are in `src/features.py`.

## Verify the software without competition access

```bash
python -m unittest discover -s tests -v
python scripts/make_demo_data.py
python -m src.train --data-dir data/demo --output-dir outputs/demo --dataset-label "Synthetic software fixture only"
```

The demo is deterministic synthetic test data. Its metrics are software checks and must never be reported as competition or real-world results. Tests cover fold-local preprocessing, temporal ties, threshold ties, the all-negative decision, input validation and submission alignment.

## Data provenance and references

- Original dataset: [Worldline/ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
- Public download and attribution: [official TensorFlow imbalanced-data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). The models here are scikit-learn models; this project does not train TensorFlow models.
- SHA-256: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
- [Kaggle S6E11 competition](https://www.kaggle.com/competitions/playground-series-s6e11).
- [scikit-learn data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
- [Average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- [Threshold selection guidance](https://scikit-learn.org/stable/modules/classification_threshold.html).

The original data contains anonymized PCA features whose upstream fitting cannot be reconstructed, and no usable cardholder identifier. See [limitations](docs/MODEL_CARD.md) before using the result in a presentation. A Russian run guide and a bilingual project-defense guide are in `docs`.
