from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import ID_COLUMN, RANDOM_STATE, TARGET, ProjectPaths
from .data import load_competition_data
from .features import clean_for_catboost, detect_categorical_columns, prepare_model_frames
from .metrics import find_lowest_cost_threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CatBoost fraud-detection model.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing train.csv/test.csv")
    parser.add_argument("--folds", type=int, default=3, help="Number of stratified CV folds")
    parser.add_argument("--iterations", type=int, default=800, help="Maximum CatBoost iterations per fold")
    parser.add_argument("--depth", type=int, default=7, help="CatBoost tree depth")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--sample-frac", type=float, default=1.0, help="Optional training fraction for quick tests")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--verbose", type=int, default=100)
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict[str, object]:
    paths = ProjectPaths.from_root(".", args.data_dir)
    paths.ensure_output_dirs()

    train_df, test_df, sample_submission = load_competition_data(args.data_dir)

    if not 0 < args.sample_frac <= 1:
        raise ValueError("--sample-frac must be in (0, 1].")
    if args.sample_frac < 1:
        train_df = train_df.sample(frac=args.sample_frac, random_state=args.seed).reset_index(drop=True)

    X, y, X_test, test_ids = prepare_model_frames(train_df, test_df)
    categorical_columns = detect_categorical_columns(X)
    X, X_test = clean_for_catboost(X, X_test, categorical_columns)
    categorical_indices = [X.columns.get_loc(column) for column in categorical_columns]

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(X), dtype=float)
    test_predictions = np.zeros(len(X_test), dtype=float)
    fold_scores: list[dict[str, float]] = []
    feature_importances = np.zeros(X.shape[1], dtype=float)

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
        print(f"\n===== Fold {fold}/{args.folds} =====")
        model = CatBoostClassifier(
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=args.learning_rate,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=args.seed + fold,
            l2_leaf_reg=5.0,
            random_strength=0.5,
            allow_writing_files=False,
            verbose=args.verbose,
        )

        model.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
            cat_features=categorical_indices,
            eval_set=(X.iloc[valid_idx], y.iloc[valid_idx]),
            early_stopping_rounds=100,
            use_best_model=True,
        )

        valid_predictions = model.predict_proba(X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = valid_predictions
        test_predictions += model.predict_proba(X_test)[:, 1] / args.folds

        fold_roc_auc = roc_auc_score(y.iloc[valid_idx], valid_predictions)
        fold_pr_auc = average_precision_score(y.iloc[valid_idx], valid_predictions)
        fold_scores.append({"fold": fold, "roc_auc": fold_roc_auc, "pr_auc": fold_pr_auc})
        feature_importances += model.get_feature_importance() / args.folds

        model.save_model(paths.models_dir / f"catboost_fold_{fold}.cbm")
        print(f"Fold {fold}: ROC AUC={fold_roc_auc:.6f}, PR AUC={fold_pr_auc:.6f}")

    overall_roc_auc = roc_auc_score(y, oof)
    overall_pr_auc = average_precision_score(y, oof)
    threshold = find_lowest_cost_threshold(y.to_numpy(), oof)

    if sample_submission is not None and {ID_COLUMN, TARGET}.issubset(sample_submission.columns):
        submission = sample_submission.copy()
        submission[TARGET] = test_predictions
    else:
        submission = pd.DataFrame({ID_COLUMN: test_ids, TARGET: test_predictions})

    submission_path = paths.submissions_dir / "submission_catboost.csv"
    submission.to_csv(submission_path, index=False)

    pd.DataFrame({
        "row_index": np.arange(len(oof)),
        "target": y.to_numpy(),
        "oof_probability": oof,
    }).to_csv(paths.outputs_dir / "oof_predictions.csv", index=False)

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": feature_importances,
    }).sort_values("importance", ascending=False)
    importance.to_csv(paths.outputs_dir / "feature_importance.csv", index=False)

    metrics = {
        "competition": "playground-series-s6e11",
        "model": "CatBoostClassifier",
        "rows_train": int(len(X)),
        "rows_test": int(len(X_test)),
        "features": int(X.shape[1]),
        "categorical_features": categorical_columns,
        "fold_scores": fold_scores,
        "oof_roc_auc": float(overall_roc_auc),
        "oof_pr_auc": float(overall_pr_auc),
        "business_threshold": {
            "threshold": threshold.threshold,
            "total_cost": threshold.total_cost,
            "false_positives": threshold.false_positives,
            "false_negatives": threshold.false_negatives,
            "false_positive_cost": 5.0,
            "false_negative_cost": 100.0,
        },
        "submission_path": str(submission_path),
    }

    with (paths.outputs_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n===== Cross-validation summary =====")
    print(f"OOF ROC AUC: {overall_roc_auc:.6f}")
    print(f"OOF PR AUC:  {overall_pr_auc:.6f}")
    print(f"Lowest-cost OOF threshold: {threshold.threshold:.3f}")
    print(f"Submission saved to: {submission_path}")
    return metrics


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
