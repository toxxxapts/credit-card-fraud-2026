from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import ID_COLUMN, RANDOM_STATE, TARGET
from .data import load_competition_data, resolve_data_dir
from .features import prepare_model_frames
from .metrics import evaluate_threshold, find_lowest_cost_threshold
from .modeling import clean_frames, make_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Leakage-aware fraud study with separate holdout evaluation.')
    p.add_argument('--data-dir', default=None)
    p.add_argument('--output-dir', default='outputs/competition')
    p.add_argument('--model', choices=['logistic', 'random_forest', 'catboost'], default='logistic')
    p.add_argument('--features', choices=['raw', 'engineered'], default='engineered')
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--holdout-size', type=float, default=.2)
    p.add_argument('--iterations', type=int, default=800)
    p.add_argument('--depth', type=int, default=7)
    p.add_argument('--learning-rate', type=float, default=.05)
    p.add_argument('--sample-frac', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=RANDOM_STATE)
    p.add_argument('--verbose', type=int, default=100, help='Retained for old command compatibility')
    p.add_argument('--false-negative-cost', type=float, default=100.0)
    p.add_argument('--false-positive-cost', type=float, default=5.0)
    p.add_argument('--dataset-label', default='Kaggle S6E11 supplied locally')
    return p.parse_args(argv)


def ranking(y, p):
    return {'roc_auc': float(roc_auc_score(y, p)),
            'average_precision': float(average_precision_score(y, p)),
            'positive_prevalence': float(np.mean(y))}


def make_submission(test_ids, probabilities, sample=None):
    scores = pd.Series(np.asarray(probabilities), index=np.asarray(test_ids))
    if not scores.index.is_unique or not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError('Test IDs must be unique and predictions must be finite scores in [0,1].')
    ids = sample[ID_COLUMN] if sample is not None else pd.Series(test_ids)
    if not ids.is_unique or set(ids) != set(scores.index):
        raise ValueError('Submission IDs do not match test IDs.')
    return pd.DataFrame({ID_COLUMN: ids.to_numpy(), TARGET: scores.reindex(ids).to_numpy()})


def train(args):
    if not 0 < args.sample_frac <= 1 or not 0 < args.holdout_size < .5 or args.folds < 2:
        raise ValueError('Use sample-frac in (0,1], holdout-size in (0,.5), folds >=2.')
    train_df, test_df, sample = load_competition_data(args.data_dir)
    if args.sample_frac < 1:
        _, train_df = train_test_split(train_df, test_size=args.sample_frac,
                                      stratify=train_df[TARGET], random_state=args.seed)
        train_df = train_df.reset_index(drop=True)
    X, y, Xt, ids = prepare_model_frames(train_df, test_df, args.features == 'engineered')
    X, Xt = clean_frames(X, Xt)
    dev_idx, hold_idx = train_test_split(np.arange(len(y)), test_size=args.holdout_size,
                                        stratify=y, random_state=args.seed)
    if y.iloc[dev_idx].value_counts().min() < args.folds:
        raise ValueError('Too few observations of a class for the requested number of folds.')
    dev_X, dev_y = X.iloc[dev_idx].reset_index(drop=True), y.iloc[dev_idx].reset_index(drop=True)
    oof = np.empty(len(dev_y))
    folds = []
    model_options = dict(model_name=args.model, seed=args.seed, iterations=args.iterations,
                         depth=args.depth, learning_rate=args.learning_rate)
    for n, (fit_idx, valid_idx) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(dev_X, dev_y), 1):
        estimator = make_model(dev_X, **model_options)
        estimator.fit(dev_X.iloc[fit_idx], dev_y.iloc[fit_idx])
        p = estimator.predict_proba(dev_X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = p
        folds.append({'fold': n, **ranking(dev_y.iloc[valid_idx], p)})
        print('Fold', n, folds[-1], flush=True)
    policy = find_lowest_cost_threshold(dev_y, oof, args.false_negative_cost, args.false_positive_cost)
    evaluation_model = make_model(dev_X, **model_options)
    evaluation_model.fit(dev_X, dev_y)
    holdout_p = evaluation_model.predict_proba(X.iloc[hold_idx])[:, 1]
    hold_policy = evaluate_threshold(y.iloc[hold_idx], holdout_p, policy.threshold,
                                    args.false_negative_cost, args.false_positive_cost)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    baseline = np.full(len(hold_idx), dev_y.mean())
    data_dir = resolve_data_dir(args.data_dir)
    metrics = {
        'dataset': args.dataset_label, 'model': args.model, 'feature_mode': args.features,
        'seed': args.seed, 'rows_train_total': len(y), 'rows_development': len(dev_idx),
        'rows_holdout': len(hold_idx), 'rows_test': len(Xt), 'features': X.shape[1],
        'split': 'stratified random holdout; stratified CV inside development only',
        'folds': folds, 'development_oof': ranking(dev_y, oof),
        'holdout': ranking(y.iloc[hold_idx], holdout_p),
        'dummy_holdout': ranking(y.iloc[hold_idx], baseline),
        'threshold_selected_on': 'development OOF only', 'development_threshold_selection': asdict(policy),
        'holdout_threshold_evaluation': asdict(hold_policy),
        'cost_assumptions': {'false_negative': args.false_negative_cost, 'false_positive': args.false_positive_cost,
                             'units': 'illustrative abstract cost units, not measured currency'},
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [data_dir/'train.csv', data_dir/'test.csv']},
        'limitations': ['Random splits are not a temporal or customer-level deployment estimate.',
                       'Do not choose hyperparameters after inspecting this holdout.',
                       'Model scores are not guaranteed calibrated fraud probabilities.'],
    }
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    pd.DataFrame({'id': train_df.iloc[dev_idx][ID_COLUMN].to_numpy(), 'target': dev_y, 'score': oof}).to_csv(out/'development_oof.csv', index=False)
    pd.DataFrame({'id': train_df.iloc[hold_idx][ID_COLUMN].to_numpy(), 'target': y.iloc[hold_idx].to_numpy(), 'score': holdout_p}).to_csv(out/'holdout_predictions.csv', index=False)
    # Holdout evaluation is now frozen. Refit on all labelled observations for the competition submission.
    final_model = make_model(X, **model_options)
    final_model.fit(X, y)
    test_p = final_model.predict_proba(Xt)[:, 1]
    make_submission(ids, test_p, sample).to_csv(out/'submission.csv', index=False)
    joblib.dump({'model': final_model, 'feature_columns': list(X.columns), 'feature_mode': args.features,
                 'threshold': policy.threshold, 'dataset': args.dataset_label}, out/'model.joblib')
    print(json.dumps({'holdout': metrics['holdout'], 'outputs': str(out)}, indent=2), flush=True)
    return metrics


def main():
    train(parse_args())


if __name__ == '__main__':
    main()
