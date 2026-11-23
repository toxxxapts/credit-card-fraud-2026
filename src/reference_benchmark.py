"""A separate, real-data Worldline/ULB benchmark; never a Kaggle S6E11 score."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
import urllib.request

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import evaluate_threshold, find_lowest_cost_threshold

DATA_URL = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
DATA_SHA256 = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
SOURCE_URL = 'https://www.tensorflow.org/tutorials/structured_data/imbalanced_data'
ORIGINAL_URL = 'https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud'


def download_data(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.partial')
        with urllib.request.urlopen(DATA_URL, timeout=60) as src, temp.open('wb') as dst:
            while block := src.read(1024 * 1024):
                dst.write(block)
        temp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f'Data checksum differs from the verified source. Expected {DATA_SHA256}; got {digest}.')
    return path


def temporal_split(frame):
    """Keep equal Time values on the same side of a boundary."""
    ordered = frame.sort_values('Time', kind='stable').reset_index(drop=True)
    t1, t2 = ordered.iloc[int(len(ordered)*.6)]['Time'], ordered.iloc[int(len(ordered)*.8)]['Time']
    parts = [ordered[ordered.Time < t1], ordered[(ordered.Time >= t1) & (ordered.Time < t2)], ordered[ordered.Time >= t2]]
    if any(p.empty or p.Class.nunique() != 2 for p in parts):
        raise ValueError('Each chronological partition must contain both classes.')
    assert parts[0].Time.max() < parts[1].Time.min() <= parts[1].Time.max() < parts[2].Time.min()
    return parts, [float(t1), float(t2)]


def features(frame):
    x = frame[[f'V{i}' for i in range(1, 29)]].copy()
    x['log_amount'] = np.log1p(frame.Amount)
    return x


def ranking(y, p):
    return {'roc_auc': float(roc_auc_score(y, p)),
            'average_precision': float(average_precision_score(y, p)),
            'positive_prevalence': float(np.mean(y))}


def wilson(successes, total):
    if not total:
        return [0.0, 1.0]
    z = 1.959963984540054
    q = successes/total
    c = (q + z*z/(2*total)) / (1 + z*z/total)
    h = z*np.sqrt(q*(1-q)/total + z*z/(4*total*total)) / (1 + z*z/total)
    return [float(max(0,c-h)), float(min(1,c+h))]


def threshold_metrics(y, p, threshold, fn_cost, fp_cost):
    r = evaluate_threshold(y, p, threshold, fn_cost, fp_cost)
    out = asdict(r)
    pos_pred = r.true_positives + r.false_positives
    actual_pos = r.true_positives + r.false_negatives
    out.update(precision=r.true_positives/pos_pred if pos_pred else 0.0,
               recall=r.true_positives/actual_pos if actual_pos else 0.0,
               alerts=pos_pred, alert_rate=pos_pred/len(y),
               precision_wilson_95=wilson(r.true_positives,pos_pred),
               recall_wilson_95=wilson(r.true_positives,actual_pos))
    return out


def run(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_path = download_data(args.data_file)
    raw = pd.read_csv(data_path)
    expected = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount', 'Class']
    if list(raw.columns) != expected or len(raw) != 284807 or raw.Class.sum() != 492:
        raise ValueError('Unexpected reference schema, row count, or positive count.')
    if raw.isna().any().any() or not np.isfinite(raw.to_numpy()).all() or not raw.Class.isin([0,1]).all():
        raise ValueError('Reference data must be finite, complete and binary-labelled.')
    cleaned = raw.drop_duplicates().copy()
    removed = len(raw) - len(cleaned)
    partitions, cutoffs = temporal_split(cleaned)
    fit_df, valid_df, test_df = partitions
    xfit, xvalid, xtest = map(features, partitions)
    yfit, yvalid, ytest = [p.Class.to_numpy(dtype=int) for p in partitions]
    # Fixed settings. Neither model uses the holdout for fitting, early stopping or threshold selection.
    models = {
        'logistic_regression': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1500, random_state=args.seed)),
        'hist_gradient_boosting': HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
            min_samples_leaf=40, learning_rate=.05, l2_regularization=2.0,
            early_stopping=False, random_state=args.seed),
    }
    result = {
        'dataset': 'Worldline/ULB Credit Card Fraud Detection reference benchmark',
        'not_competition': 'These are not Kaggle Playground S6E11 scores.',
        'source_page': SOURCE_URL, 'original_dataset_page': ORIGINAL_URL, 'download_url': DATA_URL,
        'sha256': DATA_SHA256, 'raw_rows': len(raw), 'raw_positives': int(raw.Class.sum()),
        'exact_duplicate_rows_removed': removed, 'rows_after_deduplication': len(cleaned),
        'split_protocol': 'chronological approximately 60/20/20; equal Time values never cross boundaries',
        'time_boundaries_seconds': cutoffs, 'features': list(xfit.columns), 'seed': args.seed,
        'partitions': {name: {'rows':len(p), 'positives':int(p.Class.sum()), 'time_min':float(p.Time.min()),
                      'time_max':float(p.Time.max())} for name,p in zip(['train','validation','test'],partitions)},
        'cost_assumptions': {'false_negative':args.false_negative_cost, 'false_positive':args.false_positive_cost,
                            'units':'illustrative abstract units, not measured financial costs'},
        'model_selection_rule':'highest validation average precision; settings fixed before test evaluation',
        'threshold_selection_rule':'lowest validation FP*cost_FP + FN*cost_FN; then freeze',
        'environment': {'python':platform.python_version(),'numpy':np.__version__, 'pandas':pd.__version__,
                        'scikit_learn':sklearn.__version__}, 'models': {},
        'limitations': [
            'Historical European transaction data does not establish present-day Kazakhstan bank performance.',
            'Cardholder identifiers are unavailable, so customer-disjoint validation cannot be verified.',
            'Anonymized PCA features were supplied upstream; their original preprocessing cannot be refit.',
            'Exact row deduplication does not identify every repeated customer or related transaction.',
            'Only two fixed models and one temporal split were evaluated; no repeated test tuning was performed.',
            'Prediction scores are not guaranteed calibrated probabilities; illustrative costs are assumptions.',
            'Binomial Wilson intervals assume independent events; transaction dependence can widen uncertainty.',
        ],
    }
    print(json.dumps(result['partitions'],indent=2), flush=True)
    validation_scores = {}
    for name, model in models.items():
        start = time.monotonic()
        model.fit(xfit, yfit)
        validation_scores[name] = model.predict_proba(xvalid)[:,1]
        selected = find_lowest_cost_threshold(yvalid, validation_scores[name],args.false_negative_cost,args.false_positive_cost)
        result['models'][name] = {'fit_seconds':time.monotonic()-start,
                                 'parameters': {k:str(v) for k,v in model.get_params().items()},
                                 'validation':ranking(yvalid,validation_scores[name]),
                                 'frozen_threshold':selected.threshold,
                                 'validation_threshold':threshold_metrics(yvalid,validation_scores[name],selected.threshold,args.false_negative_cost,args.false_positive_cost)}
        print('VALIDATION',name,result['models'][name]['validation'],flush=True)
    selected_name = max(models,key=lambda n:result['models'][n]['validation']['average_precision'])
    result['selected_model'] = selected_name
    # Persist the decision before observing holdout performance.
    (out/'frozen_selection.json').write_text(json.dumps({'model':selected_name,
        'threshold':result['models'][selected_name]['frozen_threshold'],
        'basis':'validation average precision and validation cost only'},indent=2))
    test_scores = {}
    for name, model in models.items():
        p = model.predict_proba(xtest)[:,1]
        test_scores[name] = p
        threshold = result['models'][name]['frozen_threshold']
        result['models'][name]['test'] = ranking(ytest,p)
        result['models'][name]['test_threshold'] = threshold_metrics(ytest,p,threshold,args.false_negative_cost,args.false_positive_cost)
        result['models'][name]['test_at_0_5'] = threshold_metrics(ytest,p,.5,args.false_negative_cost,args.false_positive_cost)
        print('TEST',name,result['models'][name]['test'],flush=True)
    prior = np.full(len(ytest), yfit.mean())
    result['dummy_test'] = ranking(ytest,prior)
    result['always_negative_test_cost'] = int(ytest.sum()) * args.false_negative_cost
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pred = pd.DataFrame({'Time':test_df.Time.to_numpy(),'target':ytest, **test_scores})
    pred.to_csv(out/'test_predictions.csv',index=False)
    joblib.dump({'model':models[selected_name], 'columns':list(xfit.columns),
                 'threshold':result['models'][selected_name]['frozen_threshold'],
                 'dataset':'Worldline/ULB reference only'},out/'model.joblib')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for name,p in test_scores.items():
        label = name.replace('_',' ')
        fpr,tpr,_ = roc_curve(ytest,p)
        precision,recall,_ = precision_recall_curve(ytest,p)
        axes[0].plot(fpr,tpr,label=f"{label}  AUC {result['models'][name]['test']['roc_auc']:.3f}")
        axes[1].plot(recall,precision,label=f"{label}  AP {result['models'][name]['test']['average_precision']:.3f}")
    axes[0].plot([0,1],[0,1],color='gray',ls='--',lw=1)
    axes[1].axhline(ytest.mean(),color='gray',ls='--',lw=1,label='test prevalence')
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Temporal test ROC')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Temporal test precision and recall',ylim=(0,1.02))
    for ax in axes: ax.legend(fontsize=8,loc='lower left')
    fig.suptitle('Worldline/ULB reference benchmark | not Kaggle S6E11',fontsize=13)
    fig.savefig(out/'evaluation.png',dpi=180)
    plt.close(fig)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-file',default='data/reference/creditcard.csv')
    p.add_argument('--output-dir',default='outputs/reference')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--false-negative-cost',type=float,default=20.0)
    p.add_argument('--false-positive-cost',type=float,default=1.0)
    return p.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
