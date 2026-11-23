from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import clean_for_catboost, detect_categorical_columns


def make_model(frame, model_name='logistic', seed=42, iterations=800, depth=7, learning_rate=.05):
    categorical = detect_categorical_columns(frame)
    if model_name == 'catboost':
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError('CatBoost is optional. Install requirements.txt or use --model logistic.') from exc
        return CatBoostClassifier(iterations=iterations, depth=depth, learning_rate=learning_rate,
                                  loss_function='Logloss', random_seed=seed, cat_features=categorical,
                                  allow_writing_files=False, verbose=False, thread_count=2)
    numeric = [c for c in frame.columns if c not in categorical]
    preprocess = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical),
    ])
    if model_name == 'logistic':
        estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    elif model_name == 'random_forest':
        estimator = RandomForestClassifier(n_estimators=160, max_depth=depth, min_samples_leaf=3,
                                           random_state=seed, n_jobs=2, class_weight='balanced_subsample')
    else:
        raise ValueError(f'Unknown model: {model_name}')
    return Pipeline([('preprocess', preprocess), ('classifier', estimator)])


def clean_frames(train, test):
    # Pure row-wise transformations; no learned preprocessing before splitting.
    categorical = detect_categorical_columns(train)
    a, b = clean_for_catboost(train, test, categorical)
    for col in categorical:
        a[col] = a[col].astype(object)
        b[col] = b[col].astype(object)
    return a.replace([np.inf, -np.inf], np.nan), b.replace([np.inf, -np.inf], np.nan)
