"""
classifiers.py
--------------
Four supervised classifiers with Stratified K-Fold Cross-Validation
and hyperparameter tuning.

Classifiers:
  1. Random Forest       (ensemble - bagging)
  2. XGBoost             (ensemble - boosting)
  3. SVM (RBF kernel)    (shallow)
  4. K-Nearest Neighbors (shallow)

Uses RandomizedSearchCV for efficient hyperparameter search.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# Number of folds for Stratified K-Fold CV
N_FOLDS = 3
RANDOM_STATE = 42
# Number of random parameter combinations to try per classifier
N_ITER = 3


def get_classifier_configs():
    """
    Return a dictionary of classifier configurations.
    Each entry has:
      - 'pipeline': sklearn Pipeline with scaler + classifier
      - 'param_distributions': hyperparameter search space for RandomizedSearchCV
    
    Returns
    -------
    configs : dict
        Keys are classifier names, values are config dicts.
    """
    configs = {}

    # 1. Random Forest
    configs['Random Forest'] = {
        'pipeline': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        'param_distributions': {
            'clf__n_estimators': [50, 100, 200],
            'clf__max_depth': [10, 20, None],
            'clf__min_samples_split': [2, 5],
        }
    }

    # 2. XGBoost
    configs['XGBoost'] = {
        'pipeline': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric='logloss',
                use_label_encoder=False,
                n_jobs=-1
            ))
        ]),
        'param_distributions': {
            'clf__n_estimators': [50, 100, 200],
            'clf__max_depth': [3, 6, 10],
            'clf__learning_rate': [0.01, 0.1, 0.2],
        }
    }

    # 3. SVM (RBF kernel)
    configs['SVM (RBF)'] = {
        'pipeline': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', random_state=RANDOM_STATE))
        ]),
        'param_distributions': {
            'clf__C': [0.1, 1, 10, 100],
            'clf__gamma': ['scale', 'auto'],
        }
    }

    # 4. K-Nearest Neighbors
    configs['KNN'] = {
        'pipeline': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', KNeighborsClassifier(n_jobs=-1))
        ]),
        'param_distributions': {
            'clf__n_neighbors': [3, 5, 7, 11],
            'clf__weights': ['uniform', 'distance'],
            'clf__metric': ['euclidean', 'manhattan'],
        }
    }

    return configs


def train_and_evaluate(X_train, y_train, X_test, y_test, configs=None):
    """
    Train each classifier with RandomizedSearchCV (Stratified K-Fold) on
    training data, then predict on test data.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training labels.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test labels.
    configs : dict or None
        Classifier configurations. If None, uses default configs.
    
    Returns
    -------
    results : dict
        Keys are classifier names, values are dicts with:
          'y_pred': predicted labels on test set
          'best_params': best hyperparameters found
          'cv_score': best cross-validation score
    """
    if configs is None:
        configs = get_classifier_configs()

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    
    total_configs = len(configs)

    for idx, (name, config) in enumerate(configs.items(), 1):
        progress = (idx - 1) / total_configs * 100
        print(f"\n    [{progress:5.1f}%] Training {name}...", flush=True)

        search = RandomizedSearchCV(
            estimator=config['pipeline'],
            param_distributions=config['param_distributions'],
            n_iter=N_ITER,
            cv=cv,
            scoring='f1',
            n_jobs=-1,
            verbose=0,
            refit=True,
            random_state=RANDOM_STATE
        )

        search.fit(X_train, y_train)

        y_pred = search.predict(X_test)

        # Extract best params (remove pipeline prefix for readability)
        best_params = {}
        for key, val in search.best_params_.items():
            clean_key = key.replace('clf__', '')
            best_params[clean_key] = val

        results[name] = {
            'y_pred': y_pred,
            'best_params': best_params,
            'cv_score': search.best_score_
        }

        print(f"      Best CV F1 Score : {search.best_score_:.4f}")
        print(f"      Best Parameters  : {best_params}", flush=True)

    return results
