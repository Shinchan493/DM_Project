"""
evaluation.py
-------------
Performance evaluation module for binary classification.

Metrics reported:
  - True Positive (TP)
  - True Negative (TN)
  - False Positive (FP)
  - False Negative (FN)
  - F1 Score
  - Balanced Accuracy
"""

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    balanced_accuracy_score
)


def compute_metrics(y_true, y_pred):
    """
    Compute all required classification metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.
    
    Returns
    -------
    metrics : dict
        Dictionary containing TP, TN, FP, FN, F1, Balanced Accuracy.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # confusion_matrix layout with labels=[0, 1]:
    #              Predicted
    #              0       1
    # Actual  0 [ TN      FP ]
    #         1 [ FN      TP ]
    tn, fp, fn, tp = cm.ravel()

    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    metrics = {
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'F1 Score': round(f1, 4),
        'Balanced Accuracy': round(bal_acc, 4),
    }
    return metrics


def print_metrics(metrics, classifier_name=""):
    """
    Print formatted metrics for a single classifier.
    
    Parameters
    ----------
    metrics : dict
        Output from compute_metrics().
    classifier_name : str
        Name of the classifier for display.
    """
    print(f"\n    {classifier_name}")
    print(f"    {'-'*40}")
    print(f"    TP (True Positive)   : {metrics['TP']}")
    print(f"    TN (True Negative)   : {metrics['TN']}")
    print(f"    FP (False Positive)  : {metrics['FP']}")
    print(f"    FN (False Negative)  : {metrics['FN']}")
    print(f"    F1 Score             : {metrics['F1 Score']}")
    print(f"    Balanced Accuracy    : {metrics['Balanced Accuracy']}")
    print(f"    Raw Confusion Matrix :")
    print(f"      Predicted ->   0      1")
    print(f"      Actual 0   [{metrics['TN']:>5}  {metrics['FP']:>5}]")
    print(f"      Actual 1   [{metrics['FN']:>5}  {metrics['TP']:>5}]")


def print_comparison_table(all_results, scenario_name=""):
    """
    Print a formatted comparison table for all classifiers.
    
    Parameters
    ----------
    all_results : dict
        Keys are classifier names, values are metric dicts.
    scenario_name : str
        Label for the scenario (e.g., "Without Balancing").
    """
    print(f"\n{'='*80}")
    print(f"  RESULTS: {scenario_name}")
    print(f"{'='*80}")

    # Header
    header = f"  {'Classifier':<20} {'TP':>6} {'TN':>6} {'FP':>6} {'FN':>6} {'F1':>8} {'Bal.Acc':>8}"
    print(header)
    print(f"  {'-'*72}")

    for clf_name, metrics in all_results.items():
        row = (f"  {clf_name:<20} "
               f"{metrics['TP']:>6} "
               f"{metrics['TN']:>6} "
               f"{metrics['FP']:>6} "
               f"{metrics['FN']:>6} "
               f"{metrics['F1 Score']:>8.4f} "
               f"{metrics['Balanced Accuracy']:>8.4f}")
        print(row)

    print(f"{'='*80}")


def print_detailed_results(all_results, scenario_name=""):
    """
    Print detailed results (including confusion matrices) for all classifiers.
    
    Parameters
    ----------
    all_results : dict
        Keys are classifier names, values are metric dicts.
    scenario_name : str
        Label for the scenario.
    """
    print(f"\n{'#'*80}")
    print(f"  DETAILED RESULTS: {scenario_name}")
    print(f"{'#'*80}")

    for clf_name, metrics in all_results.items():
        print_metrics(metrics, clf_name)

    print()
