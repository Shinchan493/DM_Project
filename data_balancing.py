"""
data_balancing.py
-----------------
Data imbalance handling module.

Constraints:
  - No minority class ('1') samples can be removed
  - No upsampling of minority class

Approach:
  NearMiss-3 undersampling of the majority class. This selects majority
  samples that are closest to the nearest minority samples, preserving
  all minority class windows and only reducing majority class count.
  
  Falls back to RandomUnderSampler if NearMiss is too slow or errors out.
"""

import numpy as np
from imblearn.under_sampling import NearMiss, RandomUnderSampler


def apply_nearmiss_undersampling(X, y, version=3, n_neighbors=3):
    """
    Apply NearMiss undersampling to balance the dataset.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    y : np.ndarray
        Label vector (n_samples,).
    version : int
        NearMiss version (1, 2, or 3). Default is 3.
    n_neighbors : int
        Number of nearest neighbors to use.
    
    Returns
    -------
    X_resampled : np.ndarray
        Balanced feature matrix.
    y_resampled : np.ndarray
        Balanced label vector.
    method_used : str
        Name of the method actually used.
    """
    print(f"\n  Applying NearMiss-{version} undersampling...")
    print(f"    Before: Class 0 = {np.sum(y == 0)}, Class 1 = {np.sum(y == 1)}")

    try:
        nm = NearMiss(version=version, n_neighbors=n_neighbors)
        X_resampled, y_resampled = nm.fit_resample(X, y)
        method_used = f"NearMiss-{version}"
    except Exception as e:
        print(f"    NearMiss failed ({e}). Falling back to RandomUnderSampler.")
        rus = RandomUnderSampler(random_state=42)
        X_resampled, y_resampled = rus.fit_resample(X, y)
        method_used = "RandomUnderSampler"

    print(f"    After : Class 0 = {np.sum(y_resampled == 0)}, "
          f"Class 1 = {np.sum(y_resampled == 1)}")
    print(f"    Method: {method_used}")

    # Verify that all minority samples are preserved
    minority_before = np.sum(y == 1)
    minority_after = np.sum(y_resampled == 1)
    assert minority_after == minority_before, (
        f"Minority class count changed: {minority_before} -> {minority_after}. "
        "This violates the constraint."
    )

    return X_resampled, y_resampled, method_used


def print_balance_summary(y_original, y_balanced, method_name):
    """Print before/after balance summary."""
    print(f"\n  {'='*50}")
    print(f"  Data Balancing Summary ({method_name})")
    print(f"  {'='*50}")
    print(f"  Original  -> Class 0: {np.sum(y_original == 0)}, "
          f"Class 1: {np.sum(y_original == 1)}, "
          f"Total: {len(y_original)}")
    print(f"  Balanced  -> Class 0: {np.sum(y_balanced == 0)}, "
          f"Class 1: {np.sum(y_balanced == 1)}, "
          f"Total: {len(y_balanced)}")
    ratio_before = np.sum(y_original == 0) / max(np.sum(y_original == 1), 1)
    ratio_after = np.sum(y_balanced == 0) / max(np.sum(y_balanced == 1), 1)
    print(f"  Imbalance ratio: {ratio_before:.2f}:1 -> {ratio_after:.2f}:1")
    print(f"  {'='*50}")
