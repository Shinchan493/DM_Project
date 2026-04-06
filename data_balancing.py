"""
data_balancing.py
-----------------
Data imbalance handling module.

Constraints:
  - No minority class ('1') samples can be removed
  - No upsampling of minority class

Approach:
  Custom undersampling of the majority class. This selects majority
  samples that are within approximately 2 seconds before and after
  any transition period (minority class).
"""

import numpy as np

def apply_transition_undersampling(X, y, sampling_rate=100, window_stride=25):
    """
    Apply custom undersampling to balance the dataset by keeping 
    minority class samples and majority class samples within +/- 2 seconds 
    of the transition period.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Label vector.
    sampling_rate : int
        Hz, samples per second.
    window_stride : int
        Number of original samples between windows.
        
    Returns
    -------
    X_resampled : np.ndarray
        Balanced feature matrix.
    y_resampled : np.ndarray
        Balanced label vector.
    method_used : str
        Name of the method actually used.
    """
    print(f"\n  Applying Transition-based undersampling (+/- 2s)...")
    print(f"    Before: Class 0 = {np.sum(y == 0)}, Class 1 = {np.sum(y == 1)}")
    
    # 2 seconds = 200 raw samples.
    # If window stride is 25, then 200 samples is 200 / 25 = 8 windows.
    # We will keep windows that are within 8 windows of any label '1'.
    
    windows_to_keep = 8
    n_samples = len(y)
    keep_mask = np.zeros(n_samples, dtype=bool)
    
    # Minority class indices
    minority_indices = np.where(y == 1)[0]
    
    if len(minority_indices) == 0:
        # If there are no minority samples, keep everything to avoid empty dataset,
        # or just keep some default amount. For safety, keep all.
        keep_mask[:] = True
    else:
        # Mark minority indices to be kept
        keep_mask[minority_indices] = True
        
        # Mark +/- windows_to_keep around each minority index
        for idx in minority_indices:
            start_idx = max(0, idx - windows_to_keep)
            end_idx = min(n_samples, idx + windows_to_keep + 1)
            keep_mask[start_idx:end_idx] = True

    X_resampled = X[keep_mask]
    y_resampled = y[keep_mask]
    
    method_used = "Transition-based (±2s)"
    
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
