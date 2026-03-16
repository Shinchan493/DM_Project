"""
feature_extraction.py
---------------------
Optimized sliding window feature extraction for time-series sensor data.

Window Parameters:
  - Window length : 50 samples
  - Overlap ratio  : 50% (stride = 25 samples)
  - Label threshold: A window is labelled '1' if >40% of its samples are '1'

Statistical Features per channel (9 channels × 9 features = 81 total):
  Mean, Std, Min, Max, Median, Skewness, Kurtosis, RMS, Zero-crossing rate
"""

import numpy as np


# Window configuration
WINDOW_LENGTH = 50    # samples
OVERLAP_RATIO = 0.50  # 50% overlap
STRIDE = int(WINDOW_LENGTH * (1 - OVERLAP_RATIO))  # = 25
LABEL_THRESHOLD = 0.40  # >40% means label '1'

# Channel names for reference
CHANNEL_NAMES = [
    'AccX', 'AccY', 'AccZ',
    'GyrX', 'GyrY', 'GyrZ',
    'EulerX', 'EulerY', 'EulerZ'
]


def _skewness(arr):
    """Compute skewness using numpy only (vectorized across columns)."""
    n = arr.shape[0]
    if n < 3:
        return np.zeros(arr.shape[1])
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0, ddof=1)
    std = np.where(std == 0, 1.0, std)  # avoid division by zero
    m3 = np.mean(((arr - mean) / std) ** 3, axis=0)
    # Adjusted Fisher-Pearson skewness
    return m3 * (n * n) / ((n - 1) * (n - 2)) if n > 2 else m3


def _kurtosis(arr):
    """Compute excess kurtosis using numpy only (vectorized across columns)."""
    n = arr.shape[0]
    if n < 4:
        return np.zeros(arr.shape[1])
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0, ddof=1)
    std = np.where(std == 0, 1.0, std)
    m4 = np.mean(((arr - mean) / std) ** 4, axis=0)
    # Excess kurtosis (Fisher definition)
    kurt = (m4 * n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))
            - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    return kurt


def _zero_crossing_rate(arr):
    """Compute zero-crossing rate for each column."""
    n = arr.shape[0]
    if n < 2:
        return np.zeros(arr.shape[1])
    signs = np.sign(arr)
    # Forward-fill zeros
    for i in range(1, n):
        mask = signs[i] == 0
        signs[i, mask] = signs[i - 1, mask]
    crossings = np.sum(np.abs(np.diff(signs, axis=0)) > 0, axis=0)
    return crossings / (n - 1)


def extract_windows_from_file(features, labels):
    """
    Apply sliding window to a single file's data and extract features.
    Optimized: builds all windows at once, then computes features vectorized.
    
    Parameters
    ----------
    features : np.ndarray
        Shape (n_samples, 9). Raw feature data from one CSV file.
    labels : np.ndarray
        Shape (n_samples,). Per-sample labels.
    
    Returns
    -------
    window_features : np.ndarray
        Shape (n_windows, 81). Extracted features per window.
    window_labels : np.ndarray
        Shape (n_windows,). Labels per window.
    """
    n_samples, n_channels = features.shape

    # Compute window start indices
    starts = np.arange(0, n_samples - WINDOW_LENGTH + 1, STRIDE)
    n_windows = len(starts)

    if n_windows == 0:
        return np.array([]).reshape(0, n_channels * 9), np.array([])

    # Build all windows at once: shape (n_windows, WINDOW_LENGTH, n_channels)
    idx = starts[:, None] + np.arange(WINDOW_LENGTH)[None, :]
    all_windows = features[idx]  # (n_windows, 50, 9)
    all_label_windows = labels[idx]  # (n_windows, 50)

    # Window labels: '1' if >40% of samples are '1'
    positive_fractions = np.mean(all_label_windows == 1, axis=1)
    window_labels = (positive_fractions > LABEL_THRESHOLD).astype(int)

    # Compute features for all windows at once
    # Each stat is computed per channel across the window axis
    feat_mean = np.mean(all_windows, axis=1)  # (n_windows, 9)
    feat_std = np.std(all_windows, axis=1, ddof=1)  # (n_windows, 9)
    feat_min = np.min(all_windows, axis=1)
    feat_max = np.max(all_windows, axis=1)
    feat_median = np.median(all_windows, axis=1)
    feat_rms = np.sqrt(np.mean(all_windows ** 2, axis=1))

    # Skewness, kurtosis, ZCR need per-window computation
    feat_skew = np.zeros((n_windows, n_channels))
    feat_kurt = np.zeros((n_windows, n_channels))
    feat_zcr = np.zeros((n_windows, n_channels))

    # Process in batches for efficiency
    BATCH_SIZE = 500
    for i in range(0, n_windows, BATCH_SIZE):
        batch = all_windows[i:i + BATCH_SIZE]
        for j, win in enumerate(batch):
            idx_w = i + j
            feat_skew[idx_w] = _skewness(win)
            feat_kurt[idx_w] = _kurtosis(win)
            feat_zcr[idx_w] = _zero_crossing_rate(win)

    # Concatenate all features: 9 stats × 9 channels = 81 features
    # Order: for each channel -> [mean, std, min, max, median, skew, kurt, rms, zcr]
    window_features = np.hstack([
        feat_mean, feat_std, feat_min, feat_max, feat_median,
        feat_skew, feat_kurt, feat_rms, feat_zcr
    ])

    return window_features, window_labels


def extract_all_windows(file_features, file_labels):
    """
    Extract sliding windows from all files in a dataset split.
    
    Parameters
    ----------
    file_features : list of np.ndarray
        Feature arrays, one per CSV file.
    file_labels : list of np.ndarray
        Label arrays, one per CSV file.
    
    Returns
    -------
    X : np.ndarray
        Shape (total_windows, 81). All window feature vectors.
    y : np.ndarray
        Shape (total_windows,). All window labels.
    """
    all_X = []
    all_y = []

    for i, (feat, lbl) in enumerate(zip(file_features, file_labels)):
        win_feat, win_lbl = extract_windows_from_file(feat, lbl)
        if len(win_feat) > 0:
            all_X.append(win_feat)
            all_y.append(win_lbl)
        if (i + 1) % 100 == 0:
            print(f"    Processed {i + 1}/{len(file_features)} files...")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)

    return X, y


def get_feature_names():
    """
    Generate descriptive names for all 81 extracted features.
    
    Returns
    -------
    names : list of str
        Feature names in the format 'ChannelName_StatName'.
    """
    stat_names = [
        'mean', 'std', 'min', 'max', 'median',
        'skew', 'kurtosis', 'rms', 'zcr'
    ]
    names = []
    for ch_name in CHANNEL_NAMES:
        for stat in stat_names:
            names.append(f"{ch_name}_{stat}")
    return names


def print_window_summary(y, label=""):
    """Print class distribution summary for window labels."""
    total = len(y)
    if total == 0:
        print(f"\n  Window Label Distribution ({label}): No windows extracted.")
        return
    pos = int(np.sum(y == 1))
    neg = total - pos
    print(f"\n  Window Label Distribution ({label}):")
    print(f"    Total windows : {total}")
    print(f"    Class '0'     : {neg} ({100*neg/total:.2f}%)")
    print(f"    Class '1'     : {pos} ({100*pos/total:.2f}%)")
