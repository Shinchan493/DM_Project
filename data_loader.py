"""
data_loader.py
--------------
Module for loading CSV sensor data from the dataset folder structure.

Each CSV has columns:
  TimeStamp(s), FrameCounter, AccX, AccY, AccZ, GyrX, GyrY, GyrZ,
  EulerX, EulerY, EulerZ, FallCheck

First 2 columns are skipped (not features).
Columns 3-11 (AccX..EulerZ) are the 9 features.
Column 12 (FallCheck) is the binary label (0 or 1).
"""

import os
import pandas as pd
import numpy as np


# Column names as they appear in the CSV header
FEATURE_COLUMNS = [
    'AccX', 'AccY', 'AccZ',
    'GyrX', 'GyrY', 'GyrZ',
    'EulerX', 'EulerY', 'EulerZ'
]
LABEL_COLUMN = 'FallCheck'
SKIP_COLUMNS = ['TimeStamp(s)', 'FrameCounter']


def load_single_csv(filepath):
    """
    Load a single CSV file and return features (DataFrame) and labels (Series).
    
    Parameters
    ----------
    filepath : str
        Absolute path to the CSV file.
    
    Returns
    -------
    features : pd.DataFrame
        DataFrame with 9 feature columns.
    labels : pd.Series
        Series with binary labels (0 or 1).
    """
    df = pd.read_csv(filepath)
    features = df[FEATURE_COLUMNS].copy()
    labels = df[LABEL_COLUMN].astype(int).copy()
    return features, labels


def load_folder(folder_path):
    """
    Load all CSV files from a single subject folder (e.g., SA06/).
    Returns concatenated features and labels with a file-level grouping index.
    
    Parameters
    ----------
    folder_path : str
        Path to a subject folder containing CSV files.
    
    Returns
    -------
    all_features : list of np.ndarray
        List of feature arrays, one per CSV file.
    all_labels : list of np.ndarray
        List of label arrays, one per CSV file.
    filenames : list of str
        Corresponding file names.
    """
    all_features = []
    all_labels = []
    filenames = []

    csv_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])

    for csv_file in csv_files:
        filepath = os.path.join(folder_path, csv_file)
        features, labels = load_single_csv(filepath)
        all_features.append(features.values)
        all_labels.append(labels.values)
        filenames.append(csv_file)

    return all_features, all_labels, filenames


def load_dataset(base_path):
    """
    Load all CSV data from a dataset split folder (e.g., Sample_Training/).
    Iterates over all subject subfolders (SA06, SA07, ...).
    
    Parameters
    ----------
    base_path : str
        Path to the split folder (e.g., DataSet/Sample_Training).
    
    Returns
    -------
    file_features : list of np.ndarray
        List of feature arrays, one per CSV file across all subjects.
    file_labels : list of np.ndarray
        List of label arrays, one per CSV file across all subjects.
    file_names : list of str
        List of descriptive identifiers (SubjectFolder/FileName).
    """
    file_features = []
    file_labels = []
    file_names = []

    subject_folders = sorted([
        d for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d))
    ])

    for subject in subject_folders:
        subject_path = os.path.join(base_path, subject)
        features_list, labels_list, names = load_folder(subject_path)

        for feat, lbl, name in zip(features_list, labels_list, names):
            file_features.append(feat)
            file_labels.append(lbl)
            file_names.append(f"{subject}/{name}")

    return file_features, file_labels, file_names


def print_dataset_summary(file_labels, file_names, split_name="Dataset"):
    """
    Print a summary of class distribution for a loaded dataset.
    
    Parameters
    ----------
    file_labels : list of np.ndarray
        Label arrays per file.
    file_names : list of str
        Corresponding file identifiers.
    split_name : str
        Name of the dataset split for display.
    """
    total_samples = 0
    total_positive = 0
    files_with_positive = 0

    for labels, name in zip(file_labels, file_names):
        n = len(labels)
        pos = int(np.sum(labels == 1))
        total_samples += n
        total_positive += pos
        if pos > 0:
            files_with_positive += 1

    total_negative = total_samples - total_positive
    print(f"\n{'='*60}")
    print(f"  {split_name} Summary")
    print(f"{'='*60}")
    print(f"  Total files         : {len(file_labels)}")
    print(f"  Files with class '1': {files_with_positive}")
    print(f"  Total samples       : {total_samples}")
    print(f"  Class '0' (majority): {total_negative} "
          f"({100*total_negative/total_samples:.2f}%)")
    print(f"  Class '1' (minority): {total_positive} "
          f"({100*total_positive/total_samples:.2f}%)")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Quick test
    import sys
    base = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base, "DataSet", "Sample_Training")
    test_path = os.path.join(base, "DataSet", "Sample_Test")

    train_feats, train_lbls, train_names = load_dataset(train_path)
    print_dataset_summary(train_lbls, train_names, "Training Set")

    test_feats, test_lbls, test_names = load_dataset(test_path)
    print_dataset_summary(test_lbls, test_names, "Test Set")
