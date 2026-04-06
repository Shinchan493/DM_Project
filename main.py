"""
main.py
-------
Main orchestrator for the time-series classification pipeline.

Pipeline Flow:
  1. Load training and test data from CSV files
  2. Apply sliding window feature extraction
  3. Run 1: Train & evaluate 4 classifiers WITHOUT balancing
  4. Apply NearMiss-3 undersampling to training data
  5. Run 2: Train & evaluate 4 classifiers WITH balancing
  6. Print comparative results
  7. Save results to results_report.txt and results_summary.csv
"""

import os
import sys
import time
import csv
import warnings
import numpy as np
from datetime import datetime

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings('ignore')

# Import project modules
from data_loader import load_dataset, print_dataset_summary
from feature_extraction import (
    extract_all_windows, print_window_summary, get_feature_names
)
from data_balancing import apply_transition_undersampling, print_balance_summary
from classifiers import get_classifier_configs, train_and_evaluate
from evaluation import (
    compute_metrics, print_comparison_table, print_detailed_results
)


def save_results_to_files(base_dir, metrics_no_balance, metrics_balanced,
                          results_no_balance, results_balanced,
                          y_train, y_test, y_train_balanced,
                          balance_method, elapsed):
    """
    Save all results to a text report and a CSV summary file.

    Outputs:
      - results_report.txt : Full formatted report with confusion matrices
      - results_summary.csv : Tabular results for easy import/comparison
    """
    report_path = os.path.join(base_dir, "results_report.txt")
    csv_path = os.path.join(base_dir, "results_summary.csv")

    train_total = len(y_train)
    train_pos = int(np.sum(y_train == 1))
    test_total = len(y_test)
    test_pos = int(np.sum(y_test == 1))
    bal_total = len(y_train_balanced)
    bal_pos = int(np.sum(y_train_balanced == 1))

    # ---- Text Report ----
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("  TIME-SERIES BINARY CLASSIFICATION — RESULTS REPORT\n")
        f.write(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        f.write("DATASET SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Training windows : {train_total} "
                f"(Class 0: {train_total - train_pos}, Class 1: {train_pos})\n")
        f.write(f"  Test windows     : {test_total} "
                f"(Class 0: {test_total - test_pos}, Class 1: {test_pos})\n\n")

        f.write(f"DATA BALANCING: {balance_method}\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Before: Class 0 = {train_total - train_pos}, "
                f"Class 1 = {train_pos} "
                f"(ratio {(train_total - train_pos)/max(train_pos,1):.2f}:1)\n")
        f.write(f"  After : Class 0 = {bal_total - bal_pos}, "
                f"Class 1 = {bal_pos} "
                f"(ratio {(bal_total - bal_pos)/max(bal_pos,1):.2f}:1)\n\n")

        header = (f"  {'Classifier':<20} {'TP':>6} {'TN':>6} {'FP':>6} "
                  f"{'FN':>6} {'F1':>8} {'Bal.Acc':>8}\n")

        for scenario, metrics, results in [
            ("WITHOUT Data Balancing", metrics_no_balance, results_no_balance),
            ("WITH Data Balancing", metrics_balanced, results_balanced),
        ]:
            f.write("=" * 80 + "\n")
            f.write(f"  RESULTS: {scenario}\n")
            f.write("=" * 80 + "\n\n")
            f.write(header)
            f.write(f"  {'-' * 72}\n")
            for name, m in metrics.items():
                f.write(f"  {name:<20} {m['TP']:>6} {m['TN']:>6} {m['FP']:>6} "
                        f"{m['FN']:>6} {m['F1 Score']:>8.4f} "
                        f"{m['Balanced Accuracy']:>8.4f}\n")
            f.write("\n")
            for name, m in metrics.items():
                f.write(f"\n  {name}\n  {'-' * 40}\n")
                f.write(f"  TP: {m['TP']}  TN: {m['TN']}  "
                        f"FP: {m['FP']}  FN: {m['FN']}\n")
                f.write(f"  F1 Score: {m['F1 Score']}  "
                        f"Balanced Accuracy: {m['Balanced Accuracy']}\n")
                f.write(f"  Best Params: {results[name]['best_params']}\n")
                f.write(f"  CV F1 Score: {results[name]['cv_score']:.4f}\n")
                f.write(f"  Confusion Matrix:\n")
                f.write(f"    Predicted ->   0      1\n")
                f.write(f"    Actual 0   [{m['TN']:>5}  {m['FP']:>5}]\n")
                f.write(f"    Actual 1   [{m['FN']:>5}  {m['TP']:>5}]\n")
            f.write("\n")

        # Comparative
        f.write("#" * 80 + "\n  COMPARATIVE SUMMARY\n" + "#" * 80 + "\n\n")
        f.write(f"  {'Classifier':<20} {'--- Without Balancing ---':>30} "
                f"{'--- With Balancing ---':>30}\n")
        f.write(f"  {'':<20} {'F1':>10} {'Bal.Acc':>10} {'  |':>5} "
                f"{'F1':>10} {'Bal.Acc':>10}\n")
        f.write(f"  {'-' * 75}\n")
        for name in metrics_no_balance:
            mnb = metrics_no_balance[name]
            mb = metrics_balanced[name]
            f.write(f"  {name:<20} {mnb['F1 Score']:>10.4f} "
                    f"{mnb['Balanced Accuracy']:>10.4f}   |  "
                    f"{mb['F1 Score']:>10.4f} {mb['Balanced Accuracy']:>10.4f}\n")
        f.write(f"\n  Total execution time: {elapsed:.1f}s ({elapsed/60:.1f} min)\n")

    # ---- CSV Summary ----
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Classifier', 'Scenario', 'TP', 'TN', 'FP', 'FN',
                         'F1_Score', 'Balanced_Accuracy', 'Best_CV_F1',
                         'Best_Parameters'])
        for scenario, metrics, results in [
            ("Without Balancing", metrics_no_balance, results_no_balance),
            ("With Balancing", metrics_balanced, results_balanced),
        ]:
            for name, m in metrics.items():
                writer.writerow([
                    name, scenario,
                    m['TP'], m['TN'], m['FP'], m['FN'],
                    m['F1 Score'], m['Balanced Accuracy'],
                    f"{results[name]['cv_score']:.4f}",
                    str(results[name]['best_params'])
                ])

    print(f"\n  Results saved to:")
    print(f"    - {report_path}")
    print(f"    - {csv_path}")


def main():
    """Run the complete classification pipeline."""
    start_time = time.time()

    # ---------------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    TRAIN_PATH = os.path.join(BASE_DIR, "DataSet", "Sample_Training")
    TEST_PATH = os.path.join(BASE_DIR, "DataSet", "Sample_Test")

    print("=" * 80, flush=True)
    print("  TIME-SERIES BINARY CLASSIFICATION PIPELINE", flush=True)
    print("  Sampling Rate: 100 Hz | Window: 50 samples | Overlap: 50%", flush=True)
    print("=" * 80, flush=True)

    # ---------------------------------------------------------------
    # Step 1: Load Data
    # ---------------------------------------------------------------
    print("\n[STEP 1] Loading dataset...", flush=True)

    train_features, train_labels, train_names = load_dataset(TRAIN_PATH)
    print_dataset_summary(train_labels, train_names, "Training Set (Raw)")

    test_features, test_labels, test_names = load_dataset(TEST_PATH)
    print_dataset_summary(test_labels, test_names, "Test Set (Raw)")

    # ---------------------------------------------------------------
    # Step 2: Sliding Window Feature Extraction
    # ---------------------------------------------------------------
    print("\n[STEP 2] Applying sliding window feature extraction...", flush=True)
    print(f"  Window length : 50 samples", flush=True)
    print(f"  Stride        : 25 samples (50% overlap)", flush=True)
    print(f"  Label rule    : '1' if >40% of window samples are '1'", flush=True)

    X_train, y_train = extract_all_windows(train_features, train_labels)
    print_window_summary(y_train, "Training Windows")

    X_test, y_test = extract_all_windows(test_features, test_labels)
    print_window_summary(y_test, "Test Windows")

    print(f"\n  Feature vector size: {X_train.shape[1]} features per window")
    print(f"  Feature names: {get_feature_names()[:5]}... "
          f"(showing first 5 of {len(get_feature_names())})")

    # Check for NaN/Inf values and handle them
    if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
        print("  WARNING: NaN/Inf detected in training features. Replacing...")
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(np.isnan(X_test)) or np.any(np.isinf(X_test)):
        print("  WARNING: NaN/Inf detected in test features. Replacing...")
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    # ---------------------------------------------------------------
    # Step 3: Classification WITHOUT Balancing
    # ---------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("[STEP 3] Classification WITHOUT data balancing", flush=True)
    print("=" * 80, flush=True)

    configs = get_classifier_configs()
    results_no_balance = train_and_evaluate(
        X_train, y_train, X_test, y_test, configs
    )

    metrics_no_balance = {}
    for clf_name, result in results_no_balance.items():
        metrics_no_balance[clf_name] = compute_metrics(y_test, result['y_pred'])

    print_comparison_table(metrics_no_balance, "WITHOUT Data Balancing")
    print_detailed_results(metrics_no_balance, "WITHOUT Data Balancing")

    # ---------------------------------------------------------------
    # Step 4: Apply Data Balancing (Transition-based)
    # ---------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("[STEP 4] Applying data balancing technique", flush=True)
    print("=" * 80, flush=True)

    X_train_balanced, y_train_balanced, method_name = \
        apply_transition_undersampling(X_train, y_train)

    print_balance_summary(y_train, y_train_balanced, method_name)

    # ---------------------------------------------------------------
    # Step 5: Classification WITH Balancing
    # ---------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("[STEP 5] Classification WITH data balancing", flush=True)
    print("=" * 80, flush=True)

    configs_balanced = get_classifier_configs()
    results_balanced = train_and_evaluate(
        X_train_balanced, y_train_balanced, X_test, y_test, configs_balanced
    )

    metrics_balanced = {}
    for clf_name, result in results_balanced.items():
        metrics_balanced[clf_name] = compute_metrics(y_test, result['y_pred'])

    print_comparison_table(metrics_balanced, "WITH Data Balancing")
    print_detailed_results(metrics_balanced, "WITH Data Balancing")

    # ---------------------------------------------------------------
    # Step 6: Final Comparative Summary
    # ---------------------------------------------------------------
    print("\n" + "#" * 80)
    print("  FINAL COMPARATIVE SUMMARY")
    print("#" * 80)

    print(f"\n  {'Classifier':<20} {'--- Without Balancing ---':>30} "
          f"{'--- With Balancing ---':>30}")
    print(f"  {'':<20} {'F1':>10} {'Bal.Acc':>10} {'  |':>5} "
          f"{'F1':>10} {'Bal.Acc':>10}")
    print(f"  {'-'*75}")

    for clf_name in metrics_no_balance:
        m_nb = metrics_no_balance[clf_name]
        m_b = metrics_balanced[clf_name]
        print(f"  {clf_name:<20} "
              f"{m_nb['F1 Score']:>10.4f} {m_nb['Balanced Accuracy']:>10.4f} "
              f"{'  |':>5} "
              f"{m_b['F1 Score']:>10.4f} {m_b['Balanced Accuracy']:>10.4f}")

    elapsed = time.time() - start_time
    print(f"\n  Total execution time: {elapsed:.1f} seconds ({elapsed/60:.1f} min)")

    # ---------------------------------------------------------------
    # Step 7: Save Results to Files
    # ---------------------------------------------------------------
    save_results_to_files(
        BASE_DIR, metrics_no_balance, metrics_balanced,
        results_no_balance, results_balanced,
        y_train, y_test, y_train_balanced, method_name, elapsed
    )

    # --- Print Final Report to Console ---
    report_path = os.path.join(BASE_DIR, "results_report.txt")
    if os.path.exists(report_path):
        print("\n\n" + "*" * 80)
        print("  FULL RESULTS REPORT (From File)")
        print("*" * 80 + "\n")
        with open(report_path, "r", encoding="utf-8") as f:
            print(f.read())

    print("\n" + "=" * 80)
    print("  Pipeline completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
