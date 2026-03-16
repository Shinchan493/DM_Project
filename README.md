# Time-Series Binary Classification Pipeline

## Project Overview

A modular Python pipeline for binary classification of time-series IMU sensor data (100 Hz sampling rate). The dataset contains accelerometer, gyroscope, and Euler angle readings with highly imbalanced labels (fall detection). The pipeline compares 4 supervised classifiers with and without data balancing.

---

## Decisions and Assumptions

### 1. Data Interpretation

| Decision | Rationale |
|---|---|
| **First 2 columns skipped** (TimeStamp, FrameCounter) | These are metadata, not sensor features — stated in the problem description |
| **9 features used** (AccX, AccY, AccZ, GyrX, GyrY, GyrZ, EulerX, EulerY, EulerZ) | Columns 3–11 are the actual sensor readings |
| **FallCheck (last column)** is the binary label | Class 0 = normal, Class 1 = fall/anomaly event |

### 2. Sliding Window Configuration

| Parameter | Value | Rationale |
|---|---|---|
| **Window length** | 50 samples | As specified in the problem (at 100 Hz, this = 0.5 seconds) |
| **Overlap** | 50% (stride = 25) | As specified; captures transitions between classes |
| **Label threshold** | >40% of samples = '1' | As specified; a window is labelled '1' if more than 40% of its individual samples are labelled '1' |
| **File-level windowing** | Windows do not span across files | Each CSV file represents a distinct recording; mixing data across files would introduce discontinuities |

### 3. Feature Extraction (81 features per window)

For each of the 9 sensor channels, 9 statistical features are computed:

- **Mean** — central tendency
- **Standard Deviation** — variability/spread
- **Min / Max** — range of signal values
- **Median** — robust central tendency
- **Skewness** — asymmetry of distribution
- **Kurtosis** — tail heaviness / peakedness
- **RMS (Root Mean Square)** — signal energy/power
- **Zero-Crossing Rate** — frequency of sign changes (captures oscillatory behavior)

**Rationale**: These time-domain statistical features are standard for IMU-based activity recognition. They capture both the magnitude and dynamics of sensor signals within each window without requiring frequency-domain transforms, keeping computation efficient.

### 4. Data Imbalance Handling

| Decision | Rationale |
|---|---|
| **Method: NearMiss-3 undersampling** | Reduces majority class while preserving ALL minority class samples (satisfies the constraint: no removal or upsampling of class '1') |
| **Why NearMiss-3** (not NearMiss-1 or 2) | NearMiss-3 selects majority samples that are closest to their nearest minority neighbors, preserving the most informative boundary majority samples and discarding easy-to-classify ones. This results in a harder but more discriminative training set |
| **Fallback: RandomUnderSampler** | If NearMiss is too slow due to dataset size, random undersampling is used as a fallback |
| **No SMOTE/oversampling** | Explicitly prohibited by the problem constraints ("minority class should not be up-sampled") |
| **No minority removal** | Explicitly prohibited ("any of the minority class data should not be removed") |

### 5. Classifier Selection

| Classifier | Type | Why Chosen |
|---|---|---|
| **Random Forest** | Ensemble (Bagging) | Robust to overfitting, handles high-dimensional features well, provides feature importance |
| **XGBoost** | Ensemble (Boosting) | State-of-the-art for tabular data, sequential correction of errors, regularization built-in |
| **SVM (RBF kernel)** | Shallow (Margin-based) | Effective for moderate-size datasets, good generalization via maximum margin principle |
| **K-Nearest Neighbors** | Shallow (Instance-based) | Non-parametric, no training phase assumption, complements model-based approaches |

**Rationale for diversity**: Two ensemble methods (bagging + boosting) and two shallow methods (margin-based + instance-based) provide a comprehensive comparative analysis across different learning paradigms.

### 6. Hyperparameter Tuning

| Decision | Details |
|---|---|
| **Method** | RandomizedSearchCV (n_iter=8 random parameter combinations) |
| **Cross-validation** | Stratified 5-Fold (preserves class proportions in each fold) |
| **Scoring metric** | F1 Score (appropriate for imbalanced data) |
| **Preprocessing** | StandardScaler in Pipeline (ensures no data leakage during CV) |
| **Parallelization** | `n_jobs=-1` (uses all CPU cores) |
| **Why RandomizedSearchCV** | With ~45K training windows, exhaustive GridSearchCV is too slow especially for SVM. RandomizedSearchCV samples a fixed number of parameter combinations, providing a good balance of tuning quality and runtime |

### 7. Train/Test Split

| Decision | Rationale |
|---|---|
| **Used provided split** | `Sample_Training/` for training, `Sample_Test/` for testing; the problem specifies a sample split |
| **Test set has 6 folders** | SA21, SA23, SA24, SA26, SA30, SA33 — as provided in the dataset |
| **No re-splitting** | The problem states each group will use specific folders; we respect the given split |

### 8. Evaluation Metrics

All metrics are computed from the raw confusion matrix on the **test set**:
- **TP, TN, FP, FN** — raw counts from the confusion matrix
- **F1 Score** — harmonic mean of precision and recall (suitable for imbalanced data)
- **Balanced Accuracy** — average of recall per class (accounts for class imbalance)

---

## Project Structure

```
Assignment/
├── main.py                 # Main pipeline orchestrator
├── data_loader.py          # CSV data loading from folder structure
├── feature_extraction.py   # Sliding window + statistical feature extraction
├── data_balancing.py       # NearMiss-3 undersampling
├── classifiers.py          # 4 classifiers with hyperparameter tuning
├── evaluation.py           # Metrics computation and formatted output
├── README.md               # This file
└── DataSet/
    ├── Sample_Training/    # 25 subject folders for training
    └── Sample_Test/        # 6 subject folders for testing
```

---

## How to Run

### Prerequisites

```bash
pip install numpy pandas scikit-learn xgboost imbalanced-learn scipy
```

### Execute

```bash
cd "c:\Users\BIT\College\Semester-6\Data Mining\Assignment"
python main.py
```

### Expected Output

1. Dataset loading summary (file counts, class distributions)
2. Window extraction summary (window counts, class distributions)
3. Classification results WITHOUT balancing (TP, TN, FP, FN, F1, Balanced Accuracy per classifier)
4. Data balancing summary (before/after class counts)
5. Classification results WITH balancing
6. Final comparative summary table

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| numpy | ≥1.21 | Numerical computation |
| pandas | ≥1.3 | CSV file loading |
| scikit-learn | ≥1.0 | Classifiers, CV, metrics, preprocessing |
| xgboost | ≥1.5 | XGBoost classifier |
| imbalanced-learn | ≥0.9 | NearMiss undersampling |
| scipy | ≥1.7 | Statistical feature computation (skew, kurtosis) |
