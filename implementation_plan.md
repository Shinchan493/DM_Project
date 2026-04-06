# Time Series Classification Pipeline — Implementation Plan

**GitHub Repository:** [https://github.com/Shinchan493/DM_Project](https://github.com/Shinchan493/DM_Project)

Binary classification of time-series IMU sensor data (100 Hz) with class imbalance handling, sliding window feature extraction, and comparative analysis using 4 supervised classifiers.

## Proposed Changes

### Project Structure

All code will be placed in `c:\Users\BIT\Desktop\DM Project\Data-Mining-Assignment\`:

```
Assignment/
├── data_loader.py          # [NEW] Load CSV files from folder structure
├── feature_extraction.py   # [NEW] Sliding window + statistical feature computation
├── data_balancing.py       # [NEW] Transition-based (+/-2s) undersampling
├── classifiers.py          # [NEW] 4 classifiers with hyperparameter tuning
├── evaluation.py           # [NEW] Metrics: TP, TN, FP, FN, F1, balanced accuracy
├── main.py                 # [NEW] Main orchestrator pipeline
├── README.md               # [NEW] Decisions, assumptions, and instructions
└── DataSet/                # Existing dataset
```

---

### Module Details

#### [NEW] `data_loader.py`
- Reads all CSVs from a given folder path (recursive across subfolders like SA06, SA07...)
- Skips first 2 columns (TimeStamp, FrameCounter), uses columns 3–11 as features, column 12 (FallCheck) as label
- Returns a single concatenated DataFrame per split

#### [NEW] `feature_extraction.py`
- **Sliding window**: window length = 50 samples, stride = 25 (50% overlap)
- **Window labelling**: label = 1 if >40% of samples in the window are labelled 1, else 0
- **Feature extraction per window**: For each of the 9 sensor channels, compute:
  - Mean, Std, Min, Max, Median, Skewness, Kurtosis, RMS, Zero-crossing rate
  - → 9 channels × 9 stats = 81 features per window

#### [NEW] `data_balancing.py`
- **Constraint**: Cannot remove minority class ('1') rows and cannot upsample them
- **Approach**: Use **Transition-based** (undersampling of majority class) — it selects majority samples within ±2 seconds (±8 windows) of nearest minority samples. This targets the boundary transitions right before/after the minority event, disregarding continuous majority periods.

#### [NEW] `classifiers.py`
Four supervised classifiers chosen for diversity:

| Classifier | Type | Rationale |
|---|---|---|
| Random Forest | Ensemble (bagging) | Robust, handles high-dim features well |
| XGBoost | Ensemble (boosting) | State-of-the-art for tabular data |
| SVM (RBF kernel) | Shallow | Good for moderate-size datasets, effective margin-based |
| K-Nearest Neighbors | Shallow | Instance-based, complements model-based methods |

Each uses **Stratified K-Fold CV (k=5)** with **GridSearchCV** for hyperparameter tuning.

#### [NEW] `evaluation.py`
- Computes from confusion matrix: TP, TN, FP, FN
- Computes F1 score and balanced accuracy
- Formatted output for comparison tables

#### [NEW] `main.py`
Pipeline flow:
1. Load training and test data
2. Apply sliding window → extract features → label windows
3. **Run 1**: Train & evaluate all 4 classifiers WITHOUT balancing
4. Apply Transition-based undersampling (+/- 2s) to training data
5. **Run 2**: Train & evaluate all 4 classifiers WITH balancing
6. Print comparative results table

#### [NEW] `README.md`
Documents all decisions and assumptions.

---

## Verification Plan

### Automated Tests
Run the pipeline end-to-end:
```bash
python main.py
```
This should:
1. Load data from all training/test folders without errors
2. Print class distribution before and after balancing
3. Print a results table for all 4 classifiers (with and without balancing) showing TP, TN, FP, FN, F1, and balanced accuracy
4. Complete within a reasonable time (~5–15 minutes depending on dataset size)
