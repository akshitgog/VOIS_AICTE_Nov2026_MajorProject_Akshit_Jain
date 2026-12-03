# Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) — Major Project**  
**Student:** Akshit Jain  

---

## Overview

This project builds an end-to-end machine learning workflow in Google Colab ([`Major_Project_WaterQualityPrediction.ipynb`](./Major_Project_WaterQualityPrediction.ipynb)) to explore physicochemical water quality measurements, handle missing values without data leakage, compare classification models on an imbalanced dataset, and evaluate whether a sample is **Potable (`1`)** or **Non-Potable (`0`)**.

---

## Project Structure

```text
VOIS_AICTE_Nov2026_MajorProject_Akshit_Jain/
├── Major_Project_WaterQualityPrediction.ipynb   # Google Colab / Jupyter notebook (16 cells)
├── water_potability.csv                         # Input dataset (3,276 samples, 10 columns)
├── README.md                                    # Project documentation
└── saved_models/                                # Created automatically when running the notebook
    ├── best_water_potability_pipeline.joblib
    ├── random_forest_balanced_pipeline.joblib
    ├── random_forest_pipeline.joblib
    ├── decision_tree_pipeline.joblib
    ├── logistic_regression_pipeline.joblib
    └── model_comparison.csv
```

---

## Dataset Summary (`water_potability.csv`)

- **Dimensions:** `3,276` rows × `10` columns (`0` exact duplicate rows)
- **Target Variable (`Potability`):**
  - `0` (Non-Potable): `1,998` samples (`60.99%`)
  - `1` (Potable): `1,278` samples (`39.01%`)
- **Missing Values:** `1,265` rows (`38.61%`) contain at least one missing measurement:
  - `Sulfate`: `781` missing (`23.84%`)
  - `ph`: `491` missing (`14.99%`)
  - `Trihalomethanes`: `162` missing (`4.95%`)

| Feature | Description / Property | Non-Null Count | Median |
| :--- | :--- | :---: | :---: |
| `ph` | Acidity / alkalinity (`0.000`–`14.000`) | 2,785 | 7.037 |
| `Hardness` | Capacity of water to precipitate soap (mg/L) | 3,276 | 196.968 |
| `Solids` | Total dissolved solids (ppm) | 3,276 | 20,927.834 |
| `Chloramines` | Amount of chloramines (ppm) | 3,276 | 7.130 |
| `Sulfate` | Amount of sulfates dissolved (mg/L) | 2,495 | 333.074 |
| `Conductivity` | Electrical conductivity of water (μS/cm) | 3,276 | 421.885 |
| `Organic_carbon` | Amount of organic carbon (ppm) | 3,276 | 14.218 |
| `Trihalomethanes` | Amount of trihalomethanes (μg/L) | 3,114 | 66.622 |
| `Turbidity` | Measure of light-emitting property of water (NTU) | 3,276 | 3.955 |

---

## Methodology & Workflow

1. **Explore & Clean:** Inspect column types, summary stats, missingness, duplicates, and class balance. Missing values are intentionally retained until inside scikit-learn pipelines so no test-set statistics leak into imputation.
2. **Exploratory Visualizations:**
   - Target class balance and missing-value percentages
   - Feature distribution KDE plots split by `Potability`
   - Class-wise boxplots showing feature spread, medians, and outliers
   - Annotated correlation heatmap (`Potability` linear correlations range from `-0.0300` to `+0.0337`)
3. **Preparation & Leak-Free Pipelines:**
   - Stratified `80/20` split (`2,620` train / `656` test, `random_state=42`)
   - Every model uses a `Pipeline` with `SimpleImputer(strategy="median")` (and `StandardScaler()` for Logistic Regression)
4. **Model Persistence & Sample Inference:**
   - Saves compressed `.joblib` pipelines and `model_comparison.csv` into `saved_models/`
   - Reloads `best_water_potability_pipeline.joblib` from disk and predicts on complete synthetic, incomplete synthetic (missing `ph` & `Sulfate`), and held-out test water readings

---

## Model Comparison (Held-Out Test Set, `n = 656`)

| Model | Accuracy | Precision (`1`) | Recall (`1`) | F1-Score (`1`) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | `0.6494` | `0.5691` | `0.4180` | **`0.4820`** | **`0.6597`** |
| Decision Tree | `0.5960` | `0.4813` | `0.4531` | `0.4668` | `0.5703` |
| Random Forest | `0.6631` | `0.6378` | `0.3164` | `0.4230` | `0.6566` |
| Logistic Regression | `0.6098` | `0.0000` | `0.0000` | `0.0000` | `0.5481` |

- **Best Model Selection:** `Random Forest (Balanced)` (`n_estimators=300`, `class_weight="balanced"`) achieves the highest Potable F1-score (`0.4820`) and ROC-AUC (`0.6597`).
- **Top Feature Importances (`Random Forest (Balanced)`):** `ph` (`0.1311`), `Sulfate` (`0.1250`), `Hardness` (`0.1202`), `Chloramines` (`0.1162`), and `Solids` (`0.1132`) — with all 9 features falling in a narrow `9.6%–13.1%` range.

---

## How to Run

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/) and upload `Major_Project_WaterQualityPrediction.ipynb`.
2. Click **Runtime → Run all**.
3. When prompted by the **Load Dataset** cell (unless `water_potability.csv` is already placed in `/content/` or `/content/drive/MyDrive/`), upload `water_potability.csv`.

### Option 2: Local Jupyter / VS Code
Ensure Python 3 with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `joblib` is available, keep `water_potability.csv` in the same directory as the notebook, and run all cells.

---

## Key Limitations & Safety Disclaimer

- **High Missingness in Important Features:** `Sulfate` (`23.84%`) and `ph` (`14.99%`) have substantial missing data; median imputation preserves sample size but adds uncertainty.
- **Overlapping Distributions & Modest Predictive Ceiling:** Individual features have near-zero linear correlation with `Potability` and heavily overlapping distributions across classes, limiting test accuracy to `~65–66%`.
- **Missing Biological & Toxic Contaminant Indicators:** Real drinking-water safety requires testing for pathogens (*E. coli*, coliform bacteria), heavy metals (lead, arsenic, mercury), pesticides, and local regulatory thresholds — none of which are included in this dataset.
- **Not Proof of Safety:** Predicting unsafe water as potable (a False Positive) carries real public-health risk. These models are strictly for exploratory data analysis and early screening and **cannot replace certified laboratory water testing**.
