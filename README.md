# Cuisine Classification

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A multi-class machine learning classifier that predicts a restaurant's primary cuisine from its location, cost, and service features. Developed as **Task 3** of the **Machine Learning Internship at Cognifyz Technologies**.

**Author:** Inapanuri Aajesh Babu — [GitHub Profile](https://github.com/aajesh-cloud)

---

## Project Overview

Knowing what kind of cuisine a restaurant serves — from attributes like city, coordinates, cost, and service options — has practical value for food delivery platforms and market analysis. This project builds and compares three classification models to predict a restaurant's primary cuisine across 49 classes, then optimizes the best performer with hyperparameter tuning.

## Problem Statement

Given restaurant attributes (country code, city, coordinates, average cost for two, currency, table booking, online delivery, delivering now, price range) — without the cuisine itself — predict the restaurant's primary cuisine category.

## Objectives

- Clean and preprocess the restaurant dataset for classification
- Handle severe class imbalance (49 classes, many rare)
- Encode the multi-class target with `LabelEncoder`
- Train and compare Logistic Regression, Decision Tree, and Random Forest classifiers
- Evaluate with accuracy, weighted precision/recall/F1, macro F1, and per-class reports
- Optimize the best model with `RandomizedSearchCV`
- Save trained models and the label encoder for reuse

## Technologies and Libraries

| Library | Purpose |
|---|---|
| pandas | Data handling |
| numpy | Numerical operations |
| matplotlib | Visualization |
| seaborn | Visualization |
| scikit-learn | Models, preprocessing, tuning, evaluation |
| joblib | Model persistence |

## Dataset Information

- **Source:** Restaurant dataset provided by Cognifyz Technologies
- **Original shape:** 9,551 rows × 21 columns
- **Feature dataset:** 9,542 rows × 10 features
- **Target:** primary cuisine — 49 classes after grouping rare categories (< 10 samples merged into "Other", 71 rare cuisines grouped)
- **Features (10):** Country Code, City, Longitude, Latitude, Average Cost for two, Currency, Has Table booking, Has Online delivery, Is delivering now, Price range

## Methodology and Workflow

1. **EDA** — cuisine distribution, class imbalance analysis
2. **Target engineering** — extract primary cuisine, group rare cuisines (< 10 samples) into "Other" → 49 classes
3. **Preprocessing** — `ColumnTransformer`: median imputation + `StandardScaler` for numerical, most-frequent imputation + `OneHotEncoder` for categorical
4. **Target encoding** — `LabelEncoder`
5. **Train/test split** — 80/20, stratified
6. **Model training** — Logistic Regression, Decision Tree, Random Forest (all with class weighting)
7. **Evaluation** — accuracy, weighted and macro F1, classification reports, confusion matrix, per-cuisine F1
8. **Optimization** — `RandomizedSearchCV` (6 iterations, 3-fold StratifiedKFold, macro F1 scoring)
9. **Model persistence** — pipelines and label encoder saved with `joblib`

## Algorithms and Models

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.0555 | 0.2192 | 0.0555 | 0.0419 | — |
| Decision Tree | 0.2179 | 0.2243 | 0.2179 | 0.2204 | — |
| **Random Forest (original)** | **0.2624** | **0.2375** | **0.2624** | **0.2470** | 0.1035 |
| Random Forest (optimized) | 0.2038 | 0.2714 | 0.2038 | 0.2209 | **0.1373** |

**Random Forest** was the best model by weighted metrics. Hyperparameter optimization (best params: `n_estimators=150`, `min_samples_leaf=2`, `max_features='sqrt'`, `class_weight='balanced'`) improved the macro F1 from 0.1035 to 0.1373, trading some weighted accuracy for better minority-class performance.

**Key challenge — class imbalance:** with 49 classes and North Indian dominating (2,992 of 9,542 samples), overall accuracy is a weak metric. This is documented honestly in the notebook's challenge analysis section.

## Installation

```bash
git clone https://github.com/aajesh-cloud/Cognifyz-Cuisine-Classification.git
cd Cognifyz-Cuisine-Classification
pip install -r requirements.txt
```

## How to Run

Open the notebook in Jupyter or Google Colab:

```bash
jupyter notebook notebooks/Task_3_Cuisine_Classification.ipynb
```

Run cells in order. If the dataset is not present locally, upload the original Cognifyz dataset when prompted (the original notebook uses a Colab upload widget; replace it with `pd.read_csv(...)` to run locally).

## Project Structure

```
Cognifyz-Cuisine-Classification/
├── notebooks/
│   └── Task_3_Cuisine_Classification.ipynb     # Full analysis, modeling, tuning
├── data/
│   └── Task3_Cuisine_Classification_Predictions.csv  # Test-set predictions (actual vs predicted)
├── models/
│   └── Task3_Saved_Models/                     # Saved artifacts (excluded via .gitignore due to size)
├── Task3_Final_Report.pdf                      # Project report
├── requirements.txt
├── .gitignore
└── README.md
```

Note: trained model pickles (~850 MB total) are excluded via `.gitignore` — regenerate them by running the notebook.

## Future Improvements

- Feature engineering from restaurant name (TF-IDF on names)
- Class rebalancing with SMOTE or undersampling
- Neural network classifier for the multi-class problem
- Better rare-class handling (hierarchical classification)
- Deploy as a web app (Streamlit/Flask)

---

*This project was completed as part of the Machine Learning Internship at Cognifyz Technologies.*
