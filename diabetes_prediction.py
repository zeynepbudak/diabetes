"""
Diabetes Prediction with Feature Engineering
============================================

Predicts whether a woman has diabetes from routine health measurements
(Pima Indians Diabetes dataset).

Steps
    1. Exploratory data analysis (optional, --eda)
    2. Zeros that are physically impossible (e.g. glucose = 0) are set to missing
    3. Feature engineering: clinical categories and interactions
    4. Models with and without the new features, compared with cross-validation
       on the training set and evaluated once on a held-out test set.
       Imputation, outlier capping and scaling are learned on the training data only.

Usage:
    python diabetes_prediction.py --data data/diabetes.csv
    python diabetes_prediction.py --data data/diabetes.csv --eda
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", None)

SEED = 42
TARGET = "Outcome"
# A value of 0 is impossible for these measurements, so it means "not measured".
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


# -----------------------------------------------------------------------------
# 1. Data and exploration
# -----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0, np.nan)
    return df


def explore(df, output):
    print(f"Rows: {len(df)}, diabetes rate: {df[TARGET].mean():.1%}\n")
    print("Missing values (zeros recoded as missing):")
    print(df.isna().sum()[df.isna().sum() > 0].to_string(), "\n")
    print("Mean of each variable by outcome:")
    print(df.groupby(TARGET).mean().T.round(2), "\n")
    print("Diabetes rate when a value is missing vs present:")
    for col in ["SkinThickness", "Insulin"]:
        rate = df.groupby(df[col].isna())[TARGET].mean().rename({False: "present", True: "missing"})
        print(f"  {col:<14} {rate.round(3).to_dict()}")

    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df.corr()
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(output / "correlation_matrix.png", dpi=120)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2. Feature engineering
# -----------------------------------------------------------------------------
def add_features(df):
    """Clinical categories and interactions. Uses fixed medical cut-offs only,
    so nothing is learned from the data and it can run before the split."""
    df = df.copy()
    senior = (df["Age"] >= 50).astype(int)
    df["senior"] = senior
    # BMI categories (WHO): underweight < 18.5, healthy 18.5-25, overweight 25-30, obese >= 30
    df["bmi_overweight"] = df["BMI"].between(25, 30, inclusive="left").astype(int)
    df["bmi_obese"] = (df["BMI"] >= 30).astype(int)
    # Glucose categories (2-hour oral glucose tolerance test): prediabetes 140-199, diabetes >= 200
    df["glucose_prediabetes"] = df["Glucose"].between(140, 200, inclusive="left").astype(int)
    df["glucose_high"] = (df["Glucose"] >= 200).astype(int)
    df["insulin_normal"] = df["Insulin"].between(16, 166).astype(int)
    df["obese_senior"] = df["bmi_obese"] * senior
    df["glucose_x_insulin"] = df["Glucose"] * df["Insulin"]
    df["glucose_x_pregnancies"] = df["Glucose"] * (1 + df["Pregnancies"])
    # Missing measurements can carry information (e.g. the test was not ordered).
    df["insulin_missing"] = df["Insulin"].isna().astype(int)
    df["skin_missing"] = df["SkinThickness"].isna().astype(int)
    return df


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Cap values outside q1/q3 +/- 1.5 x the range between them (limits learned on training data)."""

    def __init__(self, q1=0.05, q3=0.95):
        self.q1, self.q3 = q1, q3

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        low, high = np.nanquantile(X, self.q1, axis=0), np.nanquantile(X, self.q3, axis=0)
        spread = high - low
        self.lower_, self.upper_ = low - 1.5 * spread, high + 1.5 * spread
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


# -----------------------------------------------------------------------------
# 3. Models
# -----------------------------------------------------------------------------
def models():
    def pipeline(model):
        return make_pipeline(SimpleImputer(strategy="median"), OutlierCapper(), StandardScaler(), model)
    return {
        "Logistic Regression": pipeline(LogisticRegression(max_iter=1000)),
        "Random Forest": pipeline(RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=SEED)),
    }


def test_scores(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "ROC AUC": roc_auc_score(y_true, prob),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
    }


def main():
    parser = argparse.ArgumentParser(description="Diabetes prediction")
    parser.add_argument("--data", default="data/diabetes.csv", help="Path to the input CSV")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--eda", action="store_true", help="Print the exploratory analysis")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)
    df = load_data(args.data)
    if args.eda:
        explore(df, output)

    data = add_features(df)
    base_features = [c for c in df.columns if c != TARGET]
    all_features = [c for c in data.columns if c != TARGET]
    train, test = train_test_split(data, test_size=0.25, stratify=data[TARGET], random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    print("5-fold CV ROC AUC on the training set:")
    for feature_set, columns in [("original", base_features), ("with new features", all_features)]:
        for name, model in models().items():
            label = f"{name} ({feature_set})"
            auc = cross_val_score(model, train[columns], train[TARGET], cv=cv, scoring="roc_auc")
            print(f"  {label:<45} {auc.mean():.3f} (± {auc.std():.3f})")
            fitted[label] = (model.fit(train[columns], train[TARGET]), columns)
            results[label] = test_scores(test[TARGET], fitted[label][0].predict_proba(test[columns])[:, 1])

    results = pd.DataFrame(results).T.round(3)
    print(f"\nTest set performance ({len(test)} women):")
    print(results)
    results.to_csv(output / "test_results.csv")

    model, columns = fitted["Random Forest (with new features)"]
    importance = pd.Series(model[-1].feature_importances_, index=columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 7))
    importance.plot.barh(ax=ax)
    ax.set_title("Feature importance (random forest)")
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
