"""Prepare, train, compare, and save IPL win-prediction models."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import load_match_deliveries
from src.feature_engineering import create_live_features


FEATURE_COLUMNS = [
    "batting_team",
    "bowling_team",
    "venue",
    "toss_winner",
    "toss_decision",
    "target_score",
    "current_score",
    "wickets_lost",
    "runs_remaining",
    "balls_remaining",
    "current_run_rate",
    "required_run_rate",
    "over_number",
    "innings_number",
]
CATEGORICAL_COLUMNS = [
    "batting_team",
    "bowling_team",
    "venue",
    "toss_winner",
    "toss_decision",
]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]


def temporal_match_split(frame, train_fraction=0.80):
    match_dates = (
        frame[["match_id", "match_date"]]
        .drop_duplicates("match_id")
        .dropna(subset=["match_date"])
        .sort_values("match_date")
    )
    unique_dates = pd.Series(match_dates["match_date"].unique()).sort_values()
    if len(unique_dates) < 2:
        raise ValueError("Not enough dated matches for a temporal split")

    cutoff_index = max(1, int(len(unique_dates) * train_fraction))
    cutoff_index = min(cutoff_index, len(unique_dates) - 1)
    cutoff_date = unique_dates.iloc[cutoff_index]
    train_ids = set(match_dates.loc[match_dates["match_date"] < cutoff_date, "match_id"])
    test_ids = set(match_dates.loc[match_dates["match_date"] >= cutoff_date, "match_id"])
    train = frame[frame["match_id"].isin(train_ids)].copy()
    test = frame[frame["match_id"].isin(test_ids)].copy()
    print(
        f"Temporal cutoff: {cutoff_date.date()} | "
        f"train matches={len(train_ids)}, test matches={len(test_ids)}"
    )
    return train, test


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ])


def model_definitions():
    preprocessor = make_preprocessor()
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", DecisionTreeClassifier(random_state=42, max_depth=12)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=80, random_state=42, n_jobs=-1, min_samples_leaf=2,
            )),
        ]),
        "KNN": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", KNeighborsClassifier(n_neighbors=31, weights="distance", n_jobs=-1)),
        ]),
        "SVM": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", LinearSVC(random_state=42)),
        ]),
    }


def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    print(f"Training {name}...")
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    classifier = pipeline.named_steps["classifier"]
    scores = None
    if hasattr(classifier, "predict_proba"):
        scores = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(classifier, "decision_function"):
        scores = pipeline.decision_function(X_test)

    auc = roc_auc_score(y_test, scores) if scores is not None else None
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": auc,
    }
    print(name)
    print("  metrics:", {key: (round(value, 4) if value is not None else None)
                       for key, value in metrics.items()})
    print("  confusion matrix:\n", confusion_matrix(y_test, predictions))
    return pipeline, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=PROJECT_ROOT / "dataset")
    parser.add_argument("--output-dir", default=PROJECT_ROOT / "dataset")
    parser.add_argument("--models-dir", default=PROJECT_ROOT / "models")
    args = parser.parse_args()

    deliveries = load_match_deliveries(args.dataset_dir)
    features = create_live_features(deliveries)
    if features.empty:
        raise RuntimeError("No usable feature rows were created")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_csv = output_dir / "ipl_second_innings_features.csv"
    features.to_csv(feature_csv, index=False)
    print("Saved feature-engineered dataset:", feature_csv, features.shape)

    features = features.dropna(subset=["match_date"]).copy()
    train, test = temporal_match_split(features)
    if train.empty or test.empty:
        raise RuntimeError("Temporal split produced an empty training or test set")

    X_train = train[FEATURE_COLUMNS]
    y_train = train["target"].astype(int)
    X_test = test[FEATURE_COLUMNS]
    y_test = test["target"].astype(int)
    print("Training shape:", X_train.shape, "Testing shape:", X_test.shape)

    results = {}
    fitted_models = {}
    for name, pipeline in model_definitions().items():
        try:
            fitted, metrics = evaluate_model(
                name, pipeline, X_train, y_train, X_test, y_test
            )
            fitted_models[name] = fitted
            results[name] = metrics
        except Exception as exc:
            print(f"{name} failed: {exc}")

    if not results:
        raise RuntimeError("No models trained successfully")

    comparison = pd.DataFrame(results).T.sort_values(
        ["f1", "accuracy"], ascending=False
    )
    print("\nModel comparison (sorted by F1, then accuracy):")
    print(comparison.to_string())
    best_name = comparison.index[0]
    best_pipeline = fitted_models[best_name]
    print(f"Best model: {best_name}")

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = models_dir / "ipl_win_prediction_pipeline.joblib"
    metadata_path = models_dir / "ipl_win_prediction_metadata.joblib"
    joblib.dump(best_pipeline, pipeline_path)

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "target": "batting_team == match_winner",
        "best_model": best_name,
        "model_comparison": comparison.to_dict(orient="index"),
        "temporal_split": "matches are assigned by match_date to avoid match leakage",
    }
    joblib.dump(metadata, metadata_path)
    print("Saved pipeline:", pipeline_path)
    print("Saved metadata:", metadata_path)


if __name__ == "__main__":
    main()
