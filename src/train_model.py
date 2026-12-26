"""Prepare, train, compare, calibrate, and save IPL live win-prediction models."""

import argparse
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    TEAM_NAME_MAPPING,
    VENUE_NAME_MAPPING,
    clean_deliveries_data,
    load_processed_dataset,
)
from src.feature_engineering import create_live_features


FEATURE_COLUMNS = [
    "batting_team",
    "bowling_team",
    "venue",
    "target_score",
    "current_score",
    "wickets_lost",
    "runs_remaining",
    "balls_remaining",
    "current_run_rate",
    "required_run_rate",
    "overs_completed",
]
CATEGORICAL_COLUMNS = [
    "batting_team",
    "bowling_team",
    "venue",
]
NUMERIC_COLUMNS = [
    col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS
]


def temporal_match_split(frame, train_fraction=0.80):
    """Split chronologically by match_id so no match appears in both sets."""
    matches = (
        frame[["match_id", "match_date"]]
        .drop_duplicates("match_id")
        .dropna(subset=["match_date"])
        .sort_values(["match_date", "match_id"], kind="stable")
        .reset_index(drop=True)
    )
    if len(matches) < 2:
        raise ValueError("Not enough matches for a chronological split")

    cutoff_idx = max(1, min(int(len(matches) * train_fraction), len(matches) - 1))
    train_ids = set(matches.iloc[:cutoff_idx]["match_id"])
    test_ids = set(matches.iloc[cutoff_idx:]["match_id"])
    assert train_ids.isdisjoint(test_ids), "Match leakage detected between train and test!"

    train = frame[frame["match_id"].isin(train_ids)].reset_index(drop=True)
    test = frame[frame["match_id"].isin(test_ids)].reset_index(drop=True)

    split_info = {
        "method": "chronological_by_match_id",
        "train_fraction": train_fraction,
        "train_matches": len(train_ids),
        "test_matches": len(test_ids),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_date_min": str(train["match_date"].min().date()),
        "train_date_max": str(train["match_date"].max().date()),
        "test_date_min": str(test["match_date"].min().date()),
        "test_date_max": str(test["match_date"].max().date()),
        "train_positive_rate": float(train["target"].mean()),
        "test_positive_rate": float(test["target"].mean()),
    }
    print(
        f"Chronological split | train: {split_info['train_matches']} matches "
        f"({split_info['train_date_min']} to {split_info['train_date_max']}, "
        f"{split_info['train_rows']} rows, win_rate={split_info['train_positive_rate']:.4f}) | "
        f"test: {split_info['test_matches']} matches "
        f"({split_info['test_date_min']} to {split_info['test_date_max']}, "
        f"{split_info['test_rows']} rows, win_rate={split_info['test_positive_rate']:.4f})"
    )
    return train, test, split_info


def make_preprocessor():
    """Build preprocessing pipeline with imputation, scaling, and one-hot encoding."""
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


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute weighted Expected Calibration Error (ECE) across probability bins."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(
                float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask]))
            )
    return float(ece)


def tune_logistic_regression_c(X_train, y_train, groups, candidates=(0.001, 0.005, 0.01, 0.1, 1.0)):
    """Select Logistic Regression regularization C via match-grouped CV on train only."""
    gkf = GroupKFold(n_splits=5)
    best_c = candidates[0]
    best_loss = float("inf")
    cv_summary = {}

    for c_val in candidates:
        fold_losses = []
        fold_aucs = []
        for tr_idx, val_idx in gkf.split(X_train, y_train, groups=groups):
            pipe = Pipeline([
                ("preprocessor", make_preprocessor()),
                ("classifier", LogisticRegression(C=c_val, max_iter=1000, random_state=42)),
            ])
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            val_prob = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            fold_losses.append(log_loss(y_train.iloc[val_idx], val_prob))
            fold_aucs.append(roc_auc_score(y_train.iloc[val_idx], val_prob))

        mean_loss = float(np.mean(fold_losses))
        mean_auc = float(np.mean(fold_aucs))
        cv_summary[str(c_val)] = {"cv_log_loss": mean_loss, "cv_roc_auc": mean_auc}
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_c = c_val

    print(
        f"Match-grouped 5-fold CV for Logistic Regression selected "
        f"C={best_c} (cv_log_loss={best_loss:.4f})"
    )
    return best_c, cv_summary


def model_definitions(best_lr_c, svm_cv_splits):
    """Define the five requested ML pipelines (no XGBoost)."""
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", LogisticRegression(C=best_lr_c, max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", DecisionTreeClassifier(
                max_depth=10,
                min_samples_leaf=50,
                random_state=42,
            )),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=51,
                weights="distance",
                n_jobs=-1,
            )),
        ]),
        "Support Vector Machine": Pipeline([
            ("preprocessor", make_preprocessor()),
            # LinearSVC wrapped with match-grouped sigmoid calibration outputs
            # calibrated win probabilities and scales cleanly to 110k+ deliveries.
            ("classifier", CalibratedClassifierCV(
                estimator=LinearSVC(C=best_lr_c, random_state=42, max_iter=5000),
                method="sigmoid",
                cv=svm_cv_splits,
            )),
        ]),
    }


def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    """Fit a pipeline and compute classification and calibration metrics."""
    print(f"\nTraining {name}...", flush=True)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    cm = confusion_matrix(y_test, predictions)

    prob_true, prob_pred = calibration_curve(y_test, probabilities, n_bins=10, strategy="uniform")
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "log_loss": float(log_loss(y_test, probabilities)),
        "ece": expected_calibration_error(y_test, probabilities, n_bins=10),
    }

    print(
        f"  Accuracy={metrics['accuracy']:.4f} | Precision={metrics['precision']:.4f} | "
        f"Recall={metrics['recall']:.4f} | F1={metrics['f1']:.4f} | "
        f"ROC-AUC={metrics['roc_auc']:.4f} | Brier={metrics['brier_score']:.4f} | "
        f"LogLoss={metrics['log_loss']:.4f} | ECE={metrics['ece']:.4f}"
    )
    print(f"  Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):\n{cm}")

    details = {
        "confusion_matrix": cm.tolist(),
        "calibration_curve": {
            "mean_predicted_prob": [float(x) for x in prob_pred],
            "fraction_of_positives": [float(x) for x in prob_true],
        },
    }
    return pipeline, metrics, details


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)

    parser = argparse.ArgumentParser(description="Train IPL live win prediction models.")
    parser.add_argument(
        "--csv-path",
        default=PROJECT_ROOT / "dataset" / "ipl_second_innings_features.csv",
        help="Path to the existing processed IPL CSV file (read-only).",
    )
    parser.add_argument(
        "--models-dir",
        default=PROJECT_ROOT / "models",
        help="Directory to save trained pipeline and metadata artifacts.",
    )
    args = parser.parse_args()

    # 1. Load existing processed CSV without modifying it.
    raw_df = load_processed_dataset(args.csv_path)

    # 2. Clean, validate, and standardize team/venue names.
    cleaned_df, audit_report = clean_deliveries_data(raw_df)

    # 3. Engineer leakage-free live second-innings features.
    features = create_live_features(cleaned_df, live_only=True)
    if features.empty:
        raise RuntimeError("No usable live second-innings rows were created.")

    # Verify both target classes exist before splitting.
    unique_classes = sorted(features["target"].unique().tolist())
    if unique_classes != [0, 1]:
        raise RuntimeError(f"Expected binary target [0, 1], found: {unique_classes}")

    # 4. Chronological split by match_id (zero match leakage).
    train, test, split_info = temporal_match_split(features, train_fraction=0.80)
    if train.empty or test.empty:
        raise RuntimeError("Chronological split produced an empty train or test set.")
    if sorted(train["target"].unique().tolist()) != [0, 1]:
        raise RuntimeError("Training target does not contain both classes.")
    if sorted(test["target"].unique().tolist()) != [0, 1]:
        raise RuntimeError("Testing target does not contain both classes.")

    X_train = train[FEATURE_COLUMNS]
    y_train = train["target"].astype(int)
    train_groups = train["match_id"]
    X_test = test[FEATURE_COLUMNS]
    y_test = test["target"].astype(int)

    print("Training feature shape:", X_train.shape, "| Testing feature shape:", X_test.shape)

    # 5. Match-grouped tuning strictly on the training split (no test leakage).
    best_lr_c, lr_cv_summary = tune_logistic_regression_c(
        X_train, y_train, train_groups
    )
    svm_cv_splits = list(GroupKFold(n_splits=3).split(X_train, y_train, groups=train_groups))

    # 6. Train and evaluate all five requested algorithms.
    results = {}
    details_by_model = {}
    fitted_models = {}

    for name, pipeline in model_definitions(best_lr_c, svm_cv_splits).items():
        fitted, metrics, details = evaluate_model(
            name, pipeline, X_train, y_train, X_test, y_test
        )
        fitted_models[name] = fitted
        results[name] = metrics
        details_by_model[name] = details

    # Sort primarily by ROC-AUC (probability ranking quality) with LogLoss/F1 tie-breakers.
    comparison = pd.DataFrame(results).T.sort_values(
        ["roc_auc", "f1", "accuracy"], ascending=[False, False, False]
    )
    print("\n=== MODEL COMPARISON (sorted by ROC-AUC, F1, Accuracy) ===")
    print(comparison.round(4).to_string())

    best_name = comparison.index[0]
    best_pipeline = fitted_models[best_name]
    print(f"\nBest model selected: {best_name}")

    # 7. Save best complete pipeline and rich metadata for Streamlit integration.
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = models_dir / "ipl_win_prediction_pipeline.joblib"
    metadata_path = models_dir / "ipl_win_prediction_metadata.joblib"

    joblib.dump(best_pipeline, pipeline_path)

    all_teams = sorted(
        set(features["batting_team"].unique()) | set(features["bowling_team"].unique())
    )
    active_teams = sorted(
        set(test["batting_team"].unique()) | set(test["bowling_team"].unique())
    )
    all_venues = sorted(features["venue"].unique().tolist())

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "target": "1 = batting_team wins, 0 = batting_team loses",
        "best_model": best_name,
        "selection_criterion": "roc_auc (tie-breakers: f1, accuracy)",
        "tuned_params": {
            "Logistic Regression": {"C": best_lr_c, "cv_summary": lr_cv_summary},
            "Decision Tree": {"max_depth": 10, "min_samples_leaf": 50},
            "Random Forest": {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 10},
            "K-Nearest Neighbors": {"n_neighbors": 51, "weights": "distance"},
            "Support Vector Machine": {
                "estimator": "LinearSVC",
                "C": best_lr_c,
                "calibration": "sigmoid (3-fold GroupKFold by match_id)",
            },
        },
        "model_comparison": comparison.to_dict(orient="index"),
        "model_details": details_by_model,
        "data_audit": audit_report,
        "split_info": split_info,
        "categories": {
            "teams": all_teams,
            "active_recent_teams": active_teams,
            "venues": all_venues,
            "team_name_mapping": TEAM_NAME_MAPPING,
            "venue_name_mapping": VENUE_NAME_MAPPING,
        },
        "overs_completed_definition": "legal_balls_bowled / 6.0 (decimal overs)",
        "terminal_state_rules": {
            "runs_remaining <= 0": "batting_team win probability = 1.0",
            "balls_remaining <= 0 or wickets_lost >= 10": "batting_team win probability = 0.0",
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv": str(Path(args.csv_path).name),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(metadata, metadata_path)

    print(f"Saved best pipeline: {pipeline_path} ({pipeline_path.stat().st_size} bytes)")
    print(f"Saved metadata:      {metadata_path} ({metadata_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
