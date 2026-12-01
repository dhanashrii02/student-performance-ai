"""
Training pipeline for the EduPulse AI Student Performance Prediction System.

Generates a domain-grounded synthetic educational dataset, benchmarks multiple
scikit-learn models, selects the top performer, computes permutation feature
importances, and exports artifacts for real-time Flask inference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

NUMERIC_FEATURES = [
    "attendance_rate",
    "study_hours_per_week",
    "previous_score",
    "assignment_completion",
    "lms_engagement_score",
    "sleep_hours",
    "class_participation",
    "stress_level",
    "extracurricular_hours",
]

CATEGORICAL_FEATURES = [
    "tutoring_support",
    "study_environment",
    "learning_mode",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "attendance_rate": "Attendance Rate (%)",
    "study_hours_per_week": "Weekly Study Hours",
    "previous_score": "Prior Academic Score (%)",
    "assignment_completion": "Assignment Completion (%)",
    "lms_engagement_score": "LMS & Quiz Engagement (%)",
    "sleep_hours": "Nightly Sleep (hrs)",
    "class_participation": "Class Participation (1-10)",
    "stress_level": "Stress Level (1-10)",
    "extracurricular_hours": "Extracurricular Load (hrs/wk)",
    "tutoring_support": "Mentorship & Tutoring",
    "study_environment": "Study Environment",
    "learning_mode": "Study Habit Pattern",
}


def generate_student_dataset(n_samples: int = 3500, seed: int = 42) -> pd.DataFrame:
    """Create a realistic student performance dataset with non-linear educational dynamics."""
    rng = np.random.default_rng(seed)

    # Latent academic consistency factor so features correlate realistically
    latent_discipline = rng.normal(0.0, 1.0, n_samples)

    attendance_rate = np.clip(
        82.0 + 7.5 * latent_discipline + rng.normal(0, 8.0, n_samples), 42.0, 100.0
    )
    study_hours_per_week = np.clip(
        13.5 + 4.8 * latent_discipline + rng.normal(0, 4.5, n_samples), 1.0, 40.0
    )
    previous_score = np.clip(
        71.0 + 9.0 * latent_discipline + rng.normal(0, 9.5, n_samples), 30.0, 99.0
    )
    assignment_completion = np.clip(
        81.0 + 8.5 * latent_discipline + rng.normal(0, 9.0, n_samples), 25.0, 100.0
    )
    lms_engagement_score = np.clip(
        72.0 + 8.0 * latent_discipline + rng.normal(0, 11.0, n_samples), 18.0, 100.0
    )
    sleep_hours = np.clip(7.1 + rng.normal(0, 1.05, n_samples), 4.0, 9.8)
    class_participation = np.clip(
        np.round(6.3 + 1.4 * latent_discipline + rng.normal(0, 1.6, n_samples)), 1, 10
    )
    stress_level = np.clip(
        np.round(5.1 - 0.8 * latent_discipline + rng.normal(0, 2.0, n_samples)), 1, 10
    )
    extracurricular_hours = np.clip(
        np.round(5.5 + rng.normal(0, 3.6, n_samples), 1), 0.0, 22.0
    )

    tutoring_support = rng.choice(
        ["None", "Peer Group", "1-on-1 Mentor"],
        size=n_samples,
        p=[0.50, 0.30, 0.20],
    )
    study_environment = rng.choice(
        ["Quiet Dedicated", "Moderate / Shared", "Noisy / Distracted"],
        size=n_samples,
        p=[0.46, 0.37, 0.17],
    )
    learning_mode = rng.choice(
        ["Consistent Daily", "Mixed Schedule", "Last-Minute Cramming"],
        size=n_samples,
        p=[0.38, 0.39, 0.23],
    )

    # Domain-informed score synthesis with diminishing returns & interactions
    study_effect = 14.5 * (1.0 - np.exp(-study_hours_per_week / 14.0))
    attendance_effect = 0.22 * (attendance_rate - 75.0)
    prior_effect = 0.34 * (previous_score - 70.0)
    assignment_effect = 0.16 * (assignment_completion - 75.0)
    lms_effect = 0.13 * (lms_engagement_score - 70.0)

    # Inverted-U sleep penalty around 7.6 hrs
    sleep_effect = -2.1 * ((sleep_hours - 7.6) ** 2) + 2.2
    participation_effect = 0.65 * (class_participation - 5.5)

    # Stress hurts sharply above 6
    stress_effect = -0.55 * stress_level - 0.55 * np.maximum(0.0, stress_level - 6.0) ** 1.4

    # Extracurricular sweet spot 3-8 hrs; overload >12 hrs hurts
    extra_effect = np.where(
        extracurricular_hours <= 8.0,
        0.32 * extracurricular_hours,
        2.56 - 0.65 * (extracurricular_hours - 8.0),
    )

    tutor_map = {"None": 0.0, "Peer Group": 2.2, "1-on-1 Mentor": 4.4}
    env_map = {
        "Quiet Dedicated": 2.6,
        "Moderate / Shared": 0.4,
        "Noisy / Distracted": -3.1,
    }
    mode_map = {
        "Consistent Daily": 3.4,
        "Mixed Schedule": 0.5,
        "Last-Minute Cramming": -3.8,
    }

    tutor_effect = np.array([tutor_map[t] for t in tutoring_support])
    env_effect = np.array([env_map[e] for e in study_environment])
    mode_effect = np.array([mode_map[m] for m in learning_mode])

    # Synergy bonus: high attendance + consistent study amplifies learning
    synergy = 0.015 * np.maximum(0.0, attendance_rate - 80.0) * np.minimum(study_hours_per_week, 22.0)

    noise = rng.normal(0.0, 2.35, n_samples)

    raw_score = (
        59.5
        + study_effect
        + attendance_effect
        + prior_effect
        + assignment_effect
        + lms_effect
        + sleep_effect
        + participation_effect
        + stress_effect
        + extra_effect
        + tutor_effect
        + env_effect
        + mode_effect
        + synergy
        + noise
    )

    final_score = np.round(np.clip(raw_score, 18.0, 99.5), 1)

    df = pd.DataFrame(
        {
            "attendance_rate": np.round(attendance_rate, 1),
            "study_hours_per_week": np.round(study_hours_per_week, 1),
            "previous_score": np.round(previous_score, 1),
            "assignment_completion": np.round(assignment_completion, 1),
            "lms_engagement_score": np.round(lms_engagement_score, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "class_participation": class_participation.astype(int),
            "stress_level": stress_level.astype(int),
            "extracurricular_hours": extracurricular_hours,
            "tutoring_support": tutoring_support,
            "study_environment": study_environment,
            "learning_mode": learning_mode,
            "final_score": final_score,
        }
    )
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create column transformer for numeric scaling and categorical encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def train_and_evaluate() -> dict[str, Any]:
    """Train candidate ML models, select the best, and export artifacts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_student_dataset(n_samples=3500, seed=42)
    dataset_path = DATA_DIR / "student_performance_dataset.csv"
    df.to_csv(dataset_path, index=False)

    X = df[ALL_FEATURES]
    y = df["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=240,
            learning_rate=0.055,
            max_depth=4,
            subsample=0.88,
            random_state=42,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=220,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Neural Network (MLP)": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            random_state=42,
        ),
        "Ridge Regression": Ridge(alpha=1.0),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    leaderboard: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        cv_r2 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")))
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(math.sqrt(mean_squared_error(y_test, preds)))

        leaderboard.append(
            {
                "name": name,
                "r2": round(r2, 4),
                "cv_r2": round(cv_r2, 4),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
            }
        )
        fitted_pipelines[name] = pipe

    leaderboard.sort(key=lambda m: m["r2"], reverse=True)
    best_entry = leaderboard[0]
    best_name = best_entry["name"]
    best_pipeline = fitted_pipelines[best_name]

    # Permutation importance on held-out test set for model-agnostic explainability
    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=8, random_state=42, n_jobs=-1
    )
    raw_importances = np.maximum(0.0, perm.importances_mean)
    total_imp = float(np.sum(raw_importances)) or 1.0
    feature_importances = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "importance": round(float(val / total_imp) * 100.0, 2),
            }
            for col, val in zip(ALL_FEATURES, raw_importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Residual standard deviation for calibrated confidence bounds
    test_preds = best_pipeline.predict(X_test)
    residual_std = float(np.std(y_test.to_numpy() - test_preds))

    # Cohort baseline profile (means for numeric, modes for categorical)
    baseline_profile: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        baseline_profile[col] = round(float(df[col].mean()), 2)
    for col in CATEGORICAL_FEATURES:
        baseline_profile[col] = str(df[col].mode().iloc[0])

    baseline_score = float(
        best_pipeline.predict(pd.DataFrame([baseline_profile]))[0]
    )

    # Score distribution histogram for analytics dashboard
    hist_counts, hist_edges = np.histogram(df["final_score"], bins=[0, 40, 55, 70, 82, 100])
    cohort_tiers = [
        {"tier": "At Risk (<55)", "count": int(hist_counts[0] + hist_counts[1])},
        {"tier": "Needs Attention (55-69)", "count": int(hist_counts[2])},
        {"tier": "On Track (70-81)", "count": int(hist_counts[3])},
        {"tier": "Thriving (82+)", "count": int(hist_counts[4])},
    ]

    metadata = {
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": len(ALL_FEATURES),
        "metrics": best_entry,
        "leaderboard": leaderboard,
        "residual_std": round(residual_std, 2),
        "baseline_profile": baseline_profile,
        "baseline_score": round(baseline_score, 2),
        "cohort_mean_score": round(float(df["final_score"].mean()), 2),
        "cohort_pass_rate": round(float((df["final_score"] >= 50.0).mean() * 100.0), 1),
        "feature_importances": feature_importances,
        "cohort_tiers": cohort_tiers,
        "feature_labels": FEATURE_LABELS,
    }

    joblib.dump(best_pipeline, MODELS_DIR / "performance_pipeline.joblib")
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(f"Trained best model: {meta['best_model']} | R2={meta['metrics']['r2']} | MAE={meta['metrics']['mae']}")
