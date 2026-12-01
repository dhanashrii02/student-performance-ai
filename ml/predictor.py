"""
Real-time inference, explainability (XAI), and counterfactual recommendation
engine for EduPulse AI.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.train_model import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    train_and_evaluate,
)

PIPELINE_PATH = MODELS_DIR / "performance_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "attendance_rate": (0.0, 100.0),
    "study_hours_per_week": (0.0, 50.0),
    "previous_score": (0.0, 100.0),
    "assignment_completion": (0.0, 100.0),
    "lms_engagement_score": (0.0, 100.0),
    "sleep_hours": (3.0, 12.0),
    "class_participation": (1.0, 10.0),
    "stress_level": (1.0, 10.0),
    "extracurricular_hours": (0.0, 30.0),
}

CATEGORICAL_OPTIONS: dict[str, list[str]] = {
    "tutoring_support": ["None", "Peer Group", "1-on-1 Mentor"],
    "study_environment": ["Quiet Dedicated", "Moderate / Shared", "Noisy / Distracted"],
    "learning_mode": ["Consistent Daily", "Mixed Schedule", "Last-Minute Cramming"],
}


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def score_to_grade(score: float) -> tuple[str, str]:
    """Map numeric 0-100 score to letter grade and descriptor."""
    if score >= 90:
        return "A+", "Distinction"
    if score >= 82:
        return "A", "Excellent"
    if score >= 75:
        return "B+", "Very Good"
    if score >= 68:
        return "B", "Good"
    if score >= 60:
        return "C+", "Satisfactory"
    if score >= 50:
        return "C", "Pass"
    if score >= 40:
        return "D", "Borderline"
    return "F", "Critical"


def score_to_risk_tier(score: float) -> dict[str, str]:
    """Return academic risk tier key, label, and summary."""
    if score >= 82:
        return {
            "key": "thriving",
            "label": "Thriving / Dean's List",
            "summary": "Strong academic trajectory with high mastery momentum.",
        }
    if score >= 70:
        return {
            "key": "on_track",
            "label": "On Track",
            "summary": "Solid standing; targeted habit optimizations can unlock A-tier.",
        }
    if score >= 55:
        return {
            "key": "needs_attention",
            "label": "Needs Attention",
            "summary": "Moderate vulnerability; proactive study adjustments recommended.",
        }
    return {
        "key": "at_risk",
        "label": "At Risk",
        "summary": "Immediate advisor check-in and structured intervention advised.",
    }


class StudentPerformanceEngine:
    """Singleton-style wrapper around the trained ML pipeline and XAI utilities."""

    def __init__(self) -> None:
        self._pipeline = None
        self._metadata: dict[str, Any] = {}
        self.ensure_loaded()

    def ensure_loaded(self) -> None:
        if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
            train_and_evaluate()
        if self._pipeline is None:
            try:
                self._pipeline = joblib.load(PIPELINE_PATH)
            except Exception:
                train_and_evaluate()
                self._pipeline = joblib.load(PIPELINE_PATH)
        if not self._metadata:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

    @property
    def metadata(self) -> dict[str, Any]:
        self.ensure_loaded()
        return self._metadata

    def sanitize_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate, coerce, and clamp input features to valid domains."""
        defaults = self.metadata["baseline_profile"]
        cleaned: dict[str, Any] = {}

        for col in NUMERIC_FEATURES:
            raw = payload.get(col, defaults[col])
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for '{col}'.") from exc
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"Invalid numeric value for '{col}'.")
            low, high = NUMERIC_BOUNDS[col]
            cleaned[col] = round(max(low, min(high, val)), 2)

        for col in CATEGORICAL_FEATURES:
            raw_cat = str(payload.get(col, defaults[col])).strip()
            allowed = CATEGORICAL_OPTIONS[col]
            cleaned[col] = raw_cat if raw_cat in allowed else defaults[col]

        return cleaned

    def _predict_single_raw(self, record: dict[str, Any]) -> float:
        df = pd.DataFrame([record], columns=ALL_FEATURES)
        pred = float(self._pipeline.predict(df)[0])
        return max(0.0, min(100.0, pred))

    def compute_local_attributions(
        self, record: dict[str, Any], predicted_score: float
    ) -> list[dict[str, Any]]:
        """
        Compute symmetric 2-point Shapley-style local feature contributions
        relative to the cohort baseline, normalized to match (pred - baseline).
        """
        baseline = dict(self.metadata["baseline_profile"])
        baseline_score = float(self.metadata["baseline_score"])

        # Batch all perturbed rows into a single DataFrame call for fast inference
        rows: list[dict[str, Any]] = []
        for col in ALL_FEATURES:
            forward_row = dict(baseline)
            forward_row[col] = record[col]
            rows.append(forward_row)

            backward_row = dict(record)
            backward_row[col] = baseline[col]
            rows.append(backward_row)

        batch_df = pd.DataFrame(rows, columns=ALL_FEATURES)
        preds = np.clip(self._pipeline.predict(batch_df), 0.0, 100.0)

        raw_deltas: list[float] = []
        for i in range(len(ALL_FEATURES)):
            f_pred = float(preds[2 * i])
            b_pred = float(preds[2 * i + 1])
            forward_delta = f_pred - baseline_score
            backward_delta = predicted_score - b_pred
            raw_deltas.append(0.5 * (forward_delta + backward_delta))

        target_diff = predicted_score - baseline_score
        sum_raw = sum(raw_deltas)
        if abs(sum_raw) > 1e-6:
            scale = target_diff / sum_raw
            adjusted = [d * scale for d in raw_deltas]
        else:
            adjusted = raw_deltas

        attributions = []
        for col, impact in zip(ALL_FEATURES, adjusted):
            attributions.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS[col],
                    "value": record[col],
                    "baseline": baseline[col],
                    "impact": round(float(impact), 2),
                }
            )

        attributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
        return attributions

    def generate_recommendations(
        self, record: dict[str, Any], current_score: float
    ) -> list[dict[str, Any]]:
        """
        Simulate targeted controllable habit upgrades against the ML model
        to rank the highest-impact personalized interventions.
        """
        candidates: list[tuple[str, str, str, dict[str, Any]]] = []

        if record["attendance_rate"] < 92:
            target = round(min(95.0, max(record["attendance_rate"] + 12.0, 88.0)), 1)
            candidates.append(
                (
                    "attendance_rate",
                    f"Raise attendance from {record['attendance_rate']:.0f}% to {target:.0f}%",
                    "Consistent lecture presence strengthens concept retention and exam readiness.",
                    {"attendance_rate": target},
                )
            )

        if record["study_hours_per_week"] < 18:
            target = round(min(22.0, record["study_hours_per_week"] + 6.0), 1)
            candidates.append(
                (
                    "study_hours_per_week",
                    f"Add focused study to {target:.0f} hrs/week",
                    "Schedule 2-3 distraction-free deep work blocks across the week.",
                    {"study_hours_per_week": target},
                )
            )

        if record["assignment_completion"] < 94:
            target = round(min(96.0, max(record["assignment_completion"] + 12.0, 90.0)), 1)
            candidates.append(
                (
                    "assignment_completion",
                    f"Boost assignment completion to {target:.0f}%",
                    "Use milestone checklists 48 hours ahead of deadlines to lock in coursework points.",
                    {"assignment_completion": target},
                )
            )

        if record["lms_engagement_score"] < 85:
            target = round(min(90.0, record["lms_engagement_score"] + 15.0), 1)
            candidates.append(
                (
                    "lms_engagement_score",
                    f"Increase LMS & practice quiz score to {target:.0f}%",
                    "Complete weekly formative quizzes and review missed question rationales.",
                    {"lms_engagement_score": target},
                )
            )

        if record["sleep_hours"] < 7.0 or record["sleep_hours"] > 8.6:
            candidates.append(
                (
                    "sleep_hours",
                    "Stabilize sleep schedule around 7.5 hrs/night",
                    "Optimal sleep consolidation directly improves memory recall and problem solving.",
                    {"sleep_hours": 7.5},
                )
            )

        if record["stress_level"] >= 6:
            target = max(3, int(record["stress_level"]) - 3)
            candidates.append(
                (
                    "stress_level",
                    f"Reduce exam stress index from {record['stress_level']:.0f} to {target}",
                    "Adopt spaced repetition and short daily recovery breaks to prevent burnout.",
                    {"stress_level": target},
                )
            )

        if record["extracurricular_hours"] > 11:
            candidates.append(
                (
                    "extracurricular_hours",
                    "Rebalance extracurricular load to ~7 hrs/week",
                    "Protect high-energy study hours during peak assessment weeks.",
                    {"extracurricular_hours": 7.0},
                )
            )

        if record["learning_mode"] != "Consistent Daily":
            candidates.append(
                (
                    "learning_mode",
                    "Shift study habit to 'Consistent Daily'",
                    "Replace cramming sessions with 45-minute daily active recall loops.",
                    {"learning_mode": "Consistent Daily"},
                )
            )

        if record["study_environment"] == "Noisy / Distracted":
            candidates.append(
                (
                    "study_environment",
                    "Move deep study to a 'Quiet Dedicated' space",
                    "Use library zones or noise-isolated rooms for quantitative problem sets.",
                    {"study_environment": "Quiet Dedicated"},
                )
            )

        if record["tutoring_support"] == "None" and current_score < 82:
            candidates.append(
                (
                    "tutoring_support",
                    "Join a Peer Group or 1-on-1 Mentor",
                    "Weekly guided feedback resolves conceptual blind spots early.",
                    {"tutoring_support": "1-on-1 Mentor"},
                )
            )

        if not candidates:
            return [
                {
                    "feature": "momentum",
                    "action": "Maintain your current high-performance routine",
                    "detail": "Your academic habits are already well balanced across attendance, sleep, and study cadence.",
                    "estimated_gain": 0.0,
                    "priority": "Maintain",
                }
            ]

        sim_rows = []
        for _, _, _, patch in candidates:
            row = dict(record)
            row.update(patch)
            sim_rows.append(row)

        sim_df = pd.DataFrame(sim_rows, columns=ALL_FEATURES)
        sim_preds = np.clip(self._pipeline.predict(sim_df), 0.0, 100.0)

        recs = []
        for (feat, action, detail, _), sim_score in zip(candidates, sim_preds):
            gain = round(float(sim_score) - current_score, 2)
            if gain > 0.25:
                priority = "High Impact" if gain >= 2.0 else "Quick Win"
                recs.append(
                    {
                        "feature": feat,
                        "action": action,
                        "detail": detail,
                        "estimated_gain": gain,
                        "priority": priority,
                    }
                )

        recs.sort(key=lambda r: r["estimated_gain"], reverse=True)
        if not recs:
            return [
                {
                    "feature": "momentum",
                    "action": "Sustain consistency & refine mock-test pacing",
                    "detail": "All major academic levers are near optimal; focus on timed practice papers.",
                    "estimated_gain": 0.5,
                    "priority": "Optimize",
                }
            ]
        return recs[:4]

    def predict(
        self, payload: dict[str, Any], include_details: bool = True
    ) -> dict[str, Any]:
        """Run full AI prediction with confidence bounds, XAI, and recommendations."""
        self.ensure_loaded()
        record = self.sanitize_record(payload)
        score = round(self._predict_single_raw(record), 1)

        residual_std = float(self.metadata["residual_std"])
        margin = round(1.28 * residual_std, 1)  # ~80% confidence interval
        conf_low = round(max(0.0, score - margin), 1)
        conf_high = round(min(100.0, score + margin), 1)

        # Pass threshold probability (score >= 50)
        z = (score - 50.0) / max(residual_std, 0.5)
        pass_prob = round(_normal_cdf(z) * 100.0, 1)

        grade, grade_desc = score_to_grade(score)
        risk = score_to_risk_tier(score)

        result: dict[str, Any] = {
            "inputs": record,
            "predicted_score": score,
            "confidence_low": conf_low,
            "confidence_high": conf_high,
            "confidence_margin": margin,
            "pass_probability": pass_prob,
            "letter_grade": grade,
            "grade_label": grade_desc,
            "risk_tier": risk,
            "cohort_mean": self.metadata["cohort_mean_score"],
            "delta_vs_cohort": round(score - float(self.metadata["cohort_mean_score"]), 1),
        }

        if include_details:
            result["attributions"] = self.compute_local_attributions(record, score)
            result["recommendations"] = self.generate_recommendations(record, score)

        return result

    def predict_batch(self, df: pd.DataFrame) -> dict[str, Any]:
        """Run fast vectorized predictions on an uploaded cohort DataFrame."""
        self.ensure_loaded()
        if df.empty:
            raise ValueError("Uploaded CSV contains no student rows.")

        defaults = self.metadata["baseline_profile"]
        records: list[dict[str, Any]] = []
        student_names: list[str] = []

        for idx, row in df.iterrows():
            raw_dict = row.to_dict()
            name = str(
                raw_dict.get("student_name")
                or raw_dict.get("name")
                or raw_dict.get("student_id")
                or f"Student #{idx + 1}"
            ).strip()
            student_names.append(name)

            # Fill missing columns cleanly with defaults
            merged = {col: raw_dict.get(col, defaults[col]) for col in ALL_FEATURES}
            for k, v in list(merged.items()):
                if pd.isna(v):
                    merged[k] = defaults[k]
            records.append(self.sanitize_record(merged))

        feature_df = pd.DataFrame(records, columns=ALL_FEATURES)
        preds = np.round(np.clip(self._pipeline.predict(feature_df), 0.0, 100.0), 1)

        rows_out = []
        tier_counts = {"thriving": 0, "on_track": 0, "needs_attention": 0, "at_risk": 0}
        pass_count = 0

        for name, rec, pred in zip(student_names, records, preds):
            score = float(pred)
            grade, _ = score_to_grade(score)
            risk = score_to_risk_tier(score)
            tier_counts[risk["key"]] += 1
            if score >= 50.0:
                pass_count += 1
            rows_out.append(
                {
                    "student_name": name,
                    "attendance_rate": rec["attendance_rate"],
                    "study_hours_per_week": rec["study_hours_per_week"],
                    "previous_score": rec["previous_score"],
                    "sleep_hours": rec["sleep_hours"],
                    "predicted_score": score,
                    "letter_grade": grade,
                    "risk_key": risk["key"],
                    "risk_label": risk["label"],
                }
            )

        total = len(rows_out)
        avg_score = round(float(np.mean(preds)), 1)
        return {
            "summary": {
                "total_students": total,
                "average_score": avg_score,
                "pass_rate": round((pass_count / total) * 100.0, 1),
                "at_risk_count": tier_counts["at_risk"] + tier_counts["needs_attention"],
                "tier_counts": tier_counts,
            },
            "students": rows_out,
        }


engine = StudentPerformanceEngine()
