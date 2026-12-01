"""
EduPulse AI — Student Performance Prediction System
Flask web application serving ML predictions, XAI attributions,
interactive What-If simulations, batch cohort analytics, and SQLite history.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from ml.predictor import engine
from ml.train_model import DATA_DIR

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "predictions.db"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB CSV cap


def get_db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                predicted_score REAL NOT NULL,
                letter_grade TEXT NOT NULL,
                risk_key TEXT NOT NULL,
                risk_label TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def create_sample_cohort_csv() -> str:
    """Return a clean, realistic sample CSV string for batch cohort testing."""
    rows = [
        {
            "student_name": "Aarav Sharma",
            "attendance_rate": 94,
            "study_hours_per_week": 19,
            "previous_score": 86,
            "assignment_completion": 95,
            "lms_engagement_score": 89,
            "sleep_hours": 7.5,
            "class_participation": 8,
            "stress_level": 3,
            "extracurricular_hours": 5,
            "tutoring_support": "Peer Group",
            "study_environment": "Quiet Dedicated",
            "learning_mode": "Consistent Daily",
        },
        {
            "student_name": "Ananya Verma",
            "attendance_rate": 84,
            "study_hours_per_week": 14,
            "previous_score": 73,
            "assignment_completion": 82,
            "lms_engagement_score": 74,
            "sleep_hours": 7.0,
            "class_participation": 6,
            "stress_level": 5,
            "extracurricular_hours": 6,
            "tutoring_support": "None",
            "study_environment": "Moderate / Shared",
            "learning_mode": "Mixed Schedule",
        },
        {
            "student_name": "Rohan Patel",
            "attendance_rate": 64,
            "study_hours_per_week": 6,
            "previous_score": 56,
            "assignment_completion": 58,
            "lms_engagement_score": 49,
            "sleep_hours": 5.2,
            "class_participation": 4,
            "stress_level": 8,
            "extracurricular_hours": 14,
            "tutoring_support": "None",
            "study_environment": "Noisy / Distracted",
            "learning_mode": "Last-Minute Cramming",
        },
        {
            "student_name": "Meera Nair",
            "attendance_rate": 91,
            "study_hours_per_week": 16,
            "previous_score": 79,
            "assignment_completion": 92,
            "lms_engagement_score": 85,
            "sleep_hours": 7.8,
            "class_participation": 9,
            "stress_level": 4,
            "extracurricular_hours": 4,
            "tutoring_support": "1-on-1 Mentor",
            "study_environment": "Quiet Dedicated",
            "learning_mode": "Consistent Daily",
        },
        {
            "student_name": "Kabir Mehta",
            "attendance_rate": 72,
            "study_hours_per_week": 9,
            "previous_score": 63,
            "assignment_completion": 70,
            "lms_engagement_score": 61,
            "sleep_hours": 6.1,
            "class_participation": 5,
            "stress_level": 7,
            "extracurricular_hours": 10,
            "tutoring_support": "Peer Group",
            "study_environment": "Moderate / Shared",
            "learning_mode": "Last-Minute Cramming",
        },
        {
            "student_name": "Ishita Kulkarni",
            "attendance_rate": 97,
            "study_hours_per_week": 23,
            "previous_score": 91,
            "assignment_completion": 98,
            "lms_engagement_score": 94,
            "sleep_hours": 7.6,
            "class_participation": 9,
            "stress_level": 3,
            "extracurricular_hours": 6,
            "tutoring_support": "1-on-1 Mentor",
            "study_environment": "Quiet Dedicated",
            "learning_mode": "Consistent Daily",
        },
    ]
    return pd.DataFrame(rows).to_csv(index=False)


init_db()
engine.ensure_loaded()


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health() -> Response:
    return jsonify(
        {
            "status": "ok",
            "model": engine.metadata["best_model"],
            "r2": engine.metadata["metrics"]["r2"],
        }
    )


@app.route("/api/model-info", methods=["GET"])
def model_info() -> Response:
    return jsonify(engine.metadata)


@app.route("/api/predict", methods=["POST"])
def api_predict() -> tuple[Response, int] | Response:
    payload: dict[str, Any] = request.get_json(silent=True) or {}
    student_name = str(payload.get("student_name") or "Unnamed Student").strip()[:80]
    save_history = bool(payload.get("save_history", True))

    try:
        result = engine.predict(payload, include_details=True)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    result["student_name"] = student_name

    if save_history:
        timestamp = datetime.now(timezone.utc).isoformat()
        with get_db() as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_history (
                    student_name, predicted_score, letter_grade,
                    risk_key, risk_label, inputs_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_name,
                    result["predicted_score"],
                    result["letter_grade"],
                    result["risk_tier"]["key"],
                    result["risk_tier"]["label"],
                    json.dumps(result["inputs"]),
                    timestamp,
                ),
            )
            conn.commit()
            result["history_id"] = cursor.lastrowid
            result["created_at"] = timestamp

    return jsonify(result)


@app.route("/api/simulate", methods=["POST"])
def api_simulate() -> tuple[Response, int] | Response:
    payload: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        result = engine.predict(payload, include_details=False)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict() -> tuple[Response, int] | Response:
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded."}), 400

    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400

    try:
        raw_bytes = file.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
        result = engine.predict_batch(df)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 400

    return jsonify(result)


@app.route("/api/sample-csv", methods=["GET"])
def api_sample_csv() -> Response:
    csv_text = create_sample_cohort_csv()
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_student_cohort.csv"},
    )


@app.route("/api/history", methods=["GET"])
def api_history() -> Response:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, student_name, predicted_score, letter_grade,
                   risk_key, risk_label, inputs_json, created_at
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 30
            """
        ).fetchall()

    items = [
        {
            "id": row["id"],
            "student_name": row["student_name"],
            "predicted_score": row["predicted_score"],
            "letter_grade": row["letter_grade"],
            "risk_key": row["risk_key"],
            "risk_label": row["risk_label"],
            "inputs": json.loads(row["inputs_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
    return jsonify({"items": items})


@app.route("/api/history/<int:item_id>", methods=["DELETE"])
def api_delete_history(item_id: int) -> Response:
    with get_db() as conn:
        conn.execute("DELETE FROM prediction_history WHERE id = ?", (item_id,))
        conn.commit()
    return jsonify({"deleted": item_id})


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history() -> Response:
    with get_db() as conn:
        conn.execute("DELETE FROM prediction_history")
        conn.commit()
    return jsonify({"cleared": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
