"""Automated tests for the EduPulse AI Flask web app and ML engine."""

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app  # noqa: E402


def run_tests() -> None:
    client = app.test_client()

    # 1. Index page loads
    res = client.get("/")
    assert res.status_code == 200, f"GET / failed: {res.status_code}"
    assert b"EduPulse" in res.data

    # 2. Health & model info
    health = client.get("/api/health")
    assert health.status_code == 200
    health_json = health.get_json()
    assert health_json["status"] == "ok"
    assert health_json["r2"] > 0.90

    info = client.get("/api/model-info")
    assert info.status_code == 200
    info_json = info.get_json()
    assert len(info_json["leaderboard"]) == 4
    assert len(info_json["feature_importances"]) == 12

    # 3. Single prediction + history persistence
    payload = {
        "student_name": "Test Student",
        "attendance_rate": 90,
        "study_hours_per_week": 16,
        "previous_score": 80,
        "assignment_completion": 88,
        "lms_engagement_score": 82,
        "sleep_hours": 7.5,
        "class_participation": 8,
        "stress_level": 4,
        "extracurricular_hours": 5,
        "tutoring_support": "Peer Group",
        "study_environment": "Quiet Dedicated",
        "learning_mode": "Consistent Daily",
        "save_history": True,
    }
    pred = client.post(
        "/api/predict", data=json.dumps(payload), content_type="application/json"
    )
    assert pred.status_code == 200
    pred_json = pred.get_json()
    assert 0 <= pred_json["predicted_score"] <= 100
    assert len(pred_json["attributions"]) == 12
    assert len(pred_json["recommendations"]) >= 1
    history_id = pred_json["history_id"]

    # 4. Simulation endpoint
    sim = client.post(
        "/api/simulate",
        data=json.dumps({**payload, "attendance_rate": 60, "sleep_hours": 4.5}),
        content_type="application/json",
    )
    assert sim.status_code == 200
    assert sim.get_json()["predicted_score"] < pred_json["predicted_score"]

    # 5. Batch CSV upload using sample CSV
    sample_csv = client.get("/api/sample-csv")
    assert sample_csv.status_code == 200
    batch = client.post(
        "/api/batch-predict",
        data={"file": (io.BytesIO(sample_csv.data), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert batch.status_code == 200
    batch_json = batch.get_json()
    assert batch_json["summary"]["total_students"] == 6

    # 6. History cleanup
    del_res = client.delete(f"/api/history/{history_id}")
    assert del_res.status_code == 200

    print("ALL 6 TEST SUITES PASSED SUCCESSFULLY")


if __name__ == "__main__":
    run_tests()
