# EduPulse AI — Student Performance Prediction System

An AI-powered **Student Performance Prediction & Academic Intelligence** web application built with **Flask**, **scikit-learn**, and a modern glassmorphic dashboard UI (Dark & Light modes).

## Key Features

- **AI Performance Forecasting**: Trains and benchmarks 4 scikit-learn pipelines (`Neural Network (MLP)`, `Gradient Boosting`, `Random Forest`, `Ridge Regression`) and deploys the top performer with calibrated 80% confidence intervals and pass probability.
- **Explainable AI (XAI) Attributions**: Computes local Shapley-style factor contributions showing exactly how many points each student attribute added or subtracted relative to the cohort average.
- **Counterfactual Study Roadmap**: Simulates targeted habit improvements against the trained ML model and ranks the highest-leverage interventions by projected score gain (`+pts`).
- **Real-Time What-If Simulator**: Interactive counterfactual sandbox comparing baseline vs. live simulated score, grade, and academic risk tier as sliders move.
- **Batch Cohort CSV Analyzer**: Drag-and-drop CSV upload (with built-in sample cohort & CSV export) to score an entire class and spotlight at-risk students.
- **SQLite Prediction History**: Automatically persists saved forecasts locally (`data/predictions.db`) for quick reload and comparison.

## Project Structure

```text
student_performance_ai/
├── app.py                  # Flask server & REST APIs
├── ml/
│   ├── train_model.py      # Dataset synthesis, multi-model CV & export
│   └── predictor.py        # Inference, XAI attributions & recommendations
├── data/
│   └── student_performance_dataset.csv
├── models/
│   ├── performance_pipeline.joblib
│   └── model_metadata.json
├── templates/
│   └── index.html          # Multi-view SaaS dashboard
├── static/
│   ├── css/style.css       # Midnight Dark & Ivory Light theme
│   └── js/app.js           # Interactive UI & API controller
├── tests/
│   └── test_app.py         # Automated endpoint & ML verification tests
└── requirements.txt
```

## One-Click Public Cloud Deployment (Free 24/7 URL)

Deploy directly from GitHub so anyone worldwide can access your app:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/dhanashrii02/student-performance-ai)

- **Render.com**: Click the button above (uses `render.yaml` automatically).
- **Railway / Heroku**: Uses `Procfile` (`gunicorn app:app --bind 0.0.0.0:$PORT`).
- **Docker / Hugging Face Spaces**: Uses the included `Dockerfile` (port `7860`).

## Quick Start (Local)

```bash
pip install -r requirements.txt
python ml/train_model.py
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## API Endpoints

- `GET /api/health` — Service & active model status
- `GET /api/model-info` — Leaderboard metrics & global permutation importances
- `POST /api/predict` — Single-student prediction, XAI breakdown & recommendations
- `POST /api/simulate` — Lightweight counterfactual prediction for live sliders
- `POST /api/batch-predict` — CSV roster upload prediction
- `GET /api/sample-csv` — Download sample student cohort CSV
- `GET /api/history` / `DELETE /api/history/<id>` / `POST /api/history/clear` — Manage saved predictions
