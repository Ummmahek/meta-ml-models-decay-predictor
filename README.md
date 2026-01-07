# 🔍 Meta-ML: ML Model Performance Decay Predictor

> A meta-learning system that predicts when deployed ML models will degrade in production — before it becomes critical.

## 🎯 Problem Statement

Most ML models silently degrade in production as data drifts. Traditional monitoring reacts only after accuracy has already dropped. This project trains a meta-model that predicts, from time-series metrics, whether a model’s accuracy will drop by more than 5% in the next 7 days.

## 🏗️ Project Overview

- **Base models**: CIFAR-10 image classifier (CNN), IMDB sentiment model (TF‑IDF + Logistic Regression), tabular classifier (RandomForest).
- **Drift simulator**: Generates 90-day windows with gradual, sudden, seasonal, and adversarial drift across image, text, and tabular models.
- **Meta-model**: XGBoost classifier trained on engineered time-series features; best fold AUC ≈ 0.94.
- **API**: FastAPI service that takes recent metrics history and returns decay risk, risk level, recommended action, and top feature importances.
- **Monitoring**: Plotly dashboards (`dashboard.html` and `enhanced_dashboard.html`) for accuracy trends, drift intensity, and decay risk.

## 📁 Project Structure

```
meta ml/
├── data/
│   ├── raw/                  # Original datasets (CIFAR-10, IMDB cache)
│   ├── processed/            # Simulated performance timeseries & features
│   └── metrics/              # Production logs, dashboards, summary reports
├── models/
│   ├── base_models/          # Image, text, and tabular base models
│   └── meta_model/           # Trained decay predictor (XGBoost)
├── src/
│   ├── data_generation/      # Train base models + simulate drift
│   ├── features/             # Time-series feature engineering
│   ├── training/             # Meta-model training & retraining skeleton
│   ├── api/                  # FastAPI app + production logger
│   └── monitoring/           # Dashboards and summary reports
├── tests/                    # Basic API tests
├── notebooks/                # For exploration (optional)
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Environment

```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Train Base Models

```bash
python src/data_generation/train_base_models.py
```

### 3. Simulate Drift & Build Dataset

```bash
python src/data_generation/simulate_drift.py          # 360 days across image/text/tabular
python src/features/engineer_features.py              # time-series features + targets
python src/training/train_meta_model.py               # trains XGBoost meta-model
```

### 4. Run API

```bash
python src/api/main.py
# then open http://localhost:8000/docs
```

### 5. Dashboards

```bash
python src/monitoring/dashboard.py                    # simple version
python src/monitoring/enhanced_dashboard.py           # full monitoring view
```

Dashboards are written under `data/metrics/` as HTML files.

## 📊 API Usage

### `/predict`

Request body:

```python
{
  "model_id": "cifar10_classifier",
  "metrics_history": [
    {"day": 0, "accuracy": 0.87, "avg_confidence": 0.92, "confidence_std": 0.05},
    {"day": 1, "accuracy": 0.86, "avg_confidence": 0.91, "confidence_std": 0.06},
    ...
  ]
}
```

Response (shape):

- `decay_probability`: float in [0, 1]
- `decay_predicted`: bool
- `risk_level`: `"low" | "medium" | "high"`
- `recommended_action`: human-readable suggestion
- `feature_importance`: top contributing features for this model
- `prediction_id`: ID used for logging and later outcome updates

### `/health` and `/meta_model_health`

- `/health` checks that the service is running and the meta-model is loaded.
- `/meta_model_health` summarizes recent AUC/accuracy of the meta-model based on logged predictions (when ground truth outcomes are available).

## 🧪 Tests

Run the basic API tests:

```bash
pytest
```

Tests verify that:
- `/health` responds.
- `/predict` handles a minimal valid payload.
- `/meta_model_health` endpoint is reachable.

## 📈 What the Meta-Model Learns

The meta-model uses features like:

- Rolling means and standard deviations of accuracy and confidence (`7d`, `14d`, `30d`).
- Short- and medium-term differences (`accuracy_diff_1d`, `accuracy_diff_7d`).
- Acceleration of performance change (`accuracy_acceleration`).
- Confidence spread and volatility.

Top features in this run include:

- `accuracy_diff_1d`, `accuracy_diff_7d`
- `confidence_spread`
- `accuracy_rolling_std_7d`
- `accuracy_acceleration`

These capture patterns like “accuracy dropping three days in a row while uncertainty increases.”

## 🎓 How to Explain This Project

- **Core idea**: Instead of monitoring one model, you train a model that learns from multiple models’ histories to predict when *any* model will decay.
- **Data**: Simulated 90-day production windows for 3 model types with multiple drift patterns.
- **Model**: XGBoost classifier on engineered time-series features; best fold AUC ≈ 0.94.
- **System**: FastAPI for serving predictions, logging for monitoring the monitor, Plotly dashboards for visualizing accuracy and drift.

## 📝 License

MIT License.

