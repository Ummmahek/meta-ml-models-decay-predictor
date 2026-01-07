from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Optional
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

from src.api.production_logger import ProductionLogger

app = FastAPI(title="ML Performance Decay Predictor API")

logger = ProductionLogger()

# Load meta-model at startup
meta_model = None
feature_columns = None

try:
    model_path = Path('models/meta_model/decay_predictor.pkl')
    if model_path.exists():
        with open(model_path, 'rb') as f:
            meta_model_data = pickle.load(f)
            meta_model = meta_model_data['model']
            feature_columns = meta_model_data['feature_columns']
except Exception as e:
    print(f"Warning: Could not load model: {e}")

class ModelMetrics(BaseModel):
    """Input: recent metrics from a deployed model"""
    model_id: str
    metrics_history: List[Dict[str, float]]
    # Example: [
    #   {"day": 0, "accuracy": 0.87, "avg_confidence": 0.92, ...},
    #   {"day": 1, "accuracy": 0.86, ...},
    #   ...
    # ]

class PredictionResponse(BaseModel):
    model_id: str
    prediction_id: Optional[str] = None
    decay_probability: float
    decay_predicted: bool
    risk_level: str  # "low", "medium", "high"
    recommended_action: str
    feature_importance: Dict[str, float]

@app.get("/")
def root():
    return {
        "message": "ML Performance Decay Predictor API",
        "version": "1.0",
        "endpoints": ["/predict", "/health"]
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": meta_model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict_decay(metrics: ModelMetrics, background_tasks: BackgroundTasks):
    """
    Predict if a model will experience performance decay
    """
    if meta_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the meta-model first.")
    
    try:
        # Convert metrics history to DataFrame
        df = pd.DataFrame(metrics.metrics_history)
        
        # Engineer features (simplified - you'd use your FeatureEngineer class)
        # For demo, assume features are already calculated
        if len(df) < 7:
            raise HTTPException(
                status_code=400, 
                detail="Need at least 7 days of metrics history"
            )
        
        # Extract latest features
        # In production, you'd use the FeatureEngineer class here
        latest_features = df[feature_columns].iloc[-1:].fillna(0) if feature_columns else df.iloc[-1:].fillna(0)
        
        # Predict
        decay_proba = meta_model.predict_proba(latest_features)[0, 1]
        decay_pred = decay_proba > 0.5
        
        # Risk level
        if decay_proba < 0.3:
            risk = "low"
            action = "Continue monitoring"
        elif decay_proba < 0.7:
            risk = "medium"
            action = "Investigate data quality and feature drift"
        else:
            risk = "high"
            action = "Schedule immediate model retraining"
        
        # Feature importance for this prediction
        importance_dict = dict(zip(
            feature_columns, 
            meta_model.feature_importances_
        ))
        top_features = dict(sorted(
            importance_dict.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:5])

        # Prepare model metrics for logging
        model_metrics_dict = {
            "accuracy": df.get("accuracy", pd.Series([None])).iloc[-1],
            "avg_confidence": df.get("avg_confidence", pd.Series([None])).iloc[-1],
            "days_since_deploy": len(df),
        }

        prediction_id: Optional[str] = None
        try:
            prediction_id = logger.log_prediction(
                model_id=metrics.model_id,
                prediction_data={
                    "decay_probability": float(decay_proba),
                    "decay_predicted": bool(decay_pred),
                },
                model_metrics=model_metrics_dict,
            )
        except Exception as log_err:
            # Logging failures shouldn't break the main prediction path
            print(f"Warning: failed to log prediction: {log_err}")

        return PredictionResponse(
            model_id=metrics.model_id,
            prediction_id=prediction_id,
            decay_probability=float(decay_proba),
            decay_predicted=bool(decay_pred),
            risk_level=risk,
            recommended_action=action,
            feature_importance=top_features,
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict")
def batch_predict(models: List[ModelMetrics]):
    """Predict decay for multiple models"""
    results = []
    for model_metrics in models:
        result = predict_decay(model_metrics, BackgroundTasks())
        results.append(result)
    return {"predictions": results}


@app.get("/meta_model_health")
def get_meta_model_health():
    """Check recent performance of the meta-model using logged data."""
    perf = logger.get_meta_model_performance(days=30)

    if perf is None:
        return {
            "status": "insufficient_data",
            "message": "Need at least 10 verified predictions with actual outcomes.",
        }

    auc = perf["auc"]
    if auc < 0.65:
        status = "poor"
        message = "Meta-model needs retraining immediately."
    elif auc < 0.75:
        status = "degraded"
        message = "Meta-model performance is declining."
    else:
        status = "healthy"
        message = "Meta-model is performing well."

    return {"status": status, "message": message, "metrics": perf}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


