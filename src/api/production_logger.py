import pandas as pd
from datetime import datetime
from pathlib import Path


class ProductionLogger:
    """Log predictions and actual outcomes for monitoring."""

    def __init__(self, log_path: str = "data/metrics/production_logs.csv"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.log_path.exists():
            df = pd.DataFrame(
                columns=[
                    "timestamp",
                    "model_id",
                    "prediction_id",
                    "decay_probability",
                    "decay_predicted",
                    "actual_decay",
                    "accuracy",
                    "avg_confidence",
                    "drift_intensity",
                    "model_age_days",
                ]
            )
            df.to_csv(self.log_path, index=False)

    def log_prediction(self, model_id: str, prediction_data: dict, model_metrics: dict) -> str:
        """Log a prediction made by the API."""
        prediction_id = f"{model_id}_{datetime.now().timestamp()}"

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "model_id": model_id,
            "prediction_id": prediction_id,
            "decay_probability": prediction_data["decay_probability"],
            "decay_predicted": prediction_data["decay_predicted"],
            "actual_decay": None,
            "accuracy": model_metrics.get("accuracy"),
            "avg_confidence": model_metrics.get("avg_confidence"),
            "drift_intensity": model_metrics.get("drift_intensity", 0.0),
            "model_age_days": model_metrics.get("days_since_deploy", 0),
        }

        df = pd.read_csv(self.log_path)
        df = pd.concat([df, pd.DataFrame([log_entry])], ignore_index=True)
        df.to_csv(self.log_path, index=False)

        return prediction_id

    def update_actual_outcome(self, prediction_id: str, actual_decay: int) -> None:
        """Update with ground truth after 7 days."""
        df = pd.read_csv(self.log_path)
        df.loc[df["prediction_id"] == prediction_id, "actual_decay"] = actual_decay
        df.to_csv(self.log_path, index=False)

    def get_meta_model_performance(self, days: int = 30):
        """Calculate meta-model's own performance over the recent window."""
        df = pd.read_csv(self.log_path)
        df = df[df["actual_decay"].notna()]

        if len(df) < 10:
            return None

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        recent = df[df["timestamp"] > (datetime.now() - pd.Timedelta(days=days))]
        if len(recent) == 0:
            return None

        from sklearn.metrics import roc_auc_score, accuracy_score

        auc = roc_auc_score(recent["actual_decay"], recent["decay_probability"])
        acc = accuracy_score(recent["actual_decay"], recent["decay_predicted"])

        return {
            "auc": float(auc),
            "accuracy": float(acc),
            "predictions_count": int(len(recent)),
            "calibration_error": float(self._calculate_calibration_error(recent)),
        }

    def _calculate_calibration_error(self, df: pd.DataFrame) -> float:
        """Expected calibration error over a few probability bins."""
        df = df.copy()
        df["prob_bin"] = pd.cut(df["decay_probability"], bins=[0, 0.3, 0.7, 1.0])

        calibration = df.groupby("prob_bin").agg(
            decay_probability=("decay_probability", "mean"),
            actual_decay=("actual_decay", "mean"),
        )

        error = (calibration["decay_probability"] - calibration["actual_decay"]).abs().mean()
        return float(error)


