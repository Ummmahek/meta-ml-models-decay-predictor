import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path


class EnhancedDashboard:
    def __init__(self):
        self.colors = {
            "danger": "#ef4444",
            "warning": "#f59e0b",
            "success": "#10b981",
            "primary": "#3b82f6",
        }

    def create_comprehensive_dashboard(self):
        """Generate full monitoring dashboard from logs + simulated data."""

        # Load production logs if available, else generate demo data
        prod_logs_path = Path("data/metrics/production_logs.csv")
        has_real_data = prod_logs_path.exists()
        if has_real_data:
            prod_logs = pd.read_csv(prod_logs_path)
        else:
            prod_logs = self._generate_demo_data()

        timeseries = pd.read_csv("data/processed/model_performance_timeseries.csv")

        fig = make_subplots(
            rows=4,
            cols=2,
            subplot_titles=(
                "📊 Model Accuracy Trends",
                "🎯 Decay Risk Over Time",
                "📉 Performance Degradation",
                "🔍 Feature Drift Indicators",
                "⚡ Prediction Confidence",
                "🎲 Meta-Model Calibration",
                "📈 Alert History",
                "🔄 Drift Intensity Timeline",
            ),
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "scatter"}],
            ],
            vertical_spacing=0.1,
            horizontal_spacing=0.1,
        )

        # 1) Accuracy trends
        for model in timeseries["model_type"].unique():
            model_df = timeseries[timeseries["model_type"] == model]
            fig.add_trace(
                go.Scatter(
                    x=model_df["day"],
                    y=model_df["accuracy"],
                    name=f"{model} accuracy",
                    mode="lines+markers",
                    line=dict(width=2),
                ),
                row=1,
                col=1,
            )

        fig.add_hline(
            y=0.75,
            line_dash="dash",
            line_color=self.colors["danger"],
            annotation_text="Critical Threshold",
            row=1,
            col=1,
        )

        # 2) Decay risk from production logs (or demo)
        prod_logs = prod_logs.copy()
        if "timestamp" in prod_logs.columns:
            prod_logs["date"] = pd.to_datetime(prod_logs["timestamp"]).dt.date
            daily_risk = prod_logs.groupby("date")["decay_probability"].mean()

            fig.add_trace(
                go.Scatter(
                    x=daily_risk.index,
                    y=daily_risk.values,
                    name="Avg Decay Risk",
                    fill="tozeroy",
                    line=dict(color=self.colors["warning"], width=2),
                ),
                row=1,
                col=2,
            )

            fig.add_hrect(
                y0=0.7,
                y1=1.0,
                fillcolor=self.colors["danger"],
                opacity=0.2,
                layer="below",
                line_width=0,
                row=1,
                col=2,
            )
            fig.add_hrect(
                y0=0.3,
                y1=0.7,
                fillcolor=self.colors["warning"],
                opacity=0.2,
                layer="below",
                line_width=0,
                row=1,
                col=2,
            )

        # 3) Degradation rate
        for model in timeseries["model_type"].unique():
            model_df = timeseries[timeseries["model_type"] == model].copy()
            model_df["degradation_rate"] = model_df["accuracy"].diff()
            fig.add_trace(
                go.Scatter(
                    x=model_df["day"],
                    y=model_df["degradation_rate"],
                    name=f"{model} decay rate",
                    mode="lines",
                    line=dict(width=1.5),
                ),
                row=2,
                col=1,
            )
        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=2, col=1)

        # 4) Feature drift proxy: confidence variance
        for model in timeseries["model_type"].unique():
            model_df = timeseries[timeseries["model_type"] == model]
            fig.add_trace(
                go.Scatter(
                    x=model_df["day"],
                    y=model_df["confidence_std"],
                    name=f"{model} confidence variance",
                    mode="lines",
                ),
                row=2,
                col=2,
            )

        # 5) Prediction confidence distribution
        if "decay_probability" in prod_logs.columns:
            fig.add_trace(
                go.Histogram(
                    x=prod_logs["decay_probability"],
                    nbinsx=20,
                    name="Prediction Distribution",
                    marker_color=self.colors["primary"],
                ),
                row=3,
                col=1,
            )

        # 6) Calibration curve where actual labels exist
        if "actual_decay" in prod_logs.columns and prod_logs["actual_decay"].notna().any():
            verified = prod_logs[prod_logs["actual_decay"].notna()].copy()
            bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
            verified["prob_bin"] = pd.cut(verified["decay_probability"], bins=bins)
            calibration = (
                verified.groupby("prob_bin")
                .agg(
                    decay_probability=("decay_probability", "mean"),
                    actual_decay=("actual_decay", "mean"),
                )
                .reset_index()
            )

            fig.add_trace(
                go.Scatter(
                    x=calibration["decay_probability"],
                    y=calibration["actual_decay"],
                    mode="markers+lines",
                    name="Actual vs Predicted",
                    marker=dict(size=10, color=self.colors["primary"]),
                ),
                row=3,
                col=2,
            )

            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect Calibration",
                    line=dict(dash="dash", color="gray"),
                ),
                row=3,
                col=2,
            )

        # 7) Alert history from drift intensity
        alerts = timeseries[timeseries["drift_intensity"] > 0.3].copy()
        alert_counts = alerts.groupby("day").size()
        fig.add_trace(
            go.Bar(
                x=alert_counts.index,
                y=alert_counts.values,
                name="High Drift Days",
                marker_color=self.colors["danger"],
            ),
            row=4,
            col=1,
        )

        # 8) Drift intensity timeline
        for model in timeseries["model_type"].unique():
            model_df = timeseries[timeseries["model_type"] == model]
            fig.add_trace(
                go.Scatter(
                    x=model_df["day"],
                    y=model_df["drift_intensity"],
                    name=f"{model} drift",
                    mode="lines",
                    stackgroup="one",
                ),
                row=4,
                col=2,
            )

        fig.update_layout(
            height=1600,
            title_text="🔍 ML Model Performance Monitoring Dashboard",
            title_font_size=24,
            showlegend=True,
            hovermode="x unified",
        )

        fig.update_xaxes(title_text="Day", row=4, col=1)
        fig.update_xaxes(title_text="Day", row=4, col=2)
        fig.update_yaxes(title_text="Accuracy", row=1, col=1)
        fig.update_yaxes(title_text="Decay Probability", row=1, col=2)
        fig.update_yaxes(title_text="Drift Intensity", row=4, col=2)

        output_path = Path("data/metrics/enhanced_dashboard.html")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
        print(f"✅ Enhanced dashboard saved to {output_path}")

        self._generate_summary_report(timeseries, prod_logs if has_real_data else None)

        return fig

    def _generate_demo_data(self) -> pd.DataFrame:
        """Generate realistic demo production logs when none exist."""
        dates = pd.date_range(end=datetime.now(), periods=60, freq="D")

        rows = []
        for i, date in enumerate(dates):
            base_risk = min(0.2 + i * 0.01, 0.9)
            rows.append(
                {
                    "timestamp": date,
                    "model_id": np.random.choice(["image", "text", "tabular"]),
                    "decay_probability": np.clip(
                        np.random.normal(base_risk, 0.1), 0.0, 1.0
                    ),
                    "decay_predicted": base_risk > 0.5,
                    "actual_decay": np.nan,
                    "accuracy": np.clip(
                        0.9 - i * 0.005 + np.random.normal(0, 0.02), 0.0, 1.0
                    ),
                }
            )

        return pd.DataFrame(rows)

    def _generate_summary_report(self, timeseries: pd.DataFrame, prod_logs: pd.DataFrame | None):
        """Generate a simple text summary of current performance."""
        report: list[str] = []
        report.append("=" * 60)
        report.append("📊 PERFORMANCE MONITORING SUMMARY")
        report.append("=" * 60)
        report.append("")

        for model in timeseries["model_type"].unique():
            model_df = timeseries[timeseries["model_type"] == model]
            current_acc = model_df["accuracy"].iloc[-1]
            max_acc = model_df["accuracy"].max()
            degradation = max_acc - current_acc

            report.append(f"🤖 {model.upper()} MODEL")
            report.append(f"   Current Accuracy: {current_acc:.2%}")
            report.append(f"   Peak Accuracy: {max_acc:.2%}")
            report.append(f"   Degradation: {degradation:.2%}")
            report.append(f"   Days Monitored: {len(model_df)}")
            report.append("")

        if prod_logs is not None and len(prod_logs) > 0:
            report.append("🎯 META-MODEL STATISTICS")
            report.append(f"   Total Predictions: {len(prod_logs)}")
            if "decay_probability" in prod_logs.columns:
                report.append(
                    f"   Avg Decay Risk: {prod_logs['decay_probability'].mean():.2%}"
                )
                high_risk = (prod_logs["decay_probability"] > 0.7).sum()
                report.append(f"   High-Risk Predictions: {high_risk}")
            report.append("")

        report.append("=" * 60)

        out_path = Path("data/metrics/summary_report.txt")
        out_path.write_text("\n".join(report), encoding="utf-8")
        print("\n".join(report))


if __name__ == "__main__":
    dashboard = EnhancedDashboard()
    dashboard.create_comprehensive_dashboard()


