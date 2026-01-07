import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

class PerformanceMonitor:
    def __init__(self, metrics_path='data/metrics/production_logs.csv'):
        self.metrics_path = metrics_path
    
    def load_production_metrics(self):
        """Load production or simulated metrics.

        Priority:
        1) data/metrics/production_logs.csv  (real logs, if you log API outputs)
        2) data/processed/model_performance_timeseries.csv (simulated drift data)
        """
        metrics_path = Path(self.metrics_path)
        if metrics_path.exists():
            return pd.read_csv(metrics_path)

        # Fallback: use simulated timeseries from drift simulator
        sim_path = Path("data/processed/model_performance_timeseries.csv")
        if sim_path.exists():
            df = pd.read_csv(sim_path)
            # Map model_type -> model_id for dashboard
            df["model_id"] = df["model_type"]
            # If no decay_probability column yet, approximate from drift_intensity
            if "decay_probability" not in df.columns:
                # Simple proxy: normalized drift_intensity (clipped to [0, 1])
                max_intensity = df["drift_intensity"].max() or 1.0
                df["decay_probability"] = (df["drift_intensity"] / max_intensity).clip(0, 1)
            return df

        # Nothing found
        return pd.DataFrame(columns=['date', 'model_id', 'accuracy', 'decay_probability'])
    
    def create_dashboard(self):
        """Generate monitoring dashboard"""
        df = self.load_production_metrics()
        
        if df.empty:
            print("No metrics found. Run drift simulation or log production data first.")
            return None
        
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Model Accuracy Over Time',
                'Decay Predictions',
                'Confidence Distribution',
                'Feature Drift Score',
                'Prediction Counts',
                'Alert History'
            )
        )
        
        # Plot 1: Accuracy trends
        for model in df['model_id'].unique():
            model_df = df[df['model_id'] == model]
            fig.add_trace(
                go.Scatter(
                    x=model_df['date'],
                    y=model_df['accuracy'],
                    name=model,
                    mode='lines+markers'
                ),
                row=1, col=1
            )
        
        # Plot 2: Decay probability
        if 'decay_probability' in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['decay_probability'],
                    name='Decay Risk',
                    fill='tozeroy'
                ),
                row=1, col=2
            )
            
            # Add threshold line
            fig.add_hline(y=0.7, line_dash="dash", line_color="red", 
                         row=1, col=2)
        
        fig.update_layout(height=900, showlegend=True)
        
        # Save dashboard
        Path('data/metrics').mkdir(parents=True, exist_ok=True)
        fig.write_html('data/metrics/dashboard.html')
        print("Dashboard saved to data/metrics/dashboard.html")
        
        return fig

if __name__ == "__main__":
    monitor = PerformanceMonitor()
    monitor.create_dashboard()

