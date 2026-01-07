import numpy as np
import pandas as pd
import torch
from torchvision import datasets, transforms
from pathlib import Path
import pickle
from datetime import datetime, timedelta
from datasets import load_dataset
from sklearn.datasets import make_classification
from scipy.sparse import csr_matrix

class DriftSimulator:
    def __init__(self, model_path, model_type):
        self.model_path = model_path
        self.model_type = model_type
        self.metrics_log = []
    
    def load_model(self):
        """Load the base model"""
        if self.model_type == "image":
            # Load PyTorch model
            import torch.nn as nn
            model = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(64 * 8 * 8, 128),
                nn.ReLU(),
                nn.Linear(128, 10)
            )
            model.load_state_dict(torch.load(self.model_path))
            model.eval()
            return model
        elif self.model_type in ["text", "tabular"]:
            with open(self.model_path, "rb") as f:
                return pickle.load(f)
    
    def inject_drift(self, data, drift_type, intensity):
        """
        Inject different types of drift into data
        
        drift_type: 'gradual', 'sudden', 'seasonal', 'adversarial'
        intensity: 0.0 to 1.0
        """
        if drift_type == "gradual":
            # Slowly corrupt data
            noise = np.random.normal(0, intensity, data.shape)
            return data + noise
        
        elif drift_type == "sudden":
            # Sudden shift at random point
            if np.random.random() < intensity:
                return data * 0.5  # Sudden scale change
            return data
        
        elif drift_type == "seasonal":
            # Periodic changes
            t = len(self.metrics_log)
            seasonal_factor = np.sin(t / 10) * intensity
            return data * (1 + seasonal_factor)
        
        elif drift_type == "adversarial":
            # Targeted corruption
            return data + np.random.uniform(-intensity, intensity, data.shape)
        
        return data
    
    def simulate_production_window(self, days=90, drift_config=None):
        """
        Simulate model performance over time
        
        drift_config = {
            'start_day': 30,
            'type': 'gradual',
            'intensity_schedule': [0.0, 0.1, 0.2, ...]
        }
        """
        print(f"Simulating {days} days of production for {self.model_type} model...")
        
        # Load test data
        model_data = self.load_model()

        if self.model_type == "image":
            # Use the same normalization as training for a fair evaluation
            test_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            test_data = datasets.CIFAR10(
                root='./data/raw',
                train=False,
                download=True,
                transform=test_transform
            )
        elif self.model_type == "text":
            # Small subset of IMDB test for speed
            test_ds = load_dataset("imdb", split="test[:4000]")
            texts = test_ds["text"]
            labels = test_ds["label"]
            model = model_data["model"]
            vectorizer = model_data["vectorizer"]
            # Pre-vectorize to avoid repeated work
            X_all = vectorizer.transform(texts).toarray()
        elif self.model_type == "tabular":
            # Synthetic eval set
            X_all, labels = make_classification(
                n_samples=4000, n_features=20, n_informative=15, random_state=123
            )
            model = model_data
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        if self.model_type == "image":
            model = model_data
        
        # Simulate day by day
        start_date = datetime.now() - timedelta(days=days)
        
        for day in range(days):
            current_date = start_date + timedelta(days=day)
            
            # Determine drift intensity for this day
            drift_intensity = 0.0
            drift_type = None
            
            if drift_config and day >= drift_config['start_day']:
                days_since_drift = day - drift_config['start_day']
                drift_type = drift_config['type']
                
                if 'intensity_schedule' in drift_config:
                    idx = min(days_since_drift, len(drift_config['intensity_schedule'])-1)
                    drift_intensity = drift_config['intensity_schedule'][idx]
                else:
                    drift_intensity = min(days_since_drift * 0.01, 1.0)
            
            # Sample batch from test data
            batch_size = 100
            if self.model_type == "image":
                indices = np.random.choice(len(test_data), batch_size)
            else:
                indices = np.random.choice(len(labels), batch_size)
            
            # Evaluate with drift
            correct = 0
            predictions_confidence = []
            
            for idx in indices:
                if self.model_type == "image":
                    img, label = test_data[idx]
                    
                    # Inject drift
                    if drift_type:
                        img_np = img.numpy()
                        img_np = self.inject_drift(img_np, drift_type, drift_intensity)
                        img = torch.from_numpy(img_np).float()
                    
                    with torch.no_grad():
                        output = model(img.unsqueeze(0))
                        pred = output.argmax(dim=1).item()
                        confidence = torch.softmax(output, dim=1).max().item()
                    
                    correct += (pred == label)
                    predictions_confidence.append(confidence)

                elif self.model_type == "text":
                    x_vec = X_all[idx]
                    if drift_type:
                        x_vec = self.inject_drift(x_vec, drift_type, drift_intensity)
                    # Convert back to sparse for sklearn if needed
                    x_vec_sparse = csr_matrix(x_vec)
                    proba = model.predict_proba(x_vec_sparse)[0]
                    pred = int(proba.argmax())
                    confidence = float(proba.max())
                    correct += (pred == labels[idx])
                    predictions_confidence.append(confidence)

                elif self.model_type == "tabular":
                    x_row = X_all[idx]
                    if drift_type:
                        x_row = self.inject_drift(x_row, drift_type, drift_intensity)
                    proba = model.predict_proba([x_row])[0]
                    pred = int(proba.argmax())
                    confidence = float(proba.max())
                    correct += (pred == labels[idx])
                    predictions_confidence.append(confidence)
            
            # Calculate metrics
            accuracy = correct / batch_size
            avg_confidence = np.mean(predictions_confidence)
            confidence_std = np.std(predictions_confidence)
            
            # Log metrics
            metrics = {
                'date': current_date.strftime('%Y-%m-%d'),
                'day': day,
                'model_type': self.model_type,
                'accuracy': accuracy,
                'avg_confidence': avg_confidence,
                'confidence_std': confidence_std,
                'drift_type': drift_type or 'none',
                'drift_intensity': drift_intensity,
                'predictions_count': batch_size
            }
            
            self.metrics_log.append(metrics)
            
            if day % 10 == 0:
                print(f"Day {day}: Accuracy={accuracy:.3f}, Confidence={avg_confidence:.3f}")
        
        return pd.DataFrame(self.metrics_log)

# Generate training data for meta-model
def generate_all_scenarios():
    """Generate multiple drift scenarios"""
    
    scenarios = [
        {
            'model': 'models/base_models/cifar10_classifier.pth',
            'type': 'image',
            'drift': {'start_day': 30, 'type': 'gradual', 
                     'intensity_schedule': np.linspace(0, 0.5, 60).tolist()}
        },
        {
            'model': 'models/base_models/cifar10_classifier.pth',
            'type': 'image',
            'drift': {'start_day': 45, 'type': 'sudden', 
                     'intensity_schedule': [0.3] * 45}
        },
        {
            'model': 'models/base_models/sentiment_model.pkl',
            'type': 'text',
            'drift': {'start_day': 30, 'type': 'seasonal',
                      'intensity_schedule': np.linspace(0, 0.6, 60).tolist()}
        },
        {
            'model': 'models/base_models/credit_model.pkl',
            'type': 'tabular',
            'drift': {'start_day': 20, 'type': 'gradual',
                      'intensity_schedule': np.linspace(0, 0.4, 70).tolist()}
        },
        # Add more scenarios...
    ]
    
    all_metrics = []
    
    for scenario in scenarios:
        simulator = DriftSimulator(scenario['model'], scenario['type'])
        df = simulator.simulate_production_window(days=90, drift_config=scenario['drift'])
        all_metrics.append(df)
    
    # Combine all
    combined = pd.concat(all_metrics, ignore_index=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    combined.to_csv('data/processed/model_performance_timeseries.csv', index=False)
    print(f"Generated {len(combined)} days of metrics across all scenarios")
    
    return combined

if __name__ == "__main__":
    df = generate_all_scenarios()
    print(df.head())

