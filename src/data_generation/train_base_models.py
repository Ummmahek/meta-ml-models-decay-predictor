import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import fetch_openml
import pickle
import json
from pathlib import Path

class BaseModelTrainer:
    def __init__(self, output_dir="models/base_models"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def train_image_classifier(self):
        """Train CIFAR-10 classifier"""
        print("Training image classifier...")
        
        # Simple CNN
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        trainset = datasets.CIFAR10(root='./data/raw', train=True,
                                    download=True, transform=transform)
        trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
        
        # Simple model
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
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Train for 5 epochs (quick baseline)
        model.train()
        for epoch in range(5):
            running_loss = 0.0
            for i, (inputs, labels) in enumerate(trainloader):
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                
                if i % 100 == 99:
                    print(f'Epoch {epoch+1}, Batch {i+1}, Loss: {running_loss/100:.3f}')
                    running_loss = 0.0
        
        # Save model
        torch.save(model.state_dict(), self.output_dir / "cifar10_classifier.pth")
        print("Image classifier saved!")
        return model
    
    def train_text_classifier(self):
        """Train sentiment classifier (simplified with sklearn)"""
        print("Training text classifier...")
        
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from datasets import load_dataset
        
        # Load IMDB dataset (small sample for speed). Shuffle first to avoid
        # getting only one class (IMDB train split is ordered by label).
        dataset = load_dataset("imdb", split="train").shuffle(seed=42).select(range(5000))
        texts = dataset["text"]
        labels = dataset["label"]
        
        # Vectorize
        vectorizer = TfidfVectorizer(max_features=5000)
        X = vectorizer.fit_transform(texts)
        
        # Train
        model = LogisticRegression(max_iter=1000)
        model.fit(X, labels)
        
        # Save
        with open(self.output_dir / "sentiment_model.pkl", "wb") as f:
            pickle.dump({"model": model, "vectorizer": vectorizer}, f)
        
        print("Text classifier saved!")
        return model, vectorizer
    
    def train_tabular_classifier(self):
        """Train credit default predictor"""
        print("Training tabular classifier...")
        
        # Use sklearn's built-in dataset or load from Kaggle
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=10000, n_features=20, 
                                   n_informative=15, random_state=42)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        # Save
        with open(self.output_dir / "credit_model.pkl", "wb") as f:
            pickle.dump(model, f)
        
        print("Tabular classifier saved!")
        return model

if __name__ == "__main__":
    trainer = BaseModelTrainer()
    trainer.train_image_classifier()
    trainer.train_text_classifier()
    trainer.train_tabular_classifier()

