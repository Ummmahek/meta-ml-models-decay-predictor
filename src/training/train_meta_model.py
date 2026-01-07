import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import xgboost as xgb
import pickle
from pathlib import Path

class MetaModelTrainer:
    def __init__(self):
        self.model = None
        self.feature_columns = None
    
    def train(self, df, feature_cols, target_col='target_decay'):
        """Train XGBoost meta-model"""
        
        # Prepare data
        X = df[feature_cols].fillna(0)  # Handle NaN from rolling windows
        y = df[target_col]
        
        # Time-series split (important! Don't shuffle time data)
        tscv = TimeSeriesSplit(n_splits=5)
        
        best_model = None
        best_auc = 0
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train XGBoost
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                eval_metric='auc'
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            # Evaluate
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_pred_proba)
            
            print(f"Fold AUC: {auc:.4f}")
            
            if auc > best_auc:
                best_auc = auc
                best_model = model
        
        self.model = best_model
        self.feature_columns = feature_cols
        
        print(f"\n✅ Best model AUC: {best_auc:.4f}")
        
        # Final evaluation on last fold
        y_pred = self.model.predict(X_val)
        print("\nClassification Report:")
        print(classification_report(y_val, y_pred, 
                                   target_names=['Stable', 'Decay']))
        
        # Feature importance
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Important Features:")
        print(importance_df.head(10))
        
        return self.model
    
    def save(self, path='models/meta_model/decay_predictor.pkl'):
        """Save trained model"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_columns': self.feature_columns
            }, f)
        
        print(f"Model saved to {path}")

if __name__ == "__main__":
    # Load features
    df = pd.read_csv('data/processed/meta_model_features.csv')
    
    # Feature columns (from engineer)
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from features.engineer_features import MetaFeatureEngineer
    
    engineer = MetaFeatureEngineer()
    feature_cols = engineer.get_feature_columns()
    
    # Train
    trainer = MetaModelTrainer()
    trainer.train(df, feature_cols)
    trainer.save()


