import pandas as pd
import numpy as np

class MetaFeatureEngineer:
    def __init__(self, window_sizes=[7, 14, 30]):
        self.window_sizes = window_sizes
    
    def create_features(self, df):
        """
        Transform raw metrics into features for meta-model
        
        Goal: Predict if accuracy will drop >5% in next 7 days
        """
        df = df.sort_values(['model_type', 'day']).reset_index(drop=True)
        
        features = []
        
        for model in df['model_type'].unique():
            model_df = df[df['model_type'] == model].copy()
            
            # Rolling statistics
            for window in self.window_sizes:
                model_df[f'accuracy_rolling_mean_{window}d'] = \
                    model_df['accuracy'].rolling(window, min_periods=1).mean()
                
                model_df[f'accuracy_rolling_std_{window}d'] = \
                    model_df['accuracy'].rolling(window, min_periods=1).std()
                
                model_df[f'confidence_rolling_mean_{window}d'] = \
                    model_df['avg_confidence'].rolling(window, min_periods=1).mean()
            
            # Trend features
            model_df['accuracy_diff_1d'] = model_df['accuracy'].diff(1)
            model_df['accuracy_diff_7d'] = model_df['accuracy'].diff(7)
            
            # Acceleration
            model_df['accuracy_acceleration'] = model_df['accuracy_diff_1d'].diff(1)
            
            # Confidence spread
            model_df['confidence_spread'] = model_df['avg_confidence'] - model_df['confidence_std']
            
            features.append(model_df)
        
        result = pd.concat(features, ignore_index=True)
        
        # Create target: Will accuracy drop >5% in next 7 days?
        result['future_accuracy_7d'] = result.groupby('model_type')['accuracy'].shift(-7)
        result['target_decay'] = (result['accuracy'] - result['future_accuracy_7d']) > 0.05
        result['target_decay'] = result['target_decay'].astype(int)
        
        # Drop rows without target
        result = result.dropna(subset=['target_decay'])
        
        return result
    
    def get_feature_columns(self):
        """Return list of feature column names"""
        base_features = ['accuracy', 'avg_confidence', 'confidence_std']
        
        rolling_features = []
        for window in self.window_sizes:
            rolling_features.extend([
                f'accuracy_rolling_mean_{window}d',
                f'accuracy_rolling_std_{window}d',
                f'confidence_rolling_mean_{window}d'
            ])
        
        trend_features = [
            'accuracy_diff_1d',
            'accuracy_diff_7d',
            'accuracy_acceleration',
            'confidence_spread'
        ]
        
        return base_features + rolling_features + trend_features

if __name__ == "__main__":
    # Load raw metrics
    df = pd.read_csv('data/processed/model_performance_timeseries.csv')
    
    # Engineer features
    engineer = MetaFeatureEngineer()
    features_df = engineer.create_features(df)
    
    # Save
    features_df.to_csv('data/processed/meta_model_features.csv', index=False)
    
    print(f"Created {len(features_df)} training examples")
    print(f"Features: {engineer.get_feature_columns()}")
    print(f"\nTarget distribution:")
    print(features_df['target_decay'].value_counts())


