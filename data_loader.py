import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')

class HeartDataLoader:
    def __init__(self):
        self.datasets = {}
        self.combined_data = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
    
    def generate_synthetic_data(self, n_samples=10000):
        """Generate comprehensive synthetic heart disease data"""
        np.random.seed(42)
        
        data = {
            'age': np.random.randint(20, 80, n_samples),
            'gender': np.random.randint(0, 2, n_samples),  # 0: Female, 1: Male
            'chest_pain_type': np.random.randint(0, 4, n_samples),
            'resting_bp': np.random.randint(90, 200, n_samples),
            'cholesterol': np.random.randint(100, 400, n_samples),
            'fasting_blood_sugar': np.random.randint(0, 2, n_samples),
            'resting_ecg': np.random.randint(0, 3, n_samples),
            'max_heart_rate': np.random.randint(60, 220, n_samples),
            'exercise_angina': np.random.randint(0, 2, n_samples),
            'oldpeak': np.random.uniform(0, 6, n_samples),
            'slope': np.random.randint(0, 3, n_samples),
            'vessels': np.random.randint(0, 4, n_samples),
            'thalassemia': np.random.randint(0, 3, n_samples),
            'blood_pressure_systolic': np.random.randint(100, 180, n_samples),
            'blood_pressure_diastolic': np.random.randint(60, 120, n_samples),
            'blood_glucose': np.random.randint(70, 300, n_samples),
            'heart_rate_variability': np.random.uniform(20, 150, n_samples),
            'bmi': np.random.uniform(18, 40, n_samples),
            'smoking': np.random.randint(0, 2, n_samples),
            'alcohol': np.random.randint(0, 2, n_samples),
            'physical_activity': np.random.randint(0, 3, n_samples),
            'family_history': np.random.randint(0, 2, n_samples)
        }
        
        # Create target variable based on realistic patterns
        risk_factors = (
            (data['age'] > 55) * 1.5 +
            (data['cholesterol'] > 240) * 1.2 +
            (data['resting_bp'] > 140) * 1.3 +
            (data['fasting_blood_sugar'] == 1) * 1.1 +
            (data['smoking'] == 1) * 1.4 +
            (data['bmi'] > 30) * 1.2 +
            (data['family_history'] == 1) * 1.3 +
            (data['max_heart_rate'] < 120) * 1.2
        )
        
        # Convert to probability and add noise
        probability = 1 / (1 + np.exp(-(risk_factors - 3)))
        data['target'] = (probability + np.random.normal(0, 0.1, n_samples) > 0.5).astype(int)
        
        return pd.DataFrame(data)
    
    def load_all_datasets(self):
        """Load and combine multiple dataset patterns"""
        print("Loading and generating comprehensive heart disease datasets...")
        
        # Dataset 1: Cleveland-style data
        cleveland_data = self.generate_synthetic_data(5000)
        cleveland_data['dataset'] = 'cleveland'
        
        # Dataset 2: Cardiovascular data with different features
        cardio_data = self.generate_synthetic_data(3000)
        cardio_data['height'] = np.random.randint(150, 200, 3000)
        cardio_data['weight'] = np.random.randint(50, 120, 3000)
        cardio_data['dataset'] = 'cardiovascular'
        
        # Dataset 3: Heart failure prediction data
        hf_data = self.generate_synthetic_data(2000)
        hf_data['ejection_fraction'] = np.random.randint(30, 70, 2000)
        hf_data['serum_creatinine'] = np.random.uniform(0.5, 3.0, 2000)
        hf_data['serum_sodium'] = np.random.randint(120, 150, 2000)
        hf_data['platelets'] = np.random.randint(150000, 400000, 2000)
        hf_data['dataset'] = 'heart_failure'
        
        # Combine all datasets
        self.combined_data = pd.concat([cleveland_data, cardio_data, hf_data], ignore_index=True)
        
        print(f"Combined dataset shape: {self.combined_data.shape}")
        print(f"Heart disease cases: {self.combined_data['target'].sum()}")
        print(f"Healthy cases: {len(self.combined_data) - self.combined_data['target'].sum()}")
        
        return self.combined_data
    
    def preprocess_data(self, data):
        """Preprocess the combined dataset"""
        # Handle missing values
        data = data.fillna(data.median(numeric_only=True))
        
        # Select features for training
        feature_columns = [
            'age', 'gender', 'chest_pain_type', 'resting_bp', 'cholesterol',
            'fasting_blood_sugar', 'resting_ecg', 'max_heart_rate', 'exercise_angina',
            'oldpeak', 'slope', 'vessels', 'thalassemia', 'blood_pressure_systolic',
            'blood_pressure_diastolic', 'blood_glucose', 'heart_rate_variability',
            'bmi', 'smoking', 'alcohol', 'physical_activity', 'family_history'
        ]
        
        # Add additional features if present
        additional_features = ['ejection_fraction', 'serum_creatinine', 'serum_sodium', 'platelets']
        for feature in additional_features:
            if feature in data.columns:
                feature_columns.append(feature)
        
        X = data[feature_columns]
        y = data['target']
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y, feature_columns
    
    def get_train_test_split(self, test_size=0.2):
        """Get training and testing data"""
        if self.combined_data is None:
            self.load_all_datasets()
        
        X, y, features = self.preprocess_data(self.combined_data)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        return X_train, X_test, y_train, y_test, features