import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import logging
from typing import Dict, Any, Tuple
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Pydantic models for request/response
class TransactionData(BaseModel):
    amount: float
    location_risk_score: float  # 0-1 scale
    device_risk_score: float    # 0-1 scale
    time_since_last_transaction: int  # minutes
    merchant_category: int      # 1-10 categories
    is_weekend: bool
    hour_of_day: int           # 0-23


class FraudPrediction(BaseModel):
    fraud: bool
    confidence: float
    risk_factors: Dict[str, Any]


class FraudDetectionModel:
    """Fraud detection model using Random Forest classifier."""

    def __init__(self, model_path: str = "fastapi_realtime_fraud/app/fraud/artifacts/fraud_model.joblib"):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_names = [
            'amount', 'location_risk_score', 'device_risk_score',
            'time_since_last_transaction', 'merchant_category',
            'is_weekend', 'hour_of_day'
        ]

        # Ensure artifacts directory exists
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        # Load existing model or create new one
        self.load_model()

    def generate_dummy_data(self, n_samples: int = 10000) -> Tuple[pd.DataFrame, np.ndarray]:
        """Generate dummy transaction data for training."""
        np.random.seed(42)

        # Generate features
        data = {
            'amount': np.random.lognormal(mean=3, sigma=1.5, size=n_samples),
            'location_risk_score': np.random.beta(2, 5, size=n_samples),
            'device_risk_score': np.random.beta(2, 5, size=n_samples),
            'time_since_last_transaction': np.random.exponential(scale=120, size=n_samples),
            'merchant_category': np.random.randint(1, 11, size=n_samples),
            'is_weekend': np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
            'hour_of_day': np.random.randint(0, 24, size=n_samples)
        }

        df = pd.DataFrame(data)

        # Generate fraud labels based on realistic patterns
        fraud_probability = (
            0.03 +  # Very low base fraud rate
            0.5 * (df['amount'] > df['amount'].quantile(0.95)) +  # Very high amounts (top 5%)
            0.6 * (df['location_risk_score'] > 0.7) +  # Risky locations
            0.5 * (df['device_risk_score'] > 0.7) +  # Risky devices
            0.4 * (df['time_since_last_transaction'] < 5) +  # Very frequent transactions
            0.3 * ((df['hour_of_day'] < 6) | (df['hour_of_day'] > 22)) +  # Unusual hours
            0.2 * (df['is_weekend'] == 1)  # Weekend transactions (less weight)
        )

        # Cap probability at 0.95 and generate labels
        fraud_probability = np.clip(fraud_probability, 0.05, 0.95)
        y = np.random.binomial(1, fraud_probability, size=n_samples)

        return df, y

    def train_model(self) -> Dict[str, Any]:
        """Train the fraud detection model."""
        logger.info("Generating training data...")
        X, y = self.generate_dummy_data()

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale the features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train the model
        logger.info("Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)

        # Evaluate the model
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        logger.info(f"Model trained with accuracy: {accuracy:.4f}")

        # Save the model and scaler
        self.save_model()

        return {
            "accuracy": accuracy,
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "fraud_rate": y.mean()
        }

    def save_model(self):
        """Save the trained model and scaler to disk."""
        if self.model is not None and self.scaler is not None:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }
            joblib.dump(model_data, self.model_path)
            logger.info(f"Model saved to {self.model_path}")

    def load_model(self):
        """Load the model and scaler from disk."""
        if os.path.exists(self.model_path):
            try:
                model_data = joblib.load(self.model_path)
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.feature_names = model_data.get('feature_names', self.feature_names)
                logger.info(f"Model loaded from {self.model_path}")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                self.model = None
                self.scaler = None
        else:
            logger.info("No existing model found. Training new model...")
            self.train_model()

    def predict(self, transaction: TransactionData) -> FraudPrediction:
        """Predict if a transaction is fraudulent."""
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained or loaded")

        # Convert transaction to feature array
        features = np.array([[
            transaction.amount,
            transaction.location_risk_score,
            transaction.device_risk_score,
            transaction.time_since_last_transaction,
            transaction.merchant_category,
            int(transaction.is_weekend),
            transaction.hour_of_day
        ]])

        # Scale features
        features_scaled = self.scaler.transform(features)

        # Make prediction
        fraud_probability = self.model.predict_proba(features_scaled)[0][1]
        is_fraud = fraud_probability > 0.4  # Lower threshold for better sensitivity

        # Get feature importance for risk factors
        feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))

        # Calculate risk factors based on input values
        risk_factors = {
            "high_amount": transaction.amount > 500,  # Lower threshold for high amount
            "very_high_amount": transaction.amount > 2000,
            "risky_location": transaction.location_risk_score > 0.6,
            "very_risky_location": transaction.location_risk_score > 0.8,
            "risky_device": transaction.device_risk_score > 0.6,
            "very_risky_device": transaction.device_risk_score > 0.8,
            "frequent_transactions": transaction.time_since_last_transaction < 10,
            "very_frequent_transactions": transaction.time_since_last_transaction < 5,
            "unusual_time": transaction.hour_of_day < 6 or transaction.hour_of_day > 22,
            "weekend_transaction": transaction.is_weekend,
            "fraud_probability": float(fraud_probability)
        }

        return FraudPrediction(
            fraud=is_fraud,
            confidence=float(fraud_probability),
            risk_factors=risk_factors
        )


# Global model instance
fraud_model = FraudDetectionModel()