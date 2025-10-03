"""
Training utilities for the fraud detection model.
This module provides additional training functionality and model management.
"""

import logging
from typing import Dict, Any
from .model import fraud_model

logger = logging.getLogger(__name__)


def train_model_with_custom_data(training_data: Dict[str, Any]) -> Dict[str, Any]:
    
    logger.info("Custom training data received, but using dummy data for now")
    return fraud_model.train_model()


def get_model_metrics() -> Dict[str, Any]:
    """Get detailed metrics about the current model."""
    if fraud_model.model is None:
        return {"error": "No model available"}

    try:
        # Generate test data for evaluation
        X_test, y_test = fraud_model.generate_dummy_data(n_samples=1000)
        X_test_scaled = fraud_model.scaler.transform(X_test)

        # Get predictions
        y_pred = fraud_model.model.predict(X_test_scaled)
        y_pred_proba = fraud_model.model.predict_proba(X_test_scaled)[:, 1]

        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred)),
            "feature_importance": dict(zip(fraud_model.feature_names, fraud_model.model.feature_importances_)),
            "test_samples": len(y_test),
            "fraud_rate": float(y_test.mean())
        }

        return metrics

    except Exception as e:
        logger.error(f"Error calculating model metrics: {e}")
        return {"error": str(e)}


def reset_model() -> Dict[str, str]:
    """Reset and retrain the model from scratch."""
    try:
        logger.info("Resetting and retraining model...")
        training_results = fraud_model.train_model()
        return {
            "message": "Model reset and retrained successfully",
            "training_results": str(training_results)
        }
    except Exception as e:
        logger.error(f"Error resetting model: {e}")
        return {"error": str(e)}