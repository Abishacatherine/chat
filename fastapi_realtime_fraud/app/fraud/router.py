from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.security import HTTPBearer
import logging
from typing import Dict, Any

from ..deps import get_current_user
from .model import fraud_model, TransactionData, FraudPrediction

logger = logging.getLogger(__name__)

    router = APIRouter(prefix="/fraud", tags=["fraud-detection"])
    security = HTTPBearer()


@router.post("/predict", response_model=FraudPrediction)
async def predict_fraud(
    transaction: TransactionData,
    current_user: dict = Depends(get_current_user)
) -> FraudPrediction:
    """
    Predict if a transaction is fraudulent.
    Requires JWT authentication.
    """
    try:
        logger.info(f"Fraud prediction request from user: {current_user.get('username')}")
        prediction = fraud_model.predict(transaction)

        logger.info(f"Prediction result: fraud={prediction.fraud}, confidence={prediction.confidence:.4f}")
        return prediction

    except ValueError as e:
        logger.error(f"Model error: {e}")
        raise HTTPException(status_code=500, detail="Model not available")
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/train")
async def retrain_model(
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
) -> Dict[str, str]:
    """
    Retrain the fraud detection model in the background.
    Requires JWT authentication.
    """
    logger.info(f"Model retraining requested by user: {current_user.get('username')}")

    # Add the training task to background tasks
    background_tasks.add_task(retrain_model_background)

    return {
        "message": "Model retraining started in background",
        "status": "accepted"
    }


def retrain_model_background():
    """Background task to retrain the fraud detection model."""
    try:
        logger.info("Starting background model retraining...")
        training_results = fraud_model.train_model()
        logger.info(f"Model retraining completed successfully: {training_results}")
    except Exception as e:
        logger.error(f"Error during model retraining: {e}")


@router.get("/model/status")
async def get_model_status(
    current_user: dict = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Get the current status of the fraud detection model.
    Requires JWT authentication.
    """
    model_available = fraud_model.model is not None and fraud_model.scaler is not None

    return {
        "model_available": model_available,
        "model_path": fraud_model.model_path,
        "feature_names": fraud_model.feature_names,
        "model_type": "RandomForestClassifier" if model_available else None
    }


@router.get("/health")
async def health_check() -> Dict[str, str]:
    """
    Health check endpoint for the fraud detection service.
    No authentication required.
    """
    return {"status": "healthy", "service": "fraud-detection"}