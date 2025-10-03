from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import logging
import os
from datetime import timedelta

from .deps import authenticate_user, create_access_token, ACCESS_TOKEN_EXPIRE_MINUTES
from .chat.router import router as chat_router
from .fraud.router import router as fraud_router

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="FastAPI Chat & Fraud Detection",
    description="A real-time chat application with ML-based fraud detection",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat_router)
app.include_router(fraud_router)

# Security scheme
security = HTTPBearer()


# Pydantic models for authentication
class LoginRequest(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "FastAPI Chat & Fraud Detection API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/chat",
            "websocket": "/ws/chat",
            "fraud_prediction": "/fraud/predict",
            "model_training": "/fraud/train",
            "authentication": "/auth/login",
            "docs": "/docs"
        }
    }


@app.post("/auth/login", response_model=Token)
async def login(login_request: LoginRequest):
    """
    Authenticate user and return JWT token.

    Default credentials:
    - username: testuser
    - password: testpass123
    """
    user = authenticate_user(login_request.username, login_request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["username"]},
        expires_delta=access_token_expires
    )

    logger.info(f"User {user['username']} logged in successfully")

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "fastapi-chat-fraud-detection"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)