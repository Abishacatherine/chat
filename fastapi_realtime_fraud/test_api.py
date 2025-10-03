#!/usr/bin/env python3
"""
Test script for the FastAPI Chat & Fraud Detection application.
This script tests both authentication and fraud detection endpoints.
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint."""
    print("🔍 Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"✅ Health check: {response.status_code} - {response.json()}")
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_authentication():
    """Test user authentication and get JWT token."""
    print("\n🔐 Testing authentication...")
    try:
        login_data = {
            "username": "testuser",
            "password": "testpass123"
        }
        response = requests.post(f"{BASE_URL}/auth/login", json=login_data)
        
        if response.status_code == 200:
            token_data = response.json()
            print(f"✅ Authentication successful: {response.status_code}")
            return token_data["access_token"]
        else:
            print(f"❌ Authentication failed: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ Authentication error: {e}")
        return None

def test_fraud_detection(token):
    """Test fraud detection endpoint."""
    print("\n🤖 Testing fraud detection...")
    
    if not token:
        print("❌ No token available for fraud detection test")
        return False
    
    headers = {"Authorization": f"Bearer {token}"}
    
    # Test case 1: Low-risk transaction
    print("Testing low-risk transaction...")
    low_risk_transaction = {
        "amount": 50.0,
        "location_risk_score": 0.1,
        "device_risk_score": 0.2,
        "time_since_last_transaction": 120,
        "merchant_category": 5,
        "is_weekend": False,
        "hour_of_day": 14
    }
    
    try:
        response = requests.post(f"{BASE_URL}/fraud/predict", json=low_risk_transaction, headers=headers)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Low-risk prediction: fraud={result['fraud']}, confidence={result['confidence']:.3f}")
        else:
            print(f"❌ Low-risk prediction failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"❌ Low-risk prediction error: {e}")
        return False
    
    # Test case 2: High-risk transaction
    print("Testing high-risk transaction...")
    high_risk_transaction = {
        "amount": 5000.0,
        "location_risk_score": 0.9,
        "device_risk_score": 0.8,
        "time_since_last_transaction": 2,
        "merchant_category": 8,
        "is_weekend": True,
        "hour_of_day": 3
    }
    
    try:
        response = requests.post(f"{BASE_URL}/fraud/predict", json=high_risk_transaction, headers=headers)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ High-risk prediction: fraud={result['fraud']}, confidence={result['confidence']:.3f}")
            print(f"   Risk factors: {result['risk_factors']}")
        else:
            print(f"❌ High-risk prediction failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"❌ High-risk prediction error: {e}")
        return False
    
    return True

def test_model_status(token):
    """Test model status endpoint."""
    print("\n📊 Testing model status...")
    
    if not token:
        print("❌ No token available for model status test")
        return False
    
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        response = requests.get(f"{BASE_URL}/fraud/model/status", headers=headers)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Model status: available={result['model_available']}")
            print(f"   Features: {result['feature_names']}")
        else:
            print(f"❌ Model status failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"❌ Model status error: {e}")
        return False
    
    return True

def test_model_training(token):
    """Test background model training."""
    print("\n🏋️ Testing model training...")
    
    if not token:
        print("❌ No token available for model training test")
        return False
    
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        response = requests.post(f"{BASE_URL}/fraud/train", headers=headers)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Model training started: {result['message']}")
        else:
            print(f"❌ Model training failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"❌ Model training error: {e}")
        return False
    
    return True

def main():
    """Run all tests."""
    print("🚀 Starting FastAPI Chat & Fraud Detection API Tests\n")
    
    # Test health check
    if not test_health_check():
        print("❌ Health check failed. Is the server running?")
        sys.exit(1)
    
    # Test authentication
    token = test_authentication()
    if not token:
        print("❌ Authentication failed. Cannot proceed with protected endpoints.")
        sys.exit(1)
    
    # Test fraud detection
    if not test_fraud_detection(token):
        print("❌ Fraud detection tests failed.")
        sys.exit(1)
    
    # Test model status
    if not test_model_status(token):
        print("❌ Model status test failed.")
        sys.exit(1)
    
    # Test model training
    if not test_model_training(token):
        print("❌ Model training test failed.")
        sys.exit(1)
    
    print("\n🎉 All tests passed successfully!")
    print("\n📋 Next steps:")
    print("1. Open http://localhost:8000/chat in multiple browser windows to test real-time chat")
    print("2. Visit http://localhost:8000/docs to explore the API documentation")
    print("3. Use the fraud detection API with the JWT token for secure predictions")

if __name__ == "__main__":
    main()
