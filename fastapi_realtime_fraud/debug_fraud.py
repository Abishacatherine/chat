#!/usr/bin/env python3
"""
Debug script to test fraud detection with various transaction types.
"""

import requests
import json

BASE_URL = "http://localhost:8000"

def get_token():
    """Get JWT token for authentication."""
    login_data = {"username": "testuser", "password": "testpass123"}
    response = requests.post(f"{BASE_URL}/auth/login", json=login_data)
    if response.status_code == 200:
        return response.json()["access_token"]
    return None

def test_fraud_prediction(transaction_data, description):
    """Test fraud prediction with given transaction data."""
    token = get_token()
    if not token:
        print("❌ Failed to get authentication token")
        return
    
    headers = {"Authorization": f"Bearer {token}"}
    
    print(f"\n🧪 Testing: {description}")
    print(f"📊 Transaction data: {json.dumps(transaction_data, indent=2)}")
    
    try:
        response = requests.post(f"{BASE_URL}/fraud/predict", json=transaction_data, headers=headers)
        if response.status_code == 200:
            result = response.json()
            print(f"🎯 Result: fraud={result['fraud']}, confidence={result['confidence']:.3f}")
            print(f"⚠️  Risk factors: {result['risk_factors']}")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ Exception: {e}")

def main():
    print("🔍 Debugging Fraud Detection Model")
    
    # Test 1: Very low risk transaction
    test_fraud_prediction({
        "amount": 25.0,                    # Small amount
        "location_risk_score": 0.1,       # Safe location
        "device_risk_score": 0.1,         # Trusted device
        "time_since_last_transaction": 300, # 5 hours ago
        "merchant_category": 1,            # Low-risk category
        "is_weekend": False,               # Weekday
        "hour_of_day": 12                  # Noon
    }, "Very Low Risk - Should be NOT FRAUD")
    
    # Test 2: Medium risk transaction
    test_fraud_prediction({
        "amount": 200.0,                   # Medium amount
        "location_risk_score": 0.4,       # Medium location risk
        "device_risk_score": 0.3,         # Medium device risk
        "time_since_last_transaction": 60, # 1 hour ago
        "merchant_category": 5,            # Medium category
        "is_weekend": False,               # Weekday
        "hour_of_day": 15                  # Afternoon
    }, "Medium Risk - Should be NOT FRAUD")
    
    # Test 3: High risk transaction
    test_fraud_prediction({
        "amount": 5000.0,                  # Very high amount
        "location_risk_score": 0.9,       # Very risky location
        "device_risk_score": 0.8,         # Risky device
        "time_since_last_transaction": 1,  # 1 minute ago
        "merchant_category": 9,            # High-risk category
        "is_weekend": True,                # Weekend
        "hour_of_day": 3                   # 3 AM
    }, "Very High Risk - Should be FRAUD")
    
    # Test 4: Normal everyday transaction
    test_fraud_prediction({
        "amount": 45.0,                    # Coffee/lunch amount
        "location_risk_score": 0.2,       # Familiar location
        "device_risk_score": 0.1,         # Own device
        "time_since_last_transaction": 180, # 3 hours ago
        "merchant_category": 2,            # Restaurant/retail
        "is_weekend": False,               # Weekday
        "hour_of_day": 13                  # 1 PM
    }, "Normal Everyday Transaction - Should be NOT FRAUD")

if __name__ == "__main__":
    main()
