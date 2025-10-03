#!/usr/bin/env python3
"""
Script to retrain the model and test with various scenarios.
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def get_token():
    """Get JWT token for authentication."""
    login_data = {"username": "testuser", "password": "testpass123"}
    response = requests.post(f"{BASE_URL}/auth/login", json=login_data)
    if response.status_code == 200:
        return response.json()["access_token"]
    return None

def retrain_model():
    """Retrain the fraud detection model."""
    token = get_token()
    if not token:
        print("❌ Failed to get authentication token")
        return False
    
    headers = {"Authorization": f"Bearer {token}"}
    
    print("🏋️ Retraining the fraud detection model...")
    response = requests.post(f"{BASE_URL}/fraud/train", headers=headers)
    
    if response.status_code == 200:
        result = response.json()
        print(f"✅ {result['message']}")
        print("⏳ Waiting 5 seconds for training to complete...")
        time.sleep(5)
        return True
    else:
        print(f"❌ Training failed: {response.status_code} - {response.text}")
        return False

def test_predictions():
    """Test fraud predictions with various scenarios."""
    token = get_token()
    if not token:
        print("❌ Failed to get authentication token")
        return
    
    headers = {"Authorization": f"Bearer {token}"}
    
    test_cases = [
        {
            "name": "🟢 Safe Transaction",
            "data": {
                "amount": 25.0,
                "location_risk_score": 0.1,
                "device_risk_score": 0.1,
                "time_since_last_transaction": 300,
                "merchant_category": 1,
                "is_weekend": False,
                "hour_of_day": 12
            },
            "expected": "NOT FRAUD"
        },
        {
            "name": "🟡 Medium Risk Transaction",
            "data": {
                "amount": 200.0,
                "location_risk_score": 0.4,
                "device_risk_score": 0.3,
                "time_since_last_transaction": 60,
                "merchant_category": 5,
                "is_weekend": False,
                "hour_of_day": 15
            },
            "expected": "NOT FRAUD"
        },
        {
            "name": "🔴 High Risk Transaction",
            "data": {
                "amount": 5000.0,
                "location_risk_score": 0.9,
                "device_risk_score": 0.8,
                "time_since_last_transaction": 1,
                "merchant_category": 9,
                "is_weekend": True,
                "hour_of_day": 3
            },
            "expected": "FRAUD"
        },
        {
            "name": "🟢 Normal Coffee Purchase",
            "data": {
                "amount": 4.50,
                "location_risk_score": 0.2,
                "device_risk_score": 0.1,
                "time_since_last_transaction": 480,
                "merchant_category": 2,
                "is_weekend": False,
                "hour_of_day": 8
            },
            "expected": "NOT FRAUD"
        }
    ]
    
    print("\n🧪 Testing Fraud Detection with Various Scenarios:")
    print("=" * 60)
    
    for test_case in test_cases:
        print(f"\n{test_case['name']} (Expected: {test_case['expected']})")
        
        try:
            response = requests.post(f"{BASE_URL}/fraud/predict", json=test_case['data'], headers=headers)
            if response.status_code == 200:
                result = response.json()
                fraud_status = "FRAUD" if result['fraud'] else "NOT FRAUD"
                confidence = result['confidence']
                
                # Check if prediction matches expectation
                correct = (fraud_status == test_case['expected'])
                status_icon = "✅" if correct else "❌"
                
                print(f"  {status_icon} Result: {fraud_status} (confidence: {confidence:.3f})")
                
                # Show active risk factors
                active_risks = [k for k, v in result['risk_factors'].items() if v and k != 'fraud_probability']
                if active_risks:
                    print(f"  ⚠️  Active risks: {', '.join(active_risks)}")
                else:
                    print(f"  ✅ No significant risk factors detected")
                    
            else:
                print(f"  ❌ API Error: {response.status_code}")
                
        except Exception as e:
            print(f"  ❌ Exception: {e}")

def main():
    print("🔧 Fraud Detection Model Retraining & Testing")
    
    # First retrain the model with improved logic
    if retrain_model():
        # Then test predictions
        test_predictions()
    else:
        print("❌ Cannot proceed with testing due to training failure")

if __name__ == "__main__":
    main()
