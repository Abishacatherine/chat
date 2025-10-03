#!/usr/bin/env python3
"""
Simple fraud detection test with proper token handling.
"""

import requests
import json

BASE_URL = "http://localhost:8000"

def main():
    print("Step 1: Getting JWT Token...")
    
    # Get token
    login_response = requests.post(f"{BASE_URL}/auth/login", json={
        "username": "testuser",
        "password": "testpass123"
    })
    
    if login_response.status_code != 200:
        print(f"Login failed: {login_response.text}")
        return
    
    token = login_response.json()["access_token"]
    print(f"Token obtained: {token[:20]}...")
    
    # Test fraud detection
    print("\n Step 2: Testing Fraud Detection...")
    
    headers = {"Authorization": f"Bearer {token}"}
    
    # Test cases
    test_cases = [
        {
            "name": "Low Risk Transaction",
            "data": {
                "amount": 25.0,
                "location_risk_score": 0.1,
                "device_risk_score": 0.1,
                "time_since_last_transaction": 300,
                "merchant_category": 1,
                "is_weekend": False,
                "hour_of_day": 12
            }
        },
        {
            "name": "High Risk Transaction",
            "data": {
                "amount": 5000.0,
                "location_risk_score": 0.9,
                "device_risk_score": 0.8,
                "time_since_last_transaction": 1,
                "merchant_category": 9,
                "is_weekend": True,
                "hour_of_day": 3
            }
        }
    ]
    
    for test_case in test_cases:
        print(f"\nTesting: {test_case['name']}")
        
        response = requests.post(f"{BASE_URL}/fraud/predict", 
                               json=test_case['data'], 
                               headers=headers)
        
        if response.status_code == 200:
            result = response.json()
            fraud_status = "🚨 FRAUD" if result['fraud'] else "LEGITIMATE"
            print(f"   Result: {fraud_status}")
            print(f"   Confidence: {result['confidence']:.3f}")
            
            # Show risk factors
            risks = [k for k, v in result['risk_factors'].items() 
                    if v and k != 'fraud_probability']
            if risks:
                print(f"   Risk factors: {', '.join(risks)}")
        else:
            print(f"   Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    main()
