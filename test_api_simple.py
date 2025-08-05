"""
Simple API test script
"""

import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()

def test_api():
    """Test the API with a sample request"""
    
    url = "http://localhost:8000/api/v1/hackrx/run"
    headers = {
        "Authorization": "Bearer 065e57710dfed39cbec7d17db18a98f36b5f7a3966e9056c52d48b12f10b2a32",
        "Content-Type": "application/json"
    }
    
    # Sample request from your documentation
    data = {
        "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
        "questions": [
            "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
            "What is the waiting period for pre-existing diseases (PED) to be covered?",
            "Does this policy cover maternity expenses, and what are the conditions?"
        ]
    }
    
    try:
        print("Sending request to API...")
        response = requests.post(url, headers=headers, json=data, timeout=300)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("\n" + "="*50)
            print("SUCCESS! API Response:")
            print("="*50)
            
            for i, answer in enumerate(result.get('answers', []), 1):
                print(f"\nQuestion {i}: {data['questions'][i-1]}")
                print(f"Answer: {answer}")
                print("-" * 50)
        else:
            print(f"Error: {response.text}")
            
    except requests.exceptions.Timeout:
        print("Request timed out. The document processing might take longer.")
    except Exception as e:
        print(f"Error: {e}")

def test_health():
    """Test health endpoint"""
    try:
        response = requests.get("http://localhost:8000/health")
        print(f"Health Check - Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")

if __name__ == "__main__":
    print("Testing API Health...")
    test_health()
    
    print("\nTesting Main API...")
    test_api()
