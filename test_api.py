import requests
import json

# Test the API
def test_query_system():
    url = "http://localhost:8000/api/v1/hackrx/run"
    headers = {
        "Authorization": "Bearer 065e57710dfed39cbec7d17db18a98f36b5f7a3966e9056c52d48b12f10b2a32",
        "Content-Type": "application/json"
    }
    
    data = {
        "documents": "https://example.com/sample-policy.pdf",
        "questions": [
            "What is the grace period for premium payment?",
            "Does this policy cover maternity expenses?"
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_query_system()
