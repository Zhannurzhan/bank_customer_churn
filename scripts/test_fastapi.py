import requests

url = "http://127.0.0.1:8000/predict"

sample_data = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
    "Complain": 1,
    "Satisfaction Score": 2,
    "Card Type": "DIAMOND",
    "Point Earned": 464,
}

try:
    response = requests.post(url, json=sample_data, timeout=10)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except requests.exceptions.ConnectionError:
    print("Could not connect to FastAPI at http://127.0.0.1:8000.")
    print("Start the API server first, then rerun this script.")
