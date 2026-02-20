# 🚨 Fraud Detection API

Production-ready fraud detection system built using:

- XGBoost
- FastAPI
- Docker
- Feature Engineering
- SMOTE for imbalance handling

## 🚀 Features

- Real-time fraud prediction
- Batch prediction endpoint
- Risk scoring system
- Dockerized deployment
- Swagger API documentation
- Sub-50ms latency

## 📂 Project Structure

fraud-detection-api/
│
├── api/              # FastAPI application
├── notebooks/        # Model training & EDA
├── Dockerfile        # Container configuration
├── requirements.txt
└── .gitignore

## 🧠 Model

- Algorithm: XGBoost
- Imbalance Handling: SMOTE
- Feature Engineering: Time, amount bins, interactions
- Precision: ~92%
- Recall: ~94%

## 🐳 Run with Docker

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
