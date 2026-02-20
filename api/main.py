"""
FastAPI application for Fraud Detection
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time

from api.schemas import (
    TransactionInput,
    FraudPredictionResponse,
    HealthResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)
from api.utils.model_utils import load_model


app = FastAPI(
    title="Fraud Detection API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


@app.on_event("startup")
def startup():
    global model
    model = load_model()


@app.get("/")
def root():
    return {"message": "Fraud Detection API Running 🚀"}


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=model.model_name,
        model_version="1.0.0",
        features_count=len(model.feature_names),
    )


@app.post("/predict", response_model=FraudPredictionResponse)
def predict(transaction: TransactionInput):
    start = time.time()

    result = model.predict(transaction.model_dump())

    processing_time = (time.time() - start) * 1000

    return FraudPredictionResponse(
        is_fraud=result["is_fraud"],
        fraud_probability=result["fraud_probability"],
        risk_score=result["risk_score"],
        confidence=result["confidence"],
        recommendation=result["recommendation"],
        processing_time_ms=round(processing_time, 2),
        model_version=model.model_name,
    )


@app.post("/batch-predict", response_model=BatchPredictionResponse)
def batch_predict(request: BatchPredictionRequest):
    start = time.time()

    predictions = []
    fraud_count = 0

    for txn in request.transactions:
        result = model.predict(txn.model_dump())
        if result["is_fraud"]:
            fraud_count += 1

        predictions.append(
            FraudPredictionResponse(
                is_fraud=result["is_fraud"],
                fraud_probability=result["fraud_probability"],
                risk_score=result["risk_score"],
                confidence=result["confidence"],
                recommendation=result["recommendation"],
                processing_time_ms=0,
                model_version=model.model_name,
            )
        )

    total_time = (time.time() - start) * 1000

    return BatchPredictionResponse(
        predictions=predictions,
        total_processed=len(request.transactions),
        total_frauds_detected=fraud_count,
        processing_time_ms=round(total_time, 2),
    )
