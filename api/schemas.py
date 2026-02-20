"""
Pydantic schemas for request/response validation
"""

from pydantic import BaseModel, Field
from typing import List


class TransactionInput(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0)


class FraudPredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_score: int
    confidence: str
    recommendation: str
    processing_time_ms: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    features_count: int


class BatchPredictionRequest(BaseModel):
    transactions: List[TransactionInput]


class BatchPredictionResponse(BaseModel):
    predictions: List[FraudPredictionResponse]
    total_processed: int
    total_frauds_detected: int
    processing_time_ms: float
