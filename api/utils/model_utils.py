"""
Model loading and prediction utilities
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import json


class FraudDetectionModel:

    def __init__(self, model_path: str, scaler_path: str, metadata_path: str):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        with open(metadata_path, "r") as f:
            self.metadata = json.load(f)

        self.model_name = self.metadata.get("model_name", "FraudModel")
        self.feature_names = self.metadata.get("features", [])

        print(f"✅ Model loaded: {self.model_name}")
        print(f"✅ Total features: {len(self.feature_names)}")

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["Hour"] = (df["Time"] / 3600).astype(int)
        df["Day"] = (df["Time"] / (3600 * 24)).astype(int)
        df["Is_Night"] = ((df["Hour"] >= 0) & (df["Hour"] <= 6)).astype(int)
        df["Is_Weekend"] = (df["Day"] % 7 >= 5).astype(int)

        df["Amount_Log"] = np.log1p(df["Amount"])

        df["Amount_Bin"] = pd.cut(
            df["Amount"],
            bins=[0, 10, 50, 100, 300, np.inf],
            labels=[0, 1, 2, 3, 4],
            include_lowest=True,
        )
        df["Amount_Bin"] = df["Amount_Bin"].fillna(0).astype(int)

        df["Is_High_Amount"] = (df["Amount"] > 230).astype(int)

        df["V14_V17_interaction"] = df["V14"] * df["V17"]
        df["V12_V10_interaction"] = df["V12"] * df["V10"]

        for col in ["V1", "V2", "V3", "V4"]:
            df[f"{col}_abs"] = df[col].abs()

        return df

    def predict(self, transaction_data: dict) -> dict:
        df = pd.DataFrame([transaction_data])
        df = self.engineer_features(df)

        if "Time" in df.columns:
            df = df.drop("Time", axis=1)

        df = df[self.feature_names]
        df_scaled = self.scaler.transform(df)

        proba = self.model.predict_proba(df_scaled)[0][1]
        is_fraud = proba > 0.5

        risk_score = int(proba * 100)

        if proba > 0.85 or proba < 0.15:
            confidence = "High"
        elif proba > 0.70 or proba < 0.30:
            confidence = "Medium"
        else:
            confidence = "Low"

        if proba > 0.85:
            recommendation = "BLOCK - High fraud probability detected"
        elif proba > 0.70:
            recommendation = "FLAG - Require additional verification"
        elif proba > 0.50:
            recommendation = "REVIEW - Manual review recommended"
        else:
            recommendation = "ALLOW - Low fraud risk"

        return {
            "is_fraud": bool(is_fraud),
            "fraud_probability": float(proba),
            "risk_score": risk_score,
            "confidence": confidence,
            "recommendation": recommendation,
        }


def load_model():
    project_root = Path(__file__).parent.parent.parent

    model_path = project_root / "models" / "fraud_detector_production.pkl"
    scaler_path = project_root / "models" / "scaler.pkl"
    metadata_path = project_root / "models" / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return FraudDetectionModel(
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        metadata_path=str(metadata_path),
    )
