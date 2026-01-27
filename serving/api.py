import json
import logging
from pathlib import Path
from typing import List, Sequence

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scripts import model_training

import subprocess

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DEFAULT_ARTIFACTS_DIR = Path("/artifacts")
LOCAL_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS_DIR = DEFAULT_ARTIFACTS_DIR if DEFAULT_ARTIFACTS_DIR.exists() else LOCAL_ARTIFACTS_DIR
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
EMBEDDING_PATH = ARTIFACTS_DIR / "embedding.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
ENCODER_PATH = ARTIFACTS_DIR / "encoder.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

DEFAULT_DATA_DIR = Path("/data")
LOCAL_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR = DEFAULT_DATA_DIR if DEFAULT_DATA_DIR.exists() else LOCAL_DATA_DIR
TRAIN_PATH = DATA_DIR / "fraudTrain.csv"
PROD_RAW_PATH = DATA_DIR / "prod_data.csv"

RETRAIN_THRESHOLD = 50  # trigger retrain every k feedbacks
DEFAULT_EMBEDDING_DIM = model_training.DEFAULT_EMBEDDING_DIM

app = FastAPI(title="Fraud Serving API", version="0.1.0")


class TransactionPayload(BaseModel):
    trans_date_trans_time: str = Field(..., description="Timestamp of the transaction")
    category: str
    gender: str
    state: str
    amt: float
    city_pop: int
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    zip: int


class PredictionResponse(BaseModel):
    predictions: List[int]
    probabilities: List[float] | None = None


class FeedbackPayload(TransactionPayload):
    feedback_label: int = Field(..., ge=0, le=1, description="Label validé par l'utilisateur")


class _Artifacts:
    def __init__(self) -> None:
        self.metadata = self._load_metadata()
        self.model = joblib.load(MODEL_PATH)
        self.embedding = joblib.load(EMBEDDING_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.encoder = joblib.load(ENCODER_PATH)
        self.categorical_features = self.metadata["categorical_features"]
        self.numeric_features = self.metadata["numeric_features"]

    @staticmethod
    def _load_metadata() -> dict:
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"Missing metadata at {METADATA_PATH}")
        return json.loads(METADATA_PATH.read_text())


def _load_artifacts() -> _Artifacts:
    return _Artifacts()


try:
    artifacts = _load_artifacts()
    logger.info(f"Artifacts loaded from {ARTIFACTS_DIR}")
except Exception as exc:  # pragma: no cover - surfaces during startup
    logger.error(f"Failed to load artifacts: {exc}")
    raise RuntimeError(f"Failed to load artifacts: {exc}") from exc


@app.get("/health")
def healthcheck() -> dict:
    return {"status": "ok"}


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    dt = pd.to_datetime(enriched["trans_date_trans_time"])
    enriched["transaction_hour"] = dt.dt.hour
    enriched["transaction_dayofweek"] = dt.dt.dayofweek
    enriched["transaction_month"] = dt.dt.month
    return enriched


def _to_dataframe(payloads: Sequence[TransactionPayload]) -> pd.DataFrame:
    df = pd.DataFrame([p.dict() for p in payloads])
    df = _add_time_features(df)
    expected = set(artifacts.categorical_features + artifacts.numeric_features)
    if not expected.issubset(df.columns):
        missing = expected - set(df.columns)
        raise HTTPException(status_code=400, detail=f"Missing fields: {sorted(missing)}")
    return df


def _transform(df: pd.DataFrame) -> np.ndarray:
    numeric = df[artifacts.numeric_features]
    categorical = df[artifacts.categorical_features]

    if numeric.isnull().any().any() or categorical.isnull().any().any():
        raise HTTPException(status_code=400, detail="Null values are not allowed in prediction request")

    numeric_scaled = artifacts.scaler.transform(numeric)
    cat_encoded = artifacts.encoder.transform(categorical)
    if hasattr(cat_encoded, "toarray"):
        cat_encoded = cat_encoded.toarray()

    features = np.hstack([numeric_scaled, cat_encoded])
    embedded = artifacts.embedding.transform(features)
    return embedded


def _predict(df: pd.DataFrame) -> PredictionResponse:
    embedded = _transform(df)
    preds = artifacts.model.predict(embedded)
    probas = None
    if hasattr(artifacts.model, "predict_proba"):
        probas = artifacts.model.predict_proba(embedded)[:, 1].tolist()
    return PredictionResponse(predictions=preds.tolist(), probabilities=probas)


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: TransactionPayload | List[TransactionPayload]):
    if isinstance(payload, dict):  # pydantic may not coerce nested sequences; keep explicit guard
        payloads: List[TransactionPayload] = [TransactionPayload(**payload)]
    elif isinstance(payload, list):
        payloads = [p if isinstance(p, TransactionPayload) else TransactionPayload(**p) for p in payload]
    else:
        payloads = [payload]

    df = _to_dataframe(payloads)
    return _predict(df)


def _append_feedback_rows(raw_payloads: Sequence[FeedbackPayload], predictions: Sequence[int]) -> int:
    # Convert raw payloads to dataframe with time features
    rows = []
    for p in raw_payloads:
        row = p.dict()
        rows.append(row)
    
    df = _to_dataframe(raw_payloads)
    
    # Transform through pipeline (scaler + encoder + embedding)
    embedded = _transform(df)
    
    # Create feature dataframe with embedded vectors
    feature_cols = [f"feature_{idx}" for idx in range(embedded.shape[1])]
    df_embedded = pd.DataFrame(embedded, columns=feature_cols)
    
    # Add predictions and labels
    df_embedded["prediction"] = predictions
    df_embedded["is_fraud"] = [p.feedback_label for p in raw_payloads]

    PROD_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    try:
        if PROD_RAW_PATH.exists():
            df_existing = pd.read_csv(PROD_RAW_PATH)
            df_combined = pd.concat([df_existing, df_embedded], ignore_index=True)
        else:
            df_combined = df_embedded

        df_combined.to_csv(PROD_RAW_PATH, index=False)
        logger.info(f"Feedback appended to {PROD_RAW_PATH} (transformed). Total rows: {len(df_combined)}")
        return len(df_combined)
    except Exception as e:
        logger.error(f"Failed to append feedback to {PROD_RAW_PATH}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save feedback: {str(e)}")



def _retrain_if_needed(total_feedback_rows: int) -> bool:
    if total_feedback_rows == 0 or total_feedback_rows % RETRAIN_THRESHOLD != 0:
        return False

    if not TRAIN_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Training data missing at {TRAIN_PATH}")

    tmp_concat = DATA_DIR / "_tmp_retrain.csv"
    train_df = pd.read_csv(TRAIN_PATH)
    prod_df = pd.read_csv(PROD_RAW_PATH)
    concat_df = pd.concat([train_df, prod_df], ignore_index=True)
    concat_df.to_csv(tmp_concat, index=False)

    model_training.train_and_export(
        input_csv=tmp_concat,
        ref_data_path=DATA_DIR / "ref_data.csv",
        artifacts_dir=ARTIFACTS_DIR,
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        sample_rows=None,
    )

    global artifacts
    artifacts = _load_artifacts()
    return True


@app.post("/feedback")
async def feedback(payload: FeedbackPayload | List[FeedbackPayload]):
    payloads = [payload] if not isinstance(payload, list) else payload
    logger.info(f"Feedback received: {len(payloads)} transaction(s), PROD_RAW_PATH={PROD_RAW_PATH}")
    df = _to_dataframe(payloads)
    pred_response = _predict(df)
    total_rows = _append_feedback_rows(payloads, pred_response.predictions)
    retrained = _retrain_if_needed(total_rows)
    return {"stored": total_rows, "retrained": retrained, "predictions": pred_response.predictions}
