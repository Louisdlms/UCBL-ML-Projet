import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Paths - Docker support
ARTIFACTS_DIR = Path("/artifacts") if Path("/artifacts").exists() else Path(__file__).resolve().parent.parent / "artifacts"
DATA_DIR = Path("/data") if Path("/data").exists() else Path(__file__).resolve().parent.parent / "data"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
PCA_PATH = ARTIFACTS_DIR / "embedding.pkl"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
PROD_DATA_PATH = DATA_DIR / "prod_data.csv"

app = FastAPI()


class Transaction(BaseModel):
    trans_date_trans_time: str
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


class Prediction(BaseModel):
    predictions: List[int]
    probabilities: List[float] | None = None


class Feedback(Transaction):
    is_fraud: int = Field(..., ge=0, le=1)


# Load artifacts
class Artifacts:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.pca = joblib.load(PCA_PATH)
        self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        metadata = json.loads(METADATA_PATH.read_text())
        self.categorical_features = metadata["features"]["categorical"]
        self.numeric_features = metadata["features"]["numeric"]


artifacts = Artifacts()


# Utility functions
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df["trans_date_trans_time"])
    df["transaction_hour"] = dt.dt.hour
    df["transaction_dayofweek"] = dt.dt.dayofweek
    df["transaction_month"] = dt.dt.month
    return df


def to_embedding(df: pd.DataFrame) -> np.ndarray:
    X = df[artifacts.categorical_features + artifacts.numeric_features]
    X_preprocessed = artifacts.preprocessor.transform(X)
    return artifacts.pca.transform(X_preprocessed)


# Endpoints
@app.post("/predict", response_model=Prediction)
async def predict(payload: Transaction | List[Transaction]):
    payloads = [payload] if isinstance(payload, Transaction) else payload
    
    df = pd.DataFrame([p.dict() for p in payloads])
    df = add_time_features(df)
    
    embeddings = to_embedding(df)
    preds = artifacts.model.predict(embeddings).tolist()
    probas = artifacts.model.predict_proba(embeddings)[:, 1].tolist() if hasattr(artifacts.model, "predict_proba") else None
    
    return Prediction(predictions=preds, probabilities=probas)

@app.post("/feedback")
async def feedback(payload: Feedback | List[Feedback]):
    payloads = [payload] if isinstance(payload, Feedback) else payload
    
    # 1. Préparation des données et transformation en embeddings
    df = pd.DataFrame([p.dict() for p in payloads])
    df = add_time_features(df)
    embeddings = to_embedding(df)
    
    # 2. Récupération de la prédiction du modèle
    # On utilise directement le modèle chargé pour obtenir la liste des prédictions
    preds = artifacts.model.predict(embeddings).tolist()
    
    # 3. Construction du DataFrame pour prod_data.csv
    feature_cols = [f"feature_{i}" for i in range(embeddings.shape[1])]
    df_embedded = pd.DataFrame(embeddings, columns=feature_cols)
    
    # Ajout des colonnes demandées par l'énoncé
    df_embedded["target"] = [p.is_fraud for p in payloads]  # La vérité terrain (feedback)
    df_embedded["prediction"] = preds                      # La prédiction faite par l'IA
    
    # 4. Sauvegarde dans le fichier CSV
    PROD_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    if PROD_DATA_PATH.exists():
        # On s'assure de lire le fichier existant pour concaténer proprement
        df_old = pd.read_csv(PROD_DATA_PATH)
        df_combined = pd.concat([df_old, df_embedded], ignore_index=True)
    else:
        df_combined = df_embedded
    
    df_combined.to_csv(PROD_DATA_PATH, index=False)
    
    return {
        "feedback_stored": len(payloads),
        "total_rows": len(df_combined),
        "predictions": preds
    }