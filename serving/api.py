import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

import threading
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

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

# --- CONFIGURATION DU TRIGGER ---
K_THRESHOLD = 50  # Seuil k pour le réentraînement
retrain_lock = threading.Lock() # Pour éviter des entraînements simultanés
REF_DATA_PATH = DATA_DIR / "ref_data.csv"

def retrain_model():
    """Réentraîne le modèle sur la concaténation de ref et prod."""
    print(f" Déclenchement du réentraînement (multiple de {K_THRESHOLD} atteint)")
    try:
        # 1. Lecture des fichiers
        ref_df = pd.read_csv(REF_DATA_PATH)
        prod_df = pd.read_csv(PROD_DATA_PATH)
        
        # 2. Identification des colonnes features (feature_0 à feature_31)
        feature_cols = [c for c in ref_df.columns if c.startswith("feature_")]
        
        # 3. Concaténation complète
        X_full = pd.concat([ref_df[feature_cols], prod_df[feature_cols]], ignore_index=True)
        y_full = pd.concat([ref_df["is_fraud"], prod_df["is_fraud"]], ignore_index=True)
        
        # 4. Subdivision pour éviter le surapprentissage (80% train)
        X_train, _, y_train, _ = train_test_split(
            X_full, 
            y_full, 
            train_size=0.8, 
            stratify=y_full, 
            random_state=42
        )
        
        print(f" Nouveau modèle entraîné sur {len(X_train)} lignes (80%) et déployé.")

        # 5. Entraînement sur la sélection
        new_model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
        new_model.fit(X_train, y_train)
        
        # 5. Sauvegarde physique et mise à jour de la variable globale
        joblib.dump(new_model, MODEL_PATH)
        artifacts.model = new_model
        
        return True
    except Exception as e:
        print(f" Erreur critique lors du réentraînement : {e}")
        return False

@app.post("/feedback")
async def feedback(payload: Feedback | List[Feedback]):
    payloads = [payload] if isinstance(payload, Feedback) else payload
    
    # 1. Préparation et transformation
    df = pd.DataFrame([p.dict() for p in payloads])
    df = add_time_features(df)
    embeddings = to_embedding(df)
    
    # 2. Prédiction avec le modèle actuel (avant réentraînement)
    preds = artifacts.model.predict(embeddings).tolist()
    
    # 3. Construction du DataFrame pour prod_data.csv
    feature_cols = [f"feature_{i}" for i in range(embeddings.shape[1])]
    df_embedded = pd.DataFrame(embeddings, columns=feature_cols)
    
    # On utilise 'is_fraud' pour correspondre exactement à ref_data.csv
    df_embedded["is_fraud"] = [p.is_fraud for p in payloads]
    df_embedded["prediction"] = preds                      
    
    # 4. Sauvegarde persistante dans le fichier CSV
    PROD_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    if PROD_DATA_PATH.exists():
        df_old = pd.read_csv(PROD_DATA_PATH)
        # Nettoyage préventif : si une colonne 'target' traîne, on la supprime
        if 'target' in df_old.columns:
            df_old = df_old.drop(columns=['target'])
        df_combined = pd.concat([df_old, df_embedded], ignore_index=True)
    else:
        df_combined = df_embedded
    
    df_combined.to_csv(PROD_DATA_PATH, index=False)
    
    # 5. Logique du Trigger de réentraînement
    total_rows = len(df_combined)
    was_retrained = False
    
    if total_rows > 0 and total_rows % K_THRESHOLD == 0:
        # On utilise le lock pour la sécurité thread-safe
        if not retrain_lock.locked():
            with retrain_lock:
                was_retrained = retrain_model()
    
    return {
        "feedback_stored": len(payloads),
        "total_rows": total_rows,
        "retrained": was_retrained,
        "msg": "Model updated" if was_retrained else "Data logged"
    }