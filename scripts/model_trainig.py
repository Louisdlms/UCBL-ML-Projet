import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# --- CONFIGURATION ---
TARGET = "is_fraud"
CATEGORICAL_FEATURES = ["category", "gender", "state"]
NUMERIC_FEATURES = [
    "amt", "city_pop", "lat", "long", "merch_lat", "merch_long", 
    "zip", "transaction_hour", "transaction_dayofweek", "transaction_month"
]
RANDOM_SEED = 42

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    dt = pd.to_datetime(enriched["trans_date_trans_time"])
    enriched["transaction_hour"] = dt.dt.hour
    enriched["transaction_dayofweek"] = dt.dt.dayofweek
    enriched["transaction_month"] = dt.dt.month
    return enriched

def select_features(df: pd.DataFrame):
    features = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    target = df[TARGET]
    return features, target

def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

def save_pickle(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)

# --- SCRIPT PRINCIPAL ---

def main():
    # 1. Chargement et Réduction stratifiée (pour conserver les proportions de fraude)
    print("1. Chargement et réduction des datasets originaux...")
    
    # On charge directement les fichiers que vous avez déjà créés
    df_train_red = pd.read_csv("data/fraudTrain_reduced.csv")
    df_test_red = pd.read_csv("data/fraudTest_reduced.csv")

    # Vérification de sécurité pour s'assurer que les données sont là
    print(f"Taille du Train : {len(df_train_red)} lignes")
    print(f"Taille du Test  : {len(df_test_red)} lignes")
    
    # 2. Préparation des données pour le pipeline
    print("2. Transformation des données...")
    df_train = add_time_features(df_train_red)
    df_test = add_time_features(df_test_red)

    X_train, y_train = select_features(df_train)
    X_test, y_test = select_features(df_test)

    # 3. Fit du Preprocessor et de la PCA sur le Train uniquement
    preprocessor = build_preprocessor()
    pca = PCA(n_components=32, random_state=RANDOM_SEED)

    train_proc = preprocessor.fit_transform(X_train)
    train_embedded = pca.fit_transform(train_proc)

    test_proc = preprocessor.transform(X_test)
    test_embedded = pca.transform(test_proc)

    # 4. Création de ref_data.csv (60 000 lignes : 50k train + 10k test)
    print("3. Création du fichier ref_data.csv (60 000 lignes)...")
    all_embedded = np.vstack([train_embedded, test_embedded])
    all_targets = np.concatenate([y_train, y_test])

    feature_cols = [f"feature_{i}" for i in range(all_embedded.shape[1])]
    ref_df = pd.DataFrame(all_embedded, columns=feature_cols)
    ref_df[TARGET] = all_targets
    ref_df.to_csv("data/ref_data.csv", index=False)

    # 5. Entraînement du modèle final
    print("4. Entraînement du Random Forest...")
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_SEED)
    model.fit(train_embedded, y_train)

    # 6. Mesures de performance sur le Test réduit
    y_pred = model.predict(test_embedded)
    print("\n=== PERFORMANCES (SUR TEST RÉDUIT) ===")
    print(f"Précision : {precision_score(y_test, y_pred):.4f}")
    print(f"Rappel    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print("======================================\n")

    # 7. Sauvegarde des Artifacts pour l'API
    print("5. Export des pickles dans /artifacts...")
    artifacts_dir = Path("artifacts")
    save_pickle(model, artifacts_dir / "model.pkl")
    save_pickle(pca, artifacts_dir / "embedding.pkl")
    save_pickle(preprocessor, artifacts_dir / "preprocessor.pkl")

    # Sauvegarde des métadonnées pour l'API
    metadata = {
        "embedding_dim": 32,
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES
        }
    }
    (artifacts_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    
    print("Succès ! Tout est prêt pour la mise en production.")

if __name__ == "__main__":
    main()
