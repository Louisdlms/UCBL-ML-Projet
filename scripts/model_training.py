import argparse
import json
from pathlib import Path
from typing import Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "is_fraud"
CATEGORICAL_FEATURES = ["category", "gender", "state"]
NUMERIC_FEATURES = [
    "amt",
    "city_pop",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
    "zip",
    "transaction_hour",
    "transaction_dayofweek",
    "transaction_month",
]
DEFAULT_EMBEDDING_DIM = 32
RANDOM_SEED = 42


def load_dataset(csv_path: Path, sample_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if sample_rows is not None:
        df = df.sample(n=sample_rows, random_state=RANDOM_SEED)
    return add_time_features(df)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    dt = pd.to_datetime(enriched["trans_date_trans_time"])
    enriched["transaction_hour"] = dt.dt.hour
    enriched["transaction_dayofweek"] = dt.dt.dayofweek
    enriched["transaction_month"] = dt.dt.month
    return enriched


def select_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    missing = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    features = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    target = df[TARGET]
    return features, target


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_embedding(n_components: int) -> PCA:
    return PCA(n_components=n_components, random_state=RANDOM_SEED)


def build_model() -> LogisticRegression:
    return LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
        class_weight="balanced",
        solver="lbfgs",
    )


def to_feature_frame(vectors: np.ndarray, target: Iterable[int]) -> pd.DataFrame:
    feature_cols = [f"feature_{idx}" for idx in range(vectors.shape[1])]
    frame = pd.DataFrame(vectors, columns=feature_cols)
    frame[TARGET] = list(target)
    return frame


def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def save_ref_data(vectors: np.ndarray, target: Iterable[int], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = to_feature_frame(vectors, target)
    frame.to_csv(destination, index=False)


def save_metadata(preprocessor: ColumnTransformer, embedding: PCA, path: Path) -> None:
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    encoded_dim = len(encoder.get_feature_names_out())
    metadata = {
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "embedding_dim": embedding.n_components,
        "encoder_feature_count": encoded_dim,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2))


def extract_fitted_components(preprocessor: ColumnTransformer) -> tuple[StandardScaler, OneHotEncoder]:
    numeric_scaler: StandardScaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    categorical_encoder: OneHotEncoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    return numeric_scaler, categorical_encoder


def train_and_export(
    input_csv: Path,
    ref_data_path: Path,
    artifacts_dir: Path,
    embedding_dim: int,
    sample_rows: int | None,
) -> None:
    df = load_dataset(input_csv, sample_rows=sample_rows)
    X, y = select_features(df)

    preprocessor = build_preprocessor()
    embedding = build_embedding(embedding_dim)
    model = build_model()

    processed = preprocessor.fit_transform(X)
    embedded = embedding.fit_transform(processed)
    model.fit(embedded, y)

    save_ref_data(embedded, y, ref_data_path)

    scaler, encoder = extract_fitted_components(preprocessor)
    save_pickle(scaler, artifacts_dir / "scaler.pkl")
    save_pickle(encoder, artifacts_dir / "encoder.pkl")
    save_pickle(embedding, artifacts_dir / "embedding.pkl")
    save_pickle(model, artifacts_dir / "model.pkl")
    save_metadata(preprocessor, embedding, artifacts_dir / "metadata.json")



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fraud model and export artifacts.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/fraudTrain.csv"),
        help="Path to the raw training CSV.",
    )
    parser.add_argument(
        "--ref-data-path",
        type=Path,
        default=Path("data/ref_data.csv"),
        help="Where to write the embedded reference data.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to store serialized artifacts.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=DEFAULT_EMBEDDING_DIM,
        help="Number of PCA components for the embedding layer.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional row count for quick local runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_export(
        input_csv=args.input_csv,
        ref_data_path=args.ref_data_path,
        artifacts_dir=args.artifacts_dir,
        embedding_dim=args.embedding_dim,
        sample_rows=args.sample_rows,
    )


if __name__ == "__main__":
    main()
