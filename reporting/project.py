import os
from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report, presets
from evidently.sdk import panels
from evidently.ui.workspace import Workspace

DEFAULT_DATA_DIR = Path("/data")
LOCAL_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR = DEFAULT_DATA_DIR if DEFAULT_DATA_DIR.exists() else LOCAL_DATA_DIR

DEFAULT_WORKSPACE_DIR = Path("/app/workspace")
WORKSPACE_DIR = DEFAULT_WORKSPACE_DIR if DEFAULT_WORKSPACE_DIR.parent.exists() else Path("./workspace")
REF_PATH = DATA_DIR / "ref_data.csv"
PROD_PATH = DATA_DIR / "prod_data.csv"


def load_or_bootstrap_prod(ref_df: pd.DataFrame) -> pd.DataFrame:
    if PROD_PATH.exists():
        return pd.read_csv(PROD_PATH)
    # Bootstrap a minimal prod_data from reference data to keep the dashboard running
    prod_df = ref_df.copy()
    if "prediction" not in prod_df.columns:
        prod_df["prediction"] = prod_df["is_fraud"]
    prod_df.to_csv(PROD_PATH, index=False)
    return prod_df


def get_workspace() -> Workspace:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    return Workspace(str(WORKSPACE_DIR))


def get_or_create_project(ws: Workspace, name: str, description: str = ""):
    for proj in ws.list_projects():
        if proj.name == name:
            return proj
    return ws.create_project(name=name, description=description)


def main() -> None:
    if not REF_PATH.exists():
        raise FileNotFoundError(f"Référence manquante: {REF_PATH}")

    ref_df = pd.read_csv(REF_PATH)
    prod_df = load_or_bootstrap_prod(ref_df)

    if "prediction" not in prod_df.columns:
        prod_df["prediction"] = prod_df.get("is_fraud", 0)
    if "prediction" not in ref_df.columns:
        ref_df["prediction"] = ref_df.get("is_fraud", 0)

    # Rename to Evidently-friendly defaults
    ref_df = ref_df.rename(columns={"is_fraud": "target"})
    prod_df = prod_df.rename(columns={"is_fraud": "target"})

    feature_cols = [c for c in ref_df.columns if c.startswith("feature_")]
    data_def = DataDefinition(
        numerical_columns=feature_cols,
        classification=[BinaryClassification(target="target", prediction_labels="prediction")],
    )

    ref_ds = Dataset.from_pandas(ref_df, data_definition=data_def)
    prod_ds = Dataset.from_pandas(prod_df, data_definition=data_def)

    report = Report(metrics=[presets.DataDriftPreset(), presets.ClassificationPreset()])
    snapshot = report.run(reference_data=ref_ds, current_data=prod_ds)

    reports_dir = WORKSPACE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(reports_dir / "latest.html")
    snapshot.save_json(reports_dir / "latest.json")

    ws = get_workspace()
    project = get_or_create_project(ws, name="fraud-monitoring", description="Fraud monitoring dashboard")
    ws.add_run(project.id, snapshot, name="latest", include_data=False)

    # Ensure at least one panel exists so the UI is not empty
    overview_tab = "Overview"
    text = panels.text_panel(
        title="Fraud monitoring",
        description="DataDrift + Classification presets. Latest run shown as snapshot.",
    )
    try:
        project.dashboard.add_panel(text, tab=overview_tab)
    except Exception:
        # Dashboard may already exist; ignore duplicate errors
        pass


if __name__ == "__main__":
    main()
