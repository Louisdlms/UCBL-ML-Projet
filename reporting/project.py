import pandas as pd
from pathlib import Path
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.ui.workspace import Workspace
from evidently.pipeline.column_mapping import ColumnMapping
import joblib
import os

# Chemins (Docker vs Local)
DATA_DIR = Path("/data") if Path("/data").exists() else Path("../data")
ARTIFACTS_DIR = Path("/artifacts") if Path("/artifacts").exists() else Path("../artifacts")
WORKSPACE_NAME = "workspace"

REF_PATH = DATA_DIR / "ref_data.csv"
PROD_PATH = DATA_DIR / "prod_data.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"

def create_report():
    try:
        # 1. Chargement
        if not REF_PATH.exists() or not PROD_PATH.exists():
            print("Données manquantes.")
            return
            
        ref_df = pd.read_csv(REF_PATH)
        prod_df = pd.read_csv(PROD_PATH)
        
        # 2. Préparation des colonnes
        ref_df = ref_df.rename(columns={'is_fraud': 'target'})
        if 'is_fraud' in prod_df.columns:
            prod_df = prod_df.rename(columns={'is_fraud': 'target'})

        # Prédictions pour la référence
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
            feature_cols = [c for c in ref_df.columns if c.startswith("feature_")]
            ref_df['prediction'] = model.predict(ref_df[feature_cols])
            print("Prédictions générées.")
        else:
            ref_df['prediction'] = ref_df['target']

        # --- CORRECTION CRUCIALE DES TYPES ---
        # On reste sur des ENTIERS (int), c'est le plus stable pour Evidently
        for df in [ref_df, prod_df]:
            df.dropna(subset=['target', 'prediction'], inplace=True)
            df['target'] = pd.to_numeric(df['target']).astype(int)
            df['prediction'] = pd.to_numeric(df['prediction']).astype(int)

        # 3. Mapping
        cm = ColumnMapping()
        cm.target = 'target'
        cm.prediction = 'prediction'
        cm.task = 'classification'
        # On ne définit PAS target_names ici pour laisser Evidently les détecter tout seul
        # Cela évite l'erreur "Values not presented in target_names"
        cm.pos_label = 1 

        # 4. Rapport
        report = Report(metrics=[
            DataDriftPreset(),
            ClassificationPreset(),
        ])

        print("Calcul du rapport...")
        report.run(reference_data=ref_df, current_data=prod_df, column_mapping=cm)

        # 5. Workspace
        ws = Workspace.create(WORKSPACE_NAME)
        project_name = "Fraud Detection Monitoring"
        project = next((p for p in ws.list_projects() if p.name == project_name), None)
        if project is None:
            project = ws.create_project(project_name)
        
        ws.add_report(project.id, report)
        print(f"Rapport ajouté avec succès.")

    except Exception as e:
        print(f"Erreur : {e}")

if __name__ == "__main__":
    create_report()