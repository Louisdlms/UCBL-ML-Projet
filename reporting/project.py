import os
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.legacy.ui.workspace import Workspace
from evidently.legacy.pipeline.column_mapping import ColumnMapping

# 1. Setup des chemins
data_path = "/data" if os.path.exists("/data") else "./data"
project_path = "/app/evidently_project"
os.makedirs(project_path, exist_ok=True)

# 2. Chargement des données
try:
    ref_df = pd.read_csv(os.path.join(data_path, "ref_data.csv"))
    prod_df = pd.read_csv(os.path.join(data_path, "prod_data.csv"))
    print("✓ Données chargées")
except Exception as e:
    print(f"Erreur CSV : {e}")
    exit(1)

if ref_df.empty or prod_df.empty:
    print("Erreur : données vides, impossible de générer un dashboard")
    exit(1)

# 3. Mapping (Plus stable que DataDefinition dans ta version)
numeric_features = [c for c in ref_df.columns if c.startswith("feature_")]

# S'assure que la colonne prediction existe aussi dans la référence (ClassificationPreset la réclame)
if "prediction" not in ref_df.columns:
    ref_df["prediction"] = ref_df["is_fraud"]

column_mapping = ColumnMapping(
    target="is_fraud",
    prediction="prediction",
    numerical_features=numeric_features
)

# 4. Workspace et Projet
ws = Workspace(project_path)

# On récupère ou on crée le projet proprement
project = next((p for p in ws.list_projects() if p.name == "Fraud Monitoring"), None)
if not project:
    project = ws.create_project(name="Fraud Monitoring")

# 5. Création du rapport avec les presets standards
# DataDrift (détecte les changements de distribution) + DataSummary (stats globales)
report = Report(metrics=[
    DataDriftPreset(),
    DataSummaryPreset()
])

# 6. Exécution
try:
    print("Analyse en cours...")
    report.run(
        reference_data=ref_df,
        current_data=prod_df
    )
    
    # On ajoute le rapport au projet (nouvelle API)
    ws.add_run(project.id, report._inner_suite)
    print("✓ DASHBOARD MIS À JOUR !")
    print(f"Lien : http://localhost:8082")

except Exception as e:
    import traceback
    print(f"Erreur lors du run : {e}")
    traceback.print_exc()
    exit(1)