import pandas as pd
from pathlib import Path
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.ui.workspace import Workspace
import joblib

# Configuration des chemins locaux pour le TP [cite: 29, 48]
DATA_DIR = Path("../data")
WORKSPACE_NAME = "workspace"
REF_PATH = DATA_DIR / "ref_data.csv"
PROD_PATH = DATA_DIR / "prod_data.csv"

def create_report():
    try:
        # 1. Chargement des données [cite: 152]
        if not REF_PATH.exists():
            print(f"Erreur : Référence manquante à {REF_PATH}")
            return
            
        # Chargement de ref_df (données de référence) [cite: 154]
        ref_df = pd.read_csv(REF_PATH)
        
        if not PROD_PATH.exists():
            print("En attente de prod_data.csv (générez des feedbacks via la webapp)...")
            return

        # Chargement de prod_df (données réelles + feedback) [cite: 155]
        prod_df = pd.read_csv(PROD_PATH)
        
        # 2. Préparation des colonnes pour Evidently [cite: 170]
        # Evidently nécessite les noms 'target' et 'prediction' pour la classification
        ref_df = ref_df.rename(columns={'is_fraud': 'target'})
        if 'is_fraud' in prod_df.columns:
            prod_df = prod_df.rename(columns={'is_fraud': 'target'})

        try:
            # Chemin vers ton modèle (ajuste selon ta structure, ex: ../serving/models/model.pkl)
            model_path = Path("../artifacts/model.pkl") 
            if model_path.exists():
                model = joblib.load(model_path)
                # On ne garde que les colonnes de features (ex: feature_0 à feature_31)
                X_ref = ref_df.drop(columns=['target'], errors='ignore')
                ref_df['prediction'] = model.predict(X_ref)
                print(" Prédictions réelles générées pour la référence.")
            else:
                ref_df['prediction'] = ref_df['target']
                print(" Modèle non trouvé, utilisation d'une prédiction parfaite pour la réf.")
        except Exception as e:
            print(f" Erreur lors des prédictions réf : {e}")
            ref_df['prediction'] = ref_df['target']
    except Exception as e:
        print(f"Erreur lors de la lecture : {e}")
        return

    # 3. Configuration du rapport [cite: 150, 151, 179]
    # On inclut le Data Drift et toutes les métriques de classification demandées
    report = Report(metrics=[
        DataDriftPreset(),
        ClassificationPreset(),
    ])

    # Correction du NameError : on utilise bien ref_df ici
    report.run(reference_data=ref_df, current_data=prod_df)

    # 4. Sauvegarde dans le Workspace Evidently 
    ws = Workspace.create(WORKSPACE_NAME)
    
    project_name = "Fraud Detection Monitoring"
    project = next((p for p in ws.list_projects() if p.name == project_name), None)
    
    if project is None:
        project = ws.create_project(project_name)
    
    # Ajout du rapport au projet
    ws.add_report(project.id, report)
    print(f"Rapport de performance et de drift ajouté au projet {project_name}.")

if __name__ == "__main__":
    create_report()