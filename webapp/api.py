import os
from datetime import datetime
from typing import Any, Dict

import requests
import streamlit as st

DEFAULT_API_URL = os.environ.get("SERVING_URL", "http://serving-api:8080")
PREDICT_ENDPOINT = f"{DEFAULT_API_URL.rstrip('/')}/predict"
FEEDBACK_ENDPOINT = f"{DEFAULT_API_URL.rstrip('/')}/feedback"

st.set_page_config(page_title="Fraud Webapp", page_icon="🛡️", layout="centered")

st.title("Détection de fraude – Interface Web")
st.caption("Envoie des transactions vers l'API FastAPI pour obtenir une prédiction")


@st.cache_data(show_spinner=False)
def _example_payload() -> Dict[str, Any]:
    return {
        "trans_date_trans_time": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "category": "shopping_net",
        "gender": "M",
        "state": "NY",
        "amt": 100.0,
        "city_pop": 100000,
        "lat": 40.7,
        "long": -73.9,
        "merch_lat": 40.7,
        "merch_long": -73.9,
        "zip": 10001,
    }


def _collect_inputs() -> Dict[str, Any]:
    example = _example_payload()
    col1, col2 = st.columns(2)

    with col1:
        ts = st.text_input("Horodatage (YYYY-MM-DD HH:MM:SS)", example["trans_date_trans_time"])
        category = st.text_input("Catégorie", example["category"])
        gender = st.selectbox("Genre", ["M", "F"], index=0)
        state = st.text_input("État", example["state"])
        zip_code = st.number_input("ZIP", value=int(example["zip"]), step=1)
    with col2:
        amt = st.number_input("Montant", value=float(example["amt"]), step=1.0)
        city_pop = st.number_input("Population de la ville", value=int(example["city_pop"]), step=100)
        lat = st.number_input("Latitude", value=float(example["lat"]))
        lon = st.number_input("Longitude", value=float(example["long"]))
        merch_lat = st.number_input("Latitude marchand", value=float(example["merch_lat"]))
        merch_lon = st.number_input("Longitude marchand", value=float(example["merch_long"]))

    return {
        "trans_date_trans_time": ts,
        "category": category,
        "gender": gender,
        "state": state,
        "amt": amt,
        "city_pop": city_pop,
        "lat": lat,
        "long": lon,
        "merch_lat": merch_lat,
        "merch_long": merch_lon,
        "zip": int(zip_code),
    }


def _call_predict(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        response = requests.post(PREDICT_ENDPOINT, json=payload, timeout=10)
    except requests.RequestException as exc:
        raise RuntimeError(f"Erreur de connexion à l'API: {exc}") from exc

    if response.status_code != 200:
        raise RuntimeError(f"Erreur API {response.status_code}: {response.text}")
    return response.json()


def _call_feedback(payload: Dict[str, Any], feedback_label: int) -> Dict[str, Any]:
    feedback_payload = {**payload, "feedback_label": feedback_label}
    try:
        response = requests.post(FEEDBACK_ENDPOINT, json=feedback_payload, timeout=10)
    except requests.RequestException as exc:
        raise RuntimeError(f"Erreur de connexion à l'API feedback: {exc}") from exc

    if response.status_code != 200:
        raise RuntimeError(f"Erreur API feedback {response.status_code}: {response.text}")
    return response.json()


with st.form("prediction_form"):
    user_payload = _collect_inputs()
    submitted = st.form_submit_button("Prédire")

if submitted:
    with st.spinner("Requête en cours..."):
        try:
            result = _call_predict(user_payload)
        except Exception as exc:  # keep broad to surface to user
            st.error(str(exc))
        else:
            preds = result.get("predictions", [])
            probas = result.get("probabilities", [])
            st.success(f"Prédiction: {preds[0] if preds else 'N/A'}")
            if probas:
                st.info(f"Probabilité de fraude: {probas[0]:.3f}")

            # Store the result in session for feedback form
            st.session_state.prediction_result = result
            st.session_state.user_payload = user_payload

# Feedback form (only show if we have a prediction)
if "prediction_result" in st.session_state and "user_payload" in st.session_state:
    st.divider()
    st.subheader("Valider la prédiction")
    col1, col2 = st.columns(2)
    with col1:
        feedback_label = st.radio("Cette transaction est:", ["Légitime (0)", "Frauduleuse (1)"], index=0)
    with col2:
        label_int = 1 if feedback_label == "Frauduleuse (1)" else 0
        submit_feedback = st.button("Enregistrer le feedback")

    if submit_feedback:
        with st.spinner("Enregistrement du feedback..."):
            try:
                feedback_result = _call_feedback(st.session_state.user_payload, label_int)
                st.success(f"Feedback enregistré ! ({feedback_result['stored']} transactions en base)")
                if feedback_result.get("retrained"):
                    st.info("✅ Modèle réentraîné (seuil atteint)")
                # Clear session so form disappears
                del st.session_state.prediction_result
                del st.session_state.user_payload
                st.rerun()
            except Exception as exc:
                st.error(f"Erreur lors de l'enregistrement : {str(exc)}")

st.divider()
st.caption(
    "Bouton bonus : déclencherait l'agent IA (n8n + LLM) pour notifier l'utilisateur."
)
notify = st.button("Notifier l'utilisateur")
if notify:
    st.warning("Intégration agent IA non implémentée dans cette version.")

