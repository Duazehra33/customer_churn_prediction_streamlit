
import pandas as pd
import joblib

from pathlib import Path


MODEL_PATH = Path("models/best_churn_pipeline.joblib")


def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Train a model first."
        )

    return joblib.load(MODEL_PATH)


def predict_customer(customer_data, model=None):
    if model is None:
        model = load_trained_model()

    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])

    prediction = model.predict(customer_data)[0]

    probability = model.predict_proba(customer_data)[0][1]

    return {
        "prediction": int(prediction),
        "churn_probability": float(probability),
        "result": "Likely to Churn" if prediction == 1 else "Likely to Stay"
    }
