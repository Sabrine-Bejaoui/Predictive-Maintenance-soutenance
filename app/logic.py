from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_data():
    return pd.read_csv(ROOT / "data" / "ai4i2020.csv")


def load_model():
    model = joblib.load(ROOT / "artifacts" / "final_model.joblib")
    meta = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    return model, meta


def predict_one(model, machine_type, air_temp, process_temp, rpm, torque, wear):
    row = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear
    }])
    return float(model.predict_proba(row)[0, 1])
