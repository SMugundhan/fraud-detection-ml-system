from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os
from datetime import datetime

# =========================
# PATH CONFIG (VERY IMPORTANT)
# =========================

BASE_DIR = r"C:\Users\Mugundhan\Git_Fraud_detection_model"

MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "predictions_log.csv")

COLUMNS = [
    "timestamp", "probability", "decision",
    *[f"feature_{i}" for i in range(10)],
    "drift_features", "retrain_flag"
]

# =========================
# INIT LOG FILE (SAFE)
# =========================
if not os.path.exists(LOG_FILE):
    print("📁 Creating log file:", LOG_FILE)
    pd.DataFrame(columns=COLUMNS).to_csv(LOG_FILE, index=False)
else:
    print("📁 Log file exists:", LOG_FILE)


# =========================
# LOAD LATEST MODEL
# =========================
def get_latest_model():

    files = [f for f in os.listdir(MODEL_DIR)
             if f.startswith("fraud_model_v") and f.endswith(".pkl")]

    if not files:
        raise Exception("❌ No model files found in " + MODEL_DIR)

    files.sort(reverse=True)

    latest_file = files[0]
    latest_path = os.path.join(MODEL_DIR, latest_file)

    print("🚀 Loading model:", latest_path)

    return joblib.load(latest_path)


bundle = get_latest_model()

model = bundle["model"]
BEST_THRESHOLD = bundle["threshold"]
TRAIN_STATS = bundle["train_stats"]

app = FastAPI()


# =========================
# INPUT SCHEMA
# =========================
class Transaction(BaseModel):
    feature_0: float
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float
    feature_5: float
    feature_6: float
    feature_7: float
    feature_8: float
    feature_9: float


# =========================
# LOGGING (FIXED)
# =========================
def log_prediction(input_df, prob, decision, drift, retrain_flag):

    try:
        log_entry = {
            "timestamp": datetime.now(),
            "probability": prob,
            "decision": decision,
            "drift_features": str(drift),
            "retrain_flag": retrain_flag
        }

        for col in input_df.columns:
            log_entry[col] = input_df[col].iloc[0]

        log_df = pd.DataFrame([log_entry])

        print("📝 Attempting to write log...")
        print(log_df)

        log_df.to_csv(
            LOG_FILE,
            mode='a',
            header=False,
            index=False
        )

        print("✅ Log write SUCCESS")

    except Exception as e:
        print("❌ LOG WRITE FAILED:", e)



# =========================
# BUSINESS LOGIC
# =========================
def fraud_system(prob):

    if prob < BEST_THRESHOLD:
        return "APPROVE"
    elif prob < (BEST_THRESHOLD * 2):
        return "REVIEW"
    else:
        return "BLOCK"


def detect_drift(input_df, train_stats, threshold=2.0):

    drift_features = []

    for col in input_df.columns:

        train_mean = train_stats["mean"][col]
        train_std = train_stats["std"][col]

        input_value = input_df[col].iloc[0]

        shift = abs(input_value - train_mean) / (train_std + 1e-6)

        if shift > threshold:
            drift_features.append(col)

    return drift_features


def check_retrain_needed(drift_features, threshold=3):
    return len(drift_features) >= threshold


# =========================
# ROUTES
# =========================

@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


@app.post("/predict")
def predict(transaction: Transaction):

    df = pd.DataFrame([transaction.dict()])

    prob = model.predict_proba(df)[0][1]

    decision = fraud_system(prob)

    drift = detect_drift(df, TRAIN_STATS)

    retrain_flag = check_retrain_needed(drift)

    log_prediction(df, prob, decision, drift, retrain_flag)

    return {
        "probability": float(prob),
        "threshold_used": float(BEST_THRESHOLD),
        "decision": decision,
        "drift_detected": drift,
        "retrain_recommended": retrain_flag
    }


@app.get("/trend")
def trend():

    try:
        df = pd.read_csv(LOG_FILE)

        if df.empty:
            return {"message": "No data yet"}

        total = len(df)
        fraud = len(df[df["decision"] == "BLOCK"])

        return {
            "total_predictions": total,
            "fraud_cases": fraud,
            "fraud_rate": fraud / total
        }

    except Exception as e:
        return {"error": str(e)}


@app.get("/fraud_rate")
def fraud_rate():

    try:
        df = pd.read_csv(LOG_FILE)

        if df.empty:
            return {"message": "No data yet"}

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour"] = df["timestamp"].dt.hour

        trend = df.groupby("hour")["probability"].mean().to_dict()

        return {"trend": trend}

    except Exception as e:
        return {"error": str(e)}





