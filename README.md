🚀 Fraud Detection ML System

📌 Problem

Fraud detection is a highly imbalanced classification problem where missing fraud (False Negatives) is costly. Traditional accuracy-based models fail in such scenarios.

---

🎯 Objective

Build a production-ready fraud detection system that:

- Handles imbalanced data
- Optimizes business cost (FN vs FP)
- Detects data drift
- Logs predictions
- Supports monitoring & retraining

---

🧠 Approach

1. Model

- Algorithm: XGBoost
- Handling imbalance using "scale_pos_weight"
- Evaluated using Precision, Recall, Confusion Matrix

---

2. Threshold Optimization

Instead of default 0.5:

- Optimized using business objective:
  - 70% Recall (avoid missing fraud)
  - 30% Precision

---

3. Decision System

- APPROVE → Low risk
- REVIEW → Medium risk
- BLOCK → High risk

---

4. Drift Detection

- Statistical monitoring (mean shift)
- Flags features when distribution changes

---

5. Logging System

- Stores predictions in CSV
- Tracks:
  - probability
  - decision
  - features
  - drift flags

---

6. Monitoring APIs

- "/predict" → real-time prediction
- "/fraud_rate" → fraud percentage
- "/trend" → hourly probability trends

---

7. Model Versioning

- Saves models with timestamp versions
- API loads latest model dynamically

---

🧪 Sample Output

{
  "probability": 0.76,
  "decision": "BLOCK",
  "drift_detected": ["feature_9"],
  "retrain_recommended": false
}

---

⚙️ Tech Stack

- Python
- XGBoost
- FastAPI
- Pandas
- Scikit-learn

---

🚀 Future Improvements

- Use database instead of CSV
- Add dashboard (Grafana / Streamlit)
- Auto retraining pipeline
- Deploy using Docker + Cloud

---

💡 Key Learning

This project focuses not just on ML modeling, but on building a production-ready ML system with monitoring, drift detection, and business-aware decision logic.

