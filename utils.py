import joblib

import os

import time

from train import (X_train, X_test, y_train, y_test, y_prob, model, best_threshold, find_best_threshold)

# =========================
# 7. SAVE TEST SAMPLES
# =========================
fraud_sample = X_test[y_test == 1].iloc[0].to_dict()
normal_sample = X_test[y_test == 0].iloc[0].to_dict()

print("\n=== COPY THESE FOR API TESTING ===")
print("\nFRAUD SAMPLE:\n", fraud_sample)
print("\nNORMAL SAMPLE:\n", normal_sample)

# =========================
# FIND HIGH CONFIDENCE FRAUD
# =========================
fraud_probs = y_prob[y_test == 1]
fraud_data = X_test[y_test == 1]

# Get index of highest probability fraud
max_index = fraud_probs.argmax()

strong_fraud_sample = fraud_data.iloc[max_index].to_dict()

print("\n🔥 STRONG FRAUD SAMPLE (USE THIS FOR BLOCK):\n")
print(strong_fraud_sample)

train_stats = { "mean" : X_train.mean().to_dict(), "std" : X_train.std().to_dict() }


# =========================
# 8. SAVE MODEL
# =========================



# Choose your target folder
save_dir = r"C:\Users\Mugundhan\Git_Fraud_detection_model\models"   

# Ensure the folder exists
os.makedirs(save_dir, exist_ok=True)

# Create versioned filename
version = int(time.time())
filename = f"fraud_model_v{version}.pkl"

# Full path
filepath = os.path.join(save_dir, filename)

# Save model bundle
joblib.dump({
    "model": model,
    "threshold": best_threshold,
    "train_stats": train_stats
}, filepath)

print("\n✅ Model saved at:", filepath)

