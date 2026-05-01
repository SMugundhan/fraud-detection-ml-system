# =========================
# 1. IMPORTS
# =========================
import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, confusion_matrix
from xgboost import XGBClassifier


# =========================
# 2. CREATE DATA
# =========================
X, y = make_classification(
    n_samples=5000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.98, 0.02],
    random_state=42
)

X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
y = pd.Series(y, name="Target")


# =========================
# 3. SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# =========================
# 4. MODEL
# =========================
model = XGBClassifier(
    scale_pos_weight=20,
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=5,
    gamma=1,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='aucpr'
)

model.fit(X_train, y_train)


# =========================
# 5. PROBABILITY DEBUG
# =========================
y_prob = model.predict_proba(X_test)[:, 1]

print("\n===== DEBUG: Probability Distribution =====")
print("Min Prob:", y_prob.min())
print("Max Prob:", y_prob.max())
print("Mean Prob:", y_prob.mean())
print("\nSample probs:", y_prob[:20])


# =========================
# 6. FIND BEST THRESHOLD
# =========================
def find_best_threshold(y_true, y_prob):
    thresholds = np.linspace(0.01, 0.5, 50)

    best_t = 0.1
    best_score = 0

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred)

        score = (0.7 * recall) + (0.3 * precision)

        if score > best_score:
            best_score = score
            best_t = t

    print("\nBest Score:", best_score)
    return best_t

best_threshold = find_best_threshold(y_test, y_prob)

print("\nBest Threshold:", best_threshold)
