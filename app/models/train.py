from pathlib import Path

import joblib
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

Path("data").mkdir(exist_ok=True)
Path("models_store").mkdir(exist_ok=True)

# 1. Download dataset
df = fetch_openml(name="credit-g", version=1, as_frame=True).frame
df["target"] = (df["class"] == "bad").astype(int)  # 1 = default risk
df = df.drop(columns=["class"])
df.to_csv("data/credit.csv", index=False)

# 2. Numeric columns only (kept simple)
FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]
X = df[FEATURES]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Save reference data (drift will be compared against this)
X_train.to_csv("data/reference.csv", index=False)

# 4. Train and evaluate
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print(f"Test AUC: {auc:.3f}")

# 5. Save model
joblib.dump(model, "models_store/model.pkl")
print("Model saved: models_store/model.pkl")