import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

CSV = os.path.join("data", "clinical_genomic.csv")
MODEL_OUT = os.path.join("models", "tabular_model.joblib")

def preprocess(df: pd.DataFrame):
    df = df.copy()

    # Basic cleaning / typing
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["egfr"] = pd.to_numeric(df["egfr"], errors="coerce")
    df["kras"] = pd.to_numeric(df["kras"], errors="coerce")
    df["tp53"] = pd.to_numeric(df["tp53"], errors="coerce")

    # Categorical to numeric
    df["gender"] = df["gender"].fillna("Female").map({"Female":0, "Male":1})
    df["smoking"] = df["smoking"].fillna("No").map({"No":0, "Yes":1})
    df["family"] = df["family"].fillna("No").map({"No":0, "Yes":1})

    # Impute simple medians
    for col in ["age", "egfr", "kras", "tp53"]:
        df[col] = df[col].fillna(df[col].median())

    features = ["age","gender","smoking","family","egfr","kras","tp53"]
    X = df[features].values.astype(float)
    y = df["label"].astype(int).values

    return X, y, features

def main():
    assert os.path.exists(CSV), f"Missing {CSV}"
    os.makedirs("models", exist_ok=True)

    df = pd.read_csv(CSV)
    X, y, features = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # LogisticRegression is nice because coefficients give contributions
    clf = LogisticRegression(max_iter=500, class_weight="balanced", solver="liblinear")
    clf.fit(X_train_s, y_train)

    # Eval
    prob_test = clf.predict_proba(X_test_s)[:,1]
    auc = roc_auc_score(y_test, prob_test)
    acc = accuracy_score(y_test, (prob_test>=0.5).astype(int))
    print(f"[Tabular] AUC: {auc:.3f} | ACC: {acc:.3f}")

    # Save model + scaler + feature names
    artefact = {
        "model": clf,
        "scaler": scaler,
        "features": features
    }
    joblib.dump(artefact, MODEL_OUT)
    print(f"✅ Saved tabular model to {MODEL_OUT}")

if __name__ == "__main__":
    main()
