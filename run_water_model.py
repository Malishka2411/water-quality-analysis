import os, sys
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

SCALER_PATH = "scaler.pkl"
MODEL_PATH  = "naive_bayes_model.pkl"
DATA_PATH   = "water_potability.csv"
OUTPUT_PRED = "predictions.csv"
LABEL_COLUMN = "Potability"

def load_object(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return joblib.load(path)

def main():
    for p in (SCALER_PATH, MODEL_PATH, DATA_PATH):
        if not os.path.exists(p):
            print(f"ERROR: Required file not found: {p}")
            sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print("Data shape:", df.shape)

    if LABEL_COLUMN in df.columns:
        X = df.drop(columns=[LABEL_COLUMN]).copy()
        y = df[LABEL_COLUMN].copy()
        has_labels = True
    else:
        X = df.copy()
        y = None
        has_labels = False

    scaler = load_object(SCALER_PATH)
    model  = load_object(MODEL_PATH)

    X = X.fillna(X.mean())
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)

    out = df.copy()
    out["predicted_Potability"] = preds
    out.to_csv(OUTPUT_PRED, index=False)

    print("Predictions saved to:", OUTPUT_PRED)

    if has_labels:
        print("\nAccuracy:", accuracy_score(y, preds))
        print("\nClassification Report:\n", classification_report(y, preds))
        print("\nConfusion Matrix:\n", confusion_matrix(y, preds))

if __name__ == "__main__":
    main()
