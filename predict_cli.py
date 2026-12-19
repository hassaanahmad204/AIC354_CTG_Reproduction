import sys
sys.path.insert(0, "src")

import numpy as np
from preprocessing import load_and_audit_ctg, load_config
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

LABELS = {0: "Normal", 1: "Suspect", 2: "Pathologic"}


def main():
    cfg = load_config("config.yaml")
    X, y, feat_names = load_and_audit_ctg("config.yaml")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print(f"\nDemo model ready (Hold-out test size: {len(X_test)} CTG records).")

    while True:
        raw = input(f"\nEnter test sample index (0–{len(X_test)-1}) or 'q' to quit: ").strip()
        if raw.lower() == "q":
            break
        try:
            idx = int(raw)
            sample = X_test[idx : idx + 1]
            pred = int(model.predict(sample)[0])
            probs = model.predict_proba(sample)[0]
            print(f"  True State      : {LABELS[int(y_test[idx])]}")
            print(f"  Predicted State : {LABELS[pred]}")
            print(
                f"  Probabilities   : Normal={probs[0]:.3f} | "
                f"Suspect={probs[1]:.3f} | Pathologic={probs[2]:.3f}"
            )
        except (ValueError, IndexError):
            print("  Invalid index. Please enter a number in range or 'q'.")


if __name__ == "__main__":
    main()
