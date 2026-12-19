import warnings
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from models import evaluate_10fold_cv
from preprocessing import load_and_audit_ctg, load_config, setup_logger

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def get_baseline_models(seed: int = 42) -> dict:
    """
    Returns the 6 classical baselines from Piri & Mohapatra (2021) / Alkhamees (2022, Fig. 7)
    plus XGBoost as an extended boosting benchmark.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ]),
        "SVM (Linear)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", random_state=seed)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=seed)),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(random_state=seed)),
        ]),
        "Gaussian Naive Bayes": Pipeline([
            ("clf", GaussianNB()),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.1,
                    max_depth=5,
                    eval_metric="mlogloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]),
    }


def run_baselines(X, y, cfg: dict, seed: int = 42) -> pd.DataFrame:
    logger = setup_logger()
    n_folds = cfg["project"]["n_folds"]
    models = get_baseline_models(seed=seed)

    logger.info("=" * 65)
    logger.info(f"PHASE 4A: BASELINE SUITE BENCHMARK (10-Fold CV, Seed={seed})")

    records = []
    for name, pipe in models.items():
        res = evaluate_10fold_cv(pipe, X, y, n_folds=n_folds, seed=seed)
        records.append({
            "model": name,
            "seed": seed,
            "accuracy_pct": round(res["accuracy_pct"], 4),
            "weighted_precision": round(res["weighted_precision"], 4),
            "weighted_recall": round(res["weighted_recall"], 4),
            "weighted_f1": round(res["weighted_f1"], 4),
            "macro_f1": round(res["macro_f1"], 4),
        })
        logger.info(
            f"{name:<22} | Acc: {res['accuracy_pct']:6.2f}% | "
            f"wF1: {res['weighted_f1']:.4f} | mF1: {res['macro_f1']:.4f}"
        )

    df_out = pd.DataFrame(records).sort_values("accuracy_pct", ascending=False)
    out_csv = "results/baselines_results.csv"
    df_out.to_csv(out_csv, index=False)
    logger.info(f"Saved baseline results to {out_csv}")
    return df_out


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    X, y, _ = load_and_audit_ctg("config.yaml")
    df_base = run_baselines(X, y, cfg, seed=42)
    print("\nBaseline Benchmark Summary (Seed 42):")
    print(df_base.to_string(index=False))
