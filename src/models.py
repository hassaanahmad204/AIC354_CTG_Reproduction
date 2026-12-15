import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from preprocessing import load_and_audit_ctg, load_config, setup_logger

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def build_protocol_a1_slp(learning_rate: float, seed: int) -> Pipeline:
    """
    Protocol A1: True 0-hidden-layer Single Layer Perceptron (linear threshold classifier)
    with fold-wise StandardScaler (zero data leakage).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            Perceptron(
                eta0=learning_rate,
                max_iter=500,
                tol=1e-4,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ])


def build_protocol_a2_table2_mlp(
    learning_rate: float,
    seed: int,
    hidden_nodes: int = 19,
    momentum: float = 0.2,
    batch_size: int = 100,
    epochs: int = 500,
) -> Pipeline:
    """
    Protocol A2: Paper Table II configuration (Alkhamees, 2022, p. 243) —
    19 hidden nodes, momentum=0.2, batch_size=100, max_iter=500, SGD solver,
    with fold-wise MinMaxScaler(-1, 1) mirroring WEKA's default numeric scaling.
    """
    return Pipeline([
        ("scaler", MinMaxScaler(feature_range=(-1, 1))),
        (
            "clf",
            MLPClassifier(
                hidden_layer_sizes=(hidden_nodes,),
                activation="logistic",
                solver="sgd",
                learning_rate="constant",
                learning_rate_init=learning_rate,
                momentum=momentum,
                batch_size=batch_size,
                max_iter=epochs,
                random_state=seed,
            ),
        ),
    ])


def evaluate_10fold_cv(
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 10,
    seed: int = 42,
) -> dict:
    """
    Evaluates a scikit-learn Pipeline using Stratified 10-Fold Cross-Validation.
    Returns out-of-fold predictions, overall accuracy, macro/weighted precision,
    recall, F1-score, and the aggregated 3x3 confusion matrix.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    y_true_all = []
    y_pred_all = []

    for train_idx, test_idx in skf.split(X, y):
        model = clone(estimator)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[test_idx])

        y_true_all.extend(y[test_idx])
        y_pred_all.extend(preds)

    y_true_arr = np.array(y_true_all)
    y_pred_arr = np.array(y_pred_all)

    acc = accuracy_score(y_true_arr, y_pred_arr) * 100.0
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2])

    return {
        "accuracy_pct": acc,
        "weighted_precision": w_prec,
        "weighted_recall": w_rec,
        "weighted_f1": w_f1,
        "macro_precision": m_prec,
        "macro_recall": m_rec,
        "macro_f1": m_f1,
        "confusion_matrix": cm,
    }


def run_learning_rate_grid_search(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Runs the 9-learning-rate Grid Search from Alkhamees (2022, Fig. 5, p. 244)
    across both Protocol A1 (True SLP) and Protocol A2 (Table II 19-node MLP).
    """
    logger = setup_logger()
    lrs = cfg["paper_hyperparameters"]["learning_rates"]
    n_folds = cfg["project"]["n_folds"]
    h_nodes = cfg["paper_hyperparameters"]["hidden_nodes"]
    momentum = cfg["paper_hyperparameters"]["momentum"]
    batch_size = cfg["paper_hyperparameters"]["batch_size"]
    epochs = cfg["paper_hyperparameters"]["epochs"]

    logger.info("=" * 65)
    logger.info(f"PHASE 2 & 3: DUAL-PROTOCOL LEARNING RATE GRID SEARCH (Seed={seed})")

    records = []
    for lr in lrs:
        # Protocol A1: True 0-hidden-layer SLP
        slp_pipe = build_protocol_a1_slp(learning_rate=lr, seed=seed)
        res_a1 = evaluate_10fold_cv(slp_pipe, X, y, n_folds=n_folds, seed=seed)
        records.append({
            "protocol": "Protocol_A1_True_SLP (0 Hidden)",
            "seed": seed,
            "learning_rate": lr,
            "accuracy_pct": round(res_a1["accuracy_pct"], 4),
            "weighted_precision": round(res_a1["weighted_precision"], 4),
            "weighted_recall": round(res_a1["weighted_recall"], 4),
            "weighted_f1": round(res_a1["weighted_f1"], 4),
            "macro_f1": round(res_a1["macro_f1"], 4),
        })

        # Protocol A2: Table II 19-Hidden-Node Setup
        mlp_pipe = build_protocol_a2_table2_mlp(
            learning_rate=lr,
            seed=seed,
            hidden_nodes=h_nodes,
            momentum=momentum,
            batch_size=batch_size,
            epochs=epochs,
        )
        res_a2 = evaluate_10fold_cv(mlp_pipe, X, y, n_folds=n_folds, seed=seed)
        records.append({
            "protocol": "Protocol_A2_Table2_MLP (19 Hidden)",
            "seed": seed,
            "learning_rate": lr,
            "accuracy_pct": round(res_a2["accuracy_pct"], 4),
            "weighted_precision": round(res_a2["weighted_precision"], 4),
            "weighted_recall": round(res_a2["weighted_recall"], 4),
            "weighted_f1": round(res_a2["weighted_f1"], 4),
            "macro_f1": round(res_a2["macro_f1"], 4),
        })

        logger.info(
            f"LR={lr:<6} | A1 (True SLP): {res_a1['accuracy_pct']:6.2f}% (wF1={res_a1['weighted_f1']:.3f}) | "
            f"A2 (Table II 19-Node): {res_a2['accuracy_pct']:6.2f}% (wF1={res_a2['weighted_f1']:.3f})"
        )

    df_results = pd.DataFrame(records)
    out_csv = "results/grid_search_learning_rates.csv"
    df_results.to_csv(out_csv, index=False)
    logger.info(f"Saved Grid Search results to {out_csv}")
    return df_results


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    X, y, _ = load_and_audit_ctg("config.yaml")
    df_grid = run_learning_rate_grid_search(X, y, cfg, seed=42)
    print("\nBest Result Per Protocol (Seed 42):")
    print(df_grid.loc[df_grid.groupby("protocol")["accuracy_pct"].idxmax()].to_string(index=False))