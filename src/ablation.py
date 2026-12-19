import warnings
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from models import evaluate_10fold_cv
from preprocessing import load_and_audit_ctg, load_config, setup_logger

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def build_table2_mlp(scaler_name: str, cfg: dict, seed: int = 42) -> Pipeline:
    hp = cfg["paper_hyperparameters"]
    mlp = MLPClassifier(
        hidden_layer_sizes=(hp["hidden_nodes"],),
        activation="logistic",
        solver="sgd",
        learning_rate="constant",
        learning_rate_init=hp["optimal_lr"],
        momentum=hp["momentum"],
        batch_size=hp["batch_size"],
        max_iter=hp["epochs"],
        random_state=seed,
    )
    if scaler_name == "raw":
        return Pipeline([("clf", mlp)])
    elif scaler_name == "standard":
        return Pipeline([("scaler", StandardScaler()), ("clf", mlp)])
    elif scaler_name == "minmax_-1_1":
        return Pipeline([("scaler", MinMaxScaler(feature_range=(-1, 1))), ("clf", mlp)])
    else:
        raise ValueError(f"Unknown scaler_name: {scaler_name}")


def run_ablation_suite(cfg: dict, seed: int = 42) -> pd.DataFrame:
    logger = setup_logger()
    n_folds = cfg["project"]["n_folds"]

    logger.info("=" * 65)
    logger.info(f"PHASE 4B: CONTROLLED ABLATION SUITE (Table II MLP, lr=0.1, Seed={seed})")

    experiments = [
        ("1_Scaling_Raw", "raw", False, False),
        ("1_Scaling_StandardScaler", "standard", False, False),
        ("1_Scaling_MinMax_-1_1 (Baseline)", "minmax_-1_1", False, False),
        ("2_Duplicates_Dropped", "minmax_-1_1", True, False),
        ("3_Leakage_CLASS_Included", "minmax_-1_1", False, True),
    ]

    records = []
    for exp_name, scaler_name, drop_dups, inc_class in experiments:
        X, y, feats = load_and_audit_ctg(
            "config.yaml",
            drop_duplicates=drop_dups,
            include_class_leakage=inc_class,
        )
        pipe = build_table2_mlp(scaler_name=scaler_name, cfg=cfg, seed=seed)
        res = evaluate_10fold_cv(pipe, X, y, n_folds=n_folds, seed=seed)

        records.append({
            "experiment": exp_name,
            "scaler": scaler_name,
            "drop_duplicates": drop_dups,
            "include_CLASS_leakage": inc_class,
            "n_samples": len(y),
            "n_features": len(feats),
            "accuracy_pct": round(res["accuracy_pct"], 4),
            "weighted_precision": round(res["weighted_precision"], 4),
            "weighted_recall": round(res["weighted_recall"], 4),
            "weighted_f1": round(res["weighted_f1"], 4),
            "macro_f1": round(res["macro_f1"], 4),
        })

        logger.info(
            f"{exp_name:<34} | Acc: {res['accuracy_pct']:6.2f}% | "
            f"wF1: {res['weighted_f1']:.4f} | mF1: {res['macro_f1']:.4f}"
        )

    df_ablation = pd.DataFrame(records)
    out_csv = "results/ablation_results.csv"
    df_ablation.to_csv(out_csv, index=False)
    logger.info(f"Saved ablation results to {out_csv}")
    return df_ablation


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    df_abl = run_ablation_suite(cfg, seed=42)
    print("\nControlled Ablation Summary (Seed 42):")
    print(df_abl[["experiment", "n_samples", "n_features", "accuracy_pct", "weighted_f1", "macro_f1"]].to_string(index=False))
