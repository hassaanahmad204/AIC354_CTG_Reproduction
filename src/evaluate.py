import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning

from baselines import get_baseline_models
from models import (
    build_protocol_a1_slp,
    build_protocol_a2_table2_mlp,
    evaluate_10fold_cv,
)
from preprocessing import load_and_audit_ctg, load_config, setup_logger

warnings.filterwarnings("ignore", category=ConvergenceWarning)
os.makedirs("results/figures", exist_ok=True)


def run_10seed_validation(X: np.ndarray, y: np.ndarray, cfg: dict):
    """
    Runs 10-fold Stratified CV across all 10 random seeds in config.yaml
    for Protocol A1 (True SLP), Protocol A2 (Table II 19-node MLP), and all
    baseline models. Saves raw per-seed metrics and aggregated Mean ± Std Dev.
    """
    logger = setup_logger()
    seeds = cfg["project"]["random_seeds"]
    n_folds = cfg["project"]["n_folds"]
    hp = cfg["paper_hyperparameters"]
    opt_lr = hp["optimal_lr"]

    logger.info("=" * 65)
    logger.info(f"PHASE 5: 10-SEED STATISTICAL VALIDATION (Seeds={seeds})")

    raw_records = []
    cm_a2_sum = np.zeros((3, 3), dtype=np.int64)

    for seed in seeds:
        logger.info(f"--- Running Seed {seed} ---")

        # Protocol A1: True 0-hidden-layer SLP
        a1_pipe = build_protocol_a1_slp(learning_rate=opt_lr, seed=seed)
        res_a1 = evaluate_10fold_cv(a1_pipe, X, y, n_folds=n_folds, seed=seed)
        raw_records.append({
            "model": "Protocol A1: True SLP (0 Hidden)",
            "seed": seed,
            "accuracy_pct": res_a1["accuracy_pct"],
            "weighted_precision": res_a1["weighted_precision"],
            "weighted_recall": res_a1["weighted_recall"],
            "weighted_f1": res_a1["weighted_f1"],
            "macro_f1": res_a1["macro_f1"],
        })

        # Protocol A2: Paper Table II 19-hidden-node MLP
        a2_pipe = build_protocol_a2_table2_mlp(
            learning_rate=opt_lr,
            seed=seed,
            hidden_nodes=hp["hidden_nodes"],
            momentum=hp["momentum"],
            batch_size=hp["batch_size"],
            epochs=hp["epochs"],
        )
        res_a2 = evaluate_10fold_cv(a2_pipe, X, y, n_folds=n_folds, seed=seed)
        cm_a2_sum += res_a2["confusion_matrix"]
        raw_records.append({
            "model": "Protocol A2: Table II MLP (19 Hidden)",
            "seed": seed,
            "accuracy_pct": res_a2["accuracy_pct"],
            "weighted_precision": res_a2["weighted_precision"],
            "weighted_recall": res_a2["weighted_recall"],
            "weighted_f1": res_a2["weighted_f1"],
            "macro_f1": res_a2["macro_f1"],
        })

        # Baseline models (same 10-fold CV split per seed)
        for name, pipe in get_baseline_models(seed=seed).items():
            res_b = evaluate_10fold_cv(pipe, X, y, n_folds=n_folds, seed=seed)
            raw_records.append({
                "model": name,
                "seed": seed,
                "accuracy_pct": res_b["accuracy_pct"],
                "weighted_precision": res_b["weighted_precision"],
                "weighted_recall": res_b["weighted_recall"],
                "weighted_f1": res_b["weighted_f1"],
                "macro_f1": res_b["macro_f1"],
            })

    df_raw = pd.DataFrame(raw_records)
    raw_csv = "results/multiseed_raw_metrics.csv"
    df_raw.to_csv(raw_csv, index=False)

    # Aggregate Mean ± Std Dev across 10 seeds
    summary = (
        df_raw.groupby("model")
        .agg(
            acc_mean=("accuracy_pct", "mean"),
            acc_std=("accuracy_pct", "std"),
            wprec_mean=("weighted_precision", "mean"),
            wrec_mean=("weighted_recall", "mean"),
            wf1_mean=("weighted_f1", "mean"),
            wf1_std=("weighted_f1", "std"),
            mf1_mean=("macro_f1", "mean"),
            mf1_std=("macro_f1", "std"),
        )
        .reset_index()
        .sort_values("acc_mean", ascending=False)
    )

    summary_csv = "results/summary_metrics.csv"
    summary.to_csv(summary_csv, index=False)
    logger.info(f"Saved raw 10-seed metrics to {raw_csv}")
    logger.info(f"Saved summary Mean±Std metrics to {summary_csv}")

    return df_raw, summary, cm_a2_sum / len(seeds)


def plot_learning_rate_curve():
    csv_path = "results/grid_search_learning_rates.csv"
    if not os.path.exists(csv_path):
        print(f"Skipping LR curve: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    plt.figure(figsize=(8.5, 5))
    for proto, grp in df.groupby("protocol"):
        grp_sorted = grp.sort_values("learning_rate")
        plt.plot(
            grp_sorted["learning_rate"].astype(str),
            grp_sorted["accuracy_pct"],
            marker="o",
            linewidth=2,
            label=proto,
        )

    plt.axhline(99.2004, color="crimson", linestyle="--", linewidth=1.4, label="Paper Reported (99.20%)")
    plt.title("Learning Rate Sensitivity (10-Fold CV, Seed 42)")
    plt.xlabel("Learning Rate (η)")
    plt.ylabel("Accuracy (%)")
    plt.ylim(72, 102)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path = "results/figures/learning_rate_curve.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved plot: {out_path}")


def plot_confusion_matrix(avg_cm: np.ndarray):
    labels = ["Normal", "Suspect", "Pathologic"]
    plt.figure(figsize=(6.2, 5.2))
    sns.heatmap(
        avg_cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )
    plt.title("Avg. 3×3 Confusion Matrix — Table II MLP (10 Seeds)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    out_path = "results/figures/confusion_matrix_table2_mlp.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved plot: {out_path}")


def plot_model_comparison(summary: pd.DataFrame):
    df_p = summary.sort_values("acc_mean", ascending=True)
    plt.figure(figsize=(9, 5.5))
    colors = ["#0F4C5C" if "Protocol" in m else "#64748B" for m in df_p["model"]]
    plt.barh(df_p["model"], df_p["acc_mean"], xerr=df_p["acc_std"], color=colors, capsize=4)
    plt.axvline(99.2004, color="crimson", linestyle="--", linewidth=1.4, label="Paper Reported (99.20%)")
    plt.title("10-Seed Model Accuracy Comparison (Mean ± Std Dev)")
    plt.xlabel("Accuracy (%)")
    plt.xlim(75, 102)
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path = "results/figures/model_comparison_10seed.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    X, y, _ = load_and_audit_ctg("config.yaml")
    _, summary_df, avg_cm = run_10seed_validation(X, y, cfg)

    plot_learning_rate_curve()
    plot_confusion_matrix(avg_cm)
    plot_model_comparison(summary_df)

    print("\n10-Seed Validation Summary (Mean ± Std Dev):")
    for _, r in summary_df.iterrows():
        print(
            f"  {r['model']:<38} | Acc: {r['acc_mean']:5.2f}% ± {r['acc_std']:.2f}% | "
            f"wF1: {r['wf1_mean']:.4f} ± {r['wf1_std']:.4f} | mF1: {r['mf1_mean']:.4f}"
        )
