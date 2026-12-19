import sys
sys.path.insert(0, "src")

from ablation import run_ablation_suite
from baselines import run_baselines
from evaluate import (
    plot_confusion_matrix,
    plot_learning_rate_curve,
    plot_model_comparison,
    run_10seed_validation,
)
from models import run_learning_rate_grid_search
from preprocessing import load_and_audit_ctg, load_config


def main():
    cfg = load_config("config.yaml")
    X, y, _ = load_and_audit_ctg("config.yaml")

    print("\n[1/4] Running Dual-Protocol Learning Rate Grid Search (Seed 42)...")
    run_learning_rate_grid_search(X, y, cfg, seed=42)

    print("\n[2/4] Running Baseline Suite (Seed 42)...")
    run_baselines(X, y, cfg, seed=42)

    print("\n[3/4] Running Controlled Ablation Suite (Seed 42)...")
    run_ablation_suite(cfg, seed=42)

    print("\n[4/4] Running 10-Seed Statistical Validation & Generating Plots...")
    _, summary_df, avg_cm = run_10seed_validation(X, y, cfg)
    plot_learning_rate_curve()
    plot_confusion_matrix(avg_cm)
    plot_model_comparison(summary_df)

    print("\nPipeline complete! Check results/ and results/figures/ for all outputs.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    main()
