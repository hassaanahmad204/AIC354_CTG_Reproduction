import logging
import os
import yaml
import pandas as pd
import numpy as np


def setup_logger(log_path: str = "logs/experiment.log") -> logging.Logger:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("AIC354_CTG")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_and_audit_ctg(
    config_path: str = "config.yaml",
    drop_duplicates: bool = False,
    include_class_leakage: bool = False,
):
    """
    Loads the UCI Cardiotocography dataset, removes metadata & secondary CLASS
    target (unless testing target-leakage ablation), audits duplicates and class
    balance, and returns (X, y, feature_names).
    """
    cfg = load_config(config_path)
    logger = setup_logger()

    raw_path = cfg["dataset"]["raw_path"]
    sheet_name = cfg["dataset"]["sheet_name"]
    feature_cols = list(cfg["dataset"]["feature_cols"])
    target_col = cfg["dataset"]["target_col"]
    leakage_col = cfg["dataset"]["leakage_col"]

    logger.info("=" * 65)
    logger.info("PHASE 1: LOADING & AUDITING UCI CARDIOTOGRAPHY DATASET")
    logger.info(f"Source file: {raw_path} (Sheet: '{sheet_name}')")

    df_raw = pd.read_excel(raw_path, sheet_name=sheet_name)

    # Keep only valid rows where target NSP is 1, 2, or 3 (removes summary footer rows)
    df_clean = df_raw[df_raw[target_col].isin([1, 2, 3])].copy()
    df_clean.reset_index(drop=True, inplace=True)

    missing_cols = [c for c in feature_cols + [target_col, leakage_col] if c not in df_clean.columns]
    if missing_cols:
        raise ValueError(f"Expected columns missing from dataset: {missing_cols}")

    for col in feature_cols + [target_col, leakage_col]:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="raise")

    null_count = int(df_clean[feature_cols + [target_col]].isnull().sum().sum())
    logger.info(f"Valid clinical instances loaded: {len(df_clean)} (Expected: {cfg['dataset']['expected_rows']})")
    logger.info(f"Total missing values across 21 features + NSP: {null_count}")

    dup_mask = df_clean.duplicated(subset=feature_cols + [target_col], keep="first")
    num_dups = int(dup_mask.sum())
    logger.info(f"Exact duplicate rows detected (21 features + NSP): {num_dups}")

    if drop_duplicates and num_dups > 0:
        df_clean = df_clean[~dup_mask].reset_index(drop=True)
        logger.info(f"Duplicates dropped -> Remaining instances: {len(df_clean)}")
    else:
        logger.info("Duplicates retained (matching raw 2,126-instance paper protocol).")

    label_names = {1: "Normal", 2: "Suspect", 3: "Pathologic"}
    counts = df_clean[target_col].value_counts().sort_index()
    logger.info("Target Class Distribution (NSP):")
    for cls_id, cnt in counts.items():
        pct = (cnt / len(df_clean)) * 100
        logger.info(f"  Class {int(cls_id)} ({label_names[int(cls_id)]}): {cnt} ({pct:.2f}%)")

    if include_class_leakage:
        selected_features = feature_cols + [leakage_col]
        logger.warning("ABLATION MODE: Secondary 'CLASS' column INCLUDED (Target Leakage Test).")
    else:
        selected_features = feature_cols
        logger.info("Leakage Check Passed: Secondary 'CLASS' column & raw metadata dropped.")

    X = df_clean[selected_features].to_numpy(dtype=np.float64)
    y = (df_clean[target_col].to_numpy(dtype=np.int64)) - 1

    logger.info(f"Final Feature Matrix X shape: {X.shape} | Target Vector y shape: {y.shape}")
    return X, y, selected_features


if __name__ == "__main__":
    X, y, features = load_and_audit_ctg()
    print("\nPhase 1 Audit Complete. Ready for Phase 2 & 3 (Dual-Protocol Model Reconstruction).")