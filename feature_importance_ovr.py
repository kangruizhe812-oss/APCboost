#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
feature_importance_ovr.py

Feature importance analysis for tissue-specific OVR ACP prediction.

Main idea:
- Use the same one-vs-rest setting as the main benchmark.
- Split by GroupShuffleSplit using Sequence to avoid leakage.
- Train RandomForest and XGBoost for each tissue.
- Reuse best XGBoost params from ovr_results.csv if available.
- Extract feature importance from:
    * RandomForest.feature_importances_ (Gini importance)
    * XGBoost.feature_importances_ (gain-based, by setting importance_type='gain')
- Save per-tissue and summary tables.
- Generate publication-friendly plots.

Usage:
python feature_importance_ovr.py \
  --features_csv /data/s01019/peptide1/integrated_output/features_473d/features_and_labels.csv \
  --ovr_results /data/s01019/peptide1/model_runs/ovr_safe_full/ovr_results.csv \
  --outdir /data/s01019/peptide1/model_runs/feature_importance_ovr \
  --n_jobs 4

"""

from __future__ import annotations
import os
import json
import argparse
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


TISSUES_9 = ["Blood", "Brain", "Breast", "Cervix", "Colon", "Liver", "Lung", "Prostate", "Skin"]
META_COLS = {"Sequence", "Tissue", "Label", "Source", "IC50_uM", "Activity", "Length", "PMID", "Cell_Line"}


# ----------------------------
# Logging
# ----------------------------
def setup_logger(outdir: str) -> logging.Logger:
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "feature_importance_ovr.log")

    logger = logging.getLogger("feature_importance_ovr")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.info(f"Log file: {log_path}")
    return logger


# ----------------------------
# Utilities
# ----------------------------
def pick_feature_cols(df: pd.DataFrame) -> List[str]:
    feat_cols = []
    for c in df.columns:
        if c in META_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append(c)
    if len(feat_cols) == 0:
        raise ValueError("No numeric feature columns detected.")
    return feat_cols


def feature_group(feat_name: str) -> str:
    if feat_name.startswith("AAC_"):
        return "AAC"
    elif feat_name.startswith("DPC_"):
        return "DPC"
    elif feat_name.startswith("PCP_"):
        return "PCP"
    elif feat_name.startswith("PAAC_") or feat_name.startswith("PseAAC_"):
        return "PseAAC"
    else:
        return "Other"


def parse_best_xgb_params(ovr_results: pd.DataFrame) -> Dict[str, dict]:
    """
    Extract per-tissue XGBoost best_params from ovr_results.csv if present.
    """
    out = {}
    if "model" not in ovr_results.columns or "tissue" not in ovr_results.columns:
        return out

    sub = ovr_results[ovr_results["model"] == "XGBoost"].copy()
    if "best_params" not in sub.columns:
        return out

    for _, row in sub.iterrows():
        tissue = str(row["tissue"])
        raw = row.get("best_params", "")
        if pd.isna(raw) or str(raw).strip() == "":
            continue
        try:
            params = json.loads(raw)
            # remove non-init items if present
            params.pop("best_avg_iter_cv", None)
            out[tissue] = params
        except Exception:
            continue
    return out


# ----------------------------
# Model builders
# ----------------------------
def build_rf(n_jobs: int, random_state: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        random_state=random_state
    )


def build_xgb(best_params: Optional[dict], scale_pos_weight: float, n_jobs: int, random_state: int = 42) -> XGBClassifier:
    if best_params is None:
        best_params = {
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3.0,
            "gamma": 0.5,
            "reg_lambda": 2.0,
            "n_estimators": 300,
        }

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        importance_type="gain",
        n_jobs=n_jobs,
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
        **best_params
    )


# ----------------------------
# Plotting
# ----------------------------
def plot_top20_bar(df_top20: pd.DataFrame, out_png: str, title: str):
    """
    df_top20 columns:
      tissue, model, feature, importance, group, rank
    """
    tissues = [t for t in TISSUES_9 if t in df_top20["tissue"].unique()]
    models = ["RandomForest", "XGBoost"]

    nrows = len(tissues)
    ncols = len(models)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(14, 3.2 * nrows), squeeze=False)

    for i, tissue in enumerate(tissues):
        for j, model in enumerate(models):
            ax = axes[i, j]
            sub = df_top20[(df_top20["tissue"] == tissue) & (df_top20["model"] == model)].copy()
            sub = sub.sort_values("importance", ascending=True)

            if sub.empty:
                ax.axis("off")
                continue

            ax.barh(sub["feature"], sub["importance"])
            ax.set_title(f"{tissue} - {model}", fontsize=10)
            if j == 0:
                ax.set_ylabel("Feature")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("Importance")
            ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(title, fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_group_summary(df_group: pd.DataFrame, out_png: str, title: str):
    """
    df_group columns:
      tissue, model, group, total_importance
    """
    models = ["RandomForest", "XGBoost"]
    groups = ["AAC", "DPC", "PCP", "PseAAC", "Other"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False)

    for j, model in enumerate(models):
        ax = axes[0, j]
        sub = df_group[df_group["model"] == model].copy()
        pivot = sub.pivot_table(index="tissue", columns="group", values="total_importance", aggfunc="sum").fillna(0.0)
        pivot = pivot.reindex(index=TISSUES_9)
        pivot = pivot[[g for g in groups if g in pivot.columns]]

        bottom = np.zeros(len(pivot))
        x = np.arange(len(pivot.index))

        for g in pivot.columns:
            vals = pivot[g].values
            ax.bar(x, vals, bottom=bottom, label=g)
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index, rotation=35, ha="right")
        ax.set_title(model)
        ax.set_ylabel("Summed importance")
        ax.set_xlabel("Tissue")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Feature importance analysis for tissue-specific OVR ACP prediction")
    ap.add_argument("--features_csv", required=True, help="Path to features_and_labels.csv")
    ap.add_argument("--ovr_results", required=True, help="Path to ovr_results.csv from OVR benchmark")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "figures"), exist_ok=True)

    logger = setup_logger(args.outdir)
    logger.info("Feature importance analysis start")
    logger.info(f"features_csv={args.features_csv}")
    logger.info(f"ovr_results={args.ovr_results}")
    logger.info(f"outdir={args.outdir}")

    df = pd.read_csv(args.features_csv)
    df = df.dropna(subset=["Tissue", "Sequence"]).copy()
    df["Tissue"] = df["Tissue"].astype(str)
    df["Sequence"] = df["Sequence"].astype(str)
    df = df[df["Tissue"].isin(TISSUES_9)].copy()

    feat_cols = pick_feature_cols(df)
    logger.info(f"Detected {len(feat_cols)} feature columns")

    ovr_res = pd.read_csv(args.ovr_results)
    best_xgb_params = parse_best_xgb_params(ovr_res)
    logger.info(f"Loaded XGBoost best params for {len(best_xgb_params)} tissues")

    all_importance_rows = []

    for tissue in TISSUES_9:
        logger.info(f"=== Tissue: {tissue} ===")

        y = (df["Tissue"] == tissue).astype(int).to_numpy()
        X = df[feat_cols].to_numpy(dtype=float)
        groups = df["Sequence"].to_numpy()

        pos = int(np.sum(y == 1))
        neg = int(np.sum(y == 0))
        logger.info(f"Positives={pos}, negatives={neg}")

        # leakage-aware split
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.random_state)
        tr_idx, te_idx = next(gss.split(X, y, groups=groups))

        Xtr, ytr = X[tr_idx], y[tr_idx]

        # class weight for XGB
        pos_tr = int(np.sum(ytr == 1))
        neg_tr = int(np.sum(ytr == 0))
        spw = float(neg_tr / max(pos_tr, 1))

        # RF
        rf = build_rf(n_jobs=args.n_jobs, random_state=args.random_state)
        rf.fit(Xtr, ytr)
        rf_imp = rf.feature_importances_

        # XGB
        xgb = build_xgb(
            best_params=best_xgb_params.get(tissue),
            scale_pos_weight=spw,
            n_jobs=args.n_jobs,
            random_state=args.random_state
        )
        xgb.fit(Xtr, ytr)
        xgb_imp = xgb.feature_importances_

        for model_name, imp_values in [("RandomForest", rf_imp), ("XGBoost", xgb_imp)]:
            tmp = pd.DataFrame({
                "tissue": tissue,
                "model": model_name,
                "feature": feat_cols,
                "importance": imp_values
            })
            tmp["group"] = tmp["feature"].apply(feature_group)
            tmp = tmp.sort_values("importance", ascending=False).reset_index(drop=True)
            tmp["rank"] = np.arange(1, len(tmp) + 1)

            # save full table
            full_path = os.path.join(args.outdir, "tables", f"{tissue}_{model_name}_feature_importance_full.csv")
            tmp.to_csv(full_path, index=False)

            # save top20
            top20 = tmp.head(20).copy()
            top20_path = os.path.join(args.outdir, "tables", f"{tissue}_{model_name}_feature_importance_top20.csv")
            top20.to_csv(top20_path, index=False)

            logger.info(f"Saved: {full_path}")
            logger.info(f"Saved: {top20_path}")

            all_importance_rows.append(tmp)

    # merge all
    all_imp = pd.concat(all_importance_rows, axis=0, ignore_index=True)
    all_imp_path = os.path.join(args.outdir, "tables", "all_tissues_feature_importance_full.csv")
    all_imp.to_csv(all_imp_path, index=False)

    # top20 combined
    all_top20 = all_imp.groupby(["tissue", "model"], group_keys=False).apply(lambda x: x.nlargest(20, "importance")).reset_index(drop=True)
    all_top20_path = os.path.join(args.outdir, "tables", "all_tissues_feature_importance_top20.csv")
    all_top20.to_csv(all_top20_path, index=False)

    # group summary
    group_summary = (
        all_imp.groupby(["tissue", "model", "group"], as_index=False)["importance"]
        .sum()
        .rename(columns={"importance": "total_importance"})
    )
    group_summary_path = os.path.join(args.outdir, "tables", "feature_group_importance_summary.csv")
    group_summary.to_csv(group_summary_path, index=False)

    logger.info(f"Saved: {all_imp_path}")
    logger.info(f"Saved: {all_top20_path}")
    logger.info(f"Saved: {group_summary_path}")

    # plots
    plot_top20_bar(
        all_top20,
        out_png=os.path.join(args.outdir, "figures", "top20_feature_importance_by_tissue_and_model.png"),
        title="Top 20 feature importance by tissue and model"
    )

    plot_group_summary(
        group_summary,
        out_png=os.path.join(args.outdir, "figures", "feature_group_importance_summary.png"),
        title="Feature-group importance across tissues"
    )

    logger.info("Feature importance analysis done.")


if __name__ == "__main__":
    main()
