



import os
import json
import argparse
import logging
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, accuracy_score
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

TISSUES_9 = ["Blood","Brain","Breast","Cervix","Colon","Liver","Lung","Prostate","Skin"]
META_COLS = {"Sequence","Tissue","Label","Source","IC50_uM","Activity","Length","PMID","Cell_Line"}


# ------------------------- logging -------------------------
def setup_logger(outdir: str) -> logging.Logger:
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "train_ovr_safe.log")
    logger = logging.getLogger("OVR_SAFE")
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


# ------------------------- utils -------------------------
def pick_feature_cols(df: pd.DataFrame) -> list[str]:
    feat = []
    for c in df.columns:
        if c in META_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feat.append(c)
    if len(feat) < 100:
        raise ValueError(f"Too few numeric feature columns detected: {len(feat)}")
    return feat


def metrics_binary(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if len(np.unique(y_true)) == 2:
        out["auc_roc"] = float(roc_auc_score(y_true, y_prob))
        out["auc_pr"] = float(average_precision_score(y_true, y_prob))
    else:
        out["auc_roc"] = np.nan
        out["auc_pr"] = np.nan
    return out


def set_thread_env(n_jobs: int):
    # prevent nested over-parallelization
    os.environ["OMP_NUM_THREADS"] = str(n_jobs)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_jobs)
    os.environ["MKL_NUM_THREADS"] = str(n_jobs)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_jobs)


def make_models(random_state: int, n_jobs: int):
    models = {}

    # Linear models: scale helps
    models["SVM"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="linear", probability=True, class_weight="balanced", random_state=random_state))
    ])

    models["LogisticRegression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=5000, class_weight="balanced", solver="liblinear", random_state=random_state
        ))
    ])

    models["KNN"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan"))
    ])

    # RF: limit n_jobs
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=1,
        class_weight="balanced_subsample", n_jobs=n_jobs, random_state=random_state
    )

    # XGB will be built per tissue with tuned params
    models["XGBoost"] = None
    return models


def sample_xgb_params(rng: np.random.Generator):
    # SAFE & small search space (public server friendly)
    return {
        "learning_rate": float(rng.choice([0.03, 0.05, 0.1])),
        "max_depth": int(rng.choice([3, 4, 5])),
        "subsample": float(rng.choice([0.7, 0.8, 1.0])),
        "colsample_bytree": float(rng.choice([0.7, 0.8, 1.0])),
        "min_child_weight": float(rng.choice([1, 3, 5])),
        "gamma": float(rng.choice([0, 0.5, 1.0])),
        "reg_lambda": float(rng.choice([1.0, 2.0, 5.0])),
        "n_estimators": int(rng.choice([300, 600, 900])),
    }


def tune_xgb_with_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    random_state: int,
    n_jobs: int,
    logger: logging.Logger,
    n_trials: int = 10,
    n_splits: int = 3,
):
    """
    Random search for XGB using GroupKFold and AUC-PR as target.
    No early stopping (compatible).
    """
    rng = np.random.default_rng(random_state)
    gkf = GroupKFold(n_splits=n_splits)

    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    spw = float(neg / max(pos, 1))

    best_score = -np.inf
    best_params = None

    logger.info(f"[XGB-TUNE] start: trials={n_trials}, folds={n_splits}, scale_pos_weight={spw:.3f}")

    for t in range(1, n_trials + 1):
        params = sample_xgb_params(rng)
        fold_scores = []

        logger.info(f"[XGB-TUNE] trial {t}/{n_trials} params={params}")

        for fold, (tr, va) in enumerate(gkf.split(X, y, groups=groups), 1):
            Xtr, Xva = X[tr], X[va]
            ytr, yva = y[tr], y[va]

            clf = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=n_jobs,
                random_state=random_state,
                scale_pos_weight=spw,
                **params
            )
            clf.fit(Xtr, ytr)
            p = clf.predict_proba(Xva)[:, 1]

            if len(np.unique(yva)) == 2:
                fold_scores.append(average_precision_score(yva, p))
            else:
                fold_scores.append(np.nan)

            logger.info(f"[XGB-TUNE]   fold {fold}/{n_splits} AUC-PR={fold_scores[-1] if not np.isnan(fold_scores[-1]) else 'NA'}")

        score = float(np.nanmean(fold_scores))
        logger.info(f"[XGB-TUNE] trial {t} mean AUC-PR={score:.4f} (best={best_score:.4f})")

        if score > best_score:
            best_score = score
            best_params = params

    logger.info(f"[XGB-TUNE] best AUC-PR={best_score:.4f}, best_params={best_params}")
    return best_params, spw, best_score


# ------------------------- main -------------------------
def main():
    ap = argparse.ArgumentParser(description="ACP-Boost OVR benchmark (public-server safe)")
    ap.add_argument("--features_csv", required=True, help="Path to features_and_labels.csv")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=4, help="CPU threads limit (recommended 2-8 on shared server)")
    ap.add_argument("--cv_splits", type=int, default=3, help="GroupKFold splits for XGB tuning (default 3)")
    ap.add_argument("--xgb_trials", type=int, default=10, help="Random search trials for XGB tuning (default 10)")
    ap.add_argument("--only_tissue", type=str, default="", help="Run only one tissue (e.g., Blood) for quick test")
    args = ap.parse_args()

    set_thread_env(args.n_jobs)
    logger = setup_logger(args.outdir)

    logger.info("ACP-Boost OVR SAFE start")
    logger.info(f"features_csv={args.features_csv}")
    logger.info(f"outdir={args.outdir}")
    logger.info(f"test_size={args.test_size}, n_jobs={args.n_jobs}, cv_splits={args.cv_splits}, xgb_trials={args.xgb_trials}")

    df = pd.read_csv(args.features_csv)
    df = df.dropna(subset=["Tissue", "Sequence"]).copy()
    df["Tissue"] = df["Tissue"].astype(str)
    df["Sequence"] = df["Sequence"].astype(str)

    # keep only 9 tissues
    df = df[df["Tissue"].isin(TISSUES_9)].copy()
    feat_cols = pick_feature_cols(df)

    # tissue counts (records)
    counts = df.groupby("Tissue").size().rename("n_records").reset_index()
    counts.to_csv(os.path.join(args.outdir, "tissue_counts.csv"), index=False)

    tissues = TISSUES_9
    if args.only_tissue.strip():
        if args.only_tissue.strip() not in TISSUES_9:
            raise ValueError(f"--only_tissue must be one of {TISSUES_9}")
        tissues = [args.only_tissue.strip()]
        logger.info(f"Running only tissue: {tissues[0]}")

    results = []

    for tissue in tissues:
        y = (df["Tissue"] == tissue).astype(int).to_numpy()
        X = df[feat_cols].to_numpy(dtype=float)
        groups = df["Sequence"].to_numpy()

        pos = int(y.sum())
        neg = int((y == 0).sum())
        logger.info(f"[{tissue}] OVR positives={pos}, negatives={neg}, total={len(y)}")

        # Group split: same sequence never crosses train/test
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.random_state)
        tr_idx, te_idx = next(gss.split(X, y, groups=groups))

        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        gtr = groups[tr_idx]

        # Tune XGB on train only
        best_params, spw, best_cv_aucpr = tune_xgb_with_group_cv(
            Xtr, ytr, gtr,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            logger=logger,
            n_trials=args.xgb_trials,
            n_splits=args.cv_splits
        )

        models = make_models(args.random_state, args.n_jobs)

        # build tuned XGB
        xgb = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=args.n_jobs,
            random_state=args.random_state,
            scale_pos_weight=spw,
            **best_params
        )
        models["XGBoost"] = xgb

        # Fit & eval all models
        for name, clf in models.items():
            logger.info(f"[{tissue}|{name}] fit...")

            clf.fit(Xtr, ytr)

            # prob
            p = None
            if hasattr(clf, "predict_proba"):
                p = clf.predict_proba(Xte)[:, 1]
            else:
                # fallback for models without proba
                yhat = clf.predict(Xte)
                p = yhat.astype(float)

            yhat = (p >= 0.5).astype(int) if name == "XGBoost" else clf.predict(Xte)
            mets = metrics_binary(yte, p, yhat)

            rec = {
                "tissue": tissue,
                "model": name,
                "pos_total": pos,
                "neg_total": neg,
                "train_n": int(len(tr_idx)),
                "test_n": int(len(te_idx)),
                "cv_metric": "AUC-PR",
                "cv_best_score": float(best_cv_aucpr) if name == "XGBoost" else np.nan,
                "scale_pos_weight": float(spw) if name == "XGBoost" else np.nan,
                "best_params": json.dumps(best_params, ensure_ascii=False) if name == "XGBoost" else "",
                **mets
            }
            results.append(rec)

            logger.info(f"[{tissue}|{name}] test AUC-PR={rec['auc_pr']:.4f}, AUC={rec['auc_roc']:.4f}, MCC={rec['mcc']:.4f}, F1={rec['f1']:.4f}")

    res_df = pd.DataFrame(results)
    res_path = os.path.join(args.outdir, "ovr_results.csv")
    res_df.to_csv(res_path, index=False)
    logger.info(f"Saved: {res_path}")

    # ranking by AUC-PR per tissue (primary for imbalance), lower rank is better
    rank_df = res_df.copy()
    rank_df["rank_aucpr"] = rank_df.groupby("tissue")["auc_pr"].rank(ascending=False, method="average")

    summary = (rank_df.groupby("model")
               .agg(mean_auc_pr=("auc_pr", "mean"),
                    std_auc_pr=("auc_pr", "std"),
                    mean_auc_roc=("auc_roc", "mean"),
                    mean_mcc=("mcc", "mean"),
                    mean_f1=("f1", "mean"),
                    mean_rank_aucpr=("rank_aucpr", "mean"))
               .sort_values(["mean_rank_aucpr", "mean_auc_pr"], ascending=[True, False]))

    summary_path = os.path.join(args.outdir, "ovr_summary.csv")
    summary.to_csv(summary_path)
    logger.info(f"Saved: {summary_path}")

    winners = (rank_df.loc[rank_df["rank_aucpr"] == 1]
               .groupby("model").size().rename("wins_by_aucpr"))

    rankings = summary.join(winners, how="left").fillna({"wins_by_aucpr": 0}).reset_index()
    rankings_path = os.path.join(args.outdir, "ovr_rankings.csv")
    rankings.to_csv(rankings_path, index=False)
    logger.info(f"Saved: {rankings_path}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
