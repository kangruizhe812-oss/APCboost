#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
feature_extraction.py (review-proof improved)

Purpose
-------
Extract a 473-D feature vector for each peptide record:
- AAC  : 20
- DPC  : 400
- PCP  : 30  (group-composition + simple physicochemical ratios)
- PAAC : 23  (a lightweight PseAAC-like implementation: 20 AAC + 3 lag correlation terms)

Input
-----
A CSV containing at least:
- Sequence (peptide sequence)
- Tissue   (cancer tissue type)
Optionally:
- Source, IC50_uM, IC50_rel, Length, Activity, etc.

Labeling (optional)
-------------------
If --label_mode ic50 and IC50_uM is available:
- active   : IC50_uM < active_threshold
- inactive : IC50_uM > inactive_threshold
- excluded : active_threshold <= IC50_uM <= inactive_threshold
If --label_mode none: do not create labels.

Outputs
-------
In --outdir:
- features_473d.csv              (metadata + 473 features)
- feature_matrix_473d.csv        (only 473 features)
- features_and_labels.csv        (features + Tissue + Sequence + Label) [if Label exists]
- features_<Tissue>.csv          (per-tissue splits)
- feature_extraction_report.json (counts, drops, distributions, config)

Notes for manuscript
--------------------
- PCP here is group-based composition (not AAindex-derived vectors).
- PAAC here uses 3 standardized AA properties (hydrophobicity, hydrophilicity, mass),
  lambda=3, w=0.05, and a simple squared-difference correlation (theta_k).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =========================
# Constants / caches
# =========================
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AMINO_ACIDS)

DIPEPTIDES = [a + b for a in AMINO_ACIDS for b in AMINO_ACIDS]  # 400
DIPEP_INDEX = {dp: i for i, dp in enumerate(DIPEPTIDES)}         # for speed


# -------------------------
# PCP: group-based residue composition (20 groups) + 10 extras
# (Remove non-standard letters like 'B' to avoid confusion.)
# -------------------------
PCP_GROUPS: Dict[str, str] = {
    "Positive": "KRH",
    "Negative": "DE",
    "Polar": "STNQ",
    "NonPolar": "ACFGILMPVWY",
    "Hydrophobic": "AILMFWV",
    "Hydrophilic": "RNDQEKH",
    "Aromatic": "FWY",
    "Aliphatic": "AILV",
    "Sulfur": "CM",
    "Tiny": "ACGST",
    "Small": "ACDGNPSTV",
    "Large": "EFHIKLMQRWY",
    "Charged": "DEKRH",
    "Neutral": "ACFGILMNPQSTVWY",
    "Flexible": "GPST",
    "Rigid": "FWY",
    "HelixFormer": "AEILM",
    "SheetFormer": "CFIVWY",
    "TurnFormer": "DNPSG",
    "Intermediate": "HKR",
}
PCP_GROUP_NAMES = list(PCP_GROUPS.keys())

PCP_EXTRA_NAMES = [
    "Hydrophobic_Ratio",
    "Polar_Ratio",
    "Charged_Ratio",
    "Net_Charge",
    "Avg_Hydrophobicity_Simple",
    "Aromatic_Ratio",
    "Aliphatic_Ratio",
    "HelixFormer_Ratio",
    "SheetFormer_Ratio",
    "TurnFormer_Ratio",
]
PCP_NAMES = PCP_GROUP_NAMES + PCP_EXTRA_NAMES  # 30


# -------------------------
# PAAC (PseAAC-like) properties and parameters
# -------------------------
PAAC_LAMBDA = 3
PAAC_W = 0.05

# Example property scales (common toy choices; manuscript must specify):
# Kyte-Doolittle hydrophobicity, Hopp-Woods hydrophilicity-ish, and residue mass.
PAAC_PROPERTIES_RAW = {
    "hydrophobicity": {
        "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
        "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
        "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
        "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3
    },
    "hydrophilicity": {
        "A": -0.5, "C": -1.0, "D": 3.0, "E": 3.0, "F": -2.5,
        "G": 0.0, "H": -0.5, "I": -1.8, "K": 3.0, "L": -1.8,
        "M": -1.3, "N": 0.2, "P": 0.0, "Q": 0.2, "R": 3.0,
        "S": 0.3, "T": -0.4, "V": -1.5, "W": -3.4, "Y": -2.3
    },
    "mass": {
        "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
        "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
        "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
        "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19
    }
}


# =========================
# Reporting
# =========================
@dataclass
class ExtractionReport:
    started_at: str
    finished_at: Optional[str] = None
    input_csv: str = ""
    outdir: str = ""
    rows_loaded: int = 0
    rows_after_basic_filter: int = 0
    rows_dropped_invalid_seq: int = 0
    rows_dropped_len: int = 0
    rows_dropped_missing_tissue: int = 0
    rows_dropped_label_excluded: int = 0
    rows_featured: int = 0
    unique_sequences: int = 0
    tissues: Dict[str, int] = None
    length_min: Optional[int] = None
    length_max: Optional[int] = None
    length_mean: Optional[float] = None
    label_counts: Dict[str, int] = None
    config: Dict = None


# =========================
# Logging
# =========================
def setup_logger(outdir: str, verbose: bool) -> logging.Logger:
    os.makedirs(outdir, exist_ok=True)
    logger = logging.getLogger("feature_extraction")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(outdir, "feature_extraction.log"), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# =========================
# Utilities: sequence cleaning
# =========================
_NON_AA_RE = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]")

def clean_sequence(seq: object) -> Optional[str]:
    """Uppercase and keep only 20 standard amino acids; return None if empty/NA."""
    if pd.isna(seq):
        return None
    s = str(seq).strip().upper()
    if not s:
        return None
    s = _NON_AA_RE.sub("", s)
    return s if s else None


# =========================
# Feature functions
# =========================
def calc_aac(seq: str) -> np.ndarray:
    """20-dim amino acid composition (frequency)."""
    L = len(seq)
    counts = {aa: 0 for aa in AMINO_ACIDS}
    for c in seq:
        if c in counts:
            counts[c] += 1
    return np.array([counts[aa] / L for aa in AMINO_ACIDS], dtype=float)


def calc_dpc(seq: str) -> np.ndarray:
    """400-dim dipeptide composition (frequency)."""
    L = len(seq)
    if L < 2:
        return np.zeros(400, dtype=float)
    vec = np.zeros(400, dtype=float)
    total = L - 1
    for i in range(total):
        dp = seq[i:i+2]
        j = DIPEP_INDEX.get(dp)
        if j is not None:
            vec[j] += 1.0
    vec /= total
    return vec


def calc_pcp(seq: str) -> np.ndarray:
    """
    30-dim:
    - 20 group compositions (fraction of residues in each group)
    - 10 extras (simple ratios + net charge + simple hydrophobicity average)
    """
    L = len(seq)
    if L == 0:
        return np.zeros(30, dtype=float)

    # group composition
    group_fracs: List[float] = []
    for grp in PCP_GROUP_NAMES:
        aas = set(PCP_GROUPS[grp])
        cnt = sum(1 for c in seq if c in aas)
        group_fracs.append(cnt / L)

    # extras
    hydrophobic_set = set(PCP_GROUPS["Hydrophobic"])
    polar_set = set(PCP_GROUPS["Polar"])
    charged_set = set(PCP_GROUPS["Charged"])
    aromatic_set = set(PCP_GROUPS["Aromatic"])
    aliphatic_set = set(PCP_GROUPS["Aliphatic"])
    helix_set = set(PCP_GROUPS["HelixFormer"])
    sheet_set = set(PCP_GROUPS["SheetFormer"])
    turn_set = set(PCP_GROUPS["TurnFormer"])

    hydrophobic_ratio = sum(1 for c in seq if c in hydrophobic_set) / L
    polar_ratio = sum(1 for c in seq if c in polar_set) / L
    charged_ratio = sum(1 for c in seq if c in charged_set) / L

    # net charge (very simple): +1 for K/R/H, -1 for D/E
    net_charge = sum(1 for c in seq if c in "KRH") - sum(1 for c in seq if c in "DE")

    # simple average hydrophobicity (Kyte-Doolittle)
    hyd = PAAC_PROPERTIES_RAW["hydrophobicity"]
    avg_hyd = float(np.mean([hyd.get(c, 0.0) for c in seq])) if L else 0.0

    extras = [
        hydrophobic_ratio,
        polar_ratio,
        charged_ratio,
        float(net_charge),
        avg_hyd,
        sum(1 for c in seq if c in aromatic_set) / L,
        sum(1 for c in seq if c in aliphatic_set) / L,
        sum(1 for c in seq if c in helix_set) / L,
        sum(1 for c in seq if c in sheet_set) / L,
        sum(1 for c in seq if c in turn_set) / L,
    ]
    return np.array(group_fracs + extras, dtype=float)


def _standardize_property(prop: Dict[str, float]) -> Dict[str, float]:
    """z-score standardize property values across 20 AAs."""
    vals = np.array([prop[aa] for aa in AMINO_ACIDS], dtype=float)
    mu = float(vals.mean())
    sd = float(vals.std(ddof=0))
    if sd == 0:
        return {aa: 0.0 for aa in AMINO_ACIDS}
    return {aa: (prop[aa] - mu) / sd for aa in AMINO_ACIDS}


PAAC_PROPERTIES_STD = {k: _standardize_property(v) for k, v in PAAC_PROPERTIES_RAW.items()}
PAAC_PROP_KEYS = list(PAAC_PROPERTIES_STD.keys())  # ["hydrophobicity","hydrophilicity","mass"]


def calc_paac(seq: str, lam: int = PAAC_LAMBDA, w: float = PAAC_W) -> np.ndarray:
    """
    23-dim PAAC/PseAAC-like:
    - 20 AAC-like components (normalized with w and theta terms)
    - lam correlation terms theta_k (k=1..lam), using:
        theta_k = mean_{i=1..L-k} mean_{p in props} (P_p(seq[i]) - P_p(seq[i+k]))^2
    """
    L = len(seq)
    if L == 0:
        return np.zeros(20 + lam, dtype=float)

    # base AAC counts (not frequencies yet)
    counts = {aa: 0 for aa in AMINO_ACIDS}
    for c in seq:
        if c in counts:
            counts[c] += 1

    thetas = []
    for k in range(1, lam + 1):
        if L <= k:
            thetas.append(0.0)
            continue
        diffs = []
        for i in range(L - k):
            a1 = seq[i]
            a2 = seq[i + k]
            # mean over properties
            d = 0.0
            for pk in PAAC_PROP_KEYS:
                p = PAAC_PROPERTIES_STD[pk]
                d += (p[a1] - p[a2]) ** 2
            d /= len(PAAC_PROP_KEYS)
            diffs.append(d)
        thetas.append(float(np.mean(diffs)) if diffs else 0.0)

    denom = L + w * sum(thetas)
    # 20 components
    comp = np.array([counts[aa] / denom for aa in AMINO_ACIDS], dtype=float)
    # lam components
    corr = np.array([(w * t) / denom for t in thetas], dtype=float)
    return np.concatenate([comp, corr], axis=0)


# =========================
# Feature names
# =========================
AAC_NAMES = [f"AAC_{aa}" for aa in AMINO_ACIDS]
DPC_NAMES = [f"DPC_{dp}" for dp in DIPEPTIDES]
PAAC_NAMES = [f"PAAC_{aa}" for aa in AMINO_ACIDS] + [f"PAAC_lag{k}" for k in range(1, PAAC_LAMBDA + 1)]
FEATURE_NAMES = AAC_NAMES + DPC_NAMES + [f"PCP_{n}" for n in PCP_NAMES] + PAAC_NAMES
assert len(FEATURE_NAMES) == 473, f"Expected 473 feature names, got {len(FEATURE_NAMES)}"


# =========================
# Labeling
# =========================
def make_label_from_ic50(ic50: object, active_thr: float, inactive_thr: float) -> Optional[int]:
    if pd.isna(ic50):
        return None
    try:
        v = float(ic50)
    except Exception:
        return None
    if v < active_thr:
        return 1
    if v > inactive_thr:
        return 0
    return None  # excluded middle


# =========================
# Main extraction
# =========================
def extract_features(
    df: pd.DataFrame,
    min_len: int,
    max_len: int,
    label_mode: str,
    active_thr: float,
    inactive_thr: float,
    logger: logging.Logger,
    report: ExtractionReport,
) -> pd.DataFrame:

    # Basic required fields
    if "Sequence" not in df.columns or "Tissue" not in df.columns:
        raise ValueError("Input CSV must contain at least 'Sequence' and 'Tissue' columns.")

    # Clean sequence + compute length
    cleaned = []
    invalid = 0
    for s in df["Sequence"]:
        cs = clean_sequence(s)
        if cs is None:
            invalid += 1
        cleaned.append(cs)

    d = df.copy()
    d["Sequence_Clean"] = cleaned
    report.rows_dropped_invalid_seq = int(invalid)

    # Tissue missing
    missing_tissue = int(d["Tissue"].isna().sum())
    report.rows_dropped_missing_tissue = missing_tissue

    # Apply filters
    d["Length"] = d["Sequence_Clean"].apply(lambda x: len(x) if isinstance(x, str) else np.nan)

    before = len(d)
    d = d[d["Sequence_Clean"].notna()].copy()
    after_invalid = len(d)

    d = d[d["Tissue"].notna()].copy()
    after_tissue = len(d)

    # length filter
    d = d[(d["Length"] >= min_len) & (d["Length"] <= max_len)].copy()
    after_len = len(d)

    report.rows_after_basic_filter = int(after_len)
    report.rows_dropped_len = int(after_tissue - after_len)

    # Labeling
    if label_mode == "ic50":
        if "IC50_uM" not in d.columns:
            logger.warning("label_mode=ic50 but IC50_uM column not found; Label will be None.")
            d["Label"] = None
        else:
            d["Label"] = d["IC50_uM"].apply(lambda x: make_label_from_ic50(x, active_thr, inactive_thr))
            dropped_mid = int(d["Label"].isna().sum())
            report.rows_dropped_label_excluded = dropped_mid
            # Keep only labeled for training-ready outputs, but we still keep unlabeled rows in features_473d.csv?
            # For review-proof pipelines, keep everything but mark Label as NaN.
            # If you want to drop unlabeled entirely, uncomment:
            # d = d[d["Label"].notna()].copy()
    else:
        # label_mode == "none"
        pass

    # Feature computation
    logger.info("Computing 473-D features for %d rows...", len(d))
    feats = np.zeros((len(d), 473), dtype=float)

    for idx, seq in enumerate(d["Sequence_Clean"].tolist()):
        aac = calc_aac(seq)
        dpc = calc_dpc(seq)
        pcp = calc_pcp(seq)
        paac = calc_paac(seq, lam=PAAC_LAMBDA, w=PAAC_W)
        feats[idx, :] = np.concatenate([aac, dpc, pcp, paac], axis=0)

    feat_df = pd.DataFrame(feats, columns=FEATURE_NAMES)

    # metadata columns (keep commonly used fields if present)
    meta_cols = []
    for c in ["Tissue", "Source", "IC50_uM", "IC50_rel", "Activity", "PMID", "Cell_Line"]:
        if c in d.columns:
            meta_cols.append(c)

    out = pd.concat(
        [
            d[["Sequence_Clean", "Length"] + meta_cols + (["Label"] if "Label" in d.columns else [])].reset_index(drop=True),
            feat_df.reset_index(drop=True),
        ],
        axis=1,
    ).rename(columns={"Sequence_Clean": "Sequence"})

    report.rows_featured = int(len(out))
    report.unique_sequences = int(out["Sequence"].nunique())

    # Distributions
    tissue_counts = out["Tissue"].value_counts().to_dict()
    report.tissues = {str(k): int(v) for k, v in tissue_counts.items()}

    report.length_min = int(out["Length"].min()) if len(out) else None
    report.length_max = int(out["Length"].max()) if len(out) else None
    report.length_mean = float(out["Length"].mean()) if len(out) else None

    if "Label" in out.columns:
        vc = out["Label"].value_counts(dropna=False).to_dict()
        # normalize keys for json
        report.label_counts = {("NaN" if pd.isna(k) else str(int(k))): int(v) for k, v in vc.items()}
    else:
        report.label_counts = {}

    logger.info("Done. Featured rows=%d, unique sequences=%d", report.rows_featured, report.unique_sequences)
    return out


def write_outputs(featured: pd.DataFrame, outdir: str, logger: logging.Logger):
    os.makedirs(outdir, exist_ok=True)

    # 1) Full table (metadata + 473 features)
    p1 = os.path.join(outdir, "features_473d.csv")
    featured.to_csv(p1, index=False)
    logger.info("Saved: %s", p1)

    # 2) Feature matrix only
    feature_cols = FEATURE_NAMES
    p2 = os.path.join(outdir, "feature_matrix_473d.csv")
    featured[feature_cols].to_csv(p2, index=False)
    logger.info("Saved: %s", p2)

    # 3) features + labels (training-friendly)
    if "Label" in featured.columns:
        p3 = os.path.join(outdir, "features_and_labels.csv")
        cols = feature_cols + ["Label", "Tissue", "Sequence"]
        featured[cols].to_csv(p3, index=False)
        logger.info("Saved: %s", p3)

    # 4) Per-tissue split
    for tissue, sub in featured.groupby("Tissue"):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tissue))
        pt = os.path.join(outdir, f"features_{safe}.csv")
        sub.to_csv(pt, index=False)
    logger.info("Saved per-tissue CSVs in: %s", outdir)


def write_report(report: ExtractionReport, outdir: str, logger: logging.Logger):
    report.finished_at = datetime.now().isoformat()
    path = os.path.join(outdir, "feature_extraction_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, ensure_ascii=False, indent=2)
    logger.info("Saved report: %s", path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, help="Path to integrated_final.csv")
    ap.add_argument("--outdir", required=True, help="Output directory for features and logs")
    ap.add_argument("--min_len", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=100)

    ap.add_argument("--label_mode", choices=["none", "ic50"], default="ic50",
                    help="Labeling strategy: none (no Label), ic50 (Label from IC50_uM thresholds)")
    ap.add_argument("--active_threshold", type=float, default=50.0, help="IC50_uM < threshold => active (Label=1)")
    ap.add_argument("--inactive_threshold", type=float, default=100.0, help="IC50_uM > threshold => inactive (Label=0)")

    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    logger = setup_logger(args.outdir, args.verbose)

    report = ExtractionReport(
        started_at=datetime.now().isoformat(),
        input_csv=args.input_csv,
        outdir=args.outdir,
        tissues={},
        label_counts={},
        config={
            "min_len": args.min_len,
            "max_len": args.max_len,
            "label_mode": args.label_mode,
            "active_threshold": args.active_threshold,
            "inactive_threshold": args.inactive_threshold,
            "paac_lambda": PAAC_LAMBDA,
            "paac_w": PAAC_W,
            "feature_dim": 473,
        }
    )

    logger.info("Loading: %s", args.input_csv)
    df = pd.read_csv(args.input_csv)
    report.rows_loaded = int(len(df))

    featured = extract_features(
        df=df,
        min_len=args.min_len,
        max_len=args.max_len,
        label_mode=args.label_mode,
        active_thr=args.active_threshold,
        inactive_thr=args.inactive_threshold,
        logger=logger,
        report=report,
    )

    write_outputs(featured, args.outdir, logger)
    write_report(report, args.outdir, logger)

    logger.info("✅ Feature extraction complete.")


if __name__ == "__main__":
    main()
