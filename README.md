# APCboost
Comparative Analysis of Tissue-Specific Anticancer Peptide Prediction Models: ACP-Boost Framework
## Overview

This repository contains the scripts used for tissue-specific anticancer peptide (ACP) prediction across nine tissues: Blood, Brain, Breast, Cervix, Colon, Liver, Lung, Prostate, and Skin.

The current version includes four main scripts for data integration, feature extraction, model training, and feature importance analysis.

## Scripts

- `integrate_all_data.py`  
  Integrate and preprocess peptide records from the source datasets.

- `feature_extraction_ch.py`  
  Extract sequence-derived features used for model development.

- `train.py`  
  Train and evaluate tissue-specific one-versus-rest models.

- `feature_importance_ovr.py`  
  Calculate feature importance for downstream interpretation.

## Usage

Run the scripts in the following order:

```bash
python integrate_all_data.py
python feature_extraction_ch.py
python train.py
python feature_importance_ovr.py
