# Jane Street Real-Time Market Data Forecasting (2024)

Multi-family tabular and deep learning forecasting pipeline built for the Kaggle **Jane Street Real-Time Market Data Forecasting (2024)** competition.

## Overview

The competition provides multi-million-row sharded Parquet market tick data containing 79 anonymised financial features (`feature_00` … `feature_78`), 9 responders (`responder_0` … `responder_8`), panel identifiers (`date_id`, `time_id`, `symbol_id`), and per-observation sample weights (`weight`). The modelling objective is to predict `responder_6` in real time under the competition's **sample-weighted zero-mean $R^2$** metric:

$$R^2_w = 1 - \frac{\sum_i w_i (y_i - \hat{y}_i)^2}{\sum_i w_i y_i^2}$$

## Architecture

![Jane Street Real-Time Market Forecasting Pipeline](docs/diagrams/janestreet_pipeline.svg)

## Key Technical Highlights

- **Memory-Efficient Parquet Wrangling (`wrangle_data.ipynb`):** Recursively loads sharded competition Parquet partitions and downcasts integer and floating-point columns (`int8`/`int16`/`int32`, `float16`/`float32`) to keep multi-million-row tables within memory budgets.
- **Lazy Polars Preprocessing & 1-Day Responder Lags (`preprocessing.ipynb`):** Filters recent market regimes (`date_id > 1100`), computes 1-day lagged responders (`responder_0_lag_1` … `responder_8_lag_1`) from the final record of `date_id - 1` per `symbol_id`, left-joins lags onto each trading day, and exports date-partitioned `training.parquet` and `validation.parquet` (5% chronological holdout).
- **Temporal Feature Screening (`tsfresh.ipynb`):** Uses Dask and `tsfresh` (`make_forecasting_frame` with a 1-day rolling lookback + `extract_relevant_features`) per symbol to explore statistically relevant temporal features for future `responder_6`.
- **Three Optuna-Tuned Model Tracks:**
  - **XGBoost Histogram Regressor (`xgb.ipynb`):** `tree_method="hist"`, `reg:squarederror`, Optuna hyperparameter tuning over 90 features (`symbol_id`, `time_id`, 79 market features, and 9 lagged responders) with sample weights.
  - **Bayesian Ridge Regression (`bayesridge.ipynb`):** 3-fold cross-validation with Optuna hyperparameter search on the 79 anonymised features using sample weights, producing CV-score-weighted fold blending.
  - **PyTorch Lightning MLP (`nn.ipynb`):** Polars per-symbol forward-fill, backward-fill, and zero-fill imputation on 88 features (`79` market features + `9` lagged responders), chronological split (`date_id < 1600` vs `≥ 1600`), 2-layer `Linear → BatchNorm1d → LeakyReLU → Dropout` network (`2038 → 2732 → 1`, output scaled `× 5`) trained with sample-weighted MSE loss, Cosine Annealing learning-rate decay, and early stopping on Apple MPS.

## Repository Structure

| File | Description |
| :--- | :--- |
| `wrangle_data.ipynb` | Sharded Parquet ingestion and dtype downcasting (`reduce_mem_usage`). |
| `preprocessing.ipynb` | Lazy Polars pipeline (`date_id > 1100`), 1-day per-symbol responder lags, and chronological `training.parquet` / `validation.parquet` export. |
| `tsfresh.ipynb` | Dask + `tsfresh` rolling forecast frame exploration and relevance filtering per symbol. |
| `xgb.ipynb` | Optuna-tuned histogram `XGBRegressor` on 90 features with sample-weighted $R^2$ evaluation and per-symbol diagnostics. |
| `bayesridge.ipynb` | 3-fold Optuna-tuned `BayesianRidge` baseline with sample weights and CV-weighted fold ensembling. |
| `nn.ipynb` | PyTorch Lightning MLP (`BatchNorm1d`, `LeakyReLU`, `Dropout`), weighted MSE loss, Optuna search, and chronological validation. |
| `docs/generate_diagrams.py` | Standalone zero-dependency script generating `docs/diagrams/janestreet_pipeline.svg`. |

## Regenerating Diagrams

```bash
python3 docs/generate_diagrams.py
```
