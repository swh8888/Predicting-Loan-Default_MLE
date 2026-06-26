"""Batch inference stage.

Loads the champion model and scores every inference-month cohort, writing the
predictions as a gold table partition per month. Only feature data available at
prediction time is used, so no future information enters the scores.
"""

import json
import os

import joblib
import pandas as pd

from utils import config
from utils.date_utils import generate_first_of_month_dates
from scripts.ml_pipeline.feature_store import load_features_for_month


def _load_champion():
    """Load the champion pipeline and its metadata from the model store."""
    model_path = os.path.join(config.MODEL_STORE_DIR, "champion_model.pkl")
    meta_path = os.path.join(config.MODEL_STORE_DIR, "champion_metadata.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Champion model not found at {model_path}. Run training first.")
    model = joblib.load(model_path)
    with open(meta_path) as f:
        metadata = json.load(f)
    return model, metadata


def score_month(model, metadata, date_str):
    """Score a single feature month and write its predictions gold partition."""
    feats = load_features_for_month(date_str)
    if feats is None or feats.empty:
        print(f"[inference] no features for {date_str}, skipping")
        return None

    X = feats[metadata["feature_list"]]
    scores = model.predict_proba(X)[:, 1]

    out_df = pd.DataFrame({
        "Customer_ID": feats["Customer_ID"].values,
        "snapshot_date": date_str,
        "score": scores,
        "predicted_label": (scores >= metadata["score_threshold"]).astype(int),
        "model_name": metadata["model_name"],
    })

    os.makedirs(config.GOLD_PREDICTIONS_DIR, exist_ok=True)
    out_path = os.path.join(config.GOLD_PREDICTIONS_DIR, f"gold_predictions_{date_str.replace('-', '_')}.parquet")
    out_df.to_parquet(out_path, index=False)
    print(f"[inference] {date_str}: scored {len(out_df)} customers, mean score {scores.mean():.4f} -> {out_path}")
    return out_df


def run_inference():
    """Score every month in the inference window."""
    model, metadata = _load_champion()
    months = generate_first_of_month_dates(config.INFERENCE_FEATURE_START, config.INFERENCE_FEATURE_END)
    for date_str in months:
        score_month(model, metadata, date_str)


if __name__ == "__main__":
    run_inference()
