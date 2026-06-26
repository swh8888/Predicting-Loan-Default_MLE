"""Model training stage.

Builds a labelled dataset with a time-based train/test split, trains three
candidate models inside leakage-safe sklearn Pipelines, evaluates them, and
saves the best (champion) model plus metadata to the model store.

Leakage controls:
  - Features at month T are matched to labels at T+6 (handled in feature_store).
  - Train and test months are disjoint and ordered in time.
  - Imputation and scaling live inside the Pipeline, fit only on the train fold.
"""

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import config
from scripts.ml_pipeline.feature_store import build_labelled_dataset


def _build_pipeline(classifier):
    """Wrap a classifier with median imputation and standard scaling."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", classifier),
    ])


def _candidate_models():
    """Return the candidate models keyed by name."""
    return {
        "logistic_regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=config.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, n_jobs=-1, random_state=config.RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=config.RANDOM_STATE,
        ),
    }


def _ks_statistic(y_true, y_score):
    """Kolmogorov-Smirnov statistic: max separation of TPR and FPR curves."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def _evaluate(pipeline, X, y):
    """Compute the standard credit-model metrics on a holdout set."""
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= config.SCORE_THRESHOLD).astype(int)
    auroc = roc_auc_score(y, proba)
    return {
        "auroc": float(auroc),
        "gini": float(2 * auroc - 1),
        "ks": _ks_statistic(y, proba),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def _psi_baseline(scores, n_bins=10):
    """Freeze PSI reference bins from the training score distribution.

    Returns quantile bin edges (with open outer edges) and the expected
    proportion of records in each bin, to be reused unchanged at monitoring time.
    """
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(scores, quantiles)
    edges = np.unique(edges)  # collapse duplicate edges on skewed scores
    edges[0], edges[-1] = -np.inf, np.inf
    counts, _ = np.histogram(scores, bins=edges)
    props = counts / counts.sum()
    return edges.tolist(), props.tolist()


def train():
    """Run the full training stage and persist the champion model + metadata."""
    os.makedirs(config.MODEL_STORE_DIR, exist_ok=True)
    os.makedirs(config.GOLD_MODEL_EVAL_DIR, exist_ok=True)

    print("[train] building train/test datasets")
    train_df = build_labelled_dataset(config.TRAIN_SPLIT_MONTHS)
    test_df = build_labelled_dataset(config.TEST_SPLIT_MONTHS)

    X_train, y_train = train_df[config.MODEL_FEATURES], train_df["label"]
    X_test, y_test = test_df[config.MODEL_FEATURES], test_df["label"]
    print(f"[train] train rows: {len(X_train)} (default rate {y_train.mean():.3f}), "
          f"test rows: {len(X_test)} (default rate {y_test.mean():.3f})")

    # Train candidates sequentially (avoids resource contention with Spark/joblib).
    results = []
    fitted = {}
    for name, clf in _candidate_models().items():
        print(f"[train] fitting {name}")
        pipe = _build_pipeline(clf)
        pipe.fit(X_train, y_train)
        metrics = _evaluate(pipe, X_test, y_test)
        metrics["model_name"] = name
        results.append(metrics)
        fitted[name] = pipe
        print(f"[train] {name}: AUROC={metrics['auroc']:.4f} Gini={metrics['gini']:.4f} KS={metrics['ks']:.4f}")

    # Select champion by AUROC
    best = max(results, key=lambda r: r["auroc"])
    champion_name = best["model_name"]
    champion = fitted[champion_name]
    print(f"[train] champion: {champion_name} (AUROC={best['auroc']:.4f})")

    # Freeze PSI baseline on champion's out-of-sample (test) scores. Using test
    # rather than training scores is important: training scores from models like
    # RandomForest are overfit and concentrated, which would make every future
    # month look drifted. The test distribution reflects expected production scores.
    baseline_scores = champion.predict_proba(X_test)[:, 1]
    psi_edges, psi_props = _psi_baseline(baseline_scores)

    # Persist champion model (full pipeline) and metadata
    model_path = os.path.join(config.MODEL_STORE_DIR, "champion_model.pkl")
    joblib.dump(champion, model_path)

    metadata = {
        "model_name": champion_name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_list": config.MODEL_FEATURES,
        "label_def": f"{config.LABEL_DPD}dpd_{config.LABEL_MOB}mob",
        "train_months": config.TRAIN_SPLIT_MONTHS,
        "test_months": config.TEST_SPLIT_MONTHS,
        "metrics": {k: v for k, v in best.items() if k != "model_name"},
        "psi_baseline_edges": psi_edges,
        "psi_baseline_props": psi_props,
        "score_threshold": config.SCORE_THRESHOLD,
    }
    meta_path = os.path.join(config.MODEL_STORE_DIR, "champion_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Save full model comparison as a gold table
    eval_df = pd.DataFrame(results)
    eval_df["champion"] = eval_df["model_name"] == champion_name
    eval_df["trained_at"] = metadata["trained_at"]
    eval_path = os.path.join(config.GOLD_MODEL_EVAL_DIR, "gold_model_evaluation.parquet")
    eval_df.to_parquet(eval_path, index=False)

    print(f"[train] saved champion to {model_path}")
    print(f"[train] saved metadata to {meta_path}")
    print(f"[train] saved evaluation table to {eval_path}")
    return metadata


if __name__ == "__main__":
    train()
