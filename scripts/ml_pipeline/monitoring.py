"""Model monitoring stage.

Across the inference window this stage measures:
  - Stability: population stability index (PSI) of the score distribution
    against the frozen training baseline, plus per-feature drift PSI.
  - Performance: AUROC for months whose labels have matured (feature month
    T has its label observable at T+6).

Results are written as monitoring gold partitions and a combined summary, and
the key signals are visualised as PNG charts for the presentation deck.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend for container/CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from utils import config
from utils.date_utils import generate_first_of_month_dates, add_months
from scripts.ml_pipeline.feature_store import (
    load_features_for_month, load_labels_for_label_month,
)

EPS = 1e-4


def _psi(expected_props, actual_props):
    """Population stability index between two binned proportion vectors."""
    e = np.asarray(expected_props, dtype=float) + EPS
    a = np.asarray(actual_props, dtype=float) + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def _props_over_edges(values, edges):
    """Bin values over fixed edges and return the proportion in each bin."""
    counts, _ = np.histogram(np.asarray(values, dtype=float), bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros(len(counts))
    return counts / total


def _psi_status(psi_value):
    """Map a PSI value to a stability status label."""
    if psi_value < config.PSI_STABLE:
        return "stable"
    if psi_value < config.PSI_WARN:
        return "slight_drift"
    return "significant_drift"


def _feature_baselines(model, metadata):
    """Build per-feature baseline bin edges and proportions from training data.

    Recomputed from the training feature months so feature drift is measured
    against the same population the model was trained on.
    """
    frames = []
    for t in metadata["train_months"]:
        feats = load_features_for_month(t)
        if feats is not None and not feats.empty:
            frames.append(feats[metadata["feature_list"]])
    base = pd.concat(frames, ignore_index=True)

    baselines = {}
    for feat in metadata["feature_list"]:
        vals = base[feat].dropna().astype(float).values
        if len(vals) == 0:
            continue
        edges = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
        if len(edges) < 2:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        baselines[feat] = (edges, _props_over_edges(vals, edges))
    return baselines


def _baseline_scores(model, metadata):
    """Score the holdout (test) months to get the reference score distribution.

    Matches the PSI baseline, which is also frozen on the out-of-sample test
    scores, so the distribution chart and the PSI metric tell a consistent story.
    """
    frames = []
    for t in metadata["test_months"]:
        feats = load_features_for_month(t)
        if feats is not None and not feats.empty:
            frames.append(feats)
    base = pd.concat(frames, ignore_index=True)
    return model.predict_proba(base[metadata["feature_list"]])[:, 1]


def run_monitoring():
    """Compute monitoring metrics for every inference month and render charts."""
    model_path = os.path.join(config.MODEL_STORE_DIR, "champion_model.pkl")
    meta_path = os.path.join(config.MODEL_STORE_DIR, "champion_metadata.json")
    model = joblib.load(model_path)
    with open(meta_path) as f:
        metadata = json.load(f)

    score_edges = np.asarray(metadata["psi_baseline_edges"], dtype=float)
    score_expected = metadata["psi_baseline_props"]
    feat_baselines = _feature_baselines(model, metadata)

    os.makedirs(config.GOLD_MONITORING_DIR, exist_ok=True)
    os.makedirs(config.MONITORING_PLOTS_DIR, exist_ok=True)

    months = generate_first_of_month_dates(config.INFERENCE_FEATURE_START, config.INFERENCE_FEATURE_END)
    rows = []
    score_samples = {}  # month -> scores for the distribution plot

    for t in months:
        pred_path = os.path.join(config.GOLD_PREDICTIONS_DIR, f"gold_predictions_{t.replace('-', '_')}.parquet")
        if not os.path.exists(pred_path):
            print(f"[monitor] no predictions for {t}, skipping")
            continue
        preds = pd.read_parquet(pred_path)
        scores = preds["score"].values
        score_samples[t] = scores

        # Score stability
        actual_props = _props_over_edges(scores, score_edges)
        psi_score = _psi(score_expected, actual_props)

        # Feature drift
        feats = load_features_for_month(t)
        feat_psi = {}
        for feat, (edges, expected) in feat_baselines.items():
            vals = feats[feat].dropna().astype(float).values if feats is not None else []
            if len(vals) == 0:
                continue
            feat_psi[feat] = _psi(expected, _props_over_edges(vals, edges))

        # Performance (only if labels have matured)
        label_month = add_months(t, config.LABEL_LAG_MONTHS)
        labels = load_labels_for_label_month(label_month)
        auc = None
        default_rate = None
        if labels is not None and not labels.empty:
            merged = preds.merge(labels, on="Customer_ID", how="inner")
            if merged["label"].nunique() > 1:
                auc = float(roc_auc_score(merged["label"], merged["score"]))
                default_rate = float(merged["label"].mean())

        row = {
            "snapshot_date": t,
            "n_records": int(len(preds)),
            "mean_score": float(scores.mean()),
            "psi_score": psi_score,
            "psi_status": _psi_status(psi_score),
            "auc": auc,
            "actual_default_rate": default_rate,
            "label_month": label_month,
        }
        for feat, val in feat_psi.items():
            row[f"psi_{feat}"] = val
        rows.append(row)

        # Per-month monitoring partition
        month_path = os.path.join(config.GOLD_MONITORING_DIR, f"gold_monitoring_{t.replace('-', '_')}.parquet")
        pd.DataFrame([row]).to_parquet(month_path, index=False)
        auc_txt = f"{auc:.4f}" if auc is not None else "n/a (labels not matured)"
        print(f"[monitor] {t}: PSI={psi_score:.4f} ({row['psi_status']}) AUC={auc_txt}")

    if not rows:
        raise RuntimeError("No monitoring rows produced. Run inference first.")

    summary = pd.DataFrame(rows).sort_values("snapshot_date").reset_index(drop=True)
    summary_path = os.path.join(config.GOLD_MONITORING_DIR, "gold_monitoring_summary.parquet")
    summary.to_parquet(summary_path, index=False)
    print(f"[monitor] saved monitoring summary to {summary_path}")

    _plot_all(summary, score_samples, model, metadata)
    return summary


def _plot_all(summary, score_samples, model, metadata):
    """Render the four monitoring charts used in the presentation deck."""
    months = summary["snapshot_date"].tolist()

    # 1. AUC over time
    auc_df = summary.dropna(subset=["auc"])
    plt.figure(figsize=(9, 4.5))
    if not auc_df.empty:
        plt.plot(auc_df["snapshot_date"], auc_df["auc"], marker="o", color="#1f77b4")
        plt.ylim(0.5, 1.0)
    plt.title("Model AUROC over time (matured-label months)")
    plt.xlabel("Inference month")
    plt.ylabel("AUROC")
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.MONITORING_PLOTS_DIR, "auc_over_time.png"), dpi=120)
    plt.close()

    # 2. Score PSI over time
    plt.figure(figsize=(9, 4.5))
    colors = ["#2ca02c" if s == "stable" else "#ff7f0e" if s == "slight_drift" else "#d62728"
              for s in summary["psi_status"]]
    plt.bar(summary["snapshot_date"], summary["psi_score"], color=colors)
    plt.axhline(config.PSI_STABLE, color="orange", linestyle="dashed", label=f"warn ({config.PSI_STABLE})")
    plt.axhline(config.PSI_WARN, color="red", linestyle="dashed", label=f"retrain ({config.PSI_WARN})")
    plt.title("Score stability (PSI) over time")
    plt.xlabel("Inference month")
    plt.ylabel("PSI vs holdout baseline")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.MONITORING_PLOTS_DIR, "psi_score_over_time.png"), dpi=120)
    plt.close()

    # 3. Score distribution: training baseline vs selected inference months
    plt.figure(figsize=(9, 4.5))
    baseline_scores = _baseline_scores(model, metadata)
    plt.hist(baseline_scores, bins=30, density=True, alpha=0.5, label="holdout baseline", color="#7f7f7f")
    pick = [months[0], months[len(months) // 2], months[-1]]
    for m in pick:
        if m in score_samples:
            plt.hist(score_samples[m], bins=30, density=True, histtype="step", linewidth=1.8, label=m)
    plt.title("Score distribution drift")
    plt.xlabel("Predicted default probability")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.MONITORING_PLOTS_DIR, "score_distribution.png"), dpi=120)
    plt.close()

    # 4. Feature drift: top 3 features by mean PSI
    # Only per-feature PSI columns: exclude psi_score and the psi_status label.
    psi_cols = [
        c for c in summary.columns
        if c.startswith("psi_") and c not in ("psi_score", "psi_status")
    ]
    if psi_cols:
        mean_psi = summary[psi_cols].mean().sort_values(ascending=False)
        top3 = mean_psi.head(3).index.tolist()
        plt.figure(figsize=(9, 4.5))
        for c in top3:
            plt.plot(summary["snapshot_date"], summary[c], marker="o", label=c.replace("psi_", ""))
        plt.axhline(config.PSI_WARN, color="red", linestyle="dashed", alpha=0.6)
        plt.title("Top-3 feature drift (PSI) over time")
        plt.xlabel("Inference month")
        plt.ylabel("Feature PSI")
        plt.xticks(rotation=45, ha="right")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(config.MONITORING_PLOTS_DIR, "feature_drift.png"), dpi=120)
        plt.close()

    print(f"[monitor] saved plots to {config.MONITORING_PLOTS_DIR}")


if __name__ == "__main__":
    run_monitoring()
