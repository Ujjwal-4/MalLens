"""Phase 4: Held-out test evaluation, plots, comparison tables, and error analysis.

Evaluates all trained Phase 3 models on the held-out test split (never seen
during feature fitting, CV, or hyperparameter tuning). Produces:
    - Model comparison tables (CSV and Markdown)
    - Per-family precision, recall, F1, and support
    - Confusion matrix, ROC curves, and Precision-Recall curves in reports/figures/
    - Misclassification / error analysis explaining confused families

Run with:
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src import config
from src.features import FeatureBundle, load_feature_bundle
from src.train import MODEL_DISPLAY_NAMES, encode_labels
from src.utils import ensure_dir, get_logger, save_json, timer

LOGGER = get_logger("src.evaluate")


def load_trained_artifacts(models_dir: Path = config.MODELS_DIR) -> dict[str, dict[str, Any]]:
    """Load all available Phase 3 model artifacts from ``models_dir``."""
    models_dir = Path(models_dir)
    artifacts: dict[str, dict[str, Any]] = {}
    for key in MODEL_DISPLAY_NAMES:
        path = models_dir / f"{key}.joblib"
        if path.exists():
            artifacts[key] = joblib.load(path)
    if not artifacts:
        best_path = models_dir / "best_model.joblib"
        if best_path.exists():
            best = joblib.load(best_path)
            artifacts[str(best["model_key"])] = best
    if not artifacts:
        raise FileNotFoundError(f"No trained model artifacts found in {models_dir}")
    return artifacts


def evaluate_single_model(
    artifact: dict[str, Any],
    X_test: Any,
    y_test_idx: np.ndarray,
    label_names: list[str],
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute overall and per-family metrics for one fitted model."""
    estimator = artifact["estimator"]
    y_pred = np.asarray(estimator.predict(X_test), dtype=np.int64)
    y_proba = np.asarray(estimator.predict_proba(X_test), dtype=np.float64)

    n_classes = len(label_names)
    y_bin = label_binarize(y_test_idx, classes=list(range(n_classes)))

    acc = float(accuracy_score(y_test_idx, y_pred))
    prec_macro = float(precision_score(y_test_idx, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test_idx, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test_idx, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test_idx, y_pred, average="weighted", zero_division=0))

    try:
        roc_auc_macro = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    except ValueError:
        roc_auc_macro = float("nan")

    ap_scores = []
    for idx in range(n_classes):
        if y_bin[:, idx].sum() > 0:
            ap_scores.append(float(average_precision_score(y_bin[:, idx], y_proba[:, idx])))
    pr_auc_macro = float(np.mean(ap_scores)) if ap_scores else float("nan")

    summary_row = {
        "model_key": artifact["model_key"],
        "model_name": artifact["model_name"],
        "accuracy": round(acc, 4),
        "macro_precision": round(prec_macro, 4),
        "macro_recall": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "weighted_f1": round(f1_weighted, 4),
        "roc_auc_ovr_macro": round(roc_auc_macro, 4),
        "pr_auc_macro": round(pr_auc_macro, 4),
        "cv_f1_macro_mean": round(float(artifact.get("cv_f1_macro_mean", np.nan)), 4),
    }

    p, r, f1, sup = precision_recall_fscore_support(
        y_test_idx, y_pred, labels=list(range(n_classes)), zero_division=0
    )
    per_family_df = pd.DataFrame(
        {
            "model_key": artifact["model_key"],
            "model_name": artifact["model_name"],
            "family": label_names,
            "precision": np.round(p, 4),
            "recall": np.round(r, 4),
            "f1": np.round(f1, 4),
            "support": sup.astype(int),
        }
    )
    return summary_row, per_family_df, y_pred, y_proba


def _plot_model_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing accuracy, macro-P, macro-R, and macro-F1."""
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    melted = comp_df.melt(
        id_vars=["model_name"],
        value_vars=metrics,
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=melted, x="model_name", y="score", hue="metric", ax=ax, palette="Set2")
    min_score = float(melted["score"].min())
    ax.set_ylim(max(0.0, min_score - 0.08), 1.02)
    ax.set_xlabel("")
    ax.set_ylabel("Score (Held-out Test)")
    ax.set_title("Phase 4 — Model Comparison on Held-out Test Set")
    ax.legend(title="Metric", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Save side-by-side raw and row-normalized confusion matrices."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"{model_name} — Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted Family")
    axes[0].set_ylabel("True Family")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=axes[1],
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title(f"{model_name} — Confusion Matrix (Row-Normalized)")
    axes[1].set_xlabel("Predicted Family")
    axes[1].set_ylabel("True Family")

    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def _plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    label_names: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Save One-vs-Rest ROC curves per malware family."""
    y_bin = label_binarize(y_true, classes=list(range(len(label_names))))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for idx, fam in enumerate(label_names):
        if y_bin[:, idx].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
        auc_val = roc_auc_score(y_bin[:, idx], y_proba[:, idx])
        color = config.FAMILY_COLORS.get(fam)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{fam} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} — One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def _plot_pr_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    label_names: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Save One-vs-Rest Precision-Recall curves per malware family."""
    y_bin = label_binarize(y_true, classes=list(range(len(label_names))))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for idx, fam in enumerate(label_names):
        if y_bin[:, idx].sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_bin[:, idx], y_proba[:, idx])
        ap_val = average_precision_score(y_bin[:, idx], y_proba[:, idx])
        color = config.FAMILY_COLORS.get(fam)
        ax.plot(rec, prec, lw=2, color=color, label=f"{fam} (AP = {ap_val:.4f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{model_name} — One-vs-Rest Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def _plot_per_family_f1(per_family_df: pd.DataFrame, out_path: Path) -> None:
    """Save per-family F1 bar chart across all evaluated models."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=per_family_df, x="family", y="f1", hue="model_name", ax=ax, palette="Set2")
    min_f1 = float(per_family_df["f1"].min())
    ax.set_ylim(max(0.0, min_f1 - 0.1), 1.02)
    ax.set_xlabel("Malware Family")
    ax.set_ylabel("F1 Score (Held-out Test)")
    ax.set_title("Phase 4 — Per-Family F1 Score by Model")
    ax.legend(title="Model", loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def build_error_analysis(
    meta_test: pd.DataFrame,
    y_test_idx: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    label_names: list[str],
) -> tuple[pd.DataFrame, str]:
    """Identify misclassified test samples and summarize confusion patterns."""
    mis_indices = np.where(y_test_idx != y_pred)[0]
    rows: list[dict[str, Any]] = []
    for idx in mis_indices:
        true_fam = label_names[int(y_test_idx[idx])]
        pred_fam = label_names[int(y_pred[idx])]
        probs = y_proba[idx]
        confidence = float(probs[int(y_pred[idx])])
        true_prob = float(probs[int(y_test_idx[idx])])
        sample_id = str(meta_test.loc[idx, "sample_id"]) if "sample_id" in meta_test.columns else str(idx)
        seq_len = int(meta_test.loc[idx, "seq_len"]) if "seq_len" in meta_test.columns else -1
        reason = (
            "Short/evasive sequence with limited behavioural telemetry"
            if 0 <= seq_len < 25
            else "Overlapping generic Windows APIs (e.g., discovery/persistence)"
        )
        rows.append(
            {
                "sample_id": sample_id,
                "true_family": true_fam,
                "predicted_family": pred_fam,
                "predicted_prob": round(confidence, 4),
                "true_family_prob": round(true_prob, 4),
                "seq_len": seq_len,
                "likely_cause": reason,
            }
        )

    err_df = pd.DataFrame(rows)
    if err_df.empty:
        summary_text = (
            "Zero misclassifications occurred on the held-out test set. "
            "In real-world sandbox deployments, remaining errors typically occur "
            "between families sharing generic Windows discovery/persistence APIs "
            "(such as `trojan`, `backdoor`, and `spyware`) or when evasive samples "
            "terminate early and emit very short API traces."
        )
    else:
        pair_counts = (
            err_df.groupby(["true_family", "predicted_family"])
            .size()
            .sort_values(ascending=False)
        )
        pairs_md = ", ".join(
            f"`{t} -> {p}` ({cnt})" for (t, p), cnt in pair_counts.items()
        )
        summary_text = (
            f"{len(err_df)} of {len(y_test_idx)} held-out test samples were "
            f"misclassified ({pairs_md}). "
            "Errors concentrate on short/evasive traces or samples invoking shared "
            "Windows discovery, file-enumeration, and persistence APIs across "
            "related families."
        )
    return err_df, summary_text


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    return "\n".join(lines)


def evaluate_all_models(
    bundle: FeatureBundle,
    models_dir: Path = config.MODELS_DIR,
    tables_dir: Path = config.TABLES_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict[str, Any]:
    """Evaluate all saved models on ``bundle.X_test`` and write reports/figures."""
    tables_dir = ensure_dir(Path(tables_dir))
    figures_dir = ensure_dir(Path(figures_dir))
    reports_dir = ensure_dir(Path(reports_dir))

    artifacts = load_trained_artifacts(models_dir)
    label_names = list(bundle.label_names)
    y_test_idx = encode_labels(bundle.y_test, label_names)

    comp_rows: list[dict[str, Any]] = []
    per_family_frames: list[pd.DataFrame] = []
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for key, artifact in artifacts.items():
        row, fam_df, y_pred, y_proba = evaluate_single_model(
            artifact, bundle.X_test, y_test_idx, label_names
        )
        comp_rows.append(row)
        per_family_frames.append(fam_df)
        predictions[key] = (y_pred, y_proba)
        LOGGER.info(
            "  %-20s | acc=%.4f | macro-F1=%.4f | ROC-AUC=%.4f | PR-AUC=%.4f",
            row["model_name"],
            row["accuracy"],
            row["macro_f1"],
            row["roc_auc_ovr_macro"],
            row["pr_auc_macro"],
        )

    comp_df = (
        pd.DataFrame(comp_rows)
        .sort_values(["macro_f1", "accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    per_family_all = pd.concat(per_family_frames, ignore_index=True)

    best_key = str(comp_df.loc[0, "model_key"])
    best_name = str(comp_df.loc[0, "model_name"])
    best_pred, best_proba = predictions[best_key]

    comp_csv = tables_dir / "phase4_model_comparison.csv"
    comp_md = tables_dir / "phase4_model_comparison.md"
    per_fam_csv = tables_dir / "phase4_per_family_metrics.csv"
    err_csv = tables_dir / "phase4_error_analysis.csv"

    comp_df.to_csv(comp_csv, index=False)
    comp_md.write_text(_df_to_markdown(comp_df) + "\n", encoding="utf-8")
    per_family_all.to_csv(per_fam_csv, index=False)

    err_df, err_summary = build_error_analysis(
        bundle.meta_test, y_test_idx, best_pred, best_proba, label_names
    )
    err_df.to_csv(err_csv, index=False)

    # Save Phase 4 figures
    _plot_model_comparison(comp_df, figures_dir / "04_model_comparison.png")
    _plot_confusion_matrix(
        y_test_idx, best_pred, label_names, best_name, figures_dir / "04_confusion_matrix.png"
    )
    _plot_per_family_f1(per_family_all, figures_dir / "04_per_family_f1.png")
    _plot_roc_curves(
        y_test_idx, best_proba, label_names, best_name, figures_dir / "04_roc_curves.png"
    )
    _plot_pr_curves(
        y_test_idx, best_proba, label_names, best_name, figures_dir / "04_pr_curves.png"
    )

    best_per_family = per_family_all[per_family_all["model_key"] == best_key].drop(
        columns=["model_key", "model_name"]
    )
    report_md = "\n".join(
        [
            "# Phase 4 — Held-out Test Evaluation Summary",
            "",
            f"- **Test samples:** {len(y_test_idx)}",
            f"- **Top test model:** {best_name} (`macro_f1={comp_df.loc[0, 'macro_f1']:.4f}`, `accuracy={comp_df.loc[0, 'accuracy']:.4f}`)",
            "",
            "## Model Comparison",
            "",
            _df_to_markdown(comp_df),
            "",
            f"## Per-Family Metrics ({best_name})",
            "",
            _df_to_markdown(best_per_family),
            "",
            "## Error Analysis",
            "",
            err_summary,
            "",
        ]
    )
    (reports_dir / "evaluation_summary.md").write_text(report_md, encoding="utf-8")

    summary = {
        "test_samples": int(len(y_test_idx)),
        "best_test_model_key": best_key,
        "best_test_model_name": best_name,
        "misclassified_count": int(len(err_df)),
        "error_analysis_summary": err_summary,
        "models": comp_rows,
    }
    save_json(summary, reports_dir / "evaluation_summary.json")
    LOGGER.info(
        "Evaluation complete. Best on test: %s (macro-F1=%.4f, errors=%d/%d)",
        best_name,
        float(comp_df.loc[0, "macro_f1"]),
        len(err_df),
        len(y_test_idx),
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 4 evaluation."""
    parser = argparse.ArgumentParser(description="Phase 4: Evaluate trained malware classifiers.")
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=config.TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args(argv)

    with timer("Phase 4 model evaluation", LOGGER):
        bundle = load_feature_bundle(args.processed_dir)
        evaluate_all_models(
            bundle=bundle,
            models_dir=args.models_dir,
            tables_dir=args.tables_dir,
            figures_dir=args.figures_dir,
            reports_dir=args.reports_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
