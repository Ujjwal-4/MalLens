"""Phase 5: Global and per-sample SHAP explainability + plain-English explanations.

Uses ``shap.TreeExplainer`` (for tree-based best models such as Random Forest
or XGBoost) or ``shap.LinearExplainer`` / ``KernelExplainer`` fallback to compute:
    - Global feature importance (model-native + mean |SHAP|)
    - Per-sample SHAP contributions for SOC triage
    - Top-5 plain-English behavioural explanations per prediction

Run with:
    python -m src.explain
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
import scipy.sparse as sp
import shap

from src import config
from src.features import FeatureBundle, load_feature_bundle
from src.utils import ensure_dir, get_logger, save_json, timer

LOGGER = get_logger("src.explain")

# Human-readable behaviour phrases for semantic and IOC feature groups.
_SEMANTIC_PHRASES: dict[str, str] = {
    "crypto": "file-encryption / cryptographic API calls",
    "file": "file-system creation/modification/deletion API calls",
    "registry": "Windows registry modification API calls",
    "network": "network / C2 communication API calls",
    "process": "process-creation and memory-manipulation API calls",
    "injection": "process-injection API calls",
    "persistence": "autostart and persistence-related API calls",
    "discovery": "system and environment discovery API calls",
    "spyware": "keylogging, clipboard, or screen-capture API calls",
    "evasion": "anti-analysis / sandbox-evasion API calls",
}

_EXACT_FEATURE_PHRASES: dict[str, str] = {
    "ioc_file_created": "count of created files",
    "ioc_file_modified": "count of modified files",
    "ioc_file_deleted": "count of deleted files",
    "ioc_file_total": "total file-system operations",
    "ioc_file_delete_ratio": "ratio of deleted to total file operations",
    "ioc_reg_keys": "count of modified Windows registry keys",
    "ioc_reg_deletes": "count of deleted registry keys",
    "ioc_reg_run_persistence": "Run/RunOnce registry persistence indicators",
    "ioc_reg_services_persistence": "Windows Services registry persistence indicators",
    "ioc_net_dns_count": "count of DNS lookup requests",
    "ioc_net_http_count": "count of HTTP host connections",
    "ioc_net_unique_ips": "count of unique destination IP addresses",
    "ioc_net_unique_ports": "count of unique destination network ports",
    "ioc_net_private_ip_ratio": "ratio of internal/RFC1918 IP connections (lateral movement)",
    "ioc_proc_children": "count of spawned child processes",
    "ioc_proc_injected": "count of injected target processes",
    "seq_length": "total length of the API call sequence",
    "seq_unique_apis": "number of distinct APIs invoked",
    "seq_entropy": "diversity (Shannon entropy) of API calls",
    "seq_repeat_ratio": "repetition rate of consecutive/repeated API calls",
}


def _to_dense_float32(X: Any) -> np.ndarray:
    """Convert sparse or dense feature input to a 2D float32 numpy array."""
    if sp.issparse(X):
        arr = X.toarray()
    else:
        arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr.astype(np.float32, copy=False)


def _normalize_shap_values(raw_values: Any, n_classes: int) -> np.ndarray:
    """Normalize SHAP output to shape ``(n_samples, n_features, n_classes)``."""
    if isinstance(raw_values, list):
        stacked = np.stack([np.asarray(v) for v in raw_values], axis=-1)
        return stacked
    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        if arr.shape[0] == n_classes and arr.shape[2] != n_classes:
            return np.transpose(arr, (1, 2, 0))
        return arr
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def build_explainer(estimator: Any, X_background: Any | None = None) -> shap.Explainer:
    """Create an appropriate SHAP explainer for the fitted estimator."""
    inner = estimator.named_steps["clf"] if hasattr(estimator, "named_steps") else estimator
    if hasattr(inner, "estimators_") or inner.__class__.__name__.startswith("XGB"):
        return shap.TreeExplainer(inner)
    if X_background is not None:
        bg = _to_dense_float32(X_background[: min(50, X_background.shape[0])])
        return shap.Explainer(estimator.predict_proba, bg)
    return shap.Explainer(inner)


def compute_shap_tensor(
    explainer: Any,
    estimator: Any,
    X: Any,
    n_classes: int,
) -> np.ndarray:
    """Compute SHAP values with shape ``(n_samples, n_features, n_classes)``."""
    X_in = _to_dense_float32(X)
    if hasattr(estimator, "named_steps") and "scaler" in estimator.named_steps:
        if isinstance(explainer, shap.TreeExplainer):
            X_in = _to_dense_float32(estimator.named_steps["scaler"].transform(X_in))

    if isinstance(explainer, shap.TreeExplainer):
        raw = explainer.shap_values(X_in, check_additivity=False)
        return _normalize_shap_values(raw, n_classes=n_classes)

    explanation = explainer(X_in)
    return _normalize_shap_values(explanation.values, n_classes=n_classes)


def describe_feature_phrase(
    feature_name: str,
    feature_descriptions: dict[str, str] | None = None,
) -> str:
    """Convert an internal feature name into a concise cybersecurity behaviour phrase."""
    if feature_name in _EXACT_FEATURE_PHRASES:
        return _EXACT_FEATURE_PHRASES[feature_name]

    if feature_name.startswith("api_freq__"):
        api = feature_name.split("__", 1)[1]
        return f"frequency of `{api}` API calls"

    if feature_name.startswith("bigram__"):
        pair = feature_name.split("__", 1)[1].replace(" ", " -> ")
        return f"API bigram sequence `{pair}`"

    if feature_name.startswith("trigram__"):
        tri = feature_name.split("__", 1)[1].replace(" ", " -> ")
        return f"API trigram sequence `{tri}`"

    if feature_name.startswith("sem_"):
        for key, phrase in _SEMANTIC_PHRASES.items():
            if f"_{key}_" in feature_name or feature_name.endswith(f"_{key}"):
                return phrase

    if feature_name.startswith("ioc_net_port_"):
        port = feature_name.rsplit("_", 1)[-1]
        return f"network traffic on port {port}"

    if feature_name.startswith("ioc_proc_cmd_"):
        cmd = feature_name.rsplit("_", 1)[-1]
        return f"suspicious command/tool indicator (`{cmd}`)"

    if feature_descriptions and feature_name in feature_descriptions:
        return feature_descriptions[feature_name].rstrip(".")

    return feature_name.replace("_", " ")


def explain_prediction_plain_english(
    shap_row: np.ndarray,
    x_row: np.ndarray,
    feature_names: list[str],
    predicted_family: str,
    top_k: int = 5,
    feature_descriptions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return the top-k behaviours driving a prediction in plain English."""
    shap_arr = np.asarray(shap_row, dtype=np.float64).ravel()
    x_arr = np.asarray(x_row, dtype=np.float64).ravel()

    # Prioritize positive contributors pushing toward the predicted family.
    pos_indices = np.where(shap_arr > 0)[0]
    if len(pos_indices) >= top_k:
        ranked = pos_indices[np.argsort(shap_arr[pos_indices])[::-1][:top_k]]
    else:
        ranked = np.argsort(np.abs(shap_arr))[::-1][:top_k]

    results: list[dict[str, Any]] = []
    for idx in ranked:
        fname = feature_names[int(idx)]
        fval = float(x_arr[int(idx)])
        sval = float(shap_arr[int(idx)])
        phrase = describe_feature_phrase(fname, feature_descriptions=feature_descriptions)

        if sval >= 0:
            level = "high" if fval >= 1.0 else ("elevated" if fval > 0.0 else "absence of")
            sentence = (
                f"{level} {phrase} (value={fval:.3g}, SHAP=+{sval:.3f}), "
                f"which indicates {predicted_family}"
            )
        else:
            sentence = (
                f"low/atypical {phrase} (value={fval:.3g}, SHAP={sval:.3f}) "
                f"relative to {predicted_family}"
            )

        results.append(
            {
                "feature": fname,
                "feature_value": round(fval, 4),
                "shap_value": round(sval, 4),
                "behaviour_phrase": phrase,
                "explanation": sentence,
            }
        )
    return results


def explain_single_sample(
    artifact: dict[str, Any],
    x_row: Any,
    top_k: int = 5,
    explainer: Any | None = None,
    feature_descriptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Predict family, confidence, and top-k plain-English SHAP behaviours for one sample."""
    estimator = artifact["estimator"]
    label_names: list[str] = list(artifact["label_names"])
    feature_names: list[str] = list(artifact["feature_names"])

    x_dense = _to_dense_float32(x_row)
    probs = np.asarray(estimator.predict_proba(x_dense)[0], dtype=np.float64)
    pred_idx = int(np.argmax(probs))
    pred_family = label_names[pred_idx]
    confidence = float(probs[pred_idx])

    if explainer is None:
        explainer = build_explainer(estimator)
    shap_tensor = compute_shap_tensor(explainer, estimator, x_dense, n_classes=len(label_names))
    shap_vec = shap_tensor[0, :, pred_idx]

    top_behaviors = explain_prediction_plain_english(
        shap_row=shap_vec,
        x_row=x_dense[0],
        feature_names=feature_names,
        predicted_family=pred_family,
        top_k=top_k,
        feature_descriptions=feature_descriptions,
    )
    return {
        "predicted_family": pred_family,
        "confidence": confidence,
        "probabilities": {fam: float(p) for fam, p in zip(label_names, probs)},
        "top_behaviors": top_behaviors,
        "shap_vector": shap_vec,
        "feature_vector": x_dense[0],
    }


def _load_feature_descriptions(processed_dir: Path) -> dict[str, str]:
    dict_path = Path(processed_dir) / "feature_dictionary.csv"
    if not dict_path.exists():
        return {}
    df = pd.read_csv(dict_path)
    if {"feature_name", "description"}.issubset(df.columns):
        return dict(zip(df["feature_name"].astype(str), df["description"].astype(str)))
    return {}


def _plot_global_shap_bar(
    mean_abs_by_class: np.ndarray,
    feature_names: list[str],
    label_names: list[str],
    out_path: Path,
    top_n: int = 20,
) -> None:
    """Plot top-N features by mean |SHAP| stacked across malware families."""
    total_mean = mean_abs_by_class.sum(axis=1)
    top_idx = np.argsort(total_mean)[::-1][:top_n][::-1]

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    left = np.zeros(len(top_idx), dtype=np.float64)
    y_pos = np.arange(len(top_idx))
    for cls_idx, fam in enumerate(label_names):
        vals = mean_abs_by_class[top_idx, cls_idx]
        ax.barh(
            y_pos,
            vals,
            left=left,
            label=fam,
            color=config.FAMILY_COLORS.get(fam),
        )
        left += vals

    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in top_idx], fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value| (average impact on model output)")
    ax.set_title(f"Phase 5 — Global SHAP Feature Importance (Top {top_n})")
    ax.legend(title="Family", loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def _plot_model_importance(
    estimator: Any,
    feature_names: list[str],
    model_name: str,
    out_path: Path,
    top_n: int = 20,
) -> pd.Series | None:
    """Plot native model feature importances if available."""
    inner = estimator.named_steps["clf"] if hasattr(estimator, "named_steps") else estimator
    if not hasattr(inner, "feature_importances_"):
        return None
    importances = np.asarray(inner.feature_importances_, dtype=np.float64)
    top_idx = np.argsort(importances)[::-1][:top_n][::-1]

    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    ax.barh(np.arange(len(top_idx)), importances[top_idx], color="#4C78A8")
    ax.set_yticks(np.arange(len(top_idx)))
    ax.set_yticklabels([feature_names[i] for i in top_idx], fontsize=8.5)
    ax.set_xlabel("Model Feature Importance")
    ax.set_title(f"Phase 5 — {model_name} Native Feature Importance (Top {top_n})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return pd.Series(importances, index=feature_names)


def _plot_sample_shap_bar(
    shap_vec: np.ndarray,
    x_vec: np.ndarray,
    feature_names: list[str],
    sample_id: str,
    predicted_family: str,
    confidence: float,
    out_path: Path,
    top_n: int = 12,
) -> None:
    """Plot per-sample top SHAP contributors for one representative prediction."""
    top_idx = np.argsort(np.abs(shap_vec))[::-1][:top_n][::-1]
    vals = shap_vec[top_idx]
    colors = ["#E45756" if v >= 0 else "#4C78A8" for v in vals]
    labels = [f"{feature_names[i]} = {x_vec[i]:.3g}" for i in top_idx]

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.barh(np.arange(len(top_idx)), vals, color=colors)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(np.arange(len(top_idx)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(f"SHAP contribution toward '{predicted_family}'")
    ax.set_title(
        f"Sample {sample_id} -> {predicted_family} (confidence={confidence:.2%})"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def run_explainability(
    bundle: FeatureBundle,
    models_dir: Path = config.MODELS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    tables_dir: Path = config.TABLES_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    max_shap_samples: int = 180,
) -> dict[str, Any]:
    """Generate global SHAP plots, feature importance table, and plain-English examples."""
    tables_dir = ensure_dir(Path(tables_dir))
    figures_dir = ensure_dir(Path(figures_dir))
    reports_dir = ensure_dir(Path(reports_dir))

    best_path = Path(models_dir) / "best_model.joblib"
    artifact = joblib.load(best_path)
    estimator = artifact["estimator"]
    label_names: list[str] = list(artifact["label_names"])
    feature_names: list[str] = list(artifact["feature_names"])
    model_name = str(artifact["model_name"])
    feature_descriptions = _load_feature_descriptions(processed_dir)

    # Subsample X_test evenly across families for fast, representative global SHAP.
    n_test = bundle.X_test.shape[0]
    if n_test > max_shap_samples:
        rng = np.random.default_rng(config.RANDOM_SEED)
        chosen: list[int] = []
        per_cls = max(1, max_shap_samples // len(label_names))
        for fam in label_names:
            fam_idx = np.where(bundle.y_test == fam)[0]
            take = min(len(fam_idx), per_cls)
            if take > 0:
                chosen.extend(rng.choice(fam_idx, size=take, replace=False).tolist())
        sample_indices = np.asarray(sorted(chosen), dtype=int)
    else:
        sample_indices = np.arange(n_test, dtype=int)

    LOGGER.info("Computing SHAP values on %d test samples for %s ...", len(sample_indices), model_name)
    explainer = build_explainer(estimator, X_background=bundle.X_train)
    shap_tensor = compute_shap_tensor(
        explainer, estimator, bundle.X_test[sample_indices], n_classes=len(label_names)
    )
    mean_abs_by_class = np.mean(np.abs(shap_tensor), axis=0)  # (n_features, n_classes)
    total_mean_abs = mean_abs_by_class.sum(axis=1)

    native_imp = _plot_model_importance(
        estimator,
        feature_names,
        model_name,
        figures_dir / "05_model_feature_importance.png",
    )
    _plot_global_shap_bar(
        mean_abs_by_class,
        feature_names,
        label_names,
        figures_dir / "05_shap_summary_bar.png",
    )

    imp_df = pd.DataFrame(
        {
            "feature_name": feature_names,
            "mean_abs_shap": np.round(total_mean_abs, 6),
            "model_importance": np.round(native_imp.to_numpy(), 6)
            if native_imp is not None
            else np.nan,
            "plain_english": [
                describe_feature_phrase(f, feature_descriptions) for f in feature_names
            ],
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df.head(50).to_csv(tables_dir / "phase5_feature_importance.csv", index=False)

    # Per-sample plain-English explanations: 1 representative sample per family
    family_examples: list[dict[str, Any]] = []
    plotted_sample = False
    for fam in label_names:
        fam_idx = np.where(bundle.y_test == fam)[0]
        if len(fam_idx) == 0:
            continue
        row_pos = int(fam_idx[0])
        sample_id = (
            str(bundle.meta_test.loc[row_pos, "sample_id"])
            if "sample_id" in bundle.meta_test.columns
            else str(row_pos)
        )
        explained = explain_single_sample(
            artifact,
            bundle.X_test[row_pos],
            top_k=5,
            explainer=explainer,
            feature_descriptions=feature_descriptions,
        )
        family_examples.append(
            {
                "sample_id": sample_id,
                "true_family": fam,
                "predicted_family": explained["predicted_family"],
                "confidence": round(explained["confidence"], 4),
                "top_behaviors": explained["top_behaviors"],
            }
        )
        if not plotted_sample or fam == "ransomware":
            _plot_sample_shap_bar(
                shap_vec=explained["shap_vector"],
                x_vec=explained["feature_vector"],
                feature_names=feature_names,
                sample_id=sample_id,
                predicted_family=explained["predicted_family"],
                confidence=explained["confidence"],
                out_path=figures_dir / "05_shap_sample_waterfall.png",
            )
            plotted_sample = True

    md_lines = [
        "# Phase 5 — Explainability Summary",
        "",
        f"- **Explained model:** {model_name}",
        f"- **SHAP sample size:** {len(sample_indices)} held-out test samples",
        "",
        "## Top 10 Global Features (Mean |SHAP|)",
        "",
        "| Rank | Feature | Mean |SHAP| | Plain-English Behaviour |",
        "|---:|---|---:|---|",
    ]
    for rank, (_, r) in enumerate(imp_df.head(10).iterrows(), start=1):
        md_lines.append(
            f"| {rank} | `{r['feature_name']}` | {r['mean_abs_shap']:.5f} | {r['plain_english']} |"
        )
    md_lines.extend(["", "## Per-Family Sample Explanations (Top 5 Behaviours)", ""])
    for ex in family_examples:
        md_lines.append(
            f"### {ex['true_family']} (`{ex['sample_id']}` -> `{ex['predicted_family']}`, "
            f"confidence={ex['confidence']:.2%})"
        )
        for item in ex["top_behaviors"]:
            md_lines.append(f"- {item['explanation']}")
        md_lines.append("")

    (reports_dir / "explainability_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    summary = {
        "model_name": model_name,
        "shap_samples": int(len(sample_indices)),
        "top_10_features": imp_df.head(10).to_dict(orient="records"),
        "family_examples": family_examples,
    }
    save_json(summary, reports_dir / "explainability_summary.json")
    LOGGER.info("Phase 5 explainability outputs saved to %s and %s", figures_dir, reports_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 5 explainability."""
    parser = argparse.ArgumentParser(description="Phase 5: Generate SHAP & plain-English explanations.")
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=config.TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--max-shap-samples", type=int, default=180)
    args = parser.parse_args(argv)

    with timer("Phase 5 explainability", LOGGER):
        bundle = load_feature_bundle(args.processed_dir)
        run_explainability(
            bundle=bundle,
            models_dir=args.models_dir,
            processed_dir=args.processed_dir,
            tables_dir=args.tables_dir,
            figures_dir=args.figures_dir,
            reports_dir=args.reports_dir,
            max_shap_samples=args.max_shap_samples,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
