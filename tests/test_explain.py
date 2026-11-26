"""Phase 5 sanity checks: SHAP explainability and plain-English behaviour mapping."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.explain import (
    describe_feature_phrase,
    explain_prediction_plain_english,
    explain_single_sample,
    run_explainability,
)
from src.train import train_all_models
from tests.test_train import _make_toy_bundle


def test_describe_feature_phrase_mappings() -> None:
    assert "CryptEncrypt" in describe_feature_phrase("api_freq__CryptEncrypt")
    assert "->" in describe_feature_phrase("bigram__NtCreateFile WriteFile")
    assert "created files" in describe_feature_phrase("ioc_file_created")


def test_explain_prediction_plain_english_top5() -> None:
    names = ["sem_crypto_count", "ioc_file_deleted", "ioc_net_dns_count", "seq_length", "api_freq__WriteFile", "ioc_proc_children"]
    shap_row = np.array([0.45, 0.30, 0.02, 0.15, 0.25, 0.10])
    x_row = np.array([18.0, 9.0, 1.0, 120.0, 0.22, 2.0])

    out = explain_prediction_plain_english(shap_row, x_row, names, predicted_family="ransomware", top_k=5)
    assert len(out) == 5
    assert out[0]["feature"] == "sem_crypto_count"
    assert "ransomware" in out[0]["explanation"]


def test_run_explainability_smoke(tmp_path: Path) -> None:
    bundle = _make_toy_bundle()
    models_dir = tmp_path / "models"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    reports_dir = tmp_path / "reports"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_all_models(
        bundle=bundle,
        models_dir=models_dir,
        tables_dir=tables_dir,
        cv_folds=3,
        seed=42,
        fast=True,
    )

    artifact = joblib.load(models_dir / "best_model.joblib")
    single = explain_single_sample(artifact, bundle.X_test[0], top_k=5)
    assert single["predicted_family"] in bundle.label_names
    assert len(single["top_behaviors"]) == 5

    summary = run_explainability(
        bundle=bundle,
        models_dir=models_dir,
        processed_dir=processed_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
        max_shap_samples=12,
    )
    assert summary["shap_samples"] == 12
    assert (tables_dir / "phase5_feature_importance.csv").exists()
    assert (reports_dir / "explainability_summary.md").exists()
    assert (reports_dir / "explainability_summary.json").exists()
    assert (figures_dir / "05_shap_summary_bar.png").exists()
    assert (figures_dir / "05_shap_sample_waterfall.png").exists()
