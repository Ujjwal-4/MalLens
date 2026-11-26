"""Phase 4 sanity checks: held-out evaluation, tables, plots, and error analysis."""

from __future__ import annotations

from pathlib import Path

from src.evaluate import evaluate_all_models
from src.train import train_all_models
from tests.test_train import _make_toy_bundle


def test_evaluate_all_models_smoke(tmp_path: Path) -> None:
    bundle = _make_toy_bundle()
    models_dir = tmp_path / "models"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    reports_dir = tmp_path / "reports"

    train_all_models(
        bundle=bundle,
        models_dir=models_dir,
        tables_dir=tables_dir,
        cv_folds=3,
        seed=42,
        fast=True,
    )

    summary = evaluate_all_models(
        bundle=bundle,
        models_dir=models_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
    )

    assert summary["test_samples"] == bundle.X_test.shape[0]
    assert (tables_dir / "phase4_model_comparison.csv").exists()
    assert (tables_dir / "phase4_model_comparison.md").exists()
    assert (tables_dir / "phase4_per_family_metrics.csv").exists()
    assert (tables_dir / "phase4_error_analysis.csv").exists()
    assert (reports_dir / "evaluation_summary.md").exists()
    assert (reports_dir / "evaluation_summary.json").exists()

    for fig_name in (
        "04_model_comparison.png",
        "04_confusion_matrix.png",
        "04_per_family_f1.png",
        "04_roc_curves.png",
        "04_pr_curves.png",
    ):
        fig_path = figures_dir / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 0
