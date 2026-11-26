"""Phase 3 sanity checks: model training, CV selection, and joblib persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import config
from src.features import FeatureBundle
from src.train import build_model_specs, encode_labels, train_all_models


def _make_toy_bundle(seed: int = 42) -> FeatureBundle:
    """Create a small separable sparse FeatureBundle for fast training tests."""
    rng = np.random.default_rng(seed)
    labels = list(config.FAMILIES)
    n_per_class_train = 8
    n_per_class_test = 3
    n_features = 24

    X_train_rows = []
    y_train = []
    X_test_rows = []
    y_test = []

    for cls_idx, fam in enumerate(labels):
        signal = np.zeros(n_features, dtype=np.float32)
        signal[(cls_idx * 4) : (cls_idx * 4 + 4)] = 3.0
        for _ in range(n_per_class_train):
            X_train_rows.append(np.maximum(0.0, signal + rng.normal(0, 0.35, n_features)))
            y_train.append(fam)
        for _ in range(n_per_class_test):
            X_test_rows.append(np.maximum(0.0, signal + rng.normal(0, 0.35, n_features)))
            y_test.append(fam)

    X_train = sp.csr_matrix(np.vstack(X_train_rows))
    X_test = sp.csr_matrix(np.vstack(X_test_rows))
    feature_names = [f"feat_{i}" for i in range(n_features)]
    meta_train = pd.DataFrame(
        {"sample_id": [f"tr_{i}" for i in range(len(y_train))], "family": y_train, "split": "train"}
    )
    meta_test = pd.DataFrame(
        {"sample_id": [f"te_{i}" for i in range(len(y_test))], "family": y_test, "split": "test"}
    )
    return FeatureBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        meta_train=meta_train,
        meta_test=meta_test,
        feature_names=feature_names,
        dense_feature_names=feature_names[:10],
        class_weights={fam: 1.0 for fam in labels},
        label_names=labels,
        config={"random_seed": seed},
    )


def test_encode_labels_order() -> None:
    labels = ["benign", "ransomware", "trojan"]
    encoded = encode_labels(np.array(["trojan", "benign", "ransomware"]), labels)
    assert encoded.tolist() == [2, 0, 1]


def test_build_model_specs_contains_all_four() -> None:
    specs = build_model_specs(num_classes=6, seed=42, fast=True)
    keys = [spec.key for spec in specs]
    assert keys == ["random_forest", "xgboost", "svm", "logistic_regression"]


def test_train_all_models_smoke(tmp_path: Path) -> None:
    bundle = _make_toy_bundle()
    models_dir = tmp_path / "models"
    tables_dir = tmp_path / "tables"

    summary = train_all_models(
        bundle=bundle,
        models_dir=models_dir,
        tables_dir=tables_dir,
        cv_folds=3,
        seed=42,
        fast=True,
    )

    for key in ("random_forest", "xgboost", "svm", "logistic_regression", "best_model"):
        assert (models_dir / f"{key}.joblib").exists()

    assert (models_dir / "training_summary.json").exists()
    assert (tables_dir / "phase3_cv_results.csv").exists()
    assert summary["best_cv_f1_macro_mean"] >= 0.85

    best = joblib.load(models_dir / "best_model.joblib")
    probs = best["estimator"].predict_proba(bundle.X_test)
    assert probs.shape == (bundle.X_test.shape[0], len(bundle.label_names))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
