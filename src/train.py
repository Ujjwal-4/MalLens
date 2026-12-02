"""Phase 3: Model training, 5-fold stratified CV, and light hyperparameter tuning.

Trains four classifiers on the leak-free Phase 2 feature bundle without touching
the held-out test split:
    1. Random Forest (baseline)
    2. XGBoost
    3. Support Vector Machine (SVM with probability calibration)
    4. Logistic Regression

Model selection uses 5-fold stratified cross-validation (macro-F1) on the
training split only. Fitted estimators and metadata are saved with ``joblib``
for Phase 4 evaluation, Phase 5 SHAP explainability, and the Phase 6 demo app.

Run with:
    python -m src.train
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src import config
from src.features import FeatureBundle, load_feature_bundle
from src.utils import ensure_dir, get_logger, save_json, set_global_seed, timer

LOGGER = get_logger("src.train")

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "logistic_regression": "Logistic Regression",
}


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for one model family and its hyperparameter search."""

    key: str
    display_name: str
    estimator: Any
    param_distributions: dict[str, list[Any]]
    search_type: str = "grid"
    n_iter: int = 6
    uses_sample_weight: bool = False


def encode_labels(y: np.ndarray, label_names: list[str]) -> np.ndarray:
    """Map string family names to contiguous integer indices ``0..K-1``."""
    mapping = {name: idx for idx, name in enumerate(label_names)}
    unknown = sorted({str(val) for val in y} - set(mapping))
    if unknown:
        raise ValueError(f"Unknown family labels encountered: {unknown}")
    return np.asarray([mapping[str(val)] for val in y], dtype=np.int64)


def build_model_specs(
    num_classes: int,
    seed: int = config.RANDOM_SEED,
    fast: bool = False,
) -> list[ModelSpec]:
    """Return the four Phase 3 model specifications and search spaces."""
    if fast:
        rf_params = {"n_estimators": [100], "max_depth": [20, None]}
        xgb_params = {"n_estimators": [120], "max_depth": [6], "learning_rate": [0.1]}
        svm_params = {"clf__estimator__C": [1.0], "clf__estimator__kernel": ["linear"]}
        lr_params = {"clf__C": [1.0]}
    else:
        rf_params = {
            "n_estimators": [150, 300],
            "max_depth": [None, 20, 35],
            "min_samples_split": [2, 5],
        }
        xgb_params = {
            "n_estimators": [150, 250],
            "max_depth": [4, 6],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
        }
        svm_params = {
            "clf__estimator__C": [0.5, 1.0, 5.0],
            "clf__estimator__kernel": ["linear", "rbf"],
            "clf__estimator__gamma": ["scale"],
        }
        lr_params = {
            "clf__C": [0.1, 1.0, 5.0, 10.0],
        }

    return [
        ModelSpec(
            key="random_forest",
            display_name=MODEL_DISPLAY_NAMES["random_forest"],
            estimator=RandomForestClassifier(
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            param_distributions=rf_params,
            search_type="random" if not fast else "grid",
            n_iter=6,
            uses_sample_weight=False,
        ),
        ModelSpec(
            key="xgboost",
            display_name=MODEL_DISPLAY_NAMES["xgboost"],
            estimator=XGBClassifier(
                objective="multi:softprob",
                num_class=num_classes,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
            ),
            param_distributions=xgb_params,
            search_type="random" if not fast else "grid",
            n_iter=6,
            uses_sample_weight=True,
        ),
        ModelSpec(
            key="svm",
            display_name=MODEL_DISPLAY_NAMES["svm"],
            estimator=Pipeline(
                steps=[
                    ("scaler", StandardScaler(with_mean=False)),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            SVC(class_weight="balanced", random_state=seed),
                            cv=3,
                            ensemble=False,
                        ),
                    ),
                ]
            ),
            param_distributions=svm_params,
            search_type="grid",
            uses_sample_weight=False,
        ),
        ModelSpec(
            key="logistic_regression",
            display_name=MODEL_DISPLAY_NAMES["logistic_regression"],
            estimator=Pipeline(
                steps=[
                    ("scaler", StandardScaler(with_mean=False)),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            param_distributions=lr_params,
            search_type="grid",
            uses_sample_weight=False,
        ),
    ]


def _make_cv_search(
    spec: ModelSpec,
    cv: StratifiedKFold,
    seed: int,
) -> GridSearchCV | RandomizedSearchCV:
    """Create a GridSearchCV or RandomizedSearchCV object for a model spec."""
    scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
    if spec.search_type == "random":
        total_combos = 1
        for values in spec.param_distributions.values():
            total_combos *= len(values)
        n_iter = min(spec.n_iter, total_combos)
        return RandomizedSearchCV(
            estimator=spec.estimator,
            param_distributions=spec.param_distributions,
            n_iter=n_iter,
            scoring=scoring,
            refit="f1_macro",
            cv=cv,
            n_jobs=-1,
            random_state=seed,
            return_train_score=False,
        )
    return GridSearchCV(
        estimator=spec.estimator,
        param_grid=spec.param_distributions,
        scoring=scoring,
        refit="f1_macro",
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )


def train_all_models(
    bundle: FeatureBundle,
    models_dir: Path = config.MODELS_DIR,
    tables_dir: Path = config.TABLES_DIR,
    cv_folds: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
    fast: bool = False,
) -> dict[str, Any]:
    """Train all four models with stratified CV and save the best with joblib."""
    set_global_seed(seed)
    models_dir = ensure_dir(Path(models_dir))
    tables_dir = ensure_dir(Path(tables_dir))

    label_names = list(bundle.label_names)
    y_train_idx = encode_labels(bundle.y_train, label_names)
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train_idx)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    specs = build_model_specs(num_classes=len(label_names), seed=seed, fast=fast)

    cv_rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for spec in specs:
        started = time.perf_counter()
        LOGGER.info("Training %s (%d-fold CV) ...", spec.display_name, cv_folds)
        search = _make_cv_search(spec, cv=cv, seed=seed)
        fit_kwargs: dict[str, Any] = {}
        if spec.uses_sample_weight:
            fit_kwargs["sample_weight"] = sample_weights

        search.fit(bundle.X_train, y_train_idx, **fit_kwargs)
        elapsed = time.perf_counter() - started

        best_idx = int(search.best_index_)
        cv_res = search.cv_results_
        f1_mean = float(cv_res["mean_test_f1_macro"][best_idx])
        f1_std = float(cv_res["std_test_f1_macro"][best_idx])
        acc_mean = float(cv_res["mean_test_accuracy"][best_idx])
        acc_std = float(cv_res["std_test_accuracy"][best_idx])

        artifact = {
            "model_key": spec.key,
            "model_name": spec.display_name,
            "estimator": search.best_estimator_,
            "label_names": label_names,
            "feature_names": list(bundle.feature_names),
            "best_params": dict(search.best_params_),
            "cv_f1_macro_mean": f1_mean,
            "cv_f1_macro_std": f1_std,
            "cv_accuracy_mean": acc_mean,
            "cv_accuracy_std": acc_std,
            "fit_time_sec": round(elapsed, 3),
            "cv_folds": cv_folds,
            "random_seed": seed,
        }
        artifacts[spec.key] = artifact

        model_path = models_dir / f"{spec.key}.joblib"
        joblib.dump(artifact, model_path)

        cv_rows.append(
            {
                "model_key": spec.key,
                "model_name": spec.display_name,
                "cv_f1_macro_mean": round(f1_mean, 4),
                "cv_f1_macro_std": round(f1_std, 4),
                "cv_accuracy_mean": round(acc_mean, 4),
                "cv_accuracy_std": round(acc_std, 4),
                "fit_time_sec": round(elapsed, 2),
                "best_params": str(dict(search.best_params_)),
                "artifact_path": str(model_path),
            }
        )
        LOGGER.info(
            "  %s | CV macro-F1=%.4f (+/- %.4f) | CV acc=%.4f | %.2fs | params=%s",
            spec.display_name,
            f1_mean,
            f1_std,
            acc_mean,
            elapsed,
            search.best_params_,
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
    best_key = str(cv_df.loc[0, "model_key"])
    best_artifact = artifacts[best_key]
    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_artifact, best_model_path)

    cv_csv_path = tables_dir / "phase3_cv_results.csv"
    cv_df.to_csv(cv_csv_path, index=False)

    summary = {
        "best_model_key": best_key,
        "best_model_name": best_artifact["model_name"],
        "best_model_path": str(best_model_path),
        "best_cv_f1_macro_mean": best_artifact["cv_f1_macro_mean"],
        "best_cv_accuracy_mean": best_artifact["cv_accuracy_mean"],
        "train_samples": int(bundle.X_train.shape[0]),
        "num_features": int(bundle.X_train.shape[1]),
        "label_names": label_names,
        "cv_folds": cv_folds,
        "random_seed": seed,
        "models": cv_rows,
    }
    save_json(summary, models_dir / "training_summary.json")
    LOGGER.info(
        "Best model by %d-fold CV macro-F1: %s (%.4f) -> saved to %s",
        cv_folds,
        best_artifact["model_name"],
        best_artifact["cv_f1_macro_mean"],
        best_model_path,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 3 training."""
    parser = argparse.ArgumentParser(description="Phase 3: Train and tune malware classifiers.")
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=config.TABLES_DIR)
    parser.add_argument("--cv-folds", type=int, default=config.CV_FOLDS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--fast", action="store_true", help="Use tiny grids for quick smoke runs.")
    args = parser.parse_args(argv)

    with timer("Phase 3 model training", LOGGER):
        bundle = load_feature_bundle(args.processed_dir)
        train_all_models(
            bundle=bundle,
            models_dir=args.models_dir,
            tables_dir=args.tables_dir,
            cv_folds=args.cv_folds,
            seed=args.seed,
            fast=args.fast,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
