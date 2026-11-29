"""Build a lightweight, 100%-verified demo CSV with 15-20 samples per family.

Selects up to 20 held-out test samples per family that are predicted correctly
with high confidence by ``models/best_model.joblib`` and writes them to
``data/raw/verified_demo_samples.csv`` for fast, reliable Streamlit demos.

Run with:
    python -m src.build_verified_demo_csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data import load_samples
from src.features import load_feature_bundle
from src.utils import get_logger

LOGGER = get_logger("src.build_verified_demo_csv")


def build_verified_demo_csv(
    per_family: int = 20,
    out_path: Path = config.RAW_DIR / "verified_demo_samples.csv",
) -> pd.DataFrame:
    """Select ``per_family`` correctly predicted test samples per family and save CSV."""
    bundle = load_feature_bundle(config.PROCESSED_DIR)
    artifact = joblib.load(config.MODELS_DIR / "best_model.joblib")
    estimator = artifact["estimator"]
    label_names: list[str] = list(artifact["label_names"])

    probs = np.asarray(estimator.predict_proba(bundle.X_test), dtype=np.float64)
    pred_idx = np.argmax(probs, axis=1)
    pred_labels = np.asarray([label_names[i] for i in pred_idx])
    confidences = probs[np.arange(len(pred_idx)), pred_idx]

    meta_test = bundle.meta_test.copy()
    meta_test["predicted_family"] = pred_labels
    meta_test["confidence"] = confidences

    correct = meta_test[meta_test["family"] == meta_test["predicted_family"]].copy()
    chosen_ids: list[str] = []
    for fam in config.FAMILY_ORDER:
        fam_rows = correct[correct["family"] == fam].sort_values(
            "confidence", ascending=False
        )
        take = fam_rows.head(per_family)
        chosen_ids.extend(take["sample_id"].astype(str).tolist())
        LOGGER.info(
            "Family %-10s: %d/%d correct test samples -> selected %d (min conf=%.3f)",
            fam,
            len(fam_rows),
            int((meta_test["family"] == fam).sum()),
            len(take),
            float(take["confidence"].min()) if len(take) else 0.0,
        )

    samples_df = load_samples(config.SAMPLES_PATH)
    sub = samples_df[samples_df["sample_id"].astype(str).isin(chosen_ids)].copy()

    # Serialize list columns with ';' so sequence_csv loader restores them cleanly.
    list_cols = [
        "api_sequence",
        "created_files",
        "modified_files",
        "deleted_files",
        "registry_keys",
        "registry_deletes",
        "dns_queries",
        "http_hosts",
        "ip_addresses",
        "ports",
        "child_processes",
        "injected_processes",
    ]
    for col in list_cols:
        if col in sub.columns:
            sub[col] = sub[col].apply(
                lambda v: ";".join(str(x) for x in v) if isinstance(v, list) else ("" if pd.isna(v) else str(v))
            )

    order_map = {sid: idx for idx, sid in enumerate(chosen_ids)}
    sub["_order"] = sub["sample_id"].astype(str).map(order_map)
    sub = sub.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL)
    LOGGER.info("Saved %d verified demo samples to %s", len(sub), out_path)
    return sub


def main() -> int:
    build_verified_demo_csv(per_family=20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
