"""Phase 2 sanity checks: deduplication, leak-free split, features and weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    FeatureExtractor,
    audit_and_clean_leakage,
    build_feature_artifacts,
    build_feature_dictionary,
    compute_balanced_class_weights,
    compute_dense_features,
    deduplicate_samples,
    dense_feature_names,
    load_feature_bundle,
    split_dataset,
)
from src.generate_synthetic import generate_dataset
from src.similarity import find_near_duplicate_pairs

SMALL_COUNTS = {
    "benign": 12,
    "ransomware": 10,
    "trojan": 10,
    "backdoor": 10,
    "worm": 10,
    "spyware": 10,
}


@pytest.fixture(scope="module")
def clean_frame() -> pd.DataFrame:
    return generate_dataset(n_per_family=SMALL_COUNTS, seed=17, include_duplicates=False)


@pytest.fixture(scope="module")
def frame_with_copies(clean_frame: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    """Add one exact and one near copy of the longest sequence."""
    base = clean_frame.loc[clean_frame["api_sequence"].apply(len).idxmax()].copy()
    base_id = str(base["sample_id"])
    exact = base.copy()
    exact["sample_id"] = f"{base_id}-exact-copy"

    near = base.copy()
    near["sample_id"] = f"{base_id}-near-copy"
    sequence = list(base["api_sequence"])
    replacement = "NtQuerySystemInformation"
    middle = len(sequence) // 2
    if sequence[middle] == replacement:
        replacement = "NtQueryInformationProcess"
    sequence[middle] = replacement
    near["api_sequence"] = sequence

    combined = pd.concat([clean_frame, pd.DataFrame([exact, near])], ignore_index=True)
    return combined, exact["sample_id"], near["sample_id"]


def test_stateless_hashing_detects_near_copy() -> None:
    base = [f"Api{i}" for i in range(100)]
    near = list(base)
    near[50] = "DifferentApi"
    unrelated = [f"Other{i}" for i in range(100)]
    pairs = find_near_duplicate_pairs([base, near, unrelated], threshold=0.80)
    assert any({left, right} == {0, 1} for left, right, _ in pairs)
    assert not any(2 in (left, right) for left, right, _ in pairs)


def test_deduplication_removes_exact_and_near_copies(
    frame_with_copies: tuple[pd.DataFrame, str, str],
) -> None:
    frame, exact_id, near_id = frame_with_copies
    dedup, report, removed = deduplicate_samples(frame, near_threshold=0.80)
    assert len(dedup) == len(frame) - 2
    assert exact_id not in set(dedup["sample_id"])
    assert near_id not in set(dedup["sample_id"])
    assert report["exact_removed"] == 1
    assert report["near_removed"] == 1
    assert report["total_removed"] == 2
    assert set(removed["reason"]) == {"exact_sequence_duplicate", "near_duplicate"}
    assert dedup["sample_id"].is_unique


def test_split_is_stratified_and_disjoint(clean_frame: pd.DataFrame) -> None:
    train, test, report = split_dataset(clean_frame, test_size=0.25, seed=3)
    assert set(train["sample_id"]).isdisjoint(set(test["sample_id"]))
    assert report["train_samples"] == len(train)
    assert report["test_samples"] == len(test)
    assert set(train["family"]) == set(clean_frame["family"])
    # Every family should be represented in both partitions.
    assert set(train["family"]) == set(test["family"])
    assert (train["split"] == "train").all()
    assert (test["split"] == "test").all()


def test_leakage_audit_drops_near_duplicate_test_row(clean_frame: pd.DataFrame) -> None:
    train, test, _ = split_dataset(clean_frame, test_size=0.25, seed=5)
    leaky = train.iloc[0].copy()
    leaky["sample_id"] = "leaky-test-row"
    leaky["split"] = "test"
    test_with_leak = pd.concat([test, pd.DataFrame([leaky])], ignore_index=True)

    cleaned, report = audit_and_clean_leakage(train, test_with_leak, threshold=0.80)
    assert "leaky-test-row" not in set(cleaned["sample_id"])
    assert "leaky-test-row" in report["excluded_test_samples"]
    assert report["pairs_at_dedup_threshold"] == 0


def test_dense_feature_semantics() -> None:
    row = pd.Series(
        {
            "api_sequence": [
                "CryptEncrypt",
                "CryptEncrypt",
                "connect",
                "CreateFileW",
                "RegSetValueExW",
                "DeleteFileW",
            ],
            "created_files": ["C:\\Users\\Public\\a.txt"],
            "modified_files": ["C:\\Users\\Public\\b.txt"],
            "deleted_files": ["C:\\Users\\Public\\a.txt"],
            "registry_keys": ["HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\x"],
            "registry_deletes": ["HKLM\\SYSTEM\\CurrentControlSet\\Services\\x"],
            "dns_queries": ["c2.example"],
            "http_hosts": ["http://c2.example/gate"],
            "ip_addresses": ["10.0.0.5", "8.8.8.8"],
            "ports": [443],
            "child_processes": [
                "vssadmin delete shadows /all",
                "cmd.exe /c whoami",
                "powershell -enc AAAA",
            ],
            "injected_processes": ["explorer.exe"],
        }
    )
    features = compute_dense_features(row, ["CryptEncrypt", "connect", "CreateFileW"])

    assert features["seq_length"] == 6
    assert features["api_freq__CryptEncrypt"] == pytest.approx(2 / 6)
    assert features["api_tag_count__crypto"] == 2
    assert features["api_tag_ratio__crypto"] == pytest.approx(2 / 6)
    assert features["api_cat_ratio__crypto"] == pytest.approx(2 / 6)
    assert features["file_delete_ratio"] == pytest.approx(0.5)
    assert features["file_has_deleted"] == 1
    assert features["reg_has_run_key"] == 1
    assert features["reg_has_service_key"] == 1
    assert features["net_private_ip_ratio"] == pytest.approx(0.5)
    assert features["net_port__443"] == 1
    assert features["net_port__4444"] == 0
    assert features["proc_cmd__vssadmin"] == 1
    assert features["proc_cmd__cmd"] == 1
    assert features["proc_cmd__powershell"] == 1
    assert features["proc_cmd__encoded"] == 1
    assert features["proc_has_injection"] == 1
    assert features["proc_suspicious_command_count"] >= 4
    assert set(features) == set(dense_feature_names(["CryptEncrypt", "connect", "CreateFileW"]))


def test_feature_extractor_fits_on_train_only(clean_frame: pd.DataFrame) -> None:
    train, test, _ = split_dataset(clean_frame, test_size=0.25, seed=9)
    extractor = FeatureExtractor.fit(
        train,
        max_top_apis=40,
        use_ngrams=True,
        max_bigrams=60,
        max_trigrams=80,
        min_df=1,
    )

    # An API that appears only in the test partition must not enter the fitted vocab.
    test_with_new_api = test.copy()
    first_index = test_with_new_api.index[0]
    new_sequence = ["TotallyNewApi"] + list(
        test_with_new_api.at[first_index, "api_sequence"]
    )
    test_with_new_api.at[first_index, "api_sequence"] = new_sequence
    assert "TotallyNewApi" not in extractor.top_apis
    assert not any(
        "TotallyNewApi" in ngram
        for vectorizer in (extractor.bigram_vectorizer, extractor.trigram_vectorizer)
        if vectorizer is not None
        for ngram in vectorizer.vocabulary_
    )

    X_train, dense_train = extractor.transform_with_dense(train)
    X_test, dense_test = extractor.transform_with_dense(test_with_new_api)
    assert X_train.shape[0] == len(train)
    assert X_test.shape[0] == len(test_with_new_api)
    assert X_train.shape[1] == X_test.shape[1] == len(extractor.feature_names)
    assert len(extractor.dense_names) == dense_train.shape[1]
    assert len(extractor.dense_names) == dense_test.shape[1]
    assert np.isfinite(dense_train.to_numpy()).all()
    assert np.isfinite(dense_test.to_numpy()).all()
    assert len(extractor.feature_names) == len(set(extractor.feature_names))


def test_feature_dictionary_covers_every_feature(clean_frame: pd.DataFrame) -> None:
    train, _, _ = split_dataset(clean_frame, test_size=0.25, seed=11)
    extractor = FeatureExtractor.fit(train, max_top_apis=20, use_ngrams=False)
    dictionary = build_feature_dictionary(extractor.feature_names)
    assert len(dictionary) == len(extractor.feature_names)
    assert dictionary["feature_name"].tolist() == extractor.feature_names
    assert dictionary["description"].notna().all()
    assert dictionary["source_log_type"].notna().all()
    assert not any(
        metadata in name
        for name in extractor.feature_names
        for metadata in ("sandbox_score", "sample_size_bytes", "sandbox_duration_sec")
    )
    assert set(dictionary["feature_group"]).issubset(
        {
            "sequence",
            "api_frequency",
            "api_semantics",
            "file",
            "registry",
            "network",
            "process",
            "ngram_bigram",
            "ngram_trigram",
        }
    )


def test_class_weights_are_computed_from_train_only() -> None:
    train = pd.DataFrame(
        {
            "family": ["benign"] * 6
            + ["ransomware"] * 3
            + ["trojan"] * 2
        }
    )
    weights = compute_balanced_class_weights(train)
    assert set(weights) == {"benign", "ransomware", "trojan"}
    assert weights["trojan"] > weights["ransomware"] > weights["benign"]
    assert weights["benign"] == pytest.approx(11 / (3 * 6))


def test_end_to_end_feature_artefacts(
    frame_with_copies: tuple[pd.DataFrame, str, str],
    tmp_path: Path,
) -> None:
    frame, _, _ = frame_with_copies
    processed = tmp_path / "processed"
    models = tmp_path / "models"
    tables = tmp_path / "tables"
    figures = tmp_path / "figures"

    result = build_feature_artifacts(
        frame,
        processed_dir=processed,
        models_dir=models,
        tables_dir=tables,
        figures_dir=figures,
        seed=42,
        test_size=0.25,
        near_threshold=0.80,
        max_top_apis=30,
        max_bigrams=40,
        max_trigrams=50,
        min_df=1,
        use_ngrams=True,
        save=True,
    )

    assert result.X_train.shape[0] + result.X_test.shape[0] == len(frame) - 2
    assert result.X_train.shape[1] == result.X_test.shape[1] == len(result.feature_names)
    assert result.leakage_report["pairs_at_dedup_threshold"] == 0
    assert result.leakage_report["cross_split_sample_id_overlap"] == 0
    assert result.leakage_report["cross_split_exact_sequence_overlap"] == 0
    assert set(result.class_weights) == set(SMALL_COUNTS)

    expected_files = [
        processed / "features_all.npz",
        processed / "features_meta.csv",
        processed / "features_dense.csv",
        processed / "feature_names.json",
        processed / "feature_dictionary.csv",
        processed / "class_weights.json",
        processed / "feature_config.json",
        processed / "leakage_report.json",
        processed / "train_test_split.csv",
        processed / "removed_duplicates.csv",
        models / "feature_artifacts" / "feature_extractor.joblib",
        figures / "02_class_balance_train_test.png",
        figures / "02_feature_groups.png",
    ]
    for path in expected_files:
        assert path.exists(), f"missing artefact: {path}"

    bundle = load_feature_bundle(processed)
    assert bundle.X_train.shape == result.X_train.shape
    assert bundle.X_test.shape == result.X_test.shape
    assert bundle.n_features == len(result.feature_names)
    assert len(bundle.dense_feature_names) == result.config["n_dense"]
    assert set(bundle.label_names) == set(SMALL_COUNTS)
    assert bundle.class_weights == pytest.approx(result.class_weights)
    assert set(bundle.meta_train["split"]) == {"train"}
    assert set(bundle.meta_test["split"]) == {"test"}
    assert set(bundle.y_train).issubset(set(SMALL_COUNTS))

    dictionary = pd.read_csv(processed / "feature_dictionary.csv")
    assert len(dictionary) == bundle.n_features
    assert dictionary["description"].notna().all()
    dense = pd.read_csv(processed / "features_dense.csv")
    assert len(dense) == bundle.X_train.shape[0] + bundle.X_test.shape[0]
    assert {"sample_id", "family", "split"}.issubset(dense.columns)

    saved_config = json.loads((processed / "feature_config.json").read_text(encoding="utf-8"))
    assert saved_config["phase"] == 2
    assert saved_config["n_features"] == bundle.n_features
    assert saved_config["imbalance_strategy"] == "class_weight"
    assert saved_config["seed"] == 42

    # The saved extractor must be usable for a single future report.
    import joblib

    extractor = joblib.load(models / "feature_artifacts" / "feature_extractor.joblib")
    single = frame.iloc[[0]].copy()
    single_matrix = extractor.transform(single)
    assert single_matrix.shape == (1, bundle.n_features)
    assert np.isfinite(single_matrix.data).all()
