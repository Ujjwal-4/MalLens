"""Phase 2 - leakage-safe preprocessing and feature engineering.

Pipeline
--------
1. Remove exact duplicates and near duplicates (stateless 5-gram cosine).
2. Split train/test with stratification **before** fitting any feature transformer.
3. Audit and remove any remaining cross-split near duplicates.
4. Fit API vocabulary and TF-IDF n-grams on the training split only.
5. Build frequency, n-gram, file, registry, network, process and semantic features.
6. Compute balanced class weights from the training split only.
7. Persist the sparse feature matrix, dense table, feature dictionary, split
   assignments, class weights and fitted feature extractor.

Run with::

    python -m src.features
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from . import config
from .api_semantics import CATEGORY_ORDER, TAG_PHRASES, category_for, tags_for
from .data import load_csv, load_samples, validate_samples
from .similarity import find_near_duplicate_pairs, sequence_matrix, union_find_components
from .utils import ensure_dir, get_logger, save_json, set_global_seed, timer

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------
SEMANTIC_TAGS: tuple[str, ...] = (
    "file_create",
    "file_write",
    "file_delete",
    "registry_set",
    "registry_delete",
    "dns",
    "connect",
    "http",
    "process_create",
    "injection",
    "crypto",
    "keylog",
    "screenshot",
    "clipboard",
    "discovery",
    "lateral",
    "persistence",
)

COMMAND_FLAGS: dict[str, tuple[str, ...]] = {
    "vssadmin": ("vssadmin",),
    "bcdedit": ("bcdedit",),
    "wbadmin": ("wbadmin",),
    "wevtutil": ("wevtutil",),
    "powershell": ("powershell",),
    "cmd": ("cmd.exe", "cmd /c", "cmd /k"),
    "rundll32": ("rundll32",),
    "regsvr32": ("regsvr32",),
    "net_use": ("net use", "net.exe use"),
    "wmic": ("wmic",),
    "schtasks": ("schtasks",),
    "encoded": ("-enc", "-encodedcommand", "frombase64string"),
}

COMMAND_FLAG_DESCRIPTIONS: dict[str, str] = {
    "vssadmin": "vssadmin was invoked (shadow-copy deletion signal).",
    "bcdedit": "bcdedit was invoked (boot/recovery tampering signal).",
    "wbadmin": "wbadmin was invoked (backup deletion signal).",
    "wevtutil": "wevtutil was invoked (event-log clearing signal).",
    "powershell": "PowerShell was invoked.",
    "cmd": "cmd.exe was invoked.",
    "rundll32": "rundll32 was invoked.",
    "regsvr32": "regsvr32 was invoked.",
    "net_use": "a network share was mounted with net use.",
    "wmic": "wmic was invoked.",
    "schtasks": "schtasks was invoked (scheduled-task persistence signal).",
    "encoded": "an encoded PowerShell/base64 command line was used.",
}

COMMON_PORTS: tuple[int, ...] = (
    21,
    22,
    53,
    80,
    139,
    443,
    445,
    1337,
    3306,
    3389,
    4444,
    8080,
    8443,
    9001,
)

_RFC1918_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "seq_length": "Number of API calls in the recorded sequence.",
    "seq_unique_apis": "Number of distinct API names in the sequence.",
    "seq_api_diversity": "Distinct APIs divided by sequence length.",
    "seq_repeat_ratio": "Proportion of repeated API calls (1 - diversity).",
    "seq_entropy": "Shannon entropy (bits) of the API frequency distribution.",
    "api_top_coverage": "Share of calls covered by the top-N training API vocabulary.",
    "api_oov_ratio": "Share of calls outside the top-N training API vocabulary.",
    "file_created_count": "Unique file paths recorded as created.",
    "file_modified_count": "Unique file paths recorded as modified or written.",
    "file_deleted_count": "Unique file paths recorded as deleted.",
    "file_total_unique": "Unique paths across created, modified and deleted files.",
    "file_delete_ratio": "Deletes divided by created+modified files (destruction signal).",
    "file_has_deleted": "1 if at least one file deletion was recorded.",
    "reg_key_count": "Unique registry keys written or created.",
    "reg_delete_count": "Unique registry keys or values deleted.",
    "reg_total_unique": "Unique registry paths across writes and deletes.",
    "reg_delete_ratio": "Registry deletes divided by registry writes.",
    "reg_has_run_key": "1 if a Run/RunOnce persistence key was observed.",
    "reg_has_service_key": "1 if a Windows Services registry key was observed.",
    "net_dns_count": "Number of DNS queries recorded.",
    "net_dns_unique": "Number of unique DNS query names.",
    "net_http_count": "Number of HTTP hosts/URLs recorded.",
    "net_http_unique": "Number of unique HTTP hosts/URLs.",
    "net_ip_count": "Number of remote IP addresses recorded.",
    "net_ip_unique": "Number of unique remote IP addresses.",
    "net_port_count": "Number of remote ports recorded.",
    "net_port_unique": "Number of unique remote ports.",
    "net_has_network": "1 if any DNS, HTTP, IP or port activity was recorded.",
    "net_has_dns": "1 if at least one DNS query was recorded.",
    "net_has_http": "1 if at least one HTTP host/URL was recorded.",
    "net_private_ip_ratio": "Share of remote IPs in RFC 1918 / IPv6 ULA private ranges.",
    "proc_child_count": "Number of child-process commands recorded.",
    "proc_child_unique": "Number of unique child-process commands.",
    "proc_injection_count": "Number of injection-indicator API calls.",
    "proc_injected_targets_unique": "Number of unique injection target processes.",
    "proc_has_injection": "1 if any process-injection indicator was observed.",
    "proc_suspicious_command_count": "Number of suspicious command-line flags triggered.",
}

GROUP_SOURCES: dict[str, str] = {
    "sequence": "API call sequence",
    "api_frequency": "API call sequence",
    "api_semantics": "API call sequence + static API semantics",
    "file": "Cuckoo behavior.summary.files / file API calls",
    "registry": "Cuckoo behavior.summary.keys / registry API calls",
    "network": "Cuckoo network.dns / network.http / network.tcp/udp",
    "process": "Cuckoo behavior.summary.executed_commands / process API calls",
    "ngram_bigram": "API call sequence (bigrams, TF-IDF fitted on train)",
    "ngram_trigram": "API call sequence (trigrams, TF-IDF fitted on train)",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _as_list(value: Any) -> list[Any]:
    if value is None or value is pd.NA:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [item for item in value if item is not None]
    return [value]


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _unique_count(values: Sequence[Any]) -> int:
    return len({str(value) for value in values})


def _sequence_length(sequence: Sequence[str]) -> int:
    return len(sequence)


def dense_feature_names(top_apis: Sequence[str]) -> list[str]:
    """Return dense feature names in deterministic column order."""
    names = [
        "seq_length",
        "seq_unique_apis",
        "seq_api_diversity",
        "seq_repeat_ratio",
        "seq_entropy",
        "api_top_coverage",
        "api_oov_ratio",
    ]
    names.extend(f"api_freq__{api}" for api in top_apis)
    for tag in SEMANTIC_TAGS:
        names.extend((f"api_tag_count__{tag}", f"api_tag_ratio__{tag}"))
    for category in CATEGORY_ORDER:
        names.append(f"api_cat_ratio__{category}")
    names.extend(
        [
            "file_created_count",
            "file_modified_count",
            "file_deleted_count",
            "file_total_unique",
            "file_delete_ratio",
            "file_has_deleted",
            "reg_key_count",
            "reg_delete_count",
            "reg_total_unique",
            "reg_delete_ratio",
            "reg_has_run_key",
            "reg_has_service_key",
            "net_dns_count",
            "net_dns_unique",
            "net_http_count",
            "net_http_unique",
            "net_ip_count",
            "net_ip_unique",
            "net_port_count",
            "net_port_unique",
            "net_has_network",
            "net_has_dns",
            "net_has_http",
            "net_private_ip_ratio",
            *[f"net_port__{port}" for port in COMMON_PORTS],
            "proc_child_count",
            "proc_child_unique",
            "proc_injection_count",
            "proc_injected_targets_unique",
            "proc_has_injection",
            *[f"proc_cmd__{flag}" for flag in COMMAND_FLAGS],
            "proc_suspicious_command_count",
        ]
    )
    return names


def compute_dense_features(row: pd.Series | Mapping[str, Any], top_apis: Sequence[str]) -> dict[str, float]:
    """Compute interpretable sequence, file, registry, network and process features."""
    sequence = [str(api) for api in _as_list(row.get("api_sequence", []))]
    length = len(sequence)
    api_counts = Counter(sequence)
    unique_apis = len(api_counts)
    diversity = _safe_ratio(unique_apis, length)
    entropy = 0.0
    if length:
        entropy = -sum(
            (count / length) * math.log2(count / length) for count in api_counts.values()
        )
    top_coverage = _safe_ratio(sum(api_counts.get(api, 0) for api in top_apis), length)

    created = [str(value) for value in _as_list(row.get("created_files", []))]
    modified = [str(value) for value in _as_list(row.get("modified_files", []))]
    deleted = [str(value) for value in _as_list(row.get("deleted_files", []))]
    registry = [str(value) for value in _as_list(row.get("registry_keys", []))]
    registry_deleted = [str(value) for value in _as_list(row.get("registry_deletes", []))]
    dns = [str(value) for value in _as_list(row.get("dns_queries", []))]
    http = [str(value) for value in _as_list(row.get("http_hosts", []))]
    ips = [str(value) for value in _as_list(row.get("ip_addresses", []))]
    ports = []
    for value in _as_list(row.get("ports", [])):
        try:
            port = int(value)
        except (TypeError, ValueError):
            continue
        if 0 < port <= 65535:
            ports.append(port)
    children = [str(value) for value in _as_list(row.get("child_processes", []))]
    injected = [str(value) for value in _as_list(row.get("injected_processes", []))]

    private_ips = 0
    for ip in ips:
        try:
            address = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if any(
            address.version == network.version and address in network
            for network in _RFC1918_NETWORKS
        ):
            private_ips += 1

    registry_text = " ".join(registry + registry_deleted).lower()
    command_text = " ".join(children).lower()
    command_flags = {
        flag: float(any(pattern in command_text for pattern in patterns))
        for flag, patterns in COMMAND_FLAGS.items()
    }

    tag_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    for api in sequence:
        tag_counts.update(tags_for(api))
        category_counts[category_for(api)] += 1

    features: dict[str, float] = {
        "seq_length": float(length),
        "seq_unique_apis": float(unique_apis),
        "seq_api_diversity": float(diversity),
        "seq_repeat_ratio": float(1.0 - diversity),
        "seq_entropy": float(entropy),
        "api_top_coverage": float(top_coverage),
        "api_oov_ratio": float(1.0 - top_coverage),
    }
    for api in top_apis:
        features[f"api_freq__{api}"] = float(_safe_ratio(api_counts.get(api, 0), length))
    for tag in SEMANTIC_TAGS:
        count = float(tag_counts.get(tag, 0))
        features[f"api_tag_count__{tag}"] = count
        features[f"api_tag_ratio__{tag}"] = float(_safe_ratio(count, length))
    for category in CATEGORY_ORDER:
        features[f"api_cat_ratio__{category}"] = float(
            _safe_ratio(category_counts.get(category, 0), length)
        )

    features.update(
        {
            "file_created_count": float(len(created)),
            "file_modified_count": float(len(modified)),
            "file_deleted_count": float(len(deleted)),
            "file_total_unique": float(_unique_count(created + modified + deleted)),
            "file_delete_ratio": float(
                _safe_ratio(len(deleted), max(len(created) + len(modified), 1))
            ),
            "file_has_deleted": float(bool(deleted)),
            "reg_key_count": float(len(registry)),
            "reg_delete_count": float(len(registry_deleted)),
            "reg_total_unique": float(_unique_count(registry + registry_deleted)),
            "reg_delete_ratio": float(_safe_ratio(len(registry_deleted), max(len(registry), 1))),
            "reg_has_run_key": float(
                "\\run\\" in registry_text or "\\runonce\\" in registry_text
            ),
            "reg_has_service_key": float("\\services\\" in registry_text),
            "net_dns_count": float(len(dns)),
            "net_dns_unique": float(_unique_count(dns)),
            "net_http_count": float(len(http)),
            "net_http_unique": float(_unique_count(http)),
            "net_ip_count": float(len(ips)),
            "net_ip_unique": float(_unique_count(ips)),
            "net_port_count": float(len(ports)),
            "net_port_unique": float(len(set(ports))),
            "net_has_network": float(bool(dns or http or ips or ports)),
            "net_has_dns": float(bool(dns)),
            "net_has_http": float(bool(http)),
            "net_private_ip_ratio": float(_safe_ratio(private_ips, max(len(ips), 1))),
            "proc_child_count": float(len(children)),
            "proc_child_unique": float(_unique_count(children)),
            "proc_injection_count": float(tag_counts.get("injection", 0)),
            "proc_injected_targets_unique": float(_unique_count(injected)),
            "proc_has_injection": float(bool(injected) or tag_counts.get("injection", 0) > 0),
            "proc_suspicious_command_count": float(sum(command_flags.values())),
        }
    )
    for port in COMMON_PORTS:
        features[f"net_port__{port}"] = float(port in ports)
    for flag, value in command_flags.items():
        features[f"proc_cmd__{flag}"] = value
    return features


# ---------------------------------------------------------------------------
# Deduplication and splitting
# ---------------------------------------------------------------------------
def deduplicate_samples(
    frame: pd.DataFrame,
    *,
    near_threshold: float = config.NEAR_DUP_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Drop exact and near-duplicate sequences before the train/test split.

    Near duplicates use a stateless 5-gram hashing cosine (no fitted model).
    The representative is the lexicographically smallest ``sample_id`` in each
    duplicate group, which keeps the original synthetic sample rather than its
    ``-dup`` / ``-near`` copy.
    """
    if frame.empty:
        raise ValueError("Cannot deduplicate an empty dataset.")
    working = frame.sort_values("sample_id", kind="stable").reset_index(drop=True)
    sequences = [list(sequence) for sequence in working["api_sequence"]]
    exact_keys = ["|".join(sequence) for sequence in sequences]

    first_by_key: dict[str, int] = {}
    exact_removed_rows: list[dict[str, Any]] = []
    keep_exact = np.ones(len(working), dtype=bool)
    for index, key in enumerate(exact_keys):
        if key in first_by_key:
            keep_exact[index] = False
            representative = working.iloc[first_by_key[key]]
            row = working.iloc[index]
            exact_removed_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "family": row["family"],
                    "reason": "exact_sequence_duplicate",
                    "representative_sample_id": representative["sample_id"],
                    "similarity": 1.0,
                }
            )
        else:
            first_by_key[key] = index

    unique = working.loc[keep_exact].reset_index(drop=True)
    unique_sequences = [list(sequence) for sequence in unique["api_sequence"]]
    pairs = find_near_duplicate_pairs(unique_sequences, threshold=near_threshold)
    components = union_find_components(len(unique), pairs)
    pair_similarity = {
        (min(left, right), max(left, right)): similarity
        for left, right, similarity in pairs
    }

    keep_near = np.ones(len(unique), dtype=bool)
    near_removed_rows: list[dict[str, Any]] = []
    near_components = 0
    for members in components.values():
        if len(members) < 2:
            continue
        near_components += 1
        representative_index = min(
            members, key=lambda index: str(unique.iloc[index]["sample_id"])
        )
        representative = unique.iloc[representative_index]
        for index in members:
            if index == representative_index:
                continue
            keep_near[index] = False
            row = unique.iloc[index]
            similarity = pair_similarity.get(
                (min(index, representative_index), max(index, representative_index)),
                0.0,
            )
            near_removed_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "family": row["family"],
                    "reason": "near_duplicate",
                    "representative_sample_id": representative["sample_id"],
                    "similarity": float(similarity),
                }
            )

    exact_duplicate_groups = sum(1 for count in Counter(exact_keys).values() if count > 1)
    cross_family_pairs = sum(
        1
        for left, right, _ in pairs
        if str(unique.iloc[left]["family"]) != str(unique.iloc[right]["family"])
    )
    label_conflicts = sum(
        1
        for index, key in enumerate(exact_keys)
        if index != first_by_key[key]
        and str(working.iloc[index]["family"])
        != str(working.iloc[first_by_key[key]]["family"])
    )

    dedup = unique.loc[keep_near].reset_index(drop=True)
    removed = pd.DataFrame(exact_removed_rows + near_removed_rows)
    if removed.empty:
        removed = pd.DataFrame(
            columns=[
                "sample_id",
                "family",
                "reason",
                "representative_sample_id",
                "similarity",
            ]
        )

    report = {
        "method": "exact normalized sequence + stateless 5-gram hashing cosine",
        "near_duplicate_threshold": float(near_threshold),
        "input_samples": int(len(frame)),
        "after_exact_dedup": int(len(unique)),
        "output_samples": int(len(dedup)),
        "exact_removed": int((~keep_exact).sum()),
        "exact_duplicate_groups": int(exact_duplicate_groups),
        "near_removed": int((~keep_near).sum()),
        "total_removed": int(len(frame) - len(dedup)),
        "near_duplicate_pairs": int(len(pairs)),
        "near_duplicate_components": int(near_components),
        "cross_family_near_pairs": int(cross_family_pairs),
        "label_conflicts_exact": int(label_conflicts),
    }
    logger.info(
        "Deduplication: %d -> %d (exact %d, near %d, threshold %.2f)",
        report["input_samples"],
        report["output_samples"],
        report["exact_removed"],
        report["near_removed"],
        near_threshold,
    )
    if cross_family_pairs:
        logger.warning("%d near-duplicate pairs cross family boundaries", cross_family_pairs)
    return dedup, report, removed


def split_dataset(
    frame: pd.DataFrame,
    *,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a stratified train/test split before fitting any feature transformer."""
    counts = frame["family"].value_counts()
    too_small = counts[counts < 2]
    if not too_small.empty:
        raise ValueError(
            "Each family needs at least 2 samples for a stratified split: "
            + ", ".join(f"{family}={count}" for family, count in too_small.items())
        )
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame["family"],
    )
    train = train.sort_values("sample_id", kind="stable").reset_index(drop=True)
    test = test.sort_values("sample_id", kind="stable").reset_index(drop=True)
    train["split"] = "train"
    test["split"] = "test"
    if set(train["sample_id"]) & set(test["sample_id"]):
        raise RuntimeError("Train/test sample_id overlap detected")
    report = {
        "test_size": float(test_size),
        "seed": int(seed),
        "train_samples": int(len(train)),
        "test_samples": int(len(test)),
        "train_family_counts": {
            str(k): int(v) for k, v in train["family"].value_counts().items()
        },
        "test_family_counts": {
            str(k): int(v) for k, v in test["family"].value_counts().items()
        },
    }
    logger.info(
        "Stratified split: %d train / %d test (seed=%d)",
        len(train),
        len(test),
        seed,
    )
    return train, test, report


def audit_and_clean_leakage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    threshold: float = config.NEAR_DUP_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit cross-split similarity and drop any leaky test rows.

    The audit uses the stateless hashing representation, not a fitted feature
    transformer. Deduplication should make the exclusion list empty.
    """
    train_matrix = sequence_matrix(train["api_sequence"].tolist())
    test_matrix = sequence_matrix(test["api_sequence"].tolist())
    similarities = linear_kernel(train_matrix, test_matrix)
    leaky_columns = (
        np.unique(np.where(similarities >= threshold)[1])
        if similarities.size
        else np.array([], dtype=int)
    )
    excluded = test.iloc[leaky_columns].copy()
    if len(excluded):
        logger.warning(
            "Dropping %d test rows with cross-split similarity >= %.2f",
            len(excluded),
            threshold,
        )
        test = test.drop(test.index[leaky_columns]).reset_index(drop=True)
        test_matrix = sequence_matrix(test["api_sequence"].tolist())
        similarities = linear_kernel(train_matrix, test_matrix)

    exact_train = {"|".join(sequence) for sequence in train["api_sequence"]}
    exact_test = {"|".join(sequence) for sequence in test["api_sequence"]}
    max_similarity = float(similarities.max()) if similarities.size else 0.0
    report = {
        "method": "stateless 5-gram HashingVectorizer cosine",
        "threshold": float(threshold),
        "train_samples": int(len(train)),
        "test_samples_before": int(len(test) + len(excluded)),
        "test_samples_after": int(len(test)),
        "excluded_test_samples": [str(value) for value in excluded["sample_id"].tolist()],
        "cross_split_sample_id_overlap": int(
            len(set(train["sample_id"]) & set(test["sample_id"]))
        ),
        "cross_split_exact_sequence_overlap": int(len(exact_train & exact_test)),
        "max_cross_split_similarity": max_similarity,
        "pairs_at_dedup_threshold": int((similarities >= threshold).sum()),
        "pairs_at_audit_threshold_0_70": int((similarities >= 0.70).sum()),
    }
    if report["pairs_at_dedup_threshold"]:
        raise RuntimeError("Leakage audit failed: cross-split pairs remain above threshold.")
    missing_test_families = sorted(set(train["family"]) - set(test["family"]))
    if missing_test_families:
        raise RuntimeError(
            "Leakage cleanup removed all test samples for: "
            + ", ".join(missing_test_families)
        )
    logger.info(
        "Leakage audit: max cross-split cosine %.3f, %d pairs >= %.2f",
        max_similarity,
        report["pairs_at_dedup_threshold"],
        threshold,
    )
    return test, report


# ---------------------------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------------------------
@dataclass
class FeatureExtractor:
    """Train-fitted feature vocabulary and TF-IDF n-gram models."""

    top_apis: list[str]
    use_ngrams: bool
    bigram_vectorizer: TfidfVectorizer | None
    trigram_vectorizer: TfidfVectorizer | None
    max_top_apis: int
    max_bigrams: int
    max_trigrams: int
    min_df: int
    seed: int
    dense_names: list[str] = field(init=False)
    bigram_names: list[str] = field(init=False)
    trigram_names: list[str] = field(init=False)
    feature_names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.dense_names = dense_feature_names(self.top_apis)
        self.bigram_names = (
            [
                f"tfidf_bigram__{name.replace(' ', '|')}"
                for name in self.bigram_vectorizer.get_feature_names_out()
            ]
            if self.bigram_vectorizer is not None
            else []
        )
        self.trigram_names = (
            [
                f"tfidf_trigram__{name.replace(' ', '|')}"
                for name in self.trigram_vectorizer.get_feature_names_out()
            ]
            if self.trigram_vectorizer is not None
            else []
        )
        self.feature_names = self.dense_names + self.bigram_names + self.trigram_names

    @classmethod
    def fit(
        cls,
        train_frame: pd.DataFrame,
        *,
        max_top_apis: int = config.MAX_TOP_APIS,
        use_ngrams: bool = True,
        max_bigrams: int = config.MAX_BIGRAMS,
        max_trigrams: int = config.MAX_TRIGRAMS,
        min_df: int = config.NGRAM_MIN_DF,
        seed: int = config.RANDOM_SEED,
    ) -> "FeatureExtractor":
        """Fit API vocabulary and TF-IDF n-grams on the training split only."""
        counter: Counter[str] = Counter()
        for sequence in train_frame["api_sequence"]:
            counter.update(str(api) for api in sequence)
        top_apis = [
            api
            for api, _ in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[
                :max_top_apis
            ]
        ]
        texts = [" ".join(str(api) for api in sequence) for sequence in train_frame["api_sequence"]]

        bigram: TfidfVectorizer | None = None
        trigram: TfidfVectorizer | None = None
        if use_ngrams and len(texts) >= 2:
            bigram = _fit_tfidf(texts, 2, max_bigrams, min_df)
            trigram = _fit_tfidf(texts, 3, max_trigrams, min_df)
            use_ngrams = bigram is not None or trigram is not None
        elif use_ngrams:
            logger.warning("Too few training samples for n-gram features; disabling them.")
            use_ngrams = False

        extractor = cls(
            top_apis=top_apis,
            use_ngrams=use_ngrams,
            bigram_vectorizer=bigram,
            trigram_vectorizer=trigram,
            max_top_apis=max_top_apis,
            max_bigrams=max_bigrams,
            max_trigrams=max_trigrams,
            min_df=min_df,
            seed=seed,
        )
        logger.info(
            "Feature extractor fitted on train only: %d dense features, %d bigrams, %d trigrams",
            len(extractor.dense_names),
            len(extractor.bigram_names),
            len(extractor.trigram_names),
        )
        return extractor

    def transform_dense(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the interpretable dense feature table for ``frame``."""
        rows = [compute_dense_features(row, self.top_apis) for _, row in frame.iterrows()]
        dense = pd.DataFrame(rows, columns=self.dense_names)
        if not dense.empty:
            values = dense.to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Dense features contain NaN or infinite values.")
        return dense

    def transform_with_dense(self, frame: pd.DataFrame) -> tuple[csr_matrix, pd.DataFrame]:
        """Transform ``frame`` into the full sparse matrix plus its dense block."""
        dense = self.transform_dense(frame)
        texts = [" ".join(str(api) for api in sequence) for sequence in frame["api_sequence"]]
        parts: list[Any] = [csr_matrix(dense.to_numpy(dtype=np.float32))]
        if self.bigram_vectorizer is not None:
            parts.append(self.bigram_vectorizer.transform(texts).astype(np.float32))
        if self.trigram_vectorizer is not None:
            parts.append(self.trigram_vectorizer.transform(texts).astype(np.float32))
        matrix = hstack(parts, format="csr").tocsr()
        if matrix.shape[1] != len(self.feature_names):
            raise RuntimeError(
                f"Feature matrix has {matrix.shape[1]} columns but "
                f"{len(self.feature_names)} names were expected."
            )
        return matrix, dense

    def transform(self, frame: pd.DataFrame) -> csr_matrix:
        """Transform ``frame`` into the sparse feature matrix used by models."""
        matrix, _ = self.transform_with_dense(frame)
        return matrix


def _fit_tfidf(
    texts: Sequence[str],
    ngram_size: int,
    max_features: int,
    min_df: int,
) -> TfidfVectorizer | None:
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(ngram_size, ngram_size),
        lowercase=False,
        token_pattern=r"\S+",
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    try:
        vectorizer.fit(texts)
    except ValueError as exc:
        logger.warning("Could not fit %d-gram vectorizer: %s", ngram_size, exc)
        return None
    return vectorizer


# ---------------------------------------------------------------------------
# Feature dictionary
# ---------------------------------------------------------------------------
def feature_group(name: str) -> str:
    if name.startswith("tfidf_bigram__"):
        return "ngram_bigram"
    if name.startswith("tfidf_trigram__"):
        return "ngram_trigram"
    if name.startswith("api_freq__"):
        return "api_frequency"
    if name.startswith("api_tag_") or name.startswith("api_cat_"):
        return "api_semantics"
    if name.startswith("file_"):
        return "file"
    if name.startswith("reg_"):
        return "registry"
    if name.startswith("net_"):
        return "network"
    if name.startswith("proc_"):
        return "process"
    return "sequence"


def describe_feature(name: str) -> str:
    """Return a human-readable description for any generated feature name."""
    if name.startswith("api_freq__"):
        api = name.split("__", 1)[1]
        return f"Normalized frequency of {api} calls (count / sequence length)."
    if name.startswith("api_tag_count__"):
        tag = name.split("__", 1)[1]
        phrase = TAG_PHRASES.get(tag, tag.replace("_", " "))
        return f"Number of API calls for the '{tag}' behaviour ({phrase})."
    if name.startswith("api_tag_ratio__"):
        tag = name.split("__", 1)[1]
        phrase = TAG_PHRASES.get(tag, tag.replace("_", " "))
        return f"Share of API calls for the '{tag}' behaviour ({phrase})."
    if name.startswith("api_cat_ratio__"):
        category = name.split("__", 1)[1]
        return f"Share of API calls in Cuckoo-style category '{category}'."
    if name.startswith("net_port__"):
        port = name.split("__", 1)[1]
        return f"1 if any connection used port {port}."
    if name.startswith("proc_cmd__"):
        flag = name.split("__", 1)[1]
        return COMMAND_FLAG_DESCRIPTIONS.get(flag, f"Command-line flag '{flag}' observed.")
    if name.startswith("tfidf_bigram__"):
        ngram = name.split("__", 1)[1].replace("|", " -> ")
        return f"TF-IDF weight of API bigram '{ngram}' in the training vocabulary."
    if name.startswith("tfidf_trigram__"):
        ngram = name.split("__", 1)[1].replace("|", " -> ")
        return f"TF-IDF weight of API trigram '{ngram}' in the training vocabulary."
    return FEATURE_DESCRIPTIONS.get(name, name.replace("_", " "))


def build_feature_dictionary(feature_names: Sequence[str]) -> pd.DataFrame:
    """Build the required feature dictionary (name, description, source log type)."""
    rows = []
    for name in feature_names:
        group = feature_group(name)
        rows.append(
            {
                "feature_name": name,
                "description": describe_feature(name),
                "feature_group": group,
                "source_log_type": GROUP_SOURCES.get(group, "API call sequence"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------
def compute_balanced_class_weights(train_frame: pd.DataFrame) -> dict[str, float]:
    """Compute inverse-frequency class weights from the training split only.

    Class weights are preferred over SMOTE for sparse TF-IDF n-grams because
    interpolation between n-gram vectors can create unrealistic call patterns.
    """
    labels = train_frame["family"].astype(str)
    classes = np.array([family for family in config.FAMILY_ORDER if family in set(labels)])
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return {str(label): float(weight) for label, weight in zip(classes, weights)}


# ---------------------------------------------------------------------------
# Artefacts
# ---------------------------------------------------------------------------
@dataclass
class Phase2Result:
    extractor: FeatureExtractor
    X_train: csr_matrix
    X_test: csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    meta_train: pd.DataFrame
    meta_test: pd.DataFrame
    dense_train: pd.DataFrame
    dense_test: pd.DataFrame
    class_weights: dict[str, float]
    dedup_report: dict[str, Any]
    split_report: dict[str, Any]
    leakage_report: dict[str, Any]
    removed_duplicates: pd.DataFrame
    label_names: list[str]
    config: dict[str, Any]

    @property
    def feature_names(self) -> list[str]:
        return self.extractor.feature_names

    @property
    def feature_dictionary(self) -> pd.DataFrame:
        return build_feature_dictionary(self.feature_names)


@dataclass
class FeatureBundle:
    X_train: csr_matrix
    X_test: csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    meta_train: pd.DataFrame
    meta_test: pd.DataFrame
    feature_names: list[str]
    dense_feature_names: list[str]
    class_weights: dict[str, float]
    label_names: list[str]
    config: dict[str, Any]

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def _build_meta(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    meta = pd.DataFrame(
        {
            "sample_id": frame["sample_id"].to_numpy(),
            "family": frame["family"].to_numpy(),
            "split": split,
            "sequence_length": frame["api_sequence"].apply(len).to_numpy(),
            "has_order": frame["has_order"].astype(bool).to_numpy(),
            "source_format": frame["source_format"].to_numpy(),
        }
    )
    return meta.reset_index(drop=True)


def build_feature_artifacts(
    frame: pd.DataFrame,
    *,
    processed_dir: Path = config.PROCESSED_DIR,
    models_dir: Path = config.MODELS_DIR,
    tables_dir: Path = config.TABLES_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    seed: int = config.RANDOM_SEED,
    test_size: float = config.TEST_SIZE,
    near_threshold: float = config.NEAR_DUP_THRESHOLD,
    max_top_apis: int = config.MAX_TOP_APIS,
    max_bigrams: int = config.MAX_BIGRAMS,
    max_trigrams: int = config.MAX_TRIGRAMS,
    min_df: int = config.NGRAM_MIN_DF,
    use_ngrams: bool | str = "auto",
    save: bool = True,
) -> Phase2Result:
    """Run the full Phase 2 pipeline and optionally persist every artefact."""
    set_global_seed(seed)
    if frame.empty:
        raise ValueError("Input dataset is empty.")
    frame = frame.copy()

    unknown = sorted(set(frame["family"].astype(str)) - set(config.FAMILIES))
    if unknown:
        unknown_count = int((~frame["family"].isin(config.FAMILIES)).sum())
        logger.warning(
            "Dropping %d samples with unsupported labels: %s", unknown_count, unknown
        )
        frame = frame[frame["family"].isin(config.FAMILIES)].copy()
    frame = frame[frame["api_sequence"].apply(len) > 0].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No usable samples after label/sequence filtering.")
    validate_samples(frame, strict=False)

    with timer("Deduplication", logger):
        dedup, dedup_report, removed_duplicates = deduplicate_samples(
            frame, near_threshold=near_threshold
        )

    with timer("Stratified split", logger):
        train, test, split_report = split_dataset(dedup, test_size=test_size, seed=seed)

    with timer("Leakage audit", logger):
        test, leakage_report = audit_and_clean_leakage(train, test, threshold=near_threshold)
    split_report["final_train_samples"] = int(len(train))
    split_report["final_test_samples"] = int(len(test))
    split_report["test_excluded_for_leakage"] = int(
        split_report["test_samples"] - len(test)
    )

    if use_ngrams == "auto":
        use_ngrams = bool(dedup["has_order"].all())
        if not use_ngrams:
            logger.warning(
                "Some samples lack ordered calls (wide count matrix); disabling n-grams."
            )
    elif use_ngrams and not dedup["has_order"].all():
        logger.warning("N-grams requested but some sequences lack order; results may be noisy.")

    with timer("Fitting feature extractor on train", logger):
        extractor = FeatureExtractor.fit(
            train,
            max_top_apis=max_top_apis,
            use_ngrams=bool(use_ngrams),
            max_bigrams=max_bigrams,
            max_trigrams=max_trigrams,
            min_df=min_df,
            seed=seed,
        )

    with timer("Transforming train/test", logger):
        X_train, dense_train = extractor.transform_with_dense(train)
        X_test, dense_test = extractor.transform_with_dense(test)

    class_weights = compute_balanced_class_weights(train)
    label_names = [
        family
        for family in config.FAMILY_ORDER
        if family in set(train["family"]) | set(test["family"])
    ]
    meta_train = _build_meta(train, "train")
    meta_test = _build_meta(test, "test")
    result = Phase2Result(
        extractor=extractor,
        X_train=X_train,
        X_test=X_test,
        y_train=train["family"].to_numpy(),
        y_test=test["family"].to_numpy(),
        meta_train=meta_train,
        meta_test=meta_test,
        dense_train=dense_train,
        dense_test=dense_test,
        class_weights=class_weights,
        dedup_report=dedup_report,
        split_report=split_report,
        leakage_report=leakage_report,
        removed_duplicates=removed_duplicates,
        label_names=label_names,
        config={
            "phase": 2,
            "seed": int(seed),
            "test_size": float(test_size),
            "near_duplicate_threshold": float(near_threshold),
            "n_features": int(X_train.shape[1]),
            "n_dense": int(len(extractor.dense_names)),
            "n_bigram": int(len(extractor.bigram_names)),
            "n_trigram": int(len(extractor.trigram_names)),
            "use_ngrams": bool(extractor.use_ngrams),
            "imbalance_strategy": "class_weight",
            "class_weights": class_weights,
            "label_names": label_names,
            "feature_names_path": "feature_names.json",
            "matrix_path": "features_all.npz",
            "meta_path": "features_meta.csv",
        },
    )
    logger.info(
        "Feature matrix: %d train + %d test rows, %d columns "
        "(%d dense, %d bigram, %d trigram)",
        X_train.shape[0],
        X_test.shape[0],
        X_train.shape[1],
        len(extractor.dense_names),
        len(extractor.bigram_names),
        len(extractor.trigram_names),
    )
    logger.info(
        "Class weights (train only): "
        + ", ".join(f"{family}={weight:.3f}" for family, weight in class_weights.items())
    )
    if save:
        save_phase2_artifacts(
            result,
            processed_dir=processed_dir,
            models_dir=models_dir,
            tables_dir=tables_dir,
            figures_dir=figures_dir,
        )
    return result


def save_phase2_artifacts(
    result: Phase2Result,
    *,
    processed_dir: Path = config.PROCESSED_DIR,
    models_dir: Path = config.MODELS_DIR,
    tables_dir: Path = config.TABLES_DIR,
    figures_dir: Path = config.FIGURES_DIR,
) -> dict[str, Path]:
    """Persist matrices, tables, dictionaries, plots and the fitted extractor."""
    ensure_dir(processed_dir)
    artifact_dir = ensure_dir(models_dir / "feature_artifacts")
    ensure_dir(tables_dir)
    ensure_dir(figures_dir)

    meta = pd.concat([result.meta_train, result.meta_test], ignore_index=True)
    meta.insert(0, "matrix_row", np.arange(len(meta)))
    X_all = sp.vstack([result.X_train, result.X_test], format="csr").tocsr()

    matrix_path = processed_dir / "features_all.npz"
    sp.save_npz(matrix_path, X_all)
    meta_path = processed_dir / "features_meta.csv"
    meta.to_csv(meta_path, index=False)
    split_path = processed_dir / "train_test_split.csv"
    meta[["sample_id", "family", "split", "sequence_length"]].to_csv(split_path, index=False)

    feature_names = result.feature_names
    names_path = processed_dir / "feature_names.json"
    save_json(feature_names, names_path)
    dense_names_path = processed_dir / "dense_feature_names.json"
    save_json(result.extractor.dense_names, dense_names_path)
    ngram_names_path = processed_dir / "ngram_feature_names.json"
    save_json(result.extractor.bigram_names + result.extractor.trigram_names, ngram_names_path)

    dense_all = pd.concat(
        [result.dense_train.reset_index(drop=True), result.dense_test.reset_index(drop=True)],
        ignore_index=True,
    )
    dense_out = pd.concat(
        [meta[["sample_id", "family", "split"]].reset_index(drop=True), dense_all],
        axis=1,
    )
    dense_path = processed_dir / "features_dense.csv"
    dense_out.to_csv(dense_path, index=False)

    # Complete table, including all n-gram columns. Gzip keeps the wide CSV small;
    # the sparse NPZ remains the preferred input for model training.
    full_csv_path = processed_dir / "features_all.csv.gz"
    full_table = pd.DataFrame(X_all.toarray(), columns=feature_names)
    full_table.insert(0, "sample_id", meta["sample_id"].to_numpy())
    full_table.insert(1, "family", meta["family"].to_numpy())
    full_table.insert(2, "split", meta["split"].to_numpy())
    full_table.to_csv(
        full_csv_path,
        index=False,
        compression="gzip",
        float_format="%.6g",
    )

    dictionary = result.feature_dictionary
    dictionary_path = processed_dir / "feature_dictionary.csv"
    dictionary.to_csv(dictionary_path, index=False)
    dictionary.to_csv(tables_dir / "phase2_feature_dictionary.csv", index=False)
    group_summary = (
        dictionary.groupby(["feature_group", "source_log_type"], as_index=False)
        .size()
        .rename(columns={"size": "n_features"})
        .sort_values("n_features", ascending=False)
    )
    group_summary.to_csv(tables_dir / "phase2_feature_group_summary.csv", index=False)

    weights_path = processed_dir / "class_weights.json"
    save_json(result.class_weights, weights_path)
    weights_table = pd.DataFrame(
        [
            {
                "family": family,
                "class_weight": weight,
                "train_samples": int((result.meta_train["family"] == family).sum()),
                "test_samples": int((result.meta_test["family"] == family).sum()),
            }
            for family, weight in result.class_weights.items()
        ]
    )
    weights_table.to_csv(tables_dir / "phase2_class_weights.csv", index=False)

    split_summary = (
        meta.groupby(["family", "split"]).size().unstack(fill_value=0).reset_index()
    )
    for column in ("train", "test"):
        if column not in split_summary:
            split_summary[column] = 0
    split_summary["total"] = split_summary["train"] + split_summary["test"]
    split_summary["train_share"] = (
        split_summary["train"] / split_summary["total"].replace(0, np.nan)
    ).round(4)
    split_summary["class_weight"] = split_summary["family"].map(result.class_weights)
    split_summary.to_csv(tables_dir / "phase2_split_summary.csv", index=False)

    removed_path = processed_dir / "removed_duplicates.csv"
    result.removed_duplicates.to_csv(removed_path, index=False)

    leakage_path = processed_dir / "leakage_report.json"
    save_json(result.leakage_report, leakage_path)

    config_payload = {
        **result.config,
        "deduplication": result.dedup_report,
        "split": result.split_report,
        "leakage": result.leakage_report,
        "n_train": int(result.X_train.shape[0]),
        "n_test": int(result.X_test.shape[0]),
        "n_features": int(X_all.shape[1]),
        "dense_feature_names_file": "dense_feature_names.json",
        "ngram_feature_names_file": "ngram_feature_names.json",
        "feature_dictionary_file": "feature_dictionary.csv",
        "full_csv_file": "features_all.csv.gz",
        "split_file": "train_test_split.csv",
        "removed_duplicates_file": "removed_duplicates.csv",
    }
    config_path = processed_dir / "feature_config.json"
    save_json(config_payload, config_path)
    save_json(config_payload, artifact_dir / "feature_config.json")

    extractor_path = artifact_dir / "feature_extractor.joblib"
    joblib.dump(result.extractor, extractor_path)
    save_json(result.extractor.top_apis, artifact_dir / "top_apis.json")
    if result.extractor.bigram_vectorizer is not None:
        joblib.dump(result.extractor.bigram_vectorizer, artifact_dir / "tfidf_bigram.joblib")
    if result.extractor.trigram_vectorizer is not None:
        joblib.dump(result.extractor.trigram_vectorizer, artifact_dir / "tfidf_trigram.joblib")

    _plot_class_balance(meta, result.class_weights, figures_dir / "02_class_balance_train_test.png")
    _plot_feature_groups(group_summary, figures_dir / "02_feature_groups.png")

    logger.info("Sparse feature matrix: %s (%s)", matrix_path, X_all.shape)
    logger.info("Dense feature table : %s (%s)", dense_path, dense_out.shape)
    logger.info("Feature dictionary  : %s", dictionary_path)
    logger.info("Fitted extractor    : %s", extractor_path)
    return {
        "matrix": matrix_path,
        "meta": meta_path,
        "dense": dense_path,
        "feature_names": names_path,
        "feature_dictionary": dictionary_path,
        "class_weights": weights_path,
        "extractor": extractor_path,
        "leakage": leakage_path,
        "config": config_path,
        "split": split_path,
    }


def _plot_class_balance(
    meta: pd.DataFrame,
    class_weights: Mapping[str, float],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = [family for family in config.FAMILY_ORDER if family in set(meta["family"])]
    train_counts = meta[meta["split"] == "train"]["family"].value_counts().reindex(families).fillna(0)
    test_counts = meta[meta["split"] == "test"]["family"].value_counts().reindex(families).fillna(0)
    positions = np.arange(len(families))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(positions - width / 2, train_counts, width, label="Train", color="#4C78A8")
    axes[0].bar(positions + width / 2, test_counts, width, label="Test", color="#F58518")
    axes[0].set_xticks(positions, families, rotation=15)
    axes[0].set_ylabel("Samples")
    axes[0].set_title("Stratified split (after deduplication)")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)

    weights = [class_weights.get(family, 0.0) for family in families]
    bars = axes[1].bar(families, weights, color=[config.FAMILY_COLORS.get(f, "#888888") for f in families])
    for bar, value in zip(bars, weights):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylabel("Weight")
    axes[1].set_title("Balanced class weights (train only)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Phase 2 - class balance and imbalance handling", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Figure saved: %s", path.name)


def _plot_feature_groups(group_summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = group_summary.sort_values("n_features")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(data["feature_group"], data["n_features"], color="#54A24B")
    for index, value in enumerate(data["n_features"]):
        ax.text(value + max(data["n_features"].max(), 1) * 0.01, index, f"{value:,}", va="center", fontsize=8)
    ax.set_xlabel("Number of features")
    ax.set_ylabel("")
    ax.set_title("Feature groups")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Figure saved: %s", path.name)


# ---------------------------------------------------------------------------
# Loader for Phase 3+
# ---------------------------------------------------------------------------
def load_feature_bundle(processed_dir: Path = config.PROCESSED_DIR) -> FeatureBundle:
    """Load the saved feature matrix and split metadata for modelling."""
    processed_dir = Path(processed_dir)
    meta = pd.read_csv(processed_dir / "features_meta.csv")
    matrix = sp.load_npz(processed_dir / "features_all.npz").tocsr()
    feature_names = json.loads((processed_dir / "feature_names.json").read_text(encoding="utf-8"))
    dense_names = json.loads(
        (processed_dir / "dense_feature_names.json").read_text(encoding="utf-8")
    )
    class_weights = json.loads((processed_dir / "class_weights.json").read_text(encoding="utf-8"))
    config_payload = json.loads(
        (processed_dir / "feature_config.json").read_text(encoding="utf-8")
    )
    if matrix.shape[0] != len(meta) or matrix.shape[1] != len(feature_names):
        raise RuntimeError(
            f"Feature artefact mismatch: matrix {matrix.shape}, "
            f"meta {len(meta)}, names {len(feature_names)}"
        )
    train_mask = meta["split"].eq("train").to_numpy()
    test_mask = meta["split"].eq("test").to_numpy()
    return FeatureBundle(
        X_train=matrix[train_mask],
        X_test=matrix[test_mask],
        y_train=meta.loc[train_mask, "family"].to_numpy(),
        y_test=meta.loc[test_mask, "family"].to_numpy(),
        meta_train=meta.loc[train_mask].reset_index(drop=True),
        meta_test=meta.loc[test_mask].reset_index(drop=True),
        feature_names=feature_names,
        dense_feature_names=dense_names,
        class_weights=class_weights,
        label_names=list(config_payload.get("label_names", config.FAMILIES)),
        config=config_payload,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 - preprocessing and features")
    parser.add_argument("--input", default=str(config.SAMPLES_PATH))
    parser.add_argument("--processed-dir", default=str(config.PROCESSED_DIR))
    parser.add_argument("--models-dir", default=str(config.MODELS_DIR))
    parser.add_argument("--tables-dir", default=str(config.TABLES_DIR))
    parser.add_argument("--figures-dir", default=str(config.FIGURES_DIR))
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE)
    parser.add_argument("--near-threshold", type=float, default=config.NEAR_DUP_THRESHOLD)
    parser.add_argument("--max-top-apis", type=int, default=config.MAX_TOP_APIS)
    parser.add_argument("--max-bigrams", type=int, default=config.MAX_BIGRAMS)
    parser.add_argument("--max-trigrams", type=int, default=config.MAX_TRIGRAMS)
    parser.add_argument("--min-df", type=int, default=config.NGRAM_MIN_DF)
    parser.add_argument("--no-ngrams", action="store_true", help="Disable TF-IDF n-grams")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    frame = load_csv(path) if path.suffix.lower() == ".csv" else load_samples(path)

    result = build_feature_artifacts(
        frame,
        processed_dir=Path(args.processed_dir),
        models_dir=Path(args.models_dir),
        tables_dir=Path(args.tables_dir),
        figures_dir=Path(args.figures_dir),
        seed=args.seed,
        test_size=args.test_size,
        near_threshold=args.near_threshold,
        max_top_apis=args.max_top_apis,
        max_bigrams=args.max_bigrams,
        max_trigrams=args.max_trigrams,
        min_df=args.min_df,
        use_ngrams=False if args.no_ngrams else "auto",
        save=True,
    )

    print("\nPhase 2 summary")
    print("---------------")
    print(f"Input samples          : {result.dedup_report['input_samples']:,}")
    print(
        f"Removed duplicates     : {result.dedup_report['total_removed']:,} "
        f"({result.dedup_report['exact_removed']} exact, "
        f"{result.dedup_report['near_removed']} near)"
    )
    print(f"Clean samples          : {result.dedup_report['output_samples']:,}")
    print(
        f"Split                  : {result.X_train.shape[0]:,} train / "
        f"{result.X_test.shape[0]:,} test"
    )
    print(
        "Leakage audit          : "
        f"{result.leakage_report['pairs_at_dedup_threshold']} cross-split pairs "
        f">= {result.leakage_report['threshold']:.2f}, "
        f"max cosine {result.leakage_report['max_cross_split_similarity']:.3f}"
    )
    print(
        "Features               : "
        f"{result.X_train.shape[1]:,} "
        f"({result.config['n_dense']} dense, {result.config['n_bigram']} bigram, "
        f"{result.config['n_trigram']} trigram)"
    )
    print("\nClass weights (train only)")
    for family, weight in result.class_weights.items():
        print(f"  {family:<12} {weight:.3f}")
    print("\nArtefacts")
    print(f"  Matrix        : {Path(args.processed_dir) / 'features_all.npz'}")
    print(f"  Dense table   : {Path(args.processed_dir) / 'features_dense.csv'}")
    print(f"  Meta          : {Path(args.processed_dir) / 'features_meta.csv'}")
    print(f"  Dictionary    : {Path(args.processed_dir) / 'feature_dictionary.csv'}")
    print(f"  Extractor     : {Path(args.models_dir) / 'feature_artifacts' / 'feature_extractor.joblib'}")
    print(f"  Figures       : {Path(args.figures_dir) / '02_class_balance_train_test.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
