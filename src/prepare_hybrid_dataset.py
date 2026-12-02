"""Build a hybrid dataset combining real Cuckoo traces and synthetic IOC-rich traces.

Combines:
    1. Real benign traces from MalBehavD-V1 (``labels == 0``), excluding any
       samples in ``data/raw/real_demo_samples.csv`` so demo testing stays leak-free.
    2. Real multi-family malware traces from Mal-API-2019 (Trojan, Backdoor,
       Worms -> worm, Spyware), normalizing lowercase API names to canonical
       Windows CamelCase.
    3. Synthetic 6-family traces (including ransomware and full file/registry/
       network/process IOCs) from ``data/raw/synthetic/api_sequences.csv``.

Run with:
    python -m src.prepare_hybrid_dataset
"""

from __future__ import annotations

import csv
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src import config
from src.api_semantics import API_TAGS
from src.utils import get_logger, set_global_seed

LOGGER = get_logger("src.prepare_hybrid_dataset")

MALBEHAVD_URL = "https://raw.githubusercontent.com/mpasco/MalbehavD-V1/main/MalBehavD-V1-dataset.csv"
MAL_API_2019_LABELS_URL = "https://raw.githubusercontent.com/ocatak/malware_api_class/master/labels.csv"
MAL_API_2019_ZIP_URL = "https://raw.githubusercontent.com/ocatak/malware_api_class/master/mal-api-2019.zip"


def _ensure_real_datasets() -> None:
    """Download MalBehavD-V1 and Mal-API-2019 into data/raw/ if missing."""
    malbehavd_path = config.RAW_DIR / "MalBehavD-V1-dataset.csv"
    if not malbehavd_path.exists():
        malbehavd_path.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Downloading MalBehavD-V1 dataset from GitHub ...")
        urllib.request.urlretrieve(MALBEHAVD_URL, malbehavd_path)

    mal_api_dir = config.RAW_DIR / "mal_api_2019"
    labels_path = mal_api_dir / "labels.csv"
    seqs_path = mal_api_dir / "all_analysis_data.txt"
    if not labels_path.exists() or not seqs_path.exists():
        mal_api_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Downloading Mal-API-2019 dataset from GitHub (~12 MB) ...")
        urllib.request.urlretrieve(MAL_API_2019_LABELS_URL, labels_path)
        zip_path = mal_api_dir / "mal-api-2019.zip"
        urllib.request.urlretrieve(MAL_API_2019_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(mal_api_dir)

MAL_API_2019_MAP: dict[str, str] = {
    "Trojan": "trojan",
    "Backdoor": "backdoor",
    "Worms": "worm",
    "Spyware": "spyware",
}


def build_canonical_api_map(malbehavd_df: pd.DataFrame) -> dict[str, str]:
    """Map lowercase Windows API names to canonical CamelCase names."""
    mapping: dict[str, str] = {api.lower(): api for api in API_TAGS}
    api_cols = [c for c in malbehavd_df.columns if c not in ("sha256", "labels")]
    for val in malbehavd_df[api_cols].to_numpy().ravel():
        if isinstance(val, str):
            clean = val.strip()
            if clean and clean.lower() not in mapping:
                mapping[clean.lower()] = clean
    return mapping


def main() -> int:
    """Create ``data/raw/hybrid_dataset.csv``."""
    set_global_seed(config.RANDOM_SEED)
    _ensure_real_datasets()

    demo_path = config.RAW_DIR / "real_demo_samples.csv"
    excluded_prefixes: set[str] = set()
    if demo_path.exists():
        demo_df = pd.read_csv(demo_path)
        for sid in demo_df["sample_id"].astype(str):
            excluded_prefixes.add(sid.rsplit("-", 1)[-1])

    malbehavd_path = config.RAW_DIR / "MalBehavD-V1-dataset.csv"
    malbehavd_df = pd.read_csv(malbehavd_path, low_memory=False)
    api_map = build_canonical_api_map(malbehavd_df)
    LOGGER.info("Built canonical CamelCase API map with %d entries", len(api_map))

    api_cols = [c for c in malbehavd_df.columns if c not in ("sha256", "labels")]
    real_rows: list[dict[str, str]] = []

    # 1. Real benign and malware from MalBehavD-V1 (excluding demo hashes)
    for label_val, target_fam, prefix, limit in [
        (0, "benign", "mbd-ben", 500),
        (1, "trojan", "mbd-mal", 500),
    ]:
        sub_df = malbehavd_df[malbehavd_df["labels"] == label_val].sample(
            frac=1.0, random_state=config.RANDOM_SEED
        )
        added = 0
        for _, row in sub_df.iterrows():
            sha = str(row["sha256"])
            if sha[:8] in excluded_prefixes:
                continue
            apis = [
                str(row[c]).strip()
                for c in api_cols
                if isinstance(row[c], str) and str(row[c]).strip()
            ]
            if len(apis) < 10:
                continue
            real_rows.append(
                {
                    "sample_id": f"{prefix}-{sha[:12]}",
                    "family": target_fam,
                    "api_sequence": ";".join(apis[:180]),
                    "source": "malbehavd_v1",
                }
            )
            added += 1
            if added >= limit:
                break
        LOGGER.info("Selected %d real %s (label=%d) samples from MalBehavD-V1", added, target_fam, label_val)

    # 2. Real multi-family malware from Mal-API-2019
    labels_path = config.RAW_DIR / "mal_api_2019" / "labels.csv"
    seqs_path = config.RAW_DIR / "mal_api_2019" / "all_analysis_data.txt"
    labels_series = pd.read_csv(labels_path, header=None, names=["family"])["family"].astype(str)

    per_family_target = 400
    family_buckets: dict[str, list[dict[str, str]]] = {v: [] for v in MAL_API_2019_MAP.values()}
    with seqs_path.open("r", encoding="utf-8") as handle:
        for idx, (raw_lbl, line) in enumerate(zip(labels_series, handle)):
            mapped = MAL_API_2019_MAP.get(raw_lbl.strip())
            if mapped is None or len(family_buckets[mapped]) >= per_family_target:
                continue
            tokens = [api_map.get(tok.lower(), tok) for tok in line.strip().split()[:180]]
            if len(tokens) < 10:
                continue
            family_buckets[mapped].append(
                {
                    "sample_id": f"mal2019-{mapped[:3]}-{idx:05d}",
                    "family": mapped,
                    "api_sequence": ";".join(tokens),
                    "source": "mal_api_2019",
                }
            )

    for fam, rows in family_buckets.items():
        LOGGER.info("Selected %d real %s samples from Mal-API-2019", len(rows), fam)
        real_rows.extend(rows)

    real_df = pd.DataFrame(real_rows)

    # 3. Combine with synthetic dataset (which provides ransomware + IOCs)
    if not config.SYNTHETIC_CSV_PATH.exists():
        from src.generate_synthetic import generate_dataset, write_synthetic_outputs

        LOGGER.info("Synthetic CSV missing; generating synthetic dataset first ...")
        write_synthetic_outputs(generate_dataset(seed=config.RANDOM_SEED))
    syn_df = pd.read_csv(config.SYNTHETIC_CSV_PATH)
    combined = pd.concat([syn_df, real_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)
    combined = combined.astype(object).fillna("")

    out_path = config.RAW_DIR / "hybrid_dataset.csv"
    combined.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL)
    LOGGER.info(
        "Saved hybrid dataset (%d rows) to %s\nFamily counts:\n%s",
        len(combined),
        out_path,
        combined["family"].value_counts().to_string(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
