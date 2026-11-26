"""Phase 1 sanity checks: loaders, validation, synthetic safety, EDA smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    CANONICAL_COLUMNS,
    DataValidationError,
    dataframe_from_csv,
    load_csv,
    load_cuckoo_reports,
    validate_samples,
)
from src.eda import run_eda
from src.generate_synthetic import (
    generate_dataset,
    write_cuckoo_reports,
    write_synthetic_csv,
)

SMALL_COUNTS = {
    "benign": 12,
    "ransomware": 10,
    "trojan": 10,
    "backdoor": 10,
    "worm": 10,
    "spyware": 10,
}


@pytest.fixture(scope="module")
def small_frame() -> pd.DataFrame:
    return generate_dataset(n_per_family=SMALL_COUNTS, seed=7, include_duplicates=False)


def test_generate_dataset_schema(small_frame: pd.DataFrame) -> None:
    assert list(small_frame.columns) == list(CANONICAL_COLUMNS)
    assert set(small_frame["family"]) == set(SMALL_COUNTS)
    assert small_frame["sample_id"].is_unique
    assert small_frame["api_sequence"].apply(len).min() > 0
    assert small_frame["api_sequence"].apply(len).max() > 20
    assert all(isinstance(port, int) for ports in small_frame["ports"] for port in ports)
    report = validate_samples(small_frame, strict=True)
    assert report["errors"] == []
    assert report["duplicate_sample_ids"] == 0


def test_csv_sequence_roundtrip(small_frame: pd.DataFrame, tmp_path: Path) -> None:
    path = write_synthetic_csv(small_frame, tmp_path / "api_sequences.csv")
    loaded = load_csv(path, validate=True)
    assert len(loaded) == len(small_frame)
    expected = small_frame.set_index("sample_id")["api_sequence"]
    actual = loaded.set_index("sample_id")["api_sequence"]
    for sample_id in expected.index:
        assert actual.loc[sample_id] == expected.loc[sample_id]
    assert loaded["source_format"].eq("sequence_csv").all()


def test_wide_count_csv() -> None:
    raw = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "family": ["benign", "trojan"],
            "CreateFileW": [3, 0],
            "CryptEncrypt": [0, 4],
            "sandbox_score": [1.5, 8.0],
        }
    )
    frame = dataframe_from_csv(raw, source_name="wide.csv")
    assert frame.loc[0, "api_sequence"] == ["CreateFileW"] * 3
    assert frame.loc[1, "api_sequence"] == ["CryptEncrypt"] * 4
    assert not bool(frame.loc[0, "has_order"])
    assert frame["source_format"].eq("wide_counts_csv").all()
    # Metadata column must not become an API feature.
    assert all("score" not in api.lower() for seq in frame["api_sequence"] for api in seq)


def test_long_csv_orders_calls() -> None:
    raw = pd.DataFrame(
        {
            "sample_id": ["a", "a", "a"],
            "family": ["worm", "worm", "worm"],
            "api": ["connect", "CreateFileW", "send"],
            "call_index": [3, 1, 2],
        }
    )
    frame = dataframe_from_csv(raw, source_name="long.csv")
    assert frame.loc[0, "api_sequence"] == ["CreateFileW", "send", "connect"]
    assert bool(frame.loc[0, "has_order"])
    assert frame.loc[0, "source_format"] == "long_csv"


def test_missing_label_raises() -> None:
    with pytest.raises(DataValidationError, match="label column"):
        dataframe_from_csv(pd.DataFrame({"sample_id": ["a"], "CreateFileW": [1]}))


def test_duplicate_ids_are_validation_errors(small_frame: pd.DataFrame) -> None:
    broken = pd.concat([small_frame, small_frame.head(1)], ignore_index=True)
    report = validate_samples(broken)
    assert report["duplicate_sample_ids"] == 1
    assert any("duplicate sample_id" in error for error in report["errors"])
    with pytest.raises(DataValidationError):
        validate_samples(broken, strict=True)


def _minimal_report() -> dict:
    """Small Cuckoo/CAPE-shaped fixture with deliberately unordered timestamps."""
    return {
        "info": {"id": 101, "score": 8.5, "duration": 42},
        "target": {"file": {"name": "syn-r1.exe", "sha256": "abc123", "size": 1234}},
        "behavior": {
            "processes": [
                {
                    "process_name": "sample.exe",
                    "calls": [
                        {"api": "CryptEncrypt", "category": "crypto", "timestamp": 3.0, "arguments": {}},
                        {
                            "api": "CreateRemoteThread",
                            "category": "process",
                            "timestamp": 1.0,
                            "arguments": {"ProcessName": "explorer.exe"},
                        },
                        {
                            "api": "RegSetValueExW",
                            "category": "registry",
                            "timestamp": 2.0,
                            "arguments": {"RegKey": "HKCU\\Software\\Run\\x"},
                        },
                        {
                            "api": "CreateFileW",
                            "category": "file",
                            "timestamp": 4.0,
                            "arguments": {"FileName": "C:\\Users\\Public\\a.txt"},
                        },
                        {
                            "api": "connect",
                            "category": "network",
                            "timestamp": 5.0,
                            "arguments": {"HostName": "c2.example", "IpAddress": "192.0.2.5", "Port": 443},
                        },
                    ],
                }
            ],
            "summary": {
                "files": ["C:\\Users\\Public\\b.txt"],
                "keys": ["HKCU\\Software\\Run\\x"],
                "executed_commands": ["cmd.exe /c whoami"],
            },
        },
        "network": {
            "dns": [{"request": "c2.example", "answers": [{"data": "192.0.2.5"}]}],
            "hosts": ["192.0.2.5"],
            "tcp": [{"dport": 443}],
        },
    }


def test_cuckoo_report_parsing(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports" / "ransomware"
    report_dir.mkdir(parents=True)
    path = report_dir / "ransomware__r1.json"
    path.write_text(json.dumps(_minimal_report()), encoding="utf-8")

    frame = load_cuckoo_reports(tmp_path / "reports")
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["family"] == "ransomware"
    assert row["sample_id"] == "syn-r1"
    assert list(row["api_sequence"]) == [
        "CreateRemoteThread",
        "RegSetValueExW",
        "CryptEncrypt",
        "CreateFileW",
        "connect",
    ]
    assert "C:\\Users\\Public\\a.txt" in row["created_files"]
    assert "C:\\Users\\Public\\b.txt" in row["created_files"]
    assert "HKCU\\Software\\Run\\x" in row["registry_keys"]
    assert "c2.example" in row["dns_queries"]
    assert "192.0.2.5" in row["ip_addresses"]
    assert 443 in row["ports"]
    assert "cmd.exe /c whoami" in row["child_processes"]
    assert row["injected_processes"]
    assert row["sandbox_score"] == pytest.approx(8.5)
    assert row["source_format"] == "cuckoo_json"


def test_cuckoo_label_override(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    path = report_dir / "ransomware__r1.json"
    path.write_text(json.dumps(_minimal_report()), encoding="utf-8")
    frame = load_cuckoo_reports(report_dir, labels={"ransomware__r1.json": "trojan"})
    assert frame.loc[0, "family"] == "trojan"


def test_duplicates_are_injected() -> None:
    frame = generate_dataset(
        n_per_family={family: 5 for family in SMALL_COUNTS},
        seed=3,
        include_duplicates=True,
    )
    assert frame["sample_id"].str.endswith("-dup").any()
    assert frame["sample_id"].str.endswith("-near").any()
    assert len(frame) == 30 + 60  # all 30 base samples copied twice


def test_synthetic_outputs_contain_no_executables(small_frame: pd.DataFrame, tmp_path: Path) -> None:
    out = tmp_path / "synthetic"
    write_synthetic_csv(small_frame, out / "api_sequences.csv")
    write_cuckoo_reports(small_frame, out / "cuckoo_reports", per_family=2, seed=1)
    suffixes = {path.suffix.lower() for path in out.rglob("*") if path.is_file()}
    assert suffixes <= {".csv", ".json", ".md"}
    assert not list(out.rglob("*.exe"))
    assert not list(out.rglob("*.dll"))


def test_eda_smoke(small_frame: pd.DataFrame, tmp_path: Path) -> None:
    summary = run_eda(
        small_frame,
        figures_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        reports_dir=tmp_path / "reports",
        dataset_label="unit-test data",
    )
    assert summary["n_samples"] == len(small_frame)
    assert summary["n_families"] == 6
    assert (tmp_path / "figures" / "01_class_distribution.png").exists()
    assert (tmp_path / "figures" / "01_top_apis_per_family.png").exists()
    assert (tmp_path / "tables" / "eda_class_distribution.csv").exists()
    assert (tmp_path / "reports" / "eda_summary.md").exists()
    assert summary["duplicates"]["exact_duplicate_extra_rows"] >= 0
