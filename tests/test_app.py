"""Phase 6 sanity checks: Streamlit app parsing, inference, SHAP, IOCs, and timeline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from app.streamlit_app import (
    _render_shap_figure,
    _render_timeline_figure,
    analyze_sample_row,
    load_resources,
    parse_uploaded_bytes,
)
from src import config


def test_app_end_to_end_on_cuckoo_json() -> None:
    cuckoo_files = sorted(config.CUCKOO_DIR.rglob("*.json"))
    if not cuckoo_files:
        pytest.skip("No synthetic Cuckoo JSON reports found.")
    if not (config.MODELS_DIR / "best_model.joblib").exists():
        pytest.skip("Trained best_model.joblib not found.")

    sample_path = cuckoo_files[0]
    df = parse_uploaded_bytes(sample_path.read_bytes(), sample_path.name)
    assert len(df) == 1

    resources = load_resources()
    result = analyze_sample_row(df.iloc[0], resources, top_k=5)

    assert result["predicted_family"] in config.FAMILIES
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_behaviors"]) == 5
    assert set(result["iocs"].keys()) == {"Files", "Registry", "Network", "Processes"}
    assert not result["timeline"].empty

    fig_shap = _render_shap_figure(result, resources["artifact"]["feature_names"])
    fig_tl = _render_timeline_figure(result["timeline"])
    plt.close(fig_shap)
    plt.close(fig_tl)


def test_parse_malbehavd_format() -> None:
    csv_bytes = b"sha256,labels,0,1,2\nabc1234567890def,0,NtClose,RegCloseKey,LdrLoadDll\nfed0987654321cba,1,WriteProcessMemory,VirtualAllocEx,NtCreateThreadEx\n"
    df = parse_uploaded_bytes(csv_bytes, "MalBehavD-V1-dataset.csv")
    assert len(df) == 2
    assert df["family"].tolist() == ["benign", "trojan"]
    assert df["api_sequence"].iloc[0] == ["NtClose", "RegCloseKey", "LdrLoadDll"]
