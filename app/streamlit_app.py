"""Phase 6: Streamlit SOC Triage & Forensic Demo App.

Upload a Cuckoo/CAPE JSON report or behavioural CSV (or pick a bundled
synthetic Cuckoo report) to inspect:
    - Predicted malware family and class probabilities
    - Top 5 contributing behaviours in plain English + per-sample SHAP chart
    - Forensic IOC summary (files, registry keys, network, processes)
    - Execution behaviour timeline across API categories

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.api_semantics import category_for, tags_for
from src.data import load_dataset, parse_list_field
from src.explain import build_explainer, explain_single_sample
from src.features import FeatureExtractor


def _load_feature_extractor(artifacts_dir: Path) -> FeatureExtractor:
    """Load ``feature_extractor.joblib``, handling ``__main__``-pickled artifacts."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "FeatureExtractor"):
        setattr(main_mod, "FeatureExtractor", FeatureExtractor)
    return joblib.load(artifacts_dir / "feature_extractor.joblib")


def load_resources(
    models_dir: Path = config.MODELS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
) -> dict[str, Any]:
    """Load fitted model, Phase 2 feature extractor, SHAP explainer, and dictionary."""
    artifact = joblib.load(Path(models_dir) / "best_model.joblib")
    extractor = _load_feature_extractor(Path(models_dir) / "feature_artifacts")
    dict_path = Path(processed_dir) / "feature_dictionary.csv"
    descriptions: dict[str, str] = {}
    if dict_path.exists():
        df_dict = pd.read_csv(dict_path)
        if {"feature_name", "description"}.issubset(df_dict.columns):
            descriptions = dict(
                zip(df_dict["feature_name"].astype(str), df_dict["description"].astype(str))
            )
    explainer = build_explainer(artifact["estimator"])
    return {
        "artifact": artifact,
        "extractor": extractor,
        "explainer": explainer,
        "descriptions": descriptions,
    }


@st.cache_resource
def get_cached_resources() -> dict[str, Any]:
    """Streamlit-cached wrapper around ``load_resources``."""
    return load_resources()


@st.cache_data(show_spinner=False)
def parse_uploaded_bytes(payload: bytes, filename: str) -> pd.DataFrame:
    """Parse uploaded JSON or CSV bytes using the canonical Phase 1 loader."""
    suffix = Path(filename).suffix.lower() or ".json"
    fmt = "cuckoo" if suffix == ".json" else "auto"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"upload{suffix}"
        if suffix == ".csv":
            import io

            raw_df = pd.read_csv(io.BytesIO(payload), low_memory=False)
            # Support MalBehavD-V1 format: sha256, labels, 0, 1, 2, ...
            if {"sha256", "labels"}.issubset(raw_df.columns) and "0" in raw_df.columns:
                api_cols = [c for c in raw_df.columns if c not in ("sha256", "labels")]
                shas = raw_df["sha256"].astype(str).tolist()
                lbls = raw_df["labels"].astype(str).tolist()
                rows = []
                for sha, lbl_raw, api_vals in zip(
                    shas, lbls, raw_df[api_cols].itertuples(index=False, name=None)
                ):
                    apis = [
                        val.strip()
                        for val in api_vals
                        if isinstance(val, str) and val.strip()
                    ]
                    lbl = "benign" if lbl_raw.strip() == "0" else "trojan"
                    rows.append(
                        {
                            "sample_id": sha[:16],
                            "family": lbl,
                            "api_sequence": ";".join(apis),
                        }
                    )
                pd.DataFrame(rows).to_csv(tmp_path, index=False)
            else:
                tmp_path.write_bytes(payload)
        else:
            tmp_path.write_bytes(payload)
        return load_dataset(tmp_path, fmt=fmt)


def build_ioc_summary(row: pd.Series) -> dict[str, dict[str, list[str]]]:
    """Extract grouped IOC lists from a canonical sample row."""
    return {
        "Files": {
            "Created": parse_list_field(row.get("created_files", [])),
            "Modified": parse_list_field(row.get("modified_files", [])),
            "Deleted": parse_list_field(row.get("deleted_files", [])),
        },
        "Registry": {
            "Modified Keys": parse_list_field(row.get("registry_keys", [])),
            "Deleted Keys": parse_list_field(row.get("registry_deletes", [])),
        },
        "Network": {
            "DNS Queries": parse_list_field(row.get("dns_queries", [])),
            "HTTP Hosts": parse_list_field(row.get("http_hosts", [])),
            "IP Addresses": parse_list_field(row.get("ip_addresses", [])),
            "Ports": [str(p) for p in parse_list_field(row.get("ports", []))],
        },
        "Processes": {
            "Child Processes": parse_list_field(row.get("child_processes", [])),
            "Injected Processes": parse_list_field(row.get("injected_processes", [])),
        },
    }


def build_behavior_timeline(api_sequence: list[str]) -> pd.DataFrame:
    """Build an ordered forensic timeline DataFrame from an API call sequence."""
    rows: list[dict[str, Any]] = []
    for step, api in enumerate(api_sequence, start=1):
        cat = category_for(api)
        tags = sorted(tags_for(api))
        rows.append(
            {
                "step": step,
                "api": api,
                "category": cat,
                "behaviour_tags": ", ".join(tags) if tags else "general",
            }
        )
    return pd.DataFrame(rows)


def analyze_sample_row(row: pd.Series, resources: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    """Run feature extraction, prediction, SHAP explanation, IOCs, and timeline."""
    row_df = pd.DataFrame([row.to_dict()])
    X_vec = resources["extractor"].transform(row_df)
    explained = explain_single_sample(
        artifact=resources["artifact"],
        x_row=X_vec,
        top_k=top_k,
        explainer=resources["explainer"],
        feature_descriptions=resources["descriptions"],
    )
    api_seq = parse_list_field(row.get("api_sequence", []))
    iocs = build_ioc_summary(row)
    timeline = build_behavior_timeline(api_seq)
    return {
        "sample_id": str(row.get("sample_id", "unknown")),
        "true_family": str(row.get("family", "unknown")),
        "api_count": len(api_seq),
        "iocs": iocs,
        "timeline": timeline,
        **explained,
    }


def _render_shap_figure(result: dict[str, Any], feature_names: list[str], top_n: int = 10) -> plt.Figure:
    shap_vec = result["shap_vector"]
    x_vec = result["feature_vector"]
    top_idx = np.argsort(np.abs(shap_vec))[::-1][:top_n][::-1]
    vals = shap_vec[top_idx]
    colors = ["#E45756" if v >= 0 else "#4C78A8" for v in vals]
    labels = [f"{feature_names[i]} = {x_vec[i]:.3g}" for i in top_idx]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(np.arange(len(top_idx)), vals, color=colors)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(np.arange(len(top_idx)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(f"SHAP contribution toward '{result['predicted_family']}'")
    ax.set_title("Per-Sample Feature Contributions (SHAP)")
    fig.tight_layout()
    return fig


def _render_timeline_figure(timeline_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    if not timeline_df.empty:
        cats = list(dict.fromkeys(timeline_df["category"].tolist()))
        cat_to_y = {c: idx for idx, c in enumerate(cats)}
        y_vals = [cat_to_y[c] for c in timeline_df["category"]]
        ax.scatter(timeline_df["step"], y_vals, c="#4C78A8", s=28, alpha=0.85)
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats, fontsize=8.5)
        ax.set_xlabel("API Call Sequence Step")
        ax.set_title("Execution Behaviour Timeline by API Category")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def main() -> None:
    """Render the Streamlit SOC triage application."""
    st.set_page_config(
        page_title="MalLens — Malware Behaviour Classifier",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("MalLens — Malware Classification Through System Behaviour Analysis")
    st.caption(
        "Offline SOC triage & forensic analyzer — parses pre-collected Cuckoo/CAPE JSON "
        "reports or behavioural CSVs. Never executes binaries."
    )

    try:
        resources = get_cached_resources()
    except FileNotFoundError as exc:
        st.error(
            f"Model or feature artifacts not found ({exc}). "
            "Run Phases 1–3 (`python -m src.data`, `python -m src.features`, `python -m src.train`) first."
        )
        return

    artifact = resources["artifact"]

    with st.sidebar:
        st.header("Input Report")
        uploaded = st.file_uploader("Upload Cuckoo/CAPE JSON or CSV", type=["json", "csv"])

        sample_files = sorted(config.CUCKOO_DIR.rglob("*.json")) if config.CUCKOO_DIR.exists() else []
        demo_choice = None
        if sample_files:
            demo_map = {f"{p.parent.name}/{p.name}": p for p in sample_files[:30]}
            demo_names = ["(None)"] + list(demo_map.keys())
            picked = st.selectbox("Or select a bundled demo Cuckoo JSON", demo_names)
            if picked != "(None)":
                demo_choice = demo_map[picked]

        st.divider()
        st.markdown(f"**Active Model:** `{artifact['model_name']}`")
        st.markdown(f"**5-Fold CV Macro-F1:** `{artifact.get('cv_f1_macro_mean', 0):.4f}`")
        st.markdown(f"**Features:** `{len(artifact['feature_names'])}`")

    df_input: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            df_input = parse_uploaded_bytes(uploaded.getvalue(), uploaded.name)
        except Exception as exc:
            st.error(f"Could not parse `{uploaded.name}`: {exc}")
            return
    elif demo_choice is not None:
        df_input = load_dataset(demo_choice, fmt="cuckoo")

    if df_input is None or df_input.empty:
        st.info("Upload a `.json` / `.csv` sandbox report or select a bundled demo report from the sidebar.")
        return

    if len(df_input) > 1:
        sample_ids = df_input["sample_id"].astype(str).tolist()
        selected_id = st.selectbox("Multiple samples detected — select sample_id", sample_ids)
        row = df_input[df_input["sample_id"].astype(str) == selected_id].iloc[0]
    else:
        row = df_input.iloc[0]

    result = analyze_sample_row(row, resources, top_k=5)
    total_iocs = sum(len(items) for group in result["iocs"].values() for items in group.values())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Predicted Family", result["predicted_family"].upper())
    col2.metric("Confidence", f"{result['confidence']:.1%}")
    col3.metric("API Calls", result["api_count"])
    col4.metric("Extracted IOCs", total_iocs)
    if result["true_family"] and result["true_family"] != "unknown":
        match_ok = result["true_family"] == result["predicted_family"]
        badge = "MATCH" if match_ok else "MISMATCH"
        st.caption(f"Ground-truth label in file: `{result['true_family'].upper()}` ({badge})")

    left, right = st.columns([1.0, 1.35])
    with left:
        st.subheader("Family Probabilities")
        prob_df = pd.DataFrame(
            {
                "Family": list(result["probabilities"].keys()),
                "Probability": list(result["probabilities"].values()),
            }
        ).sort_values("Probability", ascending=True)
        fig_prob, ax_prob = plt.subplots(figsize=(5.5, 3.0))
        colors = [
            "#E45756" if fam == result["predicted_family"] else "#4C78A8"
            for fam in prob_df["Family"]
        ]
        ax_prob.barh(prob_df["Family"], prob_df["Probability"], color=colors)
        ax_prob.set_xlim(0.0, 1.05)
        ax_prob.set_xlabel("Predicted Probability")
        for idx, val in enumerate(prob_df["Probability"]):
            ax_prob.text(val + 0.015, idx, f"{val:.1%}", va="center", fontsize=8.5)
        fig_prob.tight_layout()
        st.pyplot(fig_prob, use_container_width=True)
        plt.close(fig_prob)

        st.subheader("Top 5 Contributing Behaviours")
        for idx, item in enumerate(result["top_behaviors"], start=1):
            st.markdown(f"{idx}. {item['explanation']}")

    with right:
        st.subheader("SHAP Feature Contributions")
        shap_fig = _render_shap_figure(result, artifact["feature_names"])
        st.pyplot(shap_fig, use_container_width=True)
        plt.close(shap_fig)

    st.divider()
    st.subheader("Forensic IOC Summary")
    ioc_tabs = st.tabs(list(result["iocs"].keys()))
    for tab, (group_name, fields) in zip(ioc_tabs, result["iocs"].items()):
        with tab:
            cols = st.columns(len(fields))
            for c, (field_name, values) in zip(cols, fields.items()):
                with c:
                    st.markdown(f"**{field_name} ({len(values)})**")
                    if values:
                        st.code("\n".join(values[:25]), language="text")
                    else:
                        st.caption("None observed")

    st.divider()
    st.subheader("Behaviour Timeline")
    timeline_df: pd.DataFrame = result["timeline"]
    if timeline_df.empty:
        st.caption("No ordered API sequence available for timeline.")
    else:
        tl_fig = _render_timeline_figure(timeline_df)
        st.pyplot(tl_fig, use_container_width=True)
        plt.close(tl_fig)
        with st.expander("View ordered API call trace"):
            st.dataframe(timeline_df, use_container_width=True, height=280)


if __name__ == "__main__":
    main()
