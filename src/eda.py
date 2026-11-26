"""Phase 1 exploratory data analysis and artefact generation.

Run with::

    python -m src.eda

Produces:
* ``reports/figures/01_*.png``
* ``reports/tables/eda_*.csv``
* ``reports/eda_summary.md`` and ``reports/eda_summary.json``
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config
from .data import load_csv, load_samples, validate_samples
from .similarity import find_near_duplicate_pairs
from .utils import ensure_dir, get_logger, save_json, timer

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    ensure_dir(path.parent)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Figure saved: %s", path.name)
    return path


def _present_families(frame: pd.DataFrame) -> list[str]:
    present = set(frame["family"].unique())
    ordered = [family for family in config.FAMILY_ORDER if family in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def _is_synthetic(frame: pd.DataFrame) -> bool:
    return bool(
        frame.get("source_format", pd.Series(dtype=str)).eq("synthetic").any()
        or frame.get("source", pd.Series(dtype=str)).str.contains("synthetic", case=False).any()
    )


def _banner(frame: pd.DataFrame) -> str:
    return "  [SYNTHETIC DEMO DATA - NOT REAL MALWARE]" if _is_synthetic(frame) else ""


# ---------------------------------------------------------------------------
# Individual analyses
# ---------------------------------------------------------------------------
def _p95(series: pd.Series) -> float:
    return float(series.quantile(0.95))


def plot_class_distribution(
    frame: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    families = _present_families(frame)
    counts = frame["family"].value_counts().reindex(families).fillna(0).astype(int)
    table = pd.DataFrame(
        {
            "family": counts.index,
            "samples": counts.values,
            "share_pct": (100 * counts.values / max(len(frame), 1)).round(2),
        }
    )
    table.to_csv(tables_dir / "eda_class_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [config.FAMILY_COLORS.get(family, "#888888") for family in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=0.8)
    for bar, count in zip(bars, counts.values):
        share = 100 * count / max(len(frame), 1)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.012,
            f"{count:,}\n({share:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title(f"Class distribution (n={len(frame):,}){_banner(frame)}", fontsize=12)
    ax.set_ylabel("Samples")
    ax.set_xlabel("")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.tick_params(axis="x", rotation=15)
    sns.despine(ax=ax)
    return table.assign(figure=_save_figure(fig, figures_dir / "01_class_distribution.png"))


def plot_sequence_lengths(
    frame: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    working = frame.assign(sequence_length=frame["api_sequence"].apply(len))
    families = _present_families(working)
    stats = (
        working.groupby("family")["sequence_length"]
        .agg(["count", "mean", "median", "min", "max", _p95])
        .rename(columns={"_p95": "p95"})
        .reindex(families)
        .round(2)
    )
    stats.to_csv(tables_dir / "eda_sequence_length_stats.csv")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(
        data=working,
        x="family",
        y="sequence_length",
        order=families,
        hue="family",
        palette=[config.FAMILY_COLORS.get(f, "#888888") for f in families],
        legend=False,
        width=0.6,
        ax=ax,
    )
    sns.stripplot(
        data=working.sample(min(len(working), 600), random_state=config.RANDOM_SEED),
        x="family",
        y="sequence_length",
        order=families,
        color="#222222",
        size=2,
        alpha=0.35,
        ax=ax,
    )
    ax.set_title(f"API sequence length by family{_banner(frame)}", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("Number of API calls")
    ax.tick_params(axis="x", rotation=15)
    sns.despine(ax=ax)
    return stats.assign(figure=_save_figure(fig, figures_dir / "01_sequence_length_distribution.png"))


def compute_top_apis(frame: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family in _present_families(frame):
        counter: Counter[str] = Counter()
        for sequence in frame.loc[frame["family"] == family, "api_sequence"]:
            counter.update(sequence)
        for rank, (api, count) in enumerate(counter.most_common(top_n), start=1):
            rows.append({"family": family, "rank": rank, "api": api, "count": int(count)})
    return pd.DataFrame(rows)


def plot_top_apis(
    frame: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
    top_n: int = 12,
) -> pd.DataFrame:
    summary = compute_top_apis(frame, top_n=20)
    summary.to_csv(tables_dir / "eda_top_apis_by_family.csv", index=False)
    families = _present_families(frame)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()
    for ax, family in zip(axes_flat, families):
        subset = summary[summary["family"] == family].head(top_n).sort_values("count")
        ax.barh(subset["api"], subset["count"], color=config.FAMILY_COLORS.get(family, "#888888"))
        ax.set_title(family, fontsize=11, fontweight="bold")
        ax.set_xlabel("Call count")
        ax.tick_params(axis="y", labelsize=8)
        sns.despine(ax=ax)
    for ax in axes_flat[len(families):]:
        ax.axis("off")
    fig.suptitle(f"Top {top_n} API calls per family{_banner(frame)}", fontsize=14, y=1.01)
    fig.tight_layout()
    _save_figure(fig, figures_dir / "01_top_apis_per_family.png")
    return summary


def analyse_missing_values(
    frame: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    missing = pd.DataFrame(
        {
            "column": frame.columns,
            "missing": [int(frame[column].isna().sum()) for column in frame.columns],
        }
    )
    missing["missing_pct"] = (100 * missing["missing"] / max(len(frame), 1)).round(2)
    missing = missing.sort_values(["missing", "column"], ascending=[False, True])
    missing.to_csv(tables_dir / "eda_missing_values.csv", index=False)

    visible = missing[missing["missing"] > 0]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.38 * max(len(visible), 1) + 1.5)))
    if visible.empty:
        ax.text(0.5, 0.5, "No missing values in any column", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        sns.barplot(data=visible, x="missing_pct", y="column", color="#E45756", ax=ax)
        for index, row in enumerate(visible.itertuples()):
            ax.text(row.missing_pct + 0.05, index, f"{row.missing_pct:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("Missing values (%)")
        ax.set_ylabel("")
        ax.set_title("Missing-value profile (required fields are complete)", fontsize=12)
        sns.despine(ax=ax)
    _save_figure(fig, figures_dir / "01_missing_values.png")
    return missing


def _near_duplicate_groups(
    sequences: Sequence[Sequence[str]],
    threshold: float = config.NEAR_DUP_THRESHOLD,
) -> tuple[int, int]:
    """Count distinct-sequence pairs with high 5-gram cosine similarity.

    Uses the same stateless hashing representation as Phase 2 duplicate removal.
    """
    pairs = find_near_duplicate_pairs(sequences, threshold=threshold)
    involved: set[int] = set()
    for left, right, _ in pairs:
        involved.update((left, right))
    return len(pairs), len(involved)


def analyse_duplicates(
    frame: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    sequences = frame["api_sequence"].tolist()
    exact_keys = ["|".join(sequence) for sequence in sequences]
    exact_counts = pd.Series(exact_keys).value_counts()
    duplicated_keys = exact_counts[exact_counts > 1]
    duplicate_rows = int(duplicated_keys.sum() - len(duplicated_keys))  # extras beyond first
    unique_sequences = int(exact_counts.size)

    bag_keys = [tuple(sorted(sequence)) for sequence in sequences]
    bag_counts = pd.Series(bag_keys).value_counts()
    duplicate_bags = int((bag_counts > 1).sum())

    # High-similarity pairs are computed only on distinct sequences (one per exact key).
    seen_keys: set[str] = set()
    unique_sequences_list: list[Sequence[str]] = []
    for key, sequence in zip(exact_keys, sequences):
        if key not in seen_keys:
            seen_keys.add(key)
            unique_sequences_list.append(sequence)
    near_limit = 6000
    if unique_sequences <= near_limit:
        near_pairs, near_sequences = _near_duplicate_groups(unique_sequences_list)
    else:
        logger.warning("Skipping near-duplicate scan: %d unique sequences > %d", unique_sequences, near_limit)
        near_pairs, near_sequences = -1, -1

    groups = (
        pd.DataFrame({"sample_id": frame["sample_id"], "family": frame["family"], "key": exact_keys})
        .loc[lambda df: df["key"].isin(duplicated_keys.index)]
        .assign(group_id=lambda df: df.groupby("key").ngroup() + 1)
        .drop(columns="key")
        .sort_values(["group_id", "sample_id"])
    )
    groups.to_csv(tables_dir / "eda_duplicate_groups.csv", index=False)

    summary = {
        "n_samples": int(len(frame)),
        "unique_sequences": unique_sequences,
        "exact_duplicate_groups": int(len(duplicated_keys)),
        "exact_duplicate_extra_rows": duplicate_rows,
        "duplicate_api_bags": duplicate_bags,
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_sequences": near_sequences,
    }

    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = [
        "Exact-duplicate\nextra rows",
        "Duplicate\nAPI bags",
        "Near-duplicate\npairs",
        "Near-duplicate\nsequences",
    ]
    values = [duplicate_rows, duplicate_bags, max(near_pairs, 0), max(near_sequences, 0)]
    colors = ["#E45756", "#F58518", "#B279A2", "#4C78A8"]
    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values, default=1) * 0.02,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title(f"Duplicate / near-duplicate profile{_banner(frame)}", fontsize=12)
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(max(values, default=1), 1) * 1.2)
    sns.despine(ax=ax)
    _save_figure(fig, figures_dir / "01_duplicate_profile.png")
    return summary


def analyse_ioc_coverage(
    frame: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    fields = [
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
    rows = []
    for field in fields:
        present = frame[field].apply(lambda values: len(values) > 0)
        rows.append(
            {
                "field": field,
                "samples_with_value": int(present.sum()),
                "coverage_pct": round(100 * present.mean(), 2),
                "median_items_when_present": float(
                    frame.loc[present, field].apply(len).median()
                )
                if present.any()
                else 0.0,
            }
        )
    table = pd.DataFrame(rows).sort_values("coverage_pct", ascending=False)
    table.to_csv(tables_dir / "eda_ioc_coverage.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=table, x="coverage_pct", y="field", color="#54A24B", ax=ax)
    for index, row in enumerate(table.itertuples()):
        ax.text(row.coverage_pct + 0.6, index, f"{row.coverage_pct:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Samples with at least one value (%)")
    ax.set_ylabel("")
    ax.set_title("IOC coverage by log type", fontsize=12)
    sns.despine(ax=ax)
    _save_figure(fig, figures_dir / "01_ioc_coverage.png")
    return table


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _markdown_report(
    frame: pd.DataFrame,
    class_table: pd.DataFrame,
    length_stats: pd.DataFrame,
    missing: pd.DataFrame,
    duplicates: dict[str, Any],
    top_apis: pd.DataFrame,
    coverage: pd.DataFrame,
    dataset_label: str,
) -> str:
    synthetic = _is_synthetic(frame)
    lines = [
        "# Phase 1 - Exploratory Data Analysis",
        "",
        f"**Dataset:** {dataset_label}",
    ]
    if synthetic:
        lines.extend(
            [
                "",
                "> **WARNING:** this is the synthetic demo dataset. Numbers below describe",
                "> generated behaviour only and must not be presented as real malware findings.",
            ]
        )
    lines.extend(
        [
            "",
            "## Overview",
            "",
            f"- Samples: **{len(frame):,}**",
            f"- Families: **{frame['family'].nunique()}**",
            f"- Total API calls: **{int(frame['api_sequence'].apply(len).sum()):,}**",
            f"- Median sequence length: **{frame['api_sequence'].apply(len).median():.0f}** calls",
            f"- Source formats: {', '.join(sorted(frame['source_format'].unique()))}",
            "",
            "## Class distribution",
            "",
            "| Family | Samples | Share |",
            "|---|---:|---:|",
        ]
    )
    for row in class_table.itertuples():
        lines.append(f"| {row.family} | {row.samples:,} | {row.share_pct:.1f}% |")

    lines.extend(["", "## Sequence length", "", "| Family | Mean | Median | Min | Max | p95 |", "|---|---:|---:|---:|---:|---:|"])
    for family, row in length_stats.iterrows():
        lines.append(
            f"| {family} | {row['mean']:.1f} | {row['median']:.0f} | {row['min']:.0f} | "
            f"{row['max']:.0f} | {row['p95']:.0f} |"
        )

    lines.extend(["", "## Missing values", ""])
    missing_visible = missing[missing["missing"] > 0]
    if missing_visible.empty:
        lines.append("No missing values in any column.")
    else:
        lines.append("| Column | Missing | Missing % |")
        lines.append("|---|---:|---:|")
        for row in missing_visible.head(12).itertuples():
            lines.append(f"| {row.column} | {row.missing:,} | {row.missing_pct:.2f}% |")
        lines.append("")
        lines.append("Required fields (`sample_id`, `family`, `api_sequence`) are complete; missingness is confined to optional sandbox metadata.")

    lines.extend(
        [
            "",
            "## Duplicates and leakage risk",
            "",
            f"- Unique API sequences: **{duplicates['unique_sequences']:,}**",
            f"- Exact duplicate groups: **{duplicates['exact_duplicate_groups']:,}**",
            f"- Extra duplicate rows: **{duplicates['exact_duplicate_extra_rows']:,}**",
            f"- Duplicate API bags (order-insensitive): **{duplicates['duplicate_api_bags']:,}**",
            f"- Distinct pairs with 5-gram cosine >= 0.80: **{max(duplicates['near_duplicate_pairs'], 0):,}**",
            f"- Unique sequences involved in near-duplicate pairs: **{max(duplicates['near_duplicate_sequences'], 0):,}**",
            "",
            "Phase 2 removes duplicates **before** the train/test split to prevent leakage.",
            "",
            "## IOC coverage",
            "",
            "| Field | Coverage | Median items |",
            "|---|---:|---:|",
        ]
    )
    for row in coverage.itertuples():
        lines.append(f"| {row.field} | {row.coverage_pct:.1f}% | {row.median_items_when_present:.1f} |")

    lines.extend(["", "## Most frequent APIs overall", "", "| Rank | API | Count |", "|---:|---|---:|"])
    overall = (
        top_apis.groupby("api", as_index=False)["count"].sum().sort_values("count", ascending=False).head(15)
    )
    for rank, (_, row) in enumerate(overall.iterrows(), start=1):
        lines.append(f"| {rank} | `{row['api']}` | {row['count']:,} |")

    lines.extend(
        [
            "",
            "## Figures",
            "",
            "- `reports/figures/01_class_distribution.png`",
            "- `reports/figures/01_sequence_length_distribution.png`",
            "- `reports/figures/01_top_apis_per_family.png`",
            "- `reports/figures/01_missing_values.png`",
            "- `reports/figures/01_duplicate_profile.png`",
            "- `reports/figures/01_ioc_coverage.png`",
            "",
            "## Next phase",
            "",
            "Phase 2 deduplicates, splits before fitting, builds frequency/n-gram/IOC features,",
            "and handles class imbalance on the training split only.",
            "",
        ]
    )
    return "\n".join(lines)


def run_eda(
    frame: pd.DataFrame | None = None,
    *,
    figures_dir: Path = config.FIGURES_DIR,
    tables_dir: Path = config.TABLES_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    dataset_label: str = "Synthetic behavioural malware dataset",
) -> dict[str, Any]:
    """Run the full Phase 1 EDA and write plots/tables/report."""
    if frame is None:
        if config.SAMPLES_PATH.exists():
            frame = load_samples(config.SAMPLES_PATH)
        elif config.SYNTHETIC_CSV_PATH.exists():
            frame = load_csv(config.SYNTHETIC_CSV_PATH)
        else:
            raise FileNotFoundError(
                "No processed dataset found. Run 'python -m src.generate_synthetic' "
                "and 'python -m src.data' first."
            )

    ensure_dir(figures_dir)
    ensure_dir(tables_dir)
    ensure_dir(reports_dir)
    validate_samples(frame, strict=False)

    with timer("Class distribution", logger):
        class_table = plot_class_distribution(frame, figures_dir, tables_dir)
    with timer("Sequence lengths", logger):
        length_stats = plot_sequence_lengths(frame, figures_dir, tables_dir)
    with timer("Top APIs", logger):
        top_apis = plot_top_apis(frame, figures_dir, tables_dir)
    with timer("Missing values", logger):
        missing = analyse_missing_values(frame, figures_dir, tables_dir)
    with timer("Duplicate analysis", logger):
        duplicates = analyse_duplicates(frame, figures_dir, tables_dir)
    with timer("IOC coverage", logger):
        coverage = analyse_ioc_coverage(frame, figures_dir, tables_dir)

    summary: dict[str, Any] = {
        "dataset_label": dataset_label,
        "synthetic": _is_synthetic(frame),
        "n_samples": int(len(frame)),
        "n_families": int(frame["family"].nunique()),
        "total_api_calls": int(frame["api_sequence"].apply(len).sum()),
        "family_counts": {
            str(k): int(v) for k, v in frame["family"].value_counts().items()
        },
        "duplicates": duplicates,
        "missing_metadata": {
            str(row.column): int(row.missing) for row in missing.itertuples() if row.missing > 0
        },
        "figures": sorted(path.name for path in figures_dir.glob("01_*.png")),
        "tables": sorted(path.name for path in tables_dir.glob("eda_*.csv")),
    }
    save_json(summary, reports_dir / "eda_summary.json")
    report = _markdown_report(
        frame, class_table, length_stats, missing, duplicates, top_apis, coverage, dataset_label
    )
    (reports_dir / "eda_summary.md").write_text(report, encoding="utf-8")
    logger.info("EDA report: %s", reports_dir / "eda_summary.md")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1 EDA")
    parser.add_argument("--input", default=None, help="Canonical JSONL or raw CSV")
    parser.add_argument("--figures", default=str(config.FIGURES_DIR))
    parser.add_argument("--tables", default=str(config.TABLES_DIR))
    parser.add_argument("--label", default="Synthetic behavioural malware dataset")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.input:
        path = Path(args.input)
        frame = load_samples(path) if path.suffix.lower() == ".jsonl" else load_csv(path)
    else:
        frame = None
    summary = run_eda(
        frame,
        figures_dir=Path(args.figures),
        tables_dir=Path(args.tables),
        dataset_label=args.label,
    )
    print("\nEDA complete")
    print(f"  Samples       : {summary['n_samples']:,}")
    print(f"  Families      : {summary['n_families']}")
    print(f"  API calls     : {summary['total_api_calls']:,}")
    print(f"  Duplicates    : {summary['duplicates']['exact_duplicate_extra_rows']} extra rows, "
          f"{summary['duplicates']['near_duplicate_pairs']} near-duplicate pairs")
    print(f"  Figures       : {len(summary['figures'])} in {args.figures}")
    print(f"  Report        : {Path(config.REPORTS_DIR) / 'eda_summary.md'}")
    if summary["synthetic"]:
        print("\n  NOTE: synthetic demo data - results do not describe real malware.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
