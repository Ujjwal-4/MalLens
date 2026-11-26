"""Dataset loading and validation.

Supported inputs
----------------
1. CSV with an API **sequence** column (``;``/``|``/`,`/space separated or a JSON list).
2. CSV in **long** format: one API call per row (``sample_id, family, api``), optional
   ``call_index``/``timestamp`` for ordering.
3. CSV in **wide count** format: one row per sample, one numeric column per API.
4. Cuckoo 2.x or CAPE JSON reports (one report per file, or a list of reports).

Everything is normalised to one canonical table with an ordered ``api_sequence``
plus IOC lists. The module only *reads* reports; it never executes samples.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import config
from .api_semantics import (
    FILE_CREATE_APIS,
    FILE_DELETE_APIS,
    FILE_WRITE_APIS,
    INJECTION_APIS,
    REGISTRY_DELETE_APIS,
    REGISTRY_SET_APIS,
    category_for,
)
from .utils import ensure_dir, get_logger, save_json, timer

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------
LIST_COLUMNS: tuple[str, ...] = (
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
)
NUMERIC_COLUMNS: tuple[str, ...] = (
    "sandbox_score",
    "sample_size_bytes",
    "sandbox_duration_sec",
)
CANONICAL_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "family",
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
    "source",
    "source_format",
    "source_file",
    "has_order",
    *NUMERIC_COLUMNS,
)

IOC_FIELD_CANDIDATES: dict[str, tuple[str, ...]] = {
    "created_files": ("created_files", "files_created", "createdfiles"),
    "modified_files": ("modified_files", "files_modified", "modifiedfiles"),
    "deleted_files": ("deleted_files", "files_deleted", "deletedfiles"),
    "registry_keys": ("registry_keys", "reg_keys", "registry", "keys"),
    "registry_deletes": ("registry_deletes", "reg_deletes", "deleted_registry_keys"),
    "dns_queries": ("dns_queries", "dns_requests", "domains", "dns"),
    "http_hosts": ("http_hosts", "http_urls", "urls", "hosts"),
    "ip_addresses": ("ip_addresses", "remote_ips", "ips", "ip"),
    "ports": ("ports", "remote_ports", "dst_ports"),
    "child_processes": ("child_processes", "executed_commands", "children", "processes"),
    "injected_processes": ("injected_processes", "injection_targets"),
}
METADATA_CANDIDATES: dict[str, tuple[str, ...]] = {
    "sandbox_score": ("sandbox_score", "malscore", "threat_score", "score"),
    "sample_size_bytes": ("sample_size_bytes", "file_size", "filesize", "size"),
    "sandbox_duration_sec": ("sandbox_duration_sec", "duration_sec", "duration", "runtime"),
}
LABEL_CANDIDATES: tuple[str, ...] = (
    "family",
    "label",
    "class",
    "malware_family",
    "category",
    "target",
    "type",
)
ID_CANDIDATES: tuple[str, ...] = (
    "sample_id",
    "sample",
    "sha256",
    "md5",
    "file_name",
    "filename",
    "name",
    "id",
)
SEQUENCE_CANDIDATES: tuple[str, ...] = (
    "api_sequence",
    "api_calls",
    "call_sequence",
    "sequence",
    "calls",
)
LONG_API_CANDIDATES: tuple[str, ...] = ("api", "api_name", "function", "winapi", "call")
ORDER_CANDIDATES: tuple[str, ...] = ("call_index", "index", "timestamp", "time")

# Columns that are metadata rather than API names in a wide count matrix.
_WIDE_EXCLUDE = re.compile(
    r"^(family|label|class|malware_family|category|type|sample_id|sample|id|sha256|md5|"
    r"file_name|filename|name|score|malscore|threat_score|size|file_size|filesize|"
    r"duration|duration_sec|runtime|timestamp|call_index|has_order|source|source_format|"
    r"source_file)$"
)

MAX_REPEAT_PER_API = 250
MAX_SEQUENCE_FROM_COUNTS = 5000
_SPLIT_RE = re.compile(r"[;|,\s]+")


class DataValidationError(ValueError):
    """Raised when a dataset cannot be mapped to the canonical schema."""


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------
def _norm(value: Any) -> str:
    """Normalise a column name for tolerant matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def is_missing(value: Any) -> bool:
    """True for None/NaN/list-empty-ish sentinels, without touching lists."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        result = pd.isna(value)
        return bool(result) if isinstance(result, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def normalise_family(value: Any) -> str:
    """Map a label to the configured family vocabulary (unknown labels pass through)."""
    if is_missing(value):
        return "unknown"
    key = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return config.FAMILY_ALIASES.get(key, key)


def parse_sequence(value: Any) -> list[str]:
    """Parse an API sequence from a CSV cell, JSON list, or Python list."""
    if value is None or is_missing(value):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        tokens: list[str] = []
        for item in value:
            if isinstance(item, dict):
                api = item.get("api") or item.get("name") or item.get("function")
                if api:
                    tokens.append(str(api).strip())
            elif item is not None and not is_missing(item):
                tokens.append(str(item).strip())
        return [token for token in tokens if token]

    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parse_sequence(parsed)
        except json.JSONDecodeError:
            pass
    return [token for token in _SPLIT_RE.split(text.strip("[]\"'")) if token]


def parse_list_field(value: Any, cast: type | None = None) -> list[Any]:
    """Parse an IOC list field, preserving order and removing duplicates."""
    items = parse_sequence(value)
    parsed: list[Any] = []
    for item in items:
        if cast is int:
            try:
                number = int(float(str(item)))
            except (TypeError, ValueError):
                continue
            if 0 < number <= 65535:
                parsed.append(number)
        else:
            parsed.append(str(item).strip())
    return _dedupe(parsed)


def _dedupe(values: Iterable[Any]) -> list[Any]:
    """Order-preserving de-duplication."""
    seen: set[Any] = set()
    unique: list[Any] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique


def _as_list(value: Any) -> list[Any]:
    """Coerce a scalar/list/None from a JSON report into a list."""
    if value is None or is_missing(value):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [item for item in value if item is not None and not is_missing(item)]
    return [value]


def _first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and not is_missing(mapping[key]):
            return mapping[key]
    return default


def _to_float(value: Any) -> float:
    try:
        if is_missing(value):
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _find_column(norm_map: Mapping[str, str], candidates: Sequence[str]) -> str | None:
    for candidate in candidates:
        if candidate in norm_map:
            return norm_map[candidate]
    return None


def _empty_record() -> dict[str, Any]:
    record: dict[str, Any] = {column: [] for column in LIST_COLUMNS}
    record.update(
        {
            "sample_id": "",
            "family": "unknown",
            "source": "",
            "source_format": "",
            "source_file": "",
            "has_order": True,
            "sandbox_score": np.nan,
            "sample_size_bytes": np.nan,
            "sandbox_duration_sec": np.nan,
        }
    )
    return record


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise DataValidationError(f"Could not decode CSV file: {path}")


def dataframe_from_csv(
    raw: pd.DataFrame,
    source_name: str = "<memory>",
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """Convert an arbitrary supported CSV dataframe to the canonical schema.

    The function auto-detects *sequence*, *long* and *wide count* layouts.
    """
    if raw.empty:
        raise DataValidationError("CSV contains no rows.")

    frame = raw.copy()
    norm_map: dict[str, str] = {}
    for column in frame.columns:
        norm_map.setdefault(_norm(column), str(column))

    label_col = _find_column(norm_map, LABEL_CANDIDATES)
    if label_col is None:
        raise DataValidationError(
            "No label column found. Expected one of: " + ", ".join(LABEL_CANDIDATES)
        )
    id_col = _find_column(norm_map, ID_CANDIDATES)
    sequence_col = _find_column(norm_map, SEQUENCE_CANDIDATES)
    api_col = _find_column(norm_map, LONG_API_CANDIDATES) if sequence_col is None else None

    records: list[dict[str, Any]]
    if sequence_col is not None:
        records = _records_from_sequence_csv(frame, label_col, id_col, sequence_col, source_name)
        source_format = "sequence_csv"
    elif api_col is not None:
        records = _records_from_long_csv(frame, label_col, id_col, api_col, source_name)
        source_format = "long_csv"
    else:
        records = _records_from_wide_csv(frame, label_col, id_col, source_name)
        source_format = "wide_counts_csv"

    for record in records:
        record["source_format"] = source_format
    result = pd.DataFrame(records)
    result = _finalise(result)
    if validate:
        validate_samples(result, strict=False)
    logger.info(
        "Parsed %s CSV rows as %s -> %d samples",
        source_name,
        source_format,
        len(result),
    )
    return result


def _iocs_from_row(row: pd.Series, norm_map: Mapping[str, str]) -> dict[str, list[Any]]:
    iocs: dict[str, list[Any]] = {}
    for field, candidates in IOC_FIELD_CANDIDATES.items():
        column = _find_column(norm_map, candidates)
        cast = int if field == "ports" else None
        iocs[field] = parse_list_field(row[column], cast=cast) if column else []
    return iocs


def _metadata_from_row(row: pd.Series, norm_map: Mapping[str, str]) -> dict[str, float]:
    return {
        field: _to_float(row[column]) if (column := _find_column(norm_map, candidates)) else np.nan
        for field, candidates in METADATA_CANDIDATES.items()
    }


def _records_from_sequence_csv(
    frame: pd.DataFrame,
    label_col: str,
    id_col: str | None,
    sequence_col: str,
    source_name: str,
) -> list[dict[str, Any]]:
    norm_map = {_norm(column): str(column) for column in frame.columns}
    records: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        record = _empty_record()
        record["sample_id"] = (
            str(row[id_col]).strip() if id_col and not is_missing(row[id_col]) else f"{source_name}-{position:06d}"
        )
        record["family"] = normalise_family(row[label_col])
        record["api_sequence"] = parse_sequence(row[sequence_col])
        record["has_order"] = True
        record["source"] = source_name
        record["source_file"] = source_name
        record.update(_iocs_from_row(row, norm_map))
        record.update(_metadata_from_row(row, norm_map))
        records.append(record)
    return records


def _records_from_long_csv(
    frame: pd.DataFrame,
    label_col: str,
    id_col: str | None,
    api_col: str,
    source_name: str,
) -> list[dict[str, Any]]:
    if id_col is None:
        raise DataValidationError(
            "Long-format CSV needs a sample id column (sample_id, sha256, filename, ...)."
        )
    norm_map = {_norm(column): str(column) for column in frame.columns}
    order_col = _find_column(norm_map, ORDER_CANDIDATES)
    working = frame.copy()
    if order_col is not None:
        working["_sort_key"] = pd.to_numeric(working[order_col], errors="coerce")
        working = working.sort_values([id_col, "_sort_key"], kind="stable")
    else:
        working = working.reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for sample_id, group in working.groupby(id_col, sort=False):
        record = _empty_record()
        record["sample_id"] = str(sample_id).strip()
        record["family"] = normalise_family(group[label_col].iloc[0])
        record["api_sequence"] = [
            str(value).strip()
            for value in group[api_col].tolist()
            if not is_missing(value) and str(value).strip()
        ]
        record["source"] = source_name
        record["source_file"] = source_name
        record["has_order"] = order_col is not None

        # IOC columns are usually constant per sample; merge any per-call values.
        for field, candidates in IOC_FIELD_CANDIDATES.items():
            column = _find_column(norm_map, candidates)
            if column is None:
                continue
            cast = int if field == "ports" else None
            merged: list[Any] = []
            for value in group[column].tolist():
                merged.extend(parse_list_field(value, cast=cast))
            record[field] = _dedupe(merged)

        first = group.iloc[0]
        record.update(_metadata_from_row(first, norm_map))
        records.append(record)
    return records


def _records_from_wide_csv(
    frame: pd.DataFrame,
    label_col: str,
    id_col: str | None,
    source_name: str,
) -> list[dict[str, Any]]:
    excluded = {label_col}
    if id_col:
        excluded.add(id_col)
    for candidates in IOC_FIELD_CANDIDATES.values():
        for candidate in candidates:
            column = next((c for c in frame.columns if _norm(c) == candidate), None)
            if column:
                excluded.add(column)
    for candidates in METADATA_CANDIDATES.values():
        for candidate in candidates:
            column = next((c for c in frame.columns if _norm(c) == candidate), None)
            if column:
                excluded.add(column)

    api_columns = [
        column
        for column in frame.columns
        if column not in excluded
        and not _WIDE_EXCLUDE.match(_norm(column))
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not api_columns:
        raise DataValidationError(
            "Could not detect a sequence column, a long-format api column, or numeric "
            "API-count columns. See src/data.py docstring for accepted layouts."
        )

    logger.info("Wide count matrix detected: %d API columns", len(api_columns))
    records: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        counts = []
        for order, column in enumerate(api_columns):
            value = row[column]
            if is_missing(value):
                continue
            count = int(round(float(value)))
            if count > 0:
                counts.append((str(column), count, order))
        # Deterministic pseudo-order (descending count); n-grams are not meaningful here.
        counts.sort(key=lambda item: (-item[1], item[2]))

        sequence: list[str] = []
        for api, count, _ in counts:
            sequence.extend([api] * min(count, MAX_REPEAT_PER_API))
            if len(sequence) >= MAX_SEQUENCE_FROM_COUNTS:
                break
        sequence = sequence[:MAX_SEQUENCE_FROM_COUNTS]

        record = _empty_record()
        record["sample_id"] = (
            str(row[id_col]).strip() if id_col and not is_missing(row[id_col]) else f"{source_name}-{position:06d}"
        )
        record["family"] = normalise_family(row[label_col])
        record["api_sequence"] = sequence
        record["has_order"] = False
        record["source"] = source_name
        record["source_file"] = source_name
        record.update(_metadata_from_row(row, {_norm(c): str(c) for c in frame.columns}))
        records.append(record)
    return records


def load_csv(path: str | Path, *, validate: bool = True) -> pd.DataFrame:
    """Load a supported CSV file into the canonical schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = _read_csv(path)
    return dataframe_from_csv(frame, source_name=path.name, validate=validate)


# ---------------------------------------------------------------------------
# Cuckoo / CAPE JSON loading
# ---------------------------------------------------------------------------
def _normalise_labels(labels: Mapping[str, Any] | pd.DataFrame | None) -> dict[str, str]:
    if labels is None:
        return {}
    if isinstance(labels, pd.DataFrame):
        frame = labels.copy()
        norm_map = {_norm(column): str(column) for column in frame.columns}
        family_col = _find_column(norm_map, ("family", "label", "class", "malware_family"))
        if family_col is None:
            raise DataValidationError("labels table needs a family/label column")
        key_col = _find_column(norm_map, ("filename", "file", "sample_id", "sha256", "md5", "name"))
        if key_col is None:
            raise DataValidationError("labels table needs a filename/sample_id column")
        return {
            str(row[key_col]).strip(): normalise_family(row[family_col])
            for _, row in frame.iterrows()
            if not is_missing(row[key_col])
        }
    return {str(key).strip(): normalise_family(value) for key, value in labels.items()}


def _labels_from_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return _normalise_labels(_read_csv(path))


def _family_from_filename(path: Path) -> str:
    stem = path.stem
    if "__" in stem:
        candidate = stem.split("__", 1)[0]
        if normalise_family(candidate) in config.FAMILIES:
            return normalise_family(candidate)
    for part in re.split(r"[_\-.]", stem):
        if normalise_family(part) in config.FAMILIES:
            return normalise_family(part)
    parent = normalise_family(path.parent.name)
    return parent if parent in config.FAMILIES else "unknown"


def _label_lookup(
    labels: Mapping[str, str],
    path: Path,
    info: Mapping[str, Any],
    target: Mapping[str, Any],
) -> str:
    keys = [
        str(info.get("id", "")),
        path.stem,
        path.name,
        str(target.get("sha256", "")),
        str(target.get("md5", "")),
    ]
    for key in keys:
        if key and key in labels:
            return labels[key]
    return "unknown"


def _call_arguments(call: Mapping[str, Any]) -> dict[str, Any]:
    arguments = call.get("arguments")
    return arguments if isinstance(arguments, dict) else {}


def _values_with_keys(arguments: Mapping[str, Any], hints: Sequence[str]) -> list[str]:
    values: list[str] = []
    for key, value in arguments.items():
        key_low = str(key).lower()
        if any(hint in key_low for hint in hints) and isinstance(value, (str, int)):
            text = str(value).strip()
            if text and text not in {"0", "0x0"}:
                values.append(text)
    return values


def _record_from_cuckoo(
    report: Mapping[str, Any],
    path: Path,
    labels: Mapping[str, str],
) -> dict[str, Any]:
    info = report.get("info") if isinstance(report.get("info"), dict) else {}
    target = report.get("target") if isinstance(report.get("target"), dict) else {}
    file_info = target.get("file") if isinstance(target.get("file"), dict) else {}
    behavior = report.get("behavior") if isinstance(report.get("behavior"), dict) else {}
    summary = behavior.get("summary") if isinstance(behavior.get("summary"), dict) else {}
    network = report.get("network") if isinstance(report.get("network"), dict) else {}
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}

    record = _empty_record()
    file_name = str(_first(file_info, ("name", "filename"), "") or "").strip()
    file_stem = Path(file_name).stem if file_name else ""
    stem_id = path.stem.split("__", 1)[1] if "__" in path.stem else path.stem
    record["sample_id"] = str(
        file_stem
        or _first(file_info, ("sha256", "md5"), None)
        or stem_id
        or _first(info, ("id", "sample_id"), None)
        or path.stem
    )
    record["family"] = _label_lookup(labels, path, info, file_info)
    if record["family"] == "unknown":
        record["family"] = normalise_family(
            _first(metadata, ("family", "malware_family"))
            or _first(report, ("family",), None)
            or _first(info, ("family", "malware_family"))
            or _family_from_filename(path)
        )
    record["source"] = "cuckoo_json"
    record["source_format"] = "cuckoo_json"
    record["source_file"] = path.name
    record["has_order"] = True
    record["sandbox_score"] = _to_float(_first(info, ("score", "malscore", "threat_score"), np.nan))
    record["sandbox_duration_sec"] = _to_float(_first(info, ("duration", "runtime"), np.nan))
    record["sample_size_bytes"] = _to_float(_first(file_info, ("size", "file_size"), np.nan))

    # ---- API calls -------------------------------------------------------
    parsed_calls: list[tuple[float | None, int, str, Mapping[str, Any]]] = []
    order = 0
    main_names: list[str] = []
    for process in _as_list(behavior.get("processes")):
        if not isinstance(process, dict):
            continue
        process_name = str(
            process.get("process_name") or process.get("name") or process.get("module_path") or ""
        ).strip()
        if process_name and not main_names:
            main_names.append(process_name)
        for call in _as_list(process.get("calls")):
            order += 1
            if not isinstance(call, dict):
                continue
            api = call.get("api") or call.get("name") or call.get("function")
            if not api:
                continue
            api = str(api).strip()
            timestamp = call.get("timestamp")
            ts = _to_float(timestamp) if timestamp is not None else None
            parsed_calls.append((ts if ts is not None and not math.isnan(ts) else None, order, api, call))

    timestamps = [item[0] for item in parsed_calls]
    if timestamps and all(ts is not None for ts in timestamps):
        parsed_calls.sort(key=lambda item: (float(item[0]), item[1]))
    else:
        parsed_calls.sort(key=lambda item: item[1])
    record["api_sequence"] = [item[2] for item in parsed_calls]

    created: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    registry: list[str] = []
    registry_deleted: list[str] = []
    dns: list[str] = []
    ips: list[str] = []
    ports: list[int] = []
    http_hosts: list[str] = []
    child_processes: list[str] = []
    injected: list[str] = []

    for _, _, api, call in parsed_calls:
        arguments = _call_arguments(call)
        category = str(call.get("category") or category_for(api)).lower()
        lowered = api.lower()

        # File paths from arguments; classify by API semantics.
        file_paths = _values_with_keys(
            arguments,
            ("filename", "file_name", "filepath", "file_path", "path", "target"),
        )
        if api in FILE_CREATE_APIS or "createfile" in lowered:
            created.extend(file_paths)
        elif api in FILE_DELETE_APIS or "deletefile" in lowered or "movefile" in lowered:
            deleted.extend(file_paths)
        elif api in FILE_WRITE_APIS or "writefile" in lowered:
            modified.extend(file_paths)
        elif category == "file" and file_paths:
            if "delete" in lowered or "remove" in lowered:
                deleted.extend(file_paths)
            elif "write" in lowered or "set" in lowered:
                modified.extend(file_paths)
            else:
                created.extend(file_paths)

        reg_values = _values_with_keys(arguments, ("regkey", "registry", "keyname", "key_name", "key"))
        if api in REGISTRY_SET_APIS or category == "registry":
            target_list = registry_deleted if api in REGISTRY_DELETE_APIS else registry
            target_list.extend(reg_values)

        if category == "network" or api in {"connect", "send", "recv"}:
            dns.extend(_values_with_keys(arguments, ("hostname", "host", "domain", "server")))
            ips.extend(_values_with_keys(arguments, ("ip", "address")))
            for port_text in _values_with_keys(arguments, ("port",)):
                try:
                    port = int(port_text)
                except ValueError:
                    continue
                if 0 < port <= 65535:
                    ports.append(port)

        if api in INJECTION_APIS:
            targets = _values_with_keys(arguments, ("process", "target", "handle"))
            injected.extend(targets or ["remote_process"])

    # ---- Summary fallbacks ----------------------------------------------
    for path_value in _as_list(summary.get("files")):
        created.append(str(path_value))
    for path_value in _as_list(summary.get("keys")):
        registry.append(str(path_value))
    for command in _as_list(summary.get("executed_commands")):
        child_processes.append(str(command))

    for process in _as_list(behavior.get("processes"))[1:]:
        if isinstance(process, dict):
            name = process.get("process_name") or process.get("name")
            if name:
                child_processes.append(str(name))

    # ---- Network ---------------------------------------------------------
    for entry in _as_list(network.get("dns")):
        if isinstance(entry, dict):
            domain = entry.get("request") or entry.get("domain") or entry.get("name") or entry.get("query")
            if domain:
                dns.append(str(domain))
            for answer in _as_list(entry.get("answers")):
                if isinstance(answer, dict):
                    data = answer.get("data") or answer.get("ip") or answer.get("address")
                    if data:
                        ips.append(str(data))
                else:
                    ips.append(str(answer))
        elif entry:
            dns.append(str(entry))

    for entry in _as_list(network.get("domains")):
        domain = entry.get("domain") if isinstance(entry, dict) else entry
        if domain:
            dns.append(str(domain))

    for entry in _as_list(network.get("hosts")):
        if isinstance(entry, dict):
            ip = entry.get("ip") or entry.get("address")
            if ip:
                ips.append(str(ip))
        elif entry:
            ips.append(str(entry))

    for entry in _as_list(network.get("http")):
        if isinstance(entry, dict):
            host = entry.get("host") or entry.get("domain")
            if host:
                http_hosts.append(str(host))
            uri = entry.get("uri") or entry.get("url")
            if uri:
                http_hosts.append(str(uri))
        elif entry:
            http_hosts.append(str(entry))

    for protocol in ("tcp", "udp"):
        for entry in _as_list(network.get(protocol)):
            if not isinstance(entry, dict):
                continue
            port = entry.get("dport") or entry.get("dst_port") or entry.get("port")
            if port is not None:
                try:
                    port_int = int(port)
                except (TypeError, ValueError):
                    port_int = None
                if port_int and 0 < port_int <= 65535:
                    ports.append(port_int)
            destination = entry.get("dst") or entry.get("destination")
            if isinstance(destination, str) and ":" in destination:
                maybe_port = destination.rsplit(":", 1)[-1]
                if maybe_port.isdigit() and 0 < int(maybe_port) <= 65535:
                    ports.append(int(maybe_port))
                ips.append(destination.rsplit(":", 1)[0])

    record["created_files"] = _dedupe(path for path in created if path)
    record["modified_files"] = _dedupe(path for path in modified if path)
    record["deleted_files"] = _dedupe(path for path in deleted if path)
    record["registry_keys"] = _dedupe(path for path in registry if path)
    record["registry_deletes"] = _dedupe(path for path in registry_deleted if path)
    record["dns_queries"] = _dedupe(domain for domain in dns if domain)
    record["http_hosts"] = _dedupe(host for host in http_hosts if host)
    record["ip_addresses"] = _dedupe(ip for ip in ips if ip)
    record["ports"] = sorted(set(ports))
    record["child_processes"] = _dedupe(command for command in child_processes if command)
    record["injected_processes"] = _dedupe(target for target in injected if target)
    return record


def load_cuckoo_reports(
    source: str | Path | Sequence[str | Path],
    labels: Mapping[str, Any] | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Parse Cuckoo/CAPE JSON reports into the canonical schema.

    ``source`` may be a report file, a directory (recursively searched for
    ``*.json``) or a list of paths. Malformed reports are skipped with a warning.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            paths = sorted(path.rglob("*.json"))
        elif path.is_file():
            paths = [path]
        else:
            raise FileNotFoundError(path)
    else:
        paths = [Path(item) for item in source]

    label_map = _normalise_labels(labels)
    records: list[dict[str, Any]] = []
    skipped = 0
    for path in paths:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                payload = json.load(handle)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Skipping unreadable report %s: %s", path.name, exc)
            skipped += 1
            continue
        reports = payload if isinstance(payload, list) else [payload]
        for report in reports:
            if not isinstance(report, dict):
                skipped += 1
                continue
            try:
                records.append(_record_from_cuckoo(report, path, label_map))
            except Exception as exc:  # defensive: one bad report must not kill the batch
                logger.warning("Skipping malformed report %s: %s", path.name, exc)
                skipped += 1

    if not records:
        raise DataValidationError(f"No usable Cuckoo/CAPE reports found (skipped {skipped}).")

    frame = _finalise(pd.DataFrame(records))
    logger.info("Parsed %d reports (%d skipped)", len(frame), skipped)
    validate_samples(frame, strict=False)
    return frame


# ---------------------------------------------------------------------------
# Canonical table handling
# ---------------------------------------------------------------------------
def _finalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns/dtypes into the canonical schema."""
    result = frame.copy()
    for column in CANONICAL_COLUMNS:
        if column not in result.columns:
            result[column] = [] if column in LIST_COLUMNS else np.nan
    for column in LIST_COLUMNS:
        if column == "api_sequence":
            result[column] = result[column].apply(parse_sequence)
        elif column == "ports":
            result[column] = result[column].apply(lambda value: parse_list_field(value, cast=int))
        else:
            result[column] = result[column].apply(parse_list_field)
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["has_order"] = result["has_order"].astype("boolean").fillna(True).astype(bool)
    result["sample_id"] = result["sample_id"].astype(str)
    result["family"] = result["family"].apply(normalise_family)
    result["source"] = result["source"].fillna("").astype(str)
    result["source_format"] = result["source_format"].fillna("").astype(str)
    result["source_file"] = result["source_file"].fillna("").astype(str)
    return result.loc[:, list(CANONICAL_COLUMNS)].reset_index(drop=True)


def validate_samples(
    frame: pd.DataFrame,
    *,
    strict: bool = False,
    allowed_families: Sequence[str] = config.FAMILIES,
) -> dict[str, Any]:
    """Run structural sanity checks and return a JSON-friendly report."""
    errors: list[str] = []
    warnings: list[str] = []

    if frame.empty:
        errors.append("Dataset is empty.")
    if "family" not in frame.columns:
        errors.append("Missing required column: family")
    if "sample_id" not in frame.columns:
        errors.append("Missing required column: sample_id")

    if errors:
        if strict:
            raise DataValidationError("; ".join(errors))
        return {"n_samples": len(frame), "errors": errors, "warnings": warnings}

    families = frame["family"].astype(str)
    unknown = sorted(set(families) - set(allowed_families))
    if unknown:
        warnings.append(
            "Labels outside the configured family set: " + ", ".join(unknown)
        )
    blank_labels = int((families.str.strip() == "").sum())
    if blank_labels:
        errors.append(f"{blank_labels} rows have a blank family label")

    duplicate_ids = int(frame["sample_id"].duplicated().sum())
    if duplicate_ids:
        errors.append(f"{duplicate_ids} duplicate sample_id values")

    empty_sequences = int(frame["api_sequence"].apply(lambda seq: len(seq) == 0).sum())
    if empty_sequences:
        warnings.append(f"{empty_sequences} samples have an empty API sequence")

    too_short = int(frame["api_sequence"].apply(lambda seq: 0 < len(seq) < 5).sum())
    if too_short:
        warnings.append(f"{too_short} samples have fewer than 5 API calls")

    missing_required = {
        column: int(frame[column].isna().sum())
        for column in ("family", "sample_id")
        if frame[column].isna().any()
    }
    if missing_required:
        errors.append(f"Missing required values: {missing_required}")

    report = {
        "n_samples": int(len(frame)),
        "n_families": int(families.nunique()),
        "family_counts": {str(k): int(v) for k, v in families.value_counts().sort_index().items()},
        "unknown_labels": unknown,
        "blank_labels": blank_labels,
        "duplicate_sample_ids": duplicate_ids,
        "empty_sequences": empty_sequences,
        "short_sequences": too_short,
        "errors": errors,
        "warnings": warnings,
        "source_formats": sorted(frame.get("source_format", pd.Series(dtype=str)).unique().tolist()),
        "has_ordered_sequences": bool(frame.get("has_order", pd.Series([True])).all()),
    }
    for warning in warnings:
        logger.warning(warning)
    for error in errors:
        logger.error(error)
    if errors and strict:
        raise DataValidationError("; ".join(errors))
    return report


def save_samples(frame: pd.DataFrame, path: str | Path = config.SAMPLES_PATH) -> Path:
    """Write the canonical table as JSON Lines (lists preserved)."""
    path = Path(path)
    ensure_dir(path.parent)
    output = _finalise(frame)
    output.to_json(path, orient="records", lines=True, force_ascii=False)
    logger.info("Saved %d samples to %s", len(output), path)
    return path


def load_samples(path: str | Path = config.SAMPLES_PATH) -> pd.DataFrame:
    """Read a canonical JSONL file written by :func:`save_samples`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}. Run Phase 1 first.")
    try:
        frame = pd.read_json(path, lines=True, dtype=False)
    except ValueError as exc:
        raise DataValidationError(
            f"Could not parse {path} as JSONL. Re-run 'python -m src.data'."
        ) from exc
    return _finalise(frame)


def save_manifest(
    frame: pd.DataFrame,
    report: Mapping[str, Any],
    path: str | Path = config.MANIFEST_PATH,
    *,
    synthetic: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write a reproducibility manifest next to the processed dataset."""
    manifest: dict[str, Any] = {
        "dataset": "Malware Classification Through System Behaviour Analysis",
        "phase": 1,
        "synthetic": bool(synthetic),
        "seed": config.RANDOM_SEED,
        "families": list(config.FAMILIES),
        "n_samples": int(len(frame)),
        "source_formats": sorted(frame["source_format"].unique().tolist()),
        "sources": sorted(frame["source"].unique().tolist()),
        "total_api_calls": int(frame["api_sequence"].apply(len).sum()),
        "median_sequence_length": float(frame["api_sequence"].apply(len).median()),
        "validation": dict(report),
    }
    if extra:
        manifest.update(extra)
    return save_json(manifest, Path(path))


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------
def load_dataset(
    source: str | Path,
    fmt: str = "auto",
    *,
    labels: Mapping[str, Any] | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load any supported dataset into the canonical schema.

    Parameters
    ----------
    source:
        CSV file, JSON report, report directory, or JSONL canonical file.
    fmt:
        ``auto``, ``csv``, ``cuckoo`` or ``jsonl``.
    labels:
        Optional filename/sample-id -> family mapping for JSON reports.
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(path)

    fmt = fmt.lower()
    if fmt == "auto":
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".csv":
                fmt = "csv"
            elif suffix == ".jsonl":
                fmt = "jsonl"
            elif suffix == ".json":
                fmt = "cuckoo"
            else:
                raise DataValidationError(f"Unsupported file extension: {suffix}")
        else:
            csv_files = sorted(path.glob("*.csv"))
            json_files = sorted(path.rglob("*.json"))
            if csv_files and json_files:
                logger.warning(
                    "Directory contains both CSV and JSON; using CSV. Pass fmt='cuckoo' "
                    "to parse reports instead."
                )
                fmt = "csv"
            elif csv_files:
                fmt = "csv"
            elif json_files:
                fmt = "cuckoo"
            else:
                raise DataValidationError(f"No CSV or JSON files found under {path}")

    if fmt == "csv":
        if path.is_dir():
            csv_files = sorted(path.glob("*.csv"))
            if not csv_files:
                raise DataValidationError(f"No CSV file in {path}")
            path = csv_files[0]
        return load_csv(path)

    if fmt == "jsonl":
        return load_samples(path)

    if fmt == "cuckoo":
        if labels is None and path.is_dir():
            sidecar = path / "labels.csv"
            if sidecar.exists():
                logger.info("Using sidecar labels: %s", sidecar)
                labels = _labels_from_csv(sidecar)
        return load_cuckoo_reports(path, labels=labels)

    raise ValueError(f"Unknown format: {fmt!r} (expected auto/csv/cuckoo/jsonl)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalise a behavioural malware dataset (CSV or Cuckoo/CAPE JSON)."
    )
    parser.add_argument("--input", required=True, help="CSV/JSON file or directory")
    parser.add_argument(
        "--format",
        default="auto",
        choices=("auto", "csv", "cuckoo", "jsonl"),
        help="Input format (default: auto-detect)",
    )
    parser.add_argument("--labels", default=None, help="Optional labels CSV for JSON reports")
    parser.add_argument("--output", default=str(config.SAMPLES_PATH), help="Output JSONL path")
    parser.add_argument("--strict", action="store_true", help="Fail on structural errors")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    source = Path(args.input)
    labels = _labels_from_csv(Path(args.labels)) if args.labels else None

    with timer("Loading dataset", logger):
        frame = load_dataset(source, fmt=args.format, labels=labels)

    report = validate_samples(frame, strict=args.strict)
    output = save_samples(frame, args.output)
    manifest_path = (
        config.MANIFEST_PATH
        if Path(args.output).resolve() == config.SAMPLES_PATH.resolve()
        else Path(args.output).with_suffix(".manifest.json")
    )
    synthetic = bool(
        frame["source_format"].eq("synthetic").all()
        or "synthetic" in source.name.lower()
        or "synthetic" in str(source).lower()
    )
    save_manifest(frame, report, path=manifest_path, synthetic=synthetic)

    counts = frame["family"].value_counts().reindex(config.FAMILIES).dropna().astype(int)
    print("\nDataset summary")
    print("---------------")
    print(f"Samples       : {len(frame):,}")
    print(f"API calls     : {int(frame['api_sequence'].apply(len).sum()):,}")
    print(f"Source formats: {', '.join(sorted(frame['source_format'].unique()))}")
    print(f"Ordered seqs  : {bool(frame['has_order'].all())}")
    print("\nFamily distribution")
    for family, count in counts.items():
        share = 100.0 * count / len(frame)
        print(f"  {family:<12} {count:>5,}  ({share:5.1f}%)")
    print(f"\nWarnings: {len(report['warnings'])} | Errors: {len(report['errors'])}")
    for message in report["warnings"]:
        print(f"  ! {message}")
    for message in report["errors"]:
        print(f"  x {message}")
    print(f"\nCanonical dataset -> {output}")
    print(f"Manifest          -> {manifest_path}")
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
