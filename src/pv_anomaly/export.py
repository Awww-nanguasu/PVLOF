"""Safe, bounded ES-to-Parquet export with local date partitions."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from pv_anomaly.data.es_client import ReadOnlyESClient
from pv_anomaly.settings import ConfigurationError


@dataclass(frozen=True)
class ExportDataset:
    name: str
    index: str
    time_field: str
    sort_fields: list[str]
    output: Path
    fields: list[str]


@dataclass(frozen=True)
class ExportConfig:
    timezone_name: str
    datasets: dict[str, ExportDataset]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExportConfig":
        with Path(path).open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        timezone_name = str(raw.get("timezone", "UTC"))
        try:
            ZoneInfo(timezone_name)
        except Exception as exc:
            raise ConfigurationError(f"Unknown timezone: {timezone_name}") from exc
        datasets: dict[str, ExportDataset] = {}
        for name, item in (raw.get("datasets") or {}).items():
            datasets[name] = ExportDataset(
                name=name,
                index=str(item["index"]),
                time_field=str(item["time_field"]),
                sort_fields=[str(value) for value in item["sort_fields"]],
                output=Path(item["output"]),
                fields=[str(value) for value in item["fields"]],
            )
        if not datasets:
            raise ConfigurationError("Export configuration has no datasets")
        return cls(timezone_name, datasets)


def local_date_range(start: date, end: date, timezone_name: str) -> tuple[str, str]:
    """Convert local, half-open calendar dates to ISO timestamps with offsets."""
    if end <= start:
        raise ValueError("end date must be after start date")
    if (end - start).days > 31:
        raise ValueError("a single export is limited to 31 days")
    zone = ZoneInfo(timezone_name)
    start_dt = datetime.combine(start, time.min, zone)
    end_dt = datetime.combine(end, time.min, zone)
    return start_dt.isoformat(), end_dt.isoformat()


def _preflight_output(dataset: ExportDataset, start: date, end: date) -> None:
    current = start
    while current < end:
        partition = dataset.output / f"date={current.isoformat()}"
        if partition.exists() and any(partition.glob("*.parquet")):
            raise FileExistsError(f"Partition already contains Parquet files: {partition}")
        current += pd.Timedelta(days=1).to_pytimedelta()


def _output_root(dataset: ExportDataset, plant_id: int | None) -> Path:
    """Keep filtered exports separate from the legacy unfiltered layout."""
    if plant_id is None:
        return dataset.output
    return dataset.output / f"plant_id={plant_id}"


def export_dataset(
    client: ReadOnlyESClient,
    dataset: ExportDataset,
    *,
    start_date: date,
    end_date: date,
    timezone_name: str,
    page_size: int = 1000,
    plant_id: int | None = None,
) -> dict[str, Any]:
    """Export one configured dataset and verify its count against Elasticsearch."""
    if plant_id is not None and (
        isinstance(plant_id, bool) or not isinstance(plant_id, int) or plant_id <= 0
    ):
        raise ValueError("plant_id must be a positive integer")
    if plant_id is not None and "plant_id" not in dataset.fields:
        raise ValueError(f"{dataset.name} does not declare plant_id in its fields")
    start, end = local_date_range(start_date, end_date, timezone_name)
    output_root = _output_root(dataset, plant_id)
    output_dataset = ExportDataset(
        name=dataset.name,
        index=dataset.index,
        time_field=dataset.time_field,
        sort_fields=dataset.sort_fields,
        output=output_root,
        fields=dataset.fields,
    )
    _preflight_output(output_dataset, start_date, end_date)
    count_kwargs = {"plant_id": plant_id} if plant_id is not None else {}
    expected = client.count_range(dataset.index, dataset.time_field, start, end, **count_kwargs)
    part_numbers: dict[str, int] = defaultdict(int)
    rows_per_partition: dict[str, int] = defaultdict(int)
    files: list[dict[str, Any]] = []
    keys_seen: set[tuple[Any, ...]] = set()
    exported = 0

    for records in client.iter_range(
        dataset.index,
        time_field=dataset.time_field,
        start=start,
        end=end,
        source_fields=dataset.fields,
        sort_fields=dataset.sort_fields,
        page_size=page_size,
        **count_kwargs,
    ):
        frame = pd.json_normalize(records).reindex(columns=dataset.fields)
        timestamps = pd.to_datetime(frame[dataset.time_field], errors="coerce", utc=True)
        if timestamps.isna().any():
            raise ValueError(f"{dataset.name} contains invalid or missing timestamps")
        frame[dataset.time_field] = timestamps
        keys = frame[dataset.sort_fields].itertuples(index=False, name=None)
        for key in keys:
            if key in keys_seen:
                raise ValueError(f"Duplicate pagination key in {dataset.name}: {key}")
            keys_seen.add(key)
        partition_dates = timestamps.dt.tz_convert(timezone_name).dt.date.astype(str)

        for partition_date, indexes in frame.groupby(partition_dates, sort=True).groups.items():
            partition = output_root / f"date={partition_date}"
            partition.mkdir(parents=True, exist_ok=True)
            part_number = part_numbers[partition_date]
            target = partition / f"part-{part_number:05d}.parquet"
            temporary = partition / f".{target.name}.tmp"
            subset = frame.loc[indexes].reset_index(drop=True)
            subset.to_parquet(temporary, index=False, engine="pyarrow", compression="snappy")
            temporary.replace(target)
            row_count = len(subset)
            files.append({"path": str(target), "rows": row_count})
            rows_per_partition[partition_date] += row_count
            part_numbers[partition_date] += 1
            exported += row_count

    if exported != expected:
        raise RuntimeError(
            f"Count mismatch for {dataset.name}: Elasticsearch={expected}, exported={exported}"
        )
    return {
        "dataset": dataset.name,
        "index": dataset.index,
        "time_field": dataset.time_field,
        "plant_id": plant_id,
        "output": str(output_root),
        "start_inclusive": start,
        "end_exclusive": end,
        "expected_rows": expected,
        "exported_rows": exported,
        "partitions": dict(sorted(rows_per_partition.items())),
        "files": files,
    }


def write_manifest(results: list[dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
