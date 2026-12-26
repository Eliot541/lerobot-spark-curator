"""Dataset selection shared by download, schema inspection and Silver ETL."""

from __future__ import annotations

from typing import Any


def select_dataset_names(datasets: dict[str, dict[str, Any]], requested: str | None) -> list[str]:
    """Use the baseline by default and allow explicit selection of optional datasets."""
    if not requested:
        return [name for name, spec in datasets.items() if spec.get("include_by_default", True)]

    names = list(dict.fromkeys(key.strip() for key in requested.split(",") if key.strip()))
    unknown = [name for name in names if name not in datasets]
    if unknown:
        raise KeyError(f"Unknown dataset keys: {unknown}. Available: {list(datasets)}")
    return names
