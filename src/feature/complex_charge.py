"""Complex net charge feature extraction from dataset metadata CSV."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .base import BaseFeatureExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHARGE_CSV_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "mb-dataset"
    / "Summary_Data_V4_all_charge_compd.csv"
)


def _resolve_csv_path(csv_path: Optional[str]) -> Path:
    path = Path(csv_path) if csv_path else DEFAULT_CHARGE_CSV_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_charge_lookup(csv_path: Path) -> Dict[str, float]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Complex charge CSV file not found: {csv_path}")

    lookup: Dict[str, float] = {}
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        required_columns = {"key", "charge_compd"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Complex charge CSV missing columns {sorted(missing_columns)}: "
                f"{csv_path}"
            )

        for row_number, row in enumerate(reader, start=2):
            key = (row.get("key") or "").strip()
            raw_charge = (row.get("charge_compd") or "").strip()
            if not key:
                raise ValueError(
                    f"Empty key in complex charge CSV at row {row_number}: "
                    f"{csv_path}"
                )
            if not raw_charge:
                raise ValueError(
                    f"Empty charge_compd for key '{key}' in complex charge CSV "
                    f"at row {row_number}: {csv_path}"
                )

            try:
                charge = float(raw_charge)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid charge_compd '{raw_charge}' for key '{key}' "
                    f"in complex charge CSV at row {row_number}: {csv_path}"
                ) from exc

            existing = lookup.get(key)
            if existing is not None and existing != charge:
                raise ValueError(
                    f"Conflicting charge_compd values for key '{key}' in "
                    f"complex charge CSV: {existing} vs {charge}"
                )
            lookup[key] = charge

    return lookup


class ComplexChargeFeatureExtractor(BaseFeatureExtractor):
    """Extract the complex net charge by matching the loader compound key."""

    def __init__(self, data_loader, csv_path: Optional[str] = None):
        super().__init__(data_loader)
        self._csv_path = _resolve_csv_path(csv_path)
        self._lookup = _load_charge_lookup(self._csv_path)
        self._set_feature_names(["complex_charge"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        compound_id = self.data_loader.get_compound_ids(data_idx)
        if compound_id not in self._lookup:
            raise KeyError(
                f"Complex charge missing for compound key '{compound_id}' "
                f"in {self._csv_path}"
            )

        return np.array([self._lookup[compound_id]], dtype=float)
