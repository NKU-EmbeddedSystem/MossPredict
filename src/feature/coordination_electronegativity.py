"""Electronegativity-based coordination feature extractors."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from rdkit import Chem

from .base import BaseFeatureExtractor
from .feature_utils.get_coordination_info_v2 import get_coordination_info_v2

ENV_VAR_NAME = "ELECTRONEGATIVITY_MENDELEEV_CSV"
DEFAULT_EN_CSV = (
    Path(__file__).resolve().parents[2]
    / "dataset"
    / "mb-dataset"
    / "feature_ref_data"
    / "electronegativity_mendeleev.csv"
)
print(DEFAULT_EN_CSV)


def _normalize_symbol(symbol: Optional[str]) -> str:
    if not symbol:
        return ""
    trimmed = symbol.strip()
    if not trimmed:
        return ""
    if len(trimmed) == 1:
        return trimmed.upper()
    return trimmed[0].upper() + trimmed[1:].lower()


def _unique_sorted(items: Iterable[int]) -> List[int]:
    return sorted({int(item) for item in items})


def resolve_electronegativity_csv_path(csv_path: Optional[Path | str] = None) -> Path:
    """Return a valid path to the electronegativity reference CSV."""
    if csv_path:
        path = Path(csv_path).expanduser().resolve()
        if path.exists():
            return path
        raise FileNotFoundError(f"Electronegativity CSV not found: {path}")

    env_value = os.getenv(ENV_VAR_NAME)
    if env_value:
        path = Path(env_value).expanduser()
        if path.exists():
            return path

    if DEFAULT_EN_CSV.exists():
        print(DEFAULT_EN_CSV)
        return DEFAULT_EN_CSV

    raise FileNotFoundError(
        "Cannot locate `electronegativity_mendeleev.csv`. Provide `csv_path` "
        "or set the ELECTRONEGATIVITY_MENDELEEV_CSV environment variable."
    )


def load_electronegativity_table(
    *,
    scale: str,
    csv_path: Optional[Path | str] = None,
) -> Dict[str, Optional[float]]:
    """Load electronegativity values keyed by element symbol."""
    path = resolve_electronegativity_csv_path(csv_path)
    table: Dict[str, Optional[float]] = {}

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if scale not in fieldnames:
            raise ValueError(
                f"Scale `{scale}` not in {path}. Available scales: "
                f"{[col for col in fieldnames if col.startswith('en_')]}"
            )

        for row in reader:
            symbol = _normalize_symbol(row.get("symbol"))
            if not symbol:
                continue
            value = row.get(scale)
            if value is None or value.strip() == "":
                table[symbol] = None
            else:
                table[symbol] = float(value)

    return table


def list_electronegativity_scales(csv_path: Optional[Path | str] = None) -> List[str]:
    """Return all available electronegativity column names from the CSV."""
    path = resolve_electronegativity_csv_path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [col for col in (reader.fieldnames or []) if col.startswith("en_")]


class _CoordinationElectronegativityBase(BaseFeatureExtractor):
    """Common logic shared across all coordination electronegativity extractors."""

    SCALE: str = ""

    def __init__(
        self,
        data_loader,
        *,
        csv_path: Optional[Path | str] = None,
    ):
        if not self.SCALE:
            raise ValueError("SCALE must be defined on subclasses.")
        super().__init__(data_loader)
        self.scale = self.SCALE
        self.csv_path = csv_path
        self._en_table = load_electronegativity_table(scale=self.scale, csv_path=csv_path)

    def _get_fe_idx(self, data_idx: int) -> int:
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)

    def _collect_electronegativity(
        self,
        struct_path: Optional[str],
        fe_idx: int,
    ) -> Tuple[List[float], int]:
        """Collect electronegativity values and count missing data."""
        if not struct_path:
            return [], 0

        try:
            records = get_coordination_info_v2(struct_path)
        except Exception as exc:
            print(f"Warning: failed to evaluate coordination info for {struct_path}: {exc}")
            return [], 0

        record = next(
            (
                rec
                for rec in (records or [])
                if int(rec.get("fe_index", -1)) == fe_idx
            ),
            None,
        )
        if not record:
            return [], 0

        values: List[float] = []
        missing = 0

        for neighbor in record.get("sigma_neighbors", []) or []:
            symbol = _normalize_symbol(neighbor.get("element"))
            en = self._en_table.get(symbol)
            if en is None:
                missing += 1
            else:
                values.append(en)

        pi_atom_indices: List[int] = []
        for ligand in record.get("pi_ligands", []) or []:
            pi_atom_indices.extend(int(idx) for idx in ligand.get("atoms", []) or [])

        if pi_atom_indices:
            mol = Chem.MolFromMolFile(struct_path, removeHs=False, sanitize=False)
            if mol is None:
                print(f"Warning: failed to parse MOL file for pi atoms: {struct_path}")
            else:
                for idx1 in _unique_sorted(pi_atom_indices):
                    try:
                        element = mol.GetAtomWithIdx(int(idx1) - 1).GetSymbol()
                    except (IndexError, ValueError):
                        missing += 1
                        continue
                    en = self._en_table.get(_normalize_symbol(element))
                    if en is None:
                        missing += 1
                    else:
                        values.append(en)

        return values, missing


class _CoordinationElectronegativitySingleStatBase(_CoordinationElectronegativityBase):
    """Base class for single-value statistics."""

    FEATURE_SUFFIX: str = ""

    def __init__(
        self,
        data_loader,
        *,
        csv_path: Optional[Path | str] = None,
    ):
        if not self.FEATURE_SUFFIX:
            raise ValueError("FEATURE_SUFFIX must be defined on subclasses.")
        super().__init__(data_loader, csv_path=csv_path)
        self._set_feature_names([f"{self.scale}_{self.FEATURE_SUFFIX}"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        values, missing = self._collect_electronegativity(struct_path, fe_idx)
        value = self._compute_stat(values, missing)
        return np.asarray([value], dtype=float)

    def _compute_stat(self, values: List[float], missing: int) -> float:
        raise NotImplementedError("Subclasses must implement _compute_stat.")


class _CoordinationElectronegativityMeanBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "mean"

    def _compute_stat(self, values: List[float], _: int) -> float:
        if not values:
            return 0.0
        return float(np.mean(values))


class _CoordinationElectronegativityStdBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "std"

    def _compute_stat(self, values: List[float], _: int) -> float:
        if not values:
            return 0.0
        return float(np.std(values, ddof=0))


class _CoordinationElectronegativityMinBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "min"

    def _compute_stat(self, values: List[float], _: int) -> float:
        if not values:
            return 0.0
        return float(np.min(values))


class _CoordinationElectronegativityMaxBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "max"

    def _compute_stat(self, values: List[float], _: int) -> float:
        if not values:
            return 0.0
        return float(np.max(values))


class _CoordinationElectronegativitySumBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "sum"

    def _compute_stat(self, values: List[float], _: int) -> float:
        if not values:
            return 0.0
        return float(np.sum(values))


class _CoordinationElectronegativityCountBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "count"

    def _compute_stat(self, values: List[float], _: int) -> float:
        return float(len(values))


class _CoordinationElectronegativityMissingBase(_CoordinationElectronegativitySingleStatBase):
    FEATURE_SUFFIX = "missing"

    def _compute_stat(self, _: List[float], missing: int) -> float:
        return float(missing)


class _CoordinationElectronegativitySummaryBase(_CoordinationElectronegativityBase):
    """Base class returning all statistics at once."""

    STAT_NAMES = ("mean", "std", "min", "max", "sum", "count", "missing")

    def __init__(
        self,
        data_loader,
        *,
        csv_path: Optional[Path | str] = None,
    ):
        super().__init__(data_loader, csv_path=csv_path)
        self._set_feature_names([f"{self.scale}_{stat}" for stat in self.STAT_NAMES])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        stats = self._compute_stats_from_struct(struct_path, fe_idx)
        return np.asarray(stats, dtype=float)

    def _compute_stats_from_struct(
        self,
        struct_path: Optional[str],
        fe_idx: int,
    ) -> List[float]:
        default = self._zero_stats()
        values, missing = self._collect_electronegativity(struct_path, fe_idx)
        if not values and missing == 0:
            return default
        return self._compute_stats(values, missing)

    def _compute_stats(self, values: List[float], missing: int) -> List[float]:
        if not values:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(missing)]

        arr = np.asarray(values, dtype=float)
        return [
            float(arr.mean()),
            float(arr.std(ddof=0)),
            float(arr.min()),
            float(arr.max()),
            float(arr.sum()),
            float(arr.size),
            float(missing),
        ]

    def _zero_stats(self) -> List[float]:
        return [0.0] * len(self.STAT_NAMES)


_STAT_BASES: Tuple[Tuple[str, type], ...] = (
    ("Mean", _CoordinationElectronegativityMeanBase),
    ("Std", _CoordinationElectronegativityStdBase),
    ("Min", _CoordinationElectronegativityMinBase),
    ("Max", _CoordinationElectronegativityMaxBase),
    ("Sum", _CoordinationElectronegativitySumBase),
    ("Count", _CoordinationElectronegativityCountBase),
    ("Missing", _CoordinationElectronegativityMissingBase),
    ("Summary", _CoordinationElectronegativitySummaryBase),
)

_SCALE_CLASS_SUFFIXES: Dict[str, str] = {
    "en_allen": "Allen",
    "en_ghosh": "Ghosh",
    "en_gunnarsson_lundqvist": "GunnarssonLundqvist",
    "en_miedema": "Miedema",
    "en_pauling": "Pauling",
    "en_robles_bartolotti": "RoblesBartolotti",
}


def _register_scale_specific_classes() -> None:
    module_globals = globals()
    exported_names: List[str] = []
    for scale, suffix in _SCALE_CLASS_SUFFIXES.items():
        for stat_name, base_cls in _STAT_BASES:
            class_name = f"CoordinationElectronegativity{suffix}{stat_name}"
            doc_stat = "summary statistics" if stat_name == "Summary" else stat_name.lower()
            docstring = (
                f"{doc_stat.capitalize()} of coordination-atom electronegativity "
                f"on the `{scale}` scale."
            )
            new_class = type(
                class_name,
                (base_cls,),
                {
                    "SCALE": scale,
                    "__doc__": docstring,
                    "__module__": __name__,  # Fix pickle serialization
                },
            )
            module_globals[class_name] = new_class
            exported_names.append(class_name)
    module_globals["__all__"] = sorted(
        [
            "load_electronegativity_table",
            "list_electronegativity_scales",
            "resolve_electronegativity_csv_path",
            *exported_names,
        ]
    )


_register_scale_specific_classes()
