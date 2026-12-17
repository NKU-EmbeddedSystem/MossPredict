"""Feature extractors for CSM (continuous symmetry measure) metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .base import BaseFeatureExtractor
from ..utils.path import get_project_root


class BaseCSMFeatureExtractor(BaseFeatureExtractor):
    """Shared logic for extracting CSM metrics from the reference CSV."""

    STRUCT_SOURCE_TO_SUBGROUP = {
        "dft": "DFT_optd_mol",
        "uma": "UMA_S_1p1_optd_mol",
        "xtb": "XTB_optd_mol",
        "xrd": "XRD_mol",
    }

    PATH_TOKEN_TO_SUBGROUP = (
        ("dft_optd_mol", "DFT_optd_mol"),
        ("uma_s_1p1_optd_mol", "UMA_S_1p1_optd_mol"),
        ("xtb_optd_mol", "XTB_optd_mol"),
        ("xrd_mol", "XRD_mol"),
    )

    def __init__(
        self,
        data_loader,
        category: str,
        csv_path: Optional[str | Path] = None,
        missing_value: float = float("nan"),
    ):
        super().__init__(data_loader)
        self.category = category.lower()
        self.csv_path = (
            Path(csv_path).expanduser().resolve()
            if csv_path is not None
            else self._resolve_default_csv_path()
        )
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"CSM metrics CSV '{self.csv_path}' not found. "
                "Provide a valid --csv-path or ensure the auto-selected file "
                "exists under dataset/mb-dataset/csm."
            )

        self.missing_value = missing_value
        self._set_feature_names([f"csm_{self.category}"])
        self.metrics = self._load_metrics()

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        if not struct_path:
            return np.array([self.missing_value], dtype=float)

        struct_stem = self._normalize_identifier(Path(struct_path).stem)
        value = self.metrics.get(struct_stem, self.missing_value)
        return np.array([value], dtype=float)

    def _load_metrics(self) -> dict[str, float]:
        df = pd.read_csv(self.csv_path)
        if df.empty or not list(df.columns):
            raise ValueError(f"No data found in {self.csv_path}")

        name_col = df.columns[0]
        value_col = None
        for col in df.columns[1:]:
            if str(col).strip().lower() == self.category:
                value_col = col
                break

        if value_col is None:
            raise ValueError(
                f"Column '{self.category}' not found in {self.csv_path}"
            )

        metrics: dict[str, float] = {}
        names = df[name_col].astype(str).str.strip()
        values = pd.to_numeric(df[value_col], errors="coerce")

        for struct_name, value in zip(names, values):
            if not struct_name or np.isnan(value):
                continue
            struct_stem = self._normalize_identifier(struct_name)
            metrics[struct_stem] = float(value)

        return metrics

    def _resolve_default_csv_path(self) -> Path:
        project_root = get_project_root()
        csm_dir = project_root / "dataset" / "mb-dataset" / "csm"
        subgroup = self._resolve_struct_subgroup()
        return csm_dir / f"csm_metrics_{subgroup}.csv"

    def _resolve_struct_subgroup(self) -> str:
        source = getattr(self.data_loader, "struct_source", None)
        if source is not None:
            subgroup = self.STRUCT_SOURCE_TO_SUBGROUP.get(str(source).strip().lower())
            if subgroup is not None:
                return subgroup

        for raw_path in getattr(self.data_loader, "struct_path", []):
            if not raw_path:
                continue
            normalized = str(raw_path).replace("\\", "/").lower()
            for token, subgroup in self.PATH_TOKEN_TO_SUBGROUP:
                if f"/{token}/" in normalized:
                    return subgroup

        raise ValueError(
            "Unable to infer CSM subgroup from data_loader. "
            "Expected data_loader.struct_source in {dft, uma, xtb, xrd} "
            "or struct_path containing one of "
            "{DFT_optd_mol, UMA_S_1p1_optd_mol, XTB_optd_mol, XRD_mol}. "
            "You can also provide csv_path explicitly."
        )

    @staticmethod
    def _normalize_identifier(name: str) -> str:
        lowered = name.lower()
        for suffix in (".mol", ".xyz"):
            if lowered.endswith(suffix):
                return name[: -len(suffix)]
        return name


class CSMC2FeatureExtractor(BaseCSMFeatureExtractor):
    """Extract CSM value for the C2 symmetry."""

    def __init__(self, data_loader, csv_path: Optional[str | Path] = None):
        super().__init__(data_loader, category="c2", csv_path=csv_path)


class CSMC4FeatureExtractor(BaseCSMFeatureExtractor):
    """Extract CSM value for the C4 symmetry."""

    def __init__(self, data_loader, csv_path: Optional[str | Path] = None):
        super().__init__(data_loader, category="c4", csv_path=csv_path)


class CSMC6FeatureExtractor(BaseCSMFeatureExtractor):
    """Extract CSM value for the C6 symmetry."""

    def __init__(self, data_loader, csv_path: Optional[str | Path] = None):
        super().__init__(data_loader, category="c6", csv_path=csv_path)


class CSMCiFeatureExtractor(BaseCSMFeatureExtractor):
    """Extract CSM value for the Ci symmetry."""

    def __init__(self, data_loader, csv_path: Optional[str | Path] = None):
        super().__init__(data_loader, category="ci", csv_path=csv_path)
