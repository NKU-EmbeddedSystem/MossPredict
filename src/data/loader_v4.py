"""Data loader for Version 4 dataset."""

import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Set

from .base import BaseDataLoader
from src.utils.path import get_project_root


class V4DataLoader(BaseDataLoader):
    """Data loader for the V4 dataset.

    Use ``struct_source`` to select DFT, UMA, or XTB structures.
    Summary JSON files use ``{compound_id}_{fe_idx}`` as the sample key.

    Supported modes:
    - 'all': All compounds (single + multi-Fe)
    - 'all_low': Low-temperature compounds (T <= 100 K, single + multi-Fe)
    - 'single': Single-Fe compounds only
    - 'multi': Multi-Fe compounds only
    - 'mol': Pure Fe compounds only (no other transition metals), SP target only
    """

    MODE_SUFFIX_MAP = {
        "all": "all",
        "all_low": "all_low",
        "single": "single",
        "multi": "multi",
        "mol": "mol",
    }

    # Modes that restrict available prediction targets
    MODE_TARGET_RESTRICTIONS = {
        "mol": {"SP"},  # mol mode only supports SP target
    }

    # Valid sp_parity values
    VALID_SP_PARITY = {"all", "odd", "even"}

    # Mapping from struct_source to JSON field name
    STRUCT_SOURCE_KEY_MAP = {
        "dft": "struct_path_mol_dft",
        "uma": "struct_path_mol_uma",
        "xtb": "struct_path_mol_xtb",
    }

    VALID_STRUCT_SOURCES = {"dft", "uma", "xtb"}

    def __init__(
        self,
        data_dir: str,
        mode: Literal["all", "all_low", "single", "multi", "mol"] = "all",
        struct_source: Literal["dft", "uma", "xtb"] = "dft",
        unique_compound_only: bool = False,
        sp_parity: Literal["all", "odd", "even"] = "all",
    ):
        """Initialize the V4 data loader.

        Args:
            data_dir: Dataset root directory containing the summary JSON.
            mode: Data mode - 'all', 'all_low', 'single', 'multi', or 'mol'.
                  'all_low' contains low-temperature compounds (T <= 100 K)
                  from both single-Fe and multi-Fe compounds.
                  'mol' mode contains pure Fe compounds only (no other
                  transition metals) and only supports SP as prediction target.
            struct_source: Structure source - 'dft', 'uma', or 'xtb'.
            unique_compound_only: If True, keep only one entry per
                compound_id (drop additional fe_idx variants).
            sp_parity: SP parity filter, only effective in 'mol' mode.
                  'all': No filtering (default)
                  'odd': Only compounds with odd SP values (1, 3, 5, ...)
                  'even': Only compounds with even SP values (2, 4, 6, ...)
        """
        super().__init__(data_dir)
        self.mode = mode
        self.struct_source = struct_source
        self.unique_compound_only = unique_compound_only
        self.sp_parity = sp_parity

        if mode not in self.MODE_SUFFIX_MAP:
            raise ValueError(
                f"Invalid mode '{mode}'. "
                f"Must be one of: {list(self.MODE_SUFFIX_MAP.keys())}"
            )

        if struct_source not in self.VALID_STRUCT_SOURCES:
            raise ValueError(
                f"Invalid struct_source '{struct_source}'. "
                f"Must be one of: {list(self.VALID_STRUCT_SOURCES)}"
            )

        if sp_parity not in self.VALID_SP_PARITY:
            raise ValueError(
                f"Invalid sp_parity '{sp_parity}'. "
                f"Must be one of: {list(self.VALID_SP_PARITY)}"
            )

        if sp_parity != "all" and mode != "mol":
            raise ValueError(
                f"sp_parity filter ('{sp_parity}') is only supported in "
                f"'mol' mode, but current mode is '{mode}'"
            )

        suffix = self.MODE_SUFFIX_MAP[mode]
        summary_filename = f"Summary_Data_V4_{suffix}.json"
        self.summary_file = self.data_dir / summary_filename

        if not self.summary_file.exists():
            raise FileNotFoundError(
                f"Summary file not found: {self.summary_file}"
            )

        self._load_all_data()

    def _load_all_data(self):
        with self.summary_file.open("r", encoding="utf-8") as handle:
            data: Dict[str, Dict[str, Any]] = json.load(handle)

        struct_key = self.STRUCT_SOURCE_KEY_MAP[self.struct_source]
        seen_compounds = set()

        for compound_id, compound_data in data.items():
            base_compound_id = self._extract_base_compound_id(compound_id)

            if self.unique_compound_only and base_compound_id in seen_compounds:
                continue

            # Apply sp_parity filter in mol mode
            if self.sp_parity != "all":
                sp_value = compound_data.get("SP")
                if not self._passes_sp_parity_filter(sp_value):
                    continue

            if self.unique_compound_only:
                seen_compounds.add(base_compound_id)

            meta = {"compound_id": compound_id, **compound_data}
            self.meta_data.append(meta)

            features = {
                "T": compound_data.get("T"),
                "IS": compound_data.get("IS"),
                "QS": compound_data.get("QS"),
                "OS": compound_data.get("OS"),
                "SP": compound_data.get("SP"),
                "SPFE": compound_data.get("SPFE"),
                "fe_idx": compound_data.get("fe_idx"),
            }
            self.feature.append(features)

            struct_path = compound_data.get(struct_key)
            if struct_path:
                struct_path = self._resolve_struct_path(struct_path)
            self.struct_path.append(struct_path)

    def _resolve_struct_path(self, path_str: str) -> str:
        """Convert structure path to absolute form relative to project root."""
        path_obj = Path(path_str)

        if path_obj.is_absolute():
            raise ValueError(
                f"Expected relative path from project root, "
                f"got absolute path: {path_str}"
            )

        if not path_str.startswith("dataset/"):
            raise ValueError(
                f"Path must start with 'dataset/', got: {path_str}"
            )

        project_root = get_project_root()
        return str(project_root / path_obj)

    @staticmethod
    def _extract_base_compound_id(compound_id: str) -> str:
        """Strip the trailing fe_idx suffix (e.g., '123_0' -> '123')."""
        base_id, _, _ = compound_id.rpartition("_")
        return base_id or compound_id

    def _passes_sp_parity_filter(self, sp_value: Any) -> bool:
        """Check if SP value passes the parity filter."""
        if self.sp_parity == "all":
            return True

        if sp_value is None:
            return False

        try:
            sp_int = int(float(sp_value))
        except (TypeError, ValueError):
            return False

        is_odd = sp_int % 2 == 1
        if self.sp_parity == "odd":
            return is_odd
        else:  # "even"
            return not is_odd

    def get_supported_targets(self) -> Optional[Set[str]]:
        """Get the set of supported prediction targets for current mode.

        Returns:
            Set of supported target names, or None if all targets are supported.
        """
        return self.MODE_TARGET_RESTRICTIONS.get(self.mode)

    def is_target_supported(self, target: str) -> bool:
        """Check if a prediction target is supported in current mode."""
        restrictions = self.get_supported_targets()
        if restrictions is None:
            return True
        return target in restrictions

    def validate_target(self, target: str) -> None:
        """Validate that a target is supported in current mode.

        Raises:
            ValueError: If target is not supported in current mode.
        """
        if not self.is_target_supported(target):
            supported = self.get_supported_targets()
            raise ValueError(
                f"Target '{target}' is not supported in '{self.mode}' mode. "
                f"Supported targets: {supported}"
            )
