"""Spin and oxidation state feature extraction from loader metadata."""

from __future__ import annotations

from typing import Final, List

import numpy as np

from .base import BaseFeatureExtractor


SPIN_OXIDATION_FEATURE_NAMES: Final[List[str]] = [
    "spin_oxidation_SP",
    "spin_oxidation_SPFE",
    "spin_oxidation_OS",
]

SPIN_OXIDATION_SP_FEATURE_NAMES: Final[List[str]] = ["spin_oxidation_SP"]
SPIN_OXIDATION_SPFE_FEATURE_NAMES: Final[List[str]] = ["spin_oxidation_SPFE"]
SPIN_OXIDATION_OS_FEATURE_NAMES: Final[List[str]] = ["spin_oxidation_OS"]


class SpinOxidationFeatureExtractor(BaseFeatureExtractor):
    """Extract spin and oxidation state (SP, SPFE, OS) directly from the data loader."""

    def __init__(self, data_loader):
        """Initialize extractor with predefined feature names."""
        super().__init__(data_loader)
        self._set_feature_names(SPIN_OXIDATION_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Read SP, SPFE, OS values from the data loader entry."""
        entry = self.data_loader.feature[data_idx]
        spin_quantum_number = _safe_value(entry, "SP", 0.0)
        spin_per_fe = _safe_value(entry, "SPFE", 0.0)
        oxidation_state = _safe_value(entry, "OS", 0.0)

        return np.array(
            [spin_quantum_number, spin_per_fe, oxidation_state],
            dtype=float,
        )


class SpinFeatureExtractor(BaseFeatureExtractor):
    """Extract spin quantum number (SP) from the data loader."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(SPIN_OXIDATION_SP_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        entry = self.data_loader.feature[data_idx]
        spin_quantum_number = _safe_value(entry, "SP", 0.0)
        return np.array([spin_quantum_number], dtype=float)


class SpinPerFeFeatureExtractor(BaseFeatureExtractor):
    """Extract spin per Fe (SPFE) from the data loader."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(SPIN_OXIDATION_SPFE_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        entry = self.data_loader.feature[data_idx]
        spin_per_fe = _safe_value(entry, "SPFE", 0.0)
        return np.array([spin_per_fe], dtype=float)


class OxidationStateFeatureExtractor(BaseFeatureExtractor):
    """Extract oxidation state (OS) from the data loader."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(SPIN_OXIDATION_OS_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        entry = self.data_loader.feature[data_idx]
        oxidation_state = _safe_value(entry, "OS", 0.0)
        return np.array([oxidation_state], dtype=float)


def _safe_value(entry, key: str, default: float) -> float:
    raw_value = entry.get(key, default)
    if raw_value is None:
        return float(default)
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return float(default)
