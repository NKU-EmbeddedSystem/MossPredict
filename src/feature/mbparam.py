"""Mössbauer parameter feature extraction from loader metadata."""

from __future__ import annotations

from typing import Final, List

import numpy as np

from .base import BaseFeatureExtractor


MBPARAM_FEATURE_NAMES: Final[List[str]] = [
    "mbparam_T",
    "mbparam_IS",
    "mbparam_QS",
]

MBPARAM_IS_FEATURE_NAMES: Final[List[str]] = ["mbparam_IS"]
MBPARAM_QS_FEATURE_NAMES: Final[List[str]] = ["mbparam_QS"]


class MBParamFeatureExtractor(BaseFeatureExtractor):
    """Extract Mössbauer parameters (T, IS, QS) directly from the data loader."""

    def __init__(self, data_loader):
        """Initialize extractor with predefined feature names."""
        super().__init__(data_loader)
        self._set_feature_names(MBPARAM_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Read T, IS, QS values from the data loader entry."""
        entry = self.data_loader.feature[data_idx]
        temperature = _safe_value(entry, "T", 298.0)
        isomer_shift = _safe_value(entry, "IS", 0.0)
        quadrupole_splitting = _safe_value(entry, "QS", 0.0)

        return np.array(
            [temperature, isomer_shift, quadrupole_splitting],
            dtype=float,
        )


class MBParamISFeatureExtractor(BaseFeatureExtractor):
    """Extract Mössbauer isomer shift (IS) from the data loader."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(MBPARAM_IS_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        entry = self.data_loader.feature[data_idx]
        isomer_shift = _safe_value(entry, "IS", 0.0)
        return np.array([isomer_shift], dtype=float)


class MBParamQSFeatureExtractor(BaseFeatureExtractor):
    """Extract Mössbauer quadrupole splitting (QS) from the data loader."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(MBPARAM_QS_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        entry = self.data_loader.feature[data_idx]
        quadrupole_splitting = _safe_value(entry, "QS", 0.0)
        return np.array([quadrupole_splitting], dtype=float)


def _safe_value(entry, key: str, default: float) -> float:
    raw_value = entry.get(key, default)
    if raw_value is None:
        return float(default)
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return float(default)
