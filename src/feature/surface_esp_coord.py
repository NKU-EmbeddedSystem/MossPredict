"""Surface electrostatic potential (ESP) feature extractors for coordination regions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BaseSurfaceESPCoordFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting surface ESP features from coordination regions.

    This class loads ESP statistics by Fe atom from a CSV file based on
    complex_id and fe_idx, and provides the data to derived classes for
    extracting specific features.

    Attributes:
        csv_path: Path to the CSV file containing ESP statistics by Fe
        esp_dict: Dictionary mapping (complex_id, fe_idx) to ESP data
    """

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/esp_coord/surface_statistics_by_fe.csv"

    def __init__(self, data_loader):
        super().__init__(data_loader)

        self.csv_path = Path(self.CSV_PATH)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"ESP coordination statistics file not found: {self.csv_path}")

        # Load the CSV data once and create an index for fast lookup
        self._load_esp_data()

    def _load_esp_data(self):
        """Load ESP data from CSV and create an index for fast lookup."""
        self.esp_df = pd.read_csv(self.csv_path)

        # Create a lookup dictionary: (complex_id, fe_idx) -> row data
        self.esp_dict: Dict[Tuple[str, int], Dict[str, float]] = {}

        for _, row in self.esp_df.iterrows():
            complex_id = str(row['complex_id'])
            fe_idx = int(row['fe_idx'])

            # Store all ESP-related values, converting NaN to 0.0
            data = {}
            for col in self.esp_df.columns:
                if col not in ['complex_id', 'fe_idx']:
                    value = row[col]
                    # Handle missing values (NaN or empty string)
                    if pd.isna(value) or value == '':
                        data[col] = 0.0
                    else:
                        data[col] = float(value)

            self.esp_dict[(complex_id, fe_idx)] = data

    def _get_fe_idx(self, data_idx: int) -> int:
        """Extract Fe index from data loader."""
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features")
        return int(fe_idx)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract ESP features for a single data sample.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted ESP features
        """
        # Get molecule_id from data_loader
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        # Extract molecule_id by removing the last part (fe_idx)
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Get the specific columns needed for this extractor
        feature_values = self._get_feature_values(molecule_id, fe_idx)

        return np.asarray(feature_values, dtype=float)

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """Get feature values for a specific complex and Fe atom.

        This method should be overridden by derived classes.

        Args:
            complex_id: The complex ID (molecule_id)
            fe_idx: The Fe atom index

        Returns:
            List of feature values (defaults to 0 if not found)
        """
        raise NotImplementedError("Subclasses must implement _get_feature_values")


# ============================================================================
# Overall ESP Feature Extractors (AU units only)
# ============================================================================

class OverallESPCoordAvgFeatureExtractor(BaseSurfaceESPCoordFeatureExtractor):
    """Extract overall average ESP values for coordination region (AU units only)."""

    COLUMN_NAMES = ["overall_average_au"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names([f"coord_{col}" for col in self.COLUMN_NAMES])

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        key = (complex_id, fe_idx)
        if key in self.esp_dict:
            data = self.esp_dict[key]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


class OverallESPCoordVarianceFeatureExtractor(BaseSurfaceESPCoordFeatureExtractor):
    """Extract overall variance of ESP values for coordination region (AU units only)."""

    COLUMN_NAMES = ["overall_variance_au2"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names([f"coord_{col}" for col in self.COLUMN_NAMES])

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        key = (complex_id, fe_idx)
        if key in self.esp_dict:
            data = self.esp_dict[key]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


# ============================================================================
# Positive ESP Feature Extractors (AU units only)
# ============================================================================

class PositiveESPCoordAvgFeatureExtractor(BaseSurfaceESPCoordFeatureExtractor):
    """Extract average ESP values for positive regions in coordination region (AU units only)."""

    COLUMN_NAMES = ["positive_average_au"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names([f"coord_{col}" for col in self.COLUMN_NAMES])

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        key = (complex_id, fe_idx)
        if key in self.esp_dict:
            data = self.esp_dict[key]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


class PositiveESPCoordVarianceFeatureExtractor(BaseSurfaceESPCoordFeatureExtractor):
    """Extract variance of ESP values for positive regions in coordination region (AU units only)."""

    COLUMN_NAMES = ["positive_variance_au2"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names([f"coord_{col}" for col in self.COLUMN_NAMES])

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        key = (complex_id, fe_idx)
        if key in self.esp_dict:
            data = self.esp_dict[key]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


# ============================================================================
# Negative ESP Feature Extractors (AU units only)
# ============================================================================

class NegativeESPCoordAvgFeatureExtractor(BaseSurfaceESPCoordFeatureExtractor):
    """Extract average ESP values for negative regions in coordination region (AU units only)."""

    COLUMN_NAMES = ["negative_average_au"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names([f"coord_{col}" for col in self.COLUMN_NAMES])

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        key = (complex_id, fe_idx)
        if key in self.esp_dict:
            data = self.esp_dict[key]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


class NegativeESPCoordVarianceFeatureExtractor(BaseSurfaceESPCoordFeatureExtractor):
    """Extract variance of ESP values for negative regions in coordination region (AU units only)."""

    COLUMN_NAMES = ["negative_variance_au2"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names([f"coord_{col}" for col in self.COLUMN_NAMES])

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        key = (complex_id, fe_idx)
        if key in self.esp_dict:
            data = self.esp_dict[key]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)
