"""Surface electrostatic potential (ESP) feature extractors."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BaseSurfaceESPFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting surface electrostatic potential features from CSV.

    This class loads ESP statistics from a CSV file based on molecule_id
    and provides the data to derived classes for extracting specific features.

    Attributes:
        csv_path: Path to the CSV file containing ESP statistics
        esp_dict: Dictionary mapping molecule_id to ESP data
    """

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/surfaceesp_mpi/esp_statistics.csv"

    def __init__(self, data_loader):
        super().__init__(data_loader)

        self.csv_path = Path(self.CSV_PATH)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"ESP statistics file not found: {self.csv_path}")

        # Load the CSV data once and create an index for fast lookup
        self._load_esp_data()

    def _load_esp_data(self):
        """Load ESP data from CSV and create an index for fast lookup."""
        self.esp_df = pd.read_csv(self.csv_path)

        # Create a lookup dictionary: molecule_id -> row data
        self.esp_dict: Dict[str, Dict[str, float]] = {}

        for _, row in self.esp_df.iterrows():
            molecule_id = str(row['molecule_id'])
            # Store all ESP-related values, converting NaN to 0.0
            data = {}
            for col in self.esp_df.columns:
                if col not in ['molecule_id', 'filename']:
                    value = row[col]
                    # Handle missing values (NaN or empty string)
                    if pd.isna(value) or value == '':
                        data[col] = 0.0
                    else:
                        data[col] = float(value)
            self.esp_dict[molecule_id] = data

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract ESP features for a single data sample.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted ESP features
        """
        # Get molecule_id from data_loader
        compound_id = self.data_loader.get_compound_ids(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        # Extract molecule_id by removing the last part (fe_idx)
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Get the specific columns needed for this extractor
        feature_values = self._get_feature_values(molecule_id)


        return np.asarray(feature_values, dtype=float)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """Get feature values for a specific molecule.

        This method should be overridden by derived classes.

        Args:
            molecule_id: The molecule ID

        Returns:
            List of feature values (defaults to 0 if not found)
        """
        raise NotImplementedError("Subclasses must implement _get_feature_values")


# ============================================================================
# Overall ESP Feature Extractors
# ============================================================================

class OverallESPAvgFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract overall average ESP values (all surface points)."""

    COLUMN_NAMES = ["overall_avg_au", "overall_avg_kcal_mol"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


class OverallESPVarianceFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract overall variance of ESP values (all surface points)."""

    COLUMN_NAMES = ["overall_variance_au2", "overall_variance_kcal_mol2"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


# ============================================================================
# Positive ESP Feature Extractors
# ============================================================================

class PositiveESPAvgFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract average ESP values for positive regions."""

    COLUMN_NAMES = ["positive_avg_au", "positive_avg_kcal_mol"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


class PositiveESPVarianceFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract variance of ESP values for positive regions."""

    COLUMN_NAMES = ["positive_variance_au2", "positive_variance_kcal_mol2"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


# ============================================================================
# Negative ESP Feature Extractors
# ============================================================================

class NegativeESPAvgFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract average ESP values for negative regions."""

    COLUMN_NAMES = ["negative_avg_au", "negative_avg_kcal_mol"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


class NegativeESPVarianceFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract variance of ESP values for negative regions."""

    COLUMN_NAMES = ["negative_variance_au2", "negative_variance_kcal_mol2"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)


# ============================================================================
# Charge Balance Feature Extractor
# ============================================================================

class ChargeBalanceFeatureExtractor(BaseSurfaceESPFeatureExtractor):
    """Extract charge balance feature."""

    COLUMN_NAMES = ["balance_of_charges"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.COLUMN_NAMES)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        if molecule_id in self.esp_dict:
            data = self.esp_dict[molecule_id]
            return [data.get(col, 0.0) for col in self.COLUMN_NAMES]
        return [0.0] * len(self.COLUMN_NAMES)
