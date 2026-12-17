"""Feature extraction utilities for multipole moments (dipole, quadrupole, octupole)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BaseMultipoleFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting multipole moments from CSV files.

    This class provides common functionality for reading multipole data from CSV files
    based on molecule_id and fe_index.

    Attributes:
        csv_path: Path to the CSV file containing multipole data
        column_names: List of column names to extract from the CSV
        prefix: Prefix to add to feature names to distinguish between different modes
    """

    # Subclasses should override these
    CSV_PATH: Optional[str] = None
    COLUMN_NAMES: List[str] = []
    PREFIX: str = ""  # Subclasses should override this to add a prefix

    def __init__(self, data_loader):
        super().__init__(data_loader)
        if self.CSV_PATH is None:
            raise ValueError(f"{self.__class__.__name__} must define CSV_PATH")
        if not self.PREFIX:
            raise ValueError(f"{self.__class__.__name__} must define PREFIX")

        self.csv_path = Path(self.CSV_PATH)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Multipole data file not found: {self.csv_path}")

        # Load the CSV data once and create an index for fast lookup
        self._load_multipole_data()

        # Set feature names with prefix
        prefixed_names = [f"{self.PREFIX}_{col}" for col in self.COLUMN_NAMES]
        self._set_feature_names(prefixed_names)

    def _load_multipole_data(self):
        """Load multipole data from CSV and create an index for fast lookup."""
        self.multipole_df = pd.read_csv(self.csv_path)

        # Create a lookup dictionary: (molecule_id, fe_index) -> row data
        self.multipole_dict: Dict[tuple, Dict[str, float]] = {}

        for _, row in self.multipole_df.iterrows():
            key = (str(row['molecule_id']), int(row['fe_index']))
            # Extract only the columns we need
            data = {col: float(row[col]) for col in self.COLUMN_NAMES}
            self.multipole_dict[key] = data

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract multipole features for a single data sample.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted multipole features for this sample
        """
        # Get molecule_id and fe_index from data_loader
        compound_id = self.data_loader.get_compound_ids(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        parts = compound_id.split('_')
        # Keep molecule_id as string since it may contain non-integer values like "2230_0.5"
        molecule_id = '_'.join(parts[:-1])  # Everything except the last part is molecule_id

        # Get fe_idx from feature data
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError(f"fe_idx missing from data loader features for compound {compound_id}")
        fe_idx = int(fe_idx)

        # Look up the data in the dictionary
        key = (molecule_id, fe_idx)
        if key in self.multipole_dict:
            data = self.multipole_dict[key]
            features = [data[col] for col in self.COLUMN_NAMES]
        else:
            # If not found, return zeros
            features = [0.0] * len(self.COLUMN_NAMES)

        return np.asarray(features, dtype=float)


# ============================================================================
# Dipole Moment Feature Extractors
# ============================================================================

class DipoleFeatureExtractor(BaseMultipoleFeatureExtractor):
    """Base class for extracting dipole moment features.

    Extracts dipole_x_au, dipole_y_au, dipole_z_au, dipole_magnitude_au.
    """

    COLUMN_NAMES = [
        "dipole_x_au",
        "dipole_y_au",
        "dipole_z_au",
        "dipole_magnitude_au"
    ]


class FeOnlyDipoleFeatureExtractor(DipoleFeatureExtractor):
    """Extract dipole moments for Fe atoms only."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/fe_only_multipole_data.csv"
    PREFIX = "fe_only_dipole"


class FeCoordDipoleFeatureExtractor(DipoleFeatureExtractor):
    """Extract dipole moments for Fe + coordinating atoms."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/fe_coord_multipole_data.csv"
    PREFIX = "fe_coord_dipole"


class MoleculeDipoleFeatureExtractor(DipoleFeatureExtractor):
    """Extract dipole moments for the entire molecule."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/all_atoms_multipole_data.csv"
    PREFIX = "molecule_dipole"


class LigandOnlyDipoleFeatureExtractor(DipoleFeatureExtractor):
    """Extract dipole moments for ligand atoms (excluding Fe)."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/coord_only_multipole_data.csv"
    PREFIX = "ligand_only_dipole"


# ============================================================================
# Quadrupole Moment Feature Extractors
# ============================================================================

class QuadrupoleFeatureExtractor(BaseMultipoleFeatureExtractor):
    """Base class for extracting quadrupole moment features.

    Extracts Q_2_0, Q_2_-1, Q_2_1, Q_2_-2, Q_2_2, Q_2_magnitude (6 components).
    """

    COLUMN_NAMES = [
        "Q_2_0",
        "Q_2_-1",
        "Q_2_1",
        "Q_2_-2",
        "Q_2_2",
        "Q_2_magnitude"
    ]


class FeOnlyQuadrupoleFeatureExtractor(QuadrupoleFeatureExtractor):
    """Extract quadrupole moments for Fe atoms only."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/fe_only_multipole_data.csv"
    PREFIX = "fe_only_quadrupole"


class FeCoordQuadrupoleFeatureExtractor(QuadrupoleFeatureExtractor):
    """Extract quadrupole moments for Fe + coordinating atoms."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/fe_coord_multipole_data.csv"
    PREFIX = "fe_coord_quadrupole"


class MoleculeQuadrupoleFeatureExtractor(QuadrupoleFeatureExtractor):
    """Extract quadrupole moments for the entire molecule."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/all_atoms_multipole_data.csv"
    PREFIX = "molecule_quadrupole"


class LigandOnlyQuadrupoleFeatureExtractor(QuadrupoleFeatureExtractor):
    """Extract quadrupole moments for ligand atoms (excluding Fe)."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/coord_only_multipole_data.csv"
    PREFIX = "ligand_only_quadrupole"


# ============================================================================
# Octupole Moment Feature Extractors
# ============================================================================

class OctupoleFeatureExtractor(BaseMultipoleFeatureExtractor):
    """Base class for extracting octupole moment features.

    Extracts Q_3_0, Q_3_-1, Q_3_1, Q_3_-2, Q_3_2, Q_3_-3, Q_3_3, Q_3_magnitude (8 components).
    """

    COLUMN_NAMES = [
        "Q_3_0",
        "Q_3_-1",
        "Q_3_1",
        "Q_3_-2",
        "Q_3_2",
        "Q_3_-3",
        "Q_3_3",
        "Q_3_magnitude"
    ]


class FeOnlyOctupoleFeatureExtractor(OctupoleFeatureExtractor):
    """Extract octupole moments for Fe atoms only."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/fe_only_multipole_data.csv"
    PREFIX = "fe_only_octupole"


class FeCoordOctupoleFeatureExtractor(OctupoleFeatureExtractor):
    """Extract octupole moments for Fe + coordinating atoms."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/fe_coord_multipole_data.csv"
    PREFIX = "fe_coord_octupole"


class MoleculeOctupoleFeatureExtractor(OctupoleFeatureExtractor):
    """Extract octupole moments for the entire molecule."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/all_atoms_multipole_data.csv"
    PREFIX = "molecule_octupole"


class LigandOnlyOctupoleFeatureExtractor(OctupoleFeatureExtractor):
    """Extract octupole moments for ligand atoms (excluding Fe)."""

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/multipole/coord_only_multipole_data.csv"
    PREFIX = "ligand_only_octupole"
