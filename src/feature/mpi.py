"""Feature extraction utilities for MPI (Molecular Polarity Index)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class MPIFeatureExtractor(BaseFeatureExtractor):
    """Extract MPI (Molecular Polarity Index) features from CSV file.

    This class reads MPI data from a CSV file based on molecule_id
    and provides both eV and kcal/mol values as features.

    Attributes:
        csv_path: Path to the CSV file containing MPI data
        mpi_dict: Dictionary mapping molecule_id to MPI values
    """

    CSV_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/surfaceesp_mpi/mpi_results.csv"
    COLUMN_NAMES = ["mpi_eV", "mpi_kcal_mol"]

    def __init__(self, data_loader):
        super().__init__(data_loader)

        self.csv_path = Path(self.CSV_PATH)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"MPI data file not found: {self.csv_path}")

        # Load the CSV data once and create an index for fast lookup
        self._load_mpi_data()

        # Set feature names
        self._set_feature_names(self.COLUMN_NAMES)

    def _load_mpi_data(self):
        """Load MPI data from CSV and create an index for fast lookup."""
        self.mpi_df = pd.read_csv(self.csv_path)

        # Create a lookup dictionary: molecule_id -> MPI values
        self.mpi_dict: Dict[str, Dict[str, float]] = {}

        for _, row in self.mpi_df.iterrows():
            molecule_id = str(row['molecule_id'])
            # Extract MPI values
            data = {
                'mpi_eV': float(row['mpi_eV']),
                'mpi_kcal_mol': float(row['mpi_kcal_mol'])
            }
            self.mpi_dict[molecule_id] = data

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract MPI features for a single data sample.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted MPI features [mpi_eV, mpi_kcal_mol]
        """
        # Get molecule_id from data_loader
        compound_id = self.data_loader.get_compound_ids(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        # Extract molecule_id by removing the last part (fe_idx)
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Look up the data in the dictionary
        if molecule_id in self.mpi_dict:
            data = self.mpi_dict[molecule_id]
            features = [data['mpi_eV'], data['mpi_kcal_mol']]
        else:
            # If not found, return zeros
            features = [0.0, 0.0]
        

        return np.asarray(features, dtype=float)
