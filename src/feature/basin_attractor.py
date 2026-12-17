"""Feature extractors for 3D space ESP basin attractor minima."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BasinAttractorPoint:
    """Represents a single basin attractor point (minimum).

    Attributes:
        idx: Index of the attractor point
        x: X coordinate
        y: Y coordinate
        z: Z coordinate
        value: ESP value at the attractor point
    """

    idx: int
    x: float
    y: float
    z: float
    value: float

    @classmethod
    def from_dict(cls, data: Dict) -> BasinAttractorPoint:
        """Create a BasinAttractorPoint from a dictionary."""
        return cls(
            idx=int(data["idx"]),
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data["z"]),
            value=float(data["value"]),
        )


@dataclass
class MoleculeBasinAttractors:
    """Represents basin attractor data for a single molecule.

    Attributes:
        molecule_id: ID of the molecule
        minima_list: List of all minimum attractor points
        global_minimum_idx: Index of the global minimum point
    """

    molecule_id: str
    minima_list: List[BasinAttractorPoint]
    global_minimum_idx: int

    @property
    def global_minimum(self) -> Optional[BasinAttractorPoint]:
        """Get the global minimum point from the minima list."""
        for point in self.minima_list:
            if point.idx == self.global_minimum_idx:
                return point
        return None

    @classmethod
    def from_dict(cls, molecule_id: str, data: Dict) -> MoleculeBasinAttractors:
        """Create a MoleculeBasinAttractors from a dictionary.

        Args:
            molecule_id: ID of the molecule
            data: Dictionary containing basin attractor data

        Returns:
            MoleculeBasinAttractors instance
        """
        minima_data = data.get("top_minima", {})

        # Parse minima
        minima_list = [
            BasinAttractorPoint.from_dict(point)
            for point in minima_data.get("attractor_list", [])
        ]

        # Get global minimum index
        global_min = minima_data.get("global_minimum", {})
        global_minimum_idx = int(global_min.get("idx", -1)) if global_min else -1

        return cls(
            molecule_id=molecule_id,
            minima_list=minima_list,
            global_minimum_idx=global_minimum_idx,
        )


class BaseBasinAttractorFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting features from 3D basin attractor minima.

    This class loads basin attractor data (minima) from a JSON file
    and provides access to the data for derived feature extractors.

    Attributes:
        json_path: Path to the JSON file containing basin attractor data
        attractor_dict: Dictionary mapping molecule_id to MoleculeBasinAttractors
    """

    JSON_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/global_minimum/basin_attractors_top5_5.json"

    def __init__(self, data_loader):
        super().__init__(data_loader)

        self.json_path = Path(self.JSON_PATH)
        if not self.json_path.exists():
            raise FileNotFoundError(f"Basin attractor file not found: {self.json_path}")

        # Load the JSON data
        self._load_attractor_data()

    def _load_attractor_data(self):
        """Load basin attractor data from JSON and create an index for fast lookup."""
        with open(self.json_path, 'r') as f:
            raw_data = json.load(f)

        # Create a lookup dictionary: molecule_id -> MoleculeBasinAttractors
        self.attractor_dict: Dict[str, MoleculeBasinAttractors] = {}

        for molecule_id, data in raw_data.items():
            self.attractor_dict[molecule_id] = MoleculeBasinAttractors.from_dict(
                molecule_id, data
            )

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract basin attractor features for a single data sample.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted features
        """
        # Get molecule_id from data_loader
        compound_id = self.data_loader.get_compound_ids(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        # Extract molecule_id by removing the last part (fe_idx)
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Get the specific features for this molecule
        feature_values = self._get_feature_values(molecule_id)

        return np.asarray(feature_values, dtype=float)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """Get feature values for a specific molecule.

        This method should be overridden by derived classes.

        Args:
            molecule_id: The molecule ID

        Returns:
            List of feature values (defaults to zeros if not found)
        """
        raise NotImplementedError("Subclasses must implement _get_feature_values")

    def _get_molecule_attractors(self, molecule_id: str) -> Optional[MoleculeBasinAttractors]:
        """Get the attractor data for a specific molecule.

        Args:
            molecule_id: The molecule ID

        Returns:
            MoleculeBasinAttractors if found, None otherwise
        """
        return self.attractor_dict.get(molecule_id)


# ============================================================================
# Specific Basin Attractor Feature Extractors
# ============================================================================

class BasinAttractorMinimaFeatureExtractor(BaseBasinAttractorFeatureExtractor):
    """Extract features from all basin attractor minima points.

    For each minimum point, extracts: x, y, z, value
    Uses top 5 minima points based on the data file.
    """

    NUM_MINIMA = 5  # Top 5 minima points
    FEATURES_PER_POINT = 4  # x, y, z, value

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: basin_minima_p1_x, basin_minima_p1_y, ..., basin_minima_p5_value
        feature_names = []
        for i in range(1, self.NUM_MINIMA + 1):
            feature_names.extend([
                f"basin_minima_p{i}_x",
                f"basin_minima_p{i}_y",
                f"basin_minima_p{i}_z",
                f"basin_minima_p{i}_value",
            ])
        self._set_feature_names(feature_names)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """Extract all minima point features as a flat vector.

        Args:
            molecule_id: The molecule ID

        Returns:
            Flat list of features: [p1_x, p1_y, p1_z, p1_value,
                                    p2_x, p2_y, p2_z, p2_value, ...]
        """
        attractors = self._get_molecule_attractors(molecule_id)

        features = []

        if attractors is None or not attractors.minima_list:
            # Return zeros if no data found
            return [0.0] * (self.NUM_MINIMA * self.FEATURES_PER_POINT)

        # Extract features from each minimum point
        for i in range(self.NUM_MINIMA):
            if i < len(attractors.minima_list):
                point = attractors.minima_list[i]
                features.extend([
                    point.x,
                    point.y,
                    point.z,
                    point.value,
                ])
            else:
                # Pad with zeros if not enough points
                features.extend([0.0] * self.FEATURES_PER_POINT)
        

        return features


class BasinAttractorMinimaDistanceFeatureExtractor(BaseBasinAttractorFeatureExtractor):
    """Extract distances from Fe atom to all basin attractor minima points.

    For each minimum point, calculates the Euclidean distance from the Fe atom.
    Uses top 5 minima points based on the data file.
    """

    NUM_MINIMA = 5  # Top 5 minima points

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: basin_minima_p1_dist, basin_minima_p2_dist, ..., basin_minima_p5_dist
        feature_names = [f"basin_minima_p{i}_dist" for i in range(1, self.NUM_MINIMA + 1)]
        self._set_feature_names(feature_names)

    def _get_fe_idx(self, data_idx: int) -> int:
        """Extract Fe index from data loader."""
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features")
        return int(fe_idx)

    def _get_fe_coords(self, struct_path: str, fe_idx: int) -> Optional[tuple[float, float, float]]:
        """Get Fe atom coordinates from structure file.

        Args:
            struct_path: Path to the molecular structure file
            fe_idx: Fe atom index (1-based)

        Returns:
            Tuple of (x, y, z) coordinates, or None if failed
        """
        try:
            mol = Chem.MolFromMolFile(struct_path, removeHs=False, sanitize=False)
            if mol is None:
                return None

            # Fe index is 1-based, RDKit uses 0-based indexing
            fe_atom_idx = fe_idx - 1
            if fe_atom_idx < 0 or fe_atom_idx >= mol.GetNumAtoms():
                return None

            conf = mol.GetConformer()
            pos = conf.GetAtomPosition(fe_atom_idx)
            return (pos.x, pos.y, pos.z)

        except Exception as e:
            print(f"Warning: failed to get Fe coordinates from {struct_path}: {e}")
            return None

    def _calculate_distance(
        self,
        fe_coords: tuple[float, float, float],
        point_coords: tuple[float, float, float]
    ) -> float:
        """Calculate Euclidean distance between two points.

        Args:
            fe_coords: (x, y, z) coordinates of Fe atom
            point_coords: (x, y, z) coordinates of the attractor point

        Returns:
            Euclidean distance
        """
        dx = fe_coords[0] - point_coords[0]
        dy = fe_coords[1] - point_coords[1]
        dz = fe_coords[2] - point_coords[2]
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract distances from Fe to all minima points.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of distances
        """
        # Get molecule_id and Fe index
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Get Fe coordinates from structure file
        struct_path = self.data_loader.struct_path[data_idx]
        fe_coords = self._get_fe_coords(struct_path, fe_idx)

        if fe_coords is None:
            # Return zeros if Fe coordinates cannot be obtained
            return np.zeros(self.NUM_MINIMA, dtype=float)

        # Get attractor data
        attractors = self._get_molecule_attractors(molecule_id)

        if attractors is None or not attractors.minima_list:
            # Return zeros if no data found
            return np.zeros(self.NUM_MINIMA, dtype=float)

        # Calculate distances
        distances = []
        for i in range(self.NUM_MINIMA):
            if i < len(attractors.minima_list):
                point = attractors.minima_list[i]
                point_coords = (point.x, point.y, point.z)
                dist = self._calculate_distance(fe_coords, point_coords)
                distances.append(dist)
            else:
                # Pad with zeros if not enough points
                distances.append(0.0)
        

        return np.asarray(distances, dtype=float)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """This method is not used for distance calculation."""
        raise NotImplementedError(
            "BasinAttractorMinimaDistanceFeatureExtractor uses _extract_single directly"
        )
