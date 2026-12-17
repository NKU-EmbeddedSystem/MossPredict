"""Feature extractors for surface electrostatic potential extrema (maxima and minima)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ESPExtremaPoint:
    """Represents a single ESP extremum point (maximum or minimum).

    Attributes:
        idx: Index of the extremum point
        au: ESP value in atomic units
        eV: ESP value in electron volts
        kcal_mol: ESP value in kcal/mol
        x: X coordinate
        y: Y coordinate
        z: Z coordinate
    """

    idx: int
    au: float
    eV: float
    kcal_mol: float
    x: float
    y: float
    z: float

    @classmethod
    def from_dict(cls, data: Dict) -> ESPExtremaPoint:
        """Create an ESPExtremaPoint from a dictionary."""
        return cls(
            idx=int(data["idx"]),
            au=float(data["au"]),
            eV=float(data["eV"]),
            kcal_mol=float(data["kcal_mol"]),
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data["z"]),
        )


@dataclass
class MoleculeESPExtrema:
    """Represents ESP extrema data for a single molecule.

    Attributes:
        molecule_id: ID of the molecule
        global_maximum_idx: Index of the global maximum point
        maxima_list: List of all maximum points
        global_minimum_idx: Index of the global minimum point
        minima_list: List of all minimum points
    """

    molecule_id: str
    global_maximum_idx: int
    maxima_list: List[ESPExtremaPoint]
    global_minimum_idx: int
    minima_list: List[ESPExtremaPoint]

    @property
    def global_maximum(self) -> Optional[ESPExtremaPoint]:
        """Get the global maximum point from the maxima list."""
        for point in self.maxima_list:
            if point.idx == self.global_maximum_idx:
                return point
        return None

    @property
    def global_minimum(self) -> Optional[ESPExtremaPoint]:
        """Get the global minimum point from the minima list."""
        for point in self.minima_list:
            if point.idx == self.global_minimum_idx:
                return point
        return None

    @classmethod
    def from_dict(cls, molecule_id: str, data: Dict) -> MoleculeESPExtrema:
        """Create a MoleculeESPExtrema from a dictionary.

        Args:
            molecule_id: ID of the molecule
            data: Dictionary containing maxima and minima data

        Returns:
            MoleculeESPExtrema instance
        """
        maxima_data = data.get("maxima", {})
        minima_data = data.get("minima", {})

        # Parse maxima
        maxima_list = [
            ESPExtremaPoint.from_dict(point)
            for point in maxima_data.get("extrema_list", [])
        ]

        # Parse minima
        minima_list = [
            ESPExtremaPoint.from_dict(point)
            for point in minima_data.get("extrema_list", [])
        ]

        return cls(
            molecule_id=molecule_id,
            global_maximum_idx=int(maxima_data.get("global_maximum_idx", -1)),
            maxima_list=maxima_list,
            global_minimum_idx=int(minima_data.get("global_minimum_idx", -1)),
            minima_list=minima_list,
        )


class BaseESPExtremaFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting features from ESP extrema data.

    This class loads ESP extrema data (maxima and minima) from a JSON file
    and provides access to the data for derived feature extractors.

    Attributes:
        json_path: Path to the JSON file containing ESP extrema data
        extrema_dict: Dictionary mapping molecule_id to MoleculeESPExtrema
    """

    JSON_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/surfaceesp_mpi/esp_extrema_top6_4.json"

    def __init__(self, data_loader):
        super().__init__(data_loader)

        self.json_path = Path(self.JSON_PATH)
        if not self.json_path.exists():
            raise FileNotFoundError(f"ESP extrema file not found: {self.json_path}")

        # Load the JSON data
        self._load_extrema_data()

    def _load_extrema_data(self):
        """Load ESP extrema data from JSON and create an index for fast lookup."""
        with open(self.json_path, 'r') as f:
            raw_data = json.load(f)

        # Create a lookup dictionary: molecule_id -> MoleculeESPExtrema
        self.extrema_dict: Dict[str, MoleculeESPExtrema] = {}

        for molecule_id, data in raw_data.items():
            self.extrema_dict[molecule_id] = MoleculeESPExtrema.from_dict(
                molecule_id, data
            )

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract ESP extrema features for a single data sample.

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

    def _get_molecule_extrema(self, molecule_id: str) -> Optional[MoleculeESPExtrema]:
        """Get the extrema data for a specific molecule.

        Args:
            molecule_id: The molecule ID

        Returns:
            MoleculeESPExtrema if found, None otherwise
        """
        return self.extrema_dict.get(molecule_id)


# ============================================================================
# Specific ESP Extrema Feature Extractors
# ============================================================================

class ESPMaximaFeatureExtractor(BaseESPExtremaFeatureExtractor):
    """Extract features from all ESP maxima points.

    For each maximum point, extracts: x, y, z, au, eV, kcal_mol
    Assumes top 6 maxima points based on the data file.
    """

    NUM_MAXIMA = 6  # Top 6 maxima points
    FEATURES_PER_POINT = 6  # x, y, z, au, eV, kcal_mol

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: maxima_p1_x, maxima_p1_y, ..., maxima_p6_kcal_mol
        feature_names = []
        for i in range(1, self.NUM_MAXIMA + 1):
            feature_names.extend([
                f"maxima_p{i}_x",
                f"maxima_p{i}_y",
                f"maxima_p{i}_z",
                f"maxima_p{i}_au",
                f"maxima_p{i}_eV",
                f"maxima_p{i}_kcal_mol",
            ])
        self._set_feature_names(feature_names)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """Extract all maxima point features as a flat vector.

        Args:
            molecule_id: The molecule ID

        Returns:
            Flat list of features: [p1_x, p1_y, p1_z, p1_au, p1_eV, p1_kcal_mol,
                                    p2_x, p2_y, p2_z, p2_au, p2_eV, p2_kcal_mol, ...]
        """
        extrema = self._get_molecule_extrema(molecule_id)

        features = []

        if extrema is None or not extrema.maxima_list:
            # Return zeros if no data found
            return [0.0] * (self.NUM_MAXIMA * self.FEATURES_PER_POINT)

        # Extract features from each maximum point
        for i in range(self.NUM_MAXIMA):
            if i < len(extrema.maxima_list):
                point = extrema.maxima_list[i]
                features.extend([
                    point.x,
                    point.y,
                    point.z,
                    point.au,
                    point.eV,
                    point.kcal_mol,
                ])
            else:
                # Pad with zeros if not enough points
                features.extend([0.0] * self.FEATURES_PER_POINT)

        return features


class ESPMinimaFeatureExtractor(BaseESPExtremaFeatureExtractor):
    """Extract features from all ESP minima points.

    For each minimum point, extracts: x, y, z, au, eV, kcal_mol
    Assumes top 4 minima points based on the data file.
    """

    NUM_MINIMA = 4  # Top 4 minima points
    FEATURES_PER_POINT = 6  # x, y, z, au, eV, kcal_mol

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: minima_p1_x, minima_p1_y, ..., minima_p4_kcal_mol
        feature_names = []
        for i in range(1, self.NUM_MINIMA + 1):
            feature_names.extend([
                f"minima_p{i}_x",
                f"minima_p{i}_y",
                f"minima_p{i}_z",
                f"minima_p{i}_au",
                f"minima_p{i}_eV",
                f"minima_p{i}_kcal_mol",
            ])
        self._set_feature_names(feature_names)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """Extract all minima point features as a flat vector.

        Args:
            molecule_id: The molecule ID

        Returns:
            Flat list of features: [p1_x, p1_y, p1_z, p1_au, p1_eV, p1_kcal_mol,
                                    p2_x, p2_y, p2_z, p2_au, p2_eV, p2_kcal_mol, ...]
        """
        extrema = self._get_molecule_extrema(molecule_id)

        features = []

        if extrema is None or not extrema.minima_list:
            # Return zeros if no data found
            return [0.0] * (self.NUM_MINIMA * self.FEATURES_PER_POINT)

        # Extract features from each minimum point
        for i in range(self.NUM_MINIMA):
            if i < len(extrema.minima_list):
                point = extrema.minima_list[i]
                features.extend([
                    point.x,
                    point.y,
                    point.z,
                    point.au,
                    point.eV,
                    point.kcal_mol,
                ])
            else:
                # Pad with zeros if not enough points
                features.extend([0.0] * self.FEATURES_PER_POINT)

        return features


class ESPMaximaDistanceFeatureExtractor(BaseESPExtremaFeatureExtractor):
    """Extract distances from Fe atom to all ESP maxima points.

    For each maximum point, calculates the Euclidean distance from the Fe atom.
    Assumes top 6 maxima points based on the data file.
    """

    NUM_MAXIMA = 6  # Top 6 maxima points

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: maxima_p1_dist, maxima_p2_dist, ..., maxima_p6_dist
        feature_names = [f"maxima_p{i}_dist" for i in range(1, self.NUM_MAXIMA + 1)]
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
            point_coords: (x, y, z) coordinates of the extrema point

        Returns:
            Euclidean distance
        """
        dx = fe_coords[0] - point_coords[0]
        dy = fe_coords[1] - point_coords[1]
        dz = fe_coords[2] - point_coords[2]
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract distances from Fe to all maxima points.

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
            return np.zeros(self.NUM_MAXIMA, dtype=float)

        # Get extrema data
        extrema = self._get_molecule_extrema(molecule_id)

        if extrema is None or not extrema.maxima_list:
            # Return zeros if no data found
            return np.zeros(self.NUM_MAXIMA, dtype=float)

        # Calculate distances
        distances = []
        for i in range(self.NUM_MAXIMA):
            if i < len(extrema.maxima_list):
                point = extrema.maxima_list[i]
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
            "ESPMaximaDistanceFeatureExtractor uses _extract_single directly"
        )


class ESPMinimaDistanceFeatureExtractor(BaseESPExtremaFeatureExtractor):
    """Extract distances from Fe atom to all ESP minima points.

    For each minimum point, calculates the Euclidean distance from the Fe atom.
    Assumes top 4 minima points based on the data file.
    """

    NUM_MINIMA = 4  # Top 4 minima points

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: minima_p1_dist, minima_p2_dist, ..., minima_p4_dist
        feature_names = [f"minima_p{i}_dist" for i in range(1, self.NUM_MINIMA + 1)]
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
            point_coords: (x, y, z) coordinates of the extrema point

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

        # Get extrema data
        extrema = self._get_molecule_extrema(molecule_id)

        if extrema is None or not extrema.minima_list:
            # Return zeros if no data found
            return np.zeros(self.NUM_MINIMA, dtype=float)

        # Calculate distances
        distances = []
        for i in range(self.NUM_MINIMA):
            if i < len(extrema.minima_list):
                point = extrema.minima_list[i]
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
            "ESPMinimaDistanceFeatureExtractor uses _extract_single directly"
        )


class ESPExtremaAngleFeatureExtractor(BaseESPExtremaFeatureExtractor):
    """Extract the angle between global maximum, Fe atom, and global minimum.

    Calculates the angle (in degrees) formed by:
    global_maximum - Fe - global_minimum
    """

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["esp_max_fe_min_angle"])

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

    def _calculate_angle(
        self,
        point1_coords: tuple[float, float, float],
        vertex_coords: tuple[float, float, float],
        point2_coords: tuple[float, float, float]
    ) -> float:
        """Calculate the angle between three points (in degrees).

        Args:
            point1_coords: Coordinates of the first point (global maximum)
            vertex_coords: Coordinates of the vertex (Fe atom)
            point2_coords: Coordinates of the second point (global minimum)

        Returns:
            Angle in degrees (0-180)
        """
        # Create vectors from vertex to the two points
        vec1 = np.array([
            point1_coords[0] - vertex_coords[0],
            point1_coords[1] - vertex_coords[1],
            point1_coords[2] - vertex_coords[2]
        ])

        vec2 = np.array([
            point2_coords[0] - vertex_coords[0],
            point2_coords[1] - vertex_coords[1],
            point2_coords[2] - vertex_coords[2]
        ])

        # Calculate the angle using dot product
        # cos(θ) = (v1 · v2) / (|v1| * |v2|)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        # Handle edge case where one vector has zero length
        if norm1 == 0 or norm2 == 0:
            return 0.0

        cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)

        # Clamp to [-1, 1] to handle numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        # Convert to degrees
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)

        return float(angle_deg)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract the angle between global max, Fe, and global min.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array with one element (the angle in degrees)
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
            # Return 0 if Fe coordinates cannot be obtained
            return np.array([0.0], dtype=float)

        # Get extrema data
        extrema = self._get_molecule_extrema(molecule_id)

        if extrema is None:
            # Return 0 if no data found
            return np.array([0.0], dtype=float)

        # Get global maximum and minimum points
        global_max = extrema.global_maximum
        global_min = extrema.global_minimum

        if global_max is None or global_min is None:
            # Return 0 if global extrema not found
            return np.array([0.0], dtype=float)

        # Get coordinates
        max_coords = (global_max.x, global_max.y, global_max.z)
        min_coords = (global_min.x, global_min.y, global_min.z)

        # Calculate angle
        angle = self._calculate_angle(max_coords, fe_coords, min_coords)


        return np.array([angle], dtype=float)

    def _get_feature_values(self, molecule_id: str) -> List[float]:
        """This method is not used for angle calculation."""
        raise NotImplementedError(
            "ESPExtremaAngleFeatureExtractor uses _extract_single directly"
        )
