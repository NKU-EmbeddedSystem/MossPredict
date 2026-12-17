"""Feature extractors for coordination region surface ESP extrema (maxima and minima)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ESPCoordExtremaPoint:
    """Represents a single ESP extremum point in coordination region.

    Attributes:
        idx: Index of the extremum point
        value: ESP value (AU units only)
        x: X coordinate
        y: Y coordinate
        z: Z coordinate
    """

    idx: int
    value: float
    x: float
    y: float
    z: float

    @classmethod
    def from_dict(cls, data: Dict) -> ESPCoordExtremaPoint:
        """Create an ESPCoordExtremaPoint from a dictionary."""
        return cls(
            idx=int(data["idx"]),
            value=float(data["value"]),
            x=float(data["x"]),
            y=float(data["y"]),
            z=float(data["z"]),
        )


@dataclass
class FeESPCoordExtrema:
    """Represents ESP extrema data for a specific Fe atom in coordination region.

    Attributes:
        complex_id: ID of the complex (molecule)
        fe_idx: Index of the Fe atom
        global_maximum_idx: Index of the global maximum point
        maxima_list: List of all maximum points
        global_minimum_idx: Index of the global minimum point
        minima_list: List of all minimum points
    """

    complex_id: str
    fe_idx: int
    global_maximum_idx: int
    maxima_list: List[ESPCoordExtremaPoint]
    global_minimum_idx: int
    minima_list: List[ESPCoordExtremaPoint]

    @property
    def global_maximum(self) -> Optional[ESPCoordExtremaPoint]:
        """Get the global maximum point from the maxima list."""
        for point in self.maxima_list:
            if point.idx == self.global_maximum_idx:
                return point
        return None

    @property
    def global_minimum(self) -> Optional[ESPCoordExtremaPoint]:
        """Get the global minimum point from the minima list."""
        for point in self.minima_list:
            if point.idx == self.global_minimum_idx:
                return point
        return None

    @classmethod
    def from_dict(cls, complex_id: str, fe_idx: int, data: Dict) -> FeESPCoordExtrema:
        """Create a FeESPCoordExtrema from a dictionary.

        Args:
            complex_id: ID of the complex (molecule)
            fe_idx: Index of the Fe atom
            data: Dictionary containing maxima and minima data

        Returns:
            FeESPCoordExtrema instance
        """
        maxima_data = data.get("maxima", {})
        minima_data = data.get("minima", {})

        # Parse maxima
        maxima_list = [
            ESPCoordExtremaPoint.from_dict(point)
            for point in maxima_data.get("extrema_list", [])
        ]

        # Parse minima
        minima_list = [
            ESPCoordExtremaPoint.from_dict(point)
            for point in minima_data.get("extrema_list", [])
        ]

        return cls(
            complex_id=complex_id,
            fe_idx=fe_idx,
            global_maximum_idx=int(maxima_data.get("global_maximum_idx", -1)),
            maxima_list=maxima_list,
            global_minimum_idx=int(minima_data.get("global_minimum_idx", -1)),
            minima_list=minima_list,
        )


class BaseESPCoordExtremaFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting features from coordination region ESP extrema data.

    This class loads ESP extrema data (maxima and minima) from a JSON file
    based on complex_id and fe_idx, and provides access to the data for
    derived feature extractors.

    Attributes:
        json_path: Path to the JSON file containing ESP extrema data
        extrema_dict: Dictionary mapping (complex_id, fe_idx) to FeESPCoordExtrema
    """

    JSON_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/esp_coord/surface_extrema_by_fe_top1_4.json"

    def __init__(self, data_loader):
        super().__init__(data_loader)

        self.json_path = Path(self.JSON_PATH)
        if not self.json_path.exists():
            raise FileNotFoundError(f"ESP coordination extrema file not found: {self.json_path}")

        # Load the JSON data
        self._load_extrema_data()

    def _load_extrema_data(self):
        """Load ESP extrema data from JSON and create an index for fast lookup."""
        with open(self.json_path, 'r') as f:
            raw_data = json.load(f)

        # Create a lookup dictionary: (complex_id, fe_idx) -> FeESPCoordExtrema
        self.extrema_dict: Dict[Tuple[str, int], FeESPCoordExtrema] = {}

        for complex_id, fe_data in raw_data.items():
            for fe_idx_str, extrema_data in fe_data.items():
                fe_idx = int(fe_idx_str)
                key = (complex_id, fe_idx)
                self.extrema_dict[key] = FeESPCoordExtrema.from_dict(
                    complex_id, fe_idx, extrema_data
                )

    def _get_fe_idx(self, data_idx: int) -> int:
        """Extract Fe index from data loader."""
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features")
        return int(fe_idx)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract ESP extrema features for a single data sample.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted features
        """
        # Get molecule_id from data_loader
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        # Extract molecule_id by removing the last part (fe_idx)
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Get the specific features for this molecule and Fe
        feature_values = self._get_feature_values(molecule_id, fe_idx)

        return np.asarray(feature_values, dtype=float)

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """Get feature values for a specific complex and Fe atom.

        This method should be overridden by derived classes.

        Args:
            complex_id: The complex ID (molecule_id)
            fe_idx: The Fe atom index

        Returns:
            List of feature values (defaults to zeros if not found)
        """
        raise NotImplementedError("Subclasses must implement _get_feature_values")

    def _get_fe_extrema(self, complex_id: str, fe_idx: int) -> Optional[FeESPCoordExtrema]:
        """Get the extrema data for a specific Fe atom.

        Args:
            complex_id: The complex ID (molecule_id)
            fe_idx: The Fe atom index

        Returns:
            FeESPCoordExtrema if found, None otherwise
        """
        return self.extrema_dict.get((complex_id, fe_idx))


# ============================================================================
# Specific ESP Coordination Extrema Feature Extractors
# ============================================================================

class ESPCoordMaximaFeatureExtractor(BaseESPCoordExtremaFeatureExtractor):
    """Extract features from all ESP maxima points in coordination region.

    For each maximum point, extracts: x, y, z, value
    Assumes top 6 maxima points (configurable via NUM_MAXIMA).
    """

    NUM_MAXIMA = 1  
    FEATURES_PER_POINT = 4  # x, y, z, value

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: coord_maxima_p1_x, coord_maxima_p1_y, ..., coord_maxima_p6_value
        feature_names = []
        for i in range(1, self.NUM_MAXIMA + 1):
            feature_names.extend([
                f"coord_maxima_p{i}_x",
                f"coord_maxima_p{i}_y",
                f"coord_maxima_p{i}_z",
                f"coord_maxima_p{i}_value",
            ])
        self._set_feature_names(feature_names)

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """Extract all maxima point features as a flat vector.

        Args:
            complex_id: The complex ID (molecule_id)
            fe_idx: The Fe atom index

        Returns:
            Flat list of features: [p1_x, p1_y, p1_z, p1_value,
                                    p2_x, p2_y, p2_z, p2_value, ...]
        """
        extrema = self._get_fe_extrema(complex_id, fe_idx)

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
                    point.value,
                ])
            else:
                # Pad with zeros if not enough points
                features.extend([0.0] * self.FEATURES_PER_POINT)

        return features


class ESPCoordMinimaFeatureExtractor(BaseESPCoordExtremaFeatureExtractor):
    """Extract features from all ESP minima points in coordination region.

    For each minimum point, extracts: x, y, z, value
    Assumes top 4 minima points (configurable via NUM_MINIMA).
    """

    NUM_MINIMA = 4  # Top 4 minima points
    FEATURES_PER_POINT = 4  # x, y, z, value

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: coord_minima_p1_x, coord_minima_p1_y, ..., coord_minima_p4_value
        feature_names = []
        for i in range(1, self.NUM_MINIMA + 1):
            feature_names.extend([
                f"coord_minima_p{i}_x",
                f"coord_minima_p{i}_y",
                f"coord_minima_p{i}_z",
                f"coord_minima_p{i}_value",
            ])
        self._set_feature_names(feature_names)

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """Extract all minima point features as a flat vector.

        Args:
            complex_id: The complex ID (molecule_id)
            fe_idx: The Fe atom index

        Returns:
            Flat list of features: [p1_x, p1_y, p1_z, p1_value,
                                    p2_x, p2_y, p2_z, p2_value, ...]
        """
        extrema = self._get_fe_extrema(complex_id, fe_idx)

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
                    point.value,
                ])
            else:
                # Pad with zeros if not enough points
                features.extend([0.0] * self.FEATURES_PER_POINT)

        return features


class ESPCoordMaximaDistanceFeatureExtractor(BaseESPCoordExtremaFeatureExtractor):
    """Extract distances from Fe atom to all ESP maxima points in coordination region.

    For each maximum point, calculates the Euclidean distance from the Fe atom.
    Assumes top 6 maxima points (configurable via NUM_MAXIMA).
    """

    NUM_MAXIMA = 1  

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: coord_maxima_p1_dist, ..., coord_maxima_p6_dist
        feature_names = [f"coord_maxima_p{i}_dist" for i in range(1, self.NUM_MAXIMA + 1)]
        self._set_feature_names(feature_names)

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
        """Extract distances from Fe to all maxima points in coordination region.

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
        extrema = self._get_fe_extrema(molecule_id, fe_idx)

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

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """This method is not used for distance calculation."""
        raise NotImplementedError(
            "ESPCoordMaximaDistanceFeatureExtractor uses _extract_single directly"
        )


class ESPCoordMinimaDistanceFeatureExtractor(BaseESPCoordExtremaFeatureExtractor):
    """Extract distances from Fe atom to all ESP minima points in coordination region.

    For each minimum point, calculates the Euclidean distance from the Fe atom.
    Assumes top 4 minima points (configurable via NUM_MINIMA).
    """

    NUM_MINIMA = 4  # Top 4 minima points

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Generate feature names: coord_minima_p1_dist, ..., coord_minima_p4_dist
        feature_names = [f"coord_minima_p{i}_dist" for i in range(1, self.NUM_MINIMA + 1)]
        self._set_feature_names(feature_names)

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
        """Extract distances from Fe to all minima points in coordination region.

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
        extrema = self._get_fe_extrema(molecule_id, fe_idx)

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

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """This method is not used for distance calculation."""
        raise NotImplementedError(
            "ESPCoordMinimaDistanceFeatureExtractor uses _extract_single directly"
        )


class ESPCoordExtremaAngleFeatureExtractor(BaseESPCoordExtremaFeatureExtractor):
    """Extract angle between global maximum, Fe atom, and global minimum in coordination region.

    Calculates the angle (in degrees) formed by:
    - Point 1: Global maximum ESP point in coordination region
    - Vertex: Fe atom
    - Point 2: Global minimum ESP point in coordination region

    Returns a single feature: the angle in degrees (0-180).
    """

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_esp_max_fe_min_angle"])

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
        """Calculate angle between three points using dot product.

        Args:
            point1_coords: (x, y, z) coordinates of first point (global maximum)
            vertex_coords: (x, y, z) coordinates of vertex (Fe atom)
            point2_coords: (x, y, z) coordinates of second point (global minimum)

        Returns:
            Angle in degrees (0-180)
        """
        # Create vectors from vertex to each point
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

        # Calculate norms
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        # Handle degenerate cases
        if norm1 == 0 or norm2 == 0:
            return 0.0

        # Calculate cosine of angle
        cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)

        # Clamp to [-1, 1] to handle numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        # Calculate angle in radians, then convert to degrees
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)

        return float(angle_deg)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract angle between global maximum-Fe-global minimum in coordination region.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array containing a single angle value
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
            # Return zero if Fe coordinates cannot be obtained
            return np.array([0.0], dtype=float)

        # Get extrema data
        extrema = self._get_fe_extrema(molecule_id, fe_idx)

        if extrema is None:
            # Return zero if no extrema data found
            return np.array([0.0], dtype=float)

        # Get global maximum and minimum points
        global_max = extrema.global_maximum
        global_min = extrema.global_minimum

        if global_max is None or global_min is None:
            # Return zero if global extrema are not available
            return np.array([0.0], dtype=float)

        # Get coordinates of global extrema
        max_coords = (global_max.x, global_max.y, global_max.z)
        min_coords = (global_min.x, global_min.y, global_min.z)

        # Calculate angle
        angle = self._calculate_angle(max_coords, fe_coords, min_coords)

        return np.array([angle], dtype=float)

    def _get_feature_values(self, complex_id: str, fe_idx: int) -> List[float]:
        """This method is not used for angle calculation."""
        raise NotImplementedError(
            "ESPCoordExtremaAngleFeatureExtractor uses _extract_single directly"
        )
