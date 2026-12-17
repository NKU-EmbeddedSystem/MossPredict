"""Basin Attractor 极值点球面投影特征."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from ..basin_attractor import MoleculeBasinAttractors, BasinAttractorPoint
from .spherical_projection_base import (
    SphericalProjectionConfig,
    SphericalProjectionFeatureBase,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASIN_ATTRACTOR_JSON = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/global_minimum/basin_attractors_top5_5.json"


def resolve_basin_attractor_json(json_path: Optional[str | Path] = None) -> Path:
    """返回可用的 Basin Attractor JSON 路径."""
    if json_path is not None:
        candidate = Path(json_path).expanduser().resolve()
    else:
        candidate = DEFAULT_BASIN_ATTRACTOR_JSON.expanduser().resolve()

    if not candidate.exists():
        raise FileNotFoundError(f"Basin Attractor JSON 不存在: {candidate}")
    return candidate


def load_basin_attractor_table(json_path: Optional[str | Path] = None) -> Dict[str, MoleculeBasinAttractors]:
    """读取 JSON 并返回 molecule_id -> MoleculeBasinAttractors 的映射."""
    path = resolve_basin_attractor_json(json_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, Mapping):
        raise ValueError(f"Basin Attractor JSON 必须是对象，读取到 {type(raw)}")

    table: Dict[str, MoleculeBasinAttractors] = {}
    for mol_id, payload in raw.items():
        try:
            table[str(mol_id)] = MoleculeBasinAttractors.from_dict(str(mol_id), payload or {})
        except Exception as exc:
            raise ValueError(f"解析分子 `{mol_id}` 的 Basin Attractor 失败: {exc}") from exc
    return table


class BasinAttractorLookup:
    """缓存 Basin Attractor 数据，供球面投影特征使用."""

    def __init__(self, json_path: Optional[str | Path] = None) -> None:
        self.json_path = resolve_basin_attractor_json(json_path)
        self._table = load_basin_attractor_table(self.json_path)

    def get(self, molecule_id: str) -> Optional[MoleculeBasinAttractors]:
        """返回指定分子的 Basin Attractor 信息."""
        return self._table.get(molecule_id)

    def __contains__(self, molecule_id: object) -> bool:
        if not isinstance(molecule_id, str):
            return False
        return molecule_id in self._table


class _BasinAttractorProjectionBase2D(SphericalProjectionFeatureBase):
    """共享的 Basin Attractor 球面投影基类 (2D output)."""

    NUM_POINTS: int = 5  # Top 5 minima points

    def __init__(
        self,
        data_loader,
        projection_config: Optional[SphericalProjectionConfig] = None,
        *,
        basin_json_path: Optional[str | Path] = None,
        max_points: Optional[int] = None,
        visualize: bool = False,
        save_matrix: bool = False,
        output_dir: Optional[Path] = None,
    ) -> None:
        proj_cfg = projection_config or SphericalProjectionConfig()
        super().__init__(
            data_loader=data_loader,
            projection_config=proj_cfg,
            visualize=visualize,
            save_matrix=save_matrix,
            output_dir=output_dir,
        )

        self.lookup = BasinAttractorLookup(json_path=basin_json_path)
        self.num_points = int(max_points or self.NUM_POINTS)
        if self.num_points <= 0:
            raise ValueError("max_points 必须为正整数")

        self._set_feature_names([])
        self._zero_vector = np.zeros(
            (self.projection_config.n_theta, self.projection_config.n_phi),
            dtype=float,
        )

    # ----- helpers -----
    def _get_fe_idx(self, data_idx: int) -> int:
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("data_loader 中缺少 fe_idx")
        return int(fe_idx)

    def _extract_molecule_id(self, compound_id: str) -> str:
        if "_" not in compound_id:
            return compound_id
        parts = compound_id.split("_")
        return "_".join(parts[:-1]) if len(parts) > 1 else compound_id

    def _get_fe_coords(self, struct_path: str, fe_idx: int) -> Optional[np.ndarray]:
        if not struct_path:
            return None
        try:
            mol = Chem.MolFromMolFile(struct_path, removeHs=False, sanitize=False)
        except Exception as exc:
            print(f"Warning: 无法读取结构 {struct_path}: {exc}")
            return None

        if mol is None or mol.GetNumConformers() == 0:
            return None

        conf = mol.GetConformer()
        zero_idx = fe_idx - 1
        if zero_idx < 0 or zero_idx >= conf.GetNumAtoms():
            return None

        pos = conf.GetAtomPosition(zero_idx)
        return np.array([pos.x, pos.y, pos.z], dtype=float)

    def _select_points(self, attractors: MoleculeBasinAttractors) -> List[BasinAttractorPoint]:
        if attractors is None:
            return []
        points = attractors.minima_list or []
        return list(points[: self.num_points])

    def _prepare_projection_inputs(
        self, data_idx: int
    ) -> Tuple[np.ndarray, List[Sequence[float]], List[float]]:
        struct_path = self.data_loader.struct_path[data_idx]
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)
        molecule_id = self._extract_molecule_id(compound_id)

        center = self._get_fe_coords(struct_path, fe_idx)
        if center is None:
            return np.zeros(3, dtype=float), [], []

        attractors = self.lookup.get(molecule_id)
        points = self._select_points(attractors) if attractors else []
        if not points:
            return center, [], []

        neighbors: List[Sequence[float]] = []
        scalars: List[float] = []
        for point in points:
            neighbors.append([point.x, point.y, point.z])
            scalars.append(float(point.value))

        return center, neighbors, scalars

    def _projection_to_feature_vector(
        self, projection_matrix: np.ndarray, meta: Mapping[str, object]
    ) -> np.ndarray:
        return np.asarray(projection_matrix, float)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        center, neighbors, scalar_props = self._prepare_projection_inputs(data_idx)

        # Store 3D data for caching
        self._store_point_cloud_data(center, neighbors, scalar_props)

        if len(neighbors) == 0 or len(scalar_props) == 0:
            return self._zero_vector.copy()

        prefix = self._get_output_prefix(data_idx)
        projection = self.project_spherical_map(
            center_xyz=center,
            neighbor_xyz=neighbors,
            scalar_properties=scalar_props,
            output_prefix=prefix,
        )
        return self._projection_to_feature_vector(projection["matrix"], projection["meta"])


class _BasinAttractorProjectionBase(_BasinAttractorProjectionBase2D):
    """1D projection features with axis post-processing (inherits from 2D base)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        prefix = "basin_attractor_value"
        feature_names = self.generate_axis_projection_feature_names(
            prefix_y=f"{prefix}_theta",
            prefix_x=f"{prefix}_phi",
        )
        self._set_feature_names(feature_names)
        self._zero_vector = np.zeros(len(feature_names), dtype=float)

    def _projection_to_feature_vector(
        self, projection_matrix: np.ndarray, meta: Mapping[str, object]
    ) -> np.ndarray:
        mat = np.asarray(projection_matrix, float)
        proj_y = mat.sum(axis=1)
        proj_x = mat.sum(axis=0)
        return np.concatenate([proj_y, proj_x])


# ============================================================================
# Concrete Feature Extractors - 1D (axis projection)
# ============================================================================

class BasinAttractorValueProjection(_BasinAttractorProjectionBase):
    """Basin Attractor minima (ESP value) 球面投影特征 (1D).

    输出: theta 轴投影 + phi 轴投影 拼接的 1D 向量.
    """
    pass


# ============================================================================
# Concrete Feature Extractors - 2D (full matrix)
# ============================================================================

class BasinAttractorValueProjection2D(_BasinAttractorProjectionBase2D):
    """Basin Attractor minima (ESP value) 球面投影特征 (2D).

    输出: (n_theta, n_phi) 的完整矩阵.
    """
    pass


__all__ = [
    "DEFAULT_BASIN_ATTRACTOR_JSON",
    "resolve_basin_attractor_json",
    "load_basin_attractor_table",
    "BasinAttractorLookup",
    "BasinAttractorValueProjection",
    "BasinAttractorValueProjection2D",
]
