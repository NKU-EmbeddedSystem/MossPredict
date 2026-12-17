"""Coordination-region ESP 极值球面投影工具."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from ..esp_extrema_coord import ESPCoordExtremaPoint, FeESPCoordExtrema
from .spherical_projection_base import (
    SphericalProjectionConfig,
    SphericalProjectionFeatureBase,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COORD_EXTREMA_JSON = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/esp_coord/surface_extrema_by_fe.json"


def resolve_coord_extrema_json(json_path: Optional[str | Path] = None) -> Path:
    """解析并校验协调区 ESP 极值 JSON 路径."""
    if json_path is not None:
        candidate = Path(json_path).expanduser().resolve()
    else:
        candidate = DEFAULT_COORD_EXTREMA_JSON.expanduser().resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"协调区 ESP 极值 JSON 不存在: {candidate}")
    return candidate


def load_coord_extrema_table(
    json_path: Optional[str | Path] = None,
) -> Dict[Tuple[str, int], FeESPCoordExtrema]:
    """读取 JSON -> (complex_id, fe_idx) 映射."""
    path = resolve_coord_extrema_json(json_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"协调区 ESP JSON 必须是 dict，得到 {type(raw)}")

    table: Dict[Tuple[str, int], FeESPCoordExtrema] = {}
    for complex_id, fe_payload in raw.items():
        if not isinstance(fe_payload, dict):
            continue
        for fe_idx_str, extrema_payload in fe_payload.items():
            try:
                fe_idx = int(fe_idx_str)
            except (TypeError, ValueError):
                continue
            key = (str(complex_id), fe_idx)
            try:
                table[key] = FeESPCoordExtrema.from_dict(
                    str(complex_id), fe_idx, extrema_payload or {}
                )
            except Exception as exc:
                raise ValueError(
                    f"解析 coordination ESP 极值 ({complex_id}, {fe_idx}) 失败: {exc}"
                ) from exc
    return table


class CoordESPExtremaLookup:
    """缓存协调区 Fe 极值数据."""

    def __init__(self, json_path: Optional[str | Path] = None) -> None:
        self.json_path = resolve_coord_extrema_json(json_path)
        self._table = load_coord_extrema_table(self.json_path)

    def get(self, complex_id: str, fe_idx: int) -> Optional[FeESPCoordExtrema]:
        return self._table.get((complex_id, fe_idx))

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        complex_id, fe_idx = key
        if not isinstance(complex_id, str):
            return False
        if not isinstance(fe_idx, int):
            return False
        return (complex_id, fe_idx) in self._table


class _CoordESPExtremaProjectionBase2D(SphericalProjectionFeatureBase):
    """共享的协调区 ESP 极值球面投影基类 (2D output)."""

    EXTREMA_KIND: str = "maxima"  # or minima
    VALUE_ATTR: str = "value"
    NUM_POINTS: int = 6

    def __init__(
        self,
        data_loader,
        projection_config: Optional[SphericalProjectionConfig] = None,
        *,
        coord_json_path: Optional[str | Path] = None,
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

        self.lookup = CoordESPExtremaLookup(json_path=coord_json_path)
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

    def _extract_complex_id(self, compound_id: str) -> str:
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

    def _select_points(self, extrema: FeESPCoordExtrema) -> List[ESPCoordExtremaPoint]:
        if extrema is None:
            return []
        points = getattr(extrema, f"{self.EXTREMA_KIND}_list", [])
        return list(points[: self.num_points])

    def _prepare_projection_inputs(
        self, data_idx: int
    ) -> Tuple[np.ndarray, List[Sequence[float]], List[float]]:
        struct_path = self.data_loader.struct_path[data_idx]
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)
        complex_id = self._extract_complex_id(compound_id)

        center = self._get_fe_coords(struct_path, fe_idx)
        if center is None:
            return np.zeros(3, dtype=float), [], []

        extrema = self.lookup.get(complex_id, fe_idx)
        points = self._select_points(extrema) if extrema else []
        if not points:
            return center, [], []

        neighbors: List[Sequence[float]] = []
        scalars: List[float] = []
        for point in points:
            value = getattr(point, self.VALUE_ATTR, None)
            if value is None:
                continue
            neighbors.append([point.x, point.y, point.z])
            scalars.append(float(value))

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


class _CoordESPExtremaProjectionBase(_CoordESPExtremaProjectionBase2D):
    """1D projection features with axis post-processing (inherits from 2D base)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        prefix = f"coord_esp_{self.EXTREMA_KIND}_{self.VALUE_ATTR}"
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


class CoordESPExtremaMaxProjection(_CoordESPExtremaProjectionBase):
    """协调区 ESP 最大值球面投影特征."""

    EXTREMA_KIND = "maxima"


class CoordESPExtremaMinProjection(_CoordESPExtremaProjectionBase):
    """协调区 ESP 最小值球面投影特征."""

    EXTREMA_KIND = "minima"


class CoordESPExtremaMaxProjection2D(_CoordESPExtremaProjectionBase2D):
    """Coordination ESP maxima projection map (2D output)."""

    EXTREMA_KIND = "maxima"


class CoordESPExtremaMinProjection2D(_CoordESPExtremaProjectionBase2D):
    """Coordination ESP minima projection map (2D output)."""

    EXTREMA_KIND = "minima"


__all__ = [
    "DEFAULT_COORD_EXTREMA_JSON",
    "resolve_coord_extrema_json",
    "load_coord_extrema_table",
    "CoordESPExtremaLookup",
    "CoordESPExtremaMaxProjection",
    "CoordESPExtremaMinProjection",
    "CoordESPExtremaMaxProjection2D",
    "CoordESPExtremaMinProjection2D",
]
