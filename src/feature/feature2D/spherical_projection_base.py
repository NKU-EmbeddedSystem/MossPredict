"""Reusable spherical projection base utilities and feature class."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import sph_harm

from ..base import BaseFeatureExtractor


def cosine_cutoff(r: np.ndarray, rc: float, smooth: bool = True) -> np.ndarray:
    """Classic cosine cutoff used to smoothly fade distant neighbors."""
    r = np.asarray(r, float)
    rc = float(rc)
    if smooth:
        return np.where(r <= rc, 0.5 * (np.cos(np.pi * r / rc) + 1.0), 0.0)
    return (r <= rc).astype(float)


def radial_weight_g(
    r: np.ndarray,
    weight_mode: str = "exp",
    alpha: float = -2.0,
    sigma: float = 1.0,
    cutoff: Optional[float] = None,
    cutoff_smooth: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute radial attenuation factors g(r) for every ligand."""
    r = np.asarray(r, float)

    if weight_mode == "none":
        g = np.ones_like(r)
    elif weight_mode == "power":
        g = np.power(np.maximum(r, eps), alpha)
    elif weight_mode == "exp":
        if sigma <= 0:
            raise ValueError("weight_mode='exp' 需要 sigma > 0")
        g = np.exp(-r / sigma)
    elif weight_mode == "gauss":
        if sigma <= 0:
            raise ValueError("weight_mode='gauss' 需要 sigma > 0")
        g = np.exp(-0.5 * (r / sigma) ** 2)
    elif weight_mode == "cutoff":
        if cutoff is None:
            raise ValueError("weight_mode='cutoff' 需要提供 cutoff")
        g = cosine_cutoff(r, cutoff, smooth=cutoff_smooth)
    else:
        raise ValueError(f"未知 weight_mode: {weight_mode}")

    if cutoff is not None and weight_mode != "cutoff":
        g = g * cosine_cutoff(r, cutoff, smooth=cutoff_smooth)
    return g


def _grid_dirs_from_theta_phi(Theta: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """Convert (Theta, Phi) grid to unit direction vectors n(Θ,Φ)."""
    sinT = np.sin(Theta)
    return np.stack(
        [sinT * np.cos(Phi), sinT * np.sin(Phi), np.cos(Theta)],
        axis=-1,
    )


@dataclass
class SphericalProjectionConfig:
    """Stores default parameters for spherical projection generation."""

    angular_mode: str = "sph_harm"
    L: int = 6
    kappa: Optional[float] = None
    sigma_ang: Optional[float] = None
    weight_mode: str = "exp"
    alpha: float = -2.0
    sigma: float = 1.0
    cutoff: Optional[float] = None
    cutoff_smooth: bool = True
    n_theta: int = 181
    n_phi: int = 360
    field_mode: str = "real"
    normalize_field: str = "none"

    def to_kwargs(self) -> Dict[str, object]:
        """Return kwargs dict for projection helpers."""
        return {
            "angular_mode": self.angular_mode,
            "L": self.L,
            "kappa": self.kappa,
            "sigma_ang": self.sigma_ang,
            "weight_mode": self.weight_mode,
            "alpha": self.alpha,
            "sigma": self.sigma,
            "cutoff": self.cutoff,
            "cutoff_smooth": self.cutoff_smooth,
            "n_theta": self.n_theta,
            "n_phi": self.n_phi,
            "field_mode": self.field_mode,
            "normalize_field": self.normalize_field,
        }


def compute_spherical_field_matrix(
    center_xyz: Sequence[float],
    lig_xyz: Sequence[Sequence[float]],
    A: Sequence[float],
    *,
    angular_mode: str = "sph_harm",
    L: int = 6,
    kappa: Optional[float] = None,
    sigma_ang: Optional[float] = None,
    weight_mode: str = "exp",
    alpha: float = -2.0,
    sigma: float = 1.0,
    cutoff: Optional[float] = None,
    cutoff_smooth: bool = True,
    n_theta: int = 181,
    n_phi: int = 360,
    field_mode: str = "real",
    normalize_field: str = "none",
    eps: float = 1e-12,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[Dict[Tuple[int, int], complex]],
    Mapping[str, object],
]:
    """Project discrete ligand weights onto a spherical grid."""
    center_xyz = np.asarray(center_xyz, float).reshape(3)
    lig_xyz = np.asarray(lig_xyz, float)
    A = np.asarray(A, float).reshape(-1)

    if lig_xyz.ndim != 2 or lig_xyz.shape[1] != 3:
        raise ValueError("lig_xyz 必须是 (N, 3) 的二维数组")
    if lig_xyz.shape[0] != A.shape[0]:
        raise ValueError("A 的长度应与配体数量一致")

    rel = lig_xyz - center_xyz[None, :]
    r = np.linalg.norm(rel, axis=1)

    valid = r > eps
    if not np.any(valid):
        raise ValueError("所有配体与中心重合，无法计算方向信息")

    rel = rel[valid]
    r = r[valid]
    A = A[valid]

    u = rel / r[:, None]

    theta_i = np.arccos(np.clip(u[:, 2], -1.0, 1.0))
    phi_i = np.arctan2(u[:, 1], u[:, 0])
    phi_i = np.where(phi_i < 0, phi_i + 2 * np.pi, phi_i)

    g = radial_weight_g(
        r,
        weight_mode=weight_mode,
        alpha=alpha,
        sigma=sigma,
        cutoff=cutoff,
        cutoff_smooth=cutoff_smooth,
        eps=eps,
    )
    w = A * g

    theta = np.linspace(0, np.pi, n_theta)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    Theta, Phi = np.meshgrid(theta, phi, indexing="ij")

    coeffs: Optional[Dict[Tuple[int, int], complex]] = None

    if angular_mode == "sph_harm":
        coeffs = {}
        for l in range(L + 1):
            for m in range(-l, l + 1):
                Y = sph_harm(m, l, phi_i, theta_i)
                coeffs[(l, m)] = np.sum(w * np.conj(Y))

        S = np.zeros((n_theta, n_phi), dtype=np.complex128)
        for (l, m), c in coeffs.items():
            S += c * sph_harm(m, l, Phi, Theta)

    elif angular_mode == "gauss_kde":
        grid_dirs = _grid_dirs_from_theta_phi(Theta, Phi)
        dot = np.tensordot(grid_dirs, u, axes=([2], [1]))
        dot = np.clip(dot, -1.0, 1.0)

        if kappa is not None:
            if kappa <= 0:
                raise ValueError("kappa 需要 > 0")
            K = np.exp(kappa * dot)
        else:
            if sigma_ang is None or sigma_ang <= 0:
                raise ValueError("gauss_kde 需要提供 kappa(>0) 或 sigma_ang(>0, 弧度)")
            gamma = np.arccos(dot)
            K = np.exp(-0.5 * (gamma / sigma_ang) ** 2)

        S_real = np.tensordot(K, w, axes=([2], [0]))
        S = S_real.astype(np.complex128)

    else:
        raise ValueError("angular_mode 只能是 'sph_harm' 或 'gauss_kde'")

    if field_mode == "complex":
        S_out = S
    elif field_mode == "abs":
        S_out = np.abs(S)
    elif field_mode == "real":
        S_out = S.real
    else:
        raise ValueError("field_mode 只能是 'real'、'abs' 或 'complex'")

    if field_mode == "complex" and normalize_field != "none":
        raise ValueError("field_mode='complex' 时不支持 normalize_field（请先选 real/abs）")

    if normalize_field != "none":
        S_real2 = np.asarray(S_out, float)
        if normalize_field == "zscore":
            mu = S_real2.mean()
            sd = S_real2.std() + eps
            S_out = (S_real2 - mu) / sd
        elif normalize_field == "minmax":
            mn = S_real2.min()
            mx = S_real2.max()
            S_out = (S_real2 - mn) / (mx - mn + eps)
        else:
            raise ValueError("normalize_field 只能是 'none'、'zscore' 或 'minmax'")

    meta = {
        "angular_mode": angular_mode,
        "L": int(L),
        "kappa": None if kappa is None else float(kappa),
        "sigma_ang": None if sigma_ang is None else float(sigma_ang),
        "n_theta": int(n_theta),
        "n_phi": int(n_phi),
        "weight_mode": weight_mode,
        "alpha": float(alpha),
        "sigma": float(sigma),
        "cutoff": None if cutoff is None else float(cutoff),
        "cutoff_smooth": bool(cutoff_smooth),
        "field_mode": field_mode,
        "normalize_field": normalize_field,
    }
    return S_out, Theta, Phi, coeffs, meta


def plot_mollweide(S: np.ndarray, Theta: np.ndarray, Phi: np.ndarray, title: str) -> plt.Figure:
    """Display a spherical field on a Mollweide projection."""
    lon = Phi - np.pi
    lat = (np.pi / 2.0) - Theta

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111, projection="mollweide")
    im = ax.pcolormesh(lon, lat, np.asarray(S, float), shading="auto")
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.07)
    cb.set_label("Field value")
    return fig


def plot_equirectangular(S: np.ndarray, title: str) -> plt.Figure:
    """Visualize the Theta-Phi matrix as a flat heatmap."""
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111)
    cax = ax.imshow(np.asarray(S, float), aspect="auto", origin="upper")
    ax.set_title(title)
    ax.set_xlabel("phi index")
    ax.set_ylabel("theta index")
    fig.colorbar(cax, ax=ax, label="Field value")
    fig.tight_layout()
    return fig


def project_points_to_spherical_map(
    center_xyz: Sequence[float],
    neighbor_xyz: Sequence[Sequence[float]],
    scalar_properties: Sequence[float],
    *,
    angular_mode: str = "sph_harm",
    L: int = 6,
    kappa: Optional[float] = None,
    sigma_ang: Optional[float] = None,
    weight_mode: str = "exp",
    alpha: float = -2.0,
    sigma: float = 1.0,
    cutoff: Optional[float] = None,
    cutoff_smooth: bool = True,
    n_theta: int = 181,
    n_phi: int = 360,
    field_mode: str = "real",
    normalize_field: str = "none",
    visualize: bool = False,
    output_prefix: Optional[Path] = None,
    save_matrix: bool = False,
) -> Dict[str, object]:
    """Wrapper returning spherical map, associated grids, and metadata."""
    S, Theta, Phi, coeffs, meta = compute_spherical_field_matrix(
        center_xyz=center_xyz,
        lig_xyz=neighbor_xyz,
        A=scalar_properties,
        angular_mode=angular_mode,
        L=L,
        kappa=kappa,
        sigma_ang=sigma_ang,
        weight_mode=weight_mode,
        alpha=alpha,
        sigma=sigma,
        cutoff=cutoff,
        cutoff_smooth=cutoff_smooth,
        n_theta=n_theta,
        n_phi=n_phi,
        field_mode=field_mode,
        normalize_field=normalize_field,
    )

    prefix = Path(output_prefix) if output_prefix is not None else None

    if save_matrix and prefix is not None:
        np.save(prefix.with_suffix(".npy"), S)
        np.savetxt(prefix.with_suffix(".csv"), np.asarray(S, float), delimiter=",")

    if visualize:
        eq_fig = plot_equirectangular(S, title=f"S(theta, phi) equirectangular | {angular_mode}")
        mw_fig = plot_mollweide(S, Theta, Phi, title=f"Field (Mollweide) | {angular_mode}")
        if prefix is not None:
            eq_fig.savefig(prefix.with_name(prefix.name + "_equirectangular.png"))
            mw_fig.savefig(prefix.with_name(prefix.name + "_mollweide.png"))
        plt.close(eq_fig)
        plt.close(mw_fig)

    return {
        "matrix": S,
        "theta_grid": Theta,
        "phi_grid": Phi,
        "coeffs": coeffs,
        "meta": meta,
    }


class SphericalProjectionFeatureBase(BaseFeatureExtractor):
    """Base class that turns atomic neighborhoods into spherical maps."""

    def __init__(
        self,
        data_loader,
        projection_config: Optional[SphericalProjectionConfig] = None,
        *,
        visualize: bool = False,
        save_matrix: bool = False,
        output_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(data_loader)
        self.projection_config = projection_config or SphericalProjectionConfig()
        self.visualize = visualize
        self.save_matrix = save_matrix
        self.output_dir = Path(output_dir) if output_dir is not None else None

        # Storage for 3D point cloud data (for caching)
        self._point_cloud_cache: List[Dict[str, np.ndarray]] = []

    @abstractmethod
    def _prepare_projection_inputs(
        self, data_idx: int
    ) -> Tuple[Sequence[float], Sequence[Sequence[float]], Sequence[float]]:
        """Return (center, neighbors, scalar_properties) for the sample."""
        raise NotImplementedError

    @abstractmethod
    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Subclasses should call project_spherical_map() and build the feature vector."""
        raise NotImplementedError

    def _get_output_prefix(self, data_idx: int) -> Optional[Path]:
        """Optional per-sample prefix for saving grids/plots."""
        if self.output_dir is None:
            return None
        return self.output_dir / f"{self.__class__.__name__}_{data_idx}"

    def _projection_to_feature_vector(
        self, projection_matrix: np.ndarray, meta: Mapping[str, object]
    ) -> np.ndarray:
        """Convert projection matrix into final feature vector."""
        return self._post_process_projection(projection_matrix, meta)

    def _post_process_projection(
        self, projection_matrix: np.ndarray, meta: Mapping[str, object]
    ) -> np.ndarray:
        """Default post-process: project matrix to X/Y axes and concatenate."""
        mat = np.asarray(projection_matrix, float)
        proj_y = mat.sum(axis=1)
        proj_x = mat.sum(axis=0)
        return np.concatenate([proj_y, proj_x])

    def project_spherical_map(
        self,
        center_xyz: Sequence[float],
        neighbor_xyz: Sequence[Sequence[float]],
        scalar_properties: Sequence[float],
        **override_kwargs,
    ) -> Dict[str, object]:
        """Expose projection API for subclasses that need manual control."""
        kwargs = {**self.projection_config.to_kwargs(), **override_kwargs}
        visualize_flag = kwargs.pop("visualize", self.visualize)
        output_prefix = kwargs.pop("output_prefix", None)
        save_matrix = kwargs.pop("save_matrix", self.save_matrix)

        result = project_points_to_spherical_map(
            center_xyz=center_xyz,
            neighbor_xyz=neighbor_xyz,
            scalar_properties=scalar_properties,
            visualize=visualize_flag,
            output_prefix=output_prefix,
            save_matrix=save_matrix,
            **kwargs,
        )
        if visualize_flag:
            self._plot_point_cloud(center_xyz, neighbor_xyz, scalar_properties, output_prefix)
        return result

    def generate_axis_projection_feature_names(
        self, prefix_y: str = "sph_proj_y", prefix_x: str = "sph_proj_x"
    ) -> List[str]:
        """Helper to build default names for axis-projected features."""
        names: List[str] = []
        for t_idx in range(self.projection_config.n_theta):
            names.append(f"{prefix_y}_{t_idx}")
        for p_idx in range(self.projection_config.n_phi):
            names.append(f"{prefix_x}_{p_idx}")
        return names

    def _store_point_cloud_data(
        self,
        center_xyz: Sequence[float],
        neighbor_xyz: Sequence[Sequence[float]],
        scalar_properties: Sequence[float],
    ) -> None:
        """Store 3D point cloud data for caching.

        Args:
            center_xyz: Fe center coordinates (3,)
            neighbor_xyz: Neighbor atom coordinates (N, 3)
            scalar_properties: Scalar values for each neighbor (N,)
        """
        self._point_cloud_cache.append({
            "center": np.asarray(center_xyz, dtype=float),
            "neighbors": np.asarray(neighbor_xyz, dtype=float) if len(neighbor_xyz) > 0 else np.zeros((0, 3), dtype=float),
            "scalars": np.asarray(scalar_properties, dtype=float),
        })

    def get_point_cloud_cache(self) -> List[Dict[str, np.ndarray]]:
        """Return collected 3D point cloud data for all samples.

        Returns:
            List of dicts, each containing:
                - 'center': np.ndarray of shape (3,)
                - 'neighbors': np.ndarray of shape (N, 3)
                - 'scalars': np.ndarray of shape (N,)
        """
        return self._point_cloud_cache

    def clear_point_cloud_cache(self) -> None:
        """Clear the 3D point cloud cache."""
        self._point_cloud_cache = []

    def has_point_cloud_cache(self) -> bool:
        """Check if point cloud cache has data."""
        return len(self._point_cloud_cache) > 0

    def _plot_point_cloud(
        self,
        center_xyz: Sequence[float],
        neighbor_xyz: Sequence[Sequence[float]],
        scalar_properties: Sequence[float],
        output_prefix: Optional[Path],
    ) -> None:
        """Visualize center + neighbor coordinates with scalar annotations."""
        neighbors = np.asarray(neighbor_xyz, float)
        scalars = np.asarray(scalar_properties, float)
        if neighbors.size == 0 or scalars.size == 0:
            return

        center = np.asarray(center_xyz, float).reshape(3)
        rel_neighbors = neighbors - center[None, :]
        rel_center = np.zeros(3, dtype=float)
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(rel_center[0], rel_center[1], rel_center[2], color="red", s=80, label="Fe center")
        scat = ax.scatter(
            rel_neighbors[:, 0],
            rel_neighbors[:, 1],
            rel_neighbors[:, 2],
            c=scalars,
            cmap="viridis",
            s=50,
            depthshade=True,
            label="ESP extrema",
        )

        for coords, value in zip(rel_neighbors, scalars):
            ax.text(coords[0], coords[1], coords[2], f"{value:.2f}", fontsize=8)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("ESP extrema spatial distribution")
        ax.legend(loc="best")
        fig.colorbar(scat, ax=ax, label="Scalar value")

        if output_prefix is not None:
            prefix = Path(output_prefix)
            fig.savefig(prefix.with_name(prefix.name + "_points.png"))
        plt.close(fig)


__all__ = [
    "SphericalProjectionFeatureBase",
    "SphericalProjectionConfig",
    "project_points_to_spherical_map",
    "compute_spherical_field_matrix",
    "radial_weight_g",
    "cosine_cutoff",
]
