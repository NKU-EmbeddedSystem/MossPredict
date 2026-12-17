"""Pair alternative molecular structures with the metadata and targets of their parent samples."""

import copy
from abc import abstractmethod
from pathlib import Path
from typing import Any, List, Optional

from .base import BaseDataLoader
from src.utils.path import get_project_root


class BaseAugmentor(BaseDataLoader):
    """Abstract base for structure-level data augmentation.

    Subclasses only need to implement :meth:`_get_augmented_path`, which
    resolves an alternative structure path for a given original sample index.
    If the augmented file does not exist the sample is silently skipped, and
    the mapping from *augmented index* → *original index* is tracked in
    :attr:`original_indices` so that fold assignments can be inherited later.

    Attributes:
        original_indices: List[int] mapping ``self`` index → original loader
            index.  ``self.meta_data[i]`` corresponds to
            ``original_loader.meta_data[original_indices[i]]``.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, original_loader: BaseDataLoader):
        """Load alternative structures for samples with a target value.

        Args:
            original_loader: Data loader filtered by ``TaskData._filter_missing_target_samples``.
        """
        self._original_loader = original_loader
        self.original_indices: List[int] = []

        self.data_dir = getattr(original_loader, 'data_dir', None)

        self.meta_data: list = []
        self.feature: list = []
        self.struct_path: list = []

        self._load_all_data()

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def _load_all_data(self):
        """Copy sample records and parent indices for available alternative structures."""
        for orig_idx in range(len(self._original_loader)):
            aug_path = self._get_augmented_path(orig_idx)
            if aug_path is None:
                continue

            if not Path(aug_path).exists():
                continue

            self.original_indices.append(orig_idx)
            self.meta_data.append(copy.deepcopy(
                self._original_loader.meta_data[orig_idx]
            ))
            self.feature.append(copy.deepcopy(
                self._original_loader.feature[orig_idx]
            ))
            self.struct_path.append(aug_path)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _get_augmented_path(self, original_idx: int) -> Optional[str]:
        """Resolve the augmented structure path for one original sample.

        Args:
            original_idx: Sample index in ``self._original_loader``.

        Returns:
            Absolute path to the augmented structure file, or ``None`` if this
            sample cannot be augmented (the sample will be skipped).
        """

    def _resolve_path_value(self, path_value: str) -> str:
        """Resolve a raw path string from metadata to an absolute filesystem path."""
        path_obj = Path(path_value)
        if path_obj.is_absolute():
            return str(path_obj)

        resolve_fn = getattr(self._original_loader, "_resolve_struct_path", None)
        if callable(resolve_fn):
            return str(resolve_fn(path_value))

        return str(get_project_root() / path_obj)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Human-readable name used for logging and cache directory naming."""
        return self.__class__.__name__

    def __repr__(self) -> str:
        n_orig = len(self._original_loader)
        n_aug = len(self)
        coverage = (n_aug / n_orig * 100) if n_orig > 0 else 0.0
        return (
            f"{self.__class__.__name__}("
            f"n_original={n_orig}, n_augmented={n_aug}, "
            f"coverage={coverage:.1f}%)"
        )


class MetaFieldAugmentor(BaseAugmentor):
    """Augmentor that reads an alternate structure path directly from metadata.

    V4 structure fields include ``struct_path_mol_uma``, ``struct_path_mol_xtb``,
    and ``struct_path_mol_xrd``.

    Args:
        original_loader: The original data loader.
        field: Metadata key containing the alternate structure path.
        name: Optional display name used for logging and cache subdirectories.
    """

    def __init__(
        self,
        original_loader: BaseDataLoader,
        field: str,
        name: Optional[str] = None,
    ):
        self._field = field
        self._custom_name = name.strip() if isinstance(name, str) and name.strip() else None
        super().__init__(original_loader)

    def _get_augmented_path(self, original_idx: int) -> Optional[str]:
        if original_idx >= len(self._original_loader.meta_data):
            return None

        meta_entry: Any = self._original_loader.meta_data[original_idx]
        if not isinstance(meta_entry, dict):
            return None

        path_value = meta_entry.get(self._field)
        if not isinstance(path_value, str):
            return None

        stripped = path_value.strip()
        if not stripped:
            return None

        return self._resolve_path_value(stripped)

    @property
    def name(self) -> str:
        """Derive a short cache/logging name from the configured metadata field."""
        if self._custom_name is not None:
            return self._custom_name

        if self._field.startswith("struct_path_mol_"):
            return self._field.removeprefix("struct_path_mol_")

        if self._field.startswith("struct_path_"):
            return self._field.removeprefix("struct_path_")

        return self._field
