"""Base class for data loaders."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List

from src.utils.path import resolve_from_project_root


class BaseDataLoader(ABC):
    """Common interface for the V4 loader and structure augmentors.

    Attributes:
        meta_data: List of metadata dictionaries for all compounds
        feature: List of feature dictionaries for all compounds
        struct_path: List of structure file paths for all compounds
    """

    def __init__(self, data_dir: str):
        """Initialize the data loader.

        Args:
            data_dir: Path to the dataset directory (relative to project root or absolute)
        """
        # Convert to absolute path (project_root + data_dir if relative, or use as-is if absolute)
        data_dir_path = Path(data_dir)
        if data_dir_path.is_absolute():
            self.data_dir = data_dir_path
        else:
            self.data_dir = resolve_from_project_root(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        # Initialize three list attributes
        self.meta_data: List[Any] = []
        self.feature: List[Any] = []
        self.struct_path: List[str] = []

    @abstractmethod
    def _load_all_data(self):
        """Load all data and populate meta_data, feature, and struct_path lists.

        This method should be implemented by subclasses to load version-specific
        data and populate the three list attributes.
        """
        pass

    def __len__(self) -> int:
        """Return number of compounds."""
        return len(self.meta_data)

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(data_dir={self.data_dir}, n_compounds={len(self)})"

    def get_compound_ids(self, data_idx: int) -> str:
        """Get compound ID for a specific data index.

        Args:
            data_idx: Index of the data sample

        Returns:
            The compound ID string
        """
        return self.meta_data[data_idx]['compound_id']
