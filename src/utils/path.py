"""Path utilities for the project."""

from pathlib import Path


def get_project_root() -> Path:
    """Get the project root directory.

    This function automatically identifies the project root by looking for
    marker files/directories like .git, pyproject.toml, setup.py, or requirements.txt.

    Returns:
        Path: Absolute path to the project root directory

    Raises:
        RuntimeError: If project root cannot be determined
    """
    # Start from the current file's directory
    current_path = Path(__file__).resolve()

    # Traverse up the directory tree to find the project root
    for parent in [current_path, *current_path.parents]:
        # Check for common project root markers
        if (parent / '.git').exists() or \
           (parent / 'pyproject.toml').exists() or \
           (parent / 'setup.py').exists() or \
           ((parent / 'requirements.txt').exists() and (parent / 'src').exists()):
            return parent

    # If we reach here, we couldn't find the project root
    raise RuntimeError(
        f"Could not determine project root. Searched from {current_path} up to root."
    )


def resolve_from_project_root(relative_path: str) -> Path:
    """Resolve a relative path from the project root.

    Args:
        relative_path: Relative path from project root (e.g., "dataset/mb-dataset-latest-20251216")

    Returns:
        Path: Absolute path resolved from project root
    """
    project_root = get_project_root()
    return (project_root / relative_path).resolve()
