"""Seed utilities for reproducibility."""

import os


def get_seed() -> int:
    """Get random seed from environment variable or use default.

    Returns:
        Random seed value from RANDOM_SEED environment variable,
        or 42 if not set.

    Example:
        >>> import os
        >>> os.environ['RANDOM_SEED'] = '123'
        >>> get_seed()
        123
        >>> del os.environ['RANDOM_SEED']
        >>> get_seed()
        42
    """
    seed_str = os.environ.get('RANDOM_SEED', '42')
    try:
        seed = int(seed_str)
        return seed
    except ValueError:
        raise ValueError(
            f"Invalid RANDOM_SEED environment variable: '{seed_str}'. "
            f"Must be an integer."
        )
