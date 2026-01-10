"""Path validation utilities for PAL MCP Server."""

from pathlib import Path

__all__ = ["validate_config_path"]


def validate_config_path(config_path: str) -> Path:
    """Validate config path is within project conf/ directory.

    Args:
        config_path: Path to config file (relative or absolute)

    Returns:
        Resolved Path object

    Raises:
        ValueError: If path is outside allowed directory
    """
    # Get project root (utils/ -> project root)
    project_root = Path(__file__).parent.parent
    allowed_dir = project_root / "conf"

    # Resolve the provided path relative to CWD if it's relative
    # We want to ensure we are working with absolute paths for the check
    resolved = Path(config_path).resolve()
    resolved_allowed = allowed_dir.resolve()

    try:
        # Use relative_to for strict path containment check
        # This prevents partial matches like /conf-secret vs /conf
        resolved.relative_to(resolved_allowed)
    except ValueError:
        raise ValueError(
            f"Config path must be within {resolved_allowed} directory: {config_path}"
        )

    return resolved
