"""Plugin registry with decorator-based registration and auto-discovery.

Usage:
    @register("encoder", "resnet18")
    class ResNet18Encoder(nn.Module):
        ...

    cls = get("encoder", "resnet18")
    encoder = cls(**kwargs)
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any

# category -> name -> class
_REGISTRY: dict[str, dict[str, type[Any]]] = {}


def register(category: str, name: str) -> Any:
    """Register a class under a category and name.

    Args:
        category: Plugin category (e.g., "encoder", "loss", "augmentation").
        name: Unique name within the category.

    Returns:
        Decorator that registers the class.

    Raises:
        ValueError: If a plugin with the same category and name already exists.
    """

    def decorator(cls: type[Any]) -> type[Any]:
        bucket = _REGISTRY.setdefault(category, {})
        if name in bucket:
            raise ValueError(
                f"Plugin '{name}' already registered in category '{category}' "
                f"(existing: {bucket[name].__qualname__}, new: {cls.__qualname__})"
            )
        bucket[name] = cls
        return cls

    return decorator


def get(category: str, name: str) -> type[Any]:
    """Retrieve a registered plugin class.

    Args:
        category: Plugin category.
        name: Plugin name within the category.

    Returns:
        The registered class.

    Raises:
        KeyError: If category or name is not found.
    """
    if category not in _REGISTRY:
        raise KeyError(f"Unknown plugin category: '{category}'. Available: {list(_REGISTRY)}")
    bucket = _REGISTRY[category]
    if name not in bucket:
        raise KeyError(
            f"Unknown plugin '{name}' in category '{category}'. Available: {list(bucket)}"
        )
    return bucket[name]


def list_plugins(category: str | None = None) -> dict[str, list[str]]:
    """List all registered plugins, optionally filtered by category.

    Args:
        category: If provided, only list plugins in this category.

    Returns:
        Dict mapping category names to lists of plugin names.
    """
    if category is not None:
        if category not in _REGISTRY:
            return {}
        return {category: list(_REGISTRY[category])}
    return {cat: list(names) for cat, names in _REGISTRY.items()}


def clear_registry() -> None:
    """Clear all registered plugins. Useful for testing."""
    _REGISTRY.clear()


def auto_discover(package_name: str) -> None:
    """Import all submodules of a package to trigger @register decorators.

    Args:
        package_name: Fully qualified package name (e.g., 'flashssl.models.encoders').
    """
    package = importlib.import_module(package_name)
    if not hasattr(package, "__path__"):
        return
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        package.__path__, prefix=package.__name__ + "."
    ):
        importlib.import_module(modname)
