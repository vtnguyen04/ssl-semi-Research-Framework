"""Structured configuration system using dataclasses and YAML.

Provides a composable config hierarchy:
    ExperimentConfig
    ├── DataConfig
    ├── ModelConfig
    ├── TrainingConfig
    └── PerfConfig

Configs can be loaded from YAML, merged with overrides, and serialized back.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Data pipeline configuration."""

    dataset: str = "cifar10"
    data_dir: str = "./data"
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    batch_size: int = 256
    num_views: int = 2
    image_size: int = 32
    augmentation: str = "simclr"


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture configuration."""

    encoder: str = "resnet18"
    projector: str = "mlp"
    projector_hidden_dim: int = 2048
    projector_output_dim: int = 128
    encoder_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop configuration."""

    method: str = "simclr"
    epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 1e-6
    optimizer: str = "adam"
    scheduler: str = "cosine"
    warmup_epochs: int = 10
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    checkpoint_dir: str = "./checkpoints"
    checkpoint_monitor: str = "loss"
    checkpoint_mode: str = "min"
    log_every_n_steps: int = 10
    resume_from: str | None = None


@dataclass(frozen=True)
class PerfConfig:
    """Performance tuning configuration."""

    use_amp: bool = True
    use_compile: bool = False
    compile_mode: str = "reduce-overhead"
    benchmark_cudnn: bool = True
    deterministic: bool = False
    speed_mode: bool = False


@dataclass(frozen=True)
class LossConfig:
    """Loss function configuration."""

    name: str = "info_nce"
    temperature: float = 0.1
    loss_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "experiment"
    seed: int = 42
    device: str = "auto"
    distributed: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    perf: PerfConfig = field(default_factory=PerfConfig)
    loss: LossConfig = field(default_factory=LossConfig)


def _merge_dicts(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep merge overrides into base dict."""
    result = base.copy()
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


def _dict_to_dataclass(cls: type[Any], data: dict[str, Any]) -> Any:
    """Recursively convert a dict to a nested dataclass instance."""
    if not dataclasses.is_dataclass(cls):
        return data

    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}

    for fname, ftype in field_types.items():
        if fname not in data:
            continue
        value = data[fname]

        # Resolve string annotations to actual types
        if isinstance(ftype, str):
            # Handle the common cases we know about
            type_map: dict[str, type[Any]] = {
                "DataConfig": DataConfig,
                "ModelConfig": ModelConfig,
                "TrainingConfig": TrainingConfig,
                "PerfConfig": PerfConfig,
                "LossConfig": LossConfig,
            }
            resolved = type_map.get(ftype)
            if resolved is not None and isinstance(value, dict):
                kwargs[fname] = _dict_to_dataclass(resolved, value)
                continue

        # If the type itself is a dataclass and value is a dict
        if isinstance(ftype, type) and dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            kwargs[fname] = _dict_to_dataclass(ftype, value)
        else:
            kwargs[fname] = value

    return cls(**kwargs)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file with optional overrides.

    Args:
        path: Path to YAML config file.
        overrides: Optional dict of overrides to merge on top.

    Returns:
        Fully constructed ExperimentConfig.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
        ValueError: If the YAML is invalid.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping, got: {type(raw).__name__}")

    if overrides:
        raw = _merge_dicts(raw, overrides)

    return _dict_to_dataclass(ExperimentConfig, raw)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Serialize an ExperimentConfig to a YAML file.

    Args:
        config: The config to save.
        path: Output file path.
    """
    path = Path(path)
    os.makedirs(path.parent, exist_ok=True)
    data = dataclasses.asdict(config)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Create an ExperimentConfig from a plain dict.

    Args:
        data: Dict matching ExperimentConfig structure.

    Returns:
        ExperimentConfig instance.
    """
    return _dict_to_dataclass(ExperimentConfig, data)
