"""Tests for the config system."""

from __future__ import annotations

from pathlib import Path

import pytest

from flashssl.core.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PerfConfig,
    TrainingConfig,
    config_from_dict,
    load_config,
    save_config,
)


class TestConfigDefaults:
    """Test default config values."""

    def test_experiment_config_defaults(self) -> None:
        cfg = ExperimentConfig()
        assert cfg.seed == 42
        assert cfg.device == "auto"
        assert cfg.distributed is False
        assert isinstance(cfg.data, DataConfig)
        assert isinstance(cfg.model, ModelConfig)
        assert isinstance(cfg.training, TrainingConfig)
        assert isinstance(cfg.perf, PerfConfig)

    def test_data_config_defaults(self) -> None:
        cfg = DataConfig()
        assert cfg.batch_size == 256
        assert cfg.num_workers == 4
        assert cfg.pin_memory is True

    def test_frozen_config(self) -> None:
        cfg = DataConfig()
        with pytest.raises(AttributeError):
            cfg.batch_size = 128  # type: ignore[misc]


class TestConfigYAML:
    """Test YAML loading and saving."""

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        cfg = ExperimentConfig(name="test_exp", seed=123)
        path = tmp_path / "test_config.yaml"
        save_config(cfg, path)
        loaded = load_config(path)
        assert loaded.name == "test_exp"
        assert loaded.seed == 123

    def test_load_with_overrides(self, tmp_path: Path) -> None:
        cfg = ExperimentConfig(name="base")
        path = tmp_path / "base.yaml"
        save_config(cfg, path)
        loaded = load_config(path, overrides={"seed": 999, "data": {"batch_size": 64}})
        assert loaded.seed == 999
        assert loaded.data.batch_size == 64

    def test_load_nonexistent_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")


class TestConfigFromDict:
    """Test dict-to-config conversion."""

    def test_minimal_dict(self) -> None:
        cfg = config_from_dict({"name": "hello", "seed": 7})
        assert cfg.name == "hello"
        assert cfg.seed == 7

    def test_nested_dict(self) -> None:
        cfg = config_from_dict(
            {
                "data": {"batch_size": 32, "dataset": "imagenet"},
                "training": {"epochs": 50, "method": "byol"},
            }
        )
        assert cfg.data.batch_size == 32
        assert cfg.data.dataset == "imagenet"
        assert cfg.training.epochs == 50
        assert cfg.training.method == "byol"

    def test_empty_dict_gives_defaults(self) -> None:
        cfg = config_from_dict({})
        assert cfg.name == "experiment"
        assert cfg.data.batch_size == 256
