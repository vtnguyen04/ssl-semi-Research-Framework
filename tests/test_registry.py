"""Tests for the plugin registry."""

from __future__ import annotations

import pytest

from flashssl.core.registry import clear_registry, get, list_plugins, register


# Use a fresh registry for each test
@pytest.fixture(autouse=True)
def _clean_registry() -> None:
    clear_registry()


class TestRegister:
    """Test plugin registration."""

    def test_register_and_get(self) -> None:
        @register("encoder", "test_enc")
        class TestEncoder:
            pass

        cls = get("encoder", "test_enc")
        assert cls is TestEncoder

    def test_duplicate_registration_raises(self) -> None:
        @register("encoder", "dup")
        class First:
            pass

        with pytest.raises(ValueError, match="already registered"):

            @register("encoder", "dup")
            class Second:
                pass

    def test_get_unknown_category_raises(self) -> None:
        with pytest.raises(KeyError, match="Unknown plugin category"):
            get("nonexistent", "foo")

    def test_get_unknown_name_raises(self) -> None:
        @register("loss", "known")
        class KnownLoss:
            pass

        with pytest.raises(KeyError, match="Unknown plugin.*'missing'"):
            get("loss", "missing")


class TestListPlugins:
    """Test plugin listing."""

    def test_list_all(self) -> None:
        @register("encoder", "a")
        class A:
            pass

        @register("loss", "b")
        class B:
            pass

        result = list_plugins()
        assert "encoder" in result
        assert "loss" in result
        assert "a" in result["encoder"]
        assert "b" in result["loss"]

    def test_list_by_category(self) -> None:
        @register("encoder", "x")
        class X:
            pass

        result = list_plugins("encoder")
        assert result == {"encoder": ["x"]}

    def test_list_unknown_category(self) -> None:
        assert list_plugins("imaginary") == {}

    def test_multiple_in_same_category(self) -> None:
        @register("projector", "mlp_a")
        class A:
            pass

        @register("projector", "mlp_b")
        class B:
            pass

        result = list_plugins("projector")
        assert set(result["projector"]) == {"mlp_a", "mlp_b"}
