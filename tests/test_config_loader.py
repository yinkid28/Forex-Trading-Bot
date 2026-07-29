"""Tests for config_loader — uses temporary YAML files, no real config."""

import pytest
import yaml

from config_loader import load_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_yaml(tmp_path, filename, data):
    """Write a dict as YAML to a temp file and return its path."""
    path = tmp_path / filename
    path.write_text(yaml.dump(data))
    return str(path)


# ---------------------------------------------------------------------------
# TestLoadConfig
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_loads_valid_yaml(self, tmp_path):
        data = {
            "risk_guard": {"max_position_size": 0.10},
            "strategy": {"name": "ma_crossover"},
        }
        path = _write_yaml(tmp_path, "config.yaml", data)

        result = load_config(path)

        assert isinstance(result, dict)
        assert result["risk_guard"]["max_position_size"] == 0.10
        assert result["strategy"]["name"] == "ma_crossover"

    def test_returns_all_keys(self, tmp_path):
        data = {
            "risk_guard": {"max_daily_loss": 100.0},
            "strategy": {"fast_period": 20},
            "extra_section": {"foo": "bar"},
        }
        path = _write_yaml(tmp_path, "config.yaml", data)

        result = load_config(path)

        assert "risk_guard" in result
        assert "strategy" in result
        assert "extra_section" in result


# ---------------------------------------------------------------------------
# TestMissingFile
# ---------------------------------------------------------------------------

class TestMissingFile:
    def test_raises_file_not_found(self, tmp_path):
        bad_path = str(tmp_path / "nonexistent.yaml")

        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config(bad_path)


# ---------------------------------------------------------------------------
# TestMissingKeys
# ---------------------------------------------------------------------------

class TestMissingKeys:
    def test_missing_risk_guard_raises(self, tmp_path):
        data = {"strategy": {"name": "ma_crossover"}}
        path = _write_yaml(tmp_path, "config.yaml", data)

        with pytest.raises(ValueError, match="risk_guard"):
            load_config(path)

    def test_missing_strategy_raises(self, tmp_path):
        data = {"risk_guard": {"max_position_size": 0.10}}
        path = _write_yaml(tmp_path, "config.yaml", data)

        with pytest.raises(ValueError, match="strategy"):
            load_config(path)

    def test_empty_file_raises(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("")

        with pytest.raises(ValueError, match="risk_guard"):
            load_config(str(path))

    def test_both_missing_mentions_both(self, tmp_path):
        data = {"other_key": "value"}
        path = _write_yaml(tmp_path, "config.yaml", data)

        with pytest.raises(ValueError, match="risk_guard") as exc_info:
            load_config(path)
        assert "strategy" in str(exc_info.value)


# ---------------------------------------------------------------------------
# TestCustomPath
# ---------------------------------------------------------------------------

class TestCustomPath:
    def test_accepts_custom_path(self, tmp_path):
        data = {
            "risk_guard": {"max_position_size": 0.50},
            "strategy": {"name": "test_strategy"},
        }
        path = _write_yaml(tmp_path, "my_config.yaml", data)

        result = load_config(path)

        assert result["risk_guard"]["max_position_size"] == 0.50
