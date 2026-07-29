"""Load non-secret configuration from a YAML file.

Secrets (API keys, passwords) stay in .env via python-dotenv.
Everything else lives in config.yaml and is loaded here.
"""

from pathlib import Path

import yaml


_REQUIRED_KEYS = ("risk_guard", "strategy")


def load_config(path: str = "config.yaml") -> dict:
    """Read a YAML config file and return its contents as a dict.

    Validates that all required top-level keys are present.
    Each consumer (risk guard, strategy, etc.) validates its own section.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
        ValueError: If a required top-level key is missing.
    """
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path.resolve()}"
        )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    missing = [key for key in _REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(
            f"Config file is missing required keys: {', '.join(missing)}"
        )

    return config
