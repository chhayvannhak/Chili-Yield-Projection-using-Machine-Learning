"""Shared helpers: config loading and project-relative paths."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    """Read the YAML config file into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(rel: str | Path, make_parent: bool = False) -> Path:
    """Resolve a config path against the project root (works from any CWD, e.g. notebooks/)."""
    p = Path(rel)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    if make_parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p
