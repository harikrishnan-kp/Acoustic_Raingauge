"""Configuration loading and path helpers."""
from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.yaml"

TIMESTAMP_FORMAT = "%Y_%m_%d_%H_%M_%S_%f"  # wav file names, session folders
CSV_TIME_FORMAT = "%Y-%m-%d %H:%M:%S.%f"   # time column of label / estimate CSVs


def load_config(path: Optional[Path] = None, overrides: Iterable[str] = ()) -> dict:
    """
    Load the YAML config and apply ``section.key=value`` overrides
    (values are parsed as YAML, so ``train.epochs=5`` gives an int).
    """
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        set_by_path(cfg, item)
    return cfg


def set_by_path(cfg: dict, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override must look like section.key=value, got '{item}'")
    key, raw = item.split("=", 1)
    *parents, leaf = key.strip().split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set '{key}': '{part}' is not a section")
    node[leaf] = yaml.safe_load(raw)


def merged(cfg: dict, section: str, **values) -> dict:
    """Copy of ``cfg`` with non-None ``values`` written into ``cfg[section]``."""
    out = copy.deepcopy(cfg)
    out.setdefault(section, {}).update({k: v for k, v in values.items() if v is not None})
    return out


def resolve(path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def ensure_dir(path) -> Path:
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def timestamp_name(t: datetime) -> str:
    return t.strftime(TIMESTAMP_FORMAT)


def parse_timestamp_name(name: str) -> datetime:
    """Parse ``yyyy_mm_dd_hh_mm_ss_micro[.wav]`` (microseconds optional)."""
    stem = Path(name).stem
    try:
        return datetime.strptime(stem, TIMESTAMP_FORMAT)
    except ValueError:
        return datetime.strptime(stem, "%Y_%m_%d_%H_%M_%S")
