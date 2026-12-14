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
    """Loads the YAML config and applies command-line overrides.

    Args:
        path: Config file to read. Defaults to ``config/config.yaml``.
        overrides: ``section.key=value`` strings. Values are parsed as YAML,
            so ``train.epochs=5`` gives an int and ``train.zero_ratio=null``
            gives None.

    Returns:
        The config as a nested dict.

    Raises:
        ValueError: If an override is malformed.
    """
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        set_by_path(cfg, item)
    return cfg


def set_by_path(cfg: dict, item: str) -> None:
    """Sets one nested config value in place from a ``section.key=value`` string.

    Missing intermediate sections are created.

    Args:
        cfg: Config dict to modify.
        item: Override such as ``train.epochs=5``; the value is parsed as YAML.

    Raises:
        ValueError: If ``item`` has no ``=`` or a path component is not a dict.
    """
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
    """Returns a copy of the config with values written into one section.

    Args:
        cfg: Original config; it is not modified.
        section: Top-level section to update, e.g. ``"train"``.
        **values: Keys to set. Values that are None are ignored, so unset
            CLI options keep the config value.

    Returns:
        A deep copy of ``cfg`` with ``cfg[section]`` updated.
    """
    out = copy.deepcopy(cfg)
    out.setdefault(section, {}).update({k: v for k, v in values.items() if v is not None})
    return out


def resolve(path) -> Path:
    """Resolves a path relative to the repository root.

    Args:
        path: Absolute or repo-relative path; ``~`` is expanded.

    Returns:
        An absolute path.
    """
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def ensure_dir(path) -> Path:
    """Resolves a path with :func:`resolve` and creates the directory.

    Args:
        path: Absolute or repo-relative directory path.

    Returns:
        The absolute path of the (now existing) directory.
    """
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def timestamp_name(t: datetime) -> str:
    """Formats a time as a file name stem.

    Args:
        t: Time to format.

    Returns:
        ``yyyy_mm_dd_hh_mm_ss_micro``, e.g. ``2023_11_06_16_13_11_011224``.
    """
    return t.strftime(TIMESTAMP_FORMAT)


def parse_timestamp_name(name: str) -> datetime:
    """Parses a timestamp file name produced by :func:`timestamp_name`.

    Args:
        name: File name or stem, with or without extension. The microseconds
            part is optional (``2023_11_06_16_13_11.wav`` is accepted).

    Returns:
        The parsed time.

    Raises:
        ValueError: If the name is not a timestamp.
    """
    stem = Path(name).stem
    try:
        return datetime.strptime(stem, TIMESTAMP_FORMAT)
    except ValueError:
        return datetime.strptime(stem, "%Y_%m_%d_%H_%M_%S")
