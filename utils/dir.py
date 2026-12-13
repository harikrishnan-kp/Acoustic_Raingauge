from pathlib import Path


def get_base_dir() -> Path:
    """Repository root (the folder containing main.py)."""
    return Path(__file__).resolve().parent.parent


def _ensure_dir(name: str) -> Path:
    directory = get_base_dir() / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_model_dir() -> Path:
    """Folder holding the trained model weights (created by setup.sh)."""
    return _ensure_dir("model")


def get_logs_dir() -> Path:
    return _ensure_dir("logs")


def get_data_dir() -> Path:
    """Folder where recorded wav clips are stored in training mode."""
    return _ensure_dir("data")


def get_config_dir() -> Path:
    return _ensure_dir("config")


def create_folder(directory) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
