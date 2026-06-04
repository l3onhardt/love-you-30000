from pathlib import Path


def resolve_data_dir(value: str) -> Path:
    return Path(value).expanduser().resolve()


def database_path(data_dir: str) -> Path:
    return resolve_data_dir(data_dir) / "state.db"


def attachments_dir(data_dir: str) -> Path:
    return resolve_data_dir(data_dir) / "attachments"
