from pathlib import Path


def attachment_path(data_dir: str | Path, *, file_unique_id: str, extension: str) -> Path:
    root = Path(data_dir) / "attachments" / "telegram"
    root.mkdir(parents=True, exist_ok=True)
    clean_extension = extension if extension.startswith(".") else f".{extension}"
    return root / f"{file_unique_id}{clean_extension}"
