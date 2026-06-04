import re
from pathlib import Path


_SAFE_FILE_UNIQUE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_EXTENSION = re.compile(r"^\.?[A-Za-z0-9]+$")


def attachment_path(data_dir: str | Path, *, file_unique_id: str, extension: str) -> Path:
    if not isinstance(file_unique_id, str) or not _SAFE_FILE_UNIQUE_ID.fullmatch(
        file_unique_id
    ):
        raise ValueError("file_unique_id contains unsafe characters")

    if not isinstance(extension, str) or not _SAFE_EXTENSION.fullmatch(extension):
        raise ValueError("extension must be a single safe extension segment")

    root = Path(data_dir) / "attachments" / "telegram"
    root.mkdir(parents=True, exist_ok=True)
    clean_extension = extension if extension.startswith(".") else f".{extension}"
    candidate = root / f"{file_unique_id}{clean_extension}"

    root_resolved = root.resolve()
    candidate_resolved = candidate.resolve()
    try:
        candidate_resolved.relative_to(root_resolved)
    except ValueError as error:
        raise ValueError("attachment path escapes telegram attachment directory") from error

    return candidate
