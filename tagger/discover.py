from pathlib import Path


def discover(folder: str) -> list[Path]:
    folder_path = Path(folder)

    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {folder}")

    mp3s = sorted(folder_path.glob("*.mp3"))

    valid = []
    for path in mp3s:
        if path.stat().st_size == 0:
            continue
        valid.append(path)

    return valid
