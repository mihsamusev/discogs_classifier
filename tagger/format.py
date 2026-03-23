from pathlib import Path


def clean_label(label: str) -> str:
    parts = label.split("---")
    return parts[-1].lower()


def format_row(mp3_path: Path, labels: list[tuple[str, float]] | list[str]) -> str:
    name = mp3_path.name
    if labels and isinstance(labels[0], tuple):
        parts = [f"{clean_label(l)} ({s:.0%})" for l, s in labels]
    else:
        parts = [clean_label(l) for l in labels]
    tag_part = f"[{', '.join(parts)}]" if parts else "[]"
    return f"{name:<60} → {tag_part}"


def format_error(mp3_path: Path, error: Exception) -> str:
    return f"{mp3_path.name:<60} → [ERROR: {error}]"
