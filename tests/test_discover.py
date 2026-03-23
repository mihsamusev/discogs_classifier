import pytest
from pathlib import Path

from tagger.discover import discover


def test_discover_returns_mp3s(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"fake")
    (tmp_path / "b.mp3").write_bytes(b"fake")
    (tmp_path / "c.txt").write_bytes(b"fake")

    result = discover(str(tmp_path))

    assert len(result) == 2
    assert all(p.suffix == ".mp3" for p in result)


def test_discover_skips_empty_files(tmp_path):
    (tmp_path / "good.mp3").write_bytes(b"fake")
    (tmp_path / "empty.mp3").write_bytes(b"")

    result = discover(str(tmp_path))

    assert len(result) == 1
    assert result[0].name == "good.mp3"


def test_discover_returns_sorted(tmp_path):
    (tmp_path / "c.mp3").write_bytes(b"x")
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "b.mp3").write_bytes(b"x")

    result = discover(str(tmp_path))

    assert [p.name for p in result] == ["a.mp3", "b.mp3", "c.mp3"]


def test_discover_empty_folder(tmp_path):
    result = discover(str(tmp_path))
    assert result == []


def test_discover_missing_folder():
    with pytest.raises(FileNotFoundError):
        discover("/nonexistent/path")


def test_discover_file_instead_of_folder(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(NotADirectoryError):
        discover(str(f))
