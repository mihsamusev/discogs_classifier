from pathlib import Path

from tagger.format import format_row, format_error, clean_label


def test_clean_label_strips_prefix():
    assert clean_label("Electronic---Tech House") == "tech house"


def test_clean_label_no_prefix():
    assert clean_label("Bassline") == "bassline"


def test_clean_label_multiple_separators():
    assert clean_label("A---B---Drum & Bass") == "drum & bass"


def test_format_row_with_scored_labels():
    path = Path("/music/track.mp3")
    result = format_row(path, [("Electronic---Tech House", 0.82), ("Electronic---Techno", 0.41)])
    assert "tech house (82%)" in result
    assert "techno (41%)" in result
    assert "→" in result


def test_format_row_with_plain_labels():
    path = Path("/music/track.mp3")
    result = format_row(path, ["Electronic---Tech House"])
    assert "tech house" in result


def test_format_row_empty_labels():
    path = Path("/music/track.mp3")
    result = format_row(path, [])
    assert "[]" in result


def test_format_error():
    path = Path("/music/bad.mp3")
    result = format_error(path, ValueError("corrupt file"))
    assert "bad.mp3" in result
    assert "ERROR" in result
    assert "corrupt file" in result


def test_format_row_alignment():
    short = format_row(Path("a.mp3"), [("X---y", 0.5)])
    long_ = format_row(Path("a_very_long_filename_here.mp3"), [("X---y", 0.5)])
    assert short.index("→") == long_.index("→")
