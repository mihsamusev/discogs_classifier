import argparse
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path

from tagger.cli import run, build_parser


def _args(**kwargs):
    defaults = dict(folder="/fake", mode="discogs", model=None, threshold=0.15, output="text")
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_custom_mode_requires_model():
    args = _args(mode="custom", model=None)
    result = run(args)
    assert result == 1


def test_discogs_mode_does_not_require_model(tmp_path):
    (tmp_path / "track.mp3").write_bytes(b"fake")

    with patch("tagger.cli.predict_discogs", return_value=["Electronic---Tech House"]):
        args = _args(folder=str(tmp_path), mode="discogs", model=None)
        result = run(args)

    assert result == 0


def test_custom_mode_loads_and_uses_model(tmp_path):
    (tmp_path / "track.mp3").write_bytes(b"fake")

    fake_model = MagicMock()
    with patch("tagger.cli.load_model", return_value=fake_model), \
         patch("tagger.cli.embed", return_value=MagicMock()), \
         patch("tagger.cli.classify", return_value=["tech-house"]):
        args = _args(folder=str(tmp_path), mode="custom", model="model.pkl")
        result = run(args)

    assert result == 0


def test_discogs_mode_is_default():
    parser = build_parser()
    args = parser.parse_args(["/some/folder"])
    assert args.mode == "discogs"
    assert args.threshold == 0.15


def test_custom_mode_default_threshold():
    parser = build_parser()
    args = parser.parse_args(["/some/folder", "--mode", "custom", "--model", "m.pkl"])
    assert args.threshold == 0.15
