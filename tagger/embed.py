import os
from pathlib import Path

import numpy as np

os.environ.setdefault("ESSENTIA_LOG_LEVEL", "error")
def _suppress_essentia_logs() -> None:
    try:
        import essentia
        essentia.log.warningActive = False
        essentia.log.infoActive = False
    except Exception:
        pass

_suppress_essentia_logs()

_embedding_model = None
_discogs_model = None

_MODELS_DIR = Path.home() / ".cache" / "tagger" / "models"

_EFFNET_URL = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb"
_EFFNET_FILENAME = "discogs-effnet-bs64-1.pb"

# classification head that outputs 400 Discogs style scores
_DISCOGS_LABELS_URL = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.json"
_DISCOGS_LABELS_FILENAME = "discogs-effnet-bs64-1.json"


def _get_model_path(filename: str, url: str) -> Path:
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = _MODELS_DIR / filename

    if not model_path.exists():
        _download(url, model_path)

    return model_path


def _download(url: str, dest: Path) -> None:
    import urllib.request

    print(f"Downloading {dest.name} (one-time)...")
    urllib.request.urlretrieve(url, dest)
    print("Download complete.")


def _load_embedding_model():
    global _embedding_model

    if _embedding_model is not None:
        return _embedding_model

    try:
        from essentia.standard import TensorflowPredictEffnetDiscogs
    except ImportError as e:
        raise ImportError(
            "essentia-tensorflow is required. Install with: pip install essentia-tensorflow"
        ) from e

    model_path = _get_model_path(_EFFNET_FILENAME, _EFFNET_URL)
    _embedding_model = TensorflowPredictEffnetDiscogs(
        graphFilename=str(model_path),
        output="PartitionedCall:1",
    )
    return _embedding_model


def _load_discogs_model():
    global _discogs_model

    if _discogs_model is not None:
        return _discogs_model

    try:
        from essentia.standard import TensorflowPredictEffnetDiscogs
    except ImportError as e:
        raise ImportError(
            "essentia-tensorflow is required. Install with: pip install essentia-tensorflow"
        ) from e

    model_path = _get_model_path(_EFFNET_FILENAME, _EFFNET_URL)
    # output="PartitionedCall:0" is the 400-class softmax layer
    _discogs_model = TensorflowPredictEffnetDiscogs(
        graphFilename=str(model_path),
        output="PartitionedCall:0",
    )
    return _discogs_model


def _load_discogs_labels() -> list[str]:
    import json

    labels_path = _get_model_path(_DISCOGS_LABELS_FILENAME, _DISCOGS_LABELS_URL)
    with open(labels_path) as f:
        meta = json.load(f)
    return meta["classes"]


def _load_audio(mp3_path: Path) -> np.ndarray:
    try:
        from essentia.standard import MonoLoader
    except ImportError as e:
        raise ImportError(
            "essentia-tensorflow is required. Install with: pip install essentia-tensorflow"
        ) from e

    return MonoLoader(filename=str(mp3_path), sampleRate=16000, resampleQuality=4)()


def embed(mp3_path: Path) -> np.ndarray:
    audio = _load_audio(mp3_path)
    model = _load_embedding_model()
    embeddings = model(audio)
    return np.mean(embeddings, axis=0)


def predict_discogs(mp3_path: Path, threshold: float) -> list[tuple[str, float]]:
    audio = _load_audio(mp3_path)
    model = _load_discogs_model()
    labels = _load_discogs_labels()

    scores = model(audio)
    mean_scores = np.mean(scores, axis=0)

    return sorted(
        [(label, float(score)) for label, score in zip(labels, mean_scores) if score >= threshold],
        key=lambda x: x[1],
        reverse=True,
    )
