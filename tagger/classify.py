from pathlib import Path

import numpy as np


def load_model(model_path: str):
    import joblib

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if path.suffix not in {".pkl", ".joblib"}:
        raise ValueError(f"Expected .pkl or .joblib model file, got: {path.suffix}")

    return joblib.load(path)


def classify(embedding: np.ndarray, model, threshold: float) -> list[str]:
    vector = embedding.reshape(1, -1)

    if isinstance(model, dict):
        return _classify_binary_relevance(vector, model, threshold)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vector)
        scores = proba[0] if proba.ndim == 2 else proba
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(vector)[0]
    else:
        raise ValueError("Model must implement predict_proba or decision_function")

    labels = getattr(model, "classes_", [str(i) for i in range(len(scores))])
    return [label for label, score in zip(labels, scores) if score >= threshold]


def _classify_binary_relevance(
    vector: np.ndarray, classifiers: dict, threshold: float
) -> list[str]:
    results = []
    for label, clf in classifiers.items():
        if hasattr(clf, "predict_proba"):
            score = clf.predict_proba(vector)[0][1]
        elif hasattr(clf, "decision_function"):
            score = clf.decision_function(vector)[0]
        else:
            score = float(clf.predict(vector)[0])

        if score >= threshold:
            results.append(label)
    return results
