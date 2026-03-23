import numpy as np
import pytest

from tagger.classify import classify, _classify_binary_relevance


class _FakeClf:
    def __init__(self, score):
        self._score = score
        self.classes_ = ["no", "yes"]

    def predict_proba(self, X):
        return np.array([[1 - self._score, self._score]])


class _FakeMultiLabelClf:
    def __init__(self, scores, labels):
        self.classes_ = labels
        self._scores = scores

    def predict_proba(self, X):
        return np.array([[1 - s, s] for s in self._scores])


def test_classify_binary_relevance_above_threshold():
    classifiers = {
        "tech-house": _FakeClf(0.9),
        "melodic": _FakeClf(0.2),
    }
    vec = np.zeros(1280)
    result = _classify_binary_relevance(vec.reshape(1, -1), classifiers, threshold=0.5)
    assert result == ["tech-house"]


def test_classify_binary_relevance_all_below():
    classifiers = {
        "tech-house": _FakeClf(0.1),
        "melodic": _FakeClf(0.2),
    }
    vec = np.zeros(1280)
    result = _classify_binary_relevance(vec.reshape(1, -1), classifiers, threshold=0.5)
    assert result == []


def test_classify_binary_relevance_all_above():
    classifiers = {
        "tech-house": _FakeClf(0.9),
        "melodic": _FakeClf(0.8),
    }
    vec = np.zeros(1280)
    result = _classify_binary_relevance(vec.reshape(1, -1), classifiers, threshold=0.5)
    assert set(result) == {"tech-house", "melodic"}


def test_classify_dispatches_to_binary_relevance():
    classifiers = {
        "bouncy": _FakeClf(0.8),
        "dark": _FakeClf(0.3),
    }
    vec = np.zeros(1280)
    result = classify(vec, classifiers, threshold=0.5)
    assert result == ["bouncy"]


def test_classify_raises_on_unsupported_model():
    class _BadModel:
        pass

    with pytest.raises(ValueError):
        classify(np.zeros(1280), _BadModel(), threshold=0.5)


def test_classify_threshold_boundary():
    classifiers = {"label": _FakeClf(0.5)}
    vec = np.zeros(1280)
    assert classify(vec, classifiers, threshold=0.5) == ["label"]
    assert classify(vec, classifiers, threshold=0.51) == []
