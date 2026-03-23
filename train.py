"""
train.py — one-off script to train your multi-label classifier.

Usage:
    python train.py --labels labels.csv --mp3s /path/to/mp3s --out model.pkl

labels.csv format:
    filename,label1,label2,...
    track01.mp3,tech-house,bouncy
    track02.mp3,melodic-house
"""

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from tagger.discover import discover
from tagger.embed import embed


def load_labels(csv_path: str) -> dict[str, list[str]]:
    result = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            filename = row[0].strip()
            labels = [l.strip() for l in row[1:] if l.strip()]
            result[filename] = labels
    return result


def collect_all_labels(label_map: dict[str, list[str]]) -> list[str]:
    seen = set()
    ordered = []
    for labels in label_map.values():
        for l in labels:
            if l not in seen:
                seen.add(l)
                ordered.append(l)
    return ordered


def build_dataset(
    mp3_folder: str,
    label_map: dict[str, list[str]],
    all_labels: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    mp3s = discover(mp3_folder)
    mp3_index = {p.name: p for p in mp3s}

    X_rows, y_rows, used_files = [], [], []

    for filename, labels in label_map.items():
        if filename not in mp3_index:
            print(f"Warning: {filename} not found in folder, skipping", file=sys.stderr)
            continue

        try:
            embedding = embed(mp3_index[filename])
        except Exception as e:
            print(f"Warning: failed to embed {filename}: {e}", file=sys.stderr)
            continue

        label_vec = np.array([1 if l in labels else 0 for l in all_labels], dtype=np.float32)
        X_rows.append(embedding)
        y_rows.append(label_vec)
        used_files.append(filename)

    X = np.stack(X_rows)
    y = np.stack(y_rows)
    return X, y, used_files


def train_binary_relevance(
    X: np.ndarray,
    y: np.ndarray,
    all_labels: list[str],
) -> dict:
    classifiers = {}

    for i, label in enumerate(all_labels):
        y_label = y[:, i]
        positive = int(y_label.sum())
        negative = int((1 - y_label).sum())

        if positive < 2:
            print(f"Skipping '{label}' — only {positive} positive example(s)", file=sys.stderr)
            continue

        clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)

        if positive >= 5:
            scores = cross_val_score(clf, X, y_label, cv=min(5, positive), scoring="f1")
            print(f"  {label:<30} pos={positive:<4} neg={negative:<4} cv_f1={scores.mean():.3f} ±{scores.std():.3f}")
        else:
            print(f"  {label:<30} pos={positive:<4} neg={negative:<4} (too few for CV)")

        clf.fit(X, y_label)
        classifiers[label] = clf

    return classifiers


def main():
    parser = argparse.ArgumentParser(description="Train the genre label classifier")
    parser.add_argument("--labels", required=True, help="CSV file with filename,label1,label2 rows")
    parser.add_argument("--mp3s", required=True, help="Folder containing MP3 files")
    parser.add_argument("--out", default="model.pkl", help="Output model path (default: model.pkl)")
    args = parser.parse_args()

    print("Loading labels...")
    label_map = load_labels(args.labels)
    all_labels = collect_all_labels(label_map)
    print(f"Found {len(label_map)} labeled tracks, {len(all_labels)} unique labels: {all_labels}")

    print("\nExtracting embeddings (this takes a while)...")
    X, y, used = build_dataset(args.mp3s, label_map, all_labels)
    print(f"Dataset: {len(used)} tracks × {X.shape[1]} features × {len(all_labels)} labels")

    print("\nTraining classifiers...")
    classifiers = train_binary_relevance(X, y, all_labels)

    joblib.dump(classifiers, args.out)
    print(f"\nModel saved to {args.out} ({len(classifiers)} label classifiers)")


if __name__ == "__main__":
    main()
