import argparse
import sys

from tqdm import tqdm

from .classify import classify, load_model
from .discover import discover
from .embed import embed, predict_discogs
from .format import format_error, format_row, clean_label


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tagger",
        description="Predict genre labels for a folder of MP3s using Discogs-Effnet embeddings.",
    )
    parser.add_argument(
        "folder",
        help="Path to folder containing MP3 files",
    )
    parser.add_argument(
        "--mode",
        choices=["discogs", "custom"],
        default="discogs",
        help="discogs: use raw Discogs-Effnet 400-class output (no model needed). custom: use your trained classifier (requires --model). Default: discogs",
    )
    parser.add_argument(
        "--model",
        metavar="PATH",
        help="Path to trained classifier (.pkl or .joblib). Required when --mode custom",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        metavar="FLOAT",
        help="Minimum score to include a label (default: 0.15 for discogs, 0.5 recommended for custom)",
    )
    parser.add_argument(
        "--output",
        choices=["text", "csv", "json"],
        default="text",
        help="Output format (default: text)",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    if args.mode == "custom" and not args.model:
        print("Error: --model is required when using --mode custom", file=sys.stderr)
        return 1

    try:
        mp3s = discover(args.folder)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not mp3s:
        print(f"No MP3 files found in: {args.folder}", file=sys.stderr)
        return 1

    model = None
    if args.mode == "custom":
        try:
            model = load_model(args.model)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error loading model: {e}", file=sys.stderr)
            return 1

    results = []
    for mp3 in tqdm(mp3s, desc="Tagging", unit="song"):
        try:
            if args.mode == "discogs":
                labels = predict_discogs(mp3, threshold=args.threshold)
            else:
                embedding = embed(mp3)
                labels = classify(embedding, model, threshold=args.threshold)
            results.append((mp3, labels, None))
        except Exception as e:
            results.append((mp3, [], e))

    _print_results(results, args.output)
    return 0


def _print_results(results: list, output_format: str) -> None:
    if output_format == "json":
        import json
        payload = []
        for mp3, labels, err in results:
            if labels and isinstance(labels[0], tuple):
                label_data = [{"label": clean_label(l), "score": round(s, 4)} for l, s in labels]
            else:
                label_data = [{"label": clean_label(l)} for l in labels]
            payload.append({"file": mp3.name, "labels": label_data, "error": str(err) if err else None})
        print(json.dumps(payload, indent=2))
        return

    if output_format == "csv":
        import csv
        writer = csv.writer(sys.stdout)
        writer.writerow(["file", "labels", "error"])
        for mp3, labels, err in results:
            if labels and isinstance(labels[0], tuple):
                label_str = "|".join(f"{clean_label(l)}:{s:.0%}" for l, s in labels)
            else:
                label_str = "|".join(clean_label(l) for l in labels)
            writer.writerow([mp3.name, label_str, str(err) if err else ""])
        return

    for mp3, labels, err in results:
        if err:
            print(format_error(mp3, err))
        else:
            print(format_row(mp3, labels))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(run(args))
