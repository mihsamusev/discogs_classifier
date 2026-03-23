# tagger

Predict genre labels for a folder of MP3s using Discogs-Effnet embeddings.

## Install

```bash
curl -fsSL https://pixi.sh/install.sh | sh
git clone <your-repo>
cd tagger
pixi install
```

The Discogs-Effnet model (~50MB) and labels JSON download automatically on first run.

## Environments

| Environment | What it adds | When to use |
|---|---|---|
| `default` | Python, numpy, joblib, essentia | Running the tagger |
| `dev` | + pytest, pytest-cov | Running tests |
| `train` | + scikit-learn, xgboost | Training a custom model |
| `full` | all of the above | Development + training |

```bash
pixi install -e dev
pixi install -e train
pixi install -e full
```

## Usage

### Discogs mode (no training needed)

Uses the raw Discogs-Effnet 400-class output out of the box:

```bash
pixi run tag /path/to/mp3s
```

Output:
```
01 - Track.mp3                               → [Electronic---Tech House, Electronic---Techno]
02 - Another.mp3                             → [Electronic---Deep House]
03 - Unknown.mp3                             → []
```

### Custom mode (your own labels)

First label your songs and train a model, then:

```bash
pixi run tag /path/to/mp3s --mode custom --model model.pkl
```

### Training

Create a CSV where each row is a filename followed by its labels:

```
01 - Track.mp3,tech-house,bouncy
02 - Another.mp3,melodic-house,atmospheric
```

Then train:

```bash
pixi run -e train train --labels labels.csv --mp3s /path/to/mp3s --out model.pkl
```

## Options

```
tagger <folder> [--mode discogs|custom] [--model PATH] [--threshold FLOAT] [--output text|csv|json]

--mode        discogs (default) or custom
--model       path to trained .pkl — required when --mode custom
--threshold   minimum score to include a label (default: 0.15)
--output      text (default), csv, or json
```

## Development

```bash
pixi run -e dev test
pixi run -e dev test-cov
```

## Tips

- In discogs mode, lower `--threshold` to get more tags, raise it to get only the most confident ones
- In custom mode, aim for 80-100 examples per label and keep to 10-15 labels max with 1500 songs
- Labels with fewer than 2 positive examples are skipped during training with a warning
