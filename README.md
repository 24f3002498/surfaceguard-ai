# SurfaceGuard AI – Industrial Surface Anomaly Detection using Deep Learning

Pixel-level segmentation of four defect types (`defect_a`–`defect_d`) on 800×128 industrial surface images. Predictions are written as run-length-encoded (RLE) masks for the *Industrial Surface Defect Detection* competition.

## Method

| Stage | What it does |
|---|---|
| EDA | Class balance, label cardinality, mask sizes, spatial heatmaps, RLE/ID integrity checks → [`reports/eda_summary.md`](reports/eda_summary.md) |
| Split & sampling | Stratified 85/15 split on the 4-bit defect-combination label; weighted sampler oversamples rare defects (a, b) and down-weights clean images |
| Augmentation | Horizontal/vertical flips, brightness/contrast jitter |
| Models | U-Net and U-Net++ with ImageNet ResNet encoders (`segmentation-models-pytorch`), each with an auxiliary image-level classification head; a grayscale U-Net trained from scratch as a baseline |
| Loss | BCE + per-class Dice + auxiliary classification BCE |
| Training | AdamW, OneCycle LR, mixed precision, EMA weights, 30 epochs, optional Weights & Biases logging |
| Inference | Top-3 ensemble with 4-way flip TTA; per-class probability threshold, classifier gate and minimum-area filter tuned on validation |
| Validation metric | Proxy score = 0.7 × foreground Dice + 0.3 × empty-mask accuracy |

## Repository layout

```
surfaceguard-ai/
├── notebooks/        surfaceguard-training-pipeline.ipynb  (end-to-end Kaggle notebook)
├── src/surfaceguard/ reusable package: data, models, losses, metrics, train, inference, rle
├── scripts/          train.py · tune_thresholds.py · compare_models.py · make_submission.py
├── tests/            RLE round-trip + CPU end-to-end smoke test
├── reports/          eda_summary.md, figures/
├── models/           weights (git-ignored), thresholds.json (tracked)
├── data/             raw/ (git-ignored), processed/ (summary tables)
├── requirements.txt · pyproject.toml · .github/workflows/tests.yml
└── README.md
```

## Setup

```bash
git clone https://github.com/24f3002498/surfaceguard-ai.git
cd surfaceguard-ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[tracking,dev]"                      # or: pip install -r requirements.txt
```

Download the competition data into `data/raw/` (see [`data/raw/README.md`](data/raw/README.md)).

## Reproduce

```bash
# 1. train all four configurations (30 epochs each; GPU strongly recommended)
python scripts/train.py --no-wandb            # add --wandb-entity/--wandb-project to log to W&B

# 2. tune thresholds on the validation split -> models/thresholds.json
python scripts/tune_thresholds.py

# 3. (optional) metrics table for every run -> reports/model_comparison.csv
python scripts/compare_models.py

# 4. write the submission file
python scripts/make_submission.py --output submission.csv
```

Useful flags: `--data-dir`, `--out-dir`, `--epochs`, `--runs resnet34-lr3e-4` (train a subset), `--ensemble-size`.
For W&B, run `wandb login` or set `WANDB_API_KEY`; never commit keys.

### Tests

```bash
SURFACEGUARD_NO_PRETRAINED=1 pytest -q       # synthetic data, CPU, no downloads
```

### Notebook

`notebooks/surfaceguard-training-pipeline.ipynb` is the original Kaggle notebook. It uses `/kaggle/...` paths and `kaggle_secrets` for the W&B key, so run it on Kaggle or edit `DATA_DIR`, `OUT_DIR` and the `wandb.login` cells. The scripts above run the same pipeline as a package, anywhere.

## Results

Validation metrics are produced by `scripts/compare_models.py` (`reports/model_comparison.csv`) and `scripts/tune_thresholds.py` (`models/thresholds.json`, which holds the tuned per-class scores). Add the final numbers here after your run.

## Data note

Data and model weights are not stored in this repository. See `data/raw/README.md` and `models/README.md`.
