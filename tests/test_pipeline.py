"""End-to-end smoke test on a tiny synthetic dataset (CPU, no downloads)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from surfaceguard.config import DEFECTS, H, W
from surfaceguard.losses import SegLoss
from surfaceguard.models import build_model
from surfaceguard.rle import rle_encode

ROOT = Path(__file__).resolve().parents[1]


def test_model_and_loss_shapes():
    m = build_model("scratch")
    x = torch.randn(2, 3, H, W)
    seg, cls = m(x)
    assert seg.shape == (2, 4, H, W) and cls.shape == (2, 4)
    y = (torch.rand(2, 4, H, W) > 0.9).float()
    loss = SegLoss()(seg, cls, y)
    assert torch.isfinite(loss)


def _make_dataset(root, n_train=40, n_test=6):
    rng = np.random.default_rng(0)
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir()
    rows = []
    for i in range(n_train):
        iid = f"tr{i:03d}"
        Image.fromarray(rng.integers(0, 255, (H, W), dtype=np.uint8)).convert("RGB").save(root / "train" / f"{iid}.jpg")
        combo = ["0000", "0010", "1000", "0001"][i % 4]  # few combos so the stratified split works
        for d, flag in zip(DEFECTS, combo):
            mask = np.zeros((H, W), dtype=np.uint8)
            if flag == "1":
                r, c = rng.integers(0, H - 20), rng.integers(0, W - 60)
                mask[r:r + 15, c:c + 50] = 1
            rows.append({"image_id": iid, "defect_type": d, "mask_rle": rle_encode(mask).strip() or np.nan,
                         "width": W, "height": H})
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
    srows = []
    for i in range(n_test):
        iid = f"te{i:03d}"
        Image.fromarray(rng.integers(0, 255, (H, W), dtype=np.uint8)).convert("RGB").save(root / "test" / f"{iid}.jpg")
        srows += [{"image_id": iid, "defect_type": d, "mask_rle": ""} for d in DEFECTS]
    pd.DataFrame(srows).to_csv(root / "sample_submission.csv", index=False)


def test_train_tune_submit(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    _make_dataset(data)
    env = {**__import__("os").environ, "SURFACEGUARD_NO_PRETRAINED": "1", "PYTHONPATH": str(ROOT / "src")}
    common = ["--data-dir", str(data), "--out-dir", str(out), "--num-workers", "0", "--batch-size", "4"]

    def run(script, *extra):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *common, *extra], check=True, env=env)

    run("train.py", "--epochs", "1", "--no-wandb", "--runs", "resnet34-lr3e-4", "scratch-unet-gray-lr1e-3")
    assert (out / "models" / "registry.json").exists()
    run("tune_thresholds.py", "--ensemble-size", "1")
    tuned = json.load(open(out / "models" / "thresholds.json"))
    assert set(tuned) == set(DEFECTS)
    sub = tmp_path / "submission.csv"
    run("make_submission.py", "--ensemble-size", "1", "--output", str(sub))
    s = pd.read_csv(sub, keep_default_na=False)
    assert list(s.columns) == ["image_id", "defect_type", "mask_rle"] and len(s) == 6 * 4
