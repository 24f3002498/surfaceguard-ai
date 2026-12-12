"""Shared constants and small helpers."""
import os
import random

import numpy as np
import torch

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800
SEED = 42
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Default experiment grid (same as the notebook).
DEFAULT_CONFIGS = [
    {"name": "resnet34-lr3e-4", "encoder": "resnet34", "lr": 3e-4},
    {"name": "resnet50-lr3e-4", "encoder": "resnet50", "lr": 3e-4},
    {"name": "scratch-unet-gray-lr1e-3", "encoder": "scratch", "lr": 1e-3},
    {"name": "unetpp-resnet34-lr3e-4", "encoder": "unetpp-resnet34", "lr": 3e-4},
]


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_data_dir():
    return os.environ.get("SURFACEGUARD_DATA_DIR", "data/raw")
