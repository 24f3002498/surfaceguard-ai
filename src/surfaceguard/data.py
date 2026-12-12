"""Data loading, splitting, sampling, augmentation and the Dataset class."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import DEFECTS, MEAN, SEED, STD
from .rle import rle_decode


def load_tables(data_dir):
    """Return (train long table, sample submission, wide per-image table with a 4-char label)."""
    train = pd.read_csv(f"{data_dir}/train.csv")
    sample = pd.read_csv(f"{data_dir}/sample_submission.csv")
    train["mask_rle"] = train["mask_rle"].fillna("")
    wide = train.pivot(index="image_id", columns="defect_type", values="mask_rle")[DEFECTS].reset_index()
    wide["n_defects"] = (wide[DEFECTS] != "").sum(axis=1)
    wide["label"] = (wide[DEFECTS] != "").astype(int).astype(str).agg("".join, axis=1)
    return train, sample, wide


def split_train_val(wide, test_size=0.15, seed=SEED):
    train_df, val_df = train_test_split(wide, test_size=test_size, random_state=seed, stratify=wide["label"])
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def make_sampler(train_df):
    """Oversample rare defect types (a, b) and down-weight clean images."""
    lab = np.stack([train_df["label"].str[i].astype(int).values for i in range(4)], axis=1)
    weights = 1.0 + 3.0 * lab[:, 0] + 6.0 * lab[:, 1] + 0.3 * lab[:, 2] + 1.0 * lab[:, 3]
    weights[lab.sum(1) == 0] = 0.6
    return WeightedRandomSampler(weights, num_samples=len(train_df), replacement=True)


def augment_pair(img, mask):
    if np.random.rand() < 0.5:
        img = img.flip(-1)
        mask = mask[:, :, ::-1]
    if np.random.rand() < 0.5:
        img = img.flip(-2)
        mask = mask[:, ::-1, :]
    if np.random.rand() < 0.5:  # brightness / contrast jitter
        img = img * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.2, 0.2)
    return img, mask


class DefectDataset(Dataset):
    def __init__(self, data_dir, df, split="train", augment=False):
        self.data_dir = data_dir
        self.ids = df["image_id"].tolist()
        self.folder = split
        self.rles = df[DEFECTS].values.tolist() if split == "train" else None
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        path = f"{self.data_dir}/{self.folder}/{self.ids[i]}.jpg"
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        img = (img - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1).copy())
        if self.rles is None:
            return img
        mask = np.stack([rle_decode(r) for r in self.rles[i]]).astype(np.float32)
        if self.augment:
            img, mask = augment_pair(img, mask)
        return img, torch.from_numpy(mask.copy())


def make_loaders(data_dir, batch_size=16, num_workers=4, seed=SEED):
    _, _, wide = load_tables(data_dir)
    train_df, val_df = split_train_val(wide, seed=seed)
    train_ds = DefectDataset(data_dir, train_df, "train", augment=True)
    val_ds = DefectDataset(data_dir, val_df, "train", augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=make_sampler(train_df),
                              num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                              drop_last=True, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    return train_loader, val_loader, val_ds
