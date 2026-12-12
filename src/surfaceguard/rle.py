"""Run-length encoding helpers (column-major, 1-indexed, as in the competition)."""
import numpy as np

from .config import H, W


def rle_decode(rle, h=H, w=W):
    mask = np.zeros(h * w, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        s = np.array(rle.split(), dtype=np.int64)
        for start, length in zip(s[0::2] - 1, s[1::2]):
            mask[start:start + length] = 1
    return mask.reshape((w, h)).T


def rle_encode(mask):
    pixels = np.concatenate([[0], mask.flatten(order="F").astype(np.int64), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) if len(runs) else " "
