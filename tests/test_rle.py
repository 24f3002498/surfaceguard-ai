import numpy as np

from surfaceguard.config import H, W
from surfaceguard.rle import rle_decode, rle_encode


def test_roundtrip():
    rng = np.random.default_rng(0)
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[10:20, 100:300] = 1
    mask[50:52, 5:9] = 1
    mask[rng.integers(0, H, 30), rng.integers(0, W, 30)] = 1
    assert np.array_equal(rle_decode(rle_encode(mask)), mask)


def test_empty_mask():
    assert rle_encode(np.zeros((H, W), dtype=np.uint8)).strip() == ""
    assert rle_decode("").sum() == 0
    assert rle_decode(" ").shape == (H, W)


def test_column_major_one_indexed():
    m = rle_decode("1 3")  # first three pixels of the first column
    assert m[:3, 0].tolist() == [1, 1, 1] and m.sum() == 3
