# Raw data

Place the *Industrial Surface Defect Detection* competition files here (not committed to git):

```
data/raw/
├── train.csv              # image_id, defect_type, mask_rle, width, height
├── sample_submission.csv  # image_id, defect_type, mask_rle
├── train/                 # 11,393 training images (*.jpg, 800×128)
└── test/                  # 3,000 test images (*.jpg)
```

Scripts read this folder by default; use `--data-dir` or the `SURFACEGUARD_DATA_DIR` environment variable to point elsewhere.
