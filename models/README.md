# Models

Trained artifacts are written here by the scripts in `scripts/`:

| File | Produced by | Tracked in git |
|---|---|---|
| `<run-name>.pt` – best EMA weights per run | `scripts/train.py` | no (too large; `.gitignore`) |
| `registry.json` – run → encoder, lr, best validation score, weight path | `scripts/train.py` | no |
| `thresholds.json` – tuned per-class threshold, classifier gate and minimum area | `scripts/tune_thresholds.py` | **yes** (small, needed for inference) |

Runs in the default grid: `resnet34-lr3e-4`, `resnet50-lr3e-4`, `scratch-unet-gray-lr1e-3`, `unetpp-resnet34-lr3e-4`.
The final prediction uses the top-3 non-scratch runs as an ensemble with 4-way flip TTA.

Share weights through GitHub Releases or Git LFS rather than committing them.
