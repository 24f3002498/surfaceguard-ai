# Exploratory data analysis summary

All numbers come from the EDA cells of `notebooks/surfaceguard-training-pipeline.ipynb`.

## Dataset
- 45,572 rows in `train.csv` = 11,393 images × 4 defect types; 3,000 test images (12,000 rows in `sample_submission.csv`).
- All images are 800 × 128 (grayscale content stored as RGB: channel differences are 0).
- No duplicated (image, defect) pairs, no RLE run past the 102,400-pixel image, and no train/test ID overlap.

## Class balance
| Defect | Positive images | Share of images | Median mask area (px) |
|---|---:|---:|---:|
| defect_a | 1,081 | 9.5 % | 472 |
| defect_b | 313 | 2.7 % | 620 |
| defect_c | 4,100 | 36.0 % | 2,313 |
| defect_d | 1,707 | 15.0 % | 5,143 |

- defect_b is the rarest class and defect_c the most frequent.
- 5,516 images (48.4 %) have no defect; 84.2 % of all (image, defect) pairs are empty.
- 4,679 images have one defect type, 1,072 have two, 126 have three; 1,198 are multi-label.
- Masks of different defect types never overlap spatially.
- defect_a and defect_b masks are tiny (median ≈ 0.5 % of the image), which is why Dice is used in the loss and why a minimum-area filter is tuned.

## Consequences for the pipeline
- **Stratified split** on the 4-bit combination label (e.g. `0010`) so every combination appears in validation (9,684 train / 1,709 validation).
- **Weighted sampling** oversamples defect_a and defect_b and down-weights clean images.
- **Auxiliary classification head + gating** suppresses false positives on the many clean images.
- **Per-class thresholds** (probability, classifier gate, minimum area) are tuned on validation.

## Figures
| | |
|---|---|
| ![](figures/positive_images_per_defect.png) | ![](figures/defect_types_per_image.png) |
| ![](figures/mask_area_boxplot.png) | |

![](figures/defect_location_heatmaps.png)
![](figures/sample_images_with_masks.png)
