# Modality Comparison Results

| Modality | Dataset | mAP@50 | mAP@50:95 | Notes |
|:---|:---|---:|---:|:---|
| RGB Baseline | COCO val2017 | 0.582 | 0.447 | Pre-trained YOLOv8m |
| RGB-D (early fusion) | COCO val2017 | 0.518 | 0.397 | MiDaS depth in blue channel |
| Thermal (zero-shot) | FLIR ADAS val | 0.243 | 0.162 | RGB-trained model, no adaptation |
| Thermal (fine-tuned) | FLIR ADAS val | 0.625 | 0.373 | Fine-tuned on FLIR thermal train set |

## Robustness Summary

See `results/robustness/robustness_summary.md` for the full condition × modality table.

**Key findings:**
- Motion blur caused the largest detection drop across both modalities
- RGB-D confidence was marginally higher than RGB under severe low-light
- Depth fusion added negligible latency overhead (~0.5ms)

## Calibration

See `results/calibration/calibration.json` for intrinsic parameters.
Reprojection error: 0.2923 pixels (good range: < 0.5)