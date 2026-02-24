# Robustness Evaluation Results

Conditions tested on COCO val2017 images. RGB-D uses early fusion (depth in blue channel, MiDaS estimated).

| Condition | Modality | Avg Detections | Avg Confidence | Det Rate | Latency (ms) |
|:---|:---|---:|---:|---:|---:|
| clean | RGB | 6.85 | 0.633 | 98.8% | 17.2 |
| clean | RGBD | 6.24 | 0.629 | 98.3% | 16.3 |
| low_light_moderate | RGB | 6.53 | 0.628 | 98.8% | 17.0 |
| low_light_moderate | RGBD | 5.93 | 0.627 | 98.4% | 16.6 |
| low_light_severe | RGB | 5.40 | 0.613 | 97.8% | 17.0 |
| low_light_severe | RGBD | 4.95 | 0.618 | 97.0% | 16.6 |
| overexposure | RGB | 6.19 | 0.608 | 98.3% | 17.0 |
| overexposure | RGBD | 5.27 | 0.610 | 97.0% | 16.5 |
| fog | RGB | 6.67 | 0.633 | 98.9% | 17.1 |
| fog | RGBD | 6.02 | 0.629 | 98.1% | 16.6 |
| motion_blur | RGB | 3.36 | 0.601 | 94.4% | 22.7 |
| motion_blur | RGBD | 2.74 | 0.593 | 89.9% | 22.2 |
| noise | RGB | 5.41 | 0.601 | 97.8% | 19.4 |
| noise | RGBD | 4.86 | 0.598 | 96.7% | 18.8 |

## Key Observations
<!-- Fill in after inspecting results -->
- Which conditions cause the largest detection drop?
- Does RGB-D maintain more stable detections under lighting changes?
- What is the latency overhead of the depth fusion step?