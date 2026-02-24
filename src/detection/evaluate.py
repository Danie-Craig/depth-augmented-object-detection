"""Evaluation utilities for object detection.

Computes mAP, precision, recall and per-class metrics
using COCO evaluation protocol.
"""

import json
import os
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_coco(
    predictions: list[dict],
    annotation_file: str,
    output_dir: str,
    description: str = "",
) -> dict:
    """Evaluate detections against COCO ground truth.

    Args:
        predictions: List of dicts with keys:
            image_id, category_id, bbox [x,y,w,h], score
        annotation_file: Path to COCO annotations JSON.
        output_dir: Where to save results.
        description: Label for this evaluation run.

    Returns:
        Dictionary of evaluation metrics.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save predictions in COCO format
    pred_path = os.path.join(output_dir, "predictions.json")
    with open(pred_path, "w") as f:
        json.dump(predictions, f)

    # Load ground truth
    coco_gt = COCO(annotation_file)

    # Load predictions
    coco_dt = coco_gt.loadRes(pred_path)

    # Run COCO evaluation
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # Extract metrics
    metrics = {
        "description": description,
        "mAP_50_95": float(coco_eval.stats[0]),   # mAP @ IoU=0.5:0.95
        "mAP_50": float(coco_eval.stats[1]),       # mAP @ IoU=0.5
        "mAP_75": float(coco_eval.stats[2]),       # mAP @ IoU=0.75
        "mAP_small": float(coco_eval.stats[3]),    # mAP for small objects
        "mAP_medium": float(coco_eval.stats[4]),   # mAP for medium objects
        "mAP_large": float(coco_eval.stats[5]),    # mAP for large objects
        "AR_1": float(coco_eval.stats[6]),         # Average Recall, 1 detection
        "AR_10": float(coco_eval.stats[7]),        # Average Recall, 10 detections
        "AR_100": float(coco_eval.stats[8]),       # Average Recall, 100 detections
    }

    # Save metrics
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Evaluation: {description}")
    print(f"{'='*60}")
    print(f"  mAP@0.5:0.95 = {metrics['mAP_50_95']:.4f}")
    print(f"  mAP@0.5      = {metrics['mAP_50']:.4f}")
    print(f"  mAP@0.75     = {metrics['mAP_75']:.4f}")
    print(f"  AR@100        = {metrics['AR_100']:.4f}")

    return metrics


# YOLO 0-indexed class ID → COCO category ID mapping
YOLO_TO_COCO_ID = {
    0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10,
    10: 11, 11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19,
    18: 20, 19: 21, 20: 22, 21: 23, 22: 24, 23: 25, 24: 27, 25: 28,
    26: 31, 27: 32, 28: 33, 29: 34, 30: 35, 31: 36, 32: 37, 33: 38,
    34: 39, 35: 40, 36: 41, 37: 42, 38: 43, 39: 44, 40: 46, 41: 47,
    42: 48, 43: 49, 44: 50, 45: 51, 46: 52, 47: 53, 48: 54, 49: 55,
    50: 56, 51: 57, 52: 58, 53: 59, 54: 60, 55: 61, 56: 62, 57: 63,
    58: 64, 59: 65, 60: 67, 61: 70, 62: 72, 63: 73, 64: 74, 65: 75,
    66: 76, 67: 77, 68: 78, 69: 79, 70: 80, 71: 81, 72: 82, 73: 84,
    74: 85, 75: 86, 76: 87, 77: 88, 78: 89, 79: 90,
}

def convert_detections_to_coco(
    detection_results: list,
    class_mapping: dict | None = None,
) -> list[dict]:
    predictions = []
    for result in detection_results:
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            w = x2 - x1
            h = y2 - y1
            coco_cat_id = YOLO_TO_COCO_ID.get(det.class_id, det.class_id)
            predictions.append({
                "image_id": result.image_id,
                "category_id": coco_cat_id,
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(det.confidence),
            })
    return predictions