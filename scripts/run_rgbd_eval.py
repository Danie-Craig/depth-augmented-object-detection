"""Evaluate YOLOv8 on depth-augmented (RGB-D fused) images.

Compares mAP of the pre-trained model on:
- Original RGB images (baseline: 0.447)
- RGB with depth in blue channel (early fusion)
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import yaml

from src.data.loader import ImageDirectoryLoader
from src.depth.rgbd_fusion import create_rgbd_overlay
from src.detection.evaluate import convert_detections_to_coco, evaluate_coco
from src.detection.yolo_wrapper import YOLODetector


def main(args: argparse.Namespace) -> None:
    with open(args.config) as f:
        config = yaml.safe_load(f)

    detector = YOLODetector(config_path=args.config)

    rgb_dir = config["datasets"]["coco"]["val_images"]
    depth_dir = "data/coco/val2017_depth"

    image_paths = sorted(Path(rgb_dir).glob("*.jpg"))
    if args.max_images:
        image_paths = image_paths[:args.max_images]

    print(f"\nRunning RGB-D evaluation on {len(image_paths)} images...")
    detection_results = []

    for i, img_path in enumerate(image_paths):
        # Load RGB
        rgb = cv2.imread(str(img_path))

        # Load pre-computed depth map (same stem, .png extension)
        depth_path = Path(depth_dir) / f"{img_path.stem}.png"
        if depth_path.exists():
            depth = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
            fused = create_rgbd_overlay(rgb, depth)
        else:
            # Fallback to plain RGB if no depth available
            fused = rgb

        # Extract COCO image ID from filename
        img_id = int(img_path.stem)

        result = detector.predict(fused, image_id=img_id)
        detection_results.append(result)

        if (i + 1) % 500 == 0:
            avg_time = sum(r.inference_time_ms for r in detection_results[-500:]) / 500
            print(f"  [{i+1}/{len(image_paths)}] Avg inference: {avg_time:.1f}ms")

    predictions = convert_detections_to_coco(detection_results)
    print(f"\nTotal predictions: {len(predictions)}")

    os.makedirs(args.output_dir, exist_ok=True)
    metrics = evaluate_coco(
        predictions=predictions,
        annotation_file=config["datasets"]["coco"]["val_annotations"],
        output_dir=args.output_dir,
        description="YOLOv8m RGB-D Early Fusion (COCO val2017)",
    )

    summary = {
        "experiment": "rgbd_early_fusion",
        "approach": "depth_in_blue_channel",
        "depth_source": "Pre-computed MiDaS (relative depth, not metric)",
        "images_evaluated": len(detection_results),
        "total_detections": len(predictions),
        "avg_inference_ms": sum(r.inference_time_ms for r in detection_results) / len(detection_results),
        "metrics": metrics,
        "baseline_comparison": {
            "rgb_mAP_50_95": 0.447,
            "rgb_mAP_50": 0.582,
            "rgbd_mAP_50_95": metrics["mAP_50_95"],
            "rgbd_mAP_50": metrics["mAP_50"],
        },
    }

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Comparison:")
    print(f"  RGB  baseline: mAP@0.5:0.95 = 0.447 | mAP@0.5 = 0.582")
    print(f"  RGB-D fusion:  mAP@0.5:0.95 = {metrics['mAP_50_95']:.4f} | mAP@0.5 = {metrics['mAP_50']:.4f}")
    print(f"{'='*50}")
    print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_config.yaml")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output-dir", default="results/rgbd")
    args = parser.parse_args()
    main(args)