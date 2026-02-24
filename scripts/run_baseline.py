"""Run YOLOv8 baseline evaluation on COCO val set.

This establishes the RGB-only detection baseline that we'll
compare against depth-augmented and thermal results.
"""

import argparse
import json
import os

import yaml

from src.data.loader import ImageDirectoryLoader
from src.detection.evaluate import convert_detections_to_coco, evaluate_coco
from src.detection.yolo_wrapper import YOLODetector


def main(args: argparse.Namespace) -> None:
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Initialize detector
    detector = YOLODetector(config_path=args.config)

    # Load COCO val images
    loader = ImageDirectoryLoader(config["datasets"]["coco"]["val_images"])

    print(f"\nRunning baseline detection on {len(loader)} images...")
    detection_results = []

    for i, sample in enumerate(loader):
        if args.max_images and i >= args.max_images:
            break

        # Use COCO image ID from filename (e.g., 000000000139.jpg → 139)
        img_id = int(os.path.splitext(os.path.basename(sample.image_path))[0])

        result = detector.predict(sample.image, image_id=img_id)
        detection_results.append(result)

        if (i + 1) % 200 == 0:
            avg_time = sum(r.inference_time_ms for r in detection_results[-200:]) / 200
            print(f"  [{i+1}/{len(loader)}] Avg inference: {avg_time:.1f}ms")

    # Convert to COCO format and evaluate
    predictions = convert_detections_to_coco(detection_results)
    print(f"\nTotal predictions: {len(predictions)}")

    metrics = evaluate_coco(
        predictions=predictions,
        annotation_file=config["datasets"]["coco"]["val_annotations"],
        output_dir=args.output_dir,
        description="YOLOv8m RGB Baseline (COCO val2017)",
    )

    # Save summary
    summary = {
        "experiment": "rgb_baseline",
        "model": config["yolo"]["model_size"],
        "images_evaluated": len(detection_results),
        "total_detections": len(predictions),
        "avg_inference_ms": sum(r.inference_time_ms for r in detection_results) / len(detection_results),
        "metrics": metrics,
    }

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBaseline complete. Results in {args.output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_config.yaml")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output-dir", default="results/baseline")
    args = parser.parse_args()
    main(args)