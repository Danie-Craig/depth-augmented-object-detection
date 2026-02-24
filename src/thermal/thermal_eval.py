"""Evaluate object detection on thermal imagery (FLIR ADAS)."""

import json
import os
import time

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from src.data.flir_loader import FLIRDataset


def prepare_flir_for_yolo(dataset: FLIRDataset, output_dir: str,
                          modality: str = "thermal",
                          max_images: int | None = None) -> str:
    img_dir = os.path.join(output_dir, "images")
    lbl_dir = os.path.join(output_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    flir_to_yolo = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 8: 5, 10: 6, 11: 7, 15: 8, 17: 9}
    class_names = {0: "person", 1: "bike", 2: "car", 3: "motor", 4: "bus",
                   5: "truck", 6: "light", 7: "hydrant", 8: "bird", 9: "dog"}

    count = 0
    for i in range(len(dataset)):
        if max_images and i >= max_images:
            break

        sample = dataset[i]
        h, w = sample.image_size

        if modality == "thermal":
            image = sample.thermal_image
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif modality == "rgb":
            if sample.rgb_image is None:
                continue
            image = sample.rgb_image
        else:
            raise ValueError(f"Unknown modality: {modality}")

        img_name = f"{i:06d}.jpg"
        cv2.imwrite(os.path.join(img_dir, img_name), image)

        lbl_name = f"{i:06d}.txt"
        with open(os.path.join(lbl_dir, lbl_name), "w") as f:
            for ann in sample.annotations:
                cat_id = ann["category_id"]
                if cat_id not in flir_to_yolo:
                    continue

                yolo_cls = flir_to_yolo[cat_id]
                bbox = ann["bbox"]

                cx = (bbox[0] + bbox[2] / 2) / w
                cy = (bbox[1] + bbox[3] / 2) / h
                bw = bbox[2] / w
                bh = bbox[3] / h

                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                bw = max(0, min(1, bw))
                bh = max(0, min(1, bh))

                f.write(f"{yolo_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        count += 1

    dataset_yaml = {
        "path": os.path.abspath(output_dir),
        "train": "images",
        "val": "images",  # placeholder, overridden for training yaml below
        "names": class_names,
    }

    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(dataset_yaml, f)

    print(f"Prepared {count} {modality} images in YOLO format: {output_dir}")
    return yaml_path


def evaluate_cross_modal(config_path: str, output_dir: str,
                         max_images: int | None = 500) -> dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    flir_root = config["datasets"]["flir_adas"]["root"]

    try:
        flir_val = FLIRDataset(flir_root, split="val")
    except FileNotFoundError as e:
        print(f"\nFLIR dataset not found: {e}")
        return {}

    # Prepare thermal VAL images in YOLO format
    print("\n=== Preparing Thermal Val Data ===")
    thermal_val_dir = os.path.join(output_dir, "flir_thermal_yolo")
    thermal_yaml = prepare_flir_for_yolo(
        flir_val,
        thermal_val_dir,
        modality="thermal",
        max_images=max_images,
    )

    # Experiment 1: Pre-trained (RGB) model on thermal images
    print("\n=== Experiment 1: RGB Model → Thermal Images ===")
    model_rgb = YOLO(config["yolo"]["model_size"])

    val_results = model_rgb.val(
        data=thermal_yaml,
        imgsz=config["yolo"]["imgsz"],
        device=config["yolo"]["device"],
    )

    results["rgb_on_thermal"] = {
        "description": "Pre-trained RGB model evaluated on thermal images",
        "mAP50": float(val_results.box.map50),
        "mAP50_95": float(val_results.box.map),
    }
    print(f"  mAP@50: {results['rgb_on_thermal']['mAP50']:.4f}")

    # Experiment 2: Fine-tune on thermal
    print("\n=== Experiment 2: Fine-tune on Thermal ===")

    flir_train = FLIRDataset(flir_root, split="train")
    thermal_train_dir = os.path.join(output_dir, "flir_thermal_train_yolo")
    thermal_train_yaml = prepare_flir_for_yolo(
        flir_train,
        thermal_train_dir,
        modality="thermal",
        max_images=None,  # Use all training images for fine-tuning
    )

    # --- Updated training yaml to validate on actual val split ---
    # This prevents data leakage where val was pointing to training images.
    # Val images are from a completely separate FLIR split (no overlap with train).
    val_images_abs = os.path.abspath(os.path.join(thermal_val_dir, "images"))
    with open(thermal_train_yaml) as f:
        train_yaml_data = yaml.safe_load(f)
    train_yaml_data["val"] = val_images_abs
    with open(thermal_train_yaml, "w") as f:
        yaml.dump(train_yaml_data, f)
    print(f"  Training yaml updated: val → {val_images_abs}")
    # -----------------------------------------------------------------

    model_finetune = YOLO(config["yolo"]["model_size"])
    train_results = model_finetune.train(
        data=thermal_train_yaml,
        epochs=config["yolo"]["epochs_finetune"],
        imgsz=config["yolo"]["imgsz"],
        batch=config["yolo"]["batch_size"],
        device=config["yolo"]["device"],
        patience=config["yolo"]["patience"],
        project=os.path.join(output_dir, "thermal_finetune"),
        name="run",
        # Regularization against overfitting
        dropout=0.1,
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.001,
        # Augmentation for diversity
        hsv_h=0.015,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    # Evaluate fine-tuned model on val split
    val_results_ft = model_finetune.val(
        data=thermal_yaml,
        imgsz=config["yolo"]["imgsz"],
        device=config["yolo"]["device"],
    )

    results["finetuned_on_thermal"] = {
        "description": "YOLOv8 fine-tuned on thermal images",
        "mAP50": float(val_results_ft.box.map50),
        "mAP50_95": float(val_results_ft.box.map),
    }
    print(f"  mAP@50: {results['finetuned_on_thermal']['mAP50']:.4f}")

    # Summary
    print(f"\n{'='*60}")
    print(f"{'Experiment':<35} {'mAP@50':>10} {'mAP@50:95':>12}")
    print(f"{'-'*60}")
    for key, val in results.items():
        print(f"{val['description'][:35]:<35} {val['mAP50']:>10.4f} {val['mAP50_95']:>12.4f}")
    print(f"{'='*60}")

    with open(os.path.join(output_dir, "thermal_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results