"""Data loading utilities for the FLIR ADAS dataset.

The FLIR ADAS dataset provides aligned RGB-thermal image pairs
with COCO-format annotations. This module handles loading and
pairing the two modalities.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class FLIRSample:
    """A single aligned RGB-thermal sample from FLIR ADAS."""
    thermal_image: np.ndarray       # Grayscale thermal image (H, W)
    rgb_image: np.ndarray | None    # Aligned RGB image (H, W, 3) if available
    annotations: list[dict]         # COCO-format annotations
    image_id: int
    thermal_path: str
    rgb_path: str | None
    image_size: tuple[int, int]     # (height, width)


class FLIRDataset:
    """Load FLIR ADAS dataset with aligned thermal-RGB pairs."""

    # FLIR ADAS class mapping
    CLASSES =  {1: "person", 2: "bike", 3: "car", 4: "motor", 6: "bus",
                8: "truck", 10: "light", 11: "hydrant", 15: "bird", 17: "dog"}

    def __init__(self, root: str, split: str = "train") -> None:
        """Initialize FLIR dataset.

        Args:
            root: Path to FLIR ADAS root directory.
            split: 'train' or 'val'.
        """
        self.root = Path(root)
        self.split = split

        # Load thermal annotations
        thermal_dir = self.root / f"images_thermal_{split}"
        self.thermal_ann_path = thermal_dir / "coco.json"
        self.thermal_image_dir = thermal_dir

        if not self.thermal_ann_path.exists():
            raise FileNotFoundError(
                f"FLIR annotations not found: {self.thermal_ann_path}\n"
                f"Please download the FLIR ADAS dataset. See data/flir_adas/DOWNLOAD_INSTRUCTIONS.md"
            )

        # Load RGB directory (may not have all matching images)
        rgb_dir = self.root / f"images_rgb_{split}"
        self.rgb_image_dir = rgb_dir / "data" if rgb_dir.exists() else None

        # Parse COCO annotations
        with open(self.thermal_ann_path) as f:
            coco_data = json.load(f)

        self.images = {img["id"]: img for img in coco_data["images"]}
        self.categories = {cat["id"]: cat["name"] for cat in coco_data["categories"]}

        # Group annotations by image
        self.annotations_by_image: dict[int, list[dict]] = {}
        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.annotations_by_image:
                self.annotations_by_image[img_id] = []
            self.annotations_by_image[img_id].append(ann)

        self.image_ids = sorted(self.images.keys())
        print(f"FLIR ADAS ({split}): {len(self.image_ids)} thermal images, "
              f"{len(coco_data['annotations'])} annotations, "
              f"{len(self.categories)} classes")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> FLIRSample:
        """Get a single sample by index."""
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        file_name = img_info["file_name"]

        # Load thermal image
        thermal_path = self.thermal_image_dir / file_name
        thermal = cv2.imread(str(thermal_path), cv2.IMREAD_GRAYSCALE)
        if thermal is None:
            raise FileNotFoundError(f"Thermal image not found: {thermal_path}")

        # Try to load aligned RGB image
        rgb = None
        rgb_path = None
        if self.rgb_image_dir:
            # FLIR ADAS uses same filenames for aligned pairs
            rgb_candidate = self.rgb_image_dir / file_name
            if rgb_candidate.exists():
                rgb = cv2.imread(str(rgb_candidate))
                rgb_path = str(rgb_candidate)

        # Get annotations for this image
        anns = self.annotations_by_image.get(img_id, [])

        h, w = thermal.shape[:2]

        return FLIRSample(
            thermal_image=thermal,
            rgb_image=rgb,
            annotations=anns,
            image_id=img_id,
            thermal_path=str(thermal_path),
            rgb_path=rgb_path,
            image_size=(h, w),
        )

    def __iter__(self) -> Iterator[FLIRSample]:
        for idx in range(len(self)):
            yield self[idx]

    def get_class_name(self, class_id: int) -> str:
        """Get class name from category ID."""
        return self.categories.get(class_id, f"unknown_{class_id}")

    def get_stats(self) -> dict:
        """Compute dataset statistics."""
        class_counts: dict[str, int] = {}
        total_anns = 0

        for img_id, anns in self.annotations_by_image.items():
            for ann in anns:
                cat_name = self.get_class_name(ann["category_id"])
                class_counts[cat_name] = class_counts.get(cat_name, 0) + 1
                total_anns += 1

        return {
            "split": self.split,
            "num_images": len(self.image_ids),
            "num_annotations": total_anns,
            "class_distribution": class_counts,
        }