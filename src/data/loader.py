"""Unified data loading for multiple datasets and modalities."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class DetectionSample:
    """Generic sample for object detection with optional depth."""
    image: np.ndarray                     # BGR image (H, W, 3)
    depth: np.ndarray | None              # Depth map (H, W) if available
    image_path: str
    image_id: int
    image_size: tuple[int, int]           # (height, width)
    modality: str                         # "rgb", "rgbd", "thermal"


class ImageDirectoryLoader:
    """Load images from a directory with optional depth pairing."""

    def __init__(self, image_dir: str, depth_dir: str | None = None,
                 extensions: tuple[str, ...] = (".jpg", ".png", ".jpeg")) -> None:
        self.image_dir = Path(image_dir)
        self.depth_dir = Path(depth_dir) if depth_dir else None

        self.image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in extensions
        )

        if not self.image_paths:
            raise ValueError(f"No images found in {image_dir}")

        print(f"Found {len(self.image_paths)} images in {image_dir}")
        if self.depth_dir:
            print(f"Depth maps from: {depth_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __iter__(self) -> Iterator[DetectionSample]:
        for idx, img_path in enumerate(self.image_paths):
            image = cv2.imread(str(img_path))
            if image is None:
                continue

            depth = None
            if self.depth_dir:
                depth_path = self.depth_dir / img_path.name
                if depth_path.exists():
                    # Load 16-bit depth (millimeters) and convert to meters
                    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                    if depth is not None and depth.dtype == np.uint16:
                        depth = depth.astype(np.float32) / 1000.0  # mm → meters

            h, w = image.shape[:2]
            modality = "rgbd" if depth is not None else "rgb"

            yield DetectionSample(
                image=image,
                depth=depth,
                image_path=str(img_path),
                image_id=idx,
                image_size=(h, w),
                modality=modality,
            )