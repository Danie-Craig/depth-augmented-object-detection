"""YOLOv8 wrapper for object detection with consistent interface.

Provides a clean interface around Ultralytics YOLOv8, handling
model loading, inference, and result parsing into structured formats.
"""

import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


@dataclass
class Detection:
    """A single detected object."""
    class_id: int
    class_name: str
    confidence: float
    bbox: np.ndarray          # [x1, y1, x2, y2] in pixels
    bbox_area: float


@dataclass
class DetectionResult:
    """All detections for a single image."""
    image_id: int
    detections: list[Detection]
    num_objects: int
    inference_time_ms: float
    image_size: tuple[int, int]    # (height, width)


class YOLODetector:
    """YOLOv8 object detector with configurable settings."""

    def __init__(self, config_path: str = "configs/project_config.yaml",
                 model_path: str | None = None) -> None:
        """Initialize YOLOv8 detector.

        Args:
            config_path: Path to project config.
            model_path: Override model path (uses config default if None).
        """
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        yolo_config = self.config["yolo"]
        model_file = model_path or yolo_config["model_size"]
        self.device = yolo_config["device"]
        self.imgsz = yolo_config["imgsz"]

        print(f"Loading YOLOv8: {model_file} on {self.device}")
        self.model = YOLO(model_file)
        self.class_names = self.model.names
        print(f"Model loaded. {len(self.class_names)} classes available.")

    def predict(self, image: np.ndarray, image_id: int = 0,
                conf_threshold: float = 0.25) -> DetectionResult:
        """Run detection on a single image.

        Args:
            image: BGR image (H, W, 3).
            image_id: Identifier for this image.
            conf_threshold: Minimum confidence to include detection.

        Returns:
            DetectionResult with all detections.
        """
        start = time.perf_counter()
        results = self.model(
            image,
            imgsz=self.imgsz,
            conf=conf_threshold,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = []
        result = results[0]

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]

            area = float((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))

            detections.append(Detection(
                class_id=cls_id,
                class_name=self.class_names[cls_id],
                confidence=conf,
                bbox=xyxy,
                bbox_area=area,
            ))

        h, w = image.shape[:2]
        return DetectionResult(
            image_id=image_id,
            detections=detections,
            num_objects=len(detections),
            inference_time_ms=elapsed_ms,
            image_size=(h, w),
        )

    def predict_batch(self, images: list[np.ndarray],
                      conf_threshold: float = 0.25) -> list[DetectionResult]:
        """Run detection on a batch of images."""
        all_results = []
        for i, img in enumerate(images):
            result = self.predict(img, image_id=i, conf_threshold=conf_threshold)
            all_results.append(result)
        return all_results