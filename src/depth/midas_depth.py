"""Monocular depth estimation using MiDaS.

MiDaS predicts relative depth from a single RGB image.
This is NOT the same as metric depth from a real sensor —
it gives you ordinal depth (what's closer/farther) but not
absolute distances in meters.

We are transparent about this in our README. The purpose is
to demonstrate the depth-augmented detection pipeline,
not to claim real sensor fusion.
"""

import os
import time

import cv2
import numpy as np
import torch


class MiDaSDepthEstimator:
    """Estimate relative depth from a single RGB image using MiDaS."""

    def __init__(self, model_type: str = "DPT_Large", device: str = "cuda:0") -> None:
        """Initialize MiDaS depth estimator.

        Args:
            model_type: MiDaS model variant.
                - 'DPT_Large': Most accurate, ~1.3B params
                - 'DPT_Hybrid': Good balance
                - 'MiDaS_small': Fastest, least accurate
            device: Device for inference.
        """
        self.device = device
        self.model_type = model_type

        print(f"Loading MiDaS: {model_type}...")
        self.model = torch.hub.load("intel-isl/MiDaS", model_type)
        self.model.to(device)
        self.model.eval()

        # Load appropriate transform
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type in ("DPT_Large", "DPT_Hybrid"):
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

        print("MiDaS loaded successfully.")

    @torch.no_grad()
    def estimate(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Estimate depth from a single BGR image.

        Args:
            image: BGR image (H, W, 3).

        Returns:
            Tuple of (depth_map, inference_time_ms):
            - depth_map: Relative depth (H, W), float32. Higher = farther.
            - inference_time_ms: Inference time in milliseconds.
        """
        # MiDaS expects RGB input
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply MiDaS transform
        input_batch = self.transform(rgb).to(self.device)

        start = time.perf_counter()
        prediction = self.model(input_batch)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Resize to original image size
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth_map = prediction.cpu().numpy()

        return depth_map, elapsed_ms

    def estimate_and_normalize(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Estimate depth and normalize to 0-255 range.

        Useful for creating a single-channel "depth image" that can
        be concatenated with RGB channels for early fusion.

        Returns:
            Tuple of (depth_normalized, inference_time_ms):
            - depth_normalized: Depth as uint8 (H, W), 0=far, 255=close.
        """
        depth, elapsed = self.estimate(image)

        # Normalize to 0-255 (invert so closer = higher value)
        depth_min = depth.min()
        depth_max = depth.max()
        if depth_max - depth_min > 0:
            normalized = (depth - depth_min) / (depth_max - depth_min)
        else:
            normalized = np.zeros_like(depth)

        # Invert: MiDaS convention has higher = farther, we want higher = closer
        normalized = 1.0 - normalized
        depth_uint8 = (normalized * 255).astype(np.uint8)

        return depth_uint8, elapsed


def generate_depth_for_directory(
    image_dir: str,
    output_dir: str,
    model_type: str = "DPT_Large",
    device: str = "cuda:0",
    max_images: int | None = None,
) -> None:
    """Generate MiDaS depth maps for all images in a directory.

    Use this to pre-compute depth for the COCO dataset.
    Pre-computing avoids running MiDaS during detection evaluation.
    """
    from pathlib import Path
    from tqdm import tqdm

    estimator = MiDaSDepthEstimator(model_type=model_type, device=device)

    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".png", ".jpeg")
    )

    if max_images:
        image_paths = image_paths[:max_images]

    print(f"\nGenerating depth maps for {len(image_paths)} images...")
    print(f"Output directory: {output_dir}")

    latencies = []
    for img_path in tqdm(image_paths):
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        depth_normalized, elapsed = estimator.estimate_and_normalize(image)
        latencies.append(elapsed)

        # Save as PNG (same filename as source)
        output_path = output_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(output_path), depth_normalized)

    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    print(f"\nDepth generation complete.")
    print(f"  Images processed: {len(latencies)}")
    print(f"  Avg latency: {avg_latency:.1f}ms")
    print(f"  Output: {output_dir}/")