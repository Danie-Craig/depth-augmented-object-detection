"""Robustness testing under degraded conditions — RGB and RGB-D side-by-side.

Evaluates detection performance under common real-world degradations:
lighting variability, motion blur, fog, and sensor noise.

Runs both RGB and RGB-D (depth in blue channel) simultaneously for
each condition, producing a direct modality comparison.

Depth maps are loaded from val2017_depth/ (pre-computed MiDaS).
"""

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.detection.yolo_wrapper import YOLODetector


# ─── Augmentation functions ────────────────────────────────────────────────────

def apply_clean(image: np.ndarray, **_) -> np.ndarray:
    return image


def apply_low_light(image: np.ndarray, gamma: float = 2.5) -> np.ndarray:
    """Darken image to simulate low-light conditions using gamma correction.

    Applies power-law transform: output = input^gamma
    gamma > 1  → darkens  (low light)
    gamma < 1  → brightens (overexposure-style via gamma)

    Note: DO NOT invert gamma here. inv_gamma trick is for *display correction*
    (brightening dark images). We want the darkening transform directly.
    """
    table = np.array([
        ((i / 255.0) ** gamma) * 255 for i in range(256)
    ]).astype(np.uint8)
    return cv2.LUT(image, table)


def apply_overexposure(image: np.ndarray, factor: float = 2.5) -> np.ndarray:
    """Brighten image to simulate overexposure / washed-out lighting."""
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_fog(image: np.ndarray, intensity: float = 0.5) -> np.ndarray:
    """Blend image with white to simulate fog or haze."""
    fog = np.full_like(image, 255)
    return cv2.addWeighted(image, 1 - intensity, fog, intensity, 0)


def apply_motion_blur(image: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Apply horizontal motion blur."""
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def apply_noise(image: np.ndarray, std: float = 30.0) -> np.ndarray:
    """Add Gaussian noise to simulate sensor noise."""
    noise = np.random.normal(0, std, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# Maps condition name → (function, params)
AUGMENTATIONS: dict[str, dict] = {
    "clean":              {"fn": apply_clean,        "params": {}},
    "low_light_moderate": {"fn": apply_low_light,    "params": {"gamma": 2.0}},
    "low_light_severe":   {"fn": apply_low_light,    "params": {"gamma": 4.0}},
    "overexposure":       {"fn": apply_overexposure, "params": {"factor": 2.5}},
    "fog":                {"fn": apply_fog,           "params": {"intensity": 0.5}},
    "motion_blur":        {"fn": apply_motion_blur,   "params": {"kernel_size": 15}},
    "noise":              {"fn": apply_noise,         "params": {"std": 30.0}},
}


# ─── Fusion helper ─────────────────────────────────────────────────────────────

def fuse_rgb_depth(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Early fusion: replace blue channel with normalized depth map.

    This is the same approach used in Phase 4 (RGB-D evaluation).
    The depth map should already be uint8 normalized 0-255.
    """
    fused = rgb.copy()
    if depth.shape[:2] != rgb.shape[:2]:
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]))
    fused[:, :, 0] = depth  # Blue channel ← depth
    return fused


# ─── Core evaluation ───────────────────────────────────────────────────────────

def evaluate_robustness(
    config_path: str,
    image_dir: str,
    depth_dir: str,
    output_dir: str,
    max_images: int | None = None,
) -> dict:
    """Evaluate robustness under all conditions for RGB and RGB-D.

    For each condition:
      1. Load RGB image → apply augmentation → detect → record stats
      2. Load matching depth → fuse → apply same augmentation → detect → record stats

    NOTE on augmentation order: We augment AFTER fusion for RGB-D.
    This simulates a real system where the depth-fused image enters
    the degraded environment (e.g., a camera in fog captures both
    colour and depth information simultaneously).

    Args:
        config_path: Path to project_config.yaml.
        image_dir:   Directory of COCO val2017 RGB images.
        depth_dir:   Directory of pre-computed MiDaS depth maps.
        output_dir:  Where to save results and sample visualizations.
        max_images:  Cap on images per condition (None = all available).

    Returns:
        Nested dict: results[condition][modality] → stats dict.
    """
    detector = YOLODetector(config_path=config_path)

    # Collect matched RGB + depth pairs
    rgb_paths = sorted(Path(image_dir).glob("*.jpg"))
    depth_dir_path = Path(depth_dir)

    paired: list[tuple[Path, Path | None]] = []
    for rgb_path in rgb_paths:
        depth_path = depth_dir_path / f"{rgb_path.stem}.png"
        paired.append((rgb_path, depth_path if depth_path.exists() else None))

    if max_images is not None:
        paired = paired[:max_images]

    n_total = len(paired)
    n_with_depth = sum(1 for _, d in paired if d is not None)
    print(f"Images: {n_total} total, {n_with_depth} with depth maps")
    print(f"Conditions to test: {list(AUGMENTATIONS.keys())}\n")

    os.makedirs(output_dir, exist_ok=True)

    all_results: dict[str, dict] = {}

    for condition_name, aug_info in AUGMENTATIONS.items():
        print(f"▶  Condition: {condition_name}")

        vis_dir = os.path.join(output_dir, "vis", condition_name)
        os.makedirs(vis_dir, exist_ok=True)

        # Per-modality accumulators
        rgb_det_counts, rgb_confs, rgb_latencies = [], [], []
        rgbd_det_counts, rgbd_confs, rgbd_latencies = [], [], []

        for i, (rgb_path, depth_path) in enumerate(
            tqdm(paired, desc=f"   {condition_name}", leave=False)
        ):
            # ── Load RGB ──────────────────────────────────────────────────────
            rgb = cv2.imread(str(rgb_path))
            if rgb is None:
                continue

            # ── Load depth (if available) ─────────────────────────────────────
            depth_uint8 = None
            if depth_path is not None:
                depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
                if depth_raw is not None:
                    depth_uint8 = depth_raw  # Already 0-255 normalized

            # ── Apply augmentation to RGB ─────────────────────────────────────
            rgb_aug = aug_info["fn"](rgb, **aug_info["params"])

            # ── Detect on augmented RGB ───────────────────────────────────────
            rgb_result = detector.predict(rgb_aug, image_id=i)
            rgb_det_counts.append(rgb_result.num_objects)
            rgb_latencies.append(rgb_result.inference_time_ms)
            for det in rgb_result.detections:
                rgb_confs.append(det.confidence)

            # ── Fuse → augment → detect (RGB-D) ──────────────────────────────
            if depth_uint8 is not None:
                fused = fuse_rgb_depth(rgb, depth_uint8)
                fused_aug = aug_info["fn"](fused, **aug_info["params"])
                rgbd_result = detector.predict(fused_aug, image_id=i)
                rgbd_det_counts.append(rgbd_result.num_objects)
                rgbd_latencies.append(rgbd_result.inference_time_ms)
                for det in rgbd_result.detections:
                    rgbd_confs.append(det.confidence)

            # ── Save sample visualizations (first 5 images per condition) ─────
            if i < 5:
                vis_rgb = rgb_aug.copy()
                for det in rgb_result.detections:
                    x1, y1, x2, y2 = det.bbox.astype(int)
                    cv2.rectangle(vis_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(vis_rgb, f"{det.class_name}:{det.confidence:.2f}",
                                (x1, max(y1 - 5, 0)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                cv2.imwrite(os.path.join(vis_dir, f"{i:04d}_rgb.jpg"), vis_rgb)

                if depth_uint8 is not None:
                    vis_rgbd = fused_aug.copy()
                    for det in rgbd_result.detections:
                        x1, y1, x2, y2 = det.bbox.astype(int)
                        cv2.rectangle(vis_rgbd, (x1, y1), (x2, y2), (0, 165, 255), 2)
                        cv2.putText(vis_rgbd, f"{det.class_name}:{det.confidence:.2f}",
                                    (x1, max(y1 - 5, 0)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
                    cv2.imwrite(os.path.join(vis_dir, f"{i:04d}_rgbd.jpg"), vis_rgbd)

        # ── Aggregate stats ───────────────────────────────────────────────────
        def _stats(det_counts, confs, latencies) -> dict:
            if not det_counts:
                return {}
            return {
                "avg_detections":  float(np.mean(det_counts)),
                "avg_confidence":  float(np.mean(confs)) if confs else 0.0,
                "avg_latency_ms":  float(np.mean(latencies)),
                "detection_rate":  float(np.mean([1 if c > 0 else 0 for c in det_counts])),
                "images_tested":   len(det_counts),
            }

        all_results[condition_name] = {
            "rgb":  _stats(rgb_det_counts, rgb_confs, rgb_latencies),
            "rgbd": _stats(rgbd_det_counts, rgbd_confs, rgbd_latencies),
        }

        rgb_s = all_results[condition_name]["rgb"]
        rgbd_s = all_results[condition_name]["rgbd"]
        print(f"   RGB  → dets: {rgb_s.get('avg_detections', 0):.1f}  "
              f"conf: {rgb_s.get('avg_confidence', 0):.3f}  "
              f"rate: {rgb_s.get('detection_rate', 0):.1%}")
        if rgbd_s:
            print(f"   RGB-D→ dets: {rgbd_s.get('avg_detections', 0):.1f}  "
                  f"conf: {rgbd_s.get('avg_confidence', 0):.3f}  "
                  f"rate: {rgbd_s.get('detection_rate', 0):.1%}")

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"{'Condition':<25} {'Modality':<8} {'Detections':>12} {'Confidence':>12} "
          f"{'Det Rate':>10} {'Latency':>10}")
    print(f"{'-'*80}")
    for cond, mods in all_results.items():
        for mod, s in mods.items():
            if not s:
                continue
            print(f"{cond:<25} {mod:<8} {s['avg_detections']:>12.1f} "
                  f"{s['avg_confidence']:>12.3f} "
                  f"{s['detection_rate']:>10.1%} "
                  f"{s['avg_latency_ms']:>8.1f}ms")
        print()
    print(f"{'='*80}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    results_path = os.path.join(output_dir, "robustness_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved: {results_path}")

    return all_results