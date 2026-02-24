"""RGB-D early fusion for object detection.

Early fusion = concatenate depth as an extra channel to RGB before
feeding into the detector. This is the simplest fusion approach.

For YOLOv8, we can't directly feed 4-channel input (the backbone
expects 3 channels). So we use two approaches:

1. Depth-as-channel: Encode depth into one of the RGB channels
   (replace blue channel, or use HHA encoding)
2. Depth-overlay: Overlay depth information on the RGB image
   as a visual feature

For a more principled approach, you'd modify the first conv layer
of the backbone to accept 4 channels and fine-tune. We implement
this as well.
"""

import cv2
import numpy as np


def create_rgbd_overlay(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Create a depth-overlaid RGB image.

    Replaces the blue channel with the normalized depth map.
    This is a simple early fusion that doesn't require model modification.

    Args:
        rgb: BGR image (H, W, 3).
        depth: Depth map (H, W), uint8 normalized 0-255.

    Returns:
        Modified BGR image with depth in blue channel.
    """
    result = rgb.copy()

    # Resize depth to match RGB if needed
    if depth.shape[:2] != rgb.shape[:2]:
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]))

    # Replace blue channel with depth
    result[:, :, 0] = depth

    return result


def create_hha_encoding(depth: np.ndarray) -> np.ndarray:
    """Create HHA encoding from a depth map.

    HHA encoding converts depth into 3 channels:
    - H: Horizontal disparity (related to depth)
    - H: Height above ground (estimated)
    - A: Angle with gravity (surface normal direction)

    This gives the detector richer geometric information
    than raw depth alone.

    Args:
        depth: Depth map (H, W), float32.

    Returns:
        HHA image (H, W, 3), uint8.
    """
    h, w = depth.shape[:2]

    # Channel 1: Horizontal disparity (inverse depth)
    depth_safe = np.clip(depth, 1e-6, None)
    disparity = 1.0 / depth_safe
    disparity = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Channel 2: Height above ground (approximate using y-coordinate + depth)
    # Assume camera is at a fixed height looking slightly downward
    y_coords = np.arange(h).reshape(-1, 1).repeat(w, axis=1).astype(np.float32)
    height_estimate = y_coords * depth_safe / h  # Rough projection
    height_estimate = cv2.normalize(height_estimate, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Channel 3: Surface angle (approximate via depth gradients)
    grad_x = cv2.Sobel(depth, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth, cv2.CV_64F, 0, 1, ksize=3)
    angle = np.arctan2(grad_y, grad_x)
    angle = cv2.normalize(angle, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    hha = np.stack([disparity, height_estimate, angle], axis=2)
    return hha


def create_depth_colorized(depth: np.ndarray) -> np.ndarray:
    """Convert depth to a colorized 3-channel image.

    Uses a colormap to encode depth as color, which a standard
    3-channel detector can process without architecture changes.

    Args:
        depth: Depth map (H, W), uint8 normalized.

    Returns:
        Colorized depth (H, W, 3), BGR.
    """
    return cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)


def create_rgbd_4channel(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Create a 4-channel RGB-D image for custom model input.

    This requires modifying the model's first conv layer to accept
    4 channels. Used for the fine-tuned model.

    Args:
        rgb: BGR image (H, W, 3).
        depth: Depth map (H, W), uint8 normalized.

    Returns:
        4-channel image (H, W, 4).
    """
    if depth.shape[:2] != rgb.shape[:2]:
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]))

    if len(depth.shape) == 2:
        depth = depth[:, :, np.newaxis]

    return np.concatenate([rgb, depth], axis=2)


def create_side_by_side(rgb: np.ndarray, depth: np.ndarray,
                        fused: np.ndarray) -> np.ndarray:
    """Create a side-by-side visualization: RGB | Depth | Fused.

    Useful for README visualizations and demo videos.
    """
    h, w = rgb.shape[:2]

    # Ensure depth is 3-channel for display
    if len(depth.shape) == 2:
        depth_vis = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
    else:
        depth_vis = depth

    # Resize all to same height
    depth_vis = cv2.resize(depth_vis, (w, h))
    fused_vis = cv2.resize(fused, (w, h)) if fused.shape[:2] != (h, w) else fused

    # Add labels
    for img, label in [(rgb, "RGB"), (depth_vis, "Depth"), (fused_vis, "Fused")]:
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    return np.hstack([rgb, depth_vis, fused_vis])