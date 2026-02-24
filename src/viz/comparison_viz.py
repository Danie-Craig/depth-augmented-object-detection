"""Visualization utilities for comparing detection results across modalities and conditions."""

import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns


# ─── Robustness charts ─────────────────────────────────────────────────────────

def plot_robustness_comparison(results_path: str, output_dir: str) -> None:
    """Create bar charts comparing RGB vs RGB-D across all degraded conditions.

    Expects results with structure: results[condition][modality] → stats dict.
    """
    with open(results_path) as f:
        results = json.load(f)

    conditions = list(results.keys())
    x = np.arange(len(conditions))
    width = 0.35

    metrics = [
        ("avg_detections", "Avg Detections per Image",   "detections_comparison.png"),
        ("avg_confidence", "Avg Detection Confidence",    "confidence_comparison.png"),
        ("detection_rate", "Detection Rate (≥1 object)",  "detection_rate_comparison.png"),
    ]

    palette = sns.color_palette("deep", 2)
    rgb_color  = palette[0]
    rgbd_color = palette[1]

    for metric_key, ylabel, filename in metrics:
        rgb_vals  = [results[c]["rgb"].get(metric_key, 0)  for c in conditions]
        rgbd_vals = [results[c]["rgbd"].get(metric_key, 0) for c in conditions]

        fig, ax = plt.subplots(figsize=(14, 6))

        bars_rgb  = ax.bar(x - width / 2, rgb_vals,  width,
                           label="RGB",   color=rgb_color,  alpha=0.85, edgecolor="white")
        bars_rgbd = ax.bar(x + width / 2, rgbd_vals, width,
                           label="RGB-D", color=rgbd_color, alpha=0.85, edgecolor="white")

        # Annotate bar values
        for bar in bars_rgb:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        for bar in bars_rgbd:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

        # Baseline reference line (clean RGB)
        clean_rgb = results.get("clean", {}).get("rgb", {}).get(metric_key, None)
        if clean_rgb is not None:
            ax.axhline(y=clean_rgb, color="red", linestyle="--",
                       alpha=0.5, linewidth=1.2, label="RGB clean baseline")

        ax.set_xlabel("Condition", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{ylabel} — RGB vs RGB-D across Conditions", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=35, ha="right", fontsize=10)
        ax.legend(fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        plt.tight_layout()
        out_path = os.path.join(output_dir, filename)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Chart saved: {out_path}")


# ─── mAP summary chart ─────────────────────────────────────────────────────────

def plot_map_comparison(experiments: dict[str, dict], output_path: str) -> None:
    """Bar chart comparing mAP@50 and mAP@50:95 across experiments.

    Args:
        experiments: Dict mapping experiment label → metrics dict with
                     keys 'mAP_50' and 'mAP_50_95'.
        output_path: Where to save the chart.
    """
    labels   = list(experiments.keys())
    map50    = [experiments[l].get("mAP_50",    0) for l in labels]
    map50_95 = [experiments[l].get("mAP_50_95", 0) for l in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("muted", 2)

    ax.bar(x - width / 2, map50,    width, label="mAP@50",      color=palette[0], alpha=0.85)
    ax.bar(x + width / 2, map50_95, width, label="mAP@50:95",   color=palette[1], alpha=0.85)

    ax.set_xlabel("Experiment", fontsize=12)
    ax.set_ylabel("mAP", fontsize=12)
    ax.set_title("mAP Comparison across Modalities", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart saved: {output_path}")


# ─── Detection sample grid ─────────────────────────────────────────────────────

def create_detection_grid(
    image_dir: str,
    detector,
    output_path: str,
    num_images: int = 4,
) -> None:
    """Create a 2×2 grid of sample detection visualizations."""
    from pathlib import Path

    paths = sorted(Path(image_dir).glob("*.jpg"))[:num_images]
    if not paths:
        print(f"  No images found in {image_dir}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, img_path in enumerate(paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        result = detector.predict(img, image_id=idx)

        for det in result.detections:
            x1, y1, x2, y2 = det.bbox.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{det.class_name}:{det.confidence:.2f}",
                        (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[idx].imshow(rgb)
        axes[idx].set_title(f"Detections: {result.num_objects}", fontsize=11)
        axes[idx].axis("off")

    plt.suptitle("YOLOv8 Detection Samples", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Detection grid saved: {output_path}")