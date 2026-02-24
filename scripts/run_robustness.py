"""Run robustness evaluation — RGB and RGB-D side-by-side across all conditions.

Usage:
    python scripts/run_robustness.py                    # All 5000 COCO val images
    python scripts/run_robustness.py --max-images 500   # Quick test with subset
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.augmentation.robustness_test import evaluate_robustness


# ─── Charting ──────────────────────────────────────────────────────────────────

def plot_robustness_comparison(results: dict, output_dir: str) -> None:
    """Generate comparison bar charts: RGB vs RGB-D across all conditions."""
    conditions = list(results.keys())
    x = np.arange(len(conditions))
    width = 0.35

    metrics = [
        ("avg_detections", "Avg Detections per Image",  "detections_comparison.png"),
        ("avg_confidence", "Avg Detection Confidence",   "confidence_comparison.png"),
        ("detection_rate", "Detection Rate (≥1 object)", "detection_rate_comparison.png"),
    ]

    for metric_key, ylabel, filename in metrics:
        rgb_vals  = [results[c]["rgb"].get(metric_key, 0)  for c in conditions]
        rgbd_vals = [results[c]["rgbd"].get(metric_key, 0) for c in conditions]

        fig, ax = plt.subplots(figsize=(14, 6))
        bars_rgb  = ax.bar(x - width / 2, rgb_vals,  width, label="RGB",   color="#4C72B0", alpha=0.85)
        bars_rgbd = ax.bar(x + width / 2, rgbd_vals, width, label="RGB-D", color="#DD8452", alpha=0.85)

        ax.set_xlabel("Condition", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"Robustness: {ylabel} — RGB vs RGB-D", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=35, ha="right", fontsize=10)
        ax.legend(fontsize=11)
        ax.grid(axis="y", alpha=0.3)

        # Annotate bars with values
        for bar in bars_rgb:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        for bar in bars_rgbd:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        out_path = os.path.join(output_dir, filename)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Chart saved: {out_path}")


def write_markdown_summary(results: dict, output_path: str) -> None:
    """Write a markdown table summarising robustness results."""
    lines = [
        "# Robustness Evaluation Results\n",
        "Conditions tested on COCO val2017 images. "
        "RGB-D uses early fusion (depth in blue channel, MiDaS estimated).\n",
        "| Condition | Modality | Avg Detections | Avg Confidence | Det Rate | Latency (ms) |",
        "|:---|:---|---:|---:|---:|---:|",
    ]

    for cond, mods in results.items():
        for mod, s in mods.items():
            if not s:
                continue
            det_rate_pct = s["detection_rate"] * 100
            lines.append(
                f"| {cond} | {mod.upper()} "
                f"| {s['avg_detections']:.2f} "
                f"| {s['avg_confidence']:.3f} "
                f"| {det_rate_pct:.1f}% "
                f"| {s['avg_latency_ms']:.1f} |"
            )

    lines += [
        "",
        "## Key Observations",
        "<!-- Fill in after inspecting results -->",
        "- Which conditions cause the largest detection drop?",
        "- Does RGB-D maintain more stable detections under lighting changes?",
        "- What is the latency overhead of the depth fusion step?",
    ]

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Markdown summary saved: {output_path}")


# ─── Entry point ───────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    print("=" * 60)
    print("Robustness Evaluation: RGB vs RGB-D")
    if args.max_images:
        print(f"Images per condition: {args.max_images} (subset)")
    else:
        print("Images per condition: ALL (full COCO val2017)")
    print("=" * 60 + "\n")

    os.makedirs(args.output_dir, exist_ok=True)

    results = evaluate_robustness(
        config_path=args.config,
        image_dir=args.image_dir,
        depth_dir=args.depth_dir,
        output_dir=args.output_dir,
        max_images=args.max_images,
    )

    if not results:
        print("No results generated — check your image/depth directories.")
        return

    # Generate charts
    print("\nGenerating comparison charts...")
    plot_robustness_comparison(results, args.output_dir)

    # Write markdown summary
    write_markdown_summary(
        results,
        os.path.join(args.output_dir, "robustness_summary.md"),
    )

    print(f"\n{'='*60}")
    print(f"All outputs in: {args.output_dir}/")
    print("  robustness_results.json      — raw numbers")
    print("  robustness_summary.md        — markdown table")
    print("  detections_comparison.png    — bar chart")
    print("  confidence_comparison.png    — bar chart")
    print("  detection_rate_comparison.png— bar chart")
    print("  vis/<condition>/             — sample annotated images")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run robustness evaluation: RGB vs RGB-D across 7 degraded conditions"
    )
    parser.add_argument("--config",     default="configs/project_config.yaml")
    parser.add_argument("--image-dir",  default="data/coco/val2017")
    parser.add_argument("--depth-dir",  default="data/coco/val2017_depth",
                        help="Pre-computed MiDaS depth maps (uint8 PNG, same filenames as RGB)")
    parser.add_argument("--output-dir", default="results/robustness")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Limit images per condition (default: all 5000)")
    args = parser.parse_args()
    main(args)