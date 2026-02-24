"""Run the camera calibration demonstration."""

import argparse
import json
import os

import numpy as np

from src.calibration.camera_calibration import (
    calibrate_camera,
    demonstrate_undistortion,
    generate_synthetic_checkerboard_images,
)


def main(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Generate synthetic checkerboard images
    print("=== Step 1: Generate Calibration Images ===")
    image_paths = generate_synthetic_checkerboard_images(
        output_dir=os.path.join(args.output_dir, "checkerboard_images"),
        num_images=args.num_images,
    )

    # Step 2: Run calibration
    print("\n=== Step 2: Calibrate Camera ===")
    result = calibrate_camera(image_paths)

    if result is None:
        print("Calibration failed.")
        return

    # Step 3: Save calibration results
    calib_data = {
        "camera_matrix": result.camera_matrix.tolist(),
        "dist_coeffs": result.dist_coeffs.tolist(),
        "reprojection_error": result.reprojection_error,
        "image_size": list(result.image_size),
        "num_images_used": result.num_images_used,
    }

    with open(os.path.join(args.output_dir, "calibration.json"), "w") as f:
        json.dump(calib_data, f, indent=2)

    # Step 4: Demonstrate undistortion
    print("\n=== Step 3: Demonstrate Undistortion ===")
    demonstrate_undistortion(
        image_paths[0],
        result,
        os.path.join(args.output_dir, "undistortion_comparison.jpg"),
    )

    print(f"\nCalibration complete. Results in {args.output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/calibration")
    parser.add_argument("--num-images", type=int, default=20)
    args = parser.parse_args()
    main(args)