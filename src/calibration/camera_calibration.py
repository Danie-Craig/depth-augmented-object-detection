"""Camera calibration pipeline using OpenCV.

Demonstrates understanding of:
- Camera intrinsic parameters (focal length, principal point, distortion)
- Extrinsic parameters (rotation, translation between cameras)
- Checkerboard-based calibration workflow
- Reprojection error as a quality metric

Even though we use synthetic checkerboard images, the pipeline
is identical to what you'd use with real cameras.
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np
import yaml


@dataclass
class CalibrationResult:
    """Results from camera calibration."""
    camera_matrix: np.ndarray         # 3x3 intrinsic matrix
    dist_coeffs: np.ndarray           # Distortion coefficients
    reprojection_error: float         # RMS reprojection error (lower = better)
    num_images_used: int
    image_size: tuple[int, int]
    rvecs: list[np.ndarray]           # Rotation vectors for each image
    tvecs: list[np.ndarray]           # Translation vectors for each image


def generate_synthetic_checkerboard_images(
    output_dir: str,
    num_images: int = 20,
    board_size: tuple[int, int] = (9, 6),
    square_size: float = 25.0,
    image_size: tuple[int, int] = (640, 480),
) -> list[str]:
    """Generate synthetic checkerboard images for calibration.

    Creates rendered checkerboard images from various viewpoints,
    simulating what you'd capture with a real camera.

    Args:
        output_dir: Where to save generated images.
        num_images: Number of calibration images.
        board_size: Inner corners (columns, rows).
        square_size: Size of each square in mm.
        image_size: Output image size (width, height).

    Returns:
        List of generated image paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = []

    # Create 3D checkerboard points
    cols, rows = board_size
    board_width = (cols + 1) * int(square_size)
    board_height = (rows + 1) * int(square_size)

    for i in range(num_images):
        # Create a checkerboard image
        img = np.ones((board_height, board_width), dtype=np.uint8) * 255

        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    x1 = c * int(square_size)
                    y1 = r * int(square_size)
                    x2 = x1 + int(square_size)
                    y2 = y1 + int(square_size)
                    img[y1:y2, x1:x2] = 0

        # Apply random perspective transform (simulates different viewpoints)
        np.random.seed(i)
        w, h = image_size

        # Random but mild perspective distortion
        margin = 50
        src_pts = np.float32([
            [0, 0], [board_width, 0],
            [board_width, board_height], [0, board_height],
        ])
        dst_pts = np.float32([
            [margin + np.random.randint(-30, 30), margin + np.random.randint(-30, 30)],
            [w - margin + np.random.randint(-30, 30), margin + np.random.randint(-30, 30)],
            [w - margin + np.random.randint(-30, 30), h - margin + np.random.randint(-30, 30)],
            [margin + np.random.randint(-30, 30), h - margin + np.random.randint(-30, 30)],
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (w, h), borderValue=200)

        # Convert to 3-channel and add slight noise
        warped_bgr = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        noise = np.random.normal(0, 3, warped_bgr.shape).astype(np.int16)
        warped_bgr = np.clip(warped_bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        path = os.path.join(output_dir, f"calib_{i:03d}.jpg")
        cv2.imwrite(path, warped_bgr)
        paths.append(path)

    print(f"Generated {num_images} synthetic calibration images in {output_dir}")
    return paths


def calibrate_camera(
    image_paths: list[str],
    board_size: tuple[int, int] = (9, 6),
    square_size: float = 25.0,
) -> CalibrationResult | None:
    """Perform camera calibration from checkerboard images.

    Args:
        image_paths: List of paths to calibration images.
        board_size: Inner corners (columns, rows).
        square_size: Physical size of each square in mm.

    Returns:
        CalibrationResult or None if calibration fails.
    """
    cols, rows = board_size

    # Prepare 3D object points (same for all images)
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    obj_points = []  # 3D points in world space
    img_points = []  # 2D points in image plane
    image_size = None
    images_used = 0

    print(f"Finding checkerboard corners in {len(image_paths)} images...")

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]  # (width, height)

        # Find checkerboard corners
        ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

        if ret:
            # Refine corner locations to sub-pixel accuracy
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            obj_points.append(objp)
            img_points.append(corners_refined)
            images_used += 1

    if images_used < 3:
        print(f"Only {images_used} images had detectable corners. Need at least 3.")
        return None

    print(f"  Corners found in {images_used}/{len(image_paths)} images")
    print(f"  Running calibration...")

    # Calibrate
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None,
    )

    # Compute reprojection error
    total_error = 0.0
    for i in range(len(obj_points)):
        img_points_reproj, _ = cv2.projectPoints(
            obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs,
        )
        error = cv2.norm(img_points[i], img_points_reproj, cv2.NORM_L2) / len(img_points_reproj)
        total_error += error

    mean_error = total_error / len(obj_points)

    result = CalibrationResult(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error=mean_error,
        num_images_used=images_used,
        image_size=image_size,
        rvecs=rvecs,
        tvecs=tvecs,
    )

    print(f"\n  Calibration Results:")
    print(f"  {'='*40}")
    print(f"  Focal length (fx, fy): ({camera_matrix[0,0]:.1f}, {camera_matrix[1,1]:.1f})")
    print(f"  Principal point (cx, cy): ({camera_matrix[0,2]:.1f}, {camera_matrix[1,2]:.1f})")
    print(f"  Distortion coeffs: {dist_coeffs.ravel()[:5]}")
    print(f"  Reprojection error: {mean_error:.4f} pixels")
    print(f"  (< 0.5 is good, < 0.1 is excellent)")

    return result


def demonstrate_undistortion(
    image_path: str,
    calibration: CalibrationResult,
    output_path: str,
) -> None:
    """Show the effect of undistortion using calibration results.

    Creates a side-by-side comparison of original vs undistorted image.
    """
    img = cv2.imread(image_path)
    if img is None:
        return

    h, w = img.shape[:2]

    # Get optimal new camera matrix
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        calibration.camera_matrix, calibration.dist_coeffs, (w, h), 1, (w, h),
    )

    # Undistort
    undistorted = cv2.undistort(
        img, calibration.camera_matrix, calibration.dist_coeffs, None, new_camera_matrix,
    )

    # Crop to valid region
    x, y, w_roi, h_roi = roi
    if w_roi > 0 and h_roi > 0:
        undistorted_cropped = undistorted[y:y+h_roi, x:x+w_roi]
    else:
        undistorted_cropped = undistorted

    # Create side-by-side
    original_resized = cv2.resize(img, (400, 300))
    undistorted_resized = cv2.resize(undistorted_cropped, (400, 300))

    cv2.putText(original_resized, "Original", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(undistorted_resized, "Undistorted", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    combined = np.hstack([original_resized, undistorted_resized])
    cv2.imwrite(output_path, combined)
    print(f"  Undistortion comparison saved: {output_path}")