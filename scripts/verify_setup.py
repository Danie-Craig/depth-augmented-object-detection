"""Verify all dependencies"""

import sys


def check_import(module_name: str, display_name: str | None = None) -> bool:
    name = display_name or module_name
    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [OK] {name} ({version})")
        return True
    except ImportError as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def main() -> None:
    print(f"Python {sys.version}\n")

    print("=== GPU ===")
    import torch
    if torch.cuda.is_available():
        print(f"  [OK] CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("  [WARN] No CUDA")

    print("\n=== Core ===")
    for m in ["torch", "torchvision", "cv2", "numpy", "pandas", "yaml", "tqdm", "PIL"]:
        check_import(m)

    print("\n=== Detection ===")
    check_import("ultralytics")

    print("\n=== Depth ===")
    check_import("timm")

    print("\n=== COCO Tools ===")
    check_import("pycocotools")

    print("\n=== Visualization ===")
    for m in ["matplotlib", "seaborn"]:
        check_import(m)

    print("\nSetup verified.")


if __name__ == "__main__":
    main()
