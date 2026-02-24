"""Run the thermal evaluation experiments."""

import argparse

from src.thermal.thermal_eval import evaluate_cross_modal


def main(args: argparse.Namespace) -> None:
    results = evaluate_cross_modal(
        config_path=args.config,
        output_dir=args.output_dir,
        max_images=args.max_images,
    )

    if not results:
        print("\nNo results — make sure FLIR ADAS dataset is downloaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_config.yaml")
    parser.add_argument("--output-dir", default="results/thermal")
    parser.add_argument("--max-images", type=int, default=500)
    args = parser.parse_args()
    main(args)