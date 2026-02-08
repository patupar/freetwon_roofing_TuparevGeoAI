# scripts/train_effnet_b0.py
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def _add_src_to_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def main() -> None:
    _add_src_to_path()

    from freetownroofer.models.effnet_b0 import train_from_yaml

    parser = argparse.ArgumentParser(
        description="Trains EfficientNet-B0 roof material classifier from  YAML config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config that contains paths.active_manifest and train.* settings.",
    )
    args = parser.parse_args()

    run_root = train_from_yaml(args.config)
    print(f"\nTraining done. Run folder: {run_root}")


if __name__ == "__main__":
    main()
