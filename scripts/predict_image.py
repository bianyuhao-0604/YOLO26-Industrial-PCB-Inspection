"""Run full-image or Patch640 inference on a local image."""

import argparse
from pathlib import Path

from pcb_inspection.inference import predict_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output class-mask PNG.")
    parser.add_argument("--mode", choices=("full", "patch640"), default="patch640")
    parser.add_argument("--device", default="0")
    parser.add_argument("--vote-threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        predict_image(
            args.model,
            args.image,
            args.output,
            mode=args.mode,
            device=int(args.device) if args.device.isdecimal() else args.device,
            threshold=args.vote_threshold,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
