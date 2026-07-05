"""Generate synthetic blood-culture optical time series for pipeline validation.

This produces a labelled dataset of per-vial optical feature series: a growth
group whose turbidity rises along a logistic curve from a random onset frame,
and a flat control group with capture noise only.

This is a SYNTHETIC validation of the HemoVision feature and classification
pipeline. It does NOT replace real laboratory capture of blood-culture bottles;
the feature magnitudes are illustrative and are not calibrated to any optical
instrument or culture medium. Its only purpose is to make the pipeline runnable,
testable and demonstrable end-to-end before controlled lab data is available.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hemovision.synthetic.generator import SyntheticConfig, generate_dataset, write_dataset_csv

DEFAULT_OUTPUT = Path("data/synthetic/synthetic_series.csv")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vials-per-class", type=int, default=20, help="Vials per class")
    parser.add_argument("--frames", type=int, default=16, help="Frames per vial")
    parser.add_argument("--interval-minutes", type=float, default=30.0, help="Frame interval")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = SyntheticConfig(
        n_vials_per_class=args.vials_per_class,
        n_frames=args.frames,
        frame_interval_minutes=args.interval_minutes,
        seed=args.seed,
    )
    dataset = generate_dataset(config)
    output = write_dataset_csv(dataset, args.output)
    print(f"Wrote {len(dataset)} vials x {config.n_frames} frames to {output}")


if __name__ == "__main__":
    main()
