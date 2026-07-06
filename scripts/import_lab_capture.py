"""Convert a real laboratory time-lapse capture of one vial into the dataset schema.

Phase 1 replaces the synthetic generator with real photographs of inoculated
bottles. This script applies the same optical feature extraction as the pipeline
and writes a CSV with exactly the columns produced by
``scripts/generate_synthetic_series.py``, so training and evaluation are
unchanged. No real data ships in the repository yet; see
``docs/phase1_protocol.md`` for the capture protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hemovision.capture.lab_import import capture_to_rows, load_frames, write_capture_csv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory of ordered PNG frames for one vial")
    parser.add_argument("--vial-id", required=True, help="Vial identifier")
    parser.add_argument("--label", choices=["growth", "control"], required=True, help="Class label")
    parser.add_argument("--interval-minutes", type=float, default=30.0, help="Capture interval")
    parser.add_argument("--roi-fraction", type=float, default=0.6, help="Centered ROI fraction")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    frames = load_frames(args.directory, args.interval_minutes)
    if not frames:
        raise SystemExit(f"No PNG frames found in {args.directory}")
    rows = capture_to_rows(args.vial_id, frames, args.label, roi_fraction=args.roi_fraction)
    output = write_capture_csv(rows, args.output)
    print(f"Wrote {len(rows)} frames to {output}")


if __name__ == "__main__":
    main()
