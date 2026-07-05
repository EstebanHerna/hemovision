"""Pre-commit guard that rejects staged files above a size threshold.

Large binaries bloat the repository and slow clones. Model artifacts and the
synthetic dataset are intentionally small; this hook keeps it that way.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_MAX_KB = 1024


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Files to check")
    parser.add_argument("--max-kb", type=int, default=DEFAULT_MAX_KB, help="Size limit in KB")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    oversized = [
        path
        for path in args.files
        if path.is_file() and path.stat().st_size > args.max_kb * 1024
    ]
    for path in oversized:
        print(f"{path} exceeds {args.max_kb} KB ({path.stat().st_size // 1024} KB)")
    return 1 if oversized else 0


if __name__ == "__main__":
    sys.exit(main())
