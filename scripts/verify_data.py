"""Check data/raw files against data/raw/SHA256SUMS. Exit 1 if any file is missing or changed.

Used by the nightly run so missing or altered raw data stops the run instead of being re-downloaded.
"""

import hashlib
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    problems = []
    for line in (RAW / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        path = RAW / name
        if not path.exists():
            problems.append(f"MISSING {name}")
        elif sha256(path) != expected:
            problems.append(f"CHECKSUM MISMATCH {name}")
    for p in problems:
        print(f"DATA ERROR: {p}", file=sys.stderr)
    if problems:
        print("Raw data failed verification; not re-downloading. Restore from backup.", file=sys.stderr)
        return 1
    print("raw data verified (sha256)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
