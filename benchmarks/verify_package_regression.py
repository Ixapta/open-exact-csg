"""Run the release gate: PYTHONPATH=src python benchmarks/verify_package_regression.py

The exit code is 0 only for the status "pass". Live mode needs manifold3d and a CGAL driver.
"""

import argparse
import sys
from pathlib import Path

from open_exact_csg.release_verify import (
    RegressionMode, RegressionStatus, verify_package_regression)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the engine, adapters and file formats.")
    parser.add_argument("--mode", choices=[mode.value for mode in RegressionMode],
                        default=RegressionMode.OFFLINE_TIER1.value)
    parser.add_argument("--threads", type=int, default=4, help="2 to 16, compared with 1")
    parser.add_argument("--library-path", type=Path, help="default: build the native library")
    parser.add_argument("--cgal-driver", type=Path,
                        help="built from competitors/drivers/cgal_epeck_driver.cpp")
    parser.add_argument("--max-medium-ms", type=float, default=2000.0,
                        help="time budget for a union of 2560 triangles")
    parser.add_argument("--max-medium-rss-mb", type=float, default=256.0,
                        help="memory budget for the same union")
    parser.add_argument("--json-out", type=Path, help="also write the report to this file")
    args = parser.parse_args()
    report = verify_package_regression(
        RegressionMode(args.mode), threads=args.threads, library_path=args.library_path,
        cgal_driver=args.cgal_driver, max_medium_ms=args.max_medium_ms,
        max_medium_rss_mb=args.max_medium_rss_mb)
    if args.json_out is not None:
        args.json_out.write_text(report.to_json() + "\n")
    print(f"status: {report.status}\nbooleans: {len(report.measurements)}\n"
          f"round trips: {len(report.parity)}\n"
          f"largest relative volume error: {report.max_relative_volume_error}\n"
          f"replay_sha256: {report.replay_sha256}")
    for comparator in report.comparators:
        print(f"{comparator.name}: {comparator.provenance} ({comparator.detail})")
    for failure in report.failures:
        print(f"failure: {failure}", file=sys.stderr)
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    sys.exit(main())
