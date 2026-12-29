"""Print the benchmark as Markdown: PYTHONPATH=src python benchmarks/repro_vs_cgal_manifold.py

The exit code is 0 only if every result passed its checks. Offline mode measures this package alone.
Live mode also runs manifold3d and a CGAL driver, and measures nothing unless both are present.
"""

import argparse
import sys
from pathlib import Path

from open_exact_csg.release_verify import (
    RegressionStatus, ReproMode, render_repro_markdown, run_repro_benchmark)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the exact boolean engine.")
    parser.add_argument("--mode", choices=[mode.value for mode in ReproMode],
                        default=ReproMode.OFFLINE_SMOKE.value)
    parser.add_argument("--threads", type=int, default=4, help="2 to 16, compared with 1")
    parser.add_argument("--library-path", type=Path, help="default: build the native library")
    parser.add_argument("--cgal-driver", type=Path,
                        help="built from competitors/drivers/cgal_epeck_driver.cpp")
    parser.add_argument("--json-out", type=Path, help="also write the report to this file")
    args = parser.parse_args()
    report = run_repro_benchmark(ReproMode(args.mode), threads=args.threads,
                                 library_path=args.library_path, cgal_driver=args.cgal_driver)
    if args.json_out is not None:
        args.json_out.write_text(report.to_json() + "\n")
    print(render_repro_markdown(report))
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    sys.exit(main())
