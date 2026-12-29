"""Command line: python -m open_exact_csg.csg_cli {info,boolean}

Prints a JSON report. The exit code is 0 on success, 1 if the command failed, 2 for bad usage.
"""

import argparse
import ctypes
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from subprocess import SubprocessError

from open_exact_csg.adapters import ExactMesh
from open_exact_csg.exact_oracle import Operation
from open_exact_csg.mesh_io import CadMeshFormat, read_cad_mesh, write_cad_mesh
from open_exact_csg.native_engine import build_native_library


def _info(args) -> dict:
    from open_exact_csg import __version__  # the package imports this module first

    path = build_native_library() if args.library_path is None else args.library_path
    library = ctypes.CDLL(path.resolve())
    return {
        "package_version": __version__,
        "abi_version": library.oecsg_abi_version(),
        "avx2": library.oecsg_has_avx2() != 0,
        "ecosystem": {name: find_spec(name) is not None
                      for name in ("trimesh", "open3d", "manifold3d", "bpy")},
    }


def _summary(mesh: ExactMesh) -> dict:
    return {"num_vertices": mesh.num_vertices, "num_faces": mesh.num_faces,
            "volume": mesh.volume, "sha256": mesh.sha256_digest()}


def _boolean(args) -> dict:
    a, b = (read_cad_mesh(path, args.format) for path in (args.mesh_a, args.mesh_b))
    combine = getattr(a, args.op)  # every Operation is also the name of a method
    result = combine(b, threads=args.threads, library_path=args.library_path)
    write_cad_mesh(result, args.output, args.output_format or args.format)
    report = {"operation": args.op, "mesh_a": _summary(a), "mesh_b": _summary(b),
              "result": _summary(result), "stats": asdict(result.stats)}
    if args.report_json is not None:
        args.report_json.write_text(_json(report) + "\n")
    return report


def _json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m open_exact_csg.csg_cli",
                                     description="Exact booleans of closed triangle meshes.")
    commands = parser.add_subparsers(required=True, dest="command")
    info = commands.add_parser("info", help="report versions and optional packages")
    boolean = commands.add_parser("boolean", help="combine two mesh files")
    formats = [fmt.value for fmt in CadMeshFormat]
    boolean.add_argument("--op", required=True, choices=[op.value for op in Operation])
    for name in ("--mesh-a", "--mesh-b", "--output"):
        boolean.add_argument(name, required=True, type=Path)
    boolean.add_argument("--format", required=True, choices=formats, help="of both inputs")
    boolean.add_argument("--output-format", choices=formats, help="default: the input format")
    boolean.add_argument("--threads", type=int, default=1)
    boolean.add_argument("--report-json", type=Path, help="also write the report to this file")
    for command, run in ((info, _info), (boolean, _boolean)):
        command.set_defaults(run=run)
        command.add_argument("--library-path", type=Path, help="default: build the native library")
    return parser


def run_csg_cli(argv: Sequence[str]) -> int:
    """Run one command and return its exit code."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as stop:  # argparse has printed the usage
        return stop.code
    try:
        report = args.run(args)
    # AttributeError: the given library is not ours.
    except (AttributeError, OSError, RuntimeError, SubprocessError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(_json(report))
    return 0


if __name__ == "__main__":
    sys.exit(run_csg_cli(sys.argv[1:]))
