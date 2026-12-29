"""Out-of-process benchmark runner for four real competitors.

A family is AVAILABLE only when the configured native binary itself proves identity and version;
nothing is ever substituted.
"""

import os
import re
import struct
import subprocess
import tempfile
import time
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import NamedTuple

from open_exact_csg.exact_oracle import Mesh, Operation
from open_exact_csg.mesh_verifier import (
    MeshInputError, MeshReport, codes, verify_mesh)


class Family(StrEnum):
    CGAL = "cgal-epeck"
    LIBIGL = "libigl-mesh-boolean"
    BLENDER = "blender-exact"
    CHERCHI = "interactive-robust-booleans"


ProbeReason = codes(
    "ProbeReason", "VERIFIED", "NOT_CONFIGURED", "EXECUTABLE_NOT_FOUND", "TEST_STUB_REFUSED",
    "NOT_A_NATIVE_BINARY", "LIBRARY_EVIDENCE_MISSING", "HASH_PIN_MISSING", "HASH_MISMATCH",
    "PROBE_FAILED", "IDENTITY_MISMATCH", "VERSION_OUT_OF_RANGE")
ParseReason = codes(
    "ParseReason", "OVERSIZED", "TRUNCATED", "TRAILING_DATA", "BAD_HEADER", "BAD_COUNT",
    "BAD_NUMBER", "NON_FINITE", "BAD_FACE", "INDEX_OUT_OF_RANGE")
Availability = codes("Availability", "AVAILABLE", "UNAVAILABLE")
CoordinateLabel = codes("CoordinateLabel", "EXACT_OUTPUT", "ROUNDED_OUTPUT")
CgalAlgorithm = StrEnum("CgalAlgorithm", "COREFINEMENT NEF")


class MeshFormat(StrEnum):
    RATIONAL = "rational.off"
    BINARY32 = "binary32.off"
    OBJ = "binary64.obj"


class SearchEntry(NamedTuple):
    executable: Path
    expected_sha256: str | None = None


class CompetitorRecord(NamedTuple):
    family: Family
    reason: ProbeReason
    executable: Path | None = None
    sha256: str | None = None
    version: str | None = None  # None where only the pinned hash identifies it

    @property
    def availability(self) -> Availability:
        return Availability("AVAILABLE" if self.reason == "VERIFIED" else "UNAVAILABLE")


class _Spec(NamedTuple):
    identify: tuple
    identify_exit: int
    banner: str
    versions: tuple | None  # half-open range; None demands a hash pin instead
    marks: tuple  # one must occur in the binary
    layout: MeshFormat
    arguments: tuple
    operations: tuple  # command words in the order of Operation
    solver: str | None = None


# Runs inside Blender and prints the solver that the modifier really holds.
_BLENDER_SCRIPT = '''
import bpy, sys
operation, *paths, target = sys.argv[sys.argv.index("--") + 1:]
def load(path):
    rows = [r.split() for r in open(path)]
    split = 2 + int(rows[1][0])
    mesh = bpy.data.meshes.new("m")
    mesh.from_pydata([tuple(map(float, r)) for r in rows[2:split]], [],
                     [tuple(map(int, r[1:])) for r in rows[split:]])
    item = bpy.data.objects.new("o", mesh)
    bpy.context.collection.objects.link(item)
    return item
first, second = map(load, paths)
boolean = first.modifiers.new("b", "BOOLEAN")
boolean.operation, boolean.object, boolean.solver = operation, second, "EXACT"
mesh = first.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
mesh.calc_loop_triangles()
rows = ["OFF", f"{len(mesh.vertices)} {len(mesh.loop_triangles)} 0"]
rows += [" ".join(map(repr, v.co)) for v in mesh.vertices]
rows += ["3 %d %d %d" % tuple(t.vertices) for t in mesh.loop_triangles]
open(target, "w", newline="").write("\\n".join(rows) + "\\n")
print("\\nixapta-solver " + boolean.solver, flush=True)
'''


def _driver(name, versions):
    banner = rf"^ixapta-driver {name} (\d+\.\d+)\S* kernel EPECK$"
    return _Spec(("--identify",), 0, banner, versions, (b"CGAL",), MeshFormat.RATIONAL, (),
                 tuple(Operation))


_FAMILIES = {
    Family.CGAL: _driver("cgal-epeck", ((6, 1), (6, 4))),
    Family.LIBIGL: _driver("libigl-mesh-boolean", ((2, 4), (3, 0))),
    Family.BLENDER: _Spec(
        ("--version",), 0, r"^Blender (\d+\.\d+)", ((4, 2), (6, 0)),
        (b"libgmp", b"__gmpz_", b"GNU MP: "), MeshFormat.BINARY32,
        ("--background", "--factory-startup", "--python-exit-code", "1", "--python-expr",
         _BLENDER_SCRIPT, "--"),
        ("UNION", "INTERSECT", "DIFFERENCE"), "EXACT"),
    # No version switch: the usage text gives identity, a pinned hash the version.
    Family.CHERCHI: _Spec(
        (), 255, r"^\./exact_boolean BOOL_OPERATION \(intersection OR union OR subtraction\) ",
        None, (b"exact_boolean",), MeshFormat.OBJ, (),
        ("union", "intersection", "subtraction", "xor")),
}


class Execution(NamedTuple):
    returncode: int | None  # None when `stderr` names a launch failure or timeout
    stdout: str
    stderr: str
    elapsed_ns: int


def execute_argv(argv: tuple, timeout: float) -> Execution:
    """Run without a shell, in a fresh directory and a minimal environment."""
    with tempfile.TemporaryDirectory() as folder:
        environment = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "HOME": folder,
                       "TMPDIR": folder, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}
        started = time.perf_counter_ns()
        try:
            done = subprocess.run(argv, shell=False, env=environment, cwd=folder, timeout=timeout,
                                  stdin=subprocess.DEVNULL, capture_output=True,
                                  encoding="utf-8", errors="replace")
            outcome = done.returncode, done.stdout, done.stderr
        except (subprocess.TimeoutExpired, OSError) as error:
            outcome = None, "", type(error).__name__
        return Execution(*outcome, time.perf_counter_ns() - started)


def _probe(name, entry, timeout):
    """A file that fails a static check is never run."""
    spec, version = _FAMILIES[name], None
    if entry is None:
        return CompetitorRecord(name, ProbeReason.NOT_CONFIGURED)
    path, pin = Path(entry.executable).absolute(), entry.expected_sha256
    if not path.is_file() or not os.access(path, os.X_OK):
        return CompetitorRecord(name, ProbeReason.EXECUTABLE_NOT_FOUND, path)
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    reason = next((code for code, failed in (
        ("TEST_STUB_REFUSED", b"IXAPTA_TEST_STUB" in content),
        ("NOT_A_NATIVE_BINARY", not content.startswith((b"\x7fELF", b"\xcf\xfa\xed\xfe", b"MZ"))),
        ("LIBRARY_EVIDENCE_MISSING", b"Compiled without GMP" in content
         or not any(mark in content for mark in spec.marks)),
        ("HASH_PIN_MISSING", not (pin or spec.versions)),
        ("HASH_MISMATCH", pin and pin.lower() != digest),
    ) if failed), "VERIFIED")
    if reason == "VERIFIED":
        run = execute_argv((str(path), *spec.identify), timeout)
        match = re.search(spec.banner, run.stdout, re.MULTILINE)
        if run.returncode != spec.identify_exit:
            reason = "PROBE_FAILED"
        elif match is None:
            reason = "IDENTITY_MISMATCH"
        elif spec.versions:
            version, (low, high) = match[1], spec.versions
            if not low <= tuple(map(int, version.split("."))) < high:
                reason = "VERSION_OUT_OF_RANGE"
    return CompetitorRecord(name, ProbeReason(reason), path, digest, version)


def probe_competitors(search_config: dict[Family, SearchEntry],
                      timeout: float = 30.0) -> tuple[CompetitorRecord, ...]:
    """One record per family, in order; PATH is never searched."""
    if not set(search_config) <= set(Family):
        raise ValueError("search_config names an unknown competitor family")
    return tuple(_probe(name, search_config.get(name), timeout) for name in Family)


def _path_argument(path):
    text = str(path)
    if text[:1] in ("", "-") or "\0" in text:
        raise ValueError("a path must not be empty or look like an option")
    return text


def build_competitor_argv(family: Family, executable, operation: Operation, input_a, input_b,
                          output, algorithm: CgalAlgorithm = "corefinement") -> tuple[str, ...]:
    spec = _FAMILIES[family]
    mode = (CgalAlgorithm(algorithm).value,) if family == Family.CGAL else ()
    words = dict(zip(Operation, spec.operations[:3] if "corefinement" in mode else spec.operations))
    if operation not in words:
        raise ValueError(f"{family} does not offer {operation}")
    return (_path_argument(executable), *spec.arguments, *mode, str(words[operation]),
            *map(_path_argument, (input_a, input_b, output)))


def _number(value, layout):
    exact = Fraction(value)
    if layout == MeshFormat.RATIONAL:
        return str(exact)
    width = "f" if layout == MeshFormat.BINARY32 else "d"
    stored = struct.unpack(width, struct.pack(width, float(exact)))[0]
    if Fraction(stored) != exact:
        raise ValueError("the competitor cannot store this coordinate exactly")
    return repr(stored)


def export_mesh(mesh: Mesh, layout: MeshFormat = MeshFormat.RATIONAL) -> bytes:
    """Byte-deterministic text that never rounds a coordinate."""
    head, mark, arity, base = ["OFF", f"{len(mesh.vertices)} {len(mesh.faces)} 0"], "", "3", 0
    if layout == MeshFormat.OBJ:
        head, mark, arity, base = [], "v ", "f", 1
    rows = [mark + " ".join(_number(c, layout) for c in v) for v in mesh.vertices]
    rows += [" ".join((arity, *(str(i + base) for i in f))) for f in mesh.faces]
    return "".join(f"{row}\n" for row in head + rows).encode("ascii")


class ParsedMesh(NamedTuple):
    vertices: tuple
    faces: tuple
    label: CoordinateLabel


_INDICES = r"(\d{1,12}) (\d{1,12}) (\d{1,12}) ?"
_RATIONAL = r"-?\d{1,4000}(/[1-9]\d{0,3999})?"
_DECIMAL = r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"


def _need(condition, reason):
    if not condition:
        raise MeshInputError(ParseReason(reason))


def _coordinate(word, rational):
    _need(not re.match("(?i)[+-]?(nan|inf)", word), "NON_FINITE")
    _need(re.fullmatch(_RATIONAL if rational else _DECIMAL, word), "BAD_NUMBER")
    _need(rational or isfinite(float(word)), "NON_FINITE")
    return Fraction(word if rational else float(word))


def parse_competitor_mesh(data: bytes, layout: MeshFormat = MeshFormat.RATIONAL,
                          max_elements: int = 5_000_000) -> ParsedMesh:
    _need(data.endswith(b"\n"), "TRUNCATED")
    _need(data.isascii(), "BAD_NUMBER")
    lines = data.decode("ascii").split("\n")[:-1]
    base = int(layout == MeshFormat.OBJ)  # first index; also words before a vertex
    if base:  # OBJ declares no counts: a cut at a line end only shows as open edges
        rows, face_rows = ([r for r in lines if r.startswith(mark)] for mark in ("v ", "f "))
        sizes, count = (len(rows), len(face_rows)), len(rows) + len(face_rows)
    else:
        _need(lines[0] == "OFF", "BAD_HEADER")
        declared = re.fullmatch(_INDICES, "".join(lines[1:2]))
        _need(declared, "BAD_COUNT")
        sizes = int(declared[1]), int(declared[2])
        count = 2 + sum(sizes)
        rows, face_rows = lines[2:2 + sizes[0]], lines[2 + sizes[0]:]
    _need(max(sizes) <= max_elements, "OVERSIZED")
    _need(len(lines) >= count, "TRUNCATED")
    _need(len(lines) == count, "TRAILING_DATA")
    rational = layout == MeshFormat.RATIONAL
    vertices, faces = [], []
    for row in rows:
        words = row.split(" ")[base:]
        _need(len(words) == 3, "BAD_NUMBER")
        vertices.append(tuple(_coordinate(word, rational) for word in words))
    for row in face_rows:
        match = re.fullmatch(("f " if base else "3 ") + _INDICES, row)
        _need(match, "BAD_FACE")
        faces.append(tuple(int(index) - base for index in match.groups()))
        _need(all(0 <= i < len(vertices) for i in faces[-1]), "INDEX_OUT_OF_RANGE")
    return ParsedMesh(tuple(vertices), tuple(faces),
                      CoordinateLabel("EXACT_OUTPUT" if rational else "ROUNDED_OUTPUT"))


class CompetitorRun(NamedTuple):
    execution: Execution
    solver: str | None
    mesh: ParsedMesh | None = None  # None if the run failed or used another solver
    validity: MeshReport | None = None


def run_competitor(record: CompetitorRecord, operation: Operation, mesh_a: Mesh, mesh_b: Mesh,
                   timeout: float, algorithm: CgalAlgorithm = "corefinement") -> CompetitorRun:
    """The output gets a validity report, never truth status."""
    if record.availability != Availability.AVAILABLE:
        raise ValueError(f"{record.family} is unavailable: {record.reason}")
    spec = _FAMILIES[record.family]
    with tempfile.TemporaryDirectory() as folder:
        a, b, out = (Path(folder, f"{stem}-{spec.layout}") for stem in ("a", "b", "out"))
        a.write_bytes(export_mesh(mesh_a, spec.layout))
        b.write_bytes(export_mesh(mesh_b, spec.layout))
        run = execute_argv(build_competitor_argv(record.family, record.executable, operation,
                                                 a, b, out, algorithm), timeout)
        found = re.search(r"^ixapta-solver (\S+)$", run.stdout, re.MULTILINE)
        solver = found and found[1]
        if run.returncode != 0 or not out.is_file() or spec.solver not in (None, solver):
            return CompetitorRun(run, solver)
        parsed = parse_competitor_mesh(out.read_bytes(), spec.layout)
    return CompetitorRun(run, solver, parsed, verify_mesh(parsed))
