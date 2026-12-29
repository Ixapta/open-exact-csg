"""Release regression gate and reproducible benchmark.

Both run the native engine on every catalog fixture and on a pair of displaced icospheres, with one
thread and with several. The exact oracle and the mesh verifier judge the results. The regression
gate also audits the C++ sources and holds a medium union to a time and a memory budget. These are
the only measurements of time and memory that are judged. replay_sha256 leaves all of them out.

External comparators only run in the LIVE_COMPARATORS modes, and only if all of them are present.
"""

import json
import math
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from fractions import Fraction
from functools import partial, reduce
from hashlib import sha256
from importlib import import_module, metadata
from importlib.util import find_spec
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from open_exact_csg.adapters import ExactMesh, boolean_difference
from open_exact_csg.exact_oracle import (
    Mesh, Operation, evaluate_boolean, evaluate_csg_tree)
from open_exact_csg.fixture_catalog import box_mesh, build_fixture_catalog, tetrahedron
from open_exact_csg.mesh_io import CadMeshFormat, read_cad_mesh, write_cad_mesh
from open_exact_csg.mesh_verifier import Expectation, MeshReport, verify_mesh
from open_exact_csg.native_engine import (
    NativeEngineConfig, audit_v5_sources, build_native_library)
from open_exact_csg.bench_contract import (
    Availability, Family, SearchEntry, probe_competitors, run_competitor)

TOLERANCE = 1e-12  # of every relative volume error
_SPHERES = "displaced-icospheres"
_COMPARATORS = "manifold3d", Family.CGAL.value


class RegressionMode(StrEnum):
    OFFLINE_TIER1 = "offline_tier1"
    LIVE_COMPARATORS = "live_comparators"


class RegressionStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    COMPARATOR_UNAVAILABLE = "comparator_unavailable"


class ReproMode(StrEnum):
    OFFLINE_SMOKE = "offline_smoke"
    LIVE_COMPARATORS = "live_comparators"


class ComparatorProvenance(StrEnum):
    OFFLINE_REFERENCE_ONLY = "offline_reference_only"  # not measured by this run
    RECORDED_LIVE = "recorded_live"


@dataclass(frozen=True)
class Baseline:
    subject: str
    engine: str
    threads: int | None  # None: not recorded or not applicable
    low: float
    high: float | None  # None: it hit a timeout, so `low` is a lower bound
    unit: str


@dataclass(frozen=True)
class BaselineTable:
    source: str
    hardware: str
    operations: int
    rows: tuple[Baseline, ...]


_V5, _EPECK, _EPICK, _MANIFOLD = (
    "v5-reference", "cgal-5.6-epeck", "cgal-5.6-epick", "manifold3d-4.0.0")
RECORDED_BASELINES = BaselineTable(
    "Recorded v5 reference measurements on an 8-core AMD EPYC host, not of this package",
    "AMD EPYC Milan (Zen 3), 8 cores", 51, tuple(Baseline(*row) for row in (
        ("speedup over cgal-5.6-epeck", _V5, 1, 5.0, 22.0, "x"),
        ("speedup over cgal-5.6-epeck", _V5, 8, 5.9, 76.0, "x"),
        ("speedup over cgal-5.6-epick, 50k and 200k CAD gears", _V5, None, 39.0, 54.0, "x"),
        ("10k_organic", _V5, 1, 9.37, 15.13, "ms"),
        ("50k_organic", _V5, 8, 44.68, 52.11, "ms"),
        ("50k_organic union", _MANIFOLD, None, 85.10, 85.10, "ms"),
        ("200k_organic", _V5, 8, 129.39, 139.31, "ms"),
        ("200k_organic self-intersections", _V5, 8, 0, 0, "count"),
        ("200k_organic self-intersections", _MANIFOLD, None, 2, 2, "count"),
        ("200k_organic peak RSS", _V5, None, 132.9, 132.9, "MB"),
        ("200k_organic peak RSS", _EPECK, None, 349.8, 349.8, "MB"),
        ("50k_cad_gears", _V5, 8, 472, 518, "ms"),
        ("50k_cad_gears", _MANIFOLD, None, 30, 54, "ms"),
        ("200k_cad_gears", _V5, 8, 1582.56, 1761.51, "ms"),
        ("200k_cad_gears", _MANIFOLD, None, 83, 200, "ms"),
        ("200k_cad_gears", _EPECK, None, 120_000, None, "ms"),
        ("200k_cad_gears", _EPICK, None, 84_349, 86_845, "ms"),
        ("max relative volume error vs CGAL", _V5, None, 1.24e-14, 1.24e-14, "ratio"),
        ("max relative volume error vs CGAL", _MANIFOLD, None, 3.35e-8, 3.35e-8, "ratio"),
        ("1T and 8T mismatches of 51", _V5, None, 0, 0, "count"),
        ("ASan and UBSan clean runs of 78", _V5, None, 78, 78, "count"),
    )))


@dataclass(frozen=True)
class Measurement:
    case: str
    input_triangles: int
    boundary_edges: int
    non_manifold_edges: int
    non_manifold_vertices: int
    self_intersections: int
    euler_characteristic: int
    verifier_reasons: tuple[str, ...]  # any defect; for fixtures also a wrong Euler characteristic
    reference: str  # what the volume is compared with
    relative_volume_error: float
    sha256_one_thread: str
    sha256_threaded: str


@dataclass(frozen=True)
class ParityRecord:
    subject: str  # an adapter or a file format
    status: RegressionStatus
    relative_volume_error: float


@dataclass(frozen=True)
class ComparatorResult:
    case: str
    relative_volume_error: float  # against the native engine
    self_intersections: int


@dataclass(frozen=True)
class ComparatorRecord:
    name: str
    provenance: ComparatorProvenance
    detail: str
    results: tuple[ComparatorResult, ...]


@dataclass(frozen=True)
class _Report:
    mode: StrEnum
    status: RegressionStatus
    threads: int
    comparators: tuple[ComparatorRecord, ...]
    measurements: tuple[Measurement, ...]  # none if a comparator was unavailable
    failures: tuple[str, ...]
    timings_ms: dict[str, float]

    def _evidence(self) -> dict:
        return {name: value for name, value in asdict(self).items() if name != "timings_ms"}

    @property
    def replay_sha256(self) -> str:
        """Digest of everything except the timings."""
        return sha256(json.dumps(self._evidence(), sort_keys=True).encode()).hexdigest()

    @property
    def max_relative_volume_error(self) -> float | None:
        return max((row.relative_volume_error for row in self.measurements), default=None)

    def to_json(self) -> str:
        more = {"timings_ms": self.timings_ms, "replay_sha256": self.replay_sha256,
                "max_relative_volume_error": self.max_relative_volume_error}
        return json.dumps(self._evidence() | more, indent=2, sort_keys=True)


@dataclass(frozen=True)
class RegressionReport(_Report):
    parity: tuple[ParityRecord, ...]
    v5_structural_violations: tuple[str, ...] = ()
    medium_mesh_triangles: int = 0  # of both operands; 0 if a comparator was unavailable
    medium_mesh_sha256_1t: str = ""
    medium_mesh_sha256_threaded: str = ""


@dataclass(frozen=True)
class ReproReport(_Report):
    provenance: ComparatorProvenance


def _icosphere(center, waves, subdivisions=2) -> ExactMesh:
    """20 * 4^subdivisions displaced triangles on a grid of 2^-20."""
    g = (1 + 5**0.5) / 2
    p = np.array([np.roll((0, a, b * g), k) for k in range(3) for a in (-1, 1) for b in (-1, 1)])
    t = np.array([p[[i, j, k]] for i, j, k in permutations(range(12), 3)
                  if i < min(j, k) and np.linalg.det(p[[i, j, k]]) > 0
                  and np.linalg.norm(p[[i, j, k]].sum(0)) > 4])
    for _ in range(subdivisions):
        m = t + np.roll(t, -1, axis=1)
        t = np.concatenate(
            [m, *(np.stack([2 * t[:, i], m[:, i], m[:, i - 1]], 1) for i in range(3))])
    p = t.reshape(-1, 3)
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    p *= 1 + 0.1 * np.sin(waves * p[:, :1]) * np.cos(waves * p[:, 1:2])
    vertices, faces = np.unique(np.round((p + center) * 2**20), axis=0, return_inverse=True)
    return ExactMesh(vertices / 2**20, faces.reshape(-1, 3))


def _relative(error: Fraction, scale: Fraction) -> float:
    return float(abs(error) / (scale if scale else 1))


def _milliseconds(since: int) -> float:
    return (perf_counter_ns() - since) / 1e6


def _measure(case, meshes, op, threads, library, timings, expected=Expectation()):
    """Return the exact volume and a function that completes the row with the volume error."""
    results = []
    for count in (1, threads):
        since = perf_counter_ns()
        results.append(reduce(
            lambda a, b: getattr(a, op)(b, threads=count, library_path=library), meshes))
        timings[f"{case} {count}T"] = _milliseconds(since)
    report = verify_mesh(results[0].to_rational_mesh(), expected)
    return report.volume, partial(
        Measurement, case, sum(mesh.num_faces for mesh in meshes), report.boundary_edges,
        report.non_manifold_edges, report.non_manifold_vertices, report.self_intersections,
        report.euler_characteristic, report.reasons,
        sha256_one_thread=results[0].sha256_digest(), sha256_threaded=results[1].sha256_digest())


def _measure_fixtures(threads, library, timings) -> list[Measurement]:
    rows = []
    for fixture in build_fixture_catalog().fixtures:
        truth = fixture.expected
        volume, row = _measure(
            fixture.fixture_id, [ExactMesh.from_mesh(mesh) for mesh in fixture.operands],
            fixture.operation, threads, library, timings,
            Expectation(components=truth.components, genus=truth.genus))
        exact = evaluate_csg_tree(fixture.tree).volume  # evaluate_boolean, but also for chains
        rows.append(row(reference="exact_oracle",
                        relative_volume_error=_relative(volume - exact, exact)))
    return rows


def _measure_spheres(spheres, threads, library, timings) -> tuple[list[Measurement], dict]:
    """The rows, and the volumes, which must agree by inclusion and exclusion."""
    a, b = (verify_mesh(mesh.to_rational_mesh()).volume for mesh in spheres)
    volumes, rows = {}, []
    for op in Operation:
        volumes[op], row = _measure(f"{_SPHERES}/{op}", spheres, op, threads, library, timings)
        rows.append(row)
    union, common, difference, either = volumes.values()
    gaps = (union + common - a - b, union + common - a - b, difference + common - a,
            either + common - union)
    return [row(reference="inclusion_exclusion", relative_volume_error=_relative(gap, a + b))
            for row, gap in zip(rows, gaps)], volumes


@dataclass(frozen=True)
class _TrimeshLike:  # what the adapter needs of a trimesh.Trimesh
    vertices: np.ndarray
    faces: np.ndarray


def _parity(subject, same: bool, mesh: ExactMesh, exact: Fraction) -> ParityRecord:
    error = _relative(verify_mesh(mesh.to_rational_mesh()).volume - exact, exact)
    passed = same and error <= TOLERANCE
    return ParityRecord(subject, RegressionStatus.PASS if passed else RegressionStatus.FAIL, error)


def _through_file(mesh: ExactMesh, path: Path, fmt: CadMeshFormat) -> ExactMesh:
    write_cad_mesh(mesh, path, fmt)
    return read_cad_mesh(path, fmt)


def _measure_parity(threads, library) -> list[ParityRecord]:
    """One difference through every container and file format. Binary32 holds its coordinates."""
    solids = tetrahedron(6, 6, 6), box_mesh((0, 0, 0), (3, 3, 3))
    exact = evaluate_boolean(*solids, Operation.DIFFERENCE).volume
    options = {"threads": threads, "library_path": library}
    meshes = [ExactMesh.from_mesh(solid) for solid in solids]
    direct = meshes[0].difference(meshes[1], **options)
    records = []
    for name, wrap in (("exact_mesh", ExactMesh.from_mesh), ("raw_arrays", ExactMesh.to_arrays),
                       ("rational_mesh", ExactMesh.to_rational_mesh),
                       ("trimesh", lambda mesh: _TrimeshLike(*mesh.to_arrays()))):
        inputs = [wrap(mesh) for mesh in meshes]
        output = boolean_difference(inputs, **options)
        back = ExactMesh.from_mesh(output)
        same = type(output) is type(inputs[0]) and back.sha256_digest() == direct.sha256_digest()
        records.append(_parity(f"adapter/{name}", same, back, exact))
    with TemporaryDirectory() as folder:
        for fmt in CadMeshFormat:
            path = Path(folder, fmt)
            inputs = [_through_file(mesh, path, fmt) for mesh in meshes]
            result = inputs[0].difference(inputs[1], **options)
            output = _through_file(result, path, fmt)
            same = all((new.vertices[new.faces] == old.vertices[old.faces]).all()
                       for new, old in zip((*inputs, output), (*meshes, result)))
            records.append(_parity(f"cad_file/{fmt}", same, output, exact))
    return records


def _peak_rss_mb() -> float:
    from resource import RUSAGE_SELF, getrusage  # POSIX only, but the package imports this module

    return getrusage(RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def _measure_medium(threads, library, timings) -> dict:
    """The union of 2560 triangles. The memory is by how much it raises the peak of the process."""
    a, b = _icosphere((0, 0, 0), 5, 3), _icosphere((0.4, 0.3, 0.2), 7, 3)
    digests, before = [], _peak_rss_mb()
    for name, count in (("1t", 1), ("threaded", threads)):
        since = perf_counter_ns()
        result = a.union(b, threads=count, library_path=library)
        timings[f"v5_medium_{name}_ms"] = _milliseconds(since)
        digests.append(result.sha256_digest())
    timings["v5_medium_rss_delta_mb"] = _peak_rss_mb() - before
    return {"medium_mesh_triangles": a.num_faces + b.num_faces,
            "medium_mesh_sha256_1t": digests[0], "medium_mesh_sha256_threaded": digests[1]}


def _check_budget(name, value) -> None:
    if type(value) not in (int, float):  # so no bool
        raise TypeError(f"{name} must be an int or a float")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite")


def _check_v5(report, max_medium_ms, max_medium_rss_mb) -> list[str]:
    """The messages leave out what was measured, because replay_sha256 covers them."""
    failures = [f"v5_sources: {violation}" for violation in report.v5_structural_violations]
    if report.medium_mesh_sha256_1t != report.medium_mesh_sha256_threaded:
        failures.append("v5_medium: the thread count changes the result")
    if not report.timings_ms["v5_medium_threaded_ms"] <= max_medium_ms:
        failures.append(f"v5_medium: slower than {max_medium_ms} ms")
    if not report.timings_ms["v5_medium_rss_delta_mb"] <= max_medium_rss_mb:
        failures.append(f"v5_medium: needs more than {max_medium_rss_mb} MB")
    return failures


def _check_measurement(row: Measurement) -> list[str]:
    failures = [f"{row.case}: {reason}" for reason in row.verifier_reasons]
    if row.sha256_one_thread != row.sha256_threaded:
        failures.append(f"{row.case}: the thread count changes the result")
    if not row.relative_volume_error <= TOLERANCE:  # so NaN fails
        failures.append(f"{row.case}: relative volume error {row.relative_volume_error}")
    return failures


def _run_manifold(op, a: ExactMesh, b: ExactMesh) -> tuple[float, MeshReport | None]:
    module = import_module("manifold3d")
    since = perf_counter_ns()
    first, second = (module.Manifold(module.Mesh64(
        vert_properties=mesh.vertices, tri_verts=mesh.faces.astype(np.uint64))) for mesh in (a, b))
    result = {Operation.UNION: first.__add__, Operation.INTERSECTION: first.__xor__,
              Operation.DIFFERENCE: first.__sub__}[op](second)
    mesh = result.to_mesh64()  # evaluates it
    elapsed = _milliseconds(since)
    if result.status() != module.Error.NoError:
        return elapsed, None
    return elapsed, verify_mesh(
        Mesh(mesh.vert_properties[:, :3].tolist(), mesh.tri_verts.tolist()))


def _run_cgal(record, op, a: ExactMesh, b: ExactMesh) -> tuple[float, MeshReport | None]:
    """The time includes process launch and file access."""
    run = run_competitor(record, op, a.to_rational_mesh(), b.to_rational_mesh(), timeout=60.0)
    return run.execution.elapsed_ns / 1e6, run.validity


def _probe_comparators(cgal_driver) -> dict[str, tuple[str, Callable | None]]:
    """Per comparator what was found, and how to run it: None if it is absent."""
    manifold = "not installed", None
    if find_spec("manifold3d") is not None:
        manifold = metadata.version("manifold3d"), _run_manifold
    config = {} if cgal_driver is None else {Family.CGAL: SearchEntry(Path(cgal_driver))}
    record = probe_competitors(config)[list(Family).index(Family.CGAL)]
    cgal = record.reason.value, None
    if record.availability is Availability.AVAILABLE:
        cgal = record.version, partial(_run_cgal, record)
    return dict(zip(_COMPARATORS, (manifold, cgal), strict=True))


def _run_comparator(name, detail, run, spheres, ours, timings, failures) -> ComparatorRecord:
    results = []
    for op in (Operation.UNION, Operation.INTERSECTION, Operation.DIFFERENCE):  # all offer these
        case = f"{_SPHERES}/{op}"
        timings[f"{case} {name}"], report = run(op, *spheres)
        if report is None:
            failures.append(f"{case}: {name} gave no result")
        else:
            results.append(ComparatorResult(
                case, _relative(report.volume - ours[op], ours[op]), report.self_intersections))
    return ComparatorRecord(name, ComparatorProvenance.RECORDED_LIVE, detail, tuple(results))


def _unmeasured(details: dict[str, str]) -> tuple[ComparatorRecord, ...]:
    return tuple(ComparatorRecord(name, ComparatorProvenance.OFFLINE_REFERENCE_ONLY, detail, ())
                 for name, detail in details.items())


def _status(failures) -> RegressionStatus:
    return RegressionStatus.FAIL if failures else RegressionStatus.PASS


def _collect(mode, threads, library_path, cgal_driver) -> dict:
    """The fields that both reports share."""
    if NativeEngineConfig(threads).threads == 1:
        raise ValueError("threads must be at least 2, to compare with one thread")
    comparators, found = _unmeasured(dict.fromkeys(_COMPARATORS, "not measured offline")), {}
    if mode == RegressionMode.LIVE_COMPARATORS:  # equal to the ReproMode of that name
        found = _probe_comparators(cgal_driver)
        if None in [run for _, run in found.values()]:
            return {"mode": mode, "status": RegressionStatus.COMPARATOR_UNAVAILABLE,
                    "threads": threads, "measurements": (), "failures": (), "timings_ms": {},
                    "comparators": _unmeasured(
                        {name: f"{detail}, not run" for name, (detail, _) in found.items()})}
    library = build_native_library() if library_path is None else Path(library_path)
    timings, spheres = {}, (_icosphere((0, 0, 0), 5), _icosphere((0.4, 0.3, 0.2), 7))
    sphere_rows, volumes = _measure_spheres(spheres, threads, library, timings)
    rows = *_measure_fixtures(threads, library, timings), *sphere_rows
    failures = [failure for row in rows for failure in _check_measurement(row)]
    if found:
        comparators = tuple(_run_comparator(name, *how, spheres, volumes, timings, failures)
                            for name, how in found.items())
    return {"mode": mode, "status": _status(failures), "threads": threads,
            "comparators": comparators, "measurements": rows, "failures": tuple(failures),
            "timings_ms": timings}


def verify_package_regression(
        mode: RegressionMode = RegressionMode.OFFLINE_TIER1, *, threads: int = 4,
        library_path: Path | str | None = None,
        max_medium_ms: float = 2000.0, max_medium_rss_mb: float = 256.0,  # see _measure_medium
        cgal_driver: Path | str | None = None) -> RegressionReport:
    """Judge the engine, the adapters and the file formats. Only live mode uses `cgal_driver`."""
    _check_budget("max_medium_ms", max_medium_ms)
    _check_budget("max_medium_rss_mb", max_medium_rss_mb)
    fields = _collect(RegressionMode(mode), threads, library_path, cgal_driver)
    if fields["status"] is RegressionStatus.COMPARATOR_UNAVAILABLE:
        return RegressionReport(**fields, parity=())
    parity = tuple(_measure_parity(threads, library_path))
    failures = *fields["failures"], *(f"{record.subject}: no lossless round trip"
                                      for record in parity
                                      if record.status is not RegressionStatus.PASS)
    report = RegressionReport(
        **fields, parity=parity, v5_structural_violations=audit_v5_sources(),
        **_measure_medium(threads, library_path, fields["timings_ms"]))
    failures += tuple(_check_v5(report, max_medium_ms, max_medium_rss_mb))
    return replace(report, failures=failures, status=_status(failures))


def run_repro_benchmark(
        mode: ReproMode = ReproMode.OFFLINE_SMOKE, *, threads: int = 4,
        library_path: Path | str | None = None,
        cgal_driver: Path | str | None = None) -> ReproReport:
    """Time the engine, and in live mode also the comparators, on the same meshes."""
    fields = _collect(ReproMode(mode), threads, library_path, cgal_driver)
    return ReproReport(**fields, provenance=fields["comparators"][0].provenance)


def _table(head, rows) -> list[str]:
    return ["", *(f"| {' | '.join(map(str, row))} |" for row in (head, ["---"] * len(head), *rows))]


def _range(row: Baseline) -> str:
    if row.high is None:
        return f"> {row.low:g} {row.unit} (timeout)"
    return " to ".join(f"{value:.6g}" for value in sorted({row.low, row.high})) + f" {row.unit}"


def render_repro_markdown(report: ReproReport) -> str:
    """The measurements of this run, then the comparators, then the recorded baselines."""
    times, many, baselines = report.timings_ms, f"{report.threads}T", RECORDED_BASELINES
    lines = ["# Exact boolean benchmark", "",
             f"Mode `{report.mode}`, status `{report.status}`, replay `{report.replay_sha256}`",
             *(f"\nFailure: {failure}" for failure in report.failures)]
    lines += _table(
        ("Case", "Triangles in", "1T ms", f"{many} ms", "Volume error", "Reference",
         "Self-intersections", f"1T == {many}"),
        [(row.case, row.input_triangles, f"{times[f'{row.case} 1T']:.2f}",
          f"{times[f'{row.case} {many}']:.2f}", f"{row.relative_volume_error:.1e}", row.reference,
          row.self_intersections, "yes" if row.sha256_one_thread == row.sha256_threaded else "NO")
         for row in report.measurements])
    lines += _table(("Comparator", "ComparatorProvenance", "Detail"),
                    [(c.name, c.provenance, c.detail) for c in report.comparators])
    compared = [(c.name, r.case, f"{times[f'{r.case} {c.name}']:.2f}",
                 f"{r.relative_volume_error:.1e}", r.self_intersections)
                for c in report.comparators for r in c.results]
    if compared:
        lines += _table(
            ("Comparator", "Case", "ms", "Volume difference", "Self-intersections"), compared)
    lines += ["", f"Not from this run: {baselines.source}.",
              f"{baselines.operations} operations on {baselines.hardware}."]
    lines += _table(("Baseline", "Engine", "Threads", "Recorded"),
                    [(row.subject, row.engine, row.threads if row.threads else "", _range(row))
                     for row in baselines.rows])
    return "\n".join(lines) + "\n"
