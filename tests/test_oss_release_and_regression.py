import importlib.util
import json
import os
import re
import subprocess
import sys
from contextlib import chdir
from dataclasses import replace
from pathlib import Path

import pytest

import open_exact_csg as csg
from open_exact_csg import native_engine, release_verify

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SCRIPTS = "repro_vs_cgal_manifold.py", "verify_package_regression.py"
OFFLINE = csg.ComparatorProvenance.OFFLINE_REFERENCE_ONLY
SPEC = importlib.util.spec_from_file_location("package_setup", ROOT / "setup.py")
SETUP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SETUP)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """Compiled from what a wheel has. Level 1 is quick, and the parity tests use that build too."""
    package = tmp_path_factory.mktemp("package")
    SETUP.copy_asset_trees(ROOT, package)
    return csg.build_native_library(opt_level=1, native_root=package / "_native")


@pytest.fixture(scope="module")
def scripts(library, tmp_path_factory):
    folder = tmp_path_factory.mktemp("reports")
    tight = script(SCRIPTS[1], library, "--json-out", folder / "tight", "--max-medium-ms", "1e-6")
    return {name: (script(name, library, "--json-out", folder / name), folder / name)
            for name in SCRIPTS} | {"tight": (tight, folder / "tight")}


@pytest.fixture(scope="module")
def regression(library, scripts):  # the scripts run meanwhile
    return csg.verify_package_regression(library_path=library)


def witness(tmp_path, **facts):
    (tmp_path / "witness.json").write_text(json.dumps(facts, sort_keys=True))


def script(name, library, *argv):
    return subprocess.Popen(
        [sys.executable, "-B", ROOT / "benchmarks" / name, "--library-path", library, *argv],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


def test_offline_regression_passes_and_replays(scripts, regression, tmp_path):
    assert (regression.status, regression.failures) == (csg.RegressionStatus.PASS, ())
    fixtures = [fixture.fixture_id for fixture in csg.build_fixture_catalog().fixtures]
    spheres = [f"displaced-icospheres/{op}" for op in csg.Operation]
    assert [row.case for row in regression.measurements] == fixtures + spheres
    for row in regression.measurements:
        assert (row.boundary_edges, row.non_manifold_edges, row.non_manifold_vertices,
                row.self_intersections, row.verifier_reasons) == (0, 0, 0, 0, ())
        assert row.sha256_one_thread == row.sha256_threaded
    assert regression.measurements[-1].input_triangles == 640
    assert 0 < regression.max_relative_volume_error <= 1e-12
    assert len(regression.parity) == 4 + len(csg.CadMeshFormat)
    assert {record.status for record in regression.parity} == {csg.RegressionStatus.PASS}
    assert {comparator.provenance for comparator in regression.comparators} == {OFFLINE}
    assert regression.v5_structural_violations == ()
    assert regression.medium_mesh_triangles == 2560
    assert len(regression.medium_mesh_sha256_1t) == 64
    assert regression.medium_mesh_sha256_1t == regression.medium_mesh_sha256_threaded

    run, out = scripts["verify_package_regression.py"]
    _, errors = run.communicate()
    assert run.returncode == 0, errors
    facts = json.loads(out.read_text())
    assert facts["replay_sha256"] == regression.replay_sha256
    assert facts["timings_ms"].keys() == regression.timings_ms.keys()
    witness(tmp_path, replay=regression.replay_sha256)


def test_offline_benchmark_marks_what_it_did_not_measure(library, scripts, tmp_path):
    report = csg.run_repro_benchmark(library_path=library)
    assert (report.status, report.provenance) == (csg.RegressionStatus.PASS, OFFLINE)
    assert not any(comparator.results for comparator in report.comparators)
    assert replace(report, timings_ms={}).replay_sha256 == report.replay_sha256
    assert replace(report, threads=5).replay_sha256 != report.replay_sha256
    text = csg.render_repro_markdown(report)
    assert text.count("| yes |") == len(report.measurements) == 50
    assert "| manifold3d | offline_reference_only | not measured offline |" in text
    assert text.index("Not from this run: Recorded v5 reference") < text.index("44.68 to 52.11 ms")

    run, out = scripts["repro_vs_cgal_manifold.py"]
    printed, errors = run.communicate()
    assert run.returncode == 0, errors
    assert json.loads(out.read_text())["replay_sha256"] == report.replay_sha256
    assert report.replay_sha256 in printed
    witness(tmp_path, replay=report.replay_sha256)


def test_live_modes_fail_closed(tmp_path):
    fake = tmp_path / "driver"  # it claims to be CGAL, but is no native binary
    fake.write_text("#!/bin/sh\necho ixapta-driver cgal-epeck 6.1 kernel EPECK\n")
    fake.chmod(0o700)
    digests = []
    for run, mode in ((csg.verify_package_regression, csg.RegressionMode.LIVE_COMPARATORS),
                      (csg.run_repro_benchmark, csg.ReproMode.LIVE_COMPARATORS)):
        for driver, reason in ((None, "NOT_CONFIGURED"), (fake, "NOT_A_NATIVE_BINARY")):
            # The library does not exist, so nothing can have been measured.
            report = run(mode, library_path=tmp_path / "missing.so", cgal_driver=driver)
            assert report.status is csg.RegressionStatus.COMPARATOR_UNAVAILABLE
            assert (report.measurements, report.timings_ms) == ((), {})
            assert report.max_relative_volume_error is None
            assert {(c.provenance, c.results) for c in report.comparators} == {(OFFLINE, ())}
            assert report.comparators[1].detail == f"{reason}, not run"
            digests.append(report.replay_sha256)
    assert "comparator_unavailable" in csg.render_repro_markdown(report)
    for run in [script(name, tmp_path / "missing.so", "--mode", "live_comparators")
                for name in SCRIPTS]:
        printed, errors = run.communicate()
        assert (run.returncode, errors) == (1, "")
        assert "comparator_unavailable" in printed
    witness(tmp_path, replays=len(set(digests)))


def test_the_gate_reports_every_kind_of_failure(regression, tmp_path):
    good = regression.measurements[0]
    assert release_verify._check_measurement(good) == []
    for change in ({"verifier_reasons": ("SELF_INTERSECTION",)}, {"sha256_threaded": "0"},
                   {"relative_volume_error": 1.1e-12}, {"relative_volume_error": float("nan")}):
        assert len(release_verify._check_measurement(replace(good, **change))) == 1
    mesh = csg.ExactMesh.from_mesh(csg.fixture_catalog.box_mesh((0, 0, 0), (1, 1, 1)))
    states = [release_verify._parity("x", *args).status
              for args in ((True, mesh, 1), (False, mesh, 1), (True, mesh, 2))]
    assert states == ["pass", "fail", "fail"]
    with pytest.raises(ValueError, match="at least 2"):  # nothing to compare with
        csg.verify_package_regression(threads=1, library_path=tmp_path / "missing.so")


def test_the_gate_enforces_the_v5_budgets(scripts, regression, tmp_path):
    run, out = scripts["tight"]
    _, errors = run.communicate()
    assert (run.returncode, errors) == (1, "failure: v5_medium: slower than 1e-06 ms\n")
    assert json.loads(out.read_text())["status"] == csg.RegressionStatus.FAIL

    def failures(**changes):
        return release_verify._check_v5(replace(regression, **changes), 2000.0, 256.0)

    assert failures() == []
    assert len(failures(v5_structural_violations=("x uses std::map",))) == 1
    assert len(failures(medium_mesh_sha256_threaded="0")) == 1
    for name, value in (("threaded_ms", 2001.0), ("rss_delta_mb", 257.0),
                        ("rss_delta_mb", float("nan"))):
        slow = regression.timings_ms | {f"v5_medium_{name}": value}
        assert len(failures(timings_ms=slow)) == 1
    for name in ("max_medium_ms", "max_medium_rss_mb"):
        for value in (0, -1.0, float("inf"), float("nan"), True, "9", None):
            with pytest.raises((TypeError, ValueError), match=name):
                csg.verify_package_regression(library_path="missing.so", **{name: value})
    witness(tmp_path, failures=errors)


def test_cli_module_runs_without_warnings(library, tmp_path):
    run = subprocess.run(
        [sys.executable, "-B", "-m", "open_exact_csg.csg_cli", "info",
         "--library-path", library], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert (run.returncode, run.stderr) == (0, "")
    assert json.loads(run.stdout)["package_version"] == csg.__version__
    assert {"csg_cli", "run_csg_cli"} <= set(csg.__all__)
    assert csg.csg_cli.run_csg_cli is csg.run_csg_cli
    with pytest.raises(AttributeError, match="no_such_name"):
        csg.no_such_name
    witness(tmp_path, stderr=run.stderr)


class FakeBuildPy:  # what setup.py needs of setuptools
    def __init__(self, build_lib):
        self.build_lib = str(build_lib)

    def run(self):
        self.ran = True

    def get_outputs(self, include_bytecode=1):
        return ["module.py"]


def test_wheels_bundle_the_native_sources_and_the_addon(library, tmp_path):
    sources = [path.relative_to(ROOT) for path in
               (*SETUP.collect_native_files(ROOT), *SETUP.collect_blender_addon_files(ROOT))]
    assert {Path("native") / name for name in (
        "CMakeLists.txt", "include/open_exact_csg_abi.h", "src/oecsg_engine.cpp",
        *(f"src/v5/{path.name}" for path in (ROOT / "native/src/v5").glob("*.hpp")))} <= {*sources}
    assert Path("blender_addon/ixapta_exact_csg.py") in sources

    command = SETUP.make_build_py_class(FakeBuildPy)(tmp_path / "lib")
    package = tmp_path / "lib/open_exact_csg"
    for _ in range(2):  # a second build replaces the files of the first
        command.run()
    assert command.ran
    copies = [package / f"_{source}" for source in sources]
    assert command.get_outputs() == ["module.py", *map(str, copies)]
    assert sorted(path for path in package.rglob("*") if path.is_file()) == sorted(copies)
    for source, copy in zip(sources, copies):
        assert copy.read_bytes() == (ROOT / source).read_bytes()

    editable = SETUP.make_build_py_class(FakeBuildPy)(tmp_path / "editable")
    editable.editable_mode = True
    editable.run()
    assert editable.get_outputs() == ["module.py"] and not (tmp_path / "editable").exists()

    # In an installed package there is no checkout, so the engine is built from the copies.
    native = native_engine._resolve_native_root(package / "native_engine.py")
    assert native == package.resolve() / "_native"
    assert native_engine._resolve_native_root() == ROOT / "native"
    assert native_engine.audit_v5_sources(native) == ()
    assert csg.build_native_library(opt_level=1, native_root=native) == library
    boxes = [csg.fixture_catalog.box_mesh((k, k, k), (k + 2, k + 2, k + 2)) for k in (0, 1)]
    mesh, _ = csg.evaluate_boolean_native(*boxes, "union", library_path=library)
    assert csg.verify_mesh(mesh).volume == 15
    witness(tmp_path, files=[source.as_posix() for source in sources])


def test_old_headers_only_forward():
    for name, target in (("exact", "exact"), ("bvh_tri", "tri_stitch")):
        text = (ROOT / f"native/src/oecsg_{name}.hpp").read_text()
        assert text == f'#pragma once\n#include "v5/oecsg_v5_{target}.hpp"\n'


def test_readme(library, tmp_path):
    for text in ("51 operations", "CGAL 5.6 EPECK", "CGAL 5.6 EPICK", "manifold3d 4.0.0",
                 "Provenance:", "v5 reference", "native/src/v5/", "pip install .", "setup.py",
                 "open-addressing", "Vertex-CSR", "BVH5", "binary GCD",
                 "5.0x-76x+", "39x-54x", "1.24e-14", "3.35e-08", "132.9 MB", "349.8 MB", "78 of 78",
                 "### ExactMesh", "### trimesh", "blender_addon/ixapta_exact_csg.py",
                 "python -m open_exact_csg.csg_cli",
                 "cmake -S native -B build && cmake --build build",
                 "PYTHONPATH=src python benchmarks/verify_package_regression.py",
                 "PYTHONPATH=src python benchmarks/repro_vs_cgal_manifold.py",
                 "Large coplanar CAD faces are slow", "10x-15x slower", "2^26", "prebuilt wheels"):
        assert text in README
    for text in ("compact rewrite", "much slower", "They do not describe the engine"):
        assert text not in README
    assert not re.search(r"/(home|tmp|Users|mnt)/|\w@\w", README)
    example, = re.findall(r"### ExactMesh\n\n```python\n(.*?)```", README, re.DOTALL)
    with chdir(tmp_path):  # it writes part.stl
        exec(example, {})
    assert csg.read_cad_mesh(tmp_path / "part.stl", "stl_binary").volume == 56


def test_package_surface():
    assert csg.__version__ == "0.1.0"
    assert len(set(csg.__all__)) == len(csg.__all__)
    assert {"native_engine", "adapters", "mesh_io", "csg_cli", "release_verify", "ExactMesh",
            "boolean_union", "boolean_intersection", "boolean_difference",
            "verify_package_regression", "run_repro_benchmark", "render_repro_markdown",
            "RECORDED_BASELINES"} <= set(csg.__all__)
    assert all(hasattr(csg, name) for name in csg.__all__)
    assert csg.RECORDED_BASELINES.operations == 51
    assert "v5 reference" in csg.RECORDED_BASELINES.source
    assert {*SCRIPTS} <= {path.name for path in (ROOT / "benchmarks").glob("*.py")}
