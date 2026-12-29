"""Check the host ABI and replay the same corpus against a freshly installed wheel."""

import base64
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from concurrent.futures import ThreadPoolExecutor
from email import message_from_bytes
from pathlib import Path

import pytest

from open_exact_csg import (
    ExactMesh, Mesh, NativeStatus, fixture_catalog, mesh_verifier, native_engine,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "open_exact_csg"
DIST = f"{PACKAGE}-0.1.0"
SEED = 8128


def _run(tmp_path, env, argv, timeout=10):
    try:
        return subprocess.run(argv, cwd=tmp_path, env=env, check=True, timeout=timeout,
                              capture_output=True, text=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        error.add_note(f"stdout={error.stdout}\nstderr={error.stderr}")
        raise


ABI_DRIVER = r"""
#include "open_exact_csg_abi.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifndef __SANITIZE_ADDRESS__
#error Missing address sanitizer
#endif
#ifdef NDEBUG
#error ABI checks must be enabled
#endif

bool cleared(const oecsg_mesh_out& m) {
    return !m.verts && !m.faces && !m.num_verts && !m.num_faces;
}

double signed_volume(const oecsg_mesh_out& m) {
    assert(m.verts && m.faces && m.num_verts && m.num_faces);
    for (size_t i = 0; i < 3ull * m.num_verts; ++i)
        assert(std::isfinite(m.verts[i]));
    double sum = 0;
    for (size_t i = 0; i < 3ull * m.num_faces; i += 3) {
        const auto* f = m.faces + i;
        for (int k = 0; k < 3; ++k) assert(f[k] < m.num_verts);
        const auto* a = m.verts + 3ull * f[0];
        const auto* b = m.verts + 3ull * f[1];
        const auto* c = m.verts + 3ull * f[2];
        sum += a[0] * (b[1]*c[2] - b[2]*c[1])
             + a[1] * (b[2]*c[0] - b[0]*c[2])
             + a[2] * (b[0]*c[1] - b[1]*c[0]);
    }
    return sum / 6;
}

int main() {
    int version = oecsg_abi_version();
    assert(version == 1);
    double xyz[] = {0,0,0, 0,0,4, 0,4,0, 0,4,4, 4,0,0, 4,0,4, 4,4,0, 4,4,4};
    double shifted[24];
    for (int i = 0; i < 24; ++i) shifted[i] = xyz[i] + 2;
    uint32_t faces[] = {0,1,3, 0,3,2, 4,6,7, 4,7,5, 0,4,5, 0,5,1,
                        2,3,7, 2,7,6, 0,2,6, 0,6,4, 1,5,7, 1,7,3};
    oecsg_mesh_view a{xyz, 8, faces, 12}, b{shifted, 8, faces, 12};
    oecsg_mesh_out out{};
    oecsg_stats stats{};
    int ok = oecsg_boolean(&a, &b, OECSG_INTERSECTION, 2, &out, &stats);
    assert(ok == OECSG_OK && stats.true_int_pairs > 0);
    unsigned vertices = out.num_verts, triangles = out.num_faces;
    double volume = signed_volume(out);
    assert(std::abs(volume - 8) <= 1e-12);
    oecsg_mesh_free(&out);
    assert(cleared(out));

    auto reject = [&](int threads, int expected) {
        oecsg_mesh_out error_out{};
        int status = oecsg_boolean(&a, &b, OECSG_INTERSECTION, threads, &error_out, nullptr);
        assert(status == expected && cleared(error_out));
        return status;
    };
    int bad_arg = reject(0, OECSG_ERR_BAD_ARG);
    uint32_t broken[36];
    std::memcpy(broken, faces, sizeof faces);
    a.faces = broken;
    broken[0] = a.num_verts;
    int range = reject(1, OECSG_ERR_RANGE);
    broken[0] = broken[1];
    int degenerate = reject(1, OECSG_ERR_DEGENERATE);
    std::printf(R"({"version":%d,"volume":%.17g,"true_int_pairs":%lld,)"
                R"("vertices":%u,"faces":%u,)"
                R"("statuses":{"intersection":%d,"bad_arg":%d,"range":%d,"degenerate":%d}})",
                version, volume, static_cast<long long>(stats.true_int_pairs),
                vertices, triangles, ok, bad_arg, range, degenerate);
}
"""


def _sanitized_abi(tmp_path, env):
    compiler = shutil.which("g++")
    assert compiler
    (tmp_path / "abi_driver.cpp").write_text(ABI_DRIVER, encoding="utf-8")
    native = ROOT / "native"
    _run(tmp_path, env, [
        compiler, "-std=c++20", "-O2", "-g0", "-pthread", "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer", "-fno-sanitize-recover=all", "-fno-pie", "-no-pie",
        "-I", native / "include", native / "src/oecsg_engine.cpp", "abi_driver.cpp",
        "-o", "abi_driver",
    ], timeout=42)
    # Require instrumentation calls in the binary even if the compiler accepted the flags.
    symbols = _run(tmp_path, env, ["nm", "-D", "--undefined-only", "abi_driver"]).stdout
    assert "__asan_report_" in symbols and "__ubsan_handle_" in symbols
    run = _run(tmp_path, env, [tmp_path / "abi_driver"], timeout=5)
    assert not run.stderr, run.stderr
    abi = json.loads(run.stdout)
    assert abi["version"] == 1 and abi["true_int_pairs"] > 0
    assert abi["vertices"] > 0 and abi["faces"] > 0
    assert abs(abi["volume"] - 8) <= 1e-12
    assert abi["statuses"] == {"intersection": 0, "bad_arg": 1, "range": 3, "degenerate": 2}
    return abi, run.returncode


BUILDER_SRC = r"""
import runpy
import shutil
import sys
import tomllib
from pathlib import Path

from pip._vendor.distlib.wheel import Wheel

stage, purelib, wheelhouse = map(Path, sys.argv[1:])
project = tomllib.loads((stage / "pyproject.toml").read_text(encoding="utf-8"))["project"]
setup = runpy.run_path(str(stage / "setup.py"), run_name="wheel_setup")
package = project["name"].replace("-", "_")
source = stage / "src" / package
target = purelib / package
for module in source.rglob("*.py"):
    dest = target / module.relative_to(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(module, dest)
setup["copy_asset_trees"](stage, target)

dist = f"{package}-{project['version']}"
info = purelib / f"{dist}.dist-info"
info.mkdir()
headers = [
    "Metadata-Version: 2.1",
    f"Name: {project['name']}",
    f"Version: {project['version']}",
    f"Summary: {project['description']}",
    f"Author: {project['authors'][0]['name']}",
    f"License: {project['license']}",
    f"Requires-Python: {project['requires-python']}",
    *(f"Requires-Dist: {dep}" for dep in project["dependencies"]),
]
(info / "METADATA").write_text("\n".join(headers) + "\n\n", encoding="utf-8")
shutil.copyfile(stage / "LICENSE", info / "LICENSE")
wheel = Wheel(dist)
wheel.dirname = str(wheelhouse)
wheel.build({"purelib": str(purelib)}, tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]},
            wheel_version=(1, 0))
"""


def _stage_sources(stage):
    # Map checkout files to archive names independently of the setup helper.
    sources = {}
    ignored = {"__pycache__", "build", "dist", "CMakeFiles"}
    suffixes = {".py", ".cpp", ".hpp", ".h", ".inc"}
    for tree in ("src", "native", "blender_addon"):
        prefix = "" if tree == "src" else f"{PACKAGE}/_{tree}/"
        for src in (ROOT / tree).rglob("*"):
            rel = src.relative_to(ROOT / tree)
            if not src.is_file() or not ignored.isdisjoint(rel.parts):
                continue
            if src.suffix not in suffixes and src.name != "CMakeLists.txt":
                continue
            dest = stage / tree / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            sources[prefix + rel.as_posix()] = src
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "LICENSE", "README.md"):
        shutil.copyfile(ROOT / name, stage / name)
    return sources


def _check_wheel(wheel, sources):
    info = f"{DIST}.dist-info"
    record = f"{info}/RECORD"
    records = ("METADATA", "LICENSE", "WHEEL", "RECORD")
    expected = set(sources) | {f"{info}/{name}" for name in records}
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        assert sorted(members) == sorted(expected)
        prefix = f"{PACKAGE}/_native/"
        native = {name.removeprefix(prefix) for name in members if name.startswith(prefix)}
        assert native == {
            "CMakeLists.txt", "include/open_exact_csg_abi.h", "src/oecsg_engine.cpp",
            "src/oecsg_bvh_tri.hpp", "src/oecsg_exact.hpp",
            *(f"src/v5/oecsg_v5_{part}.hpp" for part in
              ("bvh", "exact", "intersect", "pipeline", "tables", "tri_stitch")),
        }
        addon = [name for name in members if name.startswith(f"{PACKAGE}/_blender_addon/")]
        assert addon == [f"{PACKAGE}/_blender_addon/ixapta_exact_csg.py"]
        for name, src in sources.items():
            assert archive.read(name) == src.read_bytes(), name
        assert archive.read(f"{info}/LICENSE") == (ROOT / "LICENSE").read_bytes()
        pkg_info = message_from_bytes(archive.read(f"{info}/METADATA"))
        assert pkg_info["Name"] == PACKAGE.replace("_", "-")
        assert pkg_info["Version"] == "0.1.0"
        manifest = message_from_bytes(archive.read(f"{info}/WHEEL"))
        assert manifest["Wheel-Version"] == "1.0" and manifest["Tag"] == "py3-none-any"
        assert manifest["Generator"].startswith("distlib ")
        rows = list(csv.reader(archive.read(record).decode("utf-8").splitlines()))
        assert sorted(row[0] for row in rows) == sorted(expected)
        for name, digest, size in rows:
            if name == record:
                assert (digest, size) == ("", "")
            else:
                data = archive.read(name)
                encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
                assert digest == "sha256=" + encoded.decode("ascii"), name
                assert size == str(len(data)), name
    return len(native) + len(addon)


def _install_wheel(tmp_path, env):
    tools = tmp_path / "tools"
    _run(tmp_path, env, [sys.executable, "-I", "-B", "-m", "venv", str(tools)], timeout=20)
    tools_python = tools / "bin/python"
    stage, purelib, wheelhouse = (tmp_path / d for d in ("stage", "purelib", "wheelhouse"))
    sources = _stage_sources(stage)
    wheelhouse.mkdir()
    _run(tmp_path, env, [str(tools_python), "-I", "-B", "-c", BUILDER_SRC,
                         str(stage), str(purelib), str(wheelhouse)])
    wheel, = wheelhouse.glob("*.whl")
    assert wheel.name == f"{DIST}-py3-none-any.whl"
    asset_count = _check_wheel(wheel, sources)
    wheel_hash = hashlib.sha256(wheel.read_bytes()).hexdigest()
    installed = tmp_path / "installed"
    assert not installed.exists()
    _run(tmp_path, env, [
        str(tools_python), "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-cache-dir", "install", "--no-index", "--no-deps", "--no-build-isolation",
        "--no-compile", "--ignore-installed", "--target", str(installed), str(wheel),
    ])
    info = installed / f"{DIST}.dist-info"
    assert (info / "INSTALLER").read_text().strip() == "pip"
    origin = json.loads((info / "direct_url.json").read_text(encoding="utf-8"))
    assert origin["url"] == wheel.as_uri()
    assert origin["archive_info"]["hashes"]["sha256"] == wheel_hash
    for name, src in sources.items():
        assert (installed / name).read_bytes() == src.read_bytes(), name
    return installed, wheel, wheel_hash, asset_count


SMOKE_CODE = r"""
import json
import os
import sys
from pathlib import Path

home = Path.cwd().resolve()
for entry in sys.path:
    path = Path(entry).resolve()
    assert not path.is_relative_to(os.environ["CHECKOUT_SRC"]), path
    assert not path.is_relative_to(home / "stage/src"), path

import open_exact_csg as csg

package = home / "installed/open_exact_csg"
origin = Path(csg.__file__).resolve()
assert origin == package / "__init__.py" and origin.is_relative_to(home)
for module in (csg.native_engine, csg.adapters, csg.fixture_catalog, csg.mesh_verifier):
    assert Path(module.__file__).resolve().parent == package, module.__file__
assert csg.__version__ == "0.1.0"
assert csg.native_engine.audit_v5_sources() == ()
library = csg.build_native_library(opt_level=1).resolve()
assert library.name == "libopen_exact_csg.so" and library.is_file()
assert library.is_relative_to(Path(os.environ["TMPDIR"]).resolve())

boxes = [csg.ExactMesh.from_mesh(csg.fixture_catalog.box_mesh((lo,) * 3, (lo + 4,) * 3))
         for lo in (0, 2)]
volumes = {}
for name, operation, expected in (("union", csg.boolean_union, 120),
                                  ("intersection", csg.boolean_intersection, 8),
                                  ("difference", csg.boolean_difference, 56)):
    mesh = operation(boxes, library_path=library)
    report = csg.verify_mesh(mesh.to_rational_mesh())
    assert report.reasons == () and report.volume == mesh.volume == expected, (name, report)
    volumes[name] = mesh.volume
print(json.dumps(dict(import_path=str(origin), library_path=str(library),
                      version=csg.__version__, volumes=volumes)))
"""


def _smoke(tmp_path, env, installed):
    cache = tmp_path / "library-cache"
    cache.mkdir(mode=0o700)
    paths = os.pathsep.join((str(installed), sysconfig.get_path("purelib")))
    child = dict(env, TMPDIR=str(cache), PYTHONPATH=paths, CHECKOUT_SRC=str(ROOT / "src"))
    run = _run(tmp_path, child, [sys.executable, "-B", "-P", "-S", "-c", SMOKE_CODE], timeout=30)
    smoke = json.loads(run.stdout)
    assert smoke["version"] == "0.1.0"
    assert smoke["volumes"] == {"union": 120, "intersection": 8, "difference": 56}
    origin = Path(smoke["import_path"]).resolve(strict=True)
    assert origin == installed.resolve() / PACKAGE / "__init__.py"
    library = Path(smoke["library_path"]).resolve(strict=True)
    assert library.name == "libopen_exact_csg.so" and library.is_file()
    assert library.is_relative_to(cache.resolve())
    smoke["import_path"] = str(origin.relative_to(tmp_path.resolve()))
    smoke["library_path"] = str(library.relative_to(tmp_path.resolve()))
    return library, smoke


def _cases(rng):
    x, y, z = (rng.randint(0, 8) for _ in range(3))
    n = rng.randint(2, 8)
    d = rng.randint(1, n - 1)
    a = fixture_catalog.box_mesh((x, y, z), (x + n, y + n, z + n))
    b = fixture_catalog.box_mesh((x + d, y, z), (x + d + n, y + n, z + n))
    empty = Mesh((), ())
    for op, overlap, right_empty, left_empty in (
        ("union", (n + d) * n * n, n**3, n**3),
        ("intersection", (n - d) * n * n, 0, 0),
        ("difference", d * n * n, n**3, 0),
    ):
        yield "coplanar sides", op, a, b, overlap
        yield "A,empty", op, a, empty, right_empty
        yield "empty,A", op, empty, a, left_empty

    # The first four box vertices form the square at the low x coordinate.
    for label, invalid in (
        ("repeated index", Mesh(a.vertices, ((0, 0, 3),) + a.faces[1:])),
        ("duplicate face", Mesh(a.vertices, a.faces + a.faces[:1])),
        ("flat tetrahedron", Mesh(a.vertices[:4], ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))),
    ):
        yield f"{label},A", "union", invalid, a, None
        yield f"A,{label}", "union", a, invalid, None


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _check_result(a, b, op, expected, threads, library):
    result, _ = native_engine.evaluate_boolean_native(
        a, b, op, threads=threads, library_path=library)
    report = mesh_verifier.verify_mesh(result)
    assert report.reasons == ()
    assert report.volume == expected
    if expected == 0:
        assert not result.faces
    return ExactMesh.from_mesh(result).sha256_digest(), int(report.volume)


def _replay(library, threads):
    rng = random.Random(SEED)
    entries = []
    accepted = rejected = 0
    for index in range(8):
        for label, op, a, b, expected in _cases(rng):
            case = f"seed={SEED} round={index} operands={label} operation={op}"
            try:
                inputs = _digest((a, b))
                if expected is None:
                    with pytest.raises(native_engine.NativeEngineError) as exc:
                        native_engine.evaluate_boolean_native(
                            a, b, op, threads=threads, library_path=library)
                    status = exc.value.args[0]
                    assert status is NativeStatus.DEGENERATE
                    entries.append((case, inputs, status.value))
                    rejected += 1
                else:
                    digest, volume = _check_result(a, b, op, expected, threads, library)
                    entries.append((case, inputs, digest, volume))
                    accepted += 1
            except (Exception, pytest.fail.Exception) as error:
                error.add_note(f"{case} threads={threads}")
                raise
    assert (accepted, rejected) == (72, 48), (SEED, threads)
    return entries, dict(accepted=accepted, rejected=rejected, replay_digest=_digest(entries))


def test_packaging_release(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_"))}
    env.update(
        CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1", TMPDIR=str(tmp_path), HOME=str(tmp_path),
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
        UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
        PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        abi_job = pool.submit(_sanitized_abi, tmp_path, env)
        installed, wheel, wheel_hash, assets = _install_wheel(tmp_path, env)
        library, smoke = _smoke(tmp_path, env, installed)
        one, single = _replay(library, threads=1)
        four, parallel = _replay(library, threads=4)
        assert one == four
        assert single == parallel
        abi, exit_code = abi_job.result()

    witness = {
        "abi": abi, "sanitizer_exit": exit_code,
        "wheel": wheel.name, "wheel_sha256": wheel_hash,
        "asset_count": assets, "smoke": smoke, "seed": SEED,
        "passes": {"1": single, "4": parallel}, "replay_digest": single["replay_digest"],
    }
    (tmp_path / "packaging_release_witness.json").write_text(
        json.dumps(witness, sort_keys=True), encoding="utf-8")
    saved = json.loads((tmp_path / "packaging_release_witness.json").read_text(encoding="utf-8"))
    assert saved == witness
