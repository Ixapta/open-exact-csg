import json
import subprocess
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

import open_exact_csg as csg
from open_exact_csg.fixture_catalog import box_mesh, tetrahedron, weld

NATIVE = Path(__file__).resolve().parents[1] / "native"
PAIRS = [f for f in csg.build_fixture_catalog().fixtures if len(f.operands) == 2]
BOX = box_mesh((0, 0, 0), (2, 2, 2))
CUBE, CUBE_FACES = map(np.array, BOX)


@pytest.fixture(scope="module")
def library():
    return csg.build_native_library(opt_level=1)


def witness(tmp_path, **facts):
    (tmp_path / "witness.json").write_text(json.dumps(facts, sort_keys=True))


def volume(verts, faces):
    return float(np.linalg.det(verts[faces]).sum() / 6)


def bumpy_sphere(center, waves):
    """320 separate triangles of a displaced icosphere."""
    g = (1 + 5**0.5) / 2
    p = np.array([np.roll((0, a, b * g), k) for k in range(3) for a in (-1, 1) for b in (-1, 1)])
    t = np.array([p[[i, j, k]] for i, j, k in permutations(range(12), 3)
                  if i < min(j, k) and np.linalg.det(p[[i, j, k]]) > 0
                  and np.linalg.norm(p[[i, j, k]].sum(0)) > 4])
    for _ in range(2):
        m = t + np.roll(t, -1, axis=1)
        t = np.concatenate([m] + [np.stack([2 * t[:, i], m[:, i], m[:, i - 1]], 1) for i in range(3)])
    p = t.reshape(-1, 3)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p *= 1 + 0.1 * np.sin(waves * p[:, :1]) * np.cos(waves * p[:, 1:2])
    return np.round((p + center) * 2**20) / 2**20, np.arange(len(p)).reshape(-1, 3)


@pytest.mark.parametrize("fixture", PAIRS, ids=lambda f: f.fixture_id)
def test_fixtures_match_the_oracle(fixture, library, tmp_path):
    assert len(PAIRS) == 44  # 11 pairs, 4 operations
    op, truth = fixture.operation, fixture.expected
    exact = csg.evaluate_boolean(*fixture.operands, op)
    mesh, stats = csg.evaluate_boolean_native(*fixture.operands, op, library_path=library)
    report = csg.verify_mesh(mesh)
    assert not report.reasons
    assert abs(report.volume - exact.volume) <= 1e-12 * exact.volume
    assert report.euler_characteristic == 2 * (truth.components - truth.genus)
    witness(tmp_path, volume=float(report.volume), pairs=stats.true_int_pairs)


def test_threads_do_not_change_the_result(library, tmp_path):
    a, b = bumpy_sphere((0, 0, 0), 5), bumpy_sphere((0.4, 0.3, 0.2), 7)
    volumes, digests = {}, {}
    for op in csg.Operation:
        one, two = (csg.boolean_native(*a, *b, op, threads=n, library_path=library) for n in (1, 2))
        digests[op], other = ([sha256(x.tobytes()).hexdigest() for x in (r.vertices, r.faces)]
                              for r in (one, two))
        assert digests[op] == other
        assert not csg.verify_mesh(csg.Mesh(one.vertices.tolist(), one.faces.tolist())).reasons
        volumes[op] = volume(one.vertices, one.faces)
    total = volume(*a) + volume(*b)
    assert abs(volumes["union"] + volumes["intersection"] - total) <= 1e-12 * total
    witness(tmp_path, triangles=len(a[1]), **digests)


def test_cmake_builds_out_of_tree(tmp_path):
    def tree():
        return [(p, p.stat().st_mtime_ns) for p in NATIVE.rglob("*")]

    before = tree()
    library = tmp_path / "libopen_exact_csg.so"
    log = "".join(subprocess.run(step, stdout=-1, stderr=-2, text=True, check=True).stdout for step in (
        ["cmake", "-S", NATIVE, "-B", tmp_path, "-DCMAKE_BUILD_TYPE=Debug"],
        ["cmake", "--build", tmp_path, "--verbose"], ["ldd", library]))
    assert "-Wall -Wextra" in log
    for word in ("warning", "libgmp", "libmpfr", "libcgal"):
        assert word not in log.lower()
    assert before == tree()
    result = csg.boolean_native(CUBE, CUBE_FACES, CUBE + 1, CUBE_FACES, "union", library_path=library)
    assert volume(result.vertices, result.faces) == 15
    witness(tmp_path, faces=len(result.faces))


@pytest.mark.parametrize(("index", "value", "error"), [
    (0, CUBE * np.nan, ValueError),
    (2, CUBE + np.inf, ValueError),
    (1, CUBE_FACES.reshape(-1, 6), ValueError),
    (1, CUBE_FACES + 1, ValueError),
    (3, CUBE_FACES - 1, ValueError),
    (3, CUBE_FACES * 1.0, TypeError),
    (4, "xor-ish", ValueError),
    (5, 0, ValueError),
    (5, 17, ValueError),
    (5, 1.0, TypeError),
    (5, 1, OSError),  # all valid, so it tries to load the missing library
])
def test_bad_arguments_never_reach_native_code(index, value, error, tmp_path):
    args = [CUBE, CUBE_FACES, CUBE, CUBE_FACES, "union", 1]
    args[index] = value
    *arrays, op, threads = args
    a, b, c, d = (x.tolist() for x in arrays)
    more = {"threads": threads, "library_path": tmp_path / "missing.so"}
    with pytest.raises(error):
        csg.boolean_native(*arrays, op, **more)
    with pytest.raises(error):
        csg.evaluate_boolean_native(csg.Mesh(a, b), csg.Mesh(c, d), op, **more)


@pytest.mark.parametrize(("mesh", "far"), [
    (csg.Mesh(BOX.vertices, BOX.faces[1:]), 9),
    (weld(BOX, BOX), 9),
    (weld(tetrahedron(10, 10, 10), box_mesh((3.4,) * 3, (5,) * 3)), 2**25),  # cross once rounded
])
def test_operands_must_bound_a_solid(mesh, far, library):
    other = box_mesh((far,) * 3, (far + 1,) * 3)
    for pair in ((mesh, other), (other, mesh)):
        with pytest.raises(csg.native_engine.NativeEngineError, match="DEGENERATE"):
            csg.evaluate_boolean_native(*pair, "union", library_path=library)
