import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import open_exact_csg as csg
from benchmarks.probe_v5_intersect import native_simd_flags
from benchmarks.probe_v5_pipeline import HEADER, HEADERS, probe_v5_pipeline_header
from open_exact_csg.fixture_catalog import box_mesh, weld
from open_exact_csg.native_engine import NativeEngineError

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [f for f in csg.build_fixture_catalog().fixtures if len(f.operands) == 2]
# The C ABI on top of boolean_v5, which has to fill in the profile too.
WRAPPER = r"""
#include "src/v5/oecsg_v5_pipeline.hpp"
#include <cstdlib>
#include <cstring>
using namespace oecsg;

TriMesh load(const oecsg_mesh_view* m) {
	TriMesh out;
	for (uint32_t i = 0; i < m->num_verts; ++i)
		out.verts.push_back({m->verts[3 * i], m->verts[3 * i + 1], m->verts[3 * i + 2]});
	for (uint32_t i = 0; i < m->num_faces; ++i)
		out.faces.push_back({m->faces[3 * i], m->faces[3 * i + 1], m->faces[3 * i + 2]});
	return out;
}
template <class To, class From>
void store(const std::vector<From>& from, To*& to, uint32_t& n) {
	to = static_cast<To*>(std::malloc(from.size() * sizeof(From) + 1));
	if (!from.empty()) std::memcpy(to, from.data(), from.size() * sizeof(From));
	n = uint32_t(from.size());
}

extern "C" {
int32_t oecsg_boolean(const oecsg_mesh_view* a, const oecsg_mesh_view* b, int32_t op,
					  int32_t threads, oecsg_mesh_out* out, oecsg_stats* stats) {
	*out = {};
	try {
		EngineStats s;
		StageProfile p{-1, -1, -1, -1, -1, -1, -1};
		const TriMesh mesh = boolean_v5(load(a), load(b), BoolOp(op), threads, &s, &p);
		for (double ms : {p.intern_ms, p.bvh_ms, p.pairs_ms, p.intersect_ms, p.triangulate_ms,
						  p.classify_ms, p.stitch_ms})
			if (!(ms >= 0)) return OECSG_ERR_INTERNAL;
		if (s.total_tris_a != a->num_faces || s.total_tris_b != b->num_faces) return OECSG_ERR_INTERNAL;
		store(mesh.verts, out->verts, out->num_verts);
		store(mesh.faces, out->faces, out->num_faces);
		*stats = {s.bvh_cand_pairs, s.true_int_pairs, s.active_tris_a, s.active_tris_b, s.ray_queries,
				  s.contacts_split, s.scale_shift};
	} catch (const OecsgStatusError& e) {
		return e.code;
	} catch (...) {
		return OECSG_ERR_INTERNAL;
	}
	return OECSG_OK;
}
void oecsg_mesh_free(oecsg_mesh_out* m) {
	std::free(m->verts);
	std::free(m->faces);
	*m = {};
}
int32_t oecsg_abi_version() { return 1; }
}
"""


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    """Built side by side and not optimized, since the compiler takes longer than all the calls."""
    compiler, home = shutil.which("c++"), tmp_path_factory.mktemp("pipeline")
    variants = {"simd": native_simd_flags(compiler), "portable": ["-U__SSE2__", "-U__AVX2__"]}

    def build(name):
        return subprocess.run(
            [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", *variants[name], "-fPIC",
             "-shared", "-pthread", "-I", ROOT / "native", "-o", home / f"{name}.so", "-x", "c++", "-"],
            input=WRAPPER, capture_output=True, text=True, cwd=home)

    with ThreadPoolExecutor(len(variants)) as pool:
        for done in pool.map(build, variants):
            assert (done.returncode, done.stderr) == (0, "")
    return {name: home / f"{name}.so" for name in variants}


@pytest.fixture(params=["simd", "portable"])
def library(request, libraries):
    return libraries[request.param]


def verify(verts, faces):
    """What the exact verifier says about the mesh, which it must accept."""
    report = csg.verify_mesh(csg.Mesh(np.asarray(verts).tolist(), np.asarray(faces).tolist()))
    assert report.reasons == ()
    return report


def run(a, b, op, library):
    raw = csg.boolean_native(*map(np.array, (*a, *b)), op, library_path=library)
    return verify(raw.vertices, raw.faces), raw


def run_all(a, b, op, libraries):
    """The result, which has to be the same from both libraries for any number of threads."""
    one, *others = [
        csg.boolean_native(*map(np.array, (*a, *b)), op, threads=threads, library_path=path)
        for path in libraries.values() for threads in (1, 2, 5)]
    for other in others:
        assert one.vertices.tobytes() == other.vertices.tobytes()
        assert one.faces.tobytes() == other.faces.tobytes()
        assert one.stats == other.stats
    return one.vertices, one.faces


def cube(low, size=1):
    return box_mesh(low, tuple(x + size for x in low))


def torus(n, m, center):
    """2 n m triangles, with coordinates that are multiples of 2^-20."""
    s, t = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(m) / m, indexing="ij")
    r = 3 + np.cos(t)
    verts = np.stack([r * np.cos(s), r * np.sin(s), np.sin(t)], -1).reshape(-1, 3) + center
    i, j = (x.ravel() for x in np.indices((n, m)))
    a, b = i * m + j, (i + 1) % n * m + j
    c, d = (i + 1) % n * m + (j + 1) % m, i * m + (j + 1) % m
    faces = np.concatenate([np.stack(f, -1) for f in ((a, b, c), (a, c, d))])
    return (np.round(verts * 2**20) / 2**20).tolist(), faces.tolist()


def double_cone(n):
    """With n faces around either tip."""
    turns = 2 * np.pi * np.arange(n) / n
    rim = np.round(np.stack([np.cos(turns), np.sin(turns), 0 * turns], -1) * 256) / 256
    faces = [f for i in range(n) for j in [(i + 1) % n] for f in ((i, j, n), (j, i, n + 1))]
    return [*rim.tolist(), [0, 0, 2], [0, 0, -2]], faces


def test_probe_accepts_the_header():
    result = probe_v5_pipeline_header()
    assert result["compile_errors"] == {}
    assert result["missing_symbols"] == []
    assert result["std_map_count"] == 0
    assert result["ok"] is True
    assert sorted(result["headers"]) == sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / HEADER).parent.glob("*.hpp"))
    assert result["checked"][0] == "portable"


def test_probe_reports_a_bad_header(tmp_path):
    for name in HEADERS:
        with pytest.raises(FileNotFoundError, match=f"missing native header: {name}"):
            probe_v5_pipeline_header(tmp_path)
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    (tmp_path / HEADER).write_text("// std::map\nint f() { int unused; return 0; }\n")
    result = probe_v5_pipeline_header(tmp_path)
    assert result["ok"] is False
    assert result["std_map_count"] == 1
    assert "struct HalfAdj " in result["missing_symbols"]
    assert "unused" in result["compile_errors"]["portable"]


@pytest.mark.parametrize("fixture", PAIRS, ids=lambda f: f.fixture_id)
def test_fixtures_match_the_oracle(fixture, libraries):
    op, truth = fixture.operation, fixture.expected
    exact = csg.evaluate_boolean(*fixture.operands, op)
    report = verify(*run_all(*fixture.operands, op, libraries))
    assert abs(report.volume - exact.volume) <= 1e-12 * exact.volume
    assert report.euler_characteristic == 2 * (truth.components - truth.genus)


GRID = weld(*(cube((x, y, 0)) for x, y in product(range(0, 12, 2), repeat=2)))


def exact_volume(verts, faces):
    return verify(verts, faces).volume


def rounded_volume(verts, faces):
    p, q, r = np.moveaxis(np.asarray(verts)[np.asarray(faces)], 1, 0)
    return (p * np.cross(q, r)).sum() / 6


@pytest.mark.parametrize(("a", "b", "measure"), [
    # Large enough to give all threads work, but the exact verifier would take too long for it.
    (torus(40, 20, (0, 0, 0)), torus(36, 18, (2.1, 0.3, 0.4)), rounded_volume),
    (torus(12, 6, (0, 0, 0)), torus(10, 5, (2.1, 0.3, 0.4)), exact_volume),
    (GRID, box_mesh((1, 1, 0), (10, 10, 3)), exact_volume),  # many faces of one plane, on both sides
], ids=["large", "curved", "coplanar"])
def test_volumes_add_up_for_any_number_of_threads(a, b, measure, libraries):
    volume = {op: measure(*run_all(a, b, op, libraries)) for op in csg.Operation}
    first, second = measure(*a), measure(*b)
    both = volume["intersection"]
    assert both > 0
    for whole, rest in ((first + second, "union"), (first, "difference"),
                        (volume["union"], "symmetric_difference")):
        assert abs(volume[rest] + both - whole) <= 1e-12 * whole


def test_a_patch_takes_one_ray(library):
    report, raw = run(torus(12, 6, (0, 0, 0)), torus(12, 6, (20, 0, 0)), "union", library)
    assert (raw.stats.ray_queries, raw.stats.active_tris_a, len(raw.faces)) == (2, 0, 288)
    assert report.euler_characteristic == 0
    # The bottom of the small cube lies on the big one and needs none.
    raw = run(cube((0, 0, 0), 6), cube((2, 2, 6), 2), "union", library)[1]
    assert raw.stats.ray_queries == 2


@pytest.mark.parametrize(("step", "splits"), [((1, 1, 1), 1), ((1, 1, 0), 2)])
def test_operands_that_touch_themselves_are_split(step, splits, library):
    # The other operand is far from the contact, so only a look at all of the surface finds it.
    pair = weld(cube((0, 0, 0)), cube(step)), cube((9, 9, 9))
    for operands in (pair, pair[::-1]):
        report, raw = run(*operands, "union", library)
        assert (report.volume, report.euler_characteristic) == (3, 6)
        assert raw.stats.contacts_split == splits


def test_points_with_many_faces(library):
    a = double_cone(40)
    whole = csg.verify_mesh(csg.Mesh(*a)).volume
    report, raw = run(a, cube((50, 0, 0)), "difference", library)
    assert (report.volume, len(raw.faces), raw.stats.ray_queries) == (whole, 80, 2)
    report, _ = run(a, box_mesh((0, -3, -3), (3, 3, 3)), "intersection", library)
    assert abs(report.volume - whole / 2) <= 1e-12 * whole
    assert report.euler_characteristic == 2


@pytest.mark.parametrize(("size", "shift"), [
    (2, 0), (1, 1), (2**-2, 4), (1 + 2**-21, 22), (0.1, 20), (100.1, 18), (2**25, 0),
    (2**25 + 1, 0), (2**26, -1), (2**40, -15), (2.0**1000, -975),
])
def test_scale(size, shift, library):
    a, b = cube((0, 0, 0), size), cube((size / 2,) * 3, size)
    raw = csg.boolean_native(*map(np.array, (*a, *b)), "union", library_path=library)
    assert raw.stats.scale_shift == shift
    verts = (raw.vertices / size).tolist()
    report = csg.verify_mesh(csg.Mesh(verts, raw.faces.tolist()))
    assert float(report.volume) == pytest.approx(15 / 8, abs=1e-4)


@pytest.mark.parametrize("threads", [1, 2])
def test_bad_operands_are_rejected(threads, library):
    good = cube((0, 0, 0))
    opened = csg.Mesh(good.vertices, good.faces[1:])
    crossing = weld(cube((5, 5, 5), 4), box_mesh((6, 6, 6), (12, 7, 7)))
    for bad in (opened, crossing):
        for pair in ((good, bad), (bad, good)):
            with pytest.raises(NativeEngineError, match="DEGENERATE"):
                csg.evaluate_boolean_native(*pair, "union", threads=threads, library_path=library)


def test_empty_operands(library):
    a, none = cube((0, 0, 0)), csg.Mesh((), ())
    for op, volumes in (("union", (1, 1)), ("intersection", (0, 0)), ("difference", (1, 0))):
        for pair, volume in zip(((a, none), (none, a)), volumes):
            mesh, _ = csg.evaluate_boolean_native(*pair, op, library_path=library)
            assert csg.verify_mesh(mesh).volume == volume
