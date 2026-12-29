import ctypes
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

import open_exact_csg as csg
from benchmarks.probe_v5_intersect import native_simd_flags
from open_exact_csg.fixture_catalog import box_mesh
from open_exact_csg.native_engine import (
    _REQUIRED_NATIVE_HEADERS, _V5_PARTS, _resolve_native_root)

NATIVE = Path(__file__).resolve().parents[1] / "native"
EXACT = NATIVE / "src/v5/oecsg_v5_exact.hpp"
DEFINITIONS = {
    "Int256": r"using Int256 = SignedInt<4>;",
    "Int512": r"using Int512 = SignedInt<8>;",
    "OrigPlane": r"struct OrigPlane \{",
    **{name: rf"constexpr \w+ {name}\(" for name in (
        "u64_gcd", "make_exact_point_fast", "intersect_edge_plane_v3", "orient2d_hom",
        "orient2d_orig_hom", "exact_centroid_linear_sign")},
}
# The compiler evaluates these, so a wrong result fails the syntax check too.
PROBE = """
#include "src/v5/oecsg_v5_exact.hpp"
using namespace oecsg;
constexpr i128 big = i128(1) << 100;
static_assert(u64_gcd(3ull << 62, 1ull << 63) == 1ull << 62 && u64_gcd(0, 7) == 7);
static_assert(u128_gcd(u128(big) * 9, u128(big) * 6) == u128(big) * 3);
static_assert(mul_256_256_to_512(mul_i128_to_256(-big, big), mul_i128_to_256(big, 3)) ==
              -(Int512::from_i128(big) * Int512::from_i128(big) *
                mul_256_i128_to_512(Int256::from_i64(3), big)));
constexpr Vec3i a{0, 0, 0}, b{1 << 26, 0, 0}, c{0, 1 << 26, 0}, p{1, 2, 3}, q{4, 6, -4};
constexpr OrigPlane f = OrigPlane::from_tri(a, b, c);
static_assert(f.side_orig(p) == 1 && f.side_orig(q) == -1 && f.side_orig(b) == 0);
constexpr ExactPoint x = intersect_edge_plane_v3(p, q, f, a);
static_assert(x == ExactPoint::from_hom(-16, -26, 0, -7) && x == intersect_edge_plane(p, q, f, a));
static_assert(x == make_exact_point_fast(16 * big, 26 * big, 0, 7 * big));
// Three points on a line, then one of them off it by less than a double can tell.
constexpr ExactPoint o = ExactPoint::from_int(a), d = ExactPoint::from_int({1, 1, 0});
constexpr ExactPoint on = ExactPoint::from_hom(big, big, 0, 3);
constexpr ExactPoint off = ExactPoint::from_hom(big, big + 1, 0, 3);
static_assert(orient2d_hom(o, d, on, 0, 1) == 0 && orient2d_hom(o, d, off, 0, 1) == 1);
static_assert(orient2d_orig_hom(a, {1, 1, 0}, off, 1, 0) == -1 && compare_2d(on, off, 0, 1) == -1);
static_assert(exact_centroid_linear_sign({1, -1, 0}, 0, o, on, on) == 0);
static_assert(exact_centroid_linear_sign({1, -1, 0}, 0, o, on, off) == -1);
"""


def test_exact_header_is_complete_and_sound(tmp_path):
    text = EXACT.read_text()
    assert [name for name, form in DEFINITIONS.items() if not re.search(form, text)] == []
    assert [p.name for p in EXACT.parent.iterdir() if "std::map" in p.read_text()] == []
    assert not re.search(r"\b(gmp|mpfr|cgal)", text, re.IGNORECASE)
    done = subprocess.run(
        [shutil.which("c++"), "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
         "-I", NATIVE, "-x", "c++", "-"],
        input=PROBE, capture_output=True, text=True, cwd=tmp_path)
    assert (done.returncode, done.stderr) == (0, "")


PARTS = {
    "oecsg_v5_tables.hpp": [
        "struct FlatU64Set ", "struct FlatEdgeTable ", "struct FlatU64U32Map ",
        "struct FlatPointTable ", "struct FlatVec3iTable ", "struct MaybePt ",
        "int clip_orig_seg_to_tri_2d_v4("],
    "oecsg_v5_bvh.hpp": [
        "#include <immintrin.h>", "struct alignas(16) AABBf ", "_mm_cmple_ps(", "struct BVH5 ",
        "void traverse_dual_par(", "SolidSide classify_centroid_in_solid_v5("],
}
# Exits with the number of the first check that fails.
ENGINE_PROBE = """
#include "src/v5/oecsg_v5_bvh.hpp"
using namespace oecsg;
constexpr std::array<Vec3i, 3> tri{{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}}};
// The ends of the clipped segment: a digit for its original vertex, or 9 for a new point.
constexpr int clip(Vec3i p, Vec3i q) {
	std::array<MaybePt, 2> out{};
	const int n = clip_orig_seg_to_tri_2d_v4(p, q, 3, 4, tri, {0, 1, 2}, 0, 1, out);
	int ids = 0;
	for (int i = 0; i < n; ++i) ids = 10 * ids + (out[i].orig_pid == kNone ? 9 : out[i].orig_pid);
	return n * 100 + ids;
}
static_assert(clip({1, 1, 0}, {2, 1, 0}) == 234 && clip({1, 1, 0}, {9, 1, 0}) == 239);
static_assert(clip({-1, 8, 0}, {1, 0, 0}) == 224 && clip({-2, -2, 0}, {1, 1, 0}) == 204);
static_assert(clip({-1, 1, 0}, {1, -1, 0}) == 100 && clip({5, 0, 0}, {5, 9, 0}) == 0);
static_assert(clip({4, 1, 0}, {1, 4, 0}) == 0 && clip({9, 0, 0}, {-9, 0, 0}) == 210);
int main() {
	FlatU64Set set;
	FlatU64U32Map map;
	FlatEdgeTable edges;
	FlatVec3iTable corners;
	FlatPointTable known;
	std::vector<Vec3i> verts;
	std::vector<ExactPoint> points;
	for (uint32_t i = 0; i < 2000; ++i) {
		const uint32_t k = i % 1000;
		if (set.insert(uint64_t(k) << 40) != (i < 1000)) return 1;
		if (map.insert(k, i) != k || map.find(k + 1000) != kNone) return 2;
		if (edges.add(k + i / 1000, k + 1 - i / 1000, i).count != 1 + i / 1000) return 3;
		if (corners.intern(verts, {k, -int64_t(k), 7}) != k) return 4;
		if (known.intern(points, ExactPoint::from_hom(k, 1, 0, 3)) != k) return 5;
	}
	points.push_back(points[5]);
	if (known.register_existing(points, 1000) != 5) return 6;
	// A cube of side 6 around the origin, and boxes that rounding must not shrink.
	verts.clear();
	for (int i = 0; i < 8; ++i) verts.push_back({i & 1 ? 3 : -3, i & 2 ? 3 : -3, i & 4 ? 3 : -3});
	const std::vector<Face> cube{{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
								 {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
	BVH5 bvh;
	bvh.build(verts, cube, 2);
	const Vec3i up{0, 0, 1};
	auto side = [&](int64_t x, int64_t y, int64_t z) {
		return classify_centroid_in_solid_v5(ExactPoint::from_int({x - 1, y, z}),
			ExactPoint::from_int({x + 1, y - 1, z}), ExactPoint::from_int({x, y + 1, z}), up, verts,
			cube, bvh);
	};
	// Axis rays from the origin meet a diagonal of each face.
	if (side(0, 0, 0) != SolidSide::IN || side(4, 0, 0) != SolidSide::OUT) return 7;
	if (side(1, 0, 3) != SolidSide::ON_SAME || side(1, 0, -3) != SolidSide::ON_OPPOSITE) return 8;
	if (lo_f((1 << 25) + 1) != 0x1p25f || hi_f((1 << 25) + 1) != 0x1p25f + 4) return 9;
	std::vector<Vec3i> strip;
	std::vector<Face> faces;
	for (uint32_t i = 0; i < 9000; ++i) {
		strip.push_back({i, i % 2, i % 3});
		if (i > 1) faces.push_back({i - 2, i - 1, i});
	}
	std::vector<BVH5::Pair> one, four;
	for (int threads : {1, 4}) {
		bvh.build(strip, faces, threads);
		BVH5::traverse_dual_par(bvh, bvh, threads, threads == 1 ? one : four);
	}
	// Each face meets itself and two on either side, except at the ends.
	return one != four || one.size() != 5 * faces.size() - 6 ? 10 : 0;
}
"""


def test_tables_and_bvh_are_complete_and_sound(compiled):
    texts = {name: (EXACT.parent / name).read_text() for name in PARTS}
    assert [part for name, parts in PARTS.items() for part in parts if part not in texts[name]] == []
    assert [name for name, text in texts.items() if "std::map" in text] == []
    for name in ("simd", "scalar"):
        assert compiled[name][1:] == (0, "")
        assert subprocess.run([compiled[name][0]]).returncode == 0


STITCH_PARTS = [
    "struct SloanScratch ", "void triangulate_active_triangle_v3(", "struct KeptTri ",
    "int dihedral_cross_sign(", "TriMesh stitch_and_split_contacts(", "struct CompactKept ",
    "TriMesh stitch_and_split_contacts_v5(", "FlatEdgeTable edges;", "v_deg(points.size())",
    "v_seed(points.size())"]
# Exits with the number of the first check that fails.
STITCH_PROBE = """
#include "src/v5/oecsg_v5_tri_stitch.hpp"
using namespace oecsg;
constexpr ExactPoint low = ExactPoint::from_int({0, 0, 0}), top = ExactPoint::from_hom(0, 0, 1, 3);
constexpr int64_t far = 1ll << 55;  // doubles cannot tell this from far + 1
static_assert(dihedral_cross_sign({1, 0, 0}, {0, 1, 0}, low, top) == 1);
static_assert(dihedral_cross_sign({far, far, 0}, {far, far + 1, 0}, low, top) == 1);
static_assert(dihedral_cross_sign({far, far, 0}, {far, far + 1, 0}, top, low) == -1);

// Stitches unit cubes, given by their least corners. Returns how many vertices were added to split
// contacts, or -1 if the result is not a closed manifold with the given Euler characteristic and
// the volume of the cubes.
int stitch(const std::vector<Vec3i>& cubes, int euler) {
	std::vector<Vec3i> corners, normals;
	std::vector<ExactPoint> points;
	std::vector<CompactKept> kept;
	FlatVec3iTable known;
	for (const Vec3i& c : cubes)
		for (int side = 0; side < 6; ++side) {
			const int k = side / 2, out = side % 2;
			int64_t n[3] = {}, a[3] = {c.x, c.y, c.z};
			n[k] = out ? 1 : -1;
			const Vec3i normal{n[0], n[1], n[2]}, beside{c.x + n[0], c.y + n[1], c.z + n[2]};
			if (std::count(cubes.begin(), cubes.end(), beside)) continue;
			a[k] += out;
			uint32_t v[4];
			for (int i = 0; i < 4; ++i) {
				int64_t p[3] = {a[0], a[1], a[2]};
				p[(k + 1) % 3] += i == 1 || i == 2, p[(k + 2) % 3] += i > 1;
				v[out ? i : 3 - i] = known.intern(corners, {p[0], p[1], p[2]});
			}
			// The second half pretends to come from a reversed triangle.
			const uint32_t source = uint32_t(normals.size());
			kept.push_back({{v[0], v[1], v[2]}, source});
			kept.push_back({{v[0], v[2], v[3]}, (source + 1) | CompactKept::kReversed});
			normals.insert(normals.end(), {normal, sub3i({0, 0, 0}, normal)});
		}
	for (const Vec3i& p : corners) points.push_back(ExactPoint::from_int(p));
	EngineStats stats;
	const TriMesh mesh = stitch_and_split_contacts_v5(
		kept, points, std::vector<uint8_t>(points.size(), 1),
		[&](uint32_t source) { return normals[source]; }, 0.5, stats);
	FlatU64Set edges;
	double volume = 0;
	for (const Face& f : mesh.faces) {
		const auto &a = mesh.verts[f[0]], &b = mesh.verts[f[1]], &c = mesh.verts[f[2]];
		for (int i = 0; i < 3; ++i) {
			const int j = (i + 1) % 3, k = (i + 2) % 3;
			if (!edges.insert(dedge_key(f[i], f[j]))) return -1;
			volume += a[i] * (b[j] * c[k] - b[k] * c[j]) / 6;
		}
	}
	for (const Face& f : mesh.faces)
		for (int i = 0; i < 3; ++i)
			if (!edges.contains(dedge_key(f[(i + 1) % 3], f[i]))) return -1;
	if (std::abs(8 * volume - double(cubes.size())) > 1e-9) return -1;
	const int sum = int(mesh.verts.size()) - int(mesh.faces.size()) / 2;
	return sum == euler ? int(stats.contacts_split) : -1;
}

int main() {
	// A lattice on a slanted triangle, with a segment through a vertex and one across edges.
	std::vector<ExactPoint> points;
	FlatPointTable known;
	auto at = [&](int x, int y) { return known.intern(points, ExactPoint::from_hom(x, y, x, 2)); };
	const Face tri{at(0, 0), at(12, 0), at(0, 12)};
	const OrigPlane plane = OrigPlane::from_tri({0, 0, 0}, {6, 0, 6}, {0, 6, 0});
	TriConstraints cuts;
	for (int x = 0; x <= 12; x += 3)
		for (int y = 0; x + y <= 12; y += 3) cuts.verts.push_back(at(x, y));
	cuts.segs = {{at(0, 0), at(6, 6)}, {at(3, 0), at(9, 3)}, {at(3, 3), at(0, 0)}};
	SloanScratch scratch;
	std::vector<Face> faces;
	std::vector<uint64_t> barriers;
	triangulate_active_triangle_v3(tri, plane, points, cuts, scratch, faces, barriers);
	FlatEdgeTable edges;
	for (const Face& f : faces) {
		if (orient2d_hom(points[f[0]], points[f[1]], points[f[2]], plane.proj_u, plane.proj_v) != 1)
			return 1;
		for (int i = 0; i < 3; ++i) edges.add(f[i], f[(i + 1) % 3], 0);
	}
	std::vector<uint64_t> expected{uedge_key(at(0, 0), at(3, 3)), uedge_key(at(3, 3), at(6, 6)),
								   uedge_key(at(3, 0), at(9, 3))};
	std::sort(expected.begin(), expected.end());
	std::sort(barriers.begin(), barriers.end());
	if (faces.size() != 16 || barriers != expected) return 2;  // 16 by Euler's formula
	for (uint64_t key : barriers)
		if (!edges.lookup(key)) return 3;
	cuts.segs.push_back({at(6, 0), at(3, 3)});  // crosses the second one, but not in a vertex
	try {
		triangulate_active_triangle_v3(tri, plane, points, cuts, scratch, faces, barriers);
		return 4;
	} catch (const std::invalid_argument&) {
	}
	if (stitch({{0, 0, 0}, {1, 0, 0}}, 2) != 0) return 5;
	if (stitch({{0, 0, 0}, {1, 1, 0}}, 4) != 2) return 6;  // they touch along an edge
	if (stitch({{0, 0, 0}, {1, 1, 1}}, 4) != 1) return 7;  // they touch in a vertex
	// Pinched pillars: they touch along an edge, and are joined at both of its ends.
	std::vector<Vec3i> pillars{{1, 0, 1}, {0, 1, 1}};
	for (int i = 0; i < 8; ++i) pillars.push_back({i & 1, i >> 1 & 1, i & 4 ? 2 : 0});
	return stitch(pillars, 0) != 2 ? 8 : 0;
}
"""


def compile_all(home):
    """Compiles what the tests here need, side by side: one by one takes half a minute.

    Returns the path, exit code and errors of each. The libraries are built by other processes, so
    that their warnings can be told apart."""
    strict = [shutil.which("c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", NATIVE, "-pthread"]
    # Without the macros, the portable code is compiled in place of SSE2.
    probes = {"simd": (ENGINE_PROBE, []), "scalar": (ENGINE_PROBE, ["-U__SSE2__", "-U__AVX2__"]),
              "stitch": (STITCH_PROBE, [])}
    jobs = {name: ([*strict, *flags, "-o", home / name, "-x", "c++", "-"], text, {})
            for name, (text, flags) in probes.items()}
    # CMake gets a folder of its own, so that the library is not built already.
    for name, args, env in (("default", "", {}),
                            ("cmake", "csg.BuildSystem.CMAKE", {"TMPDIR": str(home)})):
        code = f"import {csg.__name__} as csg; print(csg.build_native_library({args}), end='')"
        jobs[name] = ([sys.executable, "-B", "-c", code], "",
                      {"PYTHONPATH": str(NATIVE.parent / "src"), **env})

    def run(name):
        argv, text, env = jobs[name]
        done = subprocess.run(argv, input=text, capture_output=True, text=True, cwd=home,
                              env={**os.environ, **env})
        return Path(done.stdout or home / name), done.returncode, done.stderr

    with ThreadPoolExecutor(len(jobs)) as pool:
        return dict(zip(jobs, pool.map(run, jobs)))


# Started on import, so that it overlaps the builds of the test files that run before this one.
HOME = tempfile.TemporaryDirectory()
COMPILING = ThreadPoolExecutor(1).submit(compile_all, Path(HOME.name).resolve())


@pytest.fixture(scope="module")
def compiled():
    """Waits for all of them, so that no compiler runs while a test measures time."""
    return COMPILING.result()


def test_triangulation_and_stitching_are_complete_and_sound(compiled):
    text = (EXACT.parent / "oecsg_v5_tri_stitch.hpp").read_text()
    assert [part for part in STITCH_PARTS if part not in text] == []
    assert "std::map" not in text
    assert compiled["stitch"][1:] == (0, "")
    assert subprocess.run([compiled["stitch"][0]]).returncode == 0


def _place(source, target):
    """Copy the bytes alone: the mode of a read-only checkout would block later writes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def test_build_requires_and_hashes_the_headers(tmp_path):
    root = tmp_path / "native"
    for rel in _REQUIRED_NATIVE_HEADERS:
        with pytest.raises(FileNotFoundError, match=f"missing native header: {re.escape(rel)}"):
            csg.build_native_library(native_root=root)
        _place(NATIVE / rel, root / rel)
    for source in NATIVE.rglob("*.*"):
        _place(source, root / source.relative_to(NATIVE))
    library = csg.build_native_library(opt_level=1)
    assert library.is_file()
    assert library == csg.build_native_library(opt_level=1, native_root=root)
    # From here on only the paths of the libraries matter, so an empty engine saves compile time.
    (root / "src/oecsg_engine.cpp").write_text("")
    flat = csg.build_native_library(opt_level=1, native_root=root)
    moved = root / "src/v5/nested" / EXACT.name  # the same name and bytes on another path
    moved.parent.mkdir()
    (root / "src/v5" / EXACT.name).rename(moved)
    _place(EXACT, root / "src/v5" / EXACT.name)
    nested = csg.build_native_library(opt_level=1, native_root=root)
    moved.rename(root / "src" / EXACT.name)
    beside = csg.build_native_library(opt_level=1, native_root=root)
    assert len({library, flat, nested, beside}) == 4
    facts = {"opt_level": 1, "headers": {rel: sha256((NATIVE / rel).read_bytes()).hexdigest()
                                         for rel in _REQUIRED_NATIVE_HEADERS}}
    witness = tmp_path / "witness.json"
    witness.write_text(json.dumps(facts, sort_keys=True))
    assert list(json.loads(witness.read_text())) == ["headers", "opt_level"]


def test_audit_tells_the_engine_from_a_rewrite(tmp_path):
    assert csg.native_engine.audit_v5_sources() == ()
    module, root = tmp_path / "src/package/native_engine.py", tmp_path / "native"
    assert _resolve_native_root(module) == module.parent / "_native"
    for source in NATIVE.rglob("*.*"):
        _place(source, root / source.relative_to(NATIVE))
    assert _resolve_native_root(module) == root
    assert csg.native_engine.audit_v5_sources(root) == ()
    # A mention in a comment does not count.
    (root / "src/oecsg_engine.cpp").write_text("std::map<int, int> ids;  // not oecsg::boolean_v5(")
    assert csg.native_engine.audit_v5_sources(root) == (
        "src/oecsg_engine.cpp uses std::map", "the sources have no call of oecsg::boolean_v5")
    for header in (root / "src/v5").iterdir():
        header.write_text("")
    assert len(csg.native_engine.audit_v5_sources(root)) == 1 + len(_V5_PARTS)


def organic_solid(center, waves):
    """A displaced icosphere of 5120 triangles, with coordinates that are multiples of 2^-20."""
    g = (1 + 5**0.5) / 2
    p = np.array([np.roll((0, a, b * g), k) for k in range(3) for a in (-1, 1) for b in (-1, 1)])
    t = np.array([p[[i, j, k]] for i, j, k in permutations(range(12), 3)
                  if i < min(j, k) and np.linalg.det(p[[i, j, k]]) > 0
                  and np.linalg.norm(p[[i, j, k]].sum(0)) > 4])
    for _ in range(4):
        m = t + np.roll(t, -1, axis=1)
        t = np.concatenate([m] + [np.stack([2 * t[:, i], m[:, i], m[:, i - 1]], 1) for i in range(3)])
    p = t.reshape(-1, 3) / np.linalg.norm(t.reshape(-1, 3), axis=1, keepdims=True)
    p *= 1 + 0.1 * np.sin(waves * p[:, :1]) * np.cos(waves * p[:, 1:2])
    verts, faces = np.unique(np.round((p + center) * 2**20) / 2**20, axis=0, return_inverse=True)
    return verts, faces.reshape(-1, 3)


def exact_volume(verts, faces):
    """Of a closed manifold, which it has to be."""
    edges = np.concatenate([faces, np.roll(faces, -1, axis=1)]).reshape(2, -1).T
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert np.array_equal(np.unique(edges, axis=0), np.unique(edges[:, ::-1], axis=0))
    exact = np.array([Fraction(x) for x in verts.ravel().tolist()]).reshape(-1, 3)
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (exact[faces[:, i]].T for i in range(3))
    return (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)).sum() / 6


def test_parity_and_work_budget(tmp_path, monkeypatch, compiled):
    default = csg.build_native_library()
    assert compiled["default"] == (default, 0, "")
    assert default == csg.build_native_library(csg.BuildSystem.DIRECT_CXX, opt_level=3)
    box = box_mesh((0, 0, 0), (2, 2, 2))
    mesh, _ = csg.evaluate_boolean_native(box, box_mesh((1, 1, 1), (3, 3, 3)), "union")
    assert csg.verify_mesh(mesh).volume == 15
    monkeypatch.setattr(tempfile, "tempdir", str(compiled["cmake"][0].parents[1]))
    cmake = csg.build_native_library(csg.BuildSystem.CMAKE)
    assert compiled["cmake"] == (cmake, 0, "")  # a Release build with all warnings
    avx2 = len(native_simd_flags(shutil.which("c++")))
    for path in (default, cmake):
        library = ctypes.CDLL(path)
        assert (library.oecsg_has_avx2(), library.oecsg_abi_version()) == (avx2, 1)

    a, b = organic_solid((0, 0, 0), 5), organic_solid((0.4, 0.3, 0.2), 7)
    assert len(a[1]) == len(b[1]) == 5120
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    csg.boolean_native(*a, *b, "union", threads=4, library_path=default)
    elapsed = time.perf_counter() - start
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - memory  # in KiB
    assert elapsed <= 1.5
    assert grown <= 128 * 1024

    volume, digests = {}, {}
    for op in ("union", "intersection", "difference"):
        runs = [csg.boolean_native(*a, *b, op, threads=n, library_path=path)
                for n, path in ((1, default), (4, default), (4, cmake))]
        digests[op], *others = [[sha256(x.tobytes()).hexdigest() for x in (r.vertices, r.faces)]
                                for r in runs]
        assert others == [digests[op]] * 2
        assert min(runs[0].stats.active_tris_a, runs[0].stats.active_tris_b) > 100
        volume[op] = exact_volume(runs[0].vertices, runs[0].faces)
    first, second, both = exact_volume(*a), exact_volume(*b), volume["intersection"]
    assert 0 < both < min(first, second)
    assert abs(volume["union"] + both - (first + second)) <= Fraction(1e-12) * (first + second)
    assert abs(volume["difference"] + both - first) <= Fraction(1e-12) * first

    witness = tmp_path / "witness.json"
    facts = {"audit": csg.native_engine.audit_v5_sources(), "avx2": avx2, "sha256": digests,
             "triangles": len(a[1]) + len(b[1])}
    witness.write_text(json.dumps(facts, sort_keys=True))
    assert json.loads(witness.read_text())["triangles"] == 10240
