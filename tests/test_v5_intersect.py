import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from benchmarks.probe_v5_intersect import HEADER, native_simd_flags, probe_v5_intersect_header

ROOT = Path(__file__).resolve().parents[1]
# Exits with the number of the first check that fails.
PROBE = r"""
#include "src/v5/oecsg_v5_intersect.hpp"
#include <cstdlib>
#include <set>
using namespace oecsg;

int step = 0;
void check(bool ok) {
	if (++step; !ok) std::exit(step);
}

TriMesh operator+(TriMesh a, const TriMesh& b) {
	const uint32_t n = uint32_t(a.verts.size());
	a.verts.insert(a.verts.end(), b.verts.begin(), b.verts.end());
	for (const Face& f : b.faces) a.faces.push_back({f[0] + n, f[1] + n, f[2] + n});
	return a;
}
// Each triangle has corners of its own.
TriMesh box(std::array<double, 3> lo, std::array<double, 3> hi) {
	TriMesh out;
	for (int k = 0; k < 3; ++k)
		for (int side = 0; side < 2; ++side)
			for (int c : {0, 1, 2, 0, 2, 3}) {
				const int turn = side ? c : (4 - c) % 4;  // counter-clockwise from outside
				std::array<double, 3> p = lo;
				if (side) p[k] = hi[k];
				if (turn == 1 || turn == 2) p[(k + 1) % 3] = hi[(k + 1) % 3];
				if (turn >= 2) p[(k + 2) % 3] = hi[(k + 2) % 3];
				const uint32_t v = uint32_t(out.verts.size());
				out.verts.push_back(p);
				if (v % 3 == 2) out.faces.push_back({v - 2, v - 1, v});
			}
	return out;
}
TriMesh torus(double dx, double dy, double dz) {
	constexpr uint32_t n = 60, m = 30;
	TriMesh out;
	for (uint32_t i = 0; i < n; ++i)
		for (uint32_t j = 0; j < m; ++j) {
			const double s = 2 * M_PI * i / n, t = 2 * M_PI * j / m, r = 3 + std::cos(t);
			out.verts.push_back({r * std::cos(s) + dx, r * std::sin(s) + dy, std::sin(t) + dz});
			const uint32_t a = i * m + j, b = (i + 1) % n * m + j;
			const uint32_t c = (i + 1) % n * m + (j + 1) % m, d = i * m + (j + 1) % m;
			out.faces.insert(out.faces.end(), {{a, b, c}, {a, c, d}});
		}
	return out;
}
// A prism over a diamond around (x, 2) whose caps are split along that x.
TriMesh diamond(double x) {
	TriMesh out{{}, {{0, 3, 1}, {1, 3, 2}, {4, 5, 7}, {5, 6, 7}}};
	for (double z : {1, 3})
		out.verts.insert(out.verts.end(), {{x - 1, 2, z}, {x, 1, z}, {x + 1, 2, z}, {x, 3, z}});
	for (uint32_t i = 0; i < 4; ++i) {
		const uint32_t j = (i + 1) % 4;
		out.faces.insert(out.faces.end(), {{i, j, j + 4}, {i, j + 4, i + 4}});
	}
	return out;
}

struct Solid {
	std::vector<Vec3i> verts;
	std::vector<Face> faces;
	BVH5 bvh;

	int load(const TriMesh& raw, int threads = 1, double scale = 1) {
		try {
			weld_and_validate_operand_v5(raw, scale, threads, verts, faces, bvh);
		} catch (const OecsgStatusError& e) {
			return e.code;
		}
		return 0;
	}
	Operand5 view() const { return {verts, faces}; }
};

void check_validation() {
	const TriMesh cube = box({0, 0, 0}, {4, 4, 4});
	Solid s;
	check(s.load(cube) == 0 && s.verts.size() == 8 && s.faces.size() == 12 && !s.bvh.nodes.empty());
	check(s.verts[0] == Vec3i{0, 0, 0});  // vertices stay in the order of first use
	check(s.load({}) == 0 && s.faces.empty());
	check(s.load(cube, 1, 0.01) == OECSG_ERR_DEGENERATE);  // rounded to a point

	TriMesh bad = cube;
	bad.faces.pop_back();
	check(s.load(bad) == OECSG_ERR_DEGENERATE);  // open
	bad = cube;
	for (Face& f : bad.faces) std::swap(f[0], f[1]);
	check(s.load(bad) == OECSG_ERR_DEGENERATE);  // inside out
	bad = cube;
	bad.faces.push_back({0, 0, 1});
	check(s.load(bad) == OECSG_ERR_DEGENERATE);  // with a flat face
	bad = cube;
	bad.verts.push_back({9, 9, 9});
	bad.faces.push_back({0, 1, 36});
	bad.faces.push_back({0, 36, 1});
	check(s.load(bad) == OECSG_ERR_DEGENERATE);  // with a fold
	bad = cube;
	bad.faces[0][0] = 36;
	check(s.load(bad) == OECSG_ERR_RANGE);
	bad = cube;
	bad.verts[5][1] = std::nan("");
	check(s.load(bad) == OECSG_ERR_BAD_ARG);

	for (int threads : {1, 3}) {
		check(s.load(cube + cube, threads) == OECSG_ERR_DEGENERATE);
		check(s.load(cube + box({1, 1, 1}, {6, 2, 2}), threads) == OECSG_ERR_DEGENERATE);  // crossing
		check(s.load(cube + box({4, 1, 1}, {6, 2, 2}), threads) == OECSG_ERR_DEGENERATE);  // face on face
		check(s.load(cube + diamond(4), threads) == OECSG_ERR_DEGENERATE);  // no edge of it crosses x = 4
		check(s.load(torus(0, 0, 0) + torus(3, 0, 0.5), threads, 1e6) == OECSG_ERR_DEGENERATE);
		check(s.load(cube + box({5, 0, 0}, {6, 4, 4}), threads) == 0);
		check(s.load(cube + box({4, 4, 1}, {6, 6, 2}), threads) == 0);  // edge on edge
		check(s.load(cube + diamond(5), threads) == 0);  // edge on face
		check(s.load(torus(0, 0, 0) + torus(9, 0, 0), threads, 1e6) == 0);
	}
}

struct Result {
	IntersectState5 state;
	EngineStats stats{};
	std::vector<BVH5::Pair> pairs;
};
Result intersect(const Solid& a, const Solid& b, int threads) {
	Result r;
	BVH5::traverse_dual_par(a.bvh, b.bvh, threads, r.pairs);
	find_and_intern_intersections_v5(a.view(), b.view(), r.pairs, threads, r.state, r.stats);
	propagate_active_edges_par_v5(a.view(), b.view(), threads, r.state, r.stats);
	return r;
}
bool same(const ActiveCuts5& x, const ActiveCuts5& y) {
	return x.faces == y.faces && std::equal(x.cuts.begin(), x.cuts.end(), y.cuts.begin(), y.cuts.end(),
		[](const TriConstraints& s, const TriConstraints& t) {
			return s.verts == t.verts && s.segs == t.segs && s.coplanar == t.coplanar;
		});
}
std::set<std::pair<uint32_t, uint32_t>> segments(const ActiveCuts5& active) {
	std::set<std::pair<uint32_t, uint32_t>> out;
	for (const TriConstraints& cuts : active.cuts)
		for (const auto& [p, q] : cuts.segs) out.insert(std::minmax(p, q));
	return out;
}

void check_curves() {
	Solid a, b;
	check(a.load(torus(0, 0, 0), 1, 1e6) == 0 && b.load(torus(2.1, 0.3, 0.4), 1, 1e6) == 0);
	const Result r = intersect(a, b, 1), par = intersect(a, b, 4);
	check(r.pairs.size() > 2048);  // enough for several chunks
	check(r.state.points == par.state.points && same(r.state.cuts_a, par.state.cuts_a) &&
		  same(r.state.cuts_b, par.state.cuts_b));
	// Planes are only there for the faces that needed one.
	check(!r.state.planes_a.planes.empty() && r.state.planes_a.planes.size() < a.faces.size() / 2);

	// The filter must not lose any pair.
	std::vector<PairEvent5> events;
	std::set<BVH5::Pair> hit;
	for (const auto& [ta, tb] : r.pairs) process_single_pair(a.view(), b.view(), r.state, ta, tb, events);
	for (const PairEvent5& e : events) hit.insert({e.ta, e.tb});
	check(hit.size() > 100 && int64_t(hit.size()) == r.stats.true_int_pairs);

	// Both surfaces have the same cuts, which are closed curves.
	const auto segs = segments(r.state.cuts_a);
	check(segs == segments(r.state.cuts_b));
	const auto& points = r.state.points;
	std::vector<int> degree(points.size());
	for (const auto& [p, q] : segs) ++degree[p], ++degree[q];
	bool closed = true, unique = true;
	for (size_t p = 0; p < points.size(); ++p) {
		closed &= degree[p] % 2 == 0;
		for (size_t q = 0; degree[p] && q < p; ++q) unique &= !degree[q] || points[p] != points[q];
	}
	check(closed);
	check(unique);
}

void check_common_planes() {
	Solid a, b;
	check(a.load(box({0, 0, 0}, {4, 4, 4})) == 0 && b.load(box({0, 0, 0}, {2, 2, 6})) == 0);
	const Result r = intersect(a, b, 1);
	check(a.verts[0] == b.verts[0] && r.state.pid_a[0] == r.state.pid_b[0] && r.state.reg_b[0]);
	std::vector<PairEvent5> events;
	for (const auto& [ta, tb] : r.pairs) process_single_pair(a.view(), b.view(), r.state, ta, tb, events);
	int kinds[4] = {};
	bool agree = true;
	for (const PairEvent5& e : events) ++kinds[e.kind], agree &= e.kind != 3 || e.same_orient;
	check(kinds[0] && kinds[1] && kinds[2] && kinds[3] && agree);
	int marked = 0;
	for (const TriConstraints& cuts : r.state.cuts_a.cuts) marked += cuts.coplanar;
	check(marked > 0 && marked < 12);
	check(segments(r.state.cuts_a).size() > 0);
}

void check_propagation() {
	Solid a, b;
	check(a.load(box({0, 0, 0}, {4, 4, 4})) == 0 && b.load(box({8, 8, 8}, {9, 9, 9})) == 0);
	Result r = intersect(a, b, 1);
	check(r.pairs.empty() && r.state.planes_a.planes.empty() && r.state.cuts_a.faces.empty());
	// Cut one face in the middle of an edge. Of the others, just the neighbour there gets the point.
	const uint32_t from = a.faces[5][0], to = a.faces[5][1], x = uint32_t(r.state.points.size());
	const Vec3i p = a.verts[from], q = a.verts[to];
	r.state.points.push_back(ExactPoint::from_hom(p.x + q.x, p.y + q.y, p.z + q.z, 2));
	r.state.cuts_a.at(5).verts.push_back(x);
	propagate_active_edges_par_v5(a.view(), b.view(), 2, r.state, r.stats);
	const ActiveCuts5& cuts = r.state.cuts_a;
	check(cuts.faces.size() == 2 && r.stats.active_tris_a == 2 && r.stats.active_tris_b == 0);
	const Face& other = a.faces[cuts.faces[1]];
	check(std::count(other.begin(), other.end(), from) && std::count(other.begin(), other.end(), to));
	check(cuts.cuts[1].verts == std::vector<uint32_t>{x} && r.state.planes_a.planes.size() == 2);
}

int main() {
	check_validation();
	check_curves();
	check_common_planes();
	check_propagation();
}
"""


def test_probe_accepts_the_header():
    result = probe_v5_intersect_header()
    assert result["compile_errors"] == {}
    assert result["missing_symbols"] == []
    assert result["std_map_count"] == 0
    assert result["ok"] is True
    avx2 = bool(native_simd_flags(shutil.which("c++")))
    assert result["checked"] == (["portable", "avx2"] if avx2 else ["portable"])


def test_probe_reports_a_bad_header(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing native header"):
        probe_v5_intersect_header(tmp_path)
    header = tmp_path / HEADER
    header.parent.mkdir(parents=True)
    header.write_text("// std::map\nint f() { int unused; return 0; }\n")
    result = probe_v5_intersect_header(tmp_path)
    assert result["ok"] is False
    assert result["std_map_count"] == 1
    assert "struct LazyPlanes5 " in result["missing_symbols"]
    assert "unused" in result["compile_errors"]["portable"]


@pytest.mark.parametrize("variant", ["simd", "portable"])
def test_header_validates_and_intersects(tmp_path, variant):
    compiler = shutil.which("c++")
    flags = native_simd_flags(compiler) if variant == "simd" else ["-U__SSE2__", "-U__AVX2__"]
    done = subprocess.run(
        [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", *flags, "-pthread",
         "-I", ROOT / "native", "-o", tmp_path / "probe", "-x", "c++", "-"],
        input=PROBE, capture_output=True, text=True, cwd=tmp_path)
    assert (done.returncode, done.stderr) == (0, "")
    assert subprocess.run([tmp_path / "probe"], cwd=tmp_path).returncode == 0
