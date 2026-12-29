// Validation of the operands and their intersection in the v5 engine. Every decision is exact:
// doubles only sort out what is certain. The number of threads never shows in the result.
#pragma once

#if defined(__SSE2__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../../include/open_exact_csg_abi.h"
#include "oecsg_v5_tri_stitch.hpp"

namespace oecsg {

// Thrown for bad operands. The C ABI returns the code, an oecsg_status.
struct OecsgStatusError {
	int32_t code;
};
[[noreturn]] inline void reject(int32_t code = OECSG_ERR_DEGENERATE) { throw OecsgStatusError{code}; }

// ---- Pairs of triangles ----

using Corners = std::array<Vec3i, 3>;
using Sides = std::array<int, 3>;  // of a plane, where each corner of a triangle is

// A quantized surface that the caller owns.
struct Operand5 {
	const std::vector<Vec3i>& verts;
	const std::vector<Face>& faces;

	Corners corners(uint32_t f) const {
		return {verts[faces[f][0]], verts[faces[f][1]], verts[faces[f][2]]};
	}
	Vec3i normal(uint32_t f) const {
		const Corners t = corners(f);
		return cross3i(sub3i(t[1], t[0]), sub3i(t[2], t[0]));
	}
	OrigPlane plane(uint32_t f) const {
		const Corners t = corners(f);
		return OrigPlane::from_tri(t[0], t[1], t[2]);
	}
};

constexpr Sides sides_of(const OrigPlane& plane, const Corners& t) {
	return {plane.side_orig(t[0]), plane.side_orig(t[1]), plane.side_orig(t[2])};
}
constexpr bool is_apart(const Sides& s) { return s[0] && s[0] == s[1] && s[1] == s[2]; }
constexpr bool is_within(const Sides& s) { return !s[0] && !s[1] && !s[2]; }
constexpr bool is_through(const Sides& s) {
	return std::min({s[0], s[1], s[2]}) < 0 && std::max({s[0], s[1], s[2]}) > 0;
}

// Do two triangles of one plane share an area? If not, an edge separates them.
constexpr bool coplanar_overlap(const Corners& s, const Corners& t, int u, int v) {
	for (const auto& [a, b] : {std::pair{&s, &t}, std::pair{&t, &s}}) {
		const int turn = sign_of(area2d_orig((*a)[0], (*a)[1], (*a)[2], u, v));
		for (int i = 0; i < 3; ++i) {
			bool outside = true;
			for (const Vec3i& p : *b)
				outside &= turn * sign_of(area2d_orig((*a)[i], (*a)[(i + 1) % 3], p, u, v)) <= 0;
			if (outside) return false;
		}
	}
	return true;
}

struct PairSide {
	const Corners& t;
	const Face& ids;
	const OrigPlane& plane;
	const Sides& at;  // of the plane of the other triangle
};

// The part of a triangle on the plane of the other, in ascending order along the axis.
inline std::array<MaybePt, 2> cut_by_plane(const PairSide& s, const PairSide& other, int axis) {
	std::array<MaybePt, 2> end{};
	int n = 0;
	for (int i = 0; i < 3 && n < 2; ++i) {
		const int j = (i + 1) % 3;
		if (!s.at[i])
			end[n++] = {s.ids[i], ExactPoint::from_int(s.t[i])};
		else if (s.at[i] * s.at[j] < 0)
			end[n++] = {kNone, intersect_edge_plane_v3(s.t[i], s.t[j], other.plane, other.t[0])};
	}
	if (n < 2) end[1] = end[0];
	else if (compare_coord(end[0].pt, end[1].pt, axis) > 0) std::swap(end[0], end[1]);
	return end;
}

// What two triangles share if neither is apart from or within the plane of the other: 0 for
// nothing, 1 for a point, which is both ends of out, or 2 for a segment.
inline int meet_transverse(const PairSide& a, const PairSide& b, std::array<MaybePt, 2>& out) {
	// Compare the parts on the line where the planes meet, along its longest component.
	const Vec3i &m = a.plane.n, &n = b.plane.n;
	int axis = 0;
	u128 longest = 0;
	for (int k = 0; k < 3; ++k) {
		const int i = (k + 1) % 3, j = (k + 2) % 3;
		const u128 size = u128_abs(i128(m[i]) * n[j] - i128(m[j]) * n[i]);
		if (size > longest) longest = size, axis = k;
	}
	const auto s = cut_by_plane(a, b, axis);
	const auto t = cut_by_plane(b, a, axis);
	// The one further in the given direction. Of equal points, a vertex saves a lookup.
	auto further = [&](const MaybePt& p, const MaybePt& q, int way) -> const MaybePt& {
		const int order = way * compare_coord(p.pt, q.pt, axis);
		return order > 0 || (!order && p.orig_pid != kNone) ? p : q;
	};
	out = {further(s[0], t[0], 1), further(s[1], t[1], -1)};
	const int order = compare_coord(out[0].pt, out[1].pt, axis);
	return order > 0 ? 0 : order ? 2 : 1;
}

// Joins what fn(begin, end, out) appends to out for each chunk of [0, n), in order.
template <class T, class Fn>
std::vector<T> collect_chunks(int num_threads, size_t n, size_t grain, const Fn& fn) {
	std::vector<std::vector<T>> parts((n + grain - 1) / grain);
	parallel_tasks(num_threads, parts.size(), [&](size_t c) {
		std::vector<T> found;
		fn(c * grain, std::min(n, (c + 1) * grain), found);
		parts[c] = std::move(found);
	});
	std::vector<T> all;
	for (const auto& part : parts) all.insert(all.end(), part.begin(), part.end());
	return all;
}

// ---- Validation ----

// All half-edges, at the lower end of each and there by the upper end.
struct EdgeCsr5 {
	struct Use {
		uint32_t hi;
		uint32_t tag;  // twice the half-edge, plus 1 if it goes from the lower to the upper end

		auto operator<=>(const Use&) const = default;
		bool forward() const { return tag & 1; }
		uint32_t half() const { return tag >> 1; }
	};
	std::vector<uint32_t> start;  // of each vertex in uses, and the end
	std::vector<Use> uses;

	EdgeCsr5(size_t num_verts, const std::vector<Face>& faces)
		: start(num_verts + 1), uses(3 * faces.size()) {
		auto each = [&](auto fn) {
			for (uint32_t h = 0; h < uses.size(); ++h) {
				const uint32_t a = faces[h / 3][h % 3], b = faces[h / 3][next_half(h) % 3];
				fn(std::min(a, b), Use{std::max(a, b), 2 * h + (a < b)});
			}
		};
		each([&](uint32_t lo, const Use&) { ++start[lo]; });
		std::partial_sum(start.begin(), start.end(), start.begin());
		each([&](uint32_t lo, const Use& use) { uses[--start[lo]] = use; });
	}
	void sort_at(uint32_t lo) {
		std::sort(uses.begin() + start[lo], uses.begin() + start[lo + 1]);
	}
};

// Is the surface closed at the edge from lo with the uses [begin, end), without a fold or a
// crossing? Sorts the uses by angle if in doubt.
inline bool is_solid_at_edge(const Operand5& m, uint32_t lo, EdgeCsr5::Use* begin,
							 EdgeCsr5::Use* end) {
	using Use = EdgeCsr5::Use;
	if (2 * std::count_if(begin, end, [](const Use& e) { return e.forward(); }) != end - begin)
		return false;
	// Turned a quarter around the edge, this vector points from it into the face.
	auto arm = [&](const Use& e) {
		const Vec3i n = m.normal(e.half() / 3);
		return e.forward() ? n : Vec3i{-n.x, -n.y, -n.z};
	};
	const Vec3i first = arm(*begin);
	if (end - begin == 2 && dot3i_128(first, arm(begin[1])) <= 0) return true;
	const Vec3i along = sub3i(m.verts[begin->hi], m.verts[lo]);
	const int k = along.x ? 0 : along.y ? 1 : 2, i = (k + 1) % 3, j = (k + 2) % 3;
	auto turn = [&](const Vec3i& p, const Vec3i& q) {  // p x q is parallel to the edge
		return sign_of(along[k]) * sign_of(i128(p[i]) * q[j] - i128(p[j]) * q[i]);
	};
	// Which part of a full turn from the first face: 0 none, 1 less than a half, 2 a half, 3 more.
	auto part = [&](const Vec3i& n) {
		const int way = turn(first, n);
		return way ? 2 - way : dot3i_128(first, n) > 0 ? 0 : 2;
	};
	auto before = [&](const Use& e, const Use& f) {
		const Vec3i p = arm(e), q = arm(f);
		const int a = part(p), b = part(q);
		return a != b ? a < b : turn(p, q) > 0;
	};
	std::sort(begin, end, before);
	for (Use* e = begin + 1; e < end; ++e)
		if (e->forward() == e[-1].forward() || !before(e[-1], *e)) return false;
	return true;
}

// Looks for faces without a common vertex that cross or overlap. It is fine if a corner or an edge
// of one face touches the other, and the surface stays on one side.
struct SelfCrossing5 {
	static constexpr int kStack = 128;
	using Pair = BVH5::Pair;

	const Operand5& m;
	const EdgeCsr5& edges;
	const BVH5& bvh;

	// Does the surface go through the plane at the face f, whose corners are at these sides?
	bool goes_through(uint32_t f, const Sides& at, const OrigPlane& plane) const {
		if (is_through(at)) return true;
		for (int i = 0; i < 3; ++i) {
			const int j = (i + 1) % 3, apex = at[(i + 2) % 3];
			if (at[i] || at[j]) continue;
			// This edge is on the plane, so look at the other faces there.
			const auto [lo, hi] = std::minmax(m.faces[f][i], m.faces[f][j]);
			const auto last = edges.uses.begin() + edges.start[lo + 1];
			auto e = std::lower_bound(edges.uses.begin() + edges.start[lo], last, EdgeCsr5::Use{hi, 0});
			for (; e != last && e->hi == hi; ++e) {
				const uint32_t h = prev_half(e->half());
				if (plane.side_orig(m.verts[m.faces[h / 3][h % 3]]) * apex < 0) return true;
			}
		}
		return false;
	}
	bool cross(uint32_t f, uint32_t g) const {
		const Face &x = m.faces[f], &y = m.faces[g];
		for (uint32_t v : x)
			if ((v == y[0]) | (v == y[1]) | (v == y[2])) return false;
		const Corners s = m.corners(f), t = m.corners(g);
		const OrigPlane ps = m.plane(f);
		const Sides at_s = sides_of(ps, t);
		if (is_apart(at_s)) return false;
		if (is_within(at_s)) return coplanar_overlap(s, t, ps.proj_u, ps.proj_v);
		const OrigPlane pt = m.plane(g);
		const Sides at_t = sides_of(pt, s);
		if (is_apart(at_t) || !(is_through(at_s) || is_through(at_t))) return false;
		std::array<MaybePt, 2> ends;
		return meet_transverse({s, x, ps, at_t}, {t, y, pt, at_s}, ends) == 2 &&
			   goes_through(f, at_t, pt) && goes_through(g, at_s, ps);
	}
	// Tests the faces of two leaves, or else pushes the at most 3 pairs to visit next.
	void visit(Pair at, Pair* stack, int& top) const {
		const BVH5::Node &x = bvh.nodes[at.first], &y = bvh.nodes[at.second];
		const bool same = at.first == at.second;
		if (!same && !x.box.overlaps(y.box)) return;
		if (x.count && y.count) {
			for (uint32_t i = x.left_or_first; i < x.left_or_first + x.count; ++i)
				for (uint32_t j = same ? i + 1 : y.left_or_first; j < y.left_or_first + y.count; ++j)
					if (bvh.items[i].box.overlaps(bvh.items[j].box) &&
						cross(bvh.items[i].face, bvh.items[j].face))
						reject();
		} else if (same) {
			stack[top++] = {x.left_or_first, x.left_or_first};
			stack[top++] = {x.right, x.right};
			stack[top++] = {x.left_or_first, x.right};
		} else if (y.count || (!x.count && x.box.extent() >= y.box.extent())) {
			stack[top++] = {x.left_or_first, at.second};
			stack[top++] = {x.right, at.second};
		} else {
			stack[top++] = {at.first, y.left_or_first};
			stack[top++] = {at.first, y.right};
		}
	}
	void search(Pair root) const {
		Pair stack[kStack] = {root};
		int top = 1;
		while (top) {
			const Pair at = stack[--top];
			if (top + 3 > kStack) search(at);  // on a stack of its own
			else visit(at, stack, top);
		}
	}
	// Allocates nothing but threads.
	void run(int num_threads) const {
		if (m.faces.empty()) return;
		Pair todo[kStack] = {{0, 0}};
		int first = 0, last = 1;
		// Go down breadth first until there is enough to share out.
		while (num_threads > 1 && first < last && last + 3 <= kStack) visit(todo[first++], todo, last);
		parallel_tasks(num_threads, size_t(last - first), [&](size_t i) { search(todo[first + i]); });
	}
};

// Rounds an operand to integers, merges equal vertices in the order of first use, and throws unless
// it bounds a solid: closed, oriented outwards, and without flat, folded or crossing faces. Faces
// that cross and also share a single vertex are not looked for.
inline void weld_and_validate_operand_v5(const TriMesh& raw, double scale, int num_threads,
										 std::vector<Vec3i>& out_verts,
										 std::vector<Face>& out_faces,
										 BVH5& out_bvh) {
	out_verts.clear();
	out_faces.clear();
	if (raw.faces.size() >= kNone / 6) reject(OECSG_ERR_RANGE);  // for EdgeCsr5
	std::vector<uint32_t> id;
	id.reserve(raw.verts.size());
	FlatVec3iTable known;
	auto round = [&](double x) {
		x *= scale;
		if (!(std::abs(x) <= 0x1p26)) reject(OECSG_ERR_BAD_ARG);  // or NaN
		return int64_t(std::llround(x));
	};
	for (const auto& p : raw.verts)
		id.push_back(known.intern(out_verts, {round(p[0]), round(p[1]), round(p[2])}));
	const Operand5 m{out_verts, out_faces};
	out_faces.reserve(raw.faces.size());
	i128 volume = 0;  // six times that
	for (const Face& f : raw.faces) {
		for (uint32_t v : f)
			if (v >= id.size()) reject(OECSG_ERR_RANGE);
		out_faces.push_back({id[f[0]], id[f[1]], id[f[2]]});
		const Vec3i n = m.normal(uint32_t(out_faces.size() - 1));
		if (n == Vec3i{0, 0, 0}) reject();
		volume += dot3i_128(n, out_verts[id[f[0]]]);
	}
	if (!out_faces.empty() && volume <= 0) reject();

	EdgeCsr5 edges(out_verts.size(), out_faces);
	collect_chunks<char>(num_threads, out_verts.size(), 4096, [&](size_t lo, size_t last, auto&) {
		for (; lo < last; ++lo) {
			edges.sort_at(uint32_t(lo));
			EdgeCsr5::Use* const end = edges.uses.data() + edges.start[lo + 1];
			for (EdgeCsr5::Use *e = edges.uses.data() + edges.start[lo], *next; e < end; e = next) {
				for (next = e + 1; next < end && next->hi == e->hi;) ++next;
				if (!is_solid_at_edge(m, uint32_t(lo), e, next)) reject();
			}
		}
	});
	out_bvh.build(out_verts, out_faces, num_threads);
	SelfCrossing5{m, edges, out_bvh}.run(num_threads);
}

// ---- Intersection ----

// The planes of those faces that needed one so far.
struct LazyPlanes5 {
	std::vector<uint32_t> slot;  // of each face in planes, or kNone
	std::vector<OrigPlane> planes;

	const OrigPlane& at(uint32_t f) const { return planes[slot[f]]; }
	void ensure(const Operand5& m, uint32_t f) {
		if (slot[f] != kNone) return;
		slot[f] = uint32_t(planes.size());
		planes.push_back(m.plane(f));
	}
};

// The cuts of those faces that have any.
struct ActiveCuts5 {
	std::vector<uint32_t> slot;   // of each face below, or kNone
	std::vector<uint32_t> faces;  // in order of activation
	std::vector<TriConstraints> cuts;

	TriConstraints& at(uint32_t f) {
		if (slot[f] == kNone) {
			slot[f] = uint32_t(faces.size());
			faces.push_back(f);
			cuts.emplace_back();
		}
		return cuts[slot[f]];
	}
};

// What two triangles share: the segment from p0 to p1, or a point if they are equal.
struct PairEvent5 {
	uint32_t ta, tb;
	uint8_t kind;  // 0: the planes cross. In a common plane, 1: an edge of ta in tb, 2: one of tb
				   // in ta, 3: no segment, but that the triangles overlap
	bool same_orient;  // do the normals agree in a common plane?
	MaybePt p0, p1;
};

struct IntersectState5 {
	std::vector<ExactPoint> points;      // the vertices of A, those of B, and then the new ones
	FlatPointTable known;                // of new points and registered vertices
	std::vector<uint32_t> pid_a, pid_b;  // the point of each vertex; equal ones have the same
	std::vector<uint8_t> reg_a, reg_b;   // is it registered? If not, it is on one surface only
	LazyPlanes5 planes_a, planes_b;
	ActiveCuts5 cuts_a, cuts_b;
};

#if defined(__AVX2__)
// Bit i is set if the face g[i] is certainly on one side of the plane of f[i].
inline int certainly_apart_x4(const Operand5& m, const LazyPlanes5& planes, const uint32_t (&f)[4],
							  const Operand5& other, const uint32_t (&g)[4]) {
	alignas(32) double n[3][4], edge[3][3][4];
	for (int i = 0; i < 4; ++i) {
		const Vec3i& o = m.verts[m.faces[f[i]][0]];
		const Corners t = other.corners(g[i]);
		for (int k = 0; k < 3; ++k) {
			n[k][i] = planes.at(f[i]).nd[k];
			for (int c = 0; c < 3; ++c) edge[c][k][i] = double(t[c][k] - o[k]);
		}
	}
	const __m256d magnitude = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
	int above = 15, below = 15;
	for (int c = 0; c < 3; ++c) {
		__m256d at = _mm256_setzero_pd(), size = at;
		for (int k = 0; k < 3; ++k) {
			const __m256d term = _mm256_mul_pd(_mm256_load_pd(n[k]), _mm256_load_pd(edge[c][k]));
			at = _mm256_add_pd(at, term);
			size = _mm256_add_pd(size, _mm256_and_pd(term, magnitude));
		}
		// The edges are exact, and a term goes through at most 4 roundings of 2^-53.
		const __m256d error = _mm256_mul_pd(size, _mm256_set1_pd(0x1p-50));
		const __m256d minus = _mm256_sub_pd(_mm256_setzero_pd(), error);
		above &= _mm256_movemask_pd(_mm256_cmp_pd(at, error, _CMP_GT_OQ));
		below &= _mm256_movemask_pd(_mm256_cmp_pd(at, minus, _CMP_LT_OQ));
	}
	return above | below;
}
#endif

// Appends what the triangles ta of A and tb of B share.
inline void process_single_pair(const Operand5& a, const Operand5& b, const IntersectState5& state,
								uint32_t ta, uint32_t tb, std::vector<PairEvent5>& out) {
	const OrigPlane &pa = state.planes_a.at(ta), &pb = state.planes_b.at(tb);
	const Corners s = a.corners(ta), t = b.corners(tb);
	const Sides at_a = sides_of(pa, t);
	if (is_apart(at_a)) return;
	const Sides at_b = sides_of(pb, s);
	if (is_apart(at_b)) return;
	Face ids_a, ids_b;
	for (int i = 0; i < 3; ++i) {
		ids_a[i] = state.pid_a[a.faces[ta][i]];
		ids_b[i] = state.pid_b[b.faces[tb][i]];
	}
	std::array<MaybePt, 2> ends;
	if (!is_within(at_a)) {
		if (meet_transverse({s, ids_a, pa, at_b}, {t, ids_b, pb, at_a}, ends))
			out.push_back({ta, tb, 0, false, ends[0], ends[1]});
		return;
	}
	const bool same = dot3i_128(pa.n, pb.n) > 0;
	for (int i = 0; i < 3; ++i) {
		const int j = (i + 1) % 3;
		if (const int n = clip_orig_seg_to_tri_2d_v4(s[i], s[j], ids_a[i], ids_a[j], t, ids_b,
													 pb.proj_u, pb.proj_v, ends))
			out.push_back({ta, tb, 1, same, ends[0], ends[n - 1]});
		if (const int n = clip_orig_seg_to_tri_2d_v4(t[i], t[j], ids_b[i], ids_b[j], s, ids_a,
													 pa.proj_u, pa.proj_v, ends))
			out.push_back({ta, tb, 2, same, ends[0], ends[n - 1]});
	}
	if (coplanar_overlap(s, t, pa.proj_u, pa.proj_v)) out.push_back({ta, tb, 3, same, {}, {}});
}

// Finds what the surfaces share, and cuts their faces there. cand_pairs are all pairs of faces
// whose boxes meet, so a vertex on the other surface is a corner of one of them. Registering these
// is enough for any shared point to have one index.
inline void find_and_intern_intersections_v5(const Operand5& a, const Operand5& b,
											 const std::vector<BVH5::Pair>& cand_pairs,
											 int num_threads, IntersectState5& state,
											 EngineStats& stats) {
	state = {};
	state.points.reserve(a.verts.size() + b.verts.size());
	auto prepare = [&](const Operand5& m, uint32_t BVH5::Pair::*face, std::vector<uint32_t>& pid,
					   std::vector<uint8_t>& reg, LazyPlanes5& planes, ActiveCuts5& cuts) {
		pid.resize(m.verts.size());
		std::iota(pid.begin(), pid.end(), uint32_t(state.points.size()));
		for (const Vec3i& p : m.verts) state.points.push_back(ExactPoint::from_int(p));
		reg.resize(m.verts.size());
		cuts.slot.assign(m.faces.size(), kNone);
		planes.slot.assign(m.faces.size(), kNone);
		for (const BVH5::Pair& pair : cand_pairs) {
			const uint32_t f = pair.*face;
			if (planes.slot[f] != kNone) continue;
			planes.ensure(m, f);
			for (uint32_t v : m.faces[f])
				if (!reg[v]) reg[v] = 1, pid[v] = state.known.register_existing(state.points, pid[v]);
		}
	};
	prepare(a, &BVH5::Pair::first, state.pid_a, state.reg_a, state.planes_a, state.cuts_a);
	prepare(b, &BVH5::Pair::second, state.pid_b, state.reg_b, state.planes_b, state.cuts_b);

	const auto events = collect_chunks<PairEvent5>(
		num_threads, cand_pairs.size(), 1024, [&](size_t i, size_t end, auto& out) {
#if defined(__AVX2__)
			for (; i + 4 <= end; i += 4) {
				uint32_t ta[4], tb[4];
				for (int k = 0; k < 4; ++k)
					ta[k] = cand_pairs[i + k].first, tb[k] = cand_pairs[i + k].second;
				int apart = certainly_apart_x4(a, state.planes_a, ta, b, tb);
				if (apart != 15) apart |= certainly_apart_x4(b, state.planes_b, tb, a, ta);
				for (int k = 0; k < 4; ++k)
					if (!(apart >> k & 1)) process_single_pair(a, b, state, ta[k], tb[k], out);
			}
#endif
			for (; i < end; ++i)
				process_single_pair(a, b, state, cand_pairs[i].first, cand_pairs[i].second, out);
		});

	stats.bvh_cand_pairs = int64_t(cand_pairs.size());
	stats.true_int_pairs = 0;
	auto index = [&](const MaybePt& p) {
		return p.orig_pid != kNone ? p.orig_pid : state.known.intern(state.points, p.pt);
	};
	BVH5::Pair last{kNone, kNone};
	for (const PairEvent5& e : events) {
		const BVH5::Pair pair{e.ta, e.tb};
		stats.true_int_pairs += std::exchange(last, pair) != pair;
		TriConstraints &x = state.cuts_a.at(e.ta), &y = state.cuts_b.at(e.tb);
		if (e.kind == 3) {
			x.coplanar = y.coplanar = true;
			continue;
		}
		const uint32_t p = index(e.p0), q = index(e.p1);
		for (TriConstraints* cuts : {&x, &y}) {
			if (p == q) cuts->verts.push_back(p);
			else cuts->segs.push_back({p, q});
		}
	}
}

// Gives all faces at an edge the points that any of them has inside it, so that they are split
// alike. This may make more faces active.
inline void propagate_active_edges_v5(const Operand5& m, const std::vector<ExactPoint>& points,
									  const std::vector<uint32_t>& pid, int num_threads,
									  LazyPlanes5& planes, ActiveCuts5& active) {
	using Split = std::pair<uint64_t, uint32_t>;  // an edge, by uedge_key, and a point inside
	for (uint32_t f : active.faces) planes.ensure(m, f);
	auto splits = collect_chunks<Split>(
		num_threads, active.faces.size(), 64, [&](size_t i, size_t end, auto& out) {
			for (; i < end; ++i) {
				const uint32_t f = active.faces[i];
				std::vector<uint32_t>& on = active.cuts[i].verts;
				for (const auto& [p, q] : active.cuts[i].segs) on.insert(on.end(), {p, q});
				std::sort(on.begin(), on.end());
				on.erase(std::unique(on.begin(), on.end()), on.end());
				const int u = planes.at(f).proj_u, v = planes.at(f).proj_v;
				for (int k = 0; k < 3; ++k) {
					const uint32_t from = m.faces[f][k], to = m.faces[f][(k + 1) % 3];
					const ExactPoint &p = points[pid[from]], &q = points[pid[to]];
					Box2 box;
					box.expand(p, u, v);
					box.expand(q, u, v);
					for (uint32_t x : on)
						if (!box.misses(points[x], u, v) && !orient2d_hom(p, q, points[x], u, v) &&
							strictly_between_2d(p, q, points[x], u, v))
							out.push_back({uedge_key(from, to), x});
				}
			}
		});
	std::sort(splits.begin(), splits.end());
	splits.erase(std::unique(splits.begin(), splits.end()), splits.end());

	// The first use of an edge is where its splits begin, and the count is their number.
	FlatEdgeTable edges;
	std::vector<uint8_t> at_split(m.verts.size());  // is the vertex an end of a split edge?
	for (uint32_t i = 0; i < splits.size(); ++i) {
		const uint32_t p = uint32_t(splits[i].first >> 32), q = uint32_t(splits[i].first);
		edges.add(p, q, i);
		at_split[p] = at_split[q] = 1;
	}
	const auto missing = collect_chunks<BVH5::Pair>(
		num_threads, splits.empty() ? 0 : m.faces.size(), 4096, [&](size_t f, size_t end, auto& out) {
			for (; f < end; ++f) {
				const Face& t = m.faces[f];
				const uint32_t slot = active.slot[f];
				const auto* has = slot == kNone ? nullptr : &active.cuts[slot].verts;
				for (int k = 0; k < 3; ++k) {
					if (!at_split[t[k]] || !at_split[t[(k + 1) % 3]]) continue;
					const EdgeSlot* e = edges.find(t[k], t[(k + 1) % 3]);
					for (uint32_t i = 0; e && i < e->count; ++i) {
						const uint32_t x = splits[e->use[0] + i].second;
						if (!has || !std::binary_search(has->begin(), has->end(), x))
							out.push_back({uint32_t(f), x});
					}
				}
			}
		});
	for (const auto& [f, x] : missing) {
		planes.ensure(m, f);
		active.at(f).verts.push_back(x);
	}
}

inline void propagate_active_edges_par_v5(const Operand5& a, const Operand5& b, int num_threads,
										  IntersectState5& state, EngineStats& stats) {
	propagate_active_edges_v5(a, state.points, state.pid_a, num_threads, state.planes_a, state.cuts_a);
	propagate_active_edges_v5(b, state.points, state.pid_b, num_threads, state.planes_b, state.cuts_b);
	stats.active_tris_a = int64_t(state.cuts_a.faces.size());
	stats.active_tris_b = int64_t(state.cuts_b.faces.size());
}

}
