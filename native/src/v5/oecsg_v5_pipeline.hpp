// The boolean operation of the v5 engine. The surfaces are cut along each other, and each patch
// between the cuts is either in the result or not. The number of threads never shows in the result.
#pragma once

#include <chrono>

#include "oecsg_v5_intersect.hpp"

namespace oecsg {

// Where a triangle of one operand lies in the solid of the other. The last two are on its surface,
// with the same normal or the opposite one.
enum TriClass : uint8_t {
	CLS_UNSET = 0,
	CLS_OUTSIDE = 1,
	CLS_INSIDE = 2,
	CLS_COP_SAME = 3,
	CLS_COP_OPP = 4
};
static_assert(CLS_OUTSIDE + int(SolidSide::IN) == CLS_INSIDE &&
			  CLS_OUTSIDE + int(SolidSide::ON_SAME) == CLS_COP_SAME &&
			  CLS_OUTSIDE + int(SolidSide::ON_OPPOSITE) == CLS_COP_OPP);

// An operand after the cuts: first the faces without any, then the pieces of the others.
struct SubMesh {
	std::vector<Face> tris;             // by point index
	std::vector<uint32_t> parent_orig;  // the face of the operand that each is from
	std::vector<TriClass> cls;
};

// What the stages before know about one operand. The caller owns it.
struct Side5 {
	Operand5 mesh;
	const BVH5& bvh;
	const std::vector<uint32_t>& pid;
	const LazyPlanes5& planes;
	const ActiveCuts5& active;
	uint32_t BVH5::Pair::*face;  // which of a pair is from this operand
};

struct StageClock {
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();

	// Milliseconds since the last call.
	double lap() {
		const auto before = std::exchange(last, std::chrono::steady_clock::now());
		return std::chrono::duration<double, std::milli>(last - before).count();
	}
};

struct UnionFind5 {
	std::vector<uint32_t> up;

	explicit UnionFind5(size_t n) : up(n) { std::iota(up.begin(), up.end(), 0u); }
	uint32_t find(uint32_t x) {
		while (up[x] != x) x = up[x] = up[up[x]];
		return x;
	}
	// The least member represents a set, whatever the order of the calls.
	void unite(uint32_t x, uint32_t y) {
		x = find(x), y = find(y);
		up[std::max(x, y)] = std::min(x, y);
	}
};

// ---- Triangulation ----

// Cuts the active faces, and appends the pieces to out in the order of activation. The pieces of
// their constraints go to barrier_edges.
inline void triangulate_active_par_v5(const Side5& own, const std::vector<ExactPoint>& points,
									  int num_threads, SubMesh& out, FlatU64Set& barrier_edges) {
	constexpr size_t kBlock = 16;
	struct Block {
		std::vector<Face> tris;
		std::vector<uint32_t> parents;
		std::vector<uint64_t> barriers;
	};
	const std::vector<uint32_t>& faces = own.active.faces;
	std::vector<Block> blocks((faces.size() + kBlock - 1) / kBlock);
	std::atomic<size_t> next{0};
	auto work = [&](size_t) {  // one call per thread, which takes blocks until none is left
		SloanScratch scratch;
		try {
			for (size_t b; (b = next++) < blocks.size();) {
				Block done;
				for (size_t i = b * kBlock; i < std::min(faces.size(), (b + 1) * kBlock); ++i) {
					const Face& f = own.mesh.faces[faces[i]];
					triangulate_active_triangle_v3({own.pid[f[0]], own.pid[f[1]], own.pid[f[2]]},
												   own.planes.at(faces[i]), points, own.active.cuts[i],
												   scratch, done.tris, done.barriers);
					done.parents.resize(done.tris.size(), faces[i]);
				}
				blocks[b] = std::move(done);
			}
		} catch (...) {
			next = blocks.size();  // the others need not go on
			throw;                 // to the caller, through parallel_tasks
		}
	};
	parallel_tasks(num_threads, std::min(size_t(std::max(num_threads, 1)), blocks.size()), work);

	size_t total = 0;
	for (const Block& b : blocks) total += b.barriers.size();
	barrier_edges.reserve(total);
	for (const Block& b : blocks) {
		out.tris.insert(out.tris.end(), b.tris.begin(), b.tris.end());
		out.parent_orig.insert(out.parent_orig.end(), b.parents.begin(), b.parents.end());
		for (uint64_t key : b.barriers) barrier_edges.insert(key);
	}
}

// ---- Coplanar faces ----

// Bounds in the projection (u, v), rounded outwards. The third axis is not used.
inline AABBf box_2d(const ExactPoint& p, const ExactPoint& q, const ExactPoint& r, int u, int v) {
	Box2 box;
	for (const ExactPoint* x : {&p, &q, &r}) box.expand(*x, u, v);
	return {{lo_f(box.lo[0]), lo_f(box.lo[1]), 0, 0}, {hi_f(box.hi[0]), hi_f(box.hi[1]), 0, 0}};
}

// A face of the other operand in the plane of an active face.
struct CoplanarFace5 {
	AABBf box;  // in the projection of the active face
	uint32_t slot;  // of the active face
	uint32_t face;
	bool same_orient;
};

// Finds these by slot. Those of slot s are [start[s], start[s + 1]).
inline std::vector<CoplanarFace5> find_coplanar_faces(const Side5& own, const Side5& other,
													  const std::vector<BVH5::Pair>& pairs,
													  int num_threads, std::vector<uint32_t>& start) {
	auto marked = [](const ActiveCuts5& active, uint32_t f) {
		return active.slot[f] != kNone && active.cuts[active.slot[f]].coplanar;
	};
	const auto& cuts = own.active.cuts;
	const bool any = std::any_of(cuts.begin(), cuts.end(), [](const auto& c) { return c.coplanar; });
	auto found = collect_chunks<CoplanarFace5>(
		num_threads, any ? pairs.size() : 0, 4096, [&](size_t i, size_t end, auto& out) {
			for (; i < end; ++i) {
				const uint32_t f = pairs[i].*own.face, g = pairs[i].*other.face;
				if (!marked(own.active, f) || !marked(other.active, g)) continue;
				const OrigPlane& plane = own.planes.at(f);
				const Corners c = other.mesh.corners(g);
				if (!is_within(sides_of(plane, c))) continue;
				const AABBf box = box_2d(ExactPoint::from_int(c[0]), ExactPoint::from_int(c[1]),
										 ExactPoint::from_int(c[2]), plane.proj_u, plane.proj_v);
				out.push_back({box, own.active.slot[f], g, dot3i_128(plane.n, other.mesh.normal(g)) > 0});
			}
		});
	std::sort(found.begin(), found.end(), [](const CoplanarFace5& x, const CoplanarFace5& y) {
		return std::pair{x.slot, x.face} < std::pair{y.slot, y.face};
	});
	start.assign(cuts.size() + 1, 0);
	for (const CoplanarFace5& c : found) ++start[c.slot + 1];
	std::partial_sum(start.begin(), start.end(), start.begin());
	return found;
}

// Classifies those of the pieces [begin, end) that are in a face of the other operand. Its edges cut
// them, so a piece is either within a face or shares no area with it.
inline void classify_coplanar_range(const Side5& own, const Operand5& other,
									const std::vector<ExactPoint>& points,
									const std::vector<CoplanarFace5>& near,
									const std::vector<uint32_t>& start, size_t begin, size_t end,
									SubMesh& out) {
	for (size_t t = begin; t < end; ++t) {
		const uint32_t f = out.parent_orig[t], slot = own.active.slot[f];
		if (start[slot] == start[slot + 1]) continue;
		const int u = own.planes.at(f).proj_u, v = own.planes.at(f).proj_v;
		const ExactPoint* const p[3] = {&points[out.tris[t][0]], &points[out.tris[t][1]],
										&points[out.tris[t][2]]};
		const AABBf box = box_2d(*p[0], *p[1], *p[2], u, v);
		for (uint32_t i = start[slot]; i < start[slot + 1]; ++i) {
			if (!box.overlaps(near[i].box)) continue;
			Corners c = other.corners(near[i].face);
			if (!near[i].same_orient) std::swap(c[0], c[1]);  // so that it is counter-clockwise
			bool within = true;
			for (int k = 0; within && k < 9; ++k)
				within = orient2d_orig_hom(c[k / 3], c[(k / 3 + 1) % 3], *p[k % 3], u, v) >= 0;
			if (!within) continue;
			out.cls[t] = near[i].same_orient ? CLS_COP_SAME : CLS_COP_OPP;
			break;
		}
	}
}

// ---- Patches ----

// The use of an edge by a triangle, kept at the lower end of the edge.
struct HalfAdj {
	uint32_t hi, tri;
};

// Groups the triangles into patches that do not extend across barrier_edges. All triangles of a patch
// have the same class. Also sets touched for all points where the surface touches itself.
inline UnionFind5 find_patches_v5(const std::vector<Face>& tris, const FlatU64Set& barrier_edges,
								  std::vector<uint8_t>& touched) {
	const uint32_t num_points = uint32_t(touched.size());
	std::vector<uint32_t> deg(num_points + 1);  // then where the uses at each point begin in csr
	std::vector<HalfAdj> csr(3 * tris.size());
	auto each_edge = [&](auto fn) {
		for (uint32_t t = 0; t < tris.size(); ++t)
			for (int k = 0; k < 3; ++k) {
				const auto [lo, hi] = std::minmax(tris[t][k], tris[t][(k + 1) % 3]);
				fn(lo, HalfAdj{hi, t});
			}
	};
	each_edge([&](uint32_t lo, const HalfAdj&) { ++deg[lo]; });
	std::partial_sum(deg.begin(), deg.end(), deg.begin());
	each_edge([&](uint32_t lo, const HalfAdj& use) { csr[--deg[lo]] = use; });

	UnionFind5 patches(tris.size()), fans(3 * tris.size());  // fans of corners around a point
	auto corner = [&](uint32_t t, uint32_t p) {
		return 3 * t + (tris[t][0] == p ? 0 : tris[t][1] == p ? 1 : 2);
	};
	auto join = [&](uint32_t lo, const HalfAdj& x, const HalfAdj& y) {
		// The ends of a barrier are touched, which saves most lookups.
		if (!(touched[lo] & touched[x.hi]) || !barrier_edges.contains(uedge_key(lo, x.hi)))
			patches.unite(x.tri, y.tri);
		for (uint32_t p : {lo, x.hi}) fans.unite(corner(x.tri, p), corner(y.tri, p));
	};
	for (uint32_t lo = 0; lo < num_points; ++lo) {
		HalfAdj *const first = csr.data() + deg[lo], *const last = csr.data() + deg[lo + 1];
		const bool sorted = last - first > 16;
		if (sorted)
			std::sort(first, last, [](const HalfAdj& x, const HalfAdj& y) {
				return std::pair{x.hi, x.tri} < std::pair{y.hi, y.tri};
			});
		for (HalfAdj* x = first; x < last; ++x) {
			int before = 0;  // uses of the same edge
			for (HalfAdj* y = x; y > first && before < 2;) {
				--y;
				if (y->hi == x->hi && !before++) join(lo, *x, *y);
				if (sorted && y->hi != x->hi) break;
			}
			if (before == 2) touched[lo] = touched[x->hi] = 1;
		}
	}
	std::vector<uint8_t> seen(num_points);
	for (uint32_t h = 0; h < fans.up.size(); ++h)
		if (fans.up[h] == h) {
			const uint32_t p = tris[h / 3][h % 3];
			touched[p] |= std::exchange(seen[p], 1);
		}
	return patches;
}

// Cuts one operand, and classifies the pieces against the other. Sets touched for each point where
// surfaces may touch or cross. pairs are the pairs of faces whose boxes meet.
inline void build_and_classify_v5(const Side5& own, const Side5& other,
								  const std::vector<ExactPoint>& points,
								  const std::vector<BVH5::Pair>& pairs, int num_threads, SubMesh& out,
								  std::vector<uint8_t>& touched, int64_t& ray_queries,
								  StageProfile& prof) {
	StageClock clock;
	const std::vector<Face>& faces = own.mesh.faces;
	out = {};
	out.tris.reserve(faces.size() + 4 * own.active.faces.size());
	out.parent_orig.reserve(out.tris.capacity());
	for (uint32_t f = 0; f < faces.size(); ++f) {
		if (own.active.slot[f] != kNone) continue;
		out.tris.push_back({own.pid[faces[f][0]], own.pid[faces[f][1]], own.pid[faces[f][2]]});
		out.parent_orig.push_back(f);
	}
	const size_t uncut = out.tris.size();
	FlatU64Set barrier_edges;
	triangulate_active_par_v5(own, points, num_threads, out, barrier_edges);
	if (out.tris.size() >= kNone / 3) throw std::length_error("too many pieces to classify");
	prof.triangulate_ms = clock.lap();

	out.cls.assign(out.tris.size(), CLS_UNSET);
	std::vector<uint32_t> start;
	const auto near = find_coplanar_faces(own, other, pairs, num_threads, start);
	if (!near.empty()) {
		constexpr size_t kGrain = 256;
		const size_t pieces = out.tris.size() - uncut;
		parallel_tasks(num_threads, (pieces + kGrain - 1) / kGrain, [&](size_t c) {
			classify_coplanar_range(own, other.mesh, points, near, start, uncut + c * kGrain,
									uncut + std::min(pieces, (c + 1) * kGrain), out);
		});
	}

	touched.assign(points.size(), 0);
	for (size_t t = uncut; t < out.tris.size(); ++t)
		for (uint32_t p : out.tris[t]) touched[p] = 1;
	UnionFind5 patches = find_patches_v5(out.tris, barrier_edges, touched);

	// One ray per patch, from its first triangle whose corners are all integers, if any.
	auto is_integral = [&](uint32_t t) {
		const Face& f = out.tris[t];
		return points[f[0]].w == 1 && points[f[1]].w == 1 && points[f[2]].w == 1;
	};
	std::vector<uint32_t> seed(out.tris.size(), kNone), rays;  // seed is by representative
	for (uint32_t t = 0; t < out.tris.size(); ++t) {
		if (out.cls[t] != CLS_UNSET) continue;
		uint32_t& s = seed[patches.find(t)];
		if (s == kNone || (!is_integral(s) && is_integral(t))) s = t;
	}
	std::copy_if(seed.begin(), seed.end(), std::back_inserter(rays),
				 [](uint32_t t) { return t != kNone; });
	parallel_tasks(num_threads, rays.size(), [&](size_t i) {
		const uint32_t t = rays[i];
		const Face& f = out.tris[t];
		out.cls[t] = TriClass(CLS_OUTSIDE + int(classify_centroid_in_solid_v5(
			points[f[0]], points[f[1]], points[f[2]], own.mesh.normal(out.parent_orig[t]),
			other.mesh.verts, other.mesh.faces, other.bvh)));
	});
	for (uint32_t t = 0; t < out.tris.size(); ++t)
		if (out.cls[t] == CLS_UNSET) out.cls[t] = out.cls[seed[patches.find(t)]];
	ray_queries = int64_t(rays.size());
	prof.classify_ms = clock.lap();
}

// ---- The whole operation ----

// The least of some shifts s such that all coordinates are multiples of 2^-s, if they stay within
// 2^26. If there is none they have to be rounded, and the shift is negative for large ones.
inline int find_scale_shift_v5(const TriMesh& a, const TriMesh& b) {
	double top = 0;
	for (const TriMesh* m : {&a, &b})
		for (const auto& p : m->verts)
			for (double x : p) {
				if (!std::isfinite(x)) reject(OECSG_ERR_BAD_ARG);
				top = std::max(top, std::abs(x));
			}
	for (int s : {0, 1, 2, 4, 8, 12, 14, 16, 18, 20, 22}) {
		const double scale = std::ldexp(1.0, s);
		if (top * scale > 0x1p26) break;
		auto fits = [&](const std::array<double, 3>& p) {
			return std::all_of(p.begin(), p.end(), [&](double x) {
				return double(int64_t(x * scale)) == x * scale;
			});
		};
		if (std::all_of(a.verts.begin(), a.verts.end(), fits) &&
			std::all_of(b.verts.begin(), b.verts.end(), fits))
			return s;
	}
	return std::min(20, 25 - std::ilogb(top));  // 0 is a multiple of 1, so top > 0
}

// Calls fn(i, threads) for the operands i = 0 and 1, at once if there are threads for both. If both
// fail, the first one counts.
template <class Fn>
void for_both_operands(int num_threads, const Fn& fn) {
	std::exception_ptr failed[2];
	parallel_tasks(std::min(num_threads, 2), 2, [&](size_t i) {
		try {
			fn(i, std::max(1, (num_threads + 1 - int(i)) / 2));
		} catch (...) {
			failed[i] = std::current_exception();
		}
	});
	for (const std::exception_ptr& e : failed)
		if (e) std::rethrow_exception(e);
}

// What to do with the triangles of an operand by TriClass: 1 keeps and -1 reverses them.
constexpr int kSelect5[4][2][5] = {
	{{0, 1, 0, 1, 0}, {0, 1, 0, 0, 0}},     // UNION
	{{0, 0, 1, 1, 0}, {0, 0, 1, 0, 0}},     // INTERSECTION
	{{0, 1, 0, 0, 1}, {0, 0, -1, 0, 0}},    // DIFFERENCE
	{{0, 1, -1, 0, 0}, {0, 1, -1, 0, 0}}};  // SYMMETRIC_DIFFERENCE

// The regularized boolean of two solids as a closed manifold. Throws OecsgStatusError for operands
// that do not bound a solid. In prof, intern_ms includes the hierarchies, and bvh_ms is 0.
inline TriMesh boolean_v5(const TriMesh& mesh_a, const TriMesh& mesh_b, BoolOp op,
						  int num_threads = 1, EngineStats* out_stats = nullptr,
						  StageProfile* prof = nullptr) {
	StageClock clock;
	StageProfile times, part[2];
	EngineStats stats;
	const int shift = find_scale_shift_v5(mesh_a, mesh_b);
	stats.scale_shift = shift;

	std::vector<Vec3i> verts[2];
	std::vector<Face> faces[2];
	BVH5 bvh[2];
	for_both_operands(num_threads, [&](size_t i, int threads) {
		weld_and_validate_operand_v5(i ? mesh_b : mesh_a, std::ldexp(1.0, shift), threads, verts[i],
									 faces[i], bvh[i]);
	});
	const Operand5 a{verts[0], faces[0]}, b{verts[1], faces[1]};
	stats.total_tris_a = int64_t(a.faces.size());
	stats.total_tris_b = int64_t(b.faces.size());
	times.intern_ms = clock.lap();

	std::vector<BVH5::Pair> pairs;
	BVH5::traverse_dual_par(bvh[0], bvh[1], num_threads, pairs);
	times.pairs_ms = clock.lap();

	IntersectState5 state;
	find_and_intern_intersections_v5(a, b, pairs, num_threads, state, stats);
	propagate_active_edges_par_v5(a, b, num_threads, state, stats);
	const std::vector<ExactPoint>& pool_pts = state.points;
	times.intersect_ms = clock.lap();

	const Side5 side[2] = {
		{a, bvh[0], state.pid_a, state.planes_a, state.cuts_a, &BVH5::Pair::first},
		{b, bvh[1], state.pid_b, state.planes_b, state.cuts_b, &BVH5::Pair::second}};
	SubMesh sub[2];
	std::vector<uint8_t> touched[2];
	int64_t rays[2] = {};
	for_both_operands(num_threads, [&](size_t i, int threads) {
		build_and_classify_v5(side[i], side[1 - i], pool_pts, pairs, threads, sub[i], touched[i],
							  rays[i], part[i]);
	});
	stats.ray_queries = rays[0] + rays[1];
	times.triangulate_ms = std::max(part[0].triangulate_ms, part[1].triangulate_ms);
	times.classify_ms = std::max(part[0].classify_ms, part[1].classify_ms);
	clock.lap();

	const uint32_t split = uint32_t(a.faces.size());  // the first source of B
	std::vector<CompactKept> kept;
	for (int i : {0, 1}) {
		const SubMesh& m = sub[i];
		const auto part_kept = collect_chunks<CompactKept>(
			num_threads, m.tris.size(), 1 << 16, [&](size_t t, size_t end, auto& out) {
				for (; t < end; ++t) {
					const int use = kSelect5[int(op)][i][m.cls[t]];
					const auto [p, q, r] = m.tris[t];
					const uint32_t source = m.parent_orig[t] + (i ? split : 0);
					if (use > 0) out.push_back({{p, q, r}, source});
					if (use < 0) out.push_back({{p, r, q}, source | CompactKept::kReversed});
				}
			});
		kept.insert(kept.end(), part_kept.begin(), part_kept.end());
	}
	for (size_t p = 0; p < pool_pts.size(); ++p) touched[0][p] |= touched[1][p];
	TriMesh out = stitch_and_split_contacts_v5(
		kept, pool_pts, touched[0],
		[&](uint32_t source) { return source < split ? a.normal(source) : b.normal(source - split); },
		std::ldexp(1.0, -shift), stats);
	times.stitch_ms = clock.lap();
	if (out_stats) *out_stats = stats;
	if (prof) *prof = times;
	return out;
}

}
