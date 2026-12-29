// Constrained triangulation of cut triangles and stitching of the result of the v5 engine.
//
// Every decision is exact. Both parts depend only on the order of their input, never on that of a
// hash table, so equal input gives equal output, byte for byte.
#pragma once

#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "oecsg_v5_bvh.hpp"

namespace oecsg {

// ---------------------------------------------------------------------------------------------
// Triangulation

// Bounds of points in a projection. It is wider than the points by more than their rounding, which
// is below 2^-25 for each on coordinates up to 2^26, so what it misses is certainly outside.
struct Box2 {
	static constexpr double kInf = std::numeric_limits<double>::infinity(), kSlack = 0x1p-23;
	double lo[2] = {kInf, kInf}, hi[2] = {-kInf, -kInf};

	void expand(const ExactPoint& p, int u, int v) {
		for (int k : {0, 1}) {
			const double x = p.d[k ? v : u];
			lo[k] = std::min(lo[k], x - kSlack);
			hi[k] = std::max(hi[k], x + kSlack);
		}
	}
	bool misses(const ExactPoint& p, int u, int v) const {
		return p.d[u] < lo[0] || p.d[u] > hi[0] || p.d[v] < lo[1] || p.d[v] > hi[1];
	}
};

// The memory of the triangulation, to be used again for the next triangle. One per thread.
struct SloanScratch {
	using Seg = std::pair<uint32_t, uint32_t>;

	// Half-edges h and h ^ 1 are the two directions of an edge.
	struct HalfEdge {
		uint32_t from;
		uint32_t next;  // around the triangle to the left, or kNone if there is none
		uint32_t tri;   // that triangle
		bool fixed;     // a constraint, which must stay
	};
	struct SubTri {
		uint32_t edge;  // one of its half-edges, or kNone if the triangle is gone
		Box2 box;
	};

	std::vector<uint32_t> verts;      // all but the corners, ascending
	std::vector<Seg> raw_segs, segs;  // the constraints before and after splitting them at verts
	std::vector<uint32_t> on_seg;     // the vertices on one of raw_segs, from end to end
	std::vector<HalfEdge> edges;
	std::vector<SubTri> tris;
	std::deque<uint32_t> flip_q;      // the edges that still cross the constraint to recover
};

// A triangulation in the making, seen in the projection (u, v) where it is counter-clockwise.
struct SloanMesh {
	SloanScratch& s;
	const std::vector<ExactPoint>& points;
	const int u, v;

	int orient(uint32_t a, uint32_t b, uint32_t c) const {
		return orient2d_hom(points[a], points[b], points[c], u, v);
	}
	uint32_t from(uint32_t h) const { return s.edges[h].from; }
	uint32_t to(uint32_t h) const { return s.edges[h ^ 1].from; }
	uint32_t next(uint32_t h) const { return s.edges[h].next; }
	bool inner(uint32_t h) const { return next(h) != kNone; }
	// The corner across from h in the triangle to its left.
	uint32_t apex(uint32_t h) const { return from(next(next(h))); }

	uint32_t add_edge(uint32_t a, uint32_t b) {
		const uint32_t h = uint32_t(s.edges.size());
		s.edges.push_back({a, kNone, kNone, false});
		s.edges.push_back({b, kNone, kNone, false});
		return h;
	}
	void set_tri(uint32_t t, uint32_t h0, uint32_t h1, uint32_t h2) {
		if (t == s.tris.size()) s.tris.emplace_back();
		s.tris[t] = {h0, {}};
		const uint32_t h[3] = {h0, h1, h2};
		for (int i = 0; i < 3; ++i) {
			s.edges[h[i]].next = h[(i + 1) % 3];
			s.edges[h[i]].tri = t;
			s.tris[t].box.expand(points[from(h[i])], u, v);
		}
	}
	// Turns the edge between two triangles into the other diagonal of the quadrilateral. The
	// half-edges keep their numbers: h then goes from the apex of h ^ 1 to that of h.
	void flip(uint32_t h) {
		const uint32_t g = h ^ 1, h1 = next(h), h2 = next(h1), g1 = next(g), g2 = next(g1);
		s.edges[h].from = from(g2);
		s.edges[g].from = from(h2);
		set_tri(s.edges[h].tri, h, h2, g1);
		set_tri(s.edges[g].tri, g, g2, h1);
	}

	// Adds a vertex, and connects it to the corners of the triangle that has it.
	void insert(uint32_t p) {
		for (uint32_t t = 0; t < s.tris.size(); ++t) {
			if (s.tris[t].edge == kNone || s.tris[t].box.misses(points[p], u, v)) continue;
			const uint32_t h0 = s.tris[t].edge, h1 = next(h0), h[3] = {h0, h1, next(h1)};
			int side[3];
			for (int i = 0; i < 3; ++i) side[i] = orient(from(h[i]), to(h[i]), p);
			if (std::min({side[0], side[1], side[2]}) < 0) continue;
			if (side[0] + side[1] + side[2] < 2) throw std::invalid_argument("a point has two indices");
			uint32_t spoke[3];
			for (int i = 0; i < 3; ++i) spoke[i] = add_edge(from(h[i]), p);
			for (int i = 0; i < 3; ++i)
				set_tri(i ? uint32_t(s.tris.size()) : t, h[i], spoke[(i + 1) % 3], spoke[i] ^ 1);
			// If p is on an edge, the triangle there is flat: flip that edge, or drop it at the rim.
			for (uint32_t e : {side[0] ? kNone : h[0], side[1] ? kNone : h[1], side[2] ? kNone : h[2]}) {
				if (e == kNone) continue;
				if (inner(e ^ 1)) {
					flip(e);
					continue;
				}
				s.tris[s.edges[e].tri] = {kNone, {}};
				for (uint32_t gone : {next(next(e)), next(e), e}) s.edges[gone].next = kNone;
				s.edges[e].from = s.edges[e ^ 1].from = kNone;
			}
			return;
		}
		throw std::invalid_argument("a point is outside of its triangle");
	}

	// Makes ab an edge, after Sloan (1993): the edges across it are flipped in turn, where they are
	// the diagonal of a strictly convex quadrilateral, until none is left. No vertex may be on ab.
	void recover(uint32_t a, uint32_t b) {
		uint32_t across = kNone;
		for (uint32_t h = 0; h < s.edges.size(); ++h) {
			if (from(h) != a) continue;
			if (to(h) == b) return fix(h);
			if (inner(h) && orient(a, b, to(h)) < 0 && orient(a, b, apex(h)) > 0) across = next(h);
		}
		s.flip_q.clear();
		for (uint32_t r = kNone; r != b;) {  // across goes from the right of ab to the left
			if (across == kNone || !inner(across ^ 1) || s.edges[across].fixed)
				throw std::invalid_argument("constraints cross or leave their triangle");
			s.flip_q.push_back(across);
			r = apex(across ^ 1);
			across = next(across ^ 1);
			if (orient(a, b, r) < 0) across = next(across);
		}
		// A flip that leaves ab crossed might be undone later. There is always a sequence of flips
		// that ends, so skipping some of these at random finds one if taking turns did not.
		const size_t patience = s.flip_q.size() * s.flip_q.size();
		uint32_t h = kNone, roll = 1;
		for (size_t step = 0; !s.flip_q.empty(); ++step) {
			h = s.flip_q.front();
			s.flip_q.pop_front();
			const uint32_t c = apex(h), d = apex(h ^ 1);
			const bool crosses = orient(a, b, c) * orient(a, b, d) < 0;
			const bool skip = crosses && step > patience && (roll = roll * 69069 + 1) >> 31;
			const bool flips = !skip && orient(c, d, from(h)) * orient(c, d, to(h)) < 0;
			if (flips) flip(h);
			if (crosses || !flips) s.flip_q.push_back(h);
		}
		fix(h);  // the last flip made ab
	}
	void fix(uint32_t h) { s.edges[h].fixed = s.edges[h ^ 1].fixed = true; }
};

// Appends to out a triangulation of tri, with its orientation, that has all vertices and segments
// of cuts. Segments are split at the vertices on them, and the pieces are appended to barriers by
// uedge_key: these are the edges that a patch of the surface must not extend across.
// All of cuts must be in the closed triangle, and segments may meet only in vertices.
inline void triangulate_active_triangle_v3(const Face& tri, const OrigPlane& plane,
										   const std::vector<ExactPoint>& points,
										   const TriConstraints& cuts, SloanScratch& s,
										   std::vector<Face>& out, std::vector<uint64_t>& barriers) {
	const int u = plane.proj_u, v = plane.proj_v;
	auto tidy = [](auto& list) {
		std::sort(list.begin(), list.end());
		list.erase(std::unique(list.begin(), list.end()), list.end());
	};
	s.verts = cuts.verts;
	s.raw_segs.clear();
	for (const auto& [a, b] : cuts.segs) {
		s.verts.insert(s.verts.end(), {a, b});
		if (a != b) s.raw_segs.push_back(std::minmax(a, b));
	}
	tidy(s.verts);
	tidy(s.raw_segs);
	std::erase_if(s.verts, [&](uint32_t x) { return x == tri[0] || x == tri[1] || x == tri[2]; });

	// No corner is inside a segment, so only the other vertices can split one.
	s.segs.clear();
	for (const auto& [a, b] : s.raw_segs) {
		const ExactPoint &p = points[a], &q = points[b];
		Box2 box;
		box.expand(p, u, v);
		box.expand(q, u, v);
		s.on_seg.assign(1, a);
		for (uint32_t x : s.verts)
			if (x != a && x != b && !box.misses(points[x], u, v) &&
				!orient2d_hom(p, q, points[x], u, v) && strictly_between_2d(p, q, points[x], u, v))
				s.on_seg.push_back(x);
		const int ahead = compare_2d(p, q, u, v);
		std::sort(s.on_seg.begin() + 1, s.on_seg.end(), [&](uint32_t x, uint32_t y) {
			return compare_2d(points[x], points[y], u, v) == ahead;
		});
		s.on_seg.push_back(b);
		for (size_t i = 1; i < s.on_seg.size(); ++i)
			s.segs.push_back(std::minmax(s.on_seg[i - 1], s.on_seg[i]));
	}
	tidy(s.segs);  // segments may overlap

	SloanMesh mesh{s, points, u, v};
	s.edges.clear();
	s.tris.clear();
	for (int i = 0; i < 3; ++i) mesh.add_edge(tri[i], tri[(i + 1) % 3]);
	mesh.set_tri(0, 0, 2, 4);
	for (uint32_t x : s.verts) mesh.insert(x);
	for (const auto& [a, b] : s.segs) {
		mesh.recover(a, b);
		barriers.push_back(uedge_key(a, b));
	}
	for (const SloanScratch::SubTri& t : s.tris)
		if (t.edge != kNone) out.push_back({mesh.from(t.edge), mesh.to(t.edge), mesh.apex(t.edge)});
}

// ---------------------------------------------------------------------------------------------
// Stitching

// Half-edge h goes from corner h % 3 of face h / 3 to the next corner. It also stands for the
// corner where it starts.
constexpr uint32_t next_half(uint32_t h) { return h % 3 == 2 ? h - 2 : h + 1; }
constexpr uint32_t prev_half(uint32_t h) { return h % 3 ? h - 1 : h + 2; }

// A triangle of the result, by point index, with its outward normal (of any length).
struct KeptTri {
	Face v;
	Vec3i n;
};

// The same in 16 bytes. Instead of the normal it has the triangle of the operands that it is from,
// and if it is reversed: v is in the order of the result, but the source has the opposite normal.
struct CompactKept {
	static constexpr uint32_t kReversed = 1u << 31;
	uint32_t v[3];
	uint32_t flags_word;

	uint32_t source() const { return flags_word & ~kReversed; }
	bool reversed() const { return flags_word & kReversed; }
};
static_assert(sizeof(CompactKept) == 16);

// The sign of (m x n) * (q - p): 1 if the turn from m to n by less than a half is
// counter-clockwise as seen from q towards p. m and n must be below 2^56.
constexpr int dihedral_cross_sign(const Vec3i& m, const Vec3i& n, const ExactPoint& p,
								  const ExactPoint& q) {
	double at = 0, size = 0;
	for (int i = 0; i < 3; ++i) {
		const int j = (i + 1) % 3, k = (i + 2) % 3;
		const double x = double(m[j]) * double(n[k]), y = double(m[k]) * double(n[j]);
		at += (x - y) * (q.d[i] - p.d[i]);
		size += (std::abs(x) + std::abs(y)) * (std::abs(q.d[i]) + std::abs(p.d[i]));
	}
	// Any term is off by less than 16 roundings of 2^-53.
	if (std::abs(at) > 0x1p-48 * size) return sign_of(at);
	Int512 sum{};
	for (int i = 0; i < 3; ++i) {
		const int j = (i + 1) % 3, k = (i + 2) % 3;
		sum += mul_256_i128_to_512(minor_exact(q.c[i], p.w, p.c[i], q.w),
								   i128(m[j]) * n[k] - i128(m[k]) * n[j]);
	}
	return sum.sign();
}

// Appends p in the coordinates of the caller. Adding 0.0 turns -0.0 into 0.0.
inline void push_scaled(TriMesh& out, const ExactPoint& p, double inv_scale) {
	out.verts.push_back({p.d[0] * inv_scale + 0.0, p.d[1] * inv_scale + 0.0,
						 p.d[2] * inv_scale + 0.0});
}

// Pairs the half-edges on the edge pq, p < q, so that each pair bounds one wedge of the solid.
// Throws if the surface is open, folded or crosses itself there.
inline void pair_half_edges(const std::vector<KeptTri>& kept, const ExactPoint& p,
							const ExactPoint& q, std::vector<uint32_t>& uses,
							std::vector<uint32_t>& mate) {
	auto forward = [&](uint32_t h) { return kept[h / 3].v[h % 3] < kept[h / 3].v[next_half(h) % 3]; };
	if (uses.size() > 2) {
		// Turned a quarter around pq, this vector points from the edge into the face.
		auto arm = [&](uint32_t h) {
			const Vec3i& n = kept[h / 3].n;
			return forward(h) ? n : sub3i({0, 0, 0}, n);
		};
		// Which part of a full turn from the first face: 0 none, 1 less than a half, 2 a half, 3 more.
		const Vec3i first = arm(uses[0]);
		auto part = [&](const Vec3i& n) {
			const int turn = dihedral_cross_sign(first, n, p, q);
			return turn ? 2 - turn : dot3i_128(first, n) > 0 ? 0 : 2;
		};
		auto before = [&](uint32_t g, uint32_t h) {
			const Vec3i m = arm(g), n = arm(h);
			const int i = part(m), j = part(n);
			return i != j ? i < j : dihedral_cross_sign(m, n, p, q) > 0;
		};
		std::sort(uses.begin(), uses.end(), before);
		for (size_t i = 1; i < uses.size(); ++i)
			if (!before(uses[i - 1], uses[i])) throw std::runtime_error("faces of the result overlap");
	}
	// The solid is ahead of a backward face, in the sense of the turn, and behind a forward one.
	if (forward(uses[0])) std::rotate(uses.begin(), uses.begin() + 1, uses.end());
	for (size_t i = 0; i < uses.size(); ++i)
		if (uses.size() % 2 || forward(uses[i]) != (i % 2 == 1))
			throw std::runtime_error("the surface of the result is not closed");
	for (size_t i = 0; i < uses.size(); i += 2) mate[uses[i]] = uses[i + 1], mate[uses[i + 1]] = uses[i];
}

// Numbers the vertices of the result so that it is a manifold. Where sheets of the surface only
// touch, along an edge or in a vertex, each gets vertices of its own.
inline TriMesh stitch_and_split_contacts(const std::vector<KeptTri>& kept,
										 const std::vector<ExactPoint>& points, double inv_scale,
										 EngineStats& stats) {
	if (kept.size() >= kNone / 3) throw std::length_error("too many faces to stitch");
	const uint32_t n = uint32_t(3 * kept.size());
	auto point = [&](uint32_t h) { return kept[h / 3].v[h % 3]; };
	std::unordered_map<uint64_t, std::vector<uint32_t>> around;
	for (uint32_t h = 0; h < n; ++h) around[uedge_key(point(h), point(next_half(h)))].push_back(h);
	std::vector<uint32_t> mate(n);
	for (auto& [key, uses] : around)  // in any order, as they do not affect each other
		pair_half_edges(kept, points[key >> 32], points[uint32_t(key)], uses, mate);

	// Corners that meet at paired half-edges are one vertex. The first of them represents it.
	std::vector<uint32_t> up(n);
	std::iota(up.begin(), up.end(), 0u);
	auto find = [&](uint32_t h) {
		while (up[h] != h) h = up[h] = up[up[h]];
		return h;
	};
	for (uint32_t h = 0; h < n; ++h) {
		const uint32_t a = find(h), b = find(next_half(mate[h]));
		up[std::max(a, b)] = std::min(a, b);
	}
	TriMesh out;
	std::vector<uint32_t> number(n);
	std::vector<uint8_t> seen(points.size());
	for (uint32_t h = 0; h < n; ++h) {
		if (const uint32_t first = find(h); first != h) {
			number[h] = number[first];
			continue;
		}
		number[h] = uint32_t(out.verts.size());
		push_scaled(out, points[point(h)], inv_scale);
		if (seen[point(h)]) ++stats.contacts_split;
		seen[point(h)] = 1;
	}

	// Sheets that touch along an edge and join again at both of its ends still share it. There each
	// pair of half-edges gets a vertex of its own in the middle, and their faces are split.
	FlatEdgeTable ends;
	ends.reserve(n / 2);
	for (uint32_t h = 0; h < n; ++h) ends.add(number[h], number[next_half(h)], h);
	std::vector<uint32_t> middle(n, kNone);
	for (uint32_t h = 0; h < n; ++h) {
		const uint32_t a = number[h], b = number[next_half(h)];
		if (h > mate[h] || ends.find(a, b)->count == 2) continue;
		middle[h] = middle[mate[h]] = uint32_t(out.verts.size());
		const auto p = out.verts[a], q = out.verts[b];
		out.verts.push_back({(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2});
		++stats.contacts_split;
	}
	out.faces.reserve(kept.size());
	for (uint32_t t = 0; t < n; t += 3) {
		uint32_t ring[6];
		int size = 0, hub = 0;  // the fan starts at a middle, if any, so that no triangle is flat
		for (uint32_t h = t; h < t + 3; ++h) {
			ring[size++] = number[h];
			if (middle[h] != kNone) hub = size, ring[size++] = middle[h];
		}
		for (int i = 1; i < size - 1; ++i)
			out.faces.push_back({ring[hub], ring[(hub + i) % size], ring[(hub + i + 1) % size]});
	}
	return out;
}

// The same for compact triangles, in linear time and with little memory if no sheets touch.
//
// active_vert_flag tells, per point, if surfaces may touch there: it must be set for all but those
// vertices of one operand that keep all their faces. Only faces at active points are looked at.
// normal_of(source) is the outward normal of a triangle of the operands. It is called only if there
// are contacts to split.
template <class NormalOf>
TriMesh stitch_and_split_contacts_v5(const std::vector<CompactKept>& kept,
									 const std::vector<ExactPoint>& points,
									 const std::vector<uint8_t>& active_vert_flag,
									 const NormalOf& normal_of, double inv_scale,
									 EngineStats& stats) {
	if (kept.size() >= kNone / 3) throw std::length_error("too many faces to stitch");
	auto point = [&](uint32_t h) { return kept[h / 3].v[h % 3]; };
	std::vector<uint32_t> act_faces;
	for (uint32_t f = 0; f < kept.size(); ++f) {
		const auto& v = kept[f].v;
		if (active_vert_flag[v[0]] | active_vert_flag[v[1]] | active_vert_flag[v[2]])
			act_faces.push_back(f);
	}
	bool need_split = false;
	FlatEdgeTable edges;
	edges.reserve(2 * act_faces.size());
	for (uint32_t f : act_faces)
		for (uint32_t h = 3 * f; h < 3 * f + 3; ++h)
			need_split |= edges.add(point(h), point(next_half(h)), h).count > 2;

	if (!need_split && !act_faces.empty()) {
		// The faces at an active vertex must be a single closed fan. Count them, then walk around.
		std::vector<uint32_t> v_deg(points.size()), v_seed(points.size()), touched;
		for (uint32_t f : act_faces)
			for (uint32_t h = 3 * f; h < 3 * f + 3; ++h) {
				const uint32_t v = point(h);
				if (active_vert_flag[v] && !v_deg[v]++) v_seed[v] = h, touched.push_back(v);
			}
		for (uint32_t v : touched) {
			uint32_t h = v_seed[v], steps = 0;
			do {
				const uint32_t in = prev_half(h);
				const EdgeSlot* e = edges.find(point(in), v);
				if (e->count != 2) break;  // open, which the splitter reports
				h = e->use[e->use[0] == in];
			} while (point(h) == v && ++steps < v_deg[v] && h != v_seed[v]);
			if (steps != v_deg[v] || h != v_seed[v]) {
				need_split = true;
				break;
			}
		}
	}
	if (need_split) {
		std::vector<KeptTri> full;
		full.reserve(kept.size());
		for (const CompactKept& t : kept) {
			const Vec3i n = normal_of(t.source());
			full.push_back({{t.v[0], t.v[1], t.v[2]}, t.reversed() ? sub3i({0, 0, 0}, n) : n});
		}
		return stitch_and_split_contacts(full, points, inv_scale, stats);
	}

	// Each point is one vertex, in the order of first use.
	TriMesh out;
	out.verts.reserve(kept.size() / 2 + 2);  // exact for a sphere
	out.faces.reserve(kept.size());
	std::vector<uint32_t> remap(points.size(), kNone);
	for (const CompactKept& t : kept) {
		Face face;
		for (int i = 0; i < 3; ++i) {
			uint32_t& to = remap[t.v[i]];
			if (to == kNone) {
				to = uint32_t(out.verts.size());
				push_scaled(out, points[t.v[i]], inv_scale);
			}
			face[i] = to;
		}
		out.faces.push_back(face);
	}
	return out;
}

}
