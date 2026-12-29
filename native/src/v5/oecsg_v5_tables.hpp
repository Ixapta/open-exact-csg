// Shared types, flat hash tables and the clipping of coplanar edges of the v5 engine.
//
// The tables use open addressing with linear probing over a power of two of slots, at most half
// of them taken. No table allocates per item, and iteration order is never exposed, so results
// depend only on the order of the calls.
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "oecsg_v5_exact.hpp"

namespace oecsg {

constexpr uint32_t kNone = UINT32_MAX;   // no index
constexpr uint64_t kNoKey = UINT64_MAX;  // no edge has this key, as its ends would be kNone

// ---------------------------------------------------------------------------------------------
// Types of the pipeline

using Face = std::array<uint32_t, 3>;

struct TriMesh {
	std::vector<std::array<double, 3>> verts;
	std::vector<Face> faces;
};

// In the order of the C ABI.
enum class BoolOp { UNION, INTERSECTION, DIFFERENCE, SYMMETRIC_DIFFERENCE };

struct EngineStats {
	int64_t bvh_cand_pairs{}, true_int_pairs{};
	int64_t active_tris_a{}, active_tris_b{}, total_tris_a{}, total_tris_b{};
	int64_t ray_queries{};
	int64_t contacts_split{};  // vertices added to keep touching sheets apart
	int64_t scale_shift{};     // coordinates were rounded to multiples of 2^-scale_shift
};

// Wall time of each stage in milliseconds.
struct StageProfile {
	double intern_ms{}, bvh_ms{}, pairs_ms{}, intersect_ms{};
	double triangulate_ms{}, classify_ms{}, stitch_ms{};
};

// The position num / den along a segment, with den > 0. It need not be in lowest terms.
struct RatParam {
	i128 num, den;
};

// The sign of a - b.
constexpr int cmp_rat(const RatParam& a, const RatParam& b) {
	return minor_exact(a.num, b.den, b.num, a.den).sign();
}

constexpr uint64_t dedge_key(uint32_t from, uint32_t to) { return uint64_t(from) << 32 | to; }
// The same for both directions.
constexpr uint64_t uedge_key(uint32_t a, uint32_t b) {
	return a < b ? dedge_key(a, b) : dedge_key(b, a);
}

// What the triangulation of one triangle has to contain, by point index.
struct TriConstraints {
	std::vector<uint32_t> verts;
	std::vector<std::pair<uint32_t, uint32_t>> segs;
	bool coplanar{};  // with a triangle of the other operand that it overlaps

	void clear() { verts.clear(), segs.clear(), coplanar = {}; }
};

// ---------------------------------------------------------------------------------------------
// Clipping

// A point that is the original vertex orig_pid, or a new one if that is kNone. An original vertex
// has its index already, so it needs no lookup. pt is valid in both cases.
struct MaybePt {
	uint32_t orig_pid;
	ExactPoint pt;
};

// Twice the area of the projected triangle abc, positive if counter-clockwise. Below 2^56.
constexpr int64_t area2d_orig(const Vec3i& a, const Vec3i& b, const Vec3i& c, int u, int v) {
	return (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
}

// Clips the segment pq to a closed triangle of the same plane. tri must be counter-clockwise in
// the projection (u, v), as it is for proj_u and proj_v of its own plane, and p != q.
// Returns how many ends the common part has: 0 if it is empty, 1 for a point, or 2, from p to q.
// Ends at p, q or a corner of tri pass through with their index p_id, q_id or tri_ids[i].
constexpr int clip_orig_seg_to_tri_2d_v4(const Vec3i& p, const Vec3i& q, uint32_t p_id,
										 uint32_t q_id, const std::array<Vec3i, 3>& tri,
										 const Face& tri_ids, int u, int v,
										 std::array<MaybePt, 2>& out) {
	// Most coplanar edges are nowhere near: compare the bounding boxes, in integers.
	for (int k : {u, v}) {
		const auto [lo, hi] = std::minmax({tri[0][k], tri[1][k], tri[2][k]});
		if (std::max(p[k], q[k]) < lo || std::min(p[k], q[k]) > hi) return 0;
	}
	RatParam at[2] = {{0, 1}, {1, 1}};  // where the common part begins and ends
	int cut[2] = {-1, -1};              // the edges of tri that say so, if any
	for (int i = 0; i < 3; ++i) {
		const int64_t sp = area2d_orig(tri[i], tri[(i + 1) % 3], p, u, v);
		const int64_t sq = area2d_orig(tri[i], tri[(i + 1) % 3], q, u, v);
		if (sp < 0 && sq < 0) return 0;
		if (sp >= 0 && sq >= 0) continue;
		const int end = sq < 0;  // pq leaves the half-plane, or else it enters
		const RatParam t = end ? RatParam{sp, i128(sp) - sq} : RatParam{-sp, i128(sq) - sp};
		if (cmp_rat(t, at[end]) * (end ? -1 : 1) > 0) at[end] = t, cut[end] = i;
	}
	const int order = cmp_rat(at[0], at[1]);
	if (order > 0) return 0;
	const int ends = order ? 2 : 1;
	for (int end = 0; end < ends; ++end) {
		if (at[end].num == 0) {
			out[end] = {p_id, ExactPoint::from_int(p)};
		} else if (at[end].num == at[end].den) {
			out[end] = {q_id, ExactPoint::from_int(q)};
		} else {  // strictly inside pq, so an edge of tri cuts it there
			const int i = cut[end], j = (i + 1) % 3;
			if (!area2d_orig(p, q, tri[i], u, v))
				out[end] = {tri_ids[i], ExactPoint::from_int(tri[i])};
			else if (!area2d_orig(p, q, tri[j], u, v))
				out[end] = {tri_ids[j], ExactPoint::from_int(tri[j])};
			else
				out[end] = {kNone, intersect_coplanar_edges(p, q, tri[i], tri[j], u, v)};
		}
	}
	return ends;
}

// ---------------------------------------------------------------------------------------------
// Flat hash tables

constexpr uint64_t hash_u64(uint64_t x) {
	return ExactPointKeyHash::mix64(x + 0x9e3779b97f4a7c15ULL);
}

// The storage of all tables. A Slot tells if it is empty(), as it is when default constructed.
template <class Slot>
struct FlatSlots {
	std::vector<Slot> slots = std::vector<Slot>(16);
	size_t used = 0;

	size_t size() const { return used; }
	// Keeps the memory, for the next use.
	void clear() {
		std::fill(slots.begin(), slots.end(), Slot{});
		used = 0;
	}

protected:
	// Where the item is for which same(slot) holds, or else the empty slot where it belongs.
	template <class Same>
	size_t probe(uint64_t hash, Same same) const {
		const size_t mask = slots.size() - 1;
		size_t i = size_t(hash) & mask;
		while (!slots[i].empty() && !same(slots[i])) i = (i + 1) & mask;
		return i;
	}
	// Makes room for n items. hash_of(slot) is the hash its item was entered with.
	template <class HashOf>
	void grow(size_t n, HashOf hash_of) {
		size_t size = slots.size();
		while (size < 2 * n) size *= 2;
		if (size == slots.size()) return;
		std::vector<Slot> old(size);
		old.swap(slots);
		for (const Slot& s : old)
			if (!s.empty()) slots[probe(hash_of(s), [](const Slot&) { return false; })] = s;
	}
	// The slot of the item, which becomes fresh if there is none yet. Valid until the next call.
	template <class Same, class HashOf>
	Slot& enter(const Slot& fresh, uint64_t hash, Same same, HashOf hash_of) {
		grow(used + 1, hash_of);
		Slot& s = slots[probe(hash, same)];
		if (s.empty()) s = fresh, ++used;
		return s;
	}
};

// Tables whose slots have a 64-bit key, which must not be kNoKey.
template <class Slot>
struct FlatKeyed : FlatSlots<Slot> {
	void reserve(size_t n) { this->grow(n, hash_of); }
	// Null if there is none. Valid until the table changes.
	const Slot* lookup(uint64_t key) const {
		const Slot& s = this->slots[this->probe(hash_u64(key), [&](const Slot& o) {
			return o.key == key;
		})];
		return s.empty() ? nullptr : &s;
	}

protected:
	static uint64_t hash_of(const Slot& s) { return hash_u64(s.key); }
	Slot& enter_key(const Slot& fresh) {
		return this->enter(fresh, hash_of(fresh), [&](const Slot& o) { return o.key == fresh.key; },
						   hash_of);
	}
};

struct KeySlot {
	uint64_t key = kNoKey;
	bool empty() const { return key == kNoKey; }
};

struct FlatU64Set : FlatKeyed<KeySlot> {
	// Tells if the key is new.
	bool insert(uint64_t key) {
		const size_t before = used;
		enter_key({key});
		return used != before;
	}
	bool contains(uint64_t key) const { return lookup(key); }
};

struct KeyValueSlot : KeySlot {
	uint32_t value = kNone;
};

struct FlatU64U32Map : FlatKeyed<KeyValueSlot> {
	// The value of the key, which stays what it was if there is one already.
	uint32_t insert(uint64_t key, uint32_t value) { return enter_key({{key}, value}).value; }
	void assign(uint64_t key, uint32_t value) { enter_key({{key}, value}).value = value; }
	// kNone if there is none.
	uint32_t find(uint64_t key) const {
		const KeyValueSlot* s = lookup(key);
		return s ? s->value : kNone;
	}
};

// An undirected edge with the first two of its uses, such as faces or half-edges. These are all
// of them on a manifold surface; elsewhere count tells that there are more.
struct EdgeSlot : KeySlot {
	uint32_t use[2] = {kNone, kNone};
	uint32_t count = 0;
};

struct FlatEdgeTable : FlatKeyed<EdgeSlot> {
	const EdgeSlot& add(uint32_t a, uint32_t b, uint32_t use) {
		EdgeSlot& e = enter_key({{uedge_key(a, b)}});
		if (e.count < 2) e.use[e.count] = use;
		++e.count;
		return e;
	}
	const EdgeSlot* find(uint32_t a, uint32_t b) const { return lookup(uedge_key(a, b)); }
};

// Indexes a vector of points that the caller owns, and passes to every call. Slots keep a part of
// the hash, so that other points are rarely looked at, and growing does not look at any.
struct PointSlot {
	uint32_t hash = 0, id = kNone;
	bool empty() const { return id == kNone; }
};

struct FlatPointTable : FlatSlots<PointSlot> {
	void reserve(size_t n) { grow(n, hash_of); }
	// Lets intern find points[id]. Returns the index of an equal point if one is known, else id.
	uint32_t register_existing(const std::vector<ExactPoint>& points, uint32_t id) {
		return enter_point(points, points[id], id);
	}
	// The index of p, which is appended to points if it is not known.
	uint32_t intern(std::vector<ExactPoint>& points, const ExactPoint& p) {
		const uint32_t id = enter_point(points, p, uint32_t(points.size()));
		if (id == points.size()) points.push_back(p);
		return id;
	}

private:
	static uint64_t hash_of(const PointSlot& s) { return s.hash; }
	uint32_t enter_point(const std::vector<ExactPoint>& points, const ExactPoint& p, uint32_t id) {
		const uint32_t hash = uint32_t(ExactPointKeyHash{}(ExactPointKey::of(p)));
		auto same = [&](const PointSlot& s) { return s.hash == hash && points[s.id] == p; };
		return enter({hash, id}, hash, same, hash_of).id;
	}
};

// Merges equal quantized vertices, in 4 bytes per slot: 1 MiB for 100 000 vertices. As above, the
// caller owns the vertices. All of them must have come from intern.
struct IndexSlot {
	uint32_t id = kNone;
	bool empty() const { return id == kNone; }
};

struct FlatVec3iTable : FlatSlots<IndexSlot> {
	static uint64_t hash(const Vec3i& p) {
		return hash_u64(hash_u64(uint64_t(p.x) << 32 ^ uint64_t(p.y)) ^ uint64_t(p.z));
	}
	static auto by_index(const std::vector<Vec3i>& verts) {
		return [&verts](const IndexSlot& s) { return hash(verts[s.id]); };
	}
	void reserve(const std::vector<Vec3i>& verts, size_t n) { grow(n, by_index(verts)); }
	uint32_t intern(std::vector<Vec3i>& verts, const Vec3i& p) {
		auto same = [&](const IndexSlot& s) { return verts[s.id] == p; };
		const uint32_t id = enter({uint32_t(verts.size())}, hash(p), same, by_index(verts)).id;
		if (id == verts.size()) verts.push_back(p);
		return id;
	}
};

}
