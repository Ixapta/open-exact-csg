// Bounding volume hierarchy and point classification of the v5 engine.
//
// Boxes are in single precision and rounded outwards, so they may report a pair or a face too
// many, but never miss one. Exact predicates decide about the rest. Nothing here depends on the
// number of threads but the time it takes.
#pragma once

#include <atomic>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

#if defined(__SSE2__) || defined(__AVX2__)
#include <immintrin.h>
#define OECSG_V5_SSE2 1
#else
#define OECSG_V5_SSE2 0
#endif

#include "oecsg_v5_tables.hpp"

namespace oecsg {

// ---------------------------------------------------------------------------------------------
// Threads

// Calls task(i) for all i in [0, n) on up to num_threads threads, of which this is one. Waits for
// all of them, then rethrows the first exception, if any.
template <class Task>
void parallel_tasks(int num_threads, size_t n, const Task& task) {
	const size_t workers = std::min(size_t(std::max(num_threads, 1)), n);
	if (workers < 2) {
		for (size_t i = 0; i < n; ++i) task(i);
		return;
	}
	std::atomic<size_t> next{0};
	std::vector<std::exception_ptr> failed(workers);
	auto work = [&](size_t worker) {
		try {
			for (size_t i; (i = next++) < n;) task(i);
		} catch (...) {
			failed[worker] = std::current_exception();
			next = n;  // the others need not go on
		}
	};
	{
		struct Pool {
			std::vector<std::thread> threads;
			~Pool() {
				for (std::thread& t : threads) t.join();
			}
		} pool;
		pool.threads.reserve(workers - 1);
		for (size_t w = 1; w < workers; ++w) pool.threads.emplace_back(work, w);
		work(0);
	}
	for (const std::exception_ptr& e : failed)
		if (e) std::rethrow_exception(e);
}

// ---------------------------------------------------------------------------------------------
// Boxes

// The nearest floats that are not above and not below x.
inline float lo_f(double x) {
	const float f = float(x);
	return double(f) > x ? std::nextafter(f, -std::numeric_limits<float>::infinity()) : f;
}
inline float hi_f(double x) {
	const float f = float(x);
	return double(f) < x ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
}

// A closed box in half a cache line, empty at first. The fourth lanes are padding.
struct alignas(16) AABBf {
	static constexpr float kInf = std::numeric_limits<float>::infinity();
	float lo[4] = {kInf, kInf, kInf, 0};
	float hi[4] = {-kInf, -kInf, -kInf, 0};

	void expand(const Vec3i& p) {
		for (int k = 0; k < 3; ++k) {
			lo[k] = std::min(lo[k], lo_f(double(p[k])));
			hi[k] = std::max(hi[k], hi_f(double(p[k])));
		}
	}
	void expand(const AABBf& o) {
#if OECSG_V5_SSE2
		_mm_store_ps(lo, _mm_min_ps(_mm_load_ps(lo), _mm_load_ps(o.lo)));
		_mm_store_ps(hi, _mm_max_ps(_mm_load_ps(hi), _mm_load_ps(o.hi)));
#else
		for (int k = 0; k < 3; ++k) {
			lo[k] = std::min(lo[k], o.lo[k]);
			hi[k] = std::max(hi[k], o.hi[k]);
		}
#endif
	}
	// Also if they only touch.
	bool overlaps(const AABBf& o) const {
#if OECSG_V5_SSE2
		const __m128 below = _mm_cmple_ps(_mm_load_ps(lo), _mm_load_ps(o.hi));
		const __m128 above = _mm_cmple_ps(_mm_load_ps(o.lo), _mm_load_ps(hi));
		return (_mm_movemask_ps(_mm_and_ps(below, above)) & 7) == 7;
#else
		bool meet = true;
		for (int k = 0; k < 3; ++k) meet &= (lo[k] <= o.hi[k]) & (o.lo[k] <= hi[k]);
		return meet;
#endif
	}
	float extent() const { return (hi[0] - lo[0]) + (hi[1] - lo[1]) + (hi[2] - lo[2]); }
};
static_assert(sizeof(AABBf) == 32);

// May the ray o + t dir, t >= 0, meet the box? inv_dir is 1 / dir, and is not used where dir is 0.
// The box is widened by 1e-4. On coordinates up to 2^26 the rounding of o, inv_dir and the
// distances below amounts to less than 1e-6, so a ray that does meet the box always passes.
inline bool ray_hits_box(const double o[3], const double dir[3], const double inv_dir[3],
						 const AABBf& box) {
	constexpr double eps = 1e-4;
	double enter = 0, leave = std::numeric_limits<double>::infinity();
	for (int k = 0; k < 3; ++k) {
		const double lo = double(box.lo[k]) - eps - o[k], hi = double(box.hi[k]) + eps - o[k];
		if (dir[k] == 0) {
			if (lo > 0 || hi < 0) return false;
			continue;
		}
		const double s = lo * inv_dir[k], t = hi * inv_dir[k];
		enter = std::max(enter, std::min(s, t));
		leave = std::min(leave, std::max(s, t));
	}
	return enter <= leave;
}

// ---------------------------------------------------------------------------------------------
// Hierarchy

struct BVH5 {
	using Pair = std::pair<uint32_t, uint32_t>;

	struct Node {
		AABBf box;
		uint32_t left_or_first;  // the left child, or the first item of a leaf
		uint32_t right;          // the right child
		uint32_t count;          // of items in a leaf; 0 marks an inner node
		uint32_t pad;
	};
	struct Item {
		AABBf box;
		uint32_t face;
	};

	static constexpr uint32_t kLeafSize = 4;
	static constexpr uint32_t kForkSize = 4096;  // smaller subtrees are not worth a thread
	// Below this depth nodes are halved by count, which takes at most 32 levels more.
	static constexpr int kMaxMidpointDepth = 64;
	static constexpr int kMaxDepth = kMaxMidpointDepth + 32;

	std::vector<Node> nodes;  // the root is the first; some are unused
	std::vector<Item> items;  // in the order of the leaves

	void build(const std::vector<Vec3i>& verts, const std::vector<Face>& faces, int num_threads) {
		if (faces.size() >= kNone / 2) throw std::length_error("too many faces for a BVH5");
		nodes.assign(2 * faces.size(), Node{});
		items.assign(faces.size(), Item{});
		if (faces.empty()) return;
		const size_t chunks = (faces.size() + kForkSize - 1) / kForkSize;
		parallel_tasks(num_threads, chunks, [&](size_t c) {
			const size_t end = std::min(faces.size(), (c + 1) * kForkSize);
			for (size_t f = c * kForkSize; f < end; ++f) {
				items[f].face = uint32_t(f);
				for (uint32_t v : faces[f]) items[f].box.expand(verts[v]);
			}
		});
		split(0, 0, uint32_t(items.size()), 0, num_threads);
	}

	// Replaces out by the pairs (face of a, face of b) whose boxes meet, in ascending order.
	static void traverse_dual_par(const BVH5& a, const BVH5& b, int num_threads,
								  std::vector<Pair>& out) {
		out.clear();
		if (a.nodes.empty() || b.nodes.empty()) return;
		// Go down level by level until there is enough to share out.
		const size_t enough = num_threads > 1 ? 32 * size_t(num_threads) : 1;
		std::vector<Pair> front{{0, 0}};
		while (!front.empty() && front.size() < enough) {
			std::vector<Pair> below;
			for (const Pair& at : front) visit(a, b, at, below, out);
			front.swap(below);
		}
		std::vector<std::vector<Pair>> parts(front.size());
		parallel_tasks(num_threads, front.size(), [&](size_t i) {
			std::vector<Pair> stack{front[i]}, found;
			while (!stack.empty()) {
				const Pair at = stack.back();
				stack.pop_back();
				visit(a, b, at, stack, found);
			}
			parts[i] = std::move(found);
		});
		out.reserve(std::accumulate(parts.begin(), parts.end(), out.size(),
									[](size_t n, const auto& part) { return n + part.size(); }));
		for (const auto& part : parts) out.insert(out.end(), part.begin(), part.end());
		std::sort(out.begin(), out.end());  // no pair is found twice, so this order is the only one
	}

	// Calls fn(face) for each face whose box the ray o + t dir, t >= 0, may meet, until fn returns
	// false. Tells if it never did.
	template <class Fn>
	bool query_ray(const double o[3], const double dir[3], Fn&& fn) const {
		if (nodes.empty()) return true;
		const double inv_dir[3] = {1 / dir[0], 1 / dir[1], 1 / dir[2]};
		uint32_t stack[kMaxDepth + 2];  // at most one node waits per level
		int top = 0;
		stack[top++] = 0;
		while (top) {
			const Node& node = nodes[stack[--top]];
			if (!ray_hits_box(o, dir, inv_dir, node.box)) continue;
			if (!node.count) {
				stack[top++] = node.right;
				stack[top++] = node.left_or_first;
				continue;
			}
			for (uint32_t i = 0; i < node.count; ++i) {
				const Item& item = items[node.left_or_first + i];
				if (ray_hits_box(o, dir, inv_dir, item.box) && !fn(item.face)) return false;
			}
		}
		return true;
	}

private:
	// Makes nodes[at] the root of items [begin, end). A subtree of n items owns the 2 n nodes from
	// its root on, so threads need not agree on where to put theirs.
	void split(uint32_t at, uint32_t begin, uint32_t end, int depth, int num_threads) {
		AABBf box, centers;  // centers bounds lo + hi, twice the center of each box
		for (uint32_t i = begin; i < end; ++i) {
			const AABBf& b = items[i].box;
			box.expand(b);
			for (int k = 0; k < 3; ++k) {
				centers.lo[k] = std::min(centers.lo[k], b.lo[k] + b.hi[k]);
				centers.hi[k] = std::max(centers.hi[k], b.lo[k] + b.hi[k]);
			}
		}
		const uint32_t count = end - begin;
		if (count <= kLeafSize) {
			nodes[at] = {box, begin, 0, count, 0};
			return;
		}
		int axis = 0;
		for (int k : {1, 2})
			if (centers.hi[k] - centers.lo[k] > centers.hi[axis] - centers.lo[axis]) axis = k;
		uint32_t mid = begin;
		if (depth < kMaxMidpointDepth) {
			const float middle = (centers.lo[axis] + centers.hi[axis]) / 2;
			const auto first = items.begin();
			mid = uint32_t(std::partition(first + begin, first + end, [=](const Item& item) {
				return item.box.lo[axis] + item.box.hi[axis] < middle;
			}) - first);
		}
		if (mid == begin || mid == end) mid = begin + count / 2;  // the centers coincide
		const uint32_t left = at + 1, right = at + 2 * (mid - begin);
		nodes[at] = {box, left, right, 0, 0};
		const int forks = num_threads > 1 && count >= kForkSize ? 2 : 1;
		parallel_tasks(forks, 2, [&](size_t side) {
			if (side) split(right, mid, end, depth + 1, num_threads / forks);
			else split(left, begin, mid, depth + 1, num_threads - num_threads / 2 * (forks - 1));
		});
	}

	// Appends to out the pairs of faces of two leaves, or else to below what to visit next.
	static void visit(const BVH5& a, const BVH5& b, Pair at, std::vector<Pair>& below,
					  std::vector<Pair>& out) {
		const Node &x = a.nodes[at.first], &y = b.nodes[at.second];
		if (!x.box.overlaps(y.box)) return;
		if (x.count && y.count) {
			for (uint32_t i = x.left_or_first; i < x.left_or_first + x.count; ++i)
				for (uint32_t j = y.left_or_first; j < y.left_or_first + y.count; ++j)
					if (a.items[i].box.overlaps(b.items[j].box))
						out.push_back({a.items[i].face, b.items[j].face});
		} else if (y.count || (!x.count && x.box.extent() >= y.box.extent())) {
			below.push_back({x.left_or_first, at.second});
			below.push_back({x.right, at.second});
		} else {
			below.push_back({at.first, y.left_or_first});
			below.push_back({at.first, y.right});
		}
	}
};
static_assert(sizeof(BVH5::Node) == 48);

// ---------------------------------------------------------------------------------------------
// Classification

// The sign of n * (m - a) at the centroid m of p, q and r. n must be below 2^56.
constexpr int affine_centroid_dot_sign(const Vec3i& n, const Vec3i& a, const ExactPoint& p,
									   const ExactPoint& q, const ExactPoint& r) {
	double at = 0, size = 0;
	for (int i = 0; i < 3; ++i) {
		const double k = double(n[i]), o = double(a[i]);
		at += k * ((p.d[i] - o) + (q.d[i] - o) + (r.d[i] - o));
		size += std::abs(k) * (std::abs(p.d[i]) + std::abs(q.d[i]) + std::abs(r.d[i]) +
							   3 * std::abs(o));
	}
	// Any term is off by at most 4 roundings from d[i], and goes through at most 7 more.
	if (std::abs(at) > 0x1p-49 * size) return sign_of(at);
	const i128 d = dot3i_128(n, a);
	if (p.w == 1 && q.w == 1 && r.w == 1) {  // the centroid is (p + q + r) / 3
		const ExactPoint m{{p.c[0] + q.c[0] + r.c[0], p.c[1] + q.c[1] + r.c[1],
							p.c[2] + q.c[2] + r.c[2]}, 3, {}};
		return linear_hom_exact(n, d, m).sign();
	}
	return exact_centroid_linear_sign(n, d, p, q, r);
}

// Where a piece of one surface lies in the solid of the other. On its surface, the normals either
// agree or are opposite.
enum class SolidSide { OUT, IN, ON_SAME, ON_OPPOSITE };

// Classifies the centroid of the triangle pqr, whose plane has the normal n, against the closed
// surface (verts, faces) with the hierarchy bvh. If the centroid is on the surface, the triangle
// must be coplanar with the face there, as it is once the surfaces are cut along each other.
//
// Counts the faces that a ray from the centroid crosses, all exactly. A ray that meets an edge or
// runs within a face says nothing, and the next is tried: first along the axes, that of the
// largest component of n first, then along (1, k, k^2). No plane through the centroid has more
// than two of the latter, so in the end one is good.
inline SolidSide classify_centroid_in_solid_v5(const ExactPoint& p, const ExactPoint& q,
											   const ExactPoint& r, const Vec3i& n,
											   const std::vector<Vec3i>& verts,
											   const std::vector<Face>& faces, const BVH5& bvh) {
	double o[3];
	for (int i = 0; i < 3; ++i) o[i] = (p.d[i] + q.d[i] + r.d[i]) / 3;
	int axis = 0;
	for (int i : {1, 2})
		if (u128_abs(n[i]) > u128_abs(n[axis])) axis = i;
	constexpr int kRays = 4096;  // keeps the normals below within 2^54
	for (int ray = 0; ray < kRays; ++ray) {
		const int64_t k = ray - 1;  // from 2 on
		const int along = (axis + ray) % 3;
		const Vec3i dir = ray < 3 ? Vec3i{along == 0, along == 1, along == 2} : Vec3i{1, k, k * k};
		const double dir_d[3] = {double(dir.x), double(dir.y), double(dir.z)};
		SolidSide side = SolidSide::OUT;
		bool on_surface = false;
		const bool good = bvh.query_ray(o, dir_d, [&](uint32_t f) {
			const Vec3i &a = verts[faces[f][0]], &b = verts[faces[f][1]], &c = verts[faces[f][2]];
			const Vec3i ab = sub3i(b, a), bc = sub3i(c, b), ca = sub3i(a, c);
			// On which side of each edge does the line of the ray pass?
			const int s0 = affine_centroid_dot_sign(cross3i(ab, dir), a, p, q, r);
			const int s1 = affine_centroid_dot_sign(cross3i(bc, dir), b, p, q, r);
			if (s0 * s1 < 0) return true;
			const int s2 = affine_centroid_dot_sign(cross3i(ca, dir), c, p, q, r);
			if (s0 * s2 < 0 || s1 * s2 < 0) return true;  // a miss
			// The sides add up to -dir * normal, so they are all 0 only if the line is in the plane.
			const int sum = s0 + s1 + s2;
			if (!sum) return false;
			// The line meets the face, and few faces get here: only these need a normal.
			const Vec3i normal = cross3i(ab, sub3i(c, a));
			const int height = affine_centroid_dot_sign(normal, a, p, q, r);
			if (!height) {  // it does so at the centroid
				on_surface = true;
				side = dot3i_128(n, normal) > 0 ? SolidSide::ON_SAME : SolidSide::ON_OPPOSITE;
				return false;
			}
			if (height * sum < 0) return true;     // behind
			if (!s0 || !s1 || !s2) return false;  // on an edge
			side = side == SolidSide::OUT ? SolidSide::IN : SolidSide::OUT;
			return true;
		});
		if (good || on_surface) return side;
	}
	throw std::runtime_error("no ray avoids the edges of the solid");
}

}
