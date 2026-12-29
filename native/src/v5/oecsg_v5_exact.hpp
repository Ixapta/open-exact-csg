// Fixed-width exact arithmetic, planes and filtered predicates of the v5 engine.
//
// Domain: original coordinates are integers with |c| <= 2^26. Then
//   edge vectors                 < 2^28
//   plane normals                < 2^56   (int64_t)
//   plane offsets and sides      < 2^85   (i128)
//   homogeneous point weights    < 2^85   (i128)
//   homogeneous coordinates      < 2^112  (i128)
//   products of two of the above < 2^224  (Int256)
//   3x3 determinants             < 2^312  (Int512)
// so nothing below can overflow. Every filter compares a double against a bound on its own
// rounding error and leaves the decision to integers when the sign is not certain.
//
// This header stands alone. It must not share a translation unit with ../oecsg_exact.hpp, which
// defines some of the same names.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace oecsg {

using i128 = __int128_t;
using u128 = __uint128_t;

// ---------------------------------------------------------------------------------------------
// 64-bit and 128-bit integers

template <class T>
constexpr int sign_of(T x) {
	return (x > 0) - (x < 0);
}

// Also right for the least i128, whose magnitude only u128 can hold.
constexpr u128 u128_abs(i128 x) { return x < 0 ? -u128(x) : u128(x); }

// Trailing zero bits; 128 for zero.
constexpr int u128_ctz(u128 x) {
	const uint64_t lo = uint64_t(x), hi = uint64_t(x >> 64);
	if (lo) return __builtin_ctzll(lo);
	return hi ? 64 + __builtin_ctzll(hi) : 128;
}

// Stein's binary GCD, without a division. gcd(0, x) = x.
constexpr uint64_t u64_gcd(uint64_t a, uint64_t b) {
	if (!a) return b;
	if (!b) return a;
	const int shift = __builtin_ctzll(a | b);
	a >>= __builtin_ctzll(a);
	do {
		b >>= __builtin_ctzll(b);
		if (a > b) std::swap(a, b);
		b -= a;
	} while (b);
	return a << shift;
}

// The same, which goes on in 64 bits as soon as both numbers fit.
constexpr u128 u128_gcd(u128 a, u128 b) {
	if (!a) return b;
	if (!b) return a;
	const int shift = u128_ctz(a | b);
	a >>= u128_ctz(a);
	b >>= u128_ctz(b);
	while ((a | b) >> 64) {  // both are odd here
		if (a > b) std::swap(a, b);
		b -= a;
		if (!b) return a << shift;
		b >>= u128_ctz(b);
	}
	return u128(u64_gcd(uint64_t(a), uint64_t(b))) << shift;
}

// a / d for a divisor d > 0 of a. Avoids the 128-bit division where it can.
constexpr i128 i128_div_exact(i128 a, i128 d) {
	if (d == 1) return a;
	if (a == int64_t(a) && d == int64_t(d)) return int64_t(a) / int64_t(d);
	return a / d;
}

// ---------------------------------------------------------------------------------------------
// Wider integers

// Two's complement in N limbs, the least significant first. Arithmetic is modulo 2^(64 N).
template <int N>
struct SignedInt {
	static_assert(N >= 2);
	uint64_t limb[N];

	static constexpr SignedInt from_i128(i128 x) {
		SignedInt r{};
		r.limb[0] = uint64_t(x);
		r.limb[1] = uint64_t(x >> 64);
		for (int i = 2; i < N; ++i) r.limb[i] = x < 0 ? ~uint64_t(0) : 0;
		return r;
	}
	static constexpr SignedInt from_i64(int64_t x) { return from_i128(x); }

	constexpr bool is_neg() const { return limb[N - 1] >> 63; }
	constexpr bool is_zero() const {
		uint64_t any = 0;
		for (uint64_t x : limb) any |= x;
		return !any;
	}
	constexpr int sign() const { return is_neg() ? -1 : !is_zero(); }

	constexpr SignedInt& operator+=(const SignedInt& o) {
		u128 carry = 0;
		for (int i = 0; i < N; ++i) {
			carry += u128(limb[i]) + o.limb[i];
			limb[i] = uint64_t(carry);
			carry >>= 64;
		}
		return *this;
	}
	constexpr SignedInt& operator-=(const SignedInt& o) {
		uint64_t borrow = 0;
		for (int i = 0; i < N; ++i) {
			const u128 x = u128(limb[i]) - o.limb[i] - borrow;
			limb[i] = uint64_t(x);
			borrow = uint64_t(x >> 64) & 1;
		}
		return *this;
	}
	constexpr SignedInt operator-() const {
		SignedInt r{};
		return r -= *this;
	}
	constexpr SignedInt operator+(const SignedInt& o) const {
		SignedInt r = *this;
		return r += o;
	}
	constexpr SignedInt operator-(const SignedInt& o) const {
		SignedInt r = *this;
		return r -= o;
	}
	constexpr SignedInt operator*(const SignedInt& o) const {
		SignedInt r{};
		for (int i = 0; i < N; ++i) {
			u128 carry = 0;
			for (int j = 0; i + j < N; ++j) {
				carry += u128(limb[i]) * o.limb[j] + r.limb[i + j];
				r.limb[i + j] = uint64_t(carry);
				carry >>= 64;
			}
		}
		return r;
	}
	constexpr bool operator==(const SignedInt&) const = default;
};

using Int256 = SignedInt<4>;
using Int512 = SignedInt<8>;

// The full product, from four 64-bit multiplications.
constexpr Int256 mul_i128_to_256(i128 a, i128 b) {
	const uint64_t a0 = uint64_t(a), a1 = uint64_t(a >> 64);
	const uint64_t b0 = uint64_t(b), b1 = uint64_t(b >> 64);
	const u128 low = u128(a0) * b0, left = u128(a0) * b1, right = u128(a1) * b0;
	const u128 mid = (low >> 64) + uint64_t(left) + uint64_t(right);
	u128 high = u128(a1) * b1 + (left >> 64) + (right >> 64) + (mid >> 64);
	// The limbs of a negative number stand for 2^128 more than it.
	if (a < 0) high -= u128(b);
	if (b < 0) high -= u128(a);
	return {{uint64_t(low), uint64_t(mid), uint64_t(high), uint64_t(high >> 64)}};
}

constexpr Int512 widen_256_to_512(const Int256& a) {
	Int512 r{};
	for (int i = 0; i < 4; ++i) r.limb[i] = a.limb[i];
	for (int i = 4; i < 8; ++i) r.limb[i] = a.is_neg() ? ~uint64_t(0) : 0;
	return r;
}

// The full product, by magnitudes.
template <int A, int B>
constexpr Int512 mul_wide(const SignedInt<A>& a, const SignedInt<B>& b) {
	static_assert(A + B <= 8);
	const SignedInt<A> x = a.is_neg() ? -a : a;
	const SignedInt<B> y = b.is_neg() ? -b : b;
	Int512 r{};
	for (int i = 0; i < A; ++i) {
		u128 carry = 0;
		for (int j = 0; j < B; ++j) {
			carry += u128(x.limb[i]) * y.limb[j] + r.limb[i + j];
			r.limb[i + j] = uint64_t(carry);
			carry >>= 64;
		}
		r.limb[i + B] = uint64_t(carry);
	}
	return a.is_neg() != b.is_neg() ? -r : r;
}

constexpr Int512 mul_256_i128_to_512(const Int256& a, i128 b) {
	if (b == 1) return widen_256_to_512(a);  // the weight of every original vertex
	return mul_wide(a, SignedInt<2>::from_i128(b));
}

constexpr Int512 mul_256_256_to_512(const Int256& a, const Int256& b) { return mul_wide(a, b); }

// ---------------------------------------------------------------------------------------------
// Vectors and points

struct Vec3i {
	int64_t x, y, z;

	constexpr int64_t operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
	constexpr bool operator==(const Vec3i&) const = default;
};

constexpr Vec3i sub3i(const Vec3i& a, const Vec3i& b) {
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}

constexpr Vec3i cross3i(const Vec3i& a, const Vec3i& b) {
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

constexpr i128 dot3i_128(const Vec3i& a, const Vec3i& b) {
	return i128(a.x) * b.x + i128(a.y) * b.y + i128(a.z) * b.z;
}

// The point c / w in lowest terms with w > 0, so that equal points have equal members.
// d is c / w after three roundings: its relative error is below 2^-51, and it is exact if w == 1.
struct ExactPoint {
	i128 c[3];
	i128 w;
	double d[3];

	constexpr bool operator==(const ExactPoint& o) const {
		return c[0] == o.c[0] && c[1] == o.c[1] && c[2] == o.c[2] && w == o.w;
	}

	// For numbers that are in lowest terms already, with w > 0.
	static constexpr ExactPoint from_reduced(i128 x, i128 y, i128 z, i128 w) {
		const double by = double(w);
		return {{x, y, z}, w, {double(x) / by, double(y) / by, double(z) / by}};
	}
	static constexpr ExactPoint from_int(const Vec3i& p) {
		return {{p.x, p.y, p.z}, 1, {double(p.x), double(p.y), double(p.z)}};
	}
	// For any w != 0.
	static constexpr ExactPoint from_hom(i128 x, i128 y, i128 z, i128 w) {
		if (w < 0) x = -x, y = -y, z = -z, w = -w;
		u128 g = u128(w);
		for (i128 v : {x, y, z})
			if (g != 1) g = u128_gcd(g, u128_abs(v));
		const i128 by = i128(g);
		return from_reduced(i128_div_exact(x, by), i128_div_exact(y, by), i128_div_exact(z, by),
							i128_div_exact(w, by));
	}
};

// What identifies a point, for hash tables.
struct ExactPointKey {
	i128 x, y, z, w;

	static constexpr ExactPointKey of(const ExactPoint& p) { return {p.c[0], p.c[1], p.c[2], p.w}; }
	constexpr bool operator==(const ExactPointKey& o) const {
		return x == o.x && y == o.y && z == o.z && w == o.w;
	}
};

struct ExactPointKeyHash {
	// The 64-bit finalizer of Murmur3, a bijection that spreads every bit.
	static constexpr uint64_t mix64(uint64_t h) {
		h ^= h >> 33;
		h *= 0xff51afd7ed558ccdULL;
		h ^= h >> 33;
		h *= 0xc4ceb9fe1a85ec53ULL;
		return h ^ (h >> 33);
	}
	// The odd increment is that of splitmix64. It keeps zeros from hashing to the seed.
	static constexpr uint64_t hash128(i128 v, uint64_t seed) {
		constexpr uint64_t step = 0x9e3779b97f4a7c15ULL;
		const uint64_t low = mix64((seed + step) ^ uint64_t(v));
		return mix64((low + step) ^ uint64_t(v >> 64));
	}
	constexpr size_t operator()(const ExactPointKey& k) const {
		return size_t(hash128(k.w, hash128(k.z, hash128(k.y, hash128(k.x, 0)))));
	}
};

// ---------------------------------------------------------------------------------------------
// Planes

// w (n * x - d) at the point x = c / w.
constexpr Int256 linear_hom_exact(const Vec3i& n, i128 d, const ExactPoint& x) {
	Int256 sum = mul_i128_to_256(n.x, x.c[0]);
	sum += mul_i128_to_256(n.y, x.c[1]);
	sum += mul_i128_to_256(n.z, x.c[2]);
	return sum -= mul_i128_to_256(d, x.w);
}

// The plane n * x = d of a triangle. n points to where the triangle is counter-clockwise from.
struct OrigPlane {
	Vec3i n;
	i128 d;
	double nd[3], dd;    // n and d, rounded
	int dom_axis;        // of the largest component of n
	int proj_u, proj_v;  // the other two, such that the projection keeps the triangle
	                     // counter-clockwise

	static constexpr OrigPlane from_tri(const Vec3i& a, const Vec3i& b, const Vec3i& c) {
		const Vec3i n = cross3i(sub3i(b, a), sub3i(c, a));
		const i128 d = dot3i_128(n, a);
		int k = 0;
		for (int i : {1, 2})
			if (u128_abs(n[i]) > u128_abs(n[k])) k = i;
		int u = (k + 1) % 3, v = (k + 2) % 3;
		if (n[k] < 0) std::swap(u, v);
		return {n, d, {double(n.x), double(n.y), double(n.z)}, double(d), k, u, v};
	}

	// n * p - d.
	constexpr i128 eval_orig_exact(const Vec3i& p) const { return dot3i_128(n, p) - d; }

	// The side of p: 1 where n points to, 0 on the plane, -1 behind it.
	constexpr int side_orig(const Vec3i& p) const {
		const double x = nd[0] * double(p.x), y = nd[1] * double(p.y), z = nd[2] * double(p.z);
		const double at = x + y + z - dd;
		// Any term goes through at most 5 roundings of 2^-53.
		const double size = std::abs(x) + std::abs(y) + std::abs(z) + std::abs(dd);
		if (std::abs(at) > 0x1p-50 * size) return sign_of(at);
		return sign_of(eval_orig_exact(p));
	}

	// w (n * x - d) at the point x = c / w. It has the sign of the side of x, as w > 0.
	constexpr Int256 eval_hom_exact(const ExactPoint& x) const { return linear_hom_exact(n, d, x); }
};

// ---------------------------------------------------------------------------------------------
// Predicates. u and v are the axes of a projection, such as proj_u and proj_v of a plane.

// The sign of p - q along an axis.
constexpr int compare_coord(const ExactPoint& p, const ExactPoint& q, int axis) {
	const double a = p.d[axis], b = q.d[axis], gap = a - b;
	if (std::abs(gap) > 0x1p-50 * (std::abs(a) + std::abs(b))) return sign_of(gap);
	if (p.w == q.w) return sign_of(p.c[axis] - q.c[axis]);
	return (mul_i128_to_256(p.c[axis], q.w) - mul_i128_to_256(q.c[axis], p.w)).sign();
}

// Lexicographic order by u, then v.
constexpr int compare_2d(const ExactPoint& p, const ExactPoint& q, int u, int v) {
	const int first = compare_coord(p, q, u);
	return first ? first : compare_coord(p, q, v);
}

// a b - c d.
constexpr Int256 minor_exact(i128 a, i128 b, i128 c, i128 d) {
	return mul_i128_to_256(a, b) -= mul_i128_to_256(c, d);
}

// Orientation of the projected triangle pqr: 1 if counter-clockwise, 0 if flat.
constexpr int orient2d_hom(const ExactPoint& p, const ExactPoint& q, const ExactPoint& r, int u,
						   int v) {
	const double ax = q.d[u] - p.d[u], ay = q.d[v] - p.d[v];
	const double bx = r.d[u] - p.d[u], by = r.d[v] - p.d[v];
	const double det = ax * by - ay * bx;
	// No u coordinate exceeds mu, so ax and bx are off by less than 1.3 * 2^-50 mu; likewise for v.
	const double mu = std::abs(p.d[u]) + std::abs(q.d[u]) + std::abs(r.d[u]);
	const double mv = std::abs(p.d[v]) + std::abs(q.d[v]) + std::abs(r.d[v]);
	const double error = 0x1p-48 * (mv * (std::abs(ax) + std::abs(bx)) +
									mu * (std::abs(ay) + std::abs(by))) + 0x1p-96 * mu * mv;
	if (std::abs(det) > error) return sign_of(det);
	if (p.w == 1 && q.w == 1 && r.w == 1)
		return sign_of((q.c[u] - p.c[u]) * (r.c[v] - p.c[v]) - (q.c[v] - p.c[v]) * (r.c[u] - p.c[u]));
	// The determinant with the rows (c[u], c[v], w), expanded along w.
	Int512 sum = mul_256_i128_to_512(minor_exact(q.c[u], r.c[v], q.c[v], r.c[u]), p.w);
	sum += mul_256_i128_to_512(minor_exact(r.c[u], p.c[v], r.c[v], p.c[u]), q.w);
	sum += mul_256_i128_to_512(minor_exact(p.c[u], q.c[v], p.c[v], q.c[u]), r.w);
	return sum.sign();
}

// Orientation of abx in the projection, for original vertices a and b.
constexpr int orient2d_orig_hom(const Vec3i& a, const Vec3i& b, const ExactPoint& x, int u, int v) {
	const int64_t eu = b[u] - a[u], ev = b[v] - a[v];
	const double au = double(a[u]), av = double(a[v]), du = double(eu), dv = double(ev);
	const double det = du * (x.d[v] - av) - dv * (x.d[u] - au);
	// Only x.d and the operations round; the edge is exact.
	const double error = 0x1p-49 * (std::abs(du) * (std::abs(x.d[v]) + std::abs(av)) +
									std::abs(dv) * (std::abs(x.d[u]) + std::abs(au)));
	if (std::abs(det) > error) return sign_of(det);
	return minor_exact(eu, x.c[v] - a[v] * x.w, ev, x.c[u] - a[u] * x.w).sign();
}

// For x on the line ab of the projection: is it inside the segment, and not an end?
constexpr bool strictly_between_2d(const ExactPoint& a, const ExactPoint& b, const ExactPoint& x,
								   int u, int v) {
	return compare_2d(a, x, u, v) * compare_2d(x, b, u, v) > 0;
}

// The sign of n * m - d at the centroid m of p, q and r.
constexpr int exact_centroid_linear_sign(const Vec3i& n, i128 d, const ExactPoint& p,
										 const ExactPoint& q, const ExactPoint& r) {
	double at = -3 * double(d), size = std::abs(at);
	for (int i = 0; i < 3; ++i) {
		const double k = double(n[i]);
		at += k * (p.d[i] + q.d[i] + r.d[i]);
		size += std::abs(k) * (std::abs(p.d[i]) + std::abs(q.d[i]) + std::abs(r.d[i]));
	}
	// Any term is off by at most 4 roundings from d[i], and goes through at most 7 more.
	if (std::abs(at) > 0x1p-49 * size) return sign_of(at);
	Int512 sum = mul_256_256_to_512(linear_hom_exact(n, d, p), mul_i128_to_256(q.w, r.w));
	sum += mul_256_256_to_512(linear_hom_exact(n, d, q), mul_i128_to_256(r.w, p.w));
	sum += mul_256_256_to_512(linear_hom_exact(n, d, r), mul_i128_to_256(p.w, q.w));
	return sum.sign();
}

// ---------------------------------------------------------------------------------------------
// Constructions

// Homogeneous coordinates, not reduced, of where the line pq meets the plane pl of a triangle
// with the corner tri_a. The line must not be parallel to the plane, or the weight is 0.
constexpr std::array<i128, 4> edge_plane_hom(const Vec3i& p, const Vec3i& q, const OrigPlane& pl,
											 const Vec3i& tri_a) {
	const i128 sp = dot3i_128(pl.n, sub3i(p, tri_a)), sq = dot3i_128(pl.n, sub3i(q, tri_a));
	return {q.x * sp - p.x * sq, q.y * sp - p.y * sq, q.z * sp - p.z * sq, sp - sq};
}

constexpr ExactPoint intersect_edge_plane(const Vec3i& p, const Vec3i& q, const OrigPlane& pl,
										  const Vec3i& tri_a) {
	const auto [x, y, z, w] = edge_plane_hom(p, q, pl, tri_a);
	return ExactPoint::from_hom(x, y, z, w);
}

// Where the lines ab and pq of one plane meet. They must not be parallel in the projection.
constexpr ExactPoint intersect_coplanar_edges(const Vec3i& a, const Vec3i& b, const Vec3i& p,
											  const Vec3i& q, int u, int v) {
	const Vec3i e = sub3i(b, a), f = sub3i(q, p), g = sub3i(p, a);
	const i128 w = i128(e[u]) * f[v] - i128(e[v]) * f[u];
	const i128 t = i128(g[u]) * f[v] - i128(g[v]) * f[u];  // the point is a + (t / w) e
	return ExactPoint::from_hom(a.x * w + e.x * t, a.y * w + e.y * t, a.z * w + e.z * t, w);
}

// ExactPoint::from_hom, in 64 bits where all four magnitudes fit.
constexpr ExactPoint make_exact_point_fast(i128 x, i128 y, i128 z, i128 w) {
	const u128 ux = u128_abs(x), uy = u128_abs(y), uz = u128_abs(z), uw = u128_abs(w);
	if ((ux | uy | uz | uw) >> 64) return ExactPoint::from_hom(x, y, z, w);
	uint64_t g = uint64_t(uw);
	for (u128 m : {ux, uy, uz})
		if (g != 1) g = u64_gcd(g, uint64_t(m));
	// Magnitudes may need all 64 bits, so the signs come back after the division.
	const bool flip = w < 0;
	auto over = [&](u128 m, bool negative) {
		const i128 k = uint64_t(m) / g;
		return negative != flip ? -k : k;
	};
	return ExactPoint::from_reduced(over(ux, x < 0), over(uy, y < 0), over(uz, z < 0), over(uw, flip));
}

constexpr ExactPoint intersect_edge_plane_v3(const Vec3i& p, const Vec3i& q, const OrigPlane& pl,
											 const Vec3i& tri_a) {
	const auto [x, y, z, w] = edge_plane_hom(p, q, pl, tri_a);
	return make_exact_point_fast(x, y, z, w);
}

}
