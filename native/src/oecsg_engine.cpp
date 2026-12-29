// The C ABI on top of the v5 engine: checks and copies the arguments, and turns exceptions into
// status codes.
#include <cmath>
#include <cstdlib>
#include <new>

#include "../include/open_exact_csg_abi.h"
#include "v5/oecsg_v5_pipeline.hpp"

namespace {

constexpr uint64_t kMaxFaces = 1u << 29;  // of both operands together

void check_pointers(const oecsg_mesh_view* m) {
	if (!m || !m->verts || !m->faces) oecsg::reject(OECSG_ERR_BAD_ARG);
}

oecsg::TriMesh load(const oecsg_mesh_view& m) {
	oecsg::TriMesh mesh;
	mesh.verts.resize(m.num_verts);
	mesh.faces.resize(m.num_faces);
	for (size_t i = 0; i < 3 * size_t(m.num_verts); ++i) {
		if (!std::isfinite(m.verts[i])) oecsg::reject(OECSG_ERR_BAD_ARG);
		mesh.verts[i / 3][i % 3] = m.verts[i];
	}
	for (size_t i = 0; i < 3 * size_t(m.num_faces); ++i) {
		if (m.faces[i] >= m.num_verts) oecsg::reject(OECSG_ERR_RANGE);
		mesh.faces[i / 3][i % 3] = m.faces[i];
	}
	return mesh;
}

// The caller frees to, also after an exception. It is not null even if there are no rows.
template <class T>
void store(const std::vector<std::array<T, 3>>& rows, T*& to, uint32_t& count) {
	if (rows.size() > UINT32_MAX) oecsg::reject(OECSG_ERR_RANGE);
	to = static_cast<T*>(std::malloc(rows.size() * sizeof(rows[0]) + 1));
	if (!to) throw std::bad_alloc();
	for (size_t i = 0; i < 3 * rows.size(); ++i) to[i] = rows[i / 3][i % 3] + T{};  // no -0.0
	count = uint32_t(rows.size());
}

void run(const oecsg_mesh_view* a, const oecsg_mesh_view* b, int32_t op, int32_t threads,
		 oecsg_mesh_out& out, oecsg_stats* stats) {
	if (op < 0 || op > 3 || threads < 1 || threads > 16) oecsg::reject(OECSG_ERR_BAD_ARG);
	check_pointers(a);
	check_pointers(b);
	if (uint64_t(a->num_faces) + b->num_faces > kMaxFaces) oecsg::reject(OECSG_ERR_RANGE);
	const oecsg::TriMesh ma = load(*a), mb = load(*b);
	oecsg::EngineStats est;
	const oecsg::TriMesh mesh =
		oecsg::boolean_v5(ma, mb, static_cast<oecsg::BoolOp>(op), threads, &est);
	store(mesh.verts, out.verts, out.num_verts);
	store(mesh.faces, out.faces, out.num_faces);
	if (stats)
		*stats = {est.bvh_cand_pairs, est.true_int_pairs, est.active_tris_a, est.active_tris_b,
				  est.ray_queries, est.contacts_split, est.scale_shift};
}

}

int32_t oecsg_boolean(const oecsg_mesh_view* a, const oecsg_mesh_view* b, int32_t op,
	int32_t threads, oecsg_mesh_out* out, oecsg_stats* stats) {
	if (!out) return OECSG_ERR_BAD_ARG;
	*out = {};
	int32_t status = OECSG_OK;
	try {
		run(a, b, op, threads, *out, stats);
	} catch (const oecsg::OecsgStatusError& e) {
		status = e.code;
	} catch (const std::bad_alloc&) {
		status = OECSG_ERR_NO_MEMORY;
	} catch (const std::length_error&) {  // too many pieces for 32-bit indices
		status = OECSG_ERR_RANGE;
	} catch (...) {
		status = OECSG_ERR_INTERNAL;
	}
	if (status) oecsg_mesh_free(out);
	return status;
}

void oecsg_mesh_free(oecsg_mesh_out* mesh) {
	if (!mesh) return;
	std::free(mesh->verts);
	std::free(mesh->faces);
	*mesh = {};
}

int32_t oecsg_has_avx2(void) {
#ifdef __AVX2__
	return 1;
#else
	return 0;
#endif
}

int32_t oecsg_abi_version(void) { return 1; }
