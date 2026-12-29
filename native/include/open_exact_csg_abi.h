/* C ABI of the exact mesh boolean engine. No C++ exception crosses it. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum oecsg_op { OECSG_UNION, OECSG_INTERSECTION, OECSG_DIFFERENCE, OECSG_SYMMETRIC_DIFFERENCE };

enum oecsg_status {
	OECSG_OK,
	OECSG_ERR_BAD_ARG,    /* null pointer, unknown op, thread count, non-finite coordinate */
	OECSG_ERR_DEGENERATE, /* rounded operand is open, inside out, self-crossing or has a flat face */
	OECSG_ERR_RANGE,      /* face index out of range, or mesh too large */
	OECSG_ERR_INTERNAL,
	OECSG_ERR_NO_MEMORY
};

/* Closed mesh, counter-clockwise seen from outside. Pointers are never null, even for 0 items. */
typedef struct oecsg_mesh_view {
	const double* verts;
	uint32_t num_verts;
	const uint32_t* faces;
	uint32_t num_faces;
} oecsg_mesh_view;

typedef struct oecsg_mesh_out {
	double* verts;
	uint32_t num_verts;
	uint32_t* faces;
	uint32_t num_faces;
} oecsg_mesh_out;

typedef struct oecsg_stats {
	int64_t bvh_cand_pairs, true_int_pairs, active_tris_a, active_tris_b, ray_queries;
	int64_t contacts_split; /* vertices added to keep touching sheets apart */
	int64_t scale_shift;    /* coordinates were rounded to multiples of 2^-scale_shift */
} oecsg_stats;

/* threads is 1..16 and does not change the result. stats may be null. */
int32_t oecsg_boolean(const oecsg_mesh_view* a, const oecsg_mesh_view* b, int32_t op,
	int32_t threads, oecsg_mesh_out* out, oecsg_stats* stats);
void oecsg_mesh_free(oecsg_mesh_out* mesh);
int32_t oecsg_has_avx2(void); /* compiled for AVX2? */
int32_t oecsg_abi_version(void);

#ifdef __cplusplus
}
#endif
