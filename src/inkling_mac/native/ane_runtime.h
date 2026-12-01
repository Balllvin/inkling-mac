#pragma once

#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ANE_OK = 0,
    ANE_UNAVAILABLE = 1,
    ANE_ABI = 2,
    ANE_ARGUMENT = 3,
    ANE_STAGE = 4,
    ANE_COMPILE = 5,
    ANE_LOAD = 6,
    ANE_EVALUATE = 7,
    ANE_STATE = 8,
    ANE_LAYOUT = 9,
    ANE_IO = 10,
    ANE_INTERNAL = 11
} ane_status;

typedef enum { ANE_INPUT = 0, ANE_OUTPUT = 1 } ane_direction;
typedef enum { ANE_FP16 = 0, ANE_FP32 = 1 } ane_dtype;

typedef struct ane_session ane_session;
typedef struct ane_async_queue ane_async_queue;

typedef struct {
    const char *name;
    const void *data;
    size_t bytes;
} ane_weight;

typedef struct {
    const char *mil;
    size_t bytes;
    const ane_weight *weights;
    size_t weight_count;
} ane_program;

typedef struct {
    unsigned cores;
} ane_device;

typedef struct {
    unsigned engines;
    unsigned cores;
    char architecture[64];
} ane_topology;

typedef struct {
    uint64_t compile_ns;
    uint64_t load_ns;
} ane_setup_times;

typedef struct {
    char name[128];
    ane_dtype dtype;
    size_t channels;
    size_t height;
    size_t width;
    size_t elements;
    size_t row_bytes;
    size_t plane_bytes;
    size_t batch_bytes;
} ane_tensor;

typedef struct {
    char message[512];
} ane_error;

typedef struct {
    size_t m;
    size_t n;
    size_t k;
    int transpose_lhs;
    int transpose_rhs;
} ane_matmul;

typedef struct {
    char name[128];
    size_t id;
} ane_procedure;

typedef struct {
    size_t input;
    const ane_session *source;
    size_t source_procedure;
    size_t output;
} ane_link;

typedef struct {
    uint32_t model_mask;
    int has_stats_object;
} ane_request_diagnostics;

ane_status ane_probe(ane_device *device, ane_error *error);
ane_status ane_probe_topology(ane_topology *topology, ane_error *error);
ane_status ane_preflight(const ane_program *program, ane_error *error);
ane_status ane_open(const ane_program *program, ane_session **out, ane_setup_times *times,
                    ane_error *error);
ane_status ane_open_matmul(const ane_matmul *matmul, ane_session **out, ane_setup_times *times,
                           ane_error *error);

size_t ane_procedure_count(const ane_session *session);
const ane_procedure *ane_procedure_info(const ane_session *session, size_t index);
ane_status ane_find_procedure(const ane_session *session, const char *name, size_t *index,
                              ane_error *error);
ane_status ane_select_procedure(ane_session *session, size_t index, ane_error *error);

size_t ane_count(const ane_session *session, ane_direction direction);
const ane_tensor *ane_info(const ane_session *session, ane_direction direction, size_t index);
ane_status ane_find_tensor(const ane_session *session, ane_direction direction, const char *name,
                           size_t *index, ane_error *error);

ane_status ane_write(ane_session *session, size_t index, const float *src, size_t elements,
                     ane_error *error);
ane_status ane_read(ane_session *session, size_t index, float *dst, size_t elements,
                    ane_error *error);
ane_status ane_write_f16(ane_session *session, size_t index, const uint16_t *src, size_t elements,
                         ane_error *error);
ane_status ane_read_f16(ane_session *session, size_t index, uint16_t *dst, size_t elements,
                        ane_error *error);

ane_status ane_evaluate(ane_session *session, ane_error *error);
ane_status ane_evaluate_linked(ane_session *session, const ane_link *links, size_t count,
                               ane_error *error);
ane_status ane_inspect_request(const ane_session *session, ane_request_diagnostics *out,
                               ane_error *error);
ane_status ane_close(ane_session *session, ane_error *error);

IOSurfaceRef ane_surface(const ane_session *session, ane_direction direction, size_t index);
void *ane_surface_base_ptr(const ane_session *session, ane_direction direction, size_t index);
ane_status ane_mark_input_ready(ane_session *session, size_t index, ane_error *error);
ane_status ane_mark_all_inputs_ready(ane_session *session, ane_error *error);
ane_status ane_set_queue_depth(ane_session *session, uint32_t depth, ane_error *error);
int ane_direct_eval_active(const ane_session *session);

ane_status ane_write_bf16_rowmajor_scaled(ane_session *session, size_t index, const uint16_t *bf16_sc,
                                          size_t rows_s, size_t cols_c, float *out_scale,
                                          ane_error *error);
ane_status ane_read_bf16_rowmajor_scaled(ane_session *session, size_t index, uint16_t *bf16_sc,
                                         size_t rows_s, size_t cols_c, float inv_scale,
                                         ane_error *error);
ane_status ane_read_bf16_rowmajor_add_scaled(ane_session *session, size_t index,
                                             const uint16_t *resid_bf16_sc, uint16_t *out_bf16_sc,
                                             size_t rows_s, size_t cols_c, float inv_scale,
                                             ane_error *error);

ane_async_queue *ane_async_create(void);
void ane_async_destroy(ane_async_queue *q);
ane_status ane_async_submit(ane_async_queue *q, ane_session *session);
ane_status ane_async_wait(ane_async_queue *q, ane_error *error);

size_t ane_milblob_fp16_size(size_t elements);
void ane_milblob_write_fp16(void *dst, const uint16_t *fp16_weights, size_t elements);
void ane_milblob_write_bf16_to_fp16_scaled(void *dst, const uint16_t *bf16_weights, size_t elements,
                                           float scale);

#ifdef __cplusplus
}
#endif
