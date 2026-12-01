#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t available;
    uint32_t engines;
    uint32_t cores;
    int32_t direct_eval;
    char architecture[64];
} InklingAneTopology;

typedef struct {
    int32_t k_in;
    int32_t n_out;
    int32_t seq_len;
    uintptr_t w_bf16_ptr;
    size_t w_bytes;
} InklingAneLinearSpec;

int inkling_ane_init(void);
int inkling_ane_topology(InklingAneTopology *out);
void inkling_ane_destroy(void);

int inkling_ane_register_linear(int32_t k_in, int32_t n_out, int32_t seq_len,
                                uintptr_t w_bf16_ptr, size_t w_bytes);
int inkling_ane_register_linears_batch(const InklingAneLinearSpec *specs, int32_t count,
                                       int32_t *out_handles);
void inkling_ane_release_linear(int32_t handle);

int inkling_ane_linear_bf16(int32_t handle, uintptr_t x_bf16_ptr, size_t x_bytes,
                            uintptr_t out_bf16_ptr, size_t out_bytes, int32_t seq_len);
int inkling_ane_linear_submit(int32_t handle, uintptr_t x_bf16_ptr, size_t x_bytes,
                              int32_t seq_len);
int inkling_ane_linear_wait(int32_t handle, uintptr_t out_bf16_ptr, size_t out_bytes,
                            uintptr_t add_resid_ptr, size_t resid_bytes);

int inkling_ane_linear_gpu_bf16(int32_t handle, uintptr_t x_bf16_ptr, size_t x_bytes,
                                uintptr_t out_bf16_ptr, size_t out_bytes, int32_t seq_len);

#ifdef __cplusplus
}
#endif
