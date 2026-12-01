#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_prefill.h"
#include "ane_runtime.h"

#include <arm_neon.h>
#include <mach/vm_page_size.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct LinearSession {
    int32_t k_in = 0;
    int32_t n_out = 0;
    int32_t seq_len = 0;
    float w_scale = 1.0f;
    float pending_x_scale = 1.0f;
    ane_session *sess = nullptr;
    id<MTLBuffer> in_mtl = nil;
    size_t in_mtl_off = 0;
    id<MTLBuffer> out_mtl = nil;
    size_t out_mtl_off = 0;
};

struct PackParamsHost {
    int32_t S;
    int32_t C;
    int32_t plane_stride_u16;
    int32_t active_s;
    float scale;
};

static const char *kAnePackMSL = R"(
#include <metal_stdlib>
using namespace metal;

struct PackParams {
    int S;
    int C;
    int plane_stride_u16;
    int active_s;
    float scale;
};

kernel void ane_pack_bf16_sc_to_fp16_cs(
    device const bfloat *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant PackParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int s = int(gid.x);
    const int c = int(gid.y);
    if (s >= p.S || c >= p.C) return;
    half val = half(0.0h);
    if (s < p.active_s) {
        val = half(float(src[size_t(s) * p.C + c]) * p.scale);
    }
    dst[size_t(c) * p.plane_stride_u16 + s] = val;
}

kernel void ane_unpack_fp16_cs_to_bf16_sc(
    device const half *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant PackParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int s = int(gid.x);
    const int c = int(gid.y);
    if (s >= p.active_s || c >= p.C) return;
    float v = float(src[size_t(c) * p.plane_stride_u16 + s]) * p.scale;
    dst[size_t(s) * p.C + c] = bfloat(v);
}
)";

std::mutex g_mu;
bool g_inited = false;
bool g_available = false;
ane_topology g_topo{};
ane_async_queue *g_async = nullptr;
id<MTLDevice> g_dev = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLComputePipelineState> g_pso_pack = nil;
id<MTLComputePipelineState> g_pso_unpack = nil;
std::vector<std::unique_ptr<LinearSession>> g_sessions;
std::vector<uint16_t> g_zero_scratch;

id<MTLBuffer> wrap_iosurface_metal(IOSurfaceRef surf, size_t *out_off) {
    if (!g_dev || !surf) {
        return nil;
    }
    void *ptr = IOSurfaceGetBaseAddress(surf);
    size_t sz = IOSurfaceGetAllocSize(surf);
    if (!ptr || !sz) {
        return nil;
    }
    const size_t page = vm_page_size;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t base = addr & ~(page - 1);
    const size_t off = static_cast<size_t>(addr - base);
    const size_t span = ((off + sz + page - 1) / page) * page;
    id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
                                                length:span
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    if (out_off) {
        *out_off = off;
    }
    return buf;
}

id<MTLBuffer> wrap_host_ptr_nocopy(uintptr_t addr, size_t nbytes, size_t *out_off) {
    if (!g_dev || !addr) {
        return nil;
    }
    const size_t page = vm_page_size;
    const uintptr_t base = addr & ~(page - 1);
    const size_t off = static_cast<size_t>(addr - base);
    const size_t span = ((off + std::max<size_t>(nbytes, 1) + page - 1) / page) * page;
    if (out_off) {
        *out_off = off;
    }
    return [g_dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
                                    length:span
                                   options:MTLResourceStorageModeShared
                               deallocator:nil];
}

float compute_weight_scale(const uint16_t *bf16, size_t n) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(bf16[i] & 0x7FFF) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(float));
        if (f > max_abs) {
            max_abs = f;
        }
    }
    if (!(max_abs > 16384.0f)) {
        return 1.0f;
    }
    float s = 1.0f;
    while (max_abs * s > 16384.0f && s > 1.0e-9f) {
        s *= 0.5f;
    }
    return s;
}

std::unique_ptr<LinearSession> build_linear_session(int32_t k_in, int32_t n_out, int32_t seq_len,
                                                    const uint16_t *w_bf16, size_t w_bytes) {
    const size_t elems = static_cast<size_t>(k_in) * static_cast<size_t>(n_out);
    if (k_in <= 0 || n_out <= 0 || seq_len <= 0 || !w_bf16 || w_bytes < elems * 2) {
        return nullptr;
    }
    float w_scale = compute_weight_scale(w_bf16, elems);
    std::vector<uint8_t> blob(ane_milblob_fp16_size(elems));
    ane_milblob_write_bf16_to_fp16_scaled(blob.data(), w_bf16, elems, w_scale);

    std::ostringstream mil;
    mil << "program(1.3) {\n"
        << "  func main<ios18>(tensor<fp16, [1, " << k_in << ", 1, " << seq_len << "]> x) {\n"
        << "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        << "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        << "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        << "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        << "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        << "    tensor<fp16, [" << n_out << ", " << k_in << ", 1, 1]> w = const()[name=string(\"w\"), "
        << "val=tensor<fp16, [" << n_out << ", " << k_in
        << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(64)))];\n"
        << "    tensor<fp16, [1, " << n_out << ", 1, " << seq_len
        << "]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)"
        << "[name=string(\"y\")];\n"
        << "  } -> (y);\n}\n";
    std::string ms = mil.str();
    ane_weight aw{"w.bin", blob.data(), blob.size()};
    ane_program prog{ms.data(), ms.size(), &aw, 1};
    ane_session *sess = nullptr;
    ane_error err{};
    if (ane_open(&prog, &sess, nullptr, &err) != ANE_OK || !sess) {
        std::fprintf(stderr, "[inkling_ane] open linear %dx%dx%d failed: %s\n",
                     k_in, n_out, seq_len, err.message);
        return nullptr;
    }
    auto ls = std::make_unique<LinearSession>();
    ls->k_in = k_in;
    ls->n_out = n_out;
    ls->seq_len = seq_len;
    ls->w_scale = w_scale;
    ls->sess = sess;
    ls->in_mtl = wrap_iosurface_metal(ane_surface(sess, ANE_INPUT, 0), &ls->in_mtl_off);
    ls->out_mtl = wrap_iosurface_metal(ane_surface(sess, ANE_OUTPUT, 0), &ls->out_mtl_off);
    return ls;
}

int write_padded_input(LinearSession &ls, const uint16_t *x_ptr, int32_t seq_len,
                       float *out_x_scale, ane_error *err) {
    if (seq_len == ls.seq_len) {
        return ane_write_bf16_rowmajor_scaled(ls.sess, 0, x_ptr, static_cast<size_t>(seq_len),
                                              static_cast<size_t>(ls.k_in), out_x_scale, err) ==
                       ANE_OK
                   ? 0
                   : -1;
    }
    const size_t total = static_cast<size_t>(ls.seq_len) * static_cast<size_t>(ls.k_in);
    if (g_zero_scratch.size() < total) {
        g_zero_scratch.assign(total, 0);
    }
    const size_t copy_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(ls.k_in);
    std::memcpy(g_zero_scratch.data(), x_ptr, copy_elems * sizeof(uint16_t));
    if (total > copy_elems) {
        std::memset(g_zero_scratch.data() + copy_elems, 0, (total - copy_elems) * sizeof(uint16_t));
    }
    return ane_write_bf16_rowmajor_scaled(ls.sess, 0, g_zero_scratch.data(),
                                          static_cast<size_t>(ls.seq_len),
                                          static_cast<size_t>(ls.k_in), out_x_scale, err) == ANE_OK
               ? 0
               : -1;
}

} // namespace

extern "C" {

int inkling_ane_init(void) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_mu);
        if (g_inited) {
            return g_available ? 0 : -1;
        }
        g_inited = true;
        ane_error err{};
        if (ane_probe_topology(&g_topo, &err) != ANE_OK) {
            g_available = false;
            return -1;
        }
        g_async = ane_async_create();
        g_dev = MTLCreateSystemDefaultDevice();
        if (g_dev) {
            g_queue = [g_dev newCommandQueue];
            NSError *merr = nil;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_2;
            id<MTLLibrary> lib =
                [g_dev newLibraryWithSource:[NSString stringWithUTF8String:kAnePackMSL]
                                    options:opts
                                      error:&merr];
            if (lib) {
                id<MTLFunction> f_p = [lib newFunctionWithName:@"ane_pack_bf16_sc_to_fp16_cs"];
                id<MTLFunction> f_u = [lib newFunctionWithName:@"ane_unpack_fp16_cs_to_bf16_sc"];
                if (f_p) {
                    g_pso_pack = [g_dev newComputePipelineStateWithFunction:f_p error:&merr];
                }
                if (f_u) {
                    g_pso_unpack = [g_dev newComputePipelineStateWithFunction:f_u error:&merr];
                }
            }
        }
        g_available = true;
        return 0;
    }
}

int inkling_ane_topology(InklingAneTopology *out) {
    if (!out) {
        return -1;
    }
    std::memset(out, 0, sizeof(*out));
    if (inkling_ane_init() != 0) {
        return -1;
    }
    out->available = 1;
    out->engines = g_topo.engines;
    out->cores = g_topo.cores;
    out->direct_eval = 1;
    std::memcpy(out->architecture, g_topo.architecture, sizeof(out->architecture));
    return 0;
}

void inkling_ane_destroy(void) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_mu);
        if (g_async) {
            ane_error err{};
            ane_async_wait(g_async, &err);
            ane_async_destroy(g_async);
            g_async = nullptr;
        }
        for (auto &ls : g_sessions) {
            if (ls && ls->sess) {
                ane_close(ls->sess, nullptr);
                ls->sess = nullptr;
            }
        }
        g_sessions.clear();
        g_zero_scratch.clear();
        g_pso_pack = nil;
        g_pso_unpack = nil;
        g_queue = nil;
        g_dev = nil;
        g_inited = false;
        g_available = false;
    }
}

int inkling_ane_register_linear(int32_t k_in, int32_t n_out, int32_t seq_len,
                                uintptr_t w_bf16_ptr, size_t w_bytes) {
    @autoreleasepool {
        if (inkling_ane_init() != 0) {
            return -1;
        }
        auto ls = build_linear_session(k_in, n_out, seq_len,
                                       reinterpret_cast<const uint16_t *>(w_bf16_ptr), w_bytes);
        if (!ls) {
            return -2;
        }
        std::lock_guard<std::mutex> lk(g_mu);
        for (size_t i = 0; i < g_sessions.size(); ++i) {
            if (!g_sessions[i]) {
                g_sessions[i] = std::move(ls);
                return static_cast<int>(i);
            }
        }
        g_sessions.push_back(std::move(ls));
        return static_cast<int>(g_sessions.size() - 1);
    }
}

int inkling_ane_register_linears_batch(const InklingAneLinearSpec *specs, int32_t count,
                                       int32_t *out_handles) {
    @autoreleasepool {
        if (!specs || count <= 0 || !out_handles) {
            return -1;
        }
        if (inkling_ane_init() != 0) {
            return -1;
        }
        std::vector<std::unique_ptr<LinearSession>> built(static_cast<size_t>(count));
        const int32_t n_workers = std::min<int32_t>(count, 8);
        std::atomic<int32_t> next_idx{0};
        std::vector<std::thread> workers;
        for (int32_t w = 0; w < n_workers; ++w) {
            workers.emplace_back([&]() {
                for (;;) {
                    int32_t idx = next_idx.fetch_add(1);
                    if (idx >= count) {
                        return;
                    }
                    const auto &sp = specs[idx];
                    built[static_cast<size_t>(idx)] = build_linear_session(
                        sp.k_in, sp.n_out, sp.seq_len,
                        reinterpret_cast<const uint16_t *>(sp.w_bf16_ptr), sp.w_bytes);
                }
            });
        }
        for (auto &th : workers) {
            th.join();
        }
        std::lock_guard<std::mutex> lk(g_mu);
        for (int32_t i = 0; i < count; ++i) {
            auto &ls = built[static_cast<size_t>(i)];
            if (!ls) {
                out_handles[i] = -1;
                continue;
            }
            int placed = -1;
            for (size_t s = 0; s < g_sessions.size(); ++s) {
                if (!g_sessions[s]) {
                    g_sessions[s] = std::move(ls);
                    placed = static_cast<int>(s);
                    break;
                }
            }
            if (placed < 0) {
                g_sessions.push_back(std::move(ls));
                placed = static_cast<int>(g_sessions.size() - 1);
            }
            out_handles[i] = placed;
        }
        return 0;
    }
}

void inkling_ane_release_linear(int32_t handle) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_mu);
        if (handle >= 0 && static_cast<size_t>(handle) < g_sessions.size()) {
            auto &ls = g_sessions[static_cast<size_t>(handle)];
            if (ls) {
                if (ls->sess) {
                    ane_close(ls->sess, nullptr);
                }
                ls.reset();
            }
        }
    }
}

int inkling_ane_linear_bf16(int32_t handle, uintptr_t x_bf16_ptr, size_t x_bytes,
                            uintptr_t out_bf16_ptr, size_t out_bytes, int32_t seq_len) {
    @autoreleasepool {
        LinearSession *ls = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (handle < 0 || static_cast<size_t>(handle) >= g_sessions.size() ||
                !g_sessions[static_cast<size_t>(handle)]) {
                return -1;
            }
            ls = g_sessions[static_cast<size_t>(handle)].get();
        }
        if (seq_len <= 0 || seq_len > ls->seq_len || !x_bf16_ptr || !out_bf16_ptr) {
            return -2;
        }
        if (x_bytes < static_cast<size_t>(seq_len) * ls->k_in * 2 ||
            out_bytes < static_cast<size_t>(seq_len) * ls->n_out * 2) {
            return -3;
        }
        ane_error err{};
        float x_scale = 1.0f;
        if (write_padded_input(*ls, reinterpret_cast<const uint16_t *>(x_bf16_ptr), seq_len,
                               &x_scale, &err) != 0) {
            return -4;
        }
        if (ane_evaluate(ls->sess, &err) != ANE_OK) {
            return -5;
        }
        const float inv_scale = 1.0f / (x_scale * ls->w_scale);
        if (seq_len == ls->seq_len) {
            if (ane_read_bf16_rowmajor_scaled(ls->sess, 0,
                                              reinterpret_cast<uint16_t *>(out_bf16_ptr),
                                              static_cast<size_t>(seq_len),
                                              static_cast<size_t>(ls->n_out), inv_scale, &err) !=
                ANE_OK) {
                return -6;
            }
        } else {
            const size_t total = static_cast<size_t>(ls->seq_len) * static_cast<size_t>(ls->n_out);
            std::vector<uint16_t> tmp(total);
            if (ane_read_bf16_rowmajor_scaled(ls->sess, 0, tmp.data(),
                                              static_cast<size_t>(ls->seq_len),
                                              static_cast<size_t>(ls->n_out), inv_scale, &err) !=
                ANE_OK) {
                return -6;
            }
            std::memcpy(reinterpret_cast<void *>(out_bf16_ptr), tmp.data(),
                        static_cast<size_t>(seq_len) * ls->n_out * sizeof(uint16_t));
        }
        return 0;
    }
}

int inkling_ane_linear_submit(int32_t handle, uintptr_t x_bf16_ptr, size_t x_bytes,
                              int32_t seq_len) {
    @autoreleasepool {
        LinearSession *ls = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (!g_async || handle < 0 || static_cast<size_t>(handle) >= g_sessions.size() ||
                !g_sessions[static_cast<size_t>(handle)]) {
                return -1;
            }
            ls = g_sessions[static_cast<size_t>(handle)].get();
        }
        if (seq_len <= 0 || seq_len > ls->seq_len || !x_bf16_ptr ||
            x_bytes < static_cast<size_t>(seq_len) * ls->k_in * 2) {
            return -2;
        }
        ane_error err{};
        float x_scale = 1.0f;
        if (write_padded_input(*ls, reinterpret_cast<const uint16_t *>(x_bf16_ptr), seq_len,
                               &x_scale, &err) != 0) {
            return -3;
        }
        ls->pending_x_scale = x_scale;
        return (ane_async_submit(g_async, ls->sess) == ANE_OK) ? 0 : -4;
    }
}

int inkling_ane_linear_wait(int32_t handle, uintptr_t out_bf16_ptr, size_t out_bytes,
                            uintptr_t add_resid_ptr, size_t resid_bytes) {
    @autoreleasepool {
        LinearSession *ls = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (!g_async || handle < 0 || static_cast<size_t>(handle) >= g_sessions.size() ||
                !g_sessions[static_cast<size_t>(handle)]) {
                return -1;
            }
            ls = g_sessions[static_cast<size_t>(handle)].get();
        }
        ane_error err{};
        if (ane_async_wait(g_async, &err) != ANE_OK) {
            return -2;
        }
        const size_t need = static_cast<size_t>(ls->seq_len) * ls->n_out * 2;
        if (!out_bf16_ptr || out_bytes < need) {
            return -3;
        }
        const float inv_scale = 1.0f / (ls->pending_x_scale * ls->w_scale);
        if (add_resid_ptr && resid_bytes >= need) {
            return (ane_read_bf16_rowmajor_add_scaled(
                        ls->sess, 0, reinterpret_cast<const uint16_t *>(add_resid_ptr),
                        reinterpret_cast<uint16_t *>(out_bf16_ptr),
                        static_cast<size_t>(ls->seq_len), static_cast<size_t>(ls->n_out),
                        inv_scale, &err) == ANE_OK)
                       ? 0
                       : -4;
        }
        return (ane_read_bf16_rowmajor_scaled(ls->sess, 0,
                                              reinterpret_cast<uint16_t *>(out_bf16_ptr),
                                              static_cast<size_t>(ls->seq_len),
                                              static_cast<size_t>(ls->n_out), inv_scale, &err) ==
                ANE_OK)
                   ? 0
                   : -4;
    }
}

int inkling_ane_linear_gpu_bf16(int32_t handle, uintptr_t x_bf16_ptr, size_t x_bytes,
                                uintptr_t out_bf16_ptr, size_t out_bytes, int32_t seq_len) {
    @autoreleasepool {
        LinearSession *ls = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (handle < 0 || static_cast<size_t>(handle) >= g_sessions.size() ||
                !g_sessions[static_cast<size_t>(handle)]) {
                return -1;
            }
            ls = g_sessions[static_cast<size_t>(handle)].get();
        }
        if (!g_queue || !g_pso_pack || !g_pso_unpack || !ls->in_mtl || !ls->out_mtl) {
            return inkling_ane_linear_bf16(handle, x_bf16_ptr, x_bytes, out_bf16_ptr, out_bytes,
                                           seq_len);
        }
        if (seq_len <= 0 || seq_len > ls->seq_len || !x_bf16_ptr || !out_bf16_ptr) {
            return -2;
        }
        size_t x_off = 0, o_off = 0;
        id<MTLBuffer> x_buf = wrap_host_ptr_nocopy(x_bf16_ptr, x_bytes, &x_off);
        id<MTLBuffer> o_buf = wrap_host_ptr_nocopy(out_bf16_ptr, out_bytes, &o_off);
        if (!x_buf || !o_buf) {
            return -3;
        }

        const ane_tensor *in_t = ane_info(ls->sess, ANE_INPUT, 0);
        const ane_tensor *out_t = ane_info(ls->sess, ANE_OUTPUT, 0);
        if (!in_t || !out_t) {
            return -4;
        }
        PackParamsHost pp_in{ls->seq_len, ls->k_in, static_cast<int32_t>(in_t->plane_bytes / 2),
                             seq_len, 1.0f};
        PackParamsHost pp_out{ls->seq_len, ls->n_out, static_cast<int32_t>(out_t->plane_bytes / 2),
                              seq_len, 1.0f / ls->w_scale};

        {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_pack];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:ls->in_mtl offset:ls->in_mtl_off atIndex:1];
            [enc setBytes:&pp_in length:sizeof(pp_in) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(ls->seq_len),
                                             static_cast<NSUInteger>(ls->k_in), 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        ane_error err{};
        if (ane_mark_all_inputs_ready(ls->sess, &err) != ANE_OK ||
            ane_evaluate(ls->sess, &err) != ANE_OK) {
            return -5;
        }

        {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_unpack];
            [enc setBuffer:ls->out_mtl offset:ls->out_mtl_off atIndex:0];
            [enc setBuffer:o_buf offset:o_off atIndex:1];
            [enc setBytes:&pp_out length:sizeof(pp_out) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(seq_len),
                                             static_cast<NSUInteger>(ls->n_out), 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        return 0;
    }
}

}
