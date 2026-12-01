#include "ane_runtime.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <strings.h>
#include <sys/qos.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

uint64_t elapsed_ns(Clock::time_point t) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}

struct failure : std::runtime_error {
    ane_status code;
    failure(ane_status c, std::string s) : std::runtime_error(std::move(s)), code(c) {}
};

void require(bool ok, ane_status code, const char *msg) {
    if (!ok) {
        throw failure(code, msg);
    }
}

template <class F> ane_status guard(ane_error *e, F f) noexcept {
    if (e) {
        e->message[0] = 0;
    }
    auto record = [&](ane_status c, const char *s) {
        if (e) {
            std::snprintf(e->message, sizeof(e->message), "%s", s);
        }
        return c;
    };
    try {
        f();
        return ANE_OK;
    } catch (const failure &x) {
        return record(x.code, x.what());
    } catch (const std::exception &x) {
        return record(ANE_INTERNAL, x.what());
    } catch (...) {
        return record(ANE_INTERNAL, "unexpected native exception");
    }
}

template <class R = id, class... A> R send(id o, const char *s, A... a) {
    return reinterpret_cast<R (*)(id, SEL, A...)>(objc_msgSend)(o, sel_registerName(s), a...);
}

id cls(const char *s) { return reinterpret_cast<id>(objc_lookUpClass(s)); }

struct pool {
    id p = send(send(cls("NSAutoreleasePool"), "alloc"), "init");
    ~pool() { send<void>(p, "drain"); }
};

id str(const char *s) { return send(cls("NSString"), "stringWithUTF8String:", s); }
const char *utf(id v) { return v ? send<const char *>(v, "UTF8String") : nullptr; }
bool kind(id v, const char *s) { return v && send<bool>(v, "isKindOfClass:", cls(s)); }
id dict() { return send(cls("NSMutableDictionary"), "dictionary"); }
id arr() { return send(cls("NSMutableArray"), "array"); }

id num(size_t n) {
    return send(cls("NSNumber"), "numberWithUnsignedLongLong:", static_cast<unsigned long long>(n));
}

id data(const void *p, size_t n) { return send(cls("NSData"), "dataWithBytes:length:", p, n); }
void put(id d, id k, id v) { send<void>(d, "setObject:forKey:", v, k); }
void add(id a, id v) { send<void>(a, "addObject:", v); }

id get(id d, const char *k) {
    return kind(d, "NSDictionary") ? send(d, "objectForKey:", str(k)) : nullptr;
}

size_t count(id a) { return kind(a, "NSArray") ? send<size_t>(a, "count") : 0; }
id at(id a, size_t i) { return i < count(a) ? send(a, "objectAtIndex:", i) : nullptr; }

size_t number(id v) {
    require(kind(v, "NSNumber"), ANE_LAYOUT, "expected numeric layout field");
    auto n = send<long long>(v, "longLongValue");
    require(n >= 0, ANE_LAYOUT, "negative layout field");
    return static_cast<size_t>(n);
}

std::string text(id v) {
    require(kind(v, "NSString"), ANE_LAYOUT, "expected string layout field");
    const char *p = utf(v);
    require(p != nullptr, ANE_LAYOUT, "invalid string");
    return p;
}

struct retained {
    id v = nullptr;
    void set(id o) {
        if (v) {
            send<void>(v, "release");
        }
        v = o ? send(o, "retain") : nullptr;
    }
    ~retained() {
        if (v) {
            send<void>(v, "release");
        }
    }
    retained() = default;
    retained(const retained &) = delete;
    retained &operator=(const retained &) = delete;
};

constexpr const char *kDesc = "_ANEInMemoryModelDescriptor";
constexpr const char *kModel = "_ANEInMemoryModel";
constexpr const char *kDevice = "_ANEDeviceInfo";
constexpr const char *kSurf = "_ANEIOSurfaceObject";
constexpr const char *kReq = "_ANERequest";
constexpr const char *kClient = "_ANEClient";

constexpr const char *kMkDesc = "modelWithMILText:weights:optionsPlist:";
constexpr const char *kMkModel = "inMemoryModelWithDescriptor:";
constexpr const char *kCompile = "compileWithQoS:options:error:";
constexpr const char *kLoad = "loadWithQoS:options:error:";
constexpr const char *kUnload = "unloadWithQoS:error:";
constexpr const char *kEval = "evaluateWithQoS:options:request:error:";
constexpr const char *kMapSurf = "mapIOSurfacesWithRequest:cacheInference:error:";
constexpr const char *kUnmapSurf = "unmapIOSurfacesWithRequest:";
constexpr const char *kDirectEval = "doEvaluateDirectWithModel:options:request:qos:error:";
constexpr const char *kMkReq =
    "requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:";
constexpr unsigned kQos = QOS_CLASS_USER_INTERACTIVE;

void framework() {
    static void *h = dlopen(
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
        "Versions/A/AppleNeuralEngine",
        RTLD_LOCAL | RTLD_NOW);
    require(h != nullptr, ANE_UNAVAILABLE, "AppleNeuralEngine unavailable");
}

bool has_selector(const char *c, bool meta, const char *s) {
    auto k = objc_lookUpClass(c);
    if (!k) {
        return false;
    }
    auto sel = sel_registerName(s);
    auto m = meta ? class_getClassMethod(k, sel) : class_getInstanceMethod(k, sel);
    return m != nullptr;
}

void verify(const char *c, bool meta, const char *s, const char *type) {
    auto k = objc_lookUpClass(c);
    auto sel = sel_registerName(s);
    auto m = meta ? class_getClassMethod(k, sel) : class_getInstanceMethod(k, sel);
    if (!m || strcmp(method_getTypeEncoding(m), type) != 0) {
        throw failure(ANE_ABI, std::string(c) + " " + s + ": missing or changed encoding");
    }
}

void abi() {
    framework();
    static const bool checked = []() {
        verify(kDesc, true, kMkDesc, "@40@0:8@16@24@32");
        verify(kModel, true, kMkModel, "@24@0:8@16");
        verify(kModel, false, "hexStringIdentifier", "@16@0:8");
        verify(kModel, false, "modelAttributes", "@16@0:8");
        verify(kModel, false, kCompile, "B36@0:8I16@20^@28");
        verify(kModel, false, kLoad, "B36@0:8I16@20^@28");
        verify(kModel, false, kUnload, "B28@0:8I16^@20");
        verify(kModel, false, kEval, "B44@0:8I16@20@28^@36");
        verify(kSurf, true, "objectWithIOSurface:", "@24@0:8^{__IOSurface=}16");
        verify(kReq, true, kMkReq, "@56@0:8@16@24@32@40@48");
        return true;
    }();
    (void)checked;
}

void check_call(bool ok, id e, ane_status code, const char *stage) {
    if (ok) {
        return;
    }
    std::string msg(stage);
    for (int i = 0; e && i < 3; i++) {
        id v = send(e, "localizedDescription");
        const char *p = utf(v);
        if (p) {
            msg += std::string(": ") + p;
        }
        e = get(send(e, "userInfo"), "NSUnderlyingError");
    }
    throw failure(code, msg);
}

constexpr size_t kMaxWeightBytes = 512u << 20;
constexpr size_t kMaxSurfaceBytes = 512u << 20;

size_t mul(size_t a, size_t b) {
    require(a && b && a <= kMaxSurfaceBytes / b, ANE_LAYOUT, "zero or oversized tensor");
    return a * b;
}

void validate_weight(const ane_weight &w) {
    const auto *b = static_cast<const uint8_t *>(w.data);
    auto u32 = [&](size_t i) {
        uint32_t v;
        std::memcpy(&v, b + i, sizeof(v));
        return v;
    };
    auto u64 = [&](size_t i) {
        uint64_t v;
        std::memcpy(&v, b + i, sizeof(v));
        return v;
    };
    require(w.bytes >= 64 && u32(4) == 2, ANE_ARGUMENT, "expected MILBlob v2 weight header");
    size_t n_rec = u32(0);
    size_t end = 64;
    require(n_rec && n_rec <= (w.bytes - 64) / 65, ANE_ARGUMENT, "invalid MILBlob record count");
    for (size_t i = 0; i < n_rec; ++i) {
        size_t m = (end + 63) & ~size_t(63);
        require(m <= w.bytes && w.bytes - m >= 64 && u32(m) == 0xdeadbeef, ANE_ARGUMENT,
                "invalid MILBlob metadata");
        auto type = u32(m + 4);
        const size_t element_bytes = type == 1 ? 2 : type == 2 ? 4 : type == 4 ? 1 : 0;
        require(element_bytes != 0, ANE_ARGUMENT, "only FP16/FP32/Int8 MILBlob records supported");
        auto bytes = u64(m + 8);
        size_t data_start = m + 64;
        require(u64(m + 16) == data_start && bytes && bytes <= w.bytes - data_start &&
                    bytes % element_bytes == 0,
                ANE_ARGUMENT, "invalid MILBlob payload extent");
        end = data_start + static_cast<size_t>(bytes);
    }
    require(end == w.bytes, ANE_ARGUMENT, "unexpected trailing MILBlob bytes");
}

void validate_text(const ane_program &p) {
    for (size_t i = 0; i < p.bytes; ++i) {
        unsigned char c = static_cast<unsigned char>(p.mil[i]);
        require((c >= 32 && c != 127) || c == '\n' || c == '\r' || c == '\t', ANE_ARGUMENT,
                "expected MIL text, not binary data");
    }
    auto v = CFStringCreateWithBytes(kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(p.mil),
                                     static_cast<CFIndex>(p.bytes), kCFStringEncodingUTF8, false);
    require(v != nullptr, ANE_ARGUMENT, "MIL text must be UTF-8");
    CFRelease(v);
}

bool allowed_name(const char *s) {
    if (!s || !*s || std::strlen(s) > 100 || *s == '.') {
        return false;
    }
    return std::strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") ==
           std::strlen(s);
}

void write_file_bytes(const std::filesystem::path &p, const void *bytes, size_t n) {
    int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    require(fd >= 0, ANE_STAGE, "cannot create staging file");
    const auto *b = static_cast<const char *>(bytes);
    while (n) {
        ssize_t k = write(fd, b, n);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            close(fd);
            throw failure(ANE_STAGE, "staging write failed");
        }
        b += k;
        n -= static_cast<size_t>(k);
    }
    require(close(fd) == 0, ANE_STAGE, "staging close failed");
}

struct staged {
    std::filesystem::path dir;
    bool owned = false;
    ~staged() {
        if (owned) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

struct slot {
    ane_tensor t{};
    IOSurfaceRef s = nullptr;
    void *base_ptr = nullptr;
    bool written = false;
    ~slot() {
        if (s) {
            CFRelease(s);
        }
    }
    slot() = default;
    slot(const slot &) = delete;
};

using slots = std::vector<std::unique_ptr<slot>>;

struct procedure {
    ane_procedure info{};
    slots ins, outs;
    retained inputs, input_indices, outputs, output_indices, request;
    bool ready = false;
    bool mapped = false;
};

std::mutex g_stage_mu;

} // namespace

struct ane_session {
    staged stage;
    retained mdl, opts, client;
    std::vector<std::unique_ptr<procedure>> procedures;
    size_t active = 0;
    procedure &current() const { return *procedures[active]; }
    bool loaded = false;
    bool can_direct_eval = false;

    ~ane_session() {
        pool p;
        for (auto &proc : procedures) {
            if (proc && proc->mapped && mdl.v && proc->request.v) {
                if (has_selector(kModel, false, kUnmapSurf)) {
                    send<void>(mdl.v, kUnmapSurf, proc->request.v);
                }
                proc->mapped = false;
            }
        }
        if (loaded && mdl.v) {
            id e = nullptr;
            try {
                send<bool>(mdl.v, kUnload, kQos, &e);
            } catch (...) {
            }
            loaded = false;
        }
    }
};

namespace {

void make_slots(slots &dest, id live, id symbols, id indices, id objects, id numbers,
                size_t &bytes_left) {
    size_t n = count(live);
    require(n && n <= 32 && count(indices) == n && count(symbols) >= n, ANE_LAYOUT,
            "unsupported tensor count or index map");
    for (size_t k = 0; k < n; k++) {
        size_t idx = number(at(indices, k));
        for (size_t j = 0; j < k; j++) {
            require(number(at(indices, j)) != idx, ANE_LAYOUT, "duplicate request index");
        }
        id sym = at(symbols, idx);
        require(sym != nullptr, ANE_LAYOUT, "missing symbol");
        id l = nullptr;
        for (size_t i = 0; i < n; i++) {
            id v = at(live, i);
            if (send<bool>(get(v, "Symbol"), "isEqual:", sym)) {
                require(!l, ANE_LAYOUT, "ambiguous live symbol");
                l = v;
            }
        }
        require(l != nullptr, ANE_LAYOUT, "live symbol not in procedure map");
        auto a = std::make_unique<slot>();
        auto &t = a->t;
        auto name = text(get(l, "Name"));
        require(!name.empty() && name.size() < sizeof(t.name), ANE_LAYOUT,
                "unsupported tensor name");
        std::memcpy(t.name, name.c_str(), name.size() + 1);
        auto ty = text(get(l, "Type"));
        if (ty == "Float16" || ty == "Float32") {
            t.dtype = ty == "Float16" ? ANE_FP16 : ANE_FP32;
        } else {
            throw failure(ANE_LAYOUT, "unsupported tensor type: " + ty);
        }
        auto field = [&](const char *key) { return number(get(l, key)); };
        t.channels = field("Channels");
        t.height = field("Height");
        t.width = field("Width");
        t.row_bytes = field("RowStride");
        t.plane_bytes = field("PlaneStride");
        t.batch_bytes = field("BatchStride");
        size_t elt = t.dtype == ANE_FP16 ? 2 : 4;
        require(field("Depth") == 1 && field("Batches") == 1 && field("Interleave") == 1 &&
                    field("PlaneCount") == t.channels,
                ANE_LAYOUT, "non-planar or non-unit batch/depth");
        t.elements = mul(mul(t.channels, t.height), t.width);
        require(t.row_bytes >= mul(t.width, elt) && t.plane_bytes >= mul(t.row_bytes, t.height) &&
                    t.batch_bytes >= mul(t.plane_bytes, t.channels) &&
                    t.batch_bytes <= kMaxSurfaceBytes && t.row_bytes % elt == 0 &&
                    t.plane_bytes % elt == 0,
                ANE_LAYOUT, "inconsistent tensor strides");
        require(t.batch_bytes <= bytes_left, ANE_LAYOUT,
                "total surface size exceeds library limit");
        bytes_left -= t.batch_bytes;

        id props = dict();
        put(props, reinterpret_cast<id>(kIOSurfaceWidth), num(t.batch_bytes));
        put(props, reinterpret_cast<id>(kIOSurfaceHeight), num(1));
        put(props, reinterpret_cast<id>(kIOSurfaceBytesPerElement), num(1));
        put(props, reinterpret_cast<id>(kIOSurfaceBytesPerRow), num(t.batch_bytes));
        put(props, reinterpret_cast<id>(kIOSurfaceAllocSize), num(t.batch_bytes));
        a->s = IOSurfaceCreate(reinterpret_cast<CFDictionaryRef>(props));
        require(a->s && IOSurfaceGetAllocSize(a->s) >= t.batch_bytes, ANE_IO,
                "IOSurface allocation failed");
        a->base_ptr = IOSurfaceGetBaseAddress(a->s);
        id wrapped = send(cls(kSurf), "objectWithIOSurface:", a->s);
        require(wrapped != nullptr, ANE_IO, "cannot wrap IOSurface");
        add(objects, wrapped);
        add(numbers, num(idx));
        dest.push_back(std::move(a));
    }
}

void create_model(ane_session &s, const ane_program &p) {
    id weights = dict();
    for (size_t i = 0; i < p.weight_count; i++) {
        const auto &w = p.weights[i];
        id key = str((std::string("@model_path/weights/") + w.name).c_str());
        require(!send(weights, "objectForKey:", key), ANE_ARGUMENT, "duplicate weight name");
        id entry = dict();
        put(entry, str("offset"), num(0));
        put(entry, str("data"), data(w.data, w.bytes));
        put(weights, key, entry);
    }
    id d = send(cls(kDesc), kMkDesc, data(p.mil, p.bytes), weights, nullptr);
    require(d != nullptr, ANE_COMPILE, "descriptor creation failed");
    s.mdl.set(send(cls(kModel), kMkModel, d));
    require(s.mdl.v != nullptr, ANE_COMPILE, "model creation failed");
}

void stage_program(staged &stage, const ane_program &p, const std::string &key) {
    require(key.size() >= 32 && key.size() <= 240 &&
                key.find_first_not_of("0123456789abcdefABCDEF_") == std::string::npos,
            ANE_STAGE, "invalid model identifier");
    char tmp[4096];
    auto len = confstr(_CS_DARWIN_USER_TEMP_DIR, tmp, sizeof(tmp));
    require(len && len <= sizeof(tmp), ANE_STAGE, "no user temporary directory");
    std::lock_guard<std::mutex> lk(g_stage_mu);
    stage.dir = std::filesystem::path(tmp) / key;
    if (std::filesystem::exists(stage.dir)) {
        std::error_code ec;
        std::filesystem::remove_all(stage.dir, ec);
    }
    require(mkdir(stage.dir.c_str(), 0700) == 0, ANE_STAGE,
            "cannot reserve model directory");
    stage.owned = true;
    write_file_bytes(stage.dir / "model.mil", p.mil, p.bytes);
    if (p.weight_count) {
        require(mkdir((stage.dir / "weights").c_str(), 0700) == 0, ANE_STAGE,
                "cannot stage weights");
        for (size_t i = 0; i < p.weight_count; i++) {
            const auto &w = p.weights[i];
            write_file_bytes(stage.dir / "weights" / w.name, w.data, w.bytes);
        }
    }
}

void compile_and_load(ane_session &s, ane_setup_times *times) {
    s.opts.set(dict());
    id err = nullptr;
    auto start = Clock::now();
    bool ok = send<bool>(s.mdl.v, kCompile, kQos, s.opts.v, &err);
    if (times) {
        times->compile_ns = elapsed_ns(start);
    }
    check_call(ok, err, ANE_COMPILE, "compile");
    err = nullptr;
    start = Clock::now();
    ok = send<bool>(s.mdl.v, kLoad, kQos, s.opts.v, &err);
    if (times) {
        times->load_ns = elapsed_ns(start);
    }
    check_call(ok, err, ANE_LOAD, "load");
    s.loaded = true;
}

void bind_procedures(ane_session &s) {
    id attrs = send(s.mdl.v, "modelAttributes");
    id networks = get(attrs, "NetworkStatusList");
    id anef = get(attrs, "ANEFModelDescription");
    id procs = get(anef, "ANEFModelProcedures");
    id names = get(anef, "kANEFModelProcedureNameToIDMapKey");
    size_t n = count(procs);
    size_t bytes_left = kMaxSurfaceBytes;
    require(n && n <= 32 && count(networks) == n && kind(names, "NSDictionary") &&
                send<size_t>(names, "count") == n,
            ANE_LAYOUT, "incomplete procedure map");
    for (size_t i = 0; i < n; ++i) {
        id network = at(networks, i);
        id key = get(network, "Name");
        auto name = text(key);
        auto q = std::make_unique<procedure>();
        require(!name.empty() && name.size() < sizeof(q->info.name), ANE_LAYOUT,
                "unsupported procedure name");
        std::memcpy(q->info.name, name.c_str(), name.size() + 1);
        q->info.id = number(send(names, "objectForKey:", key));
        for (const auto &prev : s.procedures) {
            require(prev->info.id != q->info.id, ANE_LAYOUT, "duplicate network procedure ID");
        }
        id proc = nullptr;
        for (size_t j = 0; j < n; ++j) {
            id record = at(procs, j);
            if (number(get(record, "ANEFModelProcedureID")) == q->info.id) {
                require(!proc, ANE_LAYOUT, "ambiguous procedure ID");
                proc = record;
            }
        }
        require(proc != nullptr, ANE_LAYOUT, "no procedure for network");
        id ins = arr(), ii = arr(), outs = arr(), oi = arr();
        make_slots(q->ins, get(network, "LiveInputList"),
                   get(anef, "kANEFModelInputSymbolsArrayKey"),
                   get(proc, "ANEFModelInputSymbolIndexArray"), ins, ii, bytes_left);
        make_slots(q->outs, get(network, "LiveOutputList"),
                   get(anef, "kANEFModelOutputSymbolsArrayKey"),
                   get(proc, "ANEFModelOutputSymbolIndexArray"), outs, oi, bytes_left);
        q->inputs.set(ins);
        q->input_indices.set(ii);
        q->outputs.set(outs);
        q->output_indices.set(oi);
        q->request.set(send(cls(kReq), kMkReq, ins, ii, outs, oi, num(q->info.id)));
        require(q->request.v != nullptr, ANE_IO, "request creation failed");

        if (has_selector(kModel, false, kMapSurf)) {
            id map_err = nullptr;
            bool mapped = send<bool>(s.mdl.v, kMapSurf, q->request.v, true, &map_err);
            if (mapped) {
                q->mapped = true;
            }
        }
        s.procedures.push_back(std::move(q));
    }
    std::sort(s.procedures.begin(), s.procedures.end(),
              [](const auto &a, const auto &b) { return a->info.id < b->info.id; });
    require(s.current().info.id == 0, ANE_LAYOUT, "no default procedure zero");

    if (has_selector(kModel, false, "sharedConnection") &&
        has_selector(kClient, false, kDirectEval)) {
        id cli = send(s.mdl.v, "sharedConnection");
        if (cli) {
            s.client.set(cli);
            s.can_direct_eval = true;
        }
    }
}

template <class T> void transfer(slot &s, const T *src, T *dst) {
    bool reading = dst != nullptr;
    auto flags = reading ? kIOSurfaceLockReadOnly : 0u;
    const auto &t = s.t;
    require(!IOSurfaceLock(s.s, flags, nullptr), ANE_IO, "IOSurfaceLock failed");
    auto *base = static_cast<unsigned char *>(IOSurfaceGetBaseAddress(s.s));
    if (base) {
        const bool dense_plane = (t.row_bytes == t.width * (t.dtype == ANE_FP16 ? 2 : 4)) &&
                                 (t.plane_bytes == t.row_bytes * t.height);
        if (dense_plane && (std::is_same_v<T, uint16_t> || t.dtype == ANE_FP32)) {
            const size_t total_bytes = t.elements * (t.dtype == ANE_FP16 ? 2 : 4);
            if (reading) {
                std::memcpy(dst, base, total_bytes);
            } else {
                std::memcpy(base, src, total_bytes);
            }
        } else {
            for (size_t c = 0; c < t.channels; c++) {
                for (size_t y = 0; y < t.height; y++) {
                    auto *row = base + c * t.plane_bytes + y * t.row_bytes;
                    size_t i = (c * t.height + y) * t.width;
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        if (reading) {
                            std::memcpy(dst + i, row, t.width * 2);
                        } else {
                            std::memcpy(row, src + i, t.width * 2);
                        }
                    } else if (t.dtype == ANE_FP32) {
                        if (reading) {
                            std::memcpy(dst + i, row, t.width * 4);
                        } else {
                            std::memcpy(row, src + i, t.width * 4);
                        }
                    } else {
                        auto *h = reinterpret_cast<_Float16 *>(row);
                        if (reading) {
                            for (size_t x = 0; x < t.width; x++) {
                                dst[i + x] = h[x];
                            }
                        } else {
                            for (size_t x = 0; x < t.width; x++) {
                                h[x] = static_cast<_Float16>(src[i + x]);
                            }
                        }
                    }
                }
            }
        }
    }
    require(!IOSurfaceUnlock(s.s, flags, nullptr) && base, ANE_IO,
            "IOSurface mapping or unlock failed");
}

template <class NameAt>
ane_status find_index(const char *name, size_t count_n, NameAt name_at, size_t *out,
                      ane_error *e) {
    if (out) {
        *out = SIZE_MAX;
    }
    return guard(e, [&] {
        require(out && name && *name, ANE_ARGUMENT, "expected a name and index destination");
        size_t match = SIZE_MAX;
        for (size_t i = 0; i < count_n; ++i) {
            if (std::strcmp(name_at(i), name) == 0) {
                require(match == SIZE_MAX, ANE_LAYOUT, "ambiguous compiled name");
                match = i;
            }
        }
        if (match == SIZE_MAX) {
            throw failure(ANE_ARGUMENT, std::string("name not found: ") + name);
        }
        *out = match;
    });
}

template <class T>
ane_status write_host(ane_session *s, size_t i, const T *p, size_t n, ane_error *e) {
    return guard(e, [&] {
        require(s && p && i < s->current().ins.size() && n == s->current().ins[i]->t.elements,
                ANE_ARGUMENT, "input index or element count mismatch");
        if constexpr (std::is_same_v<T, uint16_t>) {
            require(s->current().ins[i]->t.dtype == ANE_FP16, ANE_ARGUMENT, "expected FP16 input");
        }
        s->current().ready = false;
        s->current().ins[i]->written = false;
        transfer<T>(*s->current().ins[i], p, nullptr);
        s->current().ins[i]->written = true;
    });
}

template <class T>
ane_status read_host(ane_session *s, size_t i, T *p, size_t n, ane_error *e) {
    return guard(e, [&] {
        require(s && p && i < s->current().outs.size() && n == s->current().outs[i]->t.elements,
                ANE_ARGUMENT, "output index or element count mismatch");
        if constexpr (std::is_same_v<T, uint16_t>) {
            require(s->current().outs[i]->t.dtype == ANE_FP16, ANE_ARGUMENT,
                    "expected FP16 output");
        }
        require(s->current().ready, ANE_STATE, "no current result");
        transfer<T>(*s->current().outs[i], nullptr, p);
    });
}

inline float32x4_t bf16x4_to_f32x4(uint16x4_t b) {
    uint32x4_t u = vshlq_n_u32(vmovl_u16(b), 16);
    return vreinterpretq_f32_u32(u);
}

inline uint16x4_t f32x4_to_bf16x4_rne(float32x4_t x) {
    uint32x4_t u = vreinterpretq_u32_f32(x);
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    uint32x4_t rounding = vaddq_u32(vdupq_n_u32(0x7FFF), lsb);
    u = vaddq_u32(u, rounding);
    return vmovn_u32(vshrq_n_u32(u, 16));
}

inline float compute_pow2_scale_for_bf16(const uint16_t *bf16, size_t count_n) {
    uint16x8_t vmax_abs_u16 = vdupq_n_u16(0);
    const uint16x8_t abs_mask = vdupq_n_u16(0x7FFF);
    size_t i = 0;
    for (; i + 8 <= count_n; i += 8) {
        uint16x8_t v = vandq_u16(vld1q_u16(bf16 + i), abs_mask);
        vmax_abs_u16 = vmaxq_u16(vmax_abs_u16, v);
    }
    uint16_t max_u16 = vmaxvq_u16(vmax_abs_u16);
    for (; i < count_n; ++i) {
        uint16_t v = bf16[i] & 0x7FFF;
        if (v > max_u16) {
            max_u16 = v;
        }
    }
    uint32_t max_u32 = static_cast<uint32_t>(max_u16) << 16;
    float max_abs = 0.0f;
    std::memcpy(&max_abs, &max_u32, sizeof(float));
    if (!(max_abs > 4096.0f)) {
        return 1.0f;
    }
    float scale = 1.0f;
    while (max_abs * scale > 4096.0f && scale > 1.0e-9f) {
        scale *= 0.5f;
    }
    return scale;
}

} // namespace

struct ane_async_queue {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<ane_session *> pending;
    bool busy = false;
    bool stop = false;
    ane_status last_status = ANE_OK;
    ane_error last_err{};
    std::thread worker;

    ane_async_queue() {
        worker = std::thread([this]() {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            for (;;) {
                ane_session *s = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&]() { return stop || !pending.empty(); });
                    if (stop && pending.empty()) {
                        return;
                    }
                    s = pending.front();
                    pending.erase(pending.begin());
                    busy = true;
                }
                ane_error err{};
                ane_status st = ane_evaluate(s, &err);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (st != ANE_OK && last_status == ANE_OK) {
                        last_status = st;
                        last_err = err;
                    }
                    busy = false;
                    if (pending.empty()) {
                        cv_done.notify_all();
                    }
                }
            }
        });
    }

    ~ane_async_queue() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }
};

ane_status ane_probe(ane_device *d, ane_error *e) {
    return guard(e, [&] {
        require(d != nullptr, ANE_ARGUMENT, "missing device output");
        *d = {};
        pool p;
        abi();
        verify(kDevice, true, "hasANE", "B16@0:8");
        verify(kDevice, true, "numANECores", "I16@0:8");
        require(send<bool>(cls(kDevice), "hasANE"), ANE_UNAVAILABLE, "no ANE");
        d->cores = send<unsigned>(cls(kDevice), "numANECores");
    });
}

ane_status ane_probe_topology(ane_topology *out, ane_error *e) {
    return guard(e, [&] {
        require(out != nullptr, ANE_ARGUMENT, "missing topology output");
        *out = {};
        framework();
        pool p;
        verify(kDevice, true, "hasANE", "B16@0:8");
        verify(kDevice, true, "numANEs", "I16@0:8");
        verify(kDevice, true, "numANECores", "I16@0:8");
        verify(kDevice, true, "aneArchitectureType", "@16@0:8");
        id dev = cls(kDevice);
        require(send<bool>(dev, "hasANE"), ANE_UNAVAILABLE, "no ANE");
        id arch = send(dev, "aneArchitectureType");
        require(kind(arch, "NSString"), ANE_ABI, "unexpected architecture type");
        auto name = text(arch);
        require(!name.empty() && name.size() < sizeof(out->architecture), ANE_ABI,
                "unexpected architecture name");
        ane_topology result{};
        result.engines = send<unsigned>(dev, "numANEs");
        result.cores = send<unsigned>(dev, "numANECores");
        std::memcpy(result.architecture, name.c_str(), name.size() + 1);
        *out = result;
    });
}

ane_status ane_preflight(const ane_program *p, ane_error *e) {
    return guard(e, [&] {
        require(p && p->mil && p->bytes && p->bytes <= (16u << 20) && p->weight_count <= 64 &&
                    (!p->weight_count || p->weights),
                ANE_ARGUMENT, "invalid program");
        validate_text(*p);
        size_t total = 0;
        for (size_t i = 0; i < p->weight_count; i++) {
            const auto &w = p->weights[i];
            require(allowed_name(w.name) && w.data && w.bytes && w.bytes <= kMaxWeightBytes - total,
                    ANE_ARGUMENT, "invalid weight name, size or buffer");
            for (size_t j = 0; j < i; ++j) {
                require(strcasecmp(w.name, p->weights[j].name) != 0, ANE_ARGUMENT,
                        "duplicate weight basename (case-insensitive)");
            }
            validate_weight(w);
            total += w.bytes;
        }
    });
}

ane_status ane_open(const ane_program *p, ane_session **out, ane_setup_times *t, ane_error *e) {
    if (out) {
        *out = nullptr;
    }
    if (t) {
        *t = {};
    }
    if (auto code = ane_preflight(p, e); code != ANE_OK) {
        return code;
    }
    return guard(e, [&] {
        require(out != nullptr, ANE_ARGUMENT, "missing session output");
        pool pool_;
        auto s = std::make_unique<ane_session>();
        abi();
        create_model(*s, *p);
        stage_program(s->stage, *p, text(send(s->mdl.v, "hexStringIdentifier")));
        compile_and_load(*s, t);
        bind_procedures(*s);
        *out = s.release();
    });
}

ane_status ane_open_matmul(const ane_matmul *d, ane_session **out, ane_setup_times *t,
                           ane_error *e) {
    if (out) {
        *out = nullptr;
    }
    if (t) {
        *t = {};
    }
    return guard(e, [&] {
        require(d && out && d->m && d->k && d->n && d->m <= 8192 && d->k <= 8192 &&
                    d->n <= 8192 && (d->transpose_lhs == 0 || d->transpose_lhs == 1) &&
                    (d->transpose_rhs == 0 || d->transpose_rhs == 1),
                ANE_ARGUMENT, "invalid matrix dimensions or transpose flag");
        size_t m = d->m, n = d->n, k = d->k;
        auto ty = [](size_t h, size_t w) {
            return "tensor<fp16,[1,1," + std::to_string(h) + "," + std::to_string(w) + "]>";
        };
        auto left = d->transpose_lhs ? ty(k, m) : ty(m, k);
        auto right = d->transpose_rhs ? ty(n, k) : ty(k, n);
        auto mil = "program(1.3) { func main<ios18>(" + left + " lhs, " + right +
                   " rhs) { bool tx = const()[name=string(\"tx\"),val=bool(" +
                   (d->transpose_lhs ? "true" : "false") +
                   ")]; bool ty = const()[name=string(\"ty\"),val=bool(" +
                   (d->transpose_rhs ? "true" : "false") + ")]; " + ty(m, n) +
                   " product = matmul(x=lhs,y=rhs,transpose_x=tx,transpose_y=ty)[name=string("
                   "\"product\")]; } -> (product); }";
        ane_program p{mil.data(), mil.size(), nullptr, 0};
        ane_error detail{};
        ane_session *raw = nullptr;
        auto status = ane_open(&p, &raw, t, &detail);
        if (status != ANE_OK) {
            throw failure(status, detail.message);
        }
        auto closer = [](ane_session *s) { ane_close(s, nullptr); };
        std::unique_ptr<ane_session, decltype(closer)> session(raw, closer);
        auto matches = [](const ane_tensor *v, size_t rows, size_t cols) {
            return v && v->dtype == ANE_FP16 && v->channels == 1 && v->height == rows &&
                   v->width == cols;
        };
        bool lhs = false, rhs = false;
        for (size_t i = 0; i < ane_count(raw, ANE_INPUT); ++i) {
            const auto *v = ane_info(raw, ANE_INPUT, i);
            if (!std::strcmp(v->name, "lhs")) {
                lhs = matches(v, d->transpose_lhs ? k : m, d->transpose_lhs ? m : k);
            }
            if (!std::strcmp(v->name, "rhs")) {
                rhs = matches(v, d->transpose_rhs ? n : k, d->transpose_rhs ? k : n);
            }
        }
        require(ane_count(raw, ANE_INPUT) == 2 && lhs && rhs &&
                    ane_count(raw, ANE_OUTPUT) == 1 &&
                    matches(ane_info(raw, ANE_OUTPUT, 0), m, n),
                ANE_LAYOUT, "unexpected compiled matrix interface");
        *out = session.release();
    });
}

size_t ane_procedure_count(const ane_session *s) { return s ? s->procedures.size() : 0; }

const ane_procedure *ane_procedure_info(const ane_session *s, size_t i) {
    return i < ane_procedure_count(s) ? &s->procedures[i]->info : nullptr;
}

ane_status ane_select_procedure(ane_session *s, size_t i, ane_error *e) {
    return guard(e, [&] {
        require(i < ane_procedure_count(s), ANE_ARGUMENT, "invalid procedure index");
        s->active = i;
    });
}

size_t ane_count(const ane_session *s, ane_direction d) {
    return !s                ? 0
           : d == ANE_INPUT  ? s->current().ins.size()
           : d == ANE_OUTPUT ? s->current().outs.size()
                             : 0;
}

const ane_tensor *ane_info(const ane_session *s, ane_direction d, size_t i) {
    return i < ane_count(s, d) ? &(d == ANE_INPUT ? s->current().ins : s->current().outs)[i]->t
                               : nullptr;
}

ane_status ane_find_procedure(const ane_session *s, const char *name, size_t *out, ane_error *e) {
    return find_index(name, ane_procedure_count(s),
                      [&](size_t i) { return ane_procedure_info(s, i)->name; }, out, e);
}

ane_status ane_find_tensor(const ane_session *s, ane_direction d, const char *name, size_t *out,
                           ane_error *e) {
    return find_index(name, ane_count(s, d), [&](size_t i) { return ane_info(s, d, i)->name; },
                      out, e);
}

ane_status ane_write(ane_session *s, size_t i, const float *p, size_t n, ane_error *e) {
    return write_host(s, i, p, n, e);
}

ane_status ane_write_f16(ane_session *s, size_t i, const uint16_t *p, size_t n, ane_error *e) {
    return write_host(s, i, p, n, e);
}

ane_status ane_evaluate_linked(ane_session *s, const ane_link *links, size_t n, ane_error *e) {
    return guard(e, [&] {
        require(s != nullptr, ANE_ARGUMENT, "missing session");
        auto &q = s->current();
        require(n <= q.ins.size() && (!n || links), ANE_ARGUMENT, "invalid input link list");
        pool p;
        id replacements[32]{};
        for (size_t k = 0; k < n; ++k) {
            const auto &l = links[k];
            require(l.input < q.ins.size() && !replacements[l.input] &&
                        l.source_procedure < ane_procedure_count(l.source),
                    ANE_ARGUMENT, "invalid or duplicate input link");
            const auto &src = *l.source->procedures[l.source_procedure];
            require(&src != &q && l.output < src.outs.size(), ANE_ARGUMENT,
                    "self-link or invalid source output");
            const auto &a = src.outs[l.output]->t;
            const auto &b = q.ins[l.input]->t;
            require(a.dtype == b.dtype && a.channels == b.channels && a.height == b.height &&
                        a.width == b.width && a.row_bytes == b.row_bytes &&
                        a.plane_bytes == b.plane_bytes && a.batch_bytes == b.batch_bytes,
                    ANE_LAYOUT, "incompatible linked tensor layout");
            require(src.ready, ANE_STATE, "linked source has no current result");
            replacements[l.input] = at(src.outputs.v, l.output);
        }
        id inputs = n ? arr() : nullptr;
        for (size_t i = 0; i < q.ins.size(); ++i) {
            require(replacements[i] || q.ins[i]->written, ANE_STATE, "missing input");
            if (n) {
                add(inputs, replacements[i] ? replacements[i] : at(q.inputs.v, i));
            }
        }
        id request = n ? send(cls(kReq), kMkReq, inputs, q.input_indices.v, q.outputs.v,
                              q.output_indices.v, num(q.info.id))
                       : q.request.v;
        require(request != nullptr, ANE_IO, "linked request creation failed");
        q.ready = false;
        id err = nullptr;
        bool ok = false;
        if (!n && s->can_direct_eval && s->client.v) {
            ok = send<bool>(s->client.v, kDirectEval, s->mdl.v, s->opts.v, request, kQos, &err);
            if (!ok) {
                s->can_direct_eval = false;
                err = nullptr;
                ok = send<bool>(s->mdl.v, kEval, kQos, s->opts.v, request, &err);
            }
        } else {
            ok = send<bool>(s->mdl.v, kEval, kQos, s->opts.v, request, &err);
        }
        check_call(ok, err, ANE_EVALUATE, "evaluate");
        q.ready = true;
    });
}

ane_status ane_evaluate(ane_session *s, ane_error *e) {
    return ane_evaluate_linked(s, nullptr, 0, e);
}

ane_status ane_inspect_request(const ane_session *s, ane_request_diagnostics *out, ane_error *e) {
    if (out) {
        *out = {};
    }
    return guard(e, [&] {
        require(s && out, ANE_ARGUMENT, "missing session or diagnostics destination");
        pool p;
        verify(kModel, false, "perfStatsMask", "I16@0:8");
        verify(kReq, false, "perfStats", "@16@0:8");
        id stats = send(s->current().request.v, "perfStats");
        require(!stats || kind(stats, "_ANEPerformanceStats"), ANE_ABI,
                "unexpected perfStats object type");
        out->model_mask = send<unsigned>(s->mdl.v, "perfStatsMask");
        out->has_stats_object = stats != nullptr;
    });
}

ane_status ane_read(ane_session *s, size_t i, float *p, size_t n, ane_error *e) {
    return read_host(s, i, p, n, e);
}

ane_status ane_read_f16(ane_session *s, size_t i, uint16_t *p, size_t n, ane_error *e) {
    return read_host(s, i, p, n, e);
}

ane_status ane_close(ane_session *s, ane_error *e) {
    return guard(e, [&] {
        if (!s) {
            return;
        }
        pool p;
        std::unique_ptr<ane_session> own(s);
        for (auto &proc : s->procedures) {
            if (proc && proc->mapped && s->mdl.v && proc->request.v) {
                if (has_selector(kModel, false, kUnmapSurf)) {
                    send<void>(s->mdl.v, kUnmapSurf, proc->request.v);
                }
                proc->mapped = false;
            }
        }
        if (s->loaded) {
            s->loaded = false;
            id err = nullptr;
            bool ok = send<bool>(s->mdl.v, kUnload, kQos, &err);
            check_call(ok, err, ANE_LOAD, "unload");
        }
    });
}

IOSurfaceRef ane_surface(const ane_session *s, ane_direction d, size_t index) {
    if (!s || index >= ane_count(s, d)) {
        return nullptr;
    }
    const auto &vec = (d == ANE_INPUT) ? s->current().ins : s->current().outs;
    return vec[index]->s;
}

void *ane_surface_base_ptr(const ane_session *s, ane_direction d, size_t index) {
    if (!s || index >= ane_count(s, d)) {
        return nullptr;
    }
    const auto &vec = (d == ANE_INPUT) ? s->current().ins : s->current().outs;
    return vec[index]->base_ptr;
}

ane_status ane_mark_input_ready(ane_session *s, size_t index, ane_error *e) {
    return guard(e, [&] {
        require(s && index < s->current().ins.size(), ANE_ARGUMENT, "invalid input index");
        s->current().ready = false;
        s->current().ins[index]->written = true;
    });
}

ane_status ane_mark_all_inputs_ready(ane_session *s, ane_error *e) {
    return guard(e, [&] {
        require(s != nullptr, ANE_ARGUMENT, "missing session");
        s->current().ready = false;
        for (auto &in : s->current().ins) {
            in->written = true;
        }
    });
}

ane_status ane_set_queue_depth(ane_session *s, uint32_t depth, ane_error *e) {
    return guard(e, [&] {
        require(s && s->mdl.v, ANE_ARGUMENT, "missing session");
        if (has_selector(kModel, false, "setQueueDepth:")) {
            send<void>(s->mdl.v, "setQueueDepth:", static_cast<unsigned>(depth));
        }
    });
}

int ane_direct_eval_active(const ane_session *s) {
    return (s && s->can_direct_eval) ? 1 : 0;
}

ane_status ane_write_bf16_rowmajor_scaled(ane_session *s, size_t index, const uint16_t *bf16_sc,
                                          size_t rows_s, size_t cols_c, float *out_scale,
                                          ane_error *e) {
    return guard(e, [&] {
        require(s && bf16_sc && index < s->current().ins.size(), ANE_ARGUMENT,
                "invalid session, ptr or input index");
        auto &sl = *s->current().ins[index];
        const auto &t = sl.t;
        require(t.dtype == ANE_FP16 && t.channels == cols_c && t.height == 1 &&
                    t.width == rows_s,
                ANE_LAYOUT, "tensor shape mismatch for rowmajor BF16 write");
        float scale = compute_pow2_scale_for_bf16(bf16_sc, rows_s * cols_c);
        if (out_scale) {
            *out_scale = scale;
        }
        s->current().ready = false;
        sl.written = false;
        require(!IOSurfaceLock(sl.s, 0, nullptr), ANE_IO, "IOSurfaceLock failed");
        auto *base = static_cast<unsigned char *>(IOSurfaceGetBaseAddress(sl.s));
        require(base != nullptr, ANE_IO, "null IOSurface base address");

        const float32x4_t vscale = vdupq_n_f32(scale);
        const size_t plane_stride_u16 = t.plane_bytes / sizeof(uint16_t);
        auto *dst_base = reinterpret_cast<uint16_t *>(base);

        size_t r = 0;
        for (; r + 4 <= rows_s; r += 4) {
            const uint16_t *src0 = bf16_sc + (r + 0) * cols_c;
            const uint16_t *src1 = bf16_sc + (r + 1) * cols_c;
            const uint16_t *src2 = bf16_sc + (r + 2) * cols_c;
            const uint16_t *src3 = bf16_sc + (r + 3) * cols_c;
            size_t c = 0;
            for (; c + 4 <= cols_c; c += 4) {
                float32x4_t f0 = vmulq_f32(bf16x4_to_f32x4(vld1_u16(src0 + c)), vscale);
                float32x4_t f1 = vmulq_f32(bf16x4_to_f32x4(vld1_u16(src1 + c)), vscale);
                float32x4_t f2 = vmulq_f32(bf16x4_to_f32x4(vld1_u16(src2 + c)), vscale);
                float32x4_t f3 = vmulq_f32(bf16x4_to_f32x4(vld1_u16(src3 + c)), vscale);

                float32x4x2_t t01 = vtrnq_f32(f0, f1);
                float32x4x2_t t23 = vtrnq_f32(f2, f3);
                float32x4_t col0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
                float32x4_t col1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
                float32x4_t col2 =
                    vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
                float32x4_t col3 =
                    vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));

                vst1_u16(dst_base + (c + 0) * plane_stride_u16 + r,
                         vreinterpret_u16_f16(vcvt_f16_f32(col0)));
                vst1_u16(dst_base + (c + 1) * plane_stride_u16 + r,
                         vreinterpret_u16_f16(vcvt_f16_f32(col1)));
                vst1_u16(dst_base + (c + 2) * plane_stride_u16 + r,
                         vreinterpret_u16_f16(vcvt_f16_f32(col2)));
                vst1_u16(dst_base + (c + 3) * plane_stride_u16 + r,
                         vreinterpret_u16_f16(vcvt_f16_f32(col3)));
            }
            for (; c < cols_c; ++c) {
                for (size_t k = 0; k < 4; ++k) {
                    uint32_t u = static_cast<uint32_t>(bf16_sc[(r + k) * cols_c + c]) << 16;
                    float fv;
                    std::memcpy(&fv, &u, sizeof(float));
                    _Float16 h = static_cast<_Float16>(fv * scale);
                    std::memcpy(dst_base + c * plane_stride_u16 + r + k, &h, 2);
                }
            }
        }
        for (; r < rows_s; ++r) {
            for (size_t c = 0; c < cols_c; ++c) {
                uint32_t u = static_cast<uint32_t>(bf16_sc[r * cols_c + c]) << 16;
                float fv;
                std::memcpy(&fv, &u, sizeof(float));
                _Float16 h = static_cast<_Float16>(fv * scale);
                std::memcpy(dst_base + c * plane_stride_u16 + r, &h, 2);
            }
        }

        require(!IOSurfaceUnlock(sl.s, 0, nullptr), ANE_IO, "IOSurfaceUnlock failed");
        sl.written = true;
    });
}

ane_status ane_read_bf16_rowmajor_scaled(ane_session *s, size_t index, uint16_t *bf16_sc,
                                         size_t rows_s, size_t cols_c, float inv_scale,
                                         ane_error *e) {
    return guard(e, [&] {
        require(s && bf16_sc && index < s->current().outs.size(), ANE_ARGUMENT,
                "invalid session, ptr or output index");
        require(s->current().ready, ANE_STATE, "no current result");
        auto &sl = *s->current().outs[index];
        const auto &t = sl.t;
        require(t.dtype == ANE_FP16 && t.channels == cols_c && t.height == 1 &&
                    t.width == rows_s,
                ANE_LAYOUT, "tensor shape mismatch for rowmajor BF16 read");
        require(!IOSurfaceLock(sl.s, kIOSurfaceLockReadOnly, nullptr), ANE_IO,
                "IOSurfaceLock failed");
        const auto *base = static_cast<const unsigned char *>(IOSurfaceGetBaseAddress(sl.s));
        require(base != nullptr, ANE_IO, "null IOSurface base address");

        const float32x4_t vinv = vdupq_n_f32(inv_scale);
        const size_t plane_stride_u16 = t.plane_bytes / sizeof(uint16_t);
        const auto *src_base = reinterpret_cast<const uint16_t *>(base);

        size_t r = 0;
        for (; r + 4 <= rows_s; r += 4) {
            uint16_t *dst0 = bf16_sc + (r + 0) * cols_c;
            uint16_t *dst1 = bf16_sc + (r + 1) * cols_c;
            uint16_t *dst2 = bf16_sc + (r + 2) * cols_c;
            uint16_t *dst3 = bf16_sc + (r + 3) * cols_c;
            size_t c = 0;
            for (; c + 4 <= cols_c; c += 4) {
                float32x4_t c0 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 0) * plane_stride_u16 + r))),
                    vinv);
                float32x4_t c1 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 1) * plane_stride_u16 + r))),
                    vinv);
                float32x4_t c2 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 2) * plane_stride_u16 + r))),
                    vinv);
                float32x4_t c3 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 3) * plane_stride_u16 + r))),
                    vinv);

                float32x4x2_t t01 = vtrnq_f32(c0, c1);
                float32x4x2_t t23 = vtrnq_f32(c2, c3);
                float32x4_t row0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
                float32x4_t row1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
                float32x4_t row2 =
                    vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
                float32x4_t row3 =
                    vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));

                vst1_u16(dst0 + c, f32x4_to_bf16x4_rne(row0));
                vst1_u16(dst1 + c, f32x4_to_bf16x4_rne(row1));
                vst1_u16(dst2 + c, f32x4_to_bf16x4_rne(row2));
                vst1_u16(dst3 + c, f32x4_to_bf16x4_rne(row3));
            }
            for (; c < cols_c; ++c) {
                for (size_t k = 0; k < 4; ++k) {
                    _Float16 h;
                    std::memcpy(&h, src_base + c * plane_stride_u16 + r + k, 2);
                    float fv = static_cast<float>(h) * inv_scale;
                    uint32_t u;
                    std::memcpy(&u, &fv, sizeof(float));
                    u += 0x7FFFu + ((u >> 16) & 1u);
                    bf16_sc[(r + k) * cols_c + c] = static_cast<uint16_t>(u >> 16);
                }
            }
        }
        for (; r < rows_s; ++r) {
            for (size_t c = 0; c < cols_c; ++c) {
                _Float16 h;
                std::memcpy(&h, src_base + c * plane_stride_u16 + r, 2);
                float fv = static_cast<float>(h) * inv_scale;
                uint32_t u;
                std::memcpy(&u, &fv, sizeof(float));
                u += 0x7FFFu + ((u >> 16) & 1u);
                bf16_sc[r * cols_c + c] = static_cast<uint16_t>(u >> 16);
            }
        }

        require(!IOSurfaceUnlock(sl.s, kIOSurfaceLockReadOnly, nullptr), ANE_IO,
                "IOSurfaceUnlock failed");
    });
}

ane_status ane_read_bf16_rowmajor_add_scaled(ane_session *s, size_t index,
                                             const uint16_t *resid_bf16_sc, uint16_t *out_bf16_sc,
                                             size_t rows_s, size_t cols_c, float inv_scale,
                                             ane_error *e) {
    return guard(e, [&] {
        require(s && resid_bf16_sc && out_bf16_sc && index < s->current().outs.size(),
                ANE_ARGUMENT, "invalid session, ptr or output index");
        require(s->current().ready, ANE_STATE, "no current result");
        auto &sl = *s->current().outs[index];
        const auto &t = sl.t;
        require(t.dtype == ANE_FP16 && t.channels == cols_c && t.height == 1 &&
                    t.width == rows_s,
                ANE_LAYOUT, "tensor shape mismatch for rowmajor BF16 add read");
        require(!IOSurfaceLock(sl.s, kIOSurfaceLockReadOnly, nullptr), ANE_IO,
                "IOSurfaceLock failed");
        const auto *base = static_cast<const unsigned char *>(IOSurfaceGetBaseAddress(sl.s));
        require(base != nullptr, ANE_IO, "null IOSurface base address");

        const float32x4_t vinv = vdupq_n_f32(inv_scale);
        const size_t plane_stride_u16 = t.plane_bytes / sizeof(uint16_t);
        const auto *src_base = reinterpret_cast<const uint16_t *>(base);

        size_t r = 0;
        for (; r + 4 <= rows_s; r += 4) {
            const uint16_t *res0 = resid_bf16_sc + (r + 0) * cols_c;
            const uint16_t *res1 = resid_bf16_sc + (r + 1) * cols_c;
            const uint16_t *res2 = resid_bf16_sc + (r + 2) * cols_c;
            const uint16_t *res3 = resid_bf16_sc + (r + 3) * cols_c;
            uint16_t *dst0 = out_bf16_sc + (r + 0) * cols_c;
            uint16_t *dst1 = out_bf16_sc + (r + 1) * cols_c;
            uint16_t *dst2 = out_bf16_sc + (r + 2) * cols_c;
            uint16_t *dst3 = out_bf16_sc + (r + 3) * cols_c;
            size_t c = 0;
            for (; c + 4 <= cols_c; c += 4) {
                float32x4_t c0 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 0) * plane_stride_u16 + r))),
                    vinv);
                float32x4_t c1 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 1) * plane_stride_u16 + r))),
                    vinv);
                float32x4_t c2 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 2) * plane_stride_u16 + r))),
                    vinv);
                float32x4_t c3 = vmulq_f32(
                    vcvt_f32_f16(vreinterpret_f16_u16(
                        vld1_u16(src_base + (c + 3) * plane_stride_u16 + r))),
                    vinv);

                float32x4x2_t t01 = vtrnq_f32(c0, c1);
                float32x4x2_t t23 = vtrnq_f32(c2, c3);
                float32x4_t row0 = vaddq_f32(
                    vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])),
                    bf16x4_to_f32x4(vld1_u16(res0 + c)));
                float32x4_t row1 = vaddq_f32(
                    vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])),
                    bf16x4_to_f32x4(vld1_u16(res1 + c)));
                float32x4_t row2 = vaddq_f32(
                    vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])),
                    bf16x4_to_f32x4(vld1_u16(res2 + c)));
                float32x4_t row3 = vaddq_f32(
                    vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])),
                    bf16x4_to_f32x4(vld1_u16(res3 + c)));

                vst1_u16(dst0 + c, f32x4_to_bf16x4_rne(row0));
                vst1_u16(dst1 + c, f32x4_to_bf16x4_rne(row1));
                vst1_u16(dst2 + c, f32x4_to_bf16x4_rne(row2));
                vst1_u16(dst3 + c, f32x4_to_bf16x4_rne(row3));
            }
            for (; c < cols_c; ++c) {
                for (size_t k = 0; k < 4; ++k) {
                    _Float16 h;
                    std::memcpy(&h, src_base + c * plane_stride_u16 + r + k, 2);
                    uint32_t ru = static_cast<uint32_t>(resid_bf16_sc[(r + k) * cols_c + c]) << 16;
                    float rf;
                    std::memcpy(&rf, &ru, sizeof(float));
                    float fv = static_cast<float>(h) * inv_scale + rf;
                    uint32_t u;
                    std::memcpy(&u, &fv, sizeof(float));
                    u += 0x7FFFu + ((u >> 16) & 1u);
                    out_bf16_sc[(r + k) * cols_c + c] = static_cast<uint16_t>(u >> 16);
                }
            }
        }
        for (; r < rows_s; ++r) {
            for (size_t c = 0; c < cols_c; ++c) {
                _Float16 h;
                std::memcpy(&h, src_base + c * plane_stride_u16 + r, 2);
                uint32_t ru = static_cast<uint32_t>(resid_bf16_sc[r * cols_c + c]) << 16;
                float rf;
                std::memcpy(&rf, &ru, sizeof(float));
                float fv = static_cast<float>(h) * inv_scale + rf;
                uint32_t u;
                std::memcpy(&u, &fv, sizeof(float));
                u += 0x7FFFu + ((u >> 16) & 1u);
                out_bf16_sc[r * cols_c + c] = static_cast<uint16_t>(u >> 16);
            }
        }

        require(!IOSurfaceUnlock(sl.s, kIOSurfaceLockReadOnly, nullptr), ANE_IO,
                "IOSurfaceUnlock failed");
    });
}

ane_async_queue *ane_async_create(void) { return new ane_async_queue(); }

void ane_async_destroy(ane_async_queue *q) { delete q; }

ane_status ane_async_submit(ane_async_queue *q, ane_session *session) {
    if (!q || !session) {
        return ANE_ARGUMENT;
    }
    {
        std::lock_guard<std::mutex> lk(q->mu);
        q->pending.push_back(session);
    }
    q->cv_work.notify_one();
    return ANE_OK;
}

ane_status ane_async_wait(ane_async_queue *q, ane_error *e) {
    if (!q) {
        return ANE_ARGUMENT;
    }
    std::unique_lock<std::mutex> lk(q->mu);
    q->cv_done.wait(lk, [&]() { return !q->busy && q->pending.empty(); });
    ane_status st = q->last_status;
    if (st != ANE_OK && e) {
        *e = q->last_err;
    }
    q->last_status = ANE_OK;
    q->last_err.message[0] = 0;
    return st;
}

size_t ane_milblob_fp16_size(size_t elements) { return 128 + elements * sizeof(uint16_t); }

void ane_milblob_write_fp16(void *dst, const uint16_t *fp16_weights, size_t elements) {
    auto *b = static_cast<uint8_t *>(dst);
    std::memset(b, 0, 128);
    const uint32_t one = 1;
    const uint32_t ver = 2;
    const uint32_t magic = 0xdeadbeef;
    const uint32_t dtype_fp16 = 1;
    const uint64_t payload = static_cast<uint64_t>(elements) * 2ull;
    const uint64_t offset = 128ull;
    std::memcpy(b + 0, &one, 4);
    std::memcpy(b + 4, &ver, 4);
    std::memcpy(b + 64, &magic, 4);
    std::memcpy(b + 68, &dtype_fp16, 4);
    std::memcpy(b + 72, &payload, 8);
    std::memcpy(b + 80, &offset, 8);
    std::memcpy(b + 128, fp16_weights, payload);
}

void ane_milblob_write_bf16_to_fp16_scaled(void *dst, const uint16_t *bf16_weights,
                                           size_t elements, float scale) {
    auto *b = static_cast<uint8_t *>(dst);
    std::memset(b, 0, 128);
    const uint32_t one = 1;
    const uint32_t ver = 2;
    const uint32_t magic = 0xdeadbeef;
    const uint32_t dtype_fp16 = 1;
    const uint64_t payload = static_cast<uint64_t>(elements) * 2ull;
    const uint64_t offset = 128ull;
    std::memcpy(b + 0, &one, 4);
    std::memcpy(b + 4, &ver, 4);
    std::memcpy(b + 64, &magic, 4);
    std::memcpy(b + 68, &dtype_fp16, 4);
    std::memcpy(b + 72, &payload, 8);
    std::memcpy(b + 80, &offset, 8);
    auto *out_h = reinterpret_cast<uint16_t *>(b + 128);
    const float32x4_t vs = vdupq_n_f32(scale);
    size_t i = 0;
    for (; i + 4 <= elements; i += 4) {
        float32x4_t f = vmulq_f32(bf16x4_to_f32x4(vld1_u16(bf16_weights + i)), vs);
        vst1_u16(out_h + i, vreinterpret_u16_f16(vcvt_f16_f32(f)));
    }
    for (; i < elements; ++i) {
        uint32_t u = static_cast<uint32_t>(bf16_weights[i]) << 16;
        float fv;
        std::memcpy(&fv, &u, sizeof(float));
        _Float16 h = static_cast<_Float16>(fv * scale);
        std::memcpy(out_h + i, &h, 2);
    }
}
