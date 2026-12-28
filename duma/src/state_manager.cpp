// L0 通用设备持久状态管理器实现。
//
// 只有本文件接触 duma::cuda 的 alloc_dev / h2d / d2h / graph_* API；
// 上层（L2 执行器、L3 模型）经命名视图与语义化操作使用。非 CUDA 构建下
// cuda_gemv_stub.cpp 提供返回失败的桩，本类因此保持「设备状态未就绪」的
// 可链接语义。
#include "duma/state_manager.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "duma/cuda_gemv.h"

namespace duma {

struct StateManager::Impl {
    struct View {
        void*      dev = nullptr;
        size_t     elems = 0;
        bool       int32 = false;
        StateRole  role = StateRole::Data;
    };

    bool ready = false;
    size_t bytes = 0;
    void* slab = nullptr;
    void* exec = nullptr;
    std::string error;
    std::unordered_map<std::string, View> views;
    std::vector<std::string> step_regions;   // 逐 token 可变区名字
    void*  rope_cos_dev = nullptr;
    void*  rope_sin_dev = nullptr;
    void*  pos_dev = nullptr;

    bool fail(const char* what) {
        error = what;
        return false;
    }
    bool fail(const std::string& what) {
        error = what;
        return false;
    }
    bool write(void* dst, const void* src, size_t nbytes) {
        if (nbytes == 0) return true;
        if (!dst || !src) return fail("h2d: null pointer");
        if (!duma::cuda::h2d(dst, src, nbytes)) return fail("h2d failed");
        return true;
    }
    bool read(void* dst, const void* src, size_t nbytes) {
        if (nbytes == 0) return true;
        if (!dst || !src) return fail("d2h: null pointer");
        if (!duma::cuda::d2h(dst, src, nbytes)) return fail("d2h failed");
        return true;
    }
    // 分块清零：大 KV cache（GB 级）不能一次性在主机侧分配等量零缓冲。
    bool write_zeros(void* dst, size_t nbytes) {
        if (nbytes == 0) return true;
        if (!dst) return fail("write_zeros: null pointer");
        const size_t chunk = 1u << 22;   // 4MB
        std::vector<uint8_t> zeros(std::min(nbytes, chunk), 0);
        uint8_t* p = static_cast<uint8_t*>(dst);
        for (size_t off = 0; off < nbytes; off += zeros.size()) {
            const size_t n = std::min(zeros.size(), nbytes - off);
            if (!write(p + off, zeros.data(), n)) return false;
        }
        return true;
    }
    const View* find(const std::string& name) const {
        auto it = views.find(name);
        return it == views.end() ? nullptr : &it->second;
    }
};

StateManager::StateManager() : impl_(new Impl) {}
StateManager::~StateManager() { release(); }

bool StateManager::ready() const { return impl_->ready; }
size_t StateManager::bytes() const { return impl_->bytes; }
const char* StateManager::error() const { return impl_->error.c_str(); }

void StateManager::release() {
    if (impl_->exec) {
        duma::cuda::graph_destroy(impl_->exec);
        impl_->exec = nullptr;
    }
    if (impl_->slab) duma::cuda::free_dev(impl_->slab);
    *impl_ = Impl{};
}

bool StateManager::init(const StateSpec& spec) {
    release();
    Impl& s = *impl_;
    if (spec.max_ctx <= 0 || spec.regions.empty())
        return s.fail("state spec: invalid shapes");
    // 上下文容量预检：scores 走每 block 共享内存，装不下 max_ctx 时
    // 拒绝启用设备状态（调用方整体回退 host），绝不静默截断历史。
    if (!duma::cuda::attention_prepare(spec.max_ctx))
        return s.fail("attention_prepare: shared memory cannot hold max_ctx");

    constexpr size_t kAlign = 256;
    size_t off = 0;
    for (const auto& r : spec.regions) {
        if (r.name.empty() || r.elems == 0)
            return s.fail("state spec: empty region name or elems");
        if (s.views.count(r.name))
            return s.fail("state spec: duplicate region name " + r.name);
        if (r.role == StateRole::Position && !r.int32)
            return s.fail("state spec: position region must be int32");
        if (r.role != StateRole::Position && r.int32)
            return s.fail("state spec: only position region may be int32");
        // 初始化契约：不上传就必须清零。两者都没给时设备内容是未定义值，
        // 会静默污染全部后续计算（旧实现由 L0 硬编码每段初始化兜住了）。
        if (!r.host_init && !r.zero_init)
            return s.fail("state spec: region without init " + r.name);
        // 特殊角色各只允许一个区域，避免 step_refs 静默绑定到最后一个。
        if (r.role != StateRole::Data && r.role != StateRole::StepParam) {
            for (const auto& prev : spec.regions) {
                if (&prev >= &r) break;
                if (prev.role == r.role)
                    return s.fail("state spec: duplicate role for " + r.name);
            }
        }
        const size_t elem_size = r.int32 ? sizeof(int32_t) : sizeof(float);
        off = (off + kAlign - 1) / kAlign * kAlign;
        s.views[r.name] = {nullptr, r.elems, r.int32, r.role};
        if (r.role != StateRole::Data) s.step_regions.push_back(r.name);
        off += r.elems * elem_size;
    }
    const size_t total = (off + kAlign - 1) / kAlign * kAlign;
    if (!duma::cuda::alloc_dev(total, &s.slab))
        return s.fail("alloc_dev failed");
    s.bytes = total;

    // 单块 slab 内按声明顺序绑定各命名视图，并执行初始上传/清零。
    off = 0;
    for (const auto& r : spec.regions) {
        off = (off + kAlign - 1) / kAlign * kAlign;
        const size_t elem_size = r.int32 ? sizeof(int32_t) : sizeof(float);
        const size_t nbytes = r.elems * elem_size;
        void* base = static_cast<uint8_t*>(s.slab) + off;
        s.views[r.name].dev = base;
        if (r.role == StateRole::RopeCos)  s.rope_cos_dev = base;
        if (r.role == StateRole::RopeSin)  s.rope_sin_dev = base;
        if (r.role == StateRole::Position) s.pos_dev = base;
        if (r.host_init) {
            if (!s.write(base, r.host_init, nbytes)) goto fail_cleanup;
        } else if (r.zero_init) {
            if (!s.write_zeros(base, nbytes)) goto fail_cleanup;
        }
        off += nbytes;
    }
    s.error.clear();
    s.ready = true;
    return true;

fail_cleanup: {
    const std::string reason = s.error;
    release();   // 释放半成品，绝不留下「部分状态在设备」的残局
    impl_->error = reason.empty() ? "state init failed" : reason;
    return false;
}
}

float* StateManager::f32(const std::string& name) const {
    if (!impl_->ready) return nullptr;
    const Impl::View* v = impl_->find(name);
    return (v && !v->int32) ? static_cast<float*>(v->dev) : nullptr;
}
int* StateManager::i32(const std::string& name) const {
    if (!impl_->ready) return nullptr;
    const Impl::View* v = impl_->find(name);
    return (v && v->int32) ? static_cast<int*>(v->dev) : nullptr;
}
size_t StateManager::elems(const std::string& name) const {
    if (!impl_->ready) return 0;
    const Impl::View* v = impl_->find(name);
    return v ? v->elems : 0;
}

bool StateManager::upload(void* dst, const void* src, size_t nbytes) {
    if (!impl_->ready || !dst || !src) return impl_->fail("upload: not ready");
    return impl_->write(dst, src, nbytes);
}
bool StateManager::download(void* dst, const void* src, size_t nbytes) {
    if (!impl_->ready || !dst || !src) return impl_->fail("download: not ready");
    return impl_->read(dst, src, nbytes);
}
bool StateManager::upload_region(const std::string& name, const void* src,
                                 size_t nbytes) {
    if (!impl_->ready) return impl_->fail("upload_region: not ready");
    const Impl::View* v = impl_->find(name);
    if (!v || !v->dev) return impl_->fail("upload_region: unknown " + name);
    const size_t elem_size = v->int32 ? sizeof(int32_t) : sizeof(float);
    const size_t full = v->elems * elem_size;
    if (nbytes == 0) nbytes = full;
    if (nbytes > full) return impl_->fail("upload_region: size overflow " + name);
    return impl_->write(v->dev, src, nbytes);
}
bool StateManager::zero_span(const StateZeroSpan& span) {
    if (!impl_->ready) return impl_->fail("zero: not ready");
    const Impl::View* v = impl_->find(span.name);
    if (!v || !v->dev) return impl_->fail("zero: unknown " + span.name);
    const size_t elem_size = v->int32 ? sizeof(int32_t) : sizeof(float);
    if (span.offset_elems > v->elems)
        return impl_->fail("zero: offset overflow " + span.name);
    const size_t avail = v->elems - span.offset_elems;
    const size_t n = span.elems == 0 ? avail : std::min(span.elems, avail);
    uint8_t* base = static_cast<uint8_t*>(v->dev) + span.offset_elems * elem_size;
    return impl_->write_zeros(base, n * elem_size);
}

bool StateManager::begin_step(const std::vector<StateStepUpload>& updates,
                              int pos) {
    if (!impl_->ready) return impl_->fail("begin_step: not ready");
    for (const auto& u : updates) {
        if (!u.host_src || u.elems == 0)
            return impl_->fail("begin_step: null step upload");
        const Impl::View* v = impl_->find(u.name);
        if (!v || !v->dev || v->int32 || u.elems > v->elems)
            return impl_->fail("begin_step: region mismatch " + u.name);
        if (!impl_->write(v->dev, u.host_src, u.elems * sizeof(float)))
            return false;
    }
    if (!impl_->pos_dev)
        return impl_->fail("begin_step: missing position region");
    return impl_->write(impl_->pos_dev, &pos, sizeof(int));
}

StepRefs StateManager::step_refs() const {
    if (!impl_->ready) return {};
    return {static_cast<const float*>(impl_->rope_cos_dev),
            static_cast<const float*>(impl_->rope_sin_dev),
            static_cast<const int*>(impl_->pos_dev)};
}
bool StateManager::step_ready() const {
    if (!impl_->ready) return false;
    return impl_->rope_cos_dev && impl_->rope_sin_dev && impl_->pos_dev;
}

bool StateManager::prepare_trial(float* host_x, float* dev_x, size_t x_elems,
                                 float* host_pe, float* dev_pe,
                                 size_t pe_elems) {
    if (!impl_->ready || !host_x || !dev_x)
        return impl_->fail("prepare_trial: not ready");
    // capture 会真实执行一次 kernel：输入槽与 rope 表必须是确定值。
    std::memset(host_x, 0, x_elems * sizeof(float));
    if (!impl_->write_zeros(dev_x, x_elems * sizeof(float))) return false;
    if (host_pe && dev_pe && pe_elems > 0) {
        std::memset(host_pe, 0, pe_elems * sizeof(float));
        if (!impl_->write_zeros(dev_pe, pe_elems * sizeof(float))) return false;
    }
    for (const auto& name : impl_->step_regions)
        if (!zero(name)) return false;
    return true;
}

bool StateManager::discard_trial(const std::vector<StateZeroSpan>& spans) {
    if (!impl_->ready) return impl_->fail("discard_trial: not ready");
    for (const auto& sp : spans)
        if (!zero_span(sp)) return false;
    return true;
}

bool StateManager::clear_state(const std::vector<std::string>& names) {
    if (!impl_->ready) return impl_->fail("clear_state: not ready");
    for (const auto& name : names)
        if (!zero(name)) return false;
    return true;
}

bool StateManager::begin_capture() {
    if (!impl_->ready) return false;
    return duma::cuda::graph_begin_capture();
}
void* StateManager::end_capture() {
    if (!impl_->ready) return nullptr;
    impl_->exec = duma::cuda::graph_end_capture();
    return impl_->exec;
}
void StateManager::launch() {
    if (impl_->exec) duma::cuda::graph_launch(impl_->exec);
}
bool StateManager::recorded() const { return impl_->exec != nullptr; }

} // namespace duma
