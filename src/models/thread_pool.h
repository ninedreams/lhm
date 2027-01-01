// CPU 张量并行线程池：持久 worker + fork-join + 自适应自旋等待。
//
// 并行模型：n 个 CPU，每个 CPU 处理 1/n 的数据；最后一段吸收余数
// （可能不对齐）。例：n=10, nt=3 -> [0,3) [3,6) [6,10)。
//
// 等待策略：decode 每 token 发起数百次 fork-join
// （每层 ~10 次 wgemv/wgemv2 × 层数），condvar 纯 futex 睡眠/唤醒的
// 内核开销实测占 ~21%（futex + finish_task_switch）。改为自适应自旋：
// worker 与主线程先围绕常驻 L1 的原子量自旋（pause/yield），超时才
// 回退 futex 睡眠（分片唤醒，不丢事件）。层间间隔（数十 µs）内自旋
// 几乎必然命中，futex 流量趋近零；长空档（等用户输入等）自动睡眠。
//
// 由 ModelBase::parallel_for 使用；worker 数 = 模型计算线程数
// （hw - reserve_cpus，见 ModelConfig::reserve_cpus）。
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define LHM_CPU_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define LHM_CPU_RELAX() __asm__ __volatile__("yield" ::: "memory")
#else
#define LHM_CPU_RELAX() std::atomic_signal_fence(std::memory_order_seq_cst)
#endif

namespace lhm {

class ThreadPool {
public:
    // num_threads 个持久 worker（>=1；调用方保证传入计算线程数）。
    explicit ThreadPool(int num_threads) {
        if (num_threads < 1) num_threads = 1;
        const int n = num_threads;
        workers_.reserve((size_t)n);
        for (int i = 0; i < n; ++i)
            workers_.emplace_back([this, i] { worker_loop(i); });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }

    ThreadPool(const ThreadPool&)            = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // worker 线程数（调用方用于决定分片数）
    int num_workers() const { return (int)workers_.size(); }

    // 将 [0, n) 分成 chunks 段并行执行 fn(r0, r1)：
    //   第 i 段 = [i*(n/chunks), (i+1)*(n/chunks))，最后一段到 n（含
    //   余数，可能不对齐）。fn 只读写自己段内的数据（须线程安全）。
    // chunks<=1 时直接串行。阻塞至全部段完成。
    //
    // 嵌套调用（worker 线程内再 parallel_chunks）：本线程池只有固定 N 个
    // worker，若 worker 在 fn 里再发布一代任务并等待 N 个 worker 全部
    // 完成，则它自己正阻塞等待、无法执行新任务 —— 永久死锁。典型触发：
    // drafter inject 按 token 分片，片内 wgemv 又按行分片。检测调用方是
    // 本线程池 worker 时退化为当前线程串行执行整个区间（结果与并行一致，
    // 只是放弃这一层的并行度；外层仍并行）。
    template <typename F>
    void parallel_chunks(int chunks, int64_t n, F&& fn) {
        if (n <= 0) return;
        if (in_worker()) {          // 嵌套调用：串行，杜绝自我等待死锁
            fn(0, n);
            return;
        }
        if (chunks > (int)workers_.size())
            chunks = (int)workers_.size();
        if (chunks <= 1) {
            fn(0, n);
            return;
        }
        const int     nt    = chunks;
        const int64_t chunk = n / nt;  // 每 CPU 1/n

        // 发布新一代任务。job_ 的写入在 gen_ release-store 之前完成，
        // worker acquire 读到新 gen 后再读 job_，happens-before 成立。
        // 主线程必须等上一代 completed_==N 才能到这里（调用方阻塞语
        // 义保证），此时没有 worker 还在读旧 job_。
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = make_job(fn, nt, chunk, n);
            completed_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();

        // 自适应等待全部 worker 完成：先自旋（覆盖常见毫秒级任务），
        // 超时回退 futex 分片睡眠（最后完成的 worker 持锁唤醒，不丢）。
        const int N = (int)workers_.size();
        int      spins = 0;
        while (completed_.load(std::memory_order_acquire) < N) {
            if (++spins < kMaxSpinMain) {
                LHM_CPU_RELAX();
                continue;
            }
            std::unique_lock<std::mutex> lk(m_);
            // 只有真正要睡时才告诉 worker「有人在等」：本 op 的热路径
            // 几乎总是自旋命中，省掉每个 fork-join 的一次 mutex +
            // futex 唤醒。
            main_waiting_.store(1, std::memory_order_relaxed);
            done_cv_.wait_for(lk, kSleepSlice, [&] {
                return completed_.load(std::memory_order_acquire) >= N;
            });
            main_waiting_.store(0, std::memory_order_relaxed);
        }
    }

private:
    // 当前线程是否为本池 worker（含所有 ThreadPool 实例：同一线程同一时刻
    // 只会处于一个 worker_loop 中，跨实例判断也能防止互等死锁）。
    static bool& in_worker_flag() {
        static thread_local bool flag = false;
        return flag;
    }
    static bool in_worker() { return in_worker_flag(); }

    void worker_loop(int id) {
        struct WorkerGuard {
            explicit WorkerGuard(bool& f) : ref(f) { ref = true; }
            ~WorkerGuard() { ref = false; }
            bool& ref;
        };
        WorkerGuard guard(in_worker_flag());
        (void)id;
        uint64_t seen  = 0;
        int      spins = 0;
        for (;;) {
            // 自适应等待新任务：先自旋，超时回退 futex 睡眠。
            // 注意：自旋预算只在"新任务链开始"时重置（下方 g != seen
            // 分支），futex 超时后必须保持饱和——否则空闲 worker 会
            // 陷入"自旋 23ms + 睡 200µs"的循环，空闲也烧满 CPU。
            for (;;) {
                const uint64_t g = gen_.load(std::memory_order_acquire);
                if (g != seen) {
                    seen  = g;
                    spins = 0;  // 新任务链开始：恢复自旋模式（覆盖 op 间隙）
                    break;
                }
                if (stop_.load(std::memory_order_acquire)) return;
                if (spins < kMaxSpinWorker) {
                    ++spins;
                    LHM_CPU_RELAX();
                    continue;
                }
                // 自旋预算耗尽：futex 睡眠等待新任务，spins 保持饱和
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait_for(lk, kSleepSlice, [&] {
                    return gen_.load(std::memory_order_acquire) != seen ||
                           stop_.load(std::memory_order_acquire);
                });
                // 循环回顶部重查 gen_/stop_；futex 路径的 seen 推进
                // 由顶部 g != seen 分支统一处理（不会重复执行同一代）
            }

            // 读 job_：主线程只在 completed_==N（本 worker 尚未完成
            // 本代计数）后才写下一代 job_，此处无并发写，无需持锁。
            const Job jb = job_;
            if (jb.run) jb.run(jb.ctx, id, jb.nt, jb.chunk, jb.n);
            const bool last =
                completed_.fetch_add(1, std::memory_order_acq_rel) + 1 ==
                (int)workers_.size();
            // 主线程通常还在自旋：没有等待者就不要进 mutex/notify。
            if (last && main_waiting_.load(std::memory_order_relaxed) != 0) {
                std::lock_guard<std::mutex> lk(m_);
                done_cv_.notify_all();  // 持锁唤醒，配合 wait_for 谓词
            }
        }
    }

    // 一代任务的类型擦除容器：函数指针 + void* ctx + 分片参数。
    // 原来是 std::function<void(int)>：每个 fork-join 都要堆分配一次
    // 闭包（capture 超过 SBO 上限）。每 token 数百次 fork-join，这部分
    // malloc/free 直接落在热路径上；改成 POD 拷贝后零分配。
    struct Job {
        void (*run)(const void*, int, int, int64_t, int64_t) = nullptr;
        const void* ctx = nullptr;
        int         nt = 0;
        int64_t     chunk = 0;
        int64_t     n = 0;
    };

    template <typename F>
    static void job_thunk(const void* p, int wid, int nt, int64_t chunk,
                          int64_t n) {
        if (wid >= nt) return;
        const F&      fn = *static_cast<const F*>(p);
        const int64_t r0 = (int64_t)wid * chunk;
        // 最后一个 worker 吸收余数：r1 到 n，可能不对齐
        const int64_t r1 = (wid == nt - 1) ? n : r0 + chunk;
        if (r0 < r1) fn(r0, r1);
    }

    template <typename F>
    static Job make_job(F& fn, int nt, int64_t chunk, int64_t n) {
        using G = std::remove_reference_t<F>;
        Job j;
        j.run   = &job_thunk<G>;
        j.ctx   = static_cast<const void*>(std::addressof(fn));
        j.nt    = nt;
        j.chunk = chunk;
        j.n     = n;
        return j;
    }

    // 自旋上限：worker 自旋须覆盖层内 op 间隙（attention/deltanet
    // 计算 1-2ms），否则每次 wgemv 前 worker 睡眠唤醒 10-50µs +
    // straggler 效应，实测吃掉 ~45% CPU（300+ 次 fork-join/token）。
    // pause 指令 ~38 周期：300k 次 ≈ 2.3ms。主线程更长（覆盖整段
    // 毫秒级任务）。长空档（token 间/等输入）仍会回退 futex 睡眠。
    // 不同的cpu和架构需要实测，可能才能达到最优化。
    static constexpr int kMaxSpinWorker = 3000000;
    static constexpr int kMaxSpinMain   = 2000000;
    static constexpr std::chrono::microseconds kSleepSlice{200};

    std::vector<std::thread> workers_;
    std::mutex               m_;
    std::condition_variable  cv_, done_cv_;
    Job                      job_;
    std::atomic<int>         completed_{0};
    std::atomic<int>         main_waiting_{0};
    std::atomic<uint64_t>    gen_{0};
    std::atomic<bool>        stop_{false};
};

} // namespace lhm
