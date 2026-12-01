// RKNN Re-ID embedding worker: wraps one RknnEngine (with 4 zero-copy input slots
// and native FP32/FP16/INT8 output support) and a BasicReidQueue background thread.

#pragma once

#include <array>
#include <atomic>
#include <cstdint>

#include "core/frame_view.hpp"    // TensorRef
#include "core/global_track.hpp"  // ReidJob, ReidResult, reid_cfg
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "npu/reid_queue.hpp"
#include "npu/rknn_engine.hpp"
#include "platform/pi_mutex.hpp"

class ReidWorker : private NonMovable<ReidWorker>
{
    struct EngineRunner
    {
        bool operator()( const ReidJob& job, ReidResult& res ) noexcept;

    public:
        RknnEngine* engine = nullptr;
        std::atomic<uint64_t>* max_ns = nullptr;
        light_ai::platform::PiMutex* npu_core_mx = nullptr;  // nullptr: Re-ID has its NPU core to itself
        const Log* log = nullptr;
        uint64_t err_cnt = 0;
    };

    struct LittleCorePin
    {
        const Log* log = nullptr;
        void operator()() const noexcept;
    };

public:
    // npu_core_mx: InferencePool::shared_reid_mutex(), held around run() alone; it must outlive the worker.
    ReidWorker( const char* model_path, int pool_size, int infer_core, const Log& log,
                light_ai::platform::PiMutex* npu_core_mx = nullptr );
    ~ReidWorker() = default;

    int input_width() const noexcept { return engine_.input_width(); }
    int input_height() const noexcept { return engine_.input_height(); }

    TensorRef input_tensor( int slot ) const noexcept { return engine_.input_tensor( slot ); }
    int inflight_for( int src ) const noexcept { return queue_.inflight_for( src ); }
    int free_slot_count() const noexcept { return queue_.free_slot_count(); }
    int try_acquire_slot() noexcept { return queue_.try_acquire_slot(); }
    void release_slot( int slot ) noexcept { queue_.release_slot( slot ); }
    bool submit( const ReidJob& job ) noexcept { return queue_.submit( job ); }
    bool poll_result( ReidResult& out ) noexcept { return queue_.poll_result( out ); }
    double take_max_ms() noexcept;

private:
    RknnEngine engine_;
    std::atomic<uint64_t> max_ns_ { 0 };
    BasicReidQueue<EngineRunner, LittleCorePin> queue_;
};
