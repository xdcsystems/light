// AnalyticsStage: per-source smoothing and tracking (BoxSmoother, Tracker),
// preallocated DetList / TrajList buffers, optional Re-ID worker, and
// cross-camera GlobalTrackTable. Extracted from Pipeline.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>

#include "config/config.hpp"
#include "core/detection.hpp"
#include "core/frame_view.hpp"
#include "core/global_track.hpp"
#include "core/net_perf.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/track.hpp"
#include "core/tracker.hpp"
#include "media/rga_resizer.hpp"
#include "npu/infer_slot.hpp"
#include "npu/reid_worker.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/unique_fd.hpp"
#include "render/box_smoother.hpp"

class AnalyticsStage : private NonMovable<AnalyticsStage>
{
public:
    enum
    {
        kMaxSources = reid_cfg::kMaxSources
    };

private:
    struct SourceAnalytics
    {
        BoxSmoother smoother {};
        Tracker tracker {};
        uint32_t seen_attach_seq = 0;
        int frames = 0;  // frames dispatched from this source (cal/box-log index)
    };

    // The RGB888 pass-1 dma-buf of two-pass Re-ID crops: only RGA writes and
    // reads it, it is never mapped. fd < 0: none (one pass is enough).
    struct ReidAuxBuf : private NonMovable<ReidAuxBuf>
    {
        ReidAuxBuf() = default;
        ~ReidAuxBuf() { reset(); }
        void reset() noexcept;

    public:
        light_ai::platform::UniqueFd fd;
        bool dma32 = false;  // from system-dma32: usable by RGA2
    };

public:
    explicit AnalyticsStage( const Log& log );
    ~AnalyticsStage() = default;

    // Configures model dimensions, global track similarity threshold, and
    // starts the optional Re-ID worker when enabled and within RGA limits.
    // reid_npu_mx: InferencePool::shared_reid_mutex() for the worker; it must outlive this stage.
    void init( const InferConfig& cfg, int model_w, int model_h, int pool_size,
               light_ai::platform::PiMutex* reid_npu_mx = nullptr );

    // Opens per-source --box-log files at run() start; write_ts adds the
    // <file>.ts sidecar of each (--box-log-ts).
    void init_box_logs( const std::string& box_log, int nsrc, bool write_ts = false );

    // Opens the --reid-log CSV (one file for all sources) at run() start and
    // writes its header; an empty path leaves the logging off.
    void init_reid_log( const std::string& path );

    // Updates seen_attach_seq for src; returns true when a new attach was observed.
    bool sync_attach_seq( int src, uint32_t seq ) noexcept;

    int frame_count( int src ) const noexcept { return an_[static_cast<size_t>( src )].frames; }
    int next_frame_index( int src ) noexcept { return an_[static_cast<size_t>( src )].frames++; }
    bool has_reid() const noexcept { return reid_worker_.has_value(); }
    ReidPerfWindow take_reid_perf() noexcept;

    // Runs BoxSmoother, Tracker, and optional Re-ID stage for one NPU result.
    void process( const InferResult& res, const FrameView& view, const RgaResizer& rga ) noexcept;

    void reset_source_analytics( int src, int64_t ts_us ) noexcept;

    const DetList& dets() const noexcept { return dets_; }
    const TrajList& trajs() const noexcept { return trajs_; }
    const Tracker& tracker( int src ) const noexcept { return an_[static_cast<size_t>( src )].tracker; }

private:
    void start_reid( const InferConfig& cfg, int pool_size, light_ai::platform::PiMutex* reid_npu_mx = nullptr );
    // Fills reid_aux_ with a dma-buf of bytes, system-dma32 first; false: none.
    bool alloc_reid_aux( size_t bytes ) noexcept;
    void drain_reid_results() noexcept;
    void write_reid_decision( const ReidDecision& d ) noexcept;
    int acquire_reid_slot( int src, int cam_cap ) noexcept;
    void run_reid_stage( const FrameView& view, int frame, bool rga_ok, const RgaResizer& rga ) noexcept;

private:
    const Log& log_;
    std::array<SourceAnalytics, kMaxSources> an_ {};
    DetList dets_ {};
    TrajList trajs_ {};
    ReidAuxBuf reid_aux_ {};  // declared before reid_worker_: destroyed after it
    std::optional<ReidWorker> reid_worker_ {};
    GlobalTrackTable global_tracks_ {};
    ErrorThrottle reid_crop_fail_ {};
    ReidPerfWindow reid_perf_ {};
    std::ofstream reid_log_ {};  // --reid-log; not open: no decision is collected
    int model_w_ = 0;
    int model_h_ = 0;
    int nsrc_ = 1;
};
