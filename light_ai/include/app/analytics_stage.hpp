// AnalyticsStage: per-source smoothing and tracking (BoxSmoother, Tracker)
// and preallocated DetList / TrajList buffers. Extracted from Pipeline.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "core/detection.hpp"
#include "core/frame_view.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/track.hpp"
#include "core/tracker.hpp"
#include "npu/infer_slot.hpp"
#include "render/box_smoother.hpp"

class AnalyticsStage : private NonMovable<AnalyticsStage>
{
public:
    enum
    {
        kMaxSources = ::kMaxSources
    };

private:
    struct SourceAnalytics
    {
        BoxSmoother smoother {};
        Tracker tracker {};
        uint32_t seen_attach_seq = 0;
        int frames = 0;  // frames dispatched from this source (cal/box-log index)
    };

public:
    explicit AnalyticsStage( const Log& log );
    ~AnalyticsStage() = default;


    // Opens per-source --box-log files at run() start; write_ts adds the
    // <file>.ts sidecar of each (--box-log-ts).
    void init_box_logs( const std::string& box_log, int nsrc, bool write_ts = false );

    // Updates seen_attach_seq for src; returns true when a new attach was observed.
    bool sync_attach_seq( int src, uint32_t seq ) noexcept;

    int frame_count( int src ) const noexcept { return an_[static_cast<size_t>( src )].frames; }
    int next_frame_index( int src ) noexcept { return an_[static_cast<size_t>( src )].frames++; }

    // Runs BoxSmoother and Tracker for one NPU result.
    void process( const InferResult& res, const FrameView& view ) noexcept;

    void reset_source_analytics( int src ) noexcept;

    const DetList& dets() const noexcept { return dets_; }
    const TrajList& trajs() const noexcept { return trajs_; }
    const Tracker& tracker( int src ) const noexcept { return an_[static_cast<size_t>( src )].tracker; }

private:
    const Log& log_;
    std::array<SourceAnalytics, kMaxSources> an_ {};
    DetList dets_ {};
    TrajList trajs_ {};
};
