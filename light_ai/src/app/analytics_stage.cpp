#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#include "app/analytics_stage.hpp"

namespace
{
    // Per-source box-log path: with several sources "boxes.csv" becomes
    // "boxes_s1.csv" (suffix before extension; dotfiles and dotted parent dirs preserved).
    std::string source_box_log( const std::string& path, int idx, int nsrc )
    {
        if ( path.empty() || nsrc <= 1 )
            return path;
        const std::filesystem::path p( path );
        const std::string suf = "_s" + std::to_string( idx );
        return ( p.parent_path() / ( p.stem().string() + suf + p.extension().string() ) ).string();
    }
}  // namespace

AnalyticsStage::AnalyticsStage( const Log& log ) : log_( log ) {}


void AnalyticsStage::init_box_logs( const std::string& box_log, int nsrc, bool write_ts )
{
    const int count = std::clamp( nsrc, 1, static_cast<int>( kMaxSources ) );
    for ( int s = 0; s < count; ++s )
    {
        BoxSmoother& smoother = an_[static_cast<size_t>( s )].smoother;
        smoother.set_log( source_box_log( box_log, s, count ), log_ );
        if ( write_ts && !box_log.empty() )
            smoother.set_ts_log( source_box_log( box_log, s, count ) + ".ts", log_ );
    }
}

bool AnalyticsStage::sync_attach_seq( int src, uint32_t seq ) noexcept
{
    const auto idx = static_cast<size_t>( src );
    if ( seq == an_[idx].seen_attach_seq )
        return false;
    an_[idx].seen_attach_seq = seq;
    return true;
}

void AnalyticsStage::process( const InferResult& res, const FrameView& view ) noexcept
{
    SourceAnalytics& ss = an_[static_cast<size_t>( res.job.src_idx )];
    // Preserve deterministic nominal dt when --box-log (Layer A replay) is active.
    ss.smoother.update( res.dets, dets_, ss.smoother.has_log() ? -1 : res.job.ts_us );
    ss.smoother.log_frame( res.job.frame, res.dets, dets_, res.job.ts_us, view.src_w, view.src_h );
    // Anti-jitter stage 1: the Kalman tracker consumes RAW person detections;
    // dets_ stays the BoxSmoother output for non-person drawing and --box-log.
    ss.tracker.update( res.dets, res.job.ts_us, trajs_, view.src_w, view.src_h );
}

void AnalyticsStage::reset_source_analytics( int src ) noexcept
{
    if ( src < 0 || src >= kMaxSources )
        return;
    const auto idx = static_cast<size_t>( src );
    an_[idx].tracker.reset();
    an_[idx].smoother.reset();
    trajs_.clear();
}
