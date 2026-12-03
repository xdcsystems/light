#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <string>

#include "app/analytics_stage.hpp"
#include "core/fixed_fmt.hpp"
#include "core/rga_limits.hpp"
#include "core/status.hpp"
#include "media/dma_heap.hpp"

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

    // The aux image of one Re-ID crop, sized from the even ROI sides crop_resize uses; {} with no aux buffer.
    RgaResizer::AuxImage reid_crop_aux( int fd, bool dma32, const LbGeom& srect, int rw, int rh ) noexcept
    {
        if ( fd < 0 )
            return {};
        return { fd, rga_limits::reid_aux_side( rga_limits::even_down( srect.w ), rw ),
                 rga_limits::reid_aux_side( rga_limits::even_down( srect.h ), rh ), dma32 };
    }
}  // namespace

void AnalyticsStage::ReidAuxBuf::reset() noexcept
{
    fd.reset();
    dma32 = false;
}

AnalyticsStage::AnalyticsStage( const Log& log ) : log_( log ) {}

void AnalyticsStage::init( const InferConfig& cfg, int model_w, int model_h, int pool_size,
                           light_ai::platform::PiMutex* reid_npu_mx )
{
    model_w_ = model_w;
    model_h_ = model_h;
    global_tracks_.set_sim_thr( cfg.reid_thr );
    if ( !cfg.reid_model.empty() )
        start_reid( cfg, pool_size, reid_npu_mx );
}

void AnalyticsStage::init_box_logs( const std::string& box_log, int nsrc, bool write_ts )
{
    nsrc_ = std::clamp( nsrc, 1, static_cast<int>( kMaxSources ) );
    for ( int s = 0; s < nsrc_; ++s )
    {
        BoxSmoother& smoother = an_[static_cast<size_t>( s )].smoother;
        smoother.set_log( source_box_log( box_log, s, nsrc_ ), log_ );
        if ( write_ts && !box_log.empty() )
            smoother.set_ts_log( source_box_log( box_log, s, nsrc_ ) + ".ts", log_ );
    }
}

void AnalyticsStage::init_reid_log( const std::string& path )
{
    if ( path.empty() )
        return;
    reid_log_.open( path );  // overwrite: each run starts clean
    if ( !reid_log_.is_open() )
    {
        log_.warn() << "reid: reid-log open failed for '" << path << "' - decision logging disabled\n";
        return;
    }
    reid_log_ << "frame,ts_us,src,local_id,gen,global_id,best_gid,best_sim,second_sim,cur_sim,decision,crop_w,crop_h\n";
}

bool AnalyticsStage::sync_attach_seq( int src, uint32_t seq ) noexcept
{
    const auto idx = static_cast<size_t>( src );
    if ( seq == an_[idx].seen_attach_seq )
        return false;
    an_[idx].seen_attach_seq = seq;
    return true;
}

// Re-ID crops come from the detector tensor. A tensor within 8x of the Re-ID
// input needs one RGA pass per crop; up to 64x, crop_resize takes two passes
// through reid_aux_. Beyond 64x, or with no aux buffer, a part of the crops
// would fail, so Re-ID stays off and recognition runs on without it.
void AnalyticsStage::start_reid( const InferConfig& cfg, int pool_size, light_ai::platform::PiMutex* reid_npu_mx )
{
    reid_aux_.reset();
    reid_worker_.emplace( cfg.reid_model.c_str(), pool_size, cfg.core, log_, reid_npu_mx );
    const int rw = reid_worker_->input_width();
    const int rh = reid_worker_->input_height();
    if ( !rga_limits::reid_crop_needs_aux( model_w_, model_h_, rw, rh ) )
        return;
    if ( !rga_limits::reid_crop_fits_two_pass( model_w_, model_h_, rw, rh ) )
    {
        log_.error() << "reid: detector input " << model_w_ << 'x' << model_h_ << " is over " << rga_limits::kMaxTwoPassRatio
                     << "x the Re-ID input " << rw << 'x' << rh
                     << " on a side (the two-pass RGA crop limit) - Re-ID off, worker released\n";
        reid_worker_.reset();
        return;
    }
    const size_t bytes = rga_limits::reid_aux_bytes( model_w_, model_h_, rw, rh );
    if ( !alloc_reid_aux( bytes ) )
    {
        reid_aux_.reset();
        reid_worker_.reset();
        return;
    }
    log_.info() << "reid: two-pass RGA crop on, aux " << bytes << " bytes from "
                << ( reid_aux_.dma32 ? "system-dma32" : "system" ) << '\n';
}

bool AnalyticsStage::alloc_reid_aux( size_t bytes ) noexcept
{
    const int fd32 = dma::alloc_dma_heap_fd( "/dev/dma_heap/system-dma32", bytes );
    if ( fd32 >= 0 )
    {
        reid_aux_.fd.reset( fd32 );
        reid_aux_.dma32 = true;
        return true;
    }
    const int err32 = errno;
    const int fd_sys = dma::alloc_dma_heap_fd( "/dev/dma_heap/system", bytes );
    if ( fd_sys < 0 )
    {
        const int err = errno;
        log_.error() << "reid: no aux dma-buf of " << bytes << " bytes (system-dma32: " << ErrnoText { err32 }
                     << "; system: " << ErrnoText { err } << ") - Re-ID off, worker released\n";
        return false;
    }
    reid_aux_.fd.reset( fd_sys );
    reid_aux_.dma32 = false;
    log_.warn() << "reid: system-dma32 aux failed (" << ErrnoText { err32 }
                << "), using the system heap: two-pass crops with a side under " << rga_limits::kMinPx
                << " px (RGA2) will be skipped, RGA3 crops stay on\n";
    return true;
}

void AnalyticsStage::process( const InferResult& res, const FrameView& view, const RgaResizer& rga ) noexcept
{
    SourceAnalytics& ss = an_[static_cast<size_t>( res.job.src_idx )];
    // Preserve deterministic nominal dt when --box-log (Layer A replay) is active.
    ss.smoother.update( res.dets, dets_, ss.smoother.has_log() ? -1 : res.job.ts_us );
    ss.smoother.log_frame( res.job.frame, res.dets, dets_, res.job.ts_us, view.src_w, view.src_h );
    // Anti-jitter stage 1: the Kalman tracker consumes RAW person detections;
    // dets_ stays the BoxSmoother output for non-person drawing and --box-log.
    ss.tracker.update( res.dets, res.job.ts_us, trajs_, view.src_w, view.src_h );
    if ( reid_worker_ )
        run_reid_stage( view, res.job.frame, res.job.rga_ok, rga );
}

void AnalyticsStage::reset_source_analytics( int src, int64_t ts_us ) noexcept
{
    if ( src < 0 || src >= kMaxSources )
        return;
    const auto idx = static_cast<size_t>( src );
    an_[idx].tracker.reset();
    an_[idx].smoother.reset();
    trajs_.clear();
    global_tracks_.sync_cam( src, trajs_, ts_us );
}

void AnalyticsStage::drain_reid_results() noexcept
{
    const bool log_on = reid_log_.is_open();
    ReidResult done {};
    ReidDecision dec {};
    while ( reid_worker_->poll_result( done ) )
    {
        if ( global_tracks_.apply_result( done, log_on ? &dec : nullptr ) )
            ++reid_perf_.matches;
        if ( log_on )
            write_reid_decision( dec );
    }
}

// Straight into the stream: no temporary strings, no per-line flush.
void AnalyticsStage::write_reid_decision( const ReidDecision& d ) noexcept
{
    try
    {
        reid_log_ << d.frame << ',' << d.ts_us << ',' << d.src << ',' << d.local_id << ',' << d.gen << ',' << d.global_id << ','
                  << d.best_gid << ',' << Fixed { d.best_sim, 4 } << ',' << Fixed { d.second_sim, 4 } << ','
                  << Fixed { d.cur_sim, 4 } << ',' << reid_decision_name( d.decision ) << ',' << d.crop_w << ',' << d.crop_h
                  << '\n';
    }
    catch ( const std::exception& )
    {
        // A diagnostic line is dropped; recognition goes on.
    }
}

int AnalyticsStage::acquire_reid_slot( int src, int cam_cap ) noexcept
{
    // Work-conserving fairness: reserve the last free slot for peer cameras,
    // while letting an active camera use idle slots when >= 2 slots are free.
    if ( reid_worker_->inflight_for( src ) >= cam_cap && reid_worker_->free_slot_count() <= 1 )
        return -1;
    return reid_worker_->try_acquire_slot();
}

void AnalyticsStage::run_reid_stage( const FrameView& view, int frame, bool rga_ok, const RgaResizer& rga ) noexcept
{
    if ( view.src_idx < 0 || view.src_idx >= kMaxSources )
        return;
    // Sync current frame first so tracks that died on this frame cannot match
    // late Re-ID results and spawn 45s phantom global tracks.
    global_tracks_.sync_cam( view.src_idx, trajs_, view.ts_us );
    drain_reid_results();

    global_tracks_.refresh_global_ids( view.src_idx, trajs_ );
    if ( !rga_ok || view.tensor.fd < 0 )
        return;

    std::array<ReidCropReq, reid_cfg::kMaxCropsPerFrame> reqs {};
    const int rw = reid_worker_->input_width();
    const int rh = reid_worker_->input_height();
    const int nr = global_tracks_.select_crops( view.src_idx, trajs_, view.lb, view.src_w, view.src_h, rw, rh,
                                                reqs.data(), reid_cfg::kMaxCropsPerFrame );
    const int cam_cap = ( nsrc_ > 1 ) ? std::max( 1, static_cast<int>( reid_cfg::kReidSlots ) / nsrc_ )
                                      : static_cast<int>( reid_cfg::kReidSlots );
    for ( int i = 0; i < nr; ++i )
    {
        const int rslot = acquire_reid_slot( view.src_idx, cam_cap );
        if ( rslot < 0 )
        {
            reid_perf_.drops += static_cast<uint32_t>( nr - i );
            break;
        }
        const TensorRef dst = reid_worker_->input_tensor( rslot );
        if ( dst.fd < 0 )
        {
            reid_worker_->release_slot( rslot );
            reid_perf_.drops += static_cast<uint32_t>( nr - i );
            break;
        }
        const RgaResizer::CropImage src_img { view.tensor.fd, model_w_, model_h_,
                                              rga_limits::rgb888_stride_px( view.tensor.stride_bytes, model_w_ ),
                                              view.tensor.dma32 };
        const RgaResizer::CropImage dst_img { dst.fd, rw, rh, rga_limits::rgb888_stride_px( dst.stride_bytes, rw ),
                                              dst.dma32 };
        // reid_aux_ exists whenever a crop can need two passes (start_reid()); a one-pass crop ignores it.
        const RgaResizer::AuxImage aux = reid_crop_aux( reid_aux_.fd.get(), reid_aux_.dma32, reqs[i].srect, rw, rh );
        if ( const Status cst = rga.crop_resize( src_img, reqs[i].srect, dst_img, aux ); !cst.ok() )
        {
            reid_worker_->release_slot( rslot );
            ++reid_perf_.drops;
            if ( reid_crop_fail_.hit( 255U ) )
                log_.warn() << "reid: crop " << reqs[i].srect.w << 'x' << reqs[i].srect.h << " failed: " << cst
                            << " (" << reid_crop_fail_.count() << " so far)\n";
            continue;
        }
        const ReidJob job { rslot, view.src_idx, reqs[i].local_id, reqs[i].gen,
                            view.ts_us, frame, reqs[i].srect.w, reqs[i].srect.h, reqs[i].seed_ok };
        if ( reid_worker_->submit( job ) )
        {
            ++reid_perf_.crops;
            global_tracks_.mark_dispatched( view.src_idx, reqs[i].local_id, reqs[i].gen );
        }
        else
        {
            ++reid_perf_.drops;
        }
    }
}

ReidPerfWindow AnalyticsStage::take_reid_perf() noexcept
{
    ReidPerfWindow out = reid_perf_;
    out.ms_max = reid_worker_ ? reid_worker_->take_max_ms() : 0.0;
    reid_perf_.reset();
    return out;
}
