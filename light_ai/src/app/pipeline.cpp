#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <charconv>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>

#include "app/pipeline.hpp"
#include "core/encoder_config.hpp"
#include "core/frame_view.hpp"
#include "core/geometry.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "core/throw_on.hpp"
#include "core/timings.hpp"
#include "media/dma_sync.hpp"
#include "npu/yolo_postprocess.hpp"
#include "sys/cpu_affinity.hpp"

namespace
{
    using clk = std::chrono::steady_clock;

    // Validates that the loaded model has a 4-D NHWC input and a 3-head
    // YOLOv5 output (one head per stride 8/16/32, ch == 255).
    void validate_yolo_model( const RknnEngine& eng, const Log& log )
    {
        const rknn_tensor_attr& ia = eng.input_attr();
        if ( ia.n_dims < 4 )
        {
            log.warn() << "pipeline: unexpected input tensor ndims=" << ia.n_dims << '\n';
            throw std::runtime_error( "rknn: input tensor is not 4-D NHWC" );
        }
        const int model_w = eng.input_width();
        const int model_h = eng.input_height();
        const auto& outs = eng.output_attrs();
        int seen[3] = { 0, 0, 0 };
        for ( size_t gi = 0; gi < outs.size(); ++gi )
        {
            const rknn_tensor_attr& attr = outs[gi];
            if ( attr.n_dims != 4 )
            {
                log.warn() << "pipeline: unexpected output tensor ndims=" << attr.n_dims << '\n';
                throw std::runtime_error( "rknn: output tensor " + std::to_string( gi ) + " is not 4-D NCHW" );
            }
            const YoloHead probe { nullptr, static_cast<int>( attr.dims[1] ), static_cast<int>( attr.dims[2] ),
                                   static_cast<int>( attr.dims[3] ) };
            int stride = 0;
            int head = -1;
            if ( !yolo_head_shape( probe, static_cast<int>( gi ), model_w, model_h, log, stride, head ) )
                throw std::runtime_error( "rknn: output head " + std::to_string( gi ) + " is not a yolov5 head" );
            if ( attr.dims[1] != 255 )  // 3 anchors x (4 box + 1 obj + 80 classes)
                throw std::runtime_error( "rknn: output head " + std::to_string( gi ) + " ch " +
                                          std::to_string( attr.dims[1] ) + ", expected 255" );
            ++seen[head];
        }
        if ( outs.size() != 3 || seen[0] != 1 || seen[1] != 1 || seen[2] != 1 )
            throw std::runtime_error( "rknn: expected 3 yolov5 heads (one per stride 8/16/32), got " +
                                      std::to_string( outs.size() ) );
    }

    void sample_rt_faults_if_due( PerfReporter& perf, PerfClock::time_point now ) noexcept
    {
        if ( !perf.window_due( now ) )
            return;
        uint64_t minflt = 0;
        uint64_t majflt = 0;
        read_thread_page_faults( minflt, majflt );
        perf.note_rt_faults( minflt, majflt );
    }

    bool det_finite( const Detection& d ) noexcept
    {
        return std::isfinite( d.x ) && std::isfinite( d.y ) &&
               std::isfinite( d.w ) && std::isfinite( d.h ) && std::isfinite( d.conf );
    }

    bool track_finite( const TrackState& tr ) noexcept
    {
        return std::isfinite( tr.cx ) && std::isfinite( tr.cy ) &&
               std::isfinite( tr.bw ) && std::isfinite( tr.bh ) &&
               std::isfinite( tr.vx ) && std::isfinite( tr.vy );
    }

    uint32_t read_self_rss_kib() noexcept
    {
        const long ps = ::sysconf( _SC_PAGESIZE );
        const uint64_t page_kib = ( ps >= 1024 ) ? static_cast<uint64_t>( ps / 1024 ) : 4uLL;
        const int fd = ::open( "/proc/self/statm", O_RDONLY | O_NONBLOCK | O_CLOEXEC );
        if ( fd < 0 )
            return 0u;
        std::array<char, 128u> buf {};
        const ssize_t n = ::read( fd, buf.data(), buf.size() - 1u );
        ::close( fd );
        if ( n <= 0 )
            return 0u;
        const std::string_view sv( buf.data(), static_cast<std::size_t>( n ) );
        const std::size_t sp1 = sv.find( ' ' );
        if ( sp1 == std::string_view::npos )
            return 0u;
        std::size_t pos = sp1 + 1u;
        while ( pos < sv.size() && sv[pos] == ' ' )
            ++pos;
        std::size_t end = pos;
        while ( end < sv.size() && sv[end] >= '0' && sv[end] <= '9' )
            ++end;
        if ( end <= pos )
            return 0u;
        uint64_t resident_pages = 0uLL;
        const auto res = std::from_chars( sv.data() + pos, sv.data() + end, resident_pages );
        if ( res.ec != std::errc {} )
            return 0u;
        const uint64_t kib = resident_pages * page_kib;
        const uint64_t hi = static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
        return static_cast<uint32_t>( std::min( kib, hi ) );
    }

    // Computes normalized BT.601 luma from the active letterbox region of view.tensor
    // using read-only DMA_BUF_IOCTL_SYNC and per-row cache_drop on the 8 sampled rows.
    float sample_frame_luma( const FrameView& view, bool* const out_valid = nullptr ) noexcept
    {
        if ( out_valid != nullptr )
            *out_valid = false;
        const TensorRef& tn = view.tensor;
        const LbGeom& lb = view.lb;
        if ( tn.data == nullptr || tn.size < 3u || tn.stride_bytes < 3u )
            return 0.5f;
        if ( lb.left < 0 || lb.top < 0 || lb.w <= 0 || lb.h <= 0 )
            return 0.5f;

        const std::size_t size = static_cast<std::size_t>( tn.size );
        const std::size_t stride = static_cast<std::size_t>( tn.stride_bytes );
        const std::size_t roi_right = static_cast<std::size_t>( lb.left ) + static_cast<std::size_t>( lb.w );
        const std::size_t roi_bottom = static_cast<std::size_t>( lb.top ) + static_cast<std::size_t>( lb.h );
        if ( roi_right > stride / 3u || ( roi_bottom - 1u ) > ( size - 3u ) / stride )
            return 0.5f;
        if ( roi_right * 3u > size - ( roi_bottom - 1u ) * stride )
            return 0.5f;

        const uint8_t* base = static_cast<const uint8_t*>( tn.data );
        const std::size_t roi_x_off = static_cast<std::size_t>( lb.left ) * 3u;
        const std::size_t roi_row_bytes = static_cast<std::size_t>( lb.w ) * 3u;
        const dma::DmaSync sync( tn.fd, false );
        int prev_y = -1;
        for ( std::size_t ry = 0u; ry < light_ai::vision::kFoaLumaGridAxis; ++ry )
        {
            const int y = light_ai::vision::foa_luma_sample_coord( lb.top, lb.h, ry );
            if ( y == prev_y )
                continue;
            prev_y = y;
            const std::size_t row_off = static_cast<std::size_t>( y ) * stride + roi_x_off;
            dma::cache_drop( base + row_off, roi_row_bytes );
        }
        if ( out_valid != nullptr )
            *out_valid = true;
        return light_ai::vision::estimate_rgb888_luma_sparse( base, size, stride, lb.left, lb.top, lb.w, lb.h, 0.5f );
    }

    bool select_foa_target( const DetList& dets,
                            const TrajList& trajs,
                            const float inv_w,
                            const float inv_h,
                            const light_ai::vision::FoaConfig& cfg,
                            light_ai::vision::FoaPose& out_pose,
                            float& out_conf ) noexcept
    {
        float best_conf = -1.0f;
        const Detection* best_det = nullptr;
        const std::size_t det_count = ( dets.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( dets.n ), dets.d.size() ) : 0u;
        for ( std::size_t i = 0u; i < det_count; ++i )
        {
            const Detection& d = dets.d[i];
            if ( det_usable( d ) && det_finite( d ) && d.conf > best_conf )
            {
                best_conf = d.conf;
                best_det = &d;
            }
        }
        if ( best_det != nullptr )
        {
            out_pose.cx = std::clamp( ( best_det->x + 0.5f * best_det->w ) * inv_w, 0.0f, 1.0f );
            out_pose.cy = std::clamp( ( best_det->y + 0.5f * best_det->h ) * inv_h, 0.0f, 1.0f );
            const float rel = std::max( best_det->w * inv_w, best_det->h * inv_h ) * 2.0f;
            out_pose.scale = std::clamp( rel, cfg.min_scale, cfg.max_scale );
            out_conf = std::clamp( best_det->conf, 0.0f, 1.0f );
            return true;
        }
        const std::size_t traj_count = ( trajs.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( trajs.n ), trajs.d.size() ) : 0u;
        for ( std::size_t i = 0u; i < traj_count; ++i )
        {
            const TrackState& tr = trajs.d[i];
            if ( tr.state != TRACK_CONF || !track_finite( tr ) || tr.bw <= 0.0f || tr.bh <= 0.0f )
                continue;
            out_pose.cx = std::clamp( tr.cx * inv_w, 0.0f, 1.0f );
            out_pose.cy = std::clamp( tr.cy * inv_h, 0.0f, 1.0f );
            const float rel = std::max( tr.bw * inv_w, tr.bh * inv_h ) * 2.0f;
            out_pose.scale = std::clamp( rel, cfg.min_scale, cfg.max_scale );
            out_conf = 0.75f;
            return true;
        }
        return false;
    }

    void build_scene_feature_vector( const DetList& dets,
                                     const TrajList& trajs,
                                     const FrameView& view,
                                     std::array<float, light_ai::vision::kVisionSdrDim>& out_emb ) noexcept
    {
        static_assert( light_ai::vision::kVisionSdrDim >= 256u, "scene feature vector requires >= 256 dims" );
        out_emb.fill( 0.0f );
        const float inv_w = ( view.src_w > 0 ) ? ( 1.0f / static_cast<float>( view.src_w ) ) : 0.0f;
        const float inv_h = ( view.src_h > 0 ) ? ( 1.0f / static_cast<float>( view.src_h ) ) : 0.0f;
        if ( inv_w <= 0.0f || inv_h <= 0.0f )
            return;

        // Deterministic 256-dim scene descriptor: [0..127] class/spatial energy from detections,
        // [128..255] motion/velocity & spatial occupancy from confirmed tracks (zero heap).
        const std::size_t det_count = ( dets.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( dets.n ), dets.d.size() ) : 0u;
        for ( std::size_t i = 0u; i < det_count; ++i )
        {
            const Detection& d = dets.d[i];
            if ( !det_usable( d ) || !det_finite( d ) )
                continue;
            const std::size_t cls_bin = static_cast<std::size_t>( std::max( 0, d.cls ) ) % 64u;
            const float cx = std::clamp( ( d.x + 0.5f * d.w ) * inv_w, 0.0f, 1.0f );
            const float cy = std::clamp( ( d.y + 0.5f * d.h ) * inv_h, 0.0f, 1.0f );
            const std::size_t gx = std::min<std::size_t>( 7u, static_cast<std::size_t>( cx * 8.0f ) );
            const std::size_t gy = std::min<std::size_t>( 7u, static_cast<std::size_t>( cy * 8.0f ) );
            out_emb[cls_bin] += d.conf;
            out_emb[64u + gy * 8u + gx] += d.conf;
        }
        const std::size_t traj_count = ( trajs.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( trajs.n ), trajs.d.size() ) : 0u;
        for ( std::size_t i = 0u; i < traj_count; ++i )
        {
            const TrackState& tr = trajs.d[i];
            if ( tr.state != TRACK_CONF || !track_finite( tr ) )
                continue;
            const std::size_t slot = ( i % 16u ) * 8u;
            out_emb[128u + slot + 0u] = std::clamp( tr.cx * inv_w, 0.0f, 1.0f );
            out_emb[128u + slot + 1u] = std::clamp( tr.cy * inv_h, 0.0f, 1.0f );
            out_emb[128u + slot + 2u] = std::clamp( tr.bw * inv_w, 0.0f, 1.0f );
            out_emb[128u + slot + 3u] = std::clamp( tr.bh * inv_h, 0.0f, 1.0f );
            out_emb[128u + slot + 4u] = std::clamp( tr.vx * inv_w, -2.0f, 2.0f );
            out_emb[128u + slot + 5u] = std::clamp( tr.vy * inv_h, -2.0f, 2.0f );
            out_emb[128u + slot + 6u] = 1.0f;
            out_emb[128u + slot + 7u] = std::clamp( static_cast<float>( tr.n_pts ) * 0.05f, 0.0f, 1.0f );
        }
    }
}  // namespace

Pipeline::Pipeline( const Config& cfg, const StopFlag& stop, const Log& log )
  : cfg_( cfg )
  , sources_( stop, log )
  , pool_( cfg_.infer, YoloDecode( cfg_.infer.conf_thr, cfg_.infer.iou_thr, log ), log, PoolOptions {},
           cfg_.infer.model.c_str(), log )
  , pre_( log )
  , analytics_( log )
  , output_( log )
  , t_( log )
  , stop_( stop )
  , log_( log )
  , perf_( cfg.stream.enabled, log )
  , bio_( cfg_.bio, stop_, log_ )
{
    t_.set_pool( pool_.size() );
    if ( const Status th_st = thermal_gov_.init(); !th_st.ok() )
        log_.warn() << "thermal: init failed (maintenance continues without thermal governor): " << th_st << '\n';

    const RknnEngine& eng = pool_.engine( 0 );
    validate_yolo_model( eng, log_ );
    const int model_w = eng.input_width();
    const int model_h = eng.input_height();

    const TensorSet tensors = pool_.tensors();
    pre_.init( cfg_.cal, model_w, model_h, eng.input_stride_bytes(), tensors );
    sources_.configure( cfg_.sources, model_w, model_h );


    // Before output_.init(): a single view live at startup gives the stream its
    // real aspect. output_.init() then takes ~150 ms after STREAMON / connect:
    // V4L2 discards 3 warm-up frames, NetMjpeg drains its backlog on read.
    sources_.attach_initial( model_w, model_h );

    // g.w / g.h: the scene size after --src-rot 90 / 270. An AutoOrient turn
    // comes later and is letterboxed into this layout, so a portrait source with
    // AutoOrient takes the 4:3 fallback. So do multi-view (4:3 cells) and an
    // offline source (no geometry yet).
    int enc_src_w = 0;
    int enc_src_h = 0;
    bool enc_rot_auto = false;
    if ( sources_.size() == 1 && sources_[0].live() )
    {
        const SourceGeom& g = sources_[0].geom();
        enc_src_w = g.w;
        enc_src_h = g.h;
        enc_rot_auto = sources_[0].rot_auto();
    }
    const LbGeom enc_lb = initial_enc_band( enc_src_w, enc_src_h, model_w, model_h, enc_rot_auto );
    output_.init( cfg_.stream, tensors, model_w, model_h, enc_lb, sources_.size() );
    init_vision_stages( model_w, model_h );
    throw_on( bio_.init(), "bio_runtime_init" );
}

void Pipeline::init_vision_stages( const int model_w, const int model_h ) noexcept
{
    if ( model_w >= 2 && model_h >= 2 )
    {
        light_ai::vision::FoaConfig fcfg {};
        fcfg.src_w = ( sources_.size() >= 1 && sources_[0].live() && sources_[0].geom().w >= 2 ) ? sources_[0].geom().w
                                                                                                 : model_w;
        fcfg.src_h = ( sources_.size() >= 1 && sources_[0].live() && sources_[0].geom().h >= 2 ) ? sources_[0].geom().h
                                                                                                 : model_h;
        fcfg.dst_w = std::max( 68, std::min( model_w, 224 ) );
        fcfg.dst_h = std::max( 68, std::min( model_h, 224 ) );
        fcfg.dst_is_y8 = false;
        const Status foa_st = foa_.init( fcfg );
        foa_enabled_ = foa_st.ok();
        if ( !foa_st.ok() )
        {
            try { log_.warn() << "pipeline: FoaController init skipped: " << foa_st << '\n'; }
            catch ( const std::exception& ) {}
        }
    }

    light_ai::vision::VisionSdrConfig scfg {};
    scfg.input_dim = light_ai::vision::kVisionSdrDim;
    scfg.k_active = light_ai::vision::kVisionSdrDefaultK;
    scfg.npu_core_mask = rknn_tensor::kCoreMask01;
    scfg.active_unit_mask = light_ai::vision::make_disjoint_vision_mask();
    const Status sdr_st = vision_sdr_.configure( scfg );
    vision_sdr_enabled_ = sdr_st.ok();
    if ( !sdr_st.ok() )
    {
        try { log_.warn() << "pipeline: VisionSdrEncoder init skipped: " << sdr_st << '\n'; }
        catch ( const std::exception& ) {}
    }
}

void Pipeline::step_foa_from_frame( const FrameView& view, const int64_t pub_now_us, const float frame_luma ) noexcept
{
    if ( !foa_enabled_ || view.src_idx != 0 || pub_now_us <= 0 || view.src_w <= 0 || view.src_h <= 0 )
        return;
    const uint64_t now_u64 = static_cast<uint64_t>( pub_now_us );
    if ( now_u64 < last_foa_us_ )
        return;
    last_foa_us_ = now_u64;

    light_ai::vision::FoaStepInput in {};
    in.now_us = now_u64;
    // Telemetry-only post-inference FOA step (consumes current-frame YOLO detections/tracks;
    // pre-inference RGA foveated cropping awaits Y8 retina wiring in PR-INT-*).
    in.frame_luma = frame_luma;
    in.npu_overloaded = pool_.full();
    in.has_cycle_latency = ( view.cap_us > 0 && pub_now_us >= view.cap_us );
    in.cycle_latency_ms = in.has_cycle_latency ? static_cast<double>( pub_now_us - view.cap_us ) / 1000.0 : 0.0;
    const float inv_w = 1.0f / static_cast<float>( view.src_w );
    const float inv_h = 1.0f / static_cast<float>( view.src_h );
    in.target_valid = select_foa_target( analytics_.dets(), analytics_.trajs(), inv_w, inv_h, foa_.config(),
                                         in.target_pose, in.target_confidence );

    light_ai::vision::FoaStepOutput out {};
    if ( !foa_.step( in, out ).ok() )
        return;
    if ( out.fallback_reason != light_ai::vision::FoaFallbackReason::None || !out.latency_budget_ok ||
         out.effective_gain < foa_.config().requested_gain )
    {
        ++foa_clamp_events_;
    }
}

void Pipeline::encode_and_push_vision_spikes( const FrameView& view, const uint64_t capture_mono_ns ) noexcept
{
    if ( !bio_.enabled() || !vision_sdr_enabled_ || view.src_idx != 0 )
        return;
    std::array<float, light_ai::vision::kVisionSdrDim> emb {};
    build_scene_feature_vector( analytics_.dets(), analytics_.trajs(), view, emb );

    light_ai::vision::TaggedSdrCode sdr {};
    if ( !vision_sdr_.encode_fp32( emb.data(), static_cast<uint32_t>( emb.size() ), ++vision_sdr_frame_seq_, sdr ).ok() )
    {
        bio_.note_sensory_spikes( capture_mono_ns, nullptr, nullptr, 0u );
        return;
    }
    std::array<float, light_ai::vision::kVisionSdrDim> cortical_na {};
    if ( !vision_sdr_.inject_into_cortical_current( sdr, cortical_na ).ok() )
    {
        bio_.note_sensory_spikes( capture_mono_ns, nullptr, nullptr, 0u );
        return;
    }

    std::array<uint16_t, light_ai::app::kMaxSensorySpikes> idx_buf {};
    std::array<float, light_ai::app::kMaxSensorySpikes> cur_buf {};
    std::size_t n_spikes = 0u;
    for ( uint16_t n = 0u; n < static_cast<uint16_t>( light_ai::app::kMaxSensorySpikes ); ++n )
    {
        const float cur = cortical_na[n];
        if ( cur != 0.0f && std::isfinite( cur ) )
        {
            idx_buf[n_spikes] = n;
            cur_buf[n_spikes] = cur;
            ++n_spikes;
        }
    }
    bio_.note_sensory_spikes( capture_mono_ns, idx_buf.data(), cur_buf.data(), n_spikes );
}

int64_t Pipeline::now_us() const noexcept
{
    return std::chrono::duration_cast<std::chrono::microseconds>( clk::now() - t0_ ).count();
}

void Pipeline::reset_source( int src ) noexcept
{
    analytics_.reset_source_analytics( src );
    output_.reset_source( src );
    perf_.source_reset( src );
    if ( src >= 0 )
        visual_activity_.reset_source( static_cast<std::size_t>( src ) );
}

void Pipeline::drain_done_slots( int& ok ) noexcept
{
    while ( pool_.front_done() && !stop_.requested() )
        ok += publish_oldest();
    output_.flush_dirty();
}

int Pipeline::acquire_slot( int& ok, LbGeom eff_lb ) noexcept
{
    bool starved_warned = false;
    int k = pool_.try_acquire( output_.busy_slot_mask(), eff_lb );
    while ( k < 0 && !stop_.requested() )
    {
        if ( !starved_warned )
        {
            log_.warn() << "pipeline: all " << pool_.size()
                        << " slots in flight, waiting for a worker to release one\n";
            starved_warned = true;
        }
        if ( !pool_.empty() )
            ok += publish_oldest();
        else
            static_cast<void>( pool_.wait_any_slot_free( std::chrono::milliseconds( 5 ) ) );
        k = pool_.try_acquire( output_.busy_slot_mask(), eff_lb );
    }
    if ( k >= 0 && !output_.wait_slot_free( k ) )
        return -1;
    return k;
}

int Pipeline::acquire_probe_slot( bool wait ) noexcept
{
    int k = pool_.try_acquire( output_.busy_slot_mask() );
    if ( k < 0 && wait )
    {
        const auto deadline = clk::now() + PoolOptions {}.result_timeout;
        while ( k < 0 && !stop_.requested() && clk::now() < deadline )
        {
            static_cast<void>( pool_.wait_any_slot_free( std::chrono::milliseconds( 5 ) ) );
            k = pool_.try_acquire( output_.busy_slot_mask() );
        }
    }
    if ( k >= 0 && !output_.wait_slot_free( k ) )
        return -1;
    return k;
}

void Pipeline::sync_and_orient( int src, int fd_src, int& ok ) noexcept
{
    const SourceChannel& ch = sources_[src];
    if ( analytics_.sync_attach_seq( src, ch.attach_seq() ) )
    {
        pre_.reset_orient( src, ch );
        reset_source( src );
    }
    const auto publish_fn = [this, &ok]() noexcept { ok += publish_oldest(); };
    const auto acquire_fn = [this]( bool wait ) noexcept { return acquire_probe_slot( wait ); };
    if ( pre_.update_auto_orient( pool_, stop_, perf_, src, ch, fd_src, analytics_.frame_count( src ), publish_fn,
                                  acquire_fn ) )
        reset_source( src );
}

void Pipeline::poll_thermal_step( const uint64_t mono_ns ) noexcept
{
    const core::ThermalAction act = thermal_gov_.poll_once( mono_ns );
    last_thermal_action_ = act;
    thermal_polled_ = true;
    if ( act.level_changed )
    {
        try
        {
            log_.warn() << "thermal: level=" << static_cast<unsigned>( act.level )
                        << " t_policy_c=" << act.t_policy_c
                        << " target_fps=" << static_cast<unsigned>( act.target_vision_fps )
                        << " freeze_bio=" << ( act.freeze_biocore_idle ? 1 : 0 ) << '\n';
        }
        catch ( const std::exception& ) {}
    }
    if ( !bio_.enabled() )
        return;
    bio_.note_thermal_action( act, thermal_gov_.last_sample() );
    if ( act.request_bion_checkpoint )
        bio_.request_emergency_checkpoint();
}

void Pipeline::poll_bio_maintenance_step( const uint64_t mono_ns, light_ai::app::MaintenanceInputs& min_in ) noexcept
{
    const uint32_t rss_kib = read_self_rss_kib();
    if ( rss_kib > 0u )
        bio_.set_rss_kib( rss_kib );
    min_in.thermal_frozen = last_thermal_action_.freeze_biocore_idle;
    if ( !light_ai::app::can_run_non_emergency_bio_ops( min_in ) )
        return;
    static_cast<void>( bio_.poll_periodic_checkpoint_if_due( mono_ns ) );
    struct timespec wall_ts {};
    const int64_t epoch_sec =
        ( ::clock_gettime( CLOCK_REALTIME, &wall_ts ) == 0 ) ? static_cast<int64_t>( wall_ts.tv_sec ) : 0LL;
    static_cast<void>( bio_.poll_nightly_sleep_if_due( epoch_sec, mono_ns ) );
}

void Pipeline::poll_maintenance_if_due( const PerfClock::time_point now ) noexcept
{
    if ( thermal_gov_.initialized() && bio_.enabled() && bio_.consume_emergency_checkpoint_ack() )
        thermal_gov_.ack_emergency_checkpoint();
    const uint64_t mono_ns = static_cast<uint64_t>( std::max<int64_t>( 0, steady_us( now ) ) ) * 1000uLL;
    light_ai::app::MaintenanceInputs min_in {};
    min_in.now_mono_ns = mono_ns;
    min_in.thermal_initialized = thermal_gov_.initialized();
    min_in.thermal_frozen = last_thermal_action_.freeze_biocore_idle;
    min_in.bio_enabled = bio_.enabled();
    const light_ai::app::MaintenanceActions due = maint_sched_.poll_if_due( min_in );
    if ( due.run_thermal_poll )
        poll_thermal_step( mono_ns );
    if ( due.run_bio_maintenance )
        poll_bio_maintenance_step( mono_ns, min_in );
}

bool Pipeline::should_pace_thermal( const PerfClock::time_point now, int& ok ) noexcept
{
    if ( !thermal_polled_ )
        return false;
    if ( last_thermal_action_.freeze_biocore_idle || last_thermal_action_.target_vision_fps == 0u )
    {
        drain_done_slots( ok );
        idle_perf();
        // Sleep: deliberate pacing, vision is frozen by the thermal governor.
        std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
        return true;
    }
    if ( last_thermal_action_.target_vision_fps < 30u && has_dispatched_frame_ )
    {
        const double min_period_ms = 1000.0 / static_cast<double>( last_thermal_action_.target_vision_fps );
        const double since_ms = ms_between( last_frame_dispatch_, now );
        if ( since_ms < min_period_ms )
        {
            drain_done_slots( ok );
            const double wait_ms = std::min( 20.0, min_period_ms - since_ms );
            if ( wait_ms > 0.05 )
                // Sleep: deliberate pacing to the frame rate of the thermal governor, at most 20 ms.
                std::this_thread::sleep_for( std::chrono::microseconds( static_cast<int64_t>( wait_ms * 1000.0 ) ) );
            idle_perf();
            return true;
        }
    }
    return false;
}

PerfClock::time_point Pipeline::common_perf() noexcept
{
    const auto now = clk::now();
    watchdog_.ping_if_healthy( !bio_.faulted(), now );
    poll_maintenance_if_due( now );
    sample_rt_faults_if_due( perf_, now );
    return now;
}

void Pipeline::idle_perf() noexcept
{
    const auto now = common_perf();
    perf_.tick( now, sources_.sources(), output_ );
}

void Pipeline::step_done_perf( PerfClock::time_point t0 ) noexcept
{
    const auto now = common_perf();
    perf_.step_done( t0, now, sources_.sources(), output_ );
}

Pipeline::Step Pipeline::fail_or_skip( const EncodedFrame& f, PerfClock::time_point t0, Status& st, const bool count_drop ) noexcept
{
    const auto reset_fn = [this]( int s ) noexcept { reset_source( s ); };
    if ( const Status hst = sources_.handle_failure( f, pool_, reset_fn ); !hst.ok() )
    {
        st = hst;
        return Step::Fatal;
    }
    if ( count_drop )
        vision_telem_.note_drop();
    step_done_perf( t0 );
    return Step::Skipped;
}

Pipeline::Step Pipeline::step( int& ok, Status& st ) noexcept
{
    st = Status {};
    const auto t0 = clk::now();
    if ( should_pace_thermal( t0, ok ) )
        return stop_.requested() ? Step::Stop : Step::Skipped;

    EncodedFrame f {};
    const auto drain_fn = [this, &ok]() noexcept { drain_done_slots( ok ); };
    const auto idle_fn = [this]() noexcept {
        idle_perf();
        output_.idle_tick( t0_, sources_.sources() );
    };

    const FrameStatus fs = sources_.next_frame( f, pool_, drain_fn, idle_fn );
    if ( fs != FrameStatus::Frame )
    {
        if ( fs == FrameStatus::Stopped || stop_.requested() )
            return Step::Stop;
        return fail_or_skip( f, t0, st, fs != FrameStatus::NotReady );
    }

    const auto t1 = clk::now();
    perf_.frame( f.src, t1 );
    Status dec_st;
    const int fd_src = sources_[f.src].decode( f, &dec_st );
    const auto t2 = clk::now();
    perf_.decode( f.src, ms( t1, t2 ) );
    if ( fd_src < 0 )
    {
        if ( !dec_st.ok() )
        {
            f.st = dec_st;
            return fail_or_skip( f, t0, st, true );
        }
        step_done_perf( t0 );
        return Step::Skipped;
    }

    {
        // Every read of fd_src is inside: the orientation probes and frame_dispatch run RGA synchronously.
        const FrameRelease release( sources_[f.src], f );
        sync_and_orient( f.src, fd_src, ok );
        if ( stop_.requested() )
            return Step::Stop;
        drain_done_slots( ok );
        if ( pool_.full() )
            ok += publish_oldest();
        const int slot = acquire_slot( ok, pre_.expected_band( f.src, sources_[f.src] ) );
        if ( slot < 0 )
        {
            if ( !stop_.requested() )
                vision_telem_.note_drop();
            return stop_.requested() ? Step::Stop : Step::Skipped;
        }
        const int64_t ts_us = f.cap_us >= 0
                                  ? std::max<int64_t>( 0, f.cap_us - t0_cap_us_ )
                                  : std::chrono::duration_cast<std::chrono::microseconds>( t1 - t0_ ).count();
        const int64_t dq_us = steady_us( t1 );
        // The source's capture stamp (CLOCK_MONOTONIC, the steady_clock of dq_us), else the dequeue time.
        const int64_t cap_us = f.cap_us >= 0 ? f.cap_us : dq_us;
        pre_.frame_dispatch( pool_, slot, f.src, sources_[f.src], analytics_.next_frame_index( f.src ), fd_src, ts_us,
                             ms( t0, t1 ), ms( t1, t2 ), dq_us, cap_us );
        last_frame_dispatch_ = clk::now();
        has_dispatched_frame_ = true;
    }
    if ( pool_.size() == 1 )
        ok += publish_oldest();
    step_done_perf( t0 );
    return Step::Dispatched;
}

Status Pipeline::run()
{
    int ok = 0;
    // Hot-attach prober: local so its destructor stops and joins it on any
    // exit. Spawned BEFORE the RT pin so it keeps the scheduler default.
    SourceSupervisor::SourceProber prober( sources_.sources(), sources_.locator(), log_,
                                           SourceSupervisor::SourceProber::kPeriodMs, true );
    prober.start();
    analytics_.init_box_logs( cfg_.box_log, sources_.size(), cfg_.box_log_ts );
    throw_on( bio_.start(), "bio_runtime_start" );
    prefault_current_thread_stack();
    pin_current_thread_rt( "pipeline main", 4, 80, log_ );

    t0_ = clk::now();
    t0_cap_us_ = steady_us( t0_ );
    perf_.start( t0_ );
    perf_.enable_rt( 60.0 );
    {
        uint64_t minflt = 0;
        uint64_t majflt = 0;
        read_thread_page_faults( minflt, majflt );
        perf_.seed_rt_faults( minflt, majflt );
    }
    sources_.reset_stall_clocks( t0_ );
    watchdog_.notify_ready();
    if ( !bio_.faulted() )
        watchdog_.ping_now( t0_ );

    // A fatal step leaves the loop like a stop: in-flight frames are drained and
    // the summaries printed before its Status is returned.
    Status fatal_st;
    for ( int i = 0; ( cfg_.frames <= 0 || i < cfg_.frames ) && !stop_.requested(); )
    {
        Status fst;
        const Step r = step( ok, fst );
        if ( r == Step::Fatal )
        {
            fatal_st = fst;
            break;
        }
        if ( r == Step::Stop )
            break;
        i += r == Step::Dispatched ? 1 : 0;
    }
    watchdog_.notify_stopping();
    if ( stop_.requested() )
        log_.info() << "stop: signal received, draining and flushing...\n";
    if ( !fatal_st.ok() )
        log_.info() << "stop: fatal error, draining and flushing...\n";
    while ( !pool_.empty() )
        ok += publish_oldest();
    output_.drain();
    if ( const Status bio_st = bio_.shutdown(); !bio_st.ok() )
        log_.warn() << "bio: shutdown warning: " << bio_st.what() << '\n';
    t_.report_total();
    output_.summary( ok, std::chrono::duration<double>( clk::now() - t0_ ).count(), sources_.reconnects() );
    return fatal_st;
}

void Pipeline::note_bio_vision_activity( const FrameView& view,
                                         const int64_t pub_now_us,
                                         const float frame_luma,
                                         const bool luma_valid ) noexcept
{
    const core::VisionTelemetrySummary vis = vision_telem_.record_frame( view.cap_us, pub_now_us );
    if ( view.src_idx >= 0 )
    {
        const TrajList& trajs = analytics_.trajs();
        const std::size_t traj_n =
            ( trajs.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( trajs.n ), trajs.d.size() ) : 0u;
        const light_ai::app::VisualActivityResult vact = visual_activity_.observe(
            static_cast<std::size_t>( view.src_idx ), trajs.d.data(), traj_n, view.src_w, view.src_h, frame_luma,
            luma_valid );
        if ( vact.active )
        {
            const uint64_t act_ns = ( view.cap_us > 0 )
                                        ? ( static_cast<uint64_t>( view.cap_us ) * 1000uLL )
                                        : ( static_cast<uint64_t>( std::max<int64_t>( 0, pub_now_us ) ) * 1000uLL );
            bio_.note_activity( act_ns );
        }
    }
    if ( view.cap_us <= 0 )
        return;
    const uint64_t cap_ns = static_cast<uint64_t>( view.cap_us ) * 1000uLL;
    bio_.note_vision_frame( cap_ns, vis.dropped_frames, vis.stale_frames, vis.vision_to_brain_p99_ms, foa_clamp_events_,
                            vis.vision_fps );
    encode_and_push_vision_spikes( view, cap_ns );
}

int Pipeline::publish_oldest() noexcept
{
    if ( !pool_.collect( res_ ) )
        return 0;

    double enc_ms = 0.0;
    if ( res_.npu_ok )
    {
        FrameView view {};
        view.tensor_idx = res_.slot;
        view.tensor = pool_.tensor( res_.slot );
        view.lb = res_.job.lb;
        view.src_idx = res_.job.src_idx;
        view.src_w = res_.job.src_w;
        view.src_h = res_.job.src_h;
        view.ts_us = res_.job.ts_us;
        view.dq_us = res_.job.dq_us;
        view.cap_us = res_.job.cap_us;

        analytics_.process( res_, view );
        const bool defer_enc = sources_.size() > 1 && pool_.front_done();
        // [perf] pub: dequeue -> the hand-off to the output stage.
        const int64_t pub_now_us = steady_us( clk::now() );
        if ( res_.job.dq_us >= 0 && pub_now_us >= res_.job.dq_us )
            perf_.publish_latency( res_.job.src_idx, static_cast<double>( pub_now_us - res_.job.dq_us ) / 1000.0 );
        bool luma_valid = false;
        const float frame_luma = ( foa_enabled_ || bio_.enabled() ) ? sample_frame_luma( view, &luma_valid ) : 0.5f;
        step_foa_from_frame( view, pub_now_us, frame_luma );
        enc_ms = output_.publish_frame( res_.job.frame, view, analytics_.dets(), analytics_.trajs(),
                                        analytics_.tracker( res_.job.src_idx ), sources_.size(), defer_enc );
        if ( bio_.enabled() )
            note_bio_vision_activity( view, pub_now_us, frame_luma, luma_valid );
    }
    if ( !res_.npu_ok )
        vision_telem_.note_drop();

    res_.job.tr.enc = enc_ms;
    t_.add( res_.job.tr, res_.npu_ok );
    return res_.npu_ok ? 1 : 0;
}
