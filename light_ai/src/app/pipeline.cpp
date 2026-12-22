#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "app/pipeline.hpp"
#include "core/encoder_config.hpp"
#include "core/frame_view.hpp"
#include "core/geometry.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "core/throw_on.hpp"
#include "core/timings.hpp"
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
    (void)thermal_gov_.init();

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
    throw_on( bio_.init(), "bio_runtime_init" );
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

void Pipeline::poll_thermal_if_due( const PerfClock::time_point now ) noexcept
{
    if ( !thermal_gov_.initialized() )
        return;
    if ( bio_.enabled() && bio_.consume_emergency_checkpoint_ack() )
        thermal_gov_.ack_emergency_checkpoint();
    if ( thermal_polled_ && ms_between( last_thermal_poll_, now ) < 1000.0 )
        return;
    last_thermal_poll_ = now;
    thermal_polled_ = true;
    const uint64_t mono_ns = static_cast<uint64_t>( std::max<int64_t>( 0, steady_us( now ) ) ) * 1000uLL;
    const core::ThermalAction act = thermal_gov_.poll_once( mono_ns );
    if ( act.request_bion_checkpoint && bio_.enabled() )
        bio_.request_emergency_checkpoint();
}

PerfClock::time_point Pipeline::common_perf() noexcept
{
    const auto now = clk::now();
    if ( !bio_.faulted() )
        watchdog_.ping_if_due( now );
    poll_thermal_if_due( now );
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
        enc_ms = output_.publish_frame( res_.job.frame, view, analytics_.dets(), analytics_.trajs(),
                                        analytics_.tracker( res_.job.src_idx ), sources_.size(), defer_enc );
        if ( bio_.enabled() )
        {
            const core::VisionTelemetrySummary vis = vision_telem_.record_frame( view.cap_us, pub_now_us );
            if ( view.cap_us > 0 )
            {
                const uint64_t cap_ns = static_cast<uint64_t>( view.cap_us ) * 1000uLL;
                // foa_clamp_events stays 0 until FoaController is instantiated in Pipeline.
                bio_.note_vision_frame( cap_ns, vis.dropped_frames, vis.stale_frames, vis.vision_to_brain_p99_ms, 0u,
                                        vis.vision_fps );
            }
        }
    }
    if ( !res_.npu_ok )
        vision_telem_.note_drop();

    res_.job.tr.enc = enc_ms;
    t_.add( res_.job.tr, res_.npu_ok );
    return res_.npu_ok ? 1 : 0;
}
