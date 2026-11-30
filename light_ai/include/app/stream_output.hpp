// BasicStreamOutput: output stage owning Sink (OverlaySink in production),
// ConsoleReporter, dirty-tile flushing, and paced NO SIGNAL idle publishing on
// a dedicated SPSC drop-oldest worker thread (Stage F).
// While a viewer is live and the sink has a deferred multi-view canvas
// (next_flush_us() >= 0), the worker also wakes at that time and flushes;
// otherwise it sleeps until something is posted.
// SDK-free when instantiated with a fake Sink in host/TSan tests; OverlaySink
// is instantiated in src/app/stream_output.cpp.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "app/console_reporter.hpp"
#include "config/config.hpp"
#include "core/callout.hpp"
#include "core/detection.hpp"
#include "core/frame_view.hpp"
#include "core/geometry.hpp"
#include "core/global_track.hpp"
#include "core/gpu_box.hpp"
#include "core/log.hpp"
#include "core/net_perf.hpp"
#include "core/non_copyable.hpp"
#include "core/perf_reporter.hpp"
#include "core/track.hpp"
#include "core/tracker.hpp"
#include "platform/joining_thread.hpp"
#include "platform/pi_mutex.hpp"
#include "sys/cpu_affinity.hpp"

template <class Sink>
class BasicStreamOutput : private NonMovable<BasicStreamOutput<Sink>>
{
public:
    enum
    {
        kMaxSources = reid_cfg::kMaxSources,
        kJobPoolSize = kMaxSources + 2, // kMaxSources pending + 1 active + 1 producer staging
        kFlushBackoffUs = 2000          // shortest tick wait after a flush that left its tick due (no busy spin)
    };
    static_assert( kJobPoolSize <= 31, "BasicStreamOutput::free_mask_ shift fits in uint32_t" );

public:
    explicit BasicStreamOutput( const Log& log, bool pin_worker = true )
      : log_( log ), sink_( log ), rep_( log ), pin_worker_( pin_worker )
    {
        pending_idx_.fill( -1 );
    }

    ~BasicStreamOutput()
    {
        stop_worker();
    }

    void init( const StreamConfig& stream, const TensorSet& tensors, int model_w, int model_h,
               const LbGeom& enc_lb, int nsrc = 1 )
    {
        fps_ = stream.fps;
        sink_.init( stream, tensors, model_w, model_h, enc_lb, nsrc );
        if ( sink_.enabled() )
            worker_.start( &BasicStreamOutput::worker_loop, this );
    }

    void reset_source( int src ) noexcept
    {
        sink_.reset_source( src );
    }

    void flush_dirty() noexcept
    {
        if ( !sink_.enabled() || !sink_.viewer_live() )
            return;
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            flush_req_ = true;
        }
        cv_.notify_one();
    }

    bool wait_slot_free( int slot ) noexcept
    {
        if ( !sink_.enabled() || slot < 0 )
            return true;
        std::unique_lock<light_ai::platform::PiMutex> lk( mx_ );
        const bool ok = cv_.wait_for( lk, std::chrono::milliseconds( 1500 ), [this, slot]() noexcept {
            return stop_ || ( active_slot_ != slot && !slot_pending_locked( slot ) );
        } );
        if ( ok )
            return !stop_;
        for ( int s = 0; s < kMaxSources; ++s )
        {
            const std::size_t idx = static_cast<std::size_t>( s );
            const int jidx = pending_idx_[idx];
            if ( jidx >= 0 && jobs_[static_cast<std::size_t>( jidx )].view.tensor_idx == slot )
            {
                release_job_locked( jidx );
                pending_idx_[idx] = -1;
            }
        }
        if ( active_slot_ != slot )
        {
            log_.warn() << "stream_output: evicted stalled pending job on slot " << slot << '\n';
            return true;
        }
        log_.error() << "stream_output: wait_slot_free timeout on active slot " << slot << '\n';
        return false;
    }

    uint32_t busy_slot_mask() const noexcept
    {
        if ( !sink_.enabled() )
            return 0;
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        uint32_t mask = 0;
        if ( active_slot_ >= 0 && active_slot_ < 32 )
            mask |= ( 1u << static_cast<unsigned>( active_slot_ ) );
        for ( int s = 0; s < kMaxSources; ++s )
        {
            const int jidx = pending_idx_[static_cast<std::size_t>( s )];
            if ( jidx < 0 )
                continue;
            const int tslot = jobs_[static_cast<std::size_t>( jidx )].view.tensor_idx;
            if ( tslot >= 0 && tslot < 32 )
                mask |= ( 1u << static_cast<unsigned>( tslot ) );
        }
        return mask;
    }

    void drain() noexcept
    {
        if ( !sink_.enabled() )
            return;
        std::unique_lock<light_ai::platform::PiMutex> lk( mx_ );
        const bool ok = cv_.wait_for( lk, std::chrono::milliseconds( 2000 ), [this]() noexcept {
            return stop_ || ( !any_pending_locked() && active_slot_ < 0 );
        } );
        if ( !ok )
            log_.error() << "stream_output: drain timeout\n";
    }

    double publish_frame( int frame, const FrameView& view, const DetList& dets, const TrajList& trajs,
                          const Tracker& tracker, int nsrc, bool defer_enc ) noexcept
    {
        rep_.report( frame, dets, trajs, view.src_idx, nsrc );
        if ( !sink_.enabled() || !sink_.viewer_live() )
            return 0.0;

        PublishJob& job = jobs_[static_cast<std::size_t>( staging_idx_ )];
        job.view = view;
        job.defer_enc = defer_enc;
        job.boxes.clear();
        job.callouts.clear();
        sink_.prepare_overlay( view, dets, trajs, tracker, job.boxes, job.callouts );
        const int s = ( view.src_idx >= 0 && view.src_idx < kMaxSources ) ? view.src_idx : 0;
        const std::size_t idx = static_cast<std::size_t>( s );
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            const int prev = pending_idx_[idx];
            pending_idx_[idx] = staging_idx_;  // drop-oldest per source: swap slot index only
            staging_idx_ = ( prev >= 0 ) ? prev : acquire_free_job_locked();
        }
        cv_.notify_one();
        return 0.0;
    }

    template <class Srcs>
    void idle_tick( PerfClock::time_point t0, const Srcs& srcs ) noexcept
    {
        flush_dirty();
        if ( !sink_.enabled() || !sink_.viewer_live() )
            return;
        const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                   PerfClock::now() - t0 )
                                   .count();
        const int64_t step_us = fps_ > 0 ? 1000000LL / fps_ : 40000;
        if ( last_idle_us_ >= 0 && now_us - last_idle_us_ < step_us )
            return;
        std::array<bool, kMaxSources> absent {};
        const bool any_absent = srcs.absent_mask( absent );
        if ( !any_absent && srcs.size() > 0 )  // no configured sources: one gray canvas
            return;
        last_idle_us_ = now_us;
        post_idle( now_us, absent, srcs.size() );
    }

    OverlayPerfWindow take_perf() noexcept
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( perf_mx_ );
        const OverlayPerfWindow out = perf_snap_;
        perf_snap_.reset();
        return out;
    }

    bool has_enc_perf() const noexcept { return sink_.has_enc_perf(); }

    EncPerfWindow take_enc_perf() noexcept
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( perf_mx_ );
        const EncPerfWindow out = enc_perf_snap_;
        enc_perf_snap_.reset();
        return out;
    }

    void summary( int frames, double elapsed_sec, int reconnects ) const noexcept
    {
        rep_.summary( frames, elapsed_sec, reconnects );
    }

    Sink& sink() noexcept { return sink_; }
    const Sink& sink() const noexcept { return sink_; }

private:
    struct PublishJob
    {
        FrameView view {};
        GpuBoxList boxes {};
        CalloutList callouts {};
        bool defer_enc = false;
    };

    struct IdleJob
    {
        int64_t ts_us = 0;
        std::array<bool, kMaxSources> absent {};
        int nabs = 0;
    };

private:
    void stop_worker() noexcept
    {
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }

    void post_idle( int64_t ts_us, const std::array<bool, kMaxSources>& absent, int nabs ) noexcept
    {
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            idle_.ts_us = ts_us;
            idle_.absent = absent;
            idle_.nabs = nabs;
            has_idle_ = true;
        }
        cv_.notify_one();
    }

    void consume_controls() noexcept
    {
        bool flush = false;
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            flush = flush_req_;
            flush_req_ = false;
        }
        if ( flush )
            flush_now();
    }

    // Worker thread, mx_ not held (the sink locks its packet queue): when the deferred canvas is due, us of
    // steady_clock; -1 = no timer (no viewer, or nothing deferred).
    int64_t flush_deadline_us() const noexcept
    {
        return ( sink_.enabled() && sink_.viewer_live() ) ? sink_.next_flush_us() : -1;
    }

    // Worker thread. A flush can leave its tick due (no free encoder slot, a session about to close).
    void flush_now() noexcept
    {
        sink_.flush_dirty();
        const int64_t due_us = flush_deadline_us();
        flush_missed_ = due_us >= 0 && due_us <= steady_us( PerfClock::now() );
    }

    // false: flush_us arrived with nothing posted. flush_us < 0: no timeout at all.
    bool wait_for_work( std::unique_lock<light_ai::platform::PiMutex>& lk, int64_t flush_us ) noexcept
    {
        const auto posted = [this]() noexcept { return stop_ || any_pending_locked() || has_idle_ || flush_req_; };
        if ( flush_us < 0 )
        {
            flush_missed_ = false;  // nothing is deferred: no tick is left to retry
            cv_.wait( lk, posted );
            return true;
        }
        const int64_t floor_us = flush_missed_ ? static_cast<int64_t>( kFlushBackoffUs ) : 0;
        const int64_t wait_us = std::max( floor_us, flush_us - steady_us( PerfClock::now() ) );
        return cv_.wait_for( lk, std::chrono::microseconds( wait_us ), posted );
    }

    // The next pending job in round-robin source order, now the active one; -1 = none.
    int take_pending_locked() noexcept
    {
        for ( int off = 0; off < kMaxSources; ++off )
        {
            const int s = ( next_src_ + off ) % kMaxSources;
            const std::size_t idx = static_cast<std::size_t>( s );
            const int jidx = pending_idx_[idx];
            if ( jidx < 0 )
                continue;
            pending_idx_[idx] = -1;
            next_src_ = ( s + 1 ) % kMaxSources;
            active_slot_ = jobs_[static_cast<std::size_t>( jidx )].view.tensor_idx;
            return jidx;
        }
        return -1;
    }

    int acquire_free_job_locked() noexcept
    {
        for ( int i = 0; i < kJobPoolSize; ++i )
        {
            const uint32_t bit = 1u << static_cast<unsigned>( i );
            if ( ( free_mask_ & bit ) != 0 )
            {
                free_mask_ &= ~bit;
                return i;
            }
        }
        return 0;  // unreachable: kJobPoolSize == kMaxSources + 2
    }

    void release_job_locked( int jidx ) noexcept
    {
        if ( jidx >= 0 && jidx < kJobPoolSize )
            free_mask_ |= ( 1u << static_cast<unsigned>( jidx ) );
    }

    bool any_pending_locked() const noexcept
    {
        for ( int s = 0; s < kMaxSources; ++s )
        {
            if ( pending_idx_[static_cast<std::size_t>( s )] >= 0 )
                return true;
        }
        return false;
    }

    bool slot_pending_locked( int slot ) const noexcept
    {
        for ( int s = 0; s < kMaxSources; ++s )
        {
            const int jidx = pending_idx_[static_cast<std::size_t>( s )];
            if ( jidx >= 0 && jobs_[static_cast<std::size_t>( jidx )].view.tensor_idx == slot )
                return true;
        }
        return false;
    }

    // false = stop with nothing left to render. flush_due: only the flush tick arrived.
    bool take_work( int& pub_idx, IdleJob& ijob, bool& has_idle, bool& flush_due ) noexcept
    {
        pub_idx = -1;
        has_idle = false;
        const int64_t flush_us = flush_deadline_us();
        std::unique_lock<light_ai::platform::PiMutex> lk( mx_ );
        flush_due = !wait_for_work( lk, flush_us );
        if ( flush_due )
            return true;
        if ( stop_ && !any_pending_locked() )
            return false;
        pub_idx = take_pending_locked();
        has_idle = ( pub_idx < 0 ) && has_idle_;
        if ( has_idle )
        {
            ijob = idle_;
            has_idle_ = false;
        }
        return true;
    }

    void worker_loop() noexcept
    {
        if ( pin_worker_ )
        {
            prefault_current_thread_stack();
            pin_current_thread_rt( "stream output", -1, 60, log_ );
        }
        IdleJob ijob {};
        int pub_idx = -1;
        bool has_idle = false;
        bool flush_due = false;
        while ( take_work( pub_idx, ijob, has_idle, flush_due ) )
        {
            if ( flush_due )
                flush_now();
            const bool has_pub = pub_idx >= 0;
            if ( has_pub )
            {
                const PublishJob& pjob = jobs_[static_cast<std::size_t>( pub_idx )];
                static_cast<void>( sink_.render_and_publish( pjob.view, pjob.boxes, pjob.callouts, pjob.defer_enc ) );
                flush_missed_ = false;  // a new canvas: its tick has not been tried yet
                {
                    const std::lock_guard<light_ai::platform::PiMutex> plk( perf_mx_ );
                    perf_snap_.merge( sink_.take_perf() );
                    if ( sink_.has_enc_perf() )
                        enc_perf_snap_.merge( sink_.take_enc_perf() );
                }
                {
                    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
                    release_job_locked( pub_idx );
                    active_slot_ = -1;
                }
                cv_.notify_all();
            }
            if ( has_idle )
            {
                sink_.publish_idle( ijob.ts_us, ijob.absent.data(), ijob.nabs );
                flush_missed_ = false;
            }
            bool pending_now = false;
            {
                const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
                pending_now = any_pending_locked();
            }
            if ( !pending_now )
                consume_controls();
            if ( !has_pub && sink_.has_enc_perf() )
            {
                const std::lock_guard<light_ai::platform::PiMutex> plk( perf_mx_ );
                enc_perf_snap_.merge( sink_.take_enc_perf() );
            }
        }
        sink_.release_worker_context();
    }

private:
    const Log& log_;
    Sink sink_;
    ConsoleReporter rep_;
    const bool pin_worker_;
    int fps_ = 0;
    int64_t last_idle_us_ = -1;

    mutable light_ai::platform::PiMutex mx_;
    light_ai::platform::PiCondVar cv_;
    bool stop_ = false;
    bool flush_req_ = false;
    std::array<PublishJob, kJobPoolSize> jobs_ {};
    std::array<int, kMaxSources> pending_idx_ {};
    uint32_t free_mask_ = ( ( 1u << static_cast<unsigned>( kJobPoolSize ) ) - 1u ) & ~1u;
    int staging_idx_ = 0;  // producer-only staging slot (never read by worker)
    int next_src_ = 0;
    bool has_idle_ = false;
    IdleJob idle_ {};
    int active_slot_ = -1;
    bool flush_missed_ = false;  // worker thread only: the last flush left its tick due, nothing published since

    light_ai::platform::PiMutex perf_mx_;
    OverlayPerfWindow perf_snap_ {};
    EncPerfWindow enc_perf_snap_ {};

    JoiningThread worker_;
};

class OverlaySink;
using StreamOutput = BasicStreamOutput<OverlaySink>;
