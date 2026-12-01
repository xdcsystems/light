// The RtspJitterPacer hand-off between the two threads of a paced rtsp source
// (source/net_rtsp_source.hpp): push_paced_unit() / drop_paced_units() for the
// producer, wait_paced_unit() for the consumer, the pacer thread. SDK-free, so
// the ThreadSanitizer suite (test_rtsp_jitter_threads) runs this very code.
//
// The protocol, everything under mx unless noted:
//   the producer: pacer.push() / on_corrupt(), then, outside mx, cv.notify_one().
//     A push notifies only when the wait of the consumer is stale: the ring was
//     empty, a resync is asked for, or due_changed_or_overflow(). While the consumer
//     waits on the head, a unit queued behind it wakes nobody. At its end, however it ends,
//     rx_done = true and cv.notify_all(); an application stop that ended it sets
//     stop = true too;
//   a teardown: worker_stop (atomic), then stop = true and cv.notify_all();
//   a retire: worker_stop alone, with no lock and no notify. It reaches the
//     consumer through the producer's rx_done, or at the end of a timed wait.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "core/perf_clock.hpp"
#include "core/rtsp_jitter_pacer.hpp"
#include "platform/pi_mutex.hpp"

// The shared state of one hand-off; every member belongs to the caller.
struct JitterHandoff
{
    light_ai::platform::PiMutex& mx;
    light_ai::platform::PiCondVar& cv;
    RtspJitterPacer& pacer;
    const bool& stop;
    const bool& rx_done;
    const std::atomic<bool>& worker_stop;
};

struct PacedUnit
{
    RtspJitterPacer::Unit unit;
    bool resync = false;  // reset the decoder; no unit
};

struct PacedPush
{
    RtspJitterPacer::Push pushed = RtspJitterPacer::Push::Ignored;
    bool first_overflow = false;  // the first Push::Overflow since the ring was cleared
};

// One unit into the ring (see the protocol above).
inline PacedPush push_paced_unit( const JitterHandoff& h, const uint8_t* data, size_t size, int64_t cap_us, bool is_key ) noexcept
{
    PacedPush out;
    bool wake = false;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( h.mx );
        const bool was_empty = h.pacer.empty();
        out.pushed = h.pacer.push( data, size, cap_us, is_key );
        out.first_overflow = out.pushed == RtspJitterPacer::Push::Overflow && h.pacer.overflow_resyncs() == 1;
        wake = out.pushed != RtspJitterPacer::Push::Ignored &&
               ( was_empty || h.pacer.needs_resync() || h.pacer.due_changed_or_overflow() );
    }
    if ( wake )
        h.cv.notify_one();
    return out;
}

// A damaged or lost unit: the ring is dropped, and the consumer is woken for the resync.
inline void drop_paced_units( const JitterHandoff& h ) noexcept
{
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( h.mx );
        h.pacer.on_corrupt();
    }
    h.cv.notify_one();
}

namespace jitter_detail
{
    // Sleeps until the poll result can have changed. lk is held.
    inline void sleep_on( const JitterHandoff& h, std::unique_lock<light_ai::platform::PiMutex>& lk,
                          const RtspJitterPacer::Poll& next ) noexcept
    {
        if ( next.action == RtspJitterPacer::Action::Empty )
        {
            h.cv.wait( lk, [&h]() noexcept { return h.stop || h.rx_done || !h.pacer.empty() || h.pacer.needs_resync(); } );
            return;
        }
        // The tail after the producer's end is still paced: only a change of rx_done wakes, or the wait would spin.
        const bool done_before = h.rx_done;
        h.cv.wait_for( lk, std::chrono::microseconds( next.wait_us ), [&h, done_before]() noexcept {
            return h.stop || h.rx_done != done_before || h.pacer.needs_resync() || h.pacer.due_changed_or_overflow();
        } );
    }
}  // namespace jitter_detail

// Blocks for the next step: true with out.resync, or with a unit that is due and
// its bytes in au (swapped, not copied). False: stop or worker_stop (at once, the
// queued units stay), or the producer is done and the ring is empty.
inline bool wait_paced_unit( const JitterHandoff& h, std::vector<uint8_t>& au, PacedUnit& out ) noexcept
{
    using Action = RtspJitterPacer::Action;
    std::unique_lock<light_ai::platform::PiMutex> lk( h.mx );
    while ( !h.stop && !h.worker_stop.load( std::memory_order_acquire ) )
    {
        const int64_t now_us = steady_us( PerfClock::now() );
        const RtspJitterPacer::Poll next = h.pacer.poll_action( now_us );
        if ( next.action == Action::Resync )
        {
            out = PacedUnit { {}, true };
            return true;
        }
        if ( next.action == Action::DecodeAndPublish || next.action == Action::FastForwardDecode )
        {
            out = PacedUnit { h.pacer.pop( now_us, au ), false };
            return true;
        }
        if ( next.action == Action::Empty && h.rx_done )
            return false;
        jitter_detail::sleep_on( h, lk, next );
    }
    return false;
}
