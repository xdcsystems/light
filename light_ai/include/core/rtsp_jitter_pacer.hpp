// RtspJitterPacer: the pre-decode playout buffer of an rtsp:// source
// (--rtsp-jitter-ms B). A fixed ring of compressed access units (Annex-B), each
// due at cap_us + B, where cap_us is the RtpClock time of the unit
// (core/rtp_clock.hpp, strictly increasing). It holds no decoded picture: the
// decoder's DPB (kMaxDpbSlots) is never tied up by the delay.
//
// No re-buffering: a unit that is due is handed out at once, so after a gap
// longer than B the backlog runs without a sleep and the delay returns to B.
//
// An H.264 P unit is never dropped alone (it breaks the references):
//   lagging (the ring is full, or it spans more than B + kOverflowSlackUs): every
//     unit before the newest key unit is dropped (idr_skips());
//   full with no newer key unit: the ring is dropped as a whole and the consumer
//     must reset the decoder (Action::Resync, overflow_resyncs()). While it
//     spans too much without a key unit, the units are decoded without a sleep
//     (Action::FastForwardDecode).
//
// push() does not allocate while the units fit the slot reserve
// (kDefaultSlotReserve, committed by init()). A larger one grows its buffer to
// kMaxAuBytes, once per buffer.
//
// SDK-free, no thread and no lock inside: one thread at a time (the owner's
// mutex). Host-tested and fuzzed in test_rtsp_jitter_pacer.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/status.hpp"

class RtspJitterPacer
{
public:
    enum : int
    {
        // 500 ms at 30 FPS is 15 units; the rest is room for a burst. The frame rate times B must stay under the
        // ring: up to 45 FPS at B = 500 ms, 60 FPS at B = 350 ms. Over it the ring fills in steady state.
        kMaxSlots = 24,
    };
    enum : int64_t
    {
        kOverflowSlackUs = 35000,  // over B: one frame interval
        kUnderrunSlackUs = 5000,   // a unit handed out this much after its due time is late
    };
    enum : size_t
    {
        kDefaultSlotReserve = 128 * 1024,
        kMaxAuBytes = 512 * 1024,
    };

    enum class Action : uint8_t
    {
        Empty,              // nothing to do until a push
        Resync,             // reset the decoder; reported once per request
        Wait,               // the head is due in Poll::wait_us (> 0)
        DecodeAndPublish,   // pop() the head: it is due
        FastForwardDecode,  // pop() the head without a sleep: the consumer lags
    };

    enum class Push : uint8_t
    {
        Queued,
        Ignored,   // an empty unit
        Overflow,  // full with no key unit: the ring and this unit are gone, Resync follows
        Rejected,  // over kMaxAuBytes, or no memory: as on_corrupt()
    };

    struct Poll
    {
        Action action = Action::Empty;
        int64_t wait_us = 0;
    };

    // What pop() hands out with the bytes.
    struct Unit
    {
        int64_t cap_us = 0;
        int64_t due_us = 0;
        bool is_key = false;
    };

public:
    // B = jitter_ms. 0 allocates nothing. Clears the ring; a repeat keeps the reserved buffers.
    // Not ok: NoMemory.
    Status init( int jitter_ms ) noexcept;
    // Empties the ring and zeroes the counters; the slot buffers stay reserved.
    void clear() noexcept;

    Push push( const uint8_t* data, size_t size, int64_t cap_us, bool is_key ) noexcept;
    // A damaged or lost unit: the whole ring is dropped and the decoder is reset. The queued units from before
    // the damage go with it, although they could still be decoded: up to B of good picture is lost.
    void on_corrupt() noexcept;
    // The next step at now_us. Resync is consumed by the call that returns it.
    Poll poll_action( int64_t now_us ) noexcept;
    // Takes the head (the ring must not be empty): its bytes are swapped into au, whose old buffer the slot reuses.
    Unit pop( int64_t now_us, std::vector<uint8_t>& au ) noexcept;
    // True when the wait of the last Action::Wait is stale: the head it waited for is gone, or the ring spans too much.
    bool due_changed_or_overflow() const noexcept { return head_seq_ != waited_seq_ || span_over(); }

    bool empty() const noexcept { return count_ == 0; }
    int depth() const noexcept { return count_; }
    bool needs_resync() const noexcept { return need_resync_; }
    int64_t span_us() const noexcept { return count_ > 1 ? at( count_ - 1 ).cap_us - at( 0 ).cap_us : 0; }
    // Bytes reserved by the slot buffers.
    size_t reserved_bytes() const noexcept;

    uint64_t fast_forwards() const noexcept { return fast_forwards_; }
    uint64_t idr_skips() const noexcept { return idr_skips_; }
    uint64_t underruns() const noexcept { return underruns_; }
    uint64_t overflow_resyncs() const noexcept { return overflow_resyncs_; }
    int max_depth() const noexcept { return max_depth_; }

private:
    struct Slot
    {
        std::vector<uint8_t> data;
        int64_t cap_us = 0;
        int64_t due_us = 0;
        bool is_key = false;
    };

private:
    const Slot& at( int i ) const noexcept { return slots_[static_cast<size_t>( ( head_ + i ) % kMaxSlots )]; }
    Slot& at( int i ) noexcept { return slots_[static_cast<size_t>( ( head_ + i ) % kMaxSlots )]; }
    bool span_over() const noexcept { return span_us() > target_us_ + kOverflowSlackUs; }
    // The consumer is behind: a second unit is due too, or the ring spans too much.
    bool lagging( int64_t now_us ) const noexcept { return span_over() || ( count_ > 1 && at( 1 ).due_us <= now_us ); }
    void drop_head( int n ) noexcept;
    // Drops every unit before the newest key unit. False: no key unit behind the head.
    bool skip_to_newest_key() noexcept;
    // Room for one unit in a full ring. False: the ring was dropped, Resync follows.
    bool make_room( bool incoming_is_key ) noexcept;

private:
    std::array<Slot, kMaxSlots> slots_ {};
    int64_t target_us_ = 0;
    int head_ = 0;
    int count_ = 0;
    bool need_resync_ = false;
    uint64_t head_seq_ = 0;    // changes whenever a head leaves the ring
    uint64_t waited_seq_ = 0;  // head_seq_ at the last Action::Wait
    uint64_t fast_forwards_ = 0;
    uint64_t idr_skips_ = 0;
    uint64_t underruns_ = 0;
    uint64_t overflow_resyncs_ = 0;
    int max_depth_ = 0;
};
