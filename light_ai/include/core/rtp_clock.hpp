// RtpClock: the RTP media time of a network stream mapped onto CLOCK_MONOTONIC.
//
// The caller gives each access unit its presentation time in microseconds (the
// 90 kHz RTP time rescaled; any origin) and the local monotonic time at which it
// received the unit. map() returns the unit's capture time on the local clock:
// pts_us + offset, where the offset follows recv_us - pts_us:
//   a unit earlier than predicted (less network delay, or a sender clock that
//     runs fast): the offset drops to it at once -- a minimum filter;
//   a unit later than predicted (jitter, or a sender clock that runs slow): the
//     offset rises by 1/kUpDiv (1/128) of the difference, kMaxUpStepUs (100 us)
//     at most.
// So a delay spike or a burst of late units barely moves the clock (5 late units:
// 0.5 ms at most), and a drift of +/-100 ppm at 30 FPS keeps the error under 1 ms.
// The price: a lasting rise of the network delay is followed at 100 us per unit at
// most (3.0 ms/s at 30 FPS) while the difference is over 12.8 ms, then ever more
// slowly: of a +100 ms step at 30 FPS, 95 ms after 33.1 s and 99 ms after 40.2 s
// (the integer division stops under kUpDiv us short). Until the clock has caught
// up, cap_us is early by the rest of the step, so a jitter buffer has that much
// less of its delay B left; a rise over kResyncGapUs resyncs at once.
//
// Resync (the offset restarts at this unit, so the result is recv_us): the media
// time jumps by more than kResyncGapUs (a reconnect, an RTP timestamp reset or
// wrap, a gap in the stream), steps back by more than kBackStepUs, or the
// difference to the prediction is over kResyncGapUs.
//
// Guarantees: the results are strictly increasing, and never later than recv_us,
// except where both cannot hold (recv_us did not advance past the last result):
// then the result is the last one + 1.
//
// SDK-free (host-tested in test_rtp_clock). One thread at a time.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

class RtpClock
{
public:
    enum : int64_t
    {
        kResyncGapUs = 2000000,
        kBackStepUs = 200000,
        kUpDiv = 128,
        kMaxUpStepUs = 100,
        kNoPts = std::numeric_limits<int64_t>::min(),  // "this unit has no presentation time"
    };

    // pts_us: the media time, or kNoPts (then the result is recv_us, and the
    // media timeline stays). recv_us: CLOCK_MONOTONIC, >= 0.
    int64_t map( int64_t pts_us, int64_t recv_us ) noexcept
    {
        if ( pts_us == kNoPts )
            return publish( recv_us );
        const int64_t sample = recv_us - pts_us;
        if ( !synced_ || jumped( pts_us, sample ) )
        {
            if ( synced_ )
                ++resyncs_;
            synced_ = true;
            offset_us_ = sample;
        }
        offset_us_ = std::min( offset_us_, sample );  // an early unit: the offset drops to it
        if ( sample > offset_us_ )
            offset_us_ += std::min<int64_t>( ( sample - offset_us_ ) / kUpDiv, kMaxUpStepUs );
        last_pts_us_ = pts_us;
        return publish( std::min( pts_us + offset_us_, recv_us ) );
    }

    // Resyncs since construction or reset(); the first unit is not one.
    uint64_t resyncs() const noexcept { return resyncs_; }

    // Forgets the media timeline (a new session). The results stay increasing.
    void reset() noexcept
    {
        synced_ = false;
        resyncs_ = 0;
    }

private:
    bool jumped( int64_t pts_us, int64_t sample ) const noexcept
    {
        const int64_t step = pts_us - last_pts_us_;
        const int64_t err = sample - offset_us_;
        return step > kResyncGapUs || step < -kBackStepUs || err > kResyncGapUs || err < -kResyncGapUs;
    }

    int64_t publish( int64_t cap_us ) noexcept
    {
        last_cap_us_ = std::max( cap_us, last_cap_us_ + 1 );
        return last_cap_us_;
    }

private:
    int64_t offset_us_ = 0;
    int64_t last_pts_us_ = 0;
    int64_t last_cap_us_ = -1;
    uint64_t resyncs_ = 0;
    bool synced_ = false;
};
