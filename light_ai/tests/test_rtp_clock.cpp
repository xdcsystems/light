#include <algorithm>
#include <cstdint>

#include "check.hpp"
#include "core/rtp_clock.hpp"
#include "suites.hpp"

namespace
{
    enum : int64_t
    {
        kFrameUs = 33333,            // 30 FPS
        kBaseDelayUs = 20000,        // the least network delay of the simulated stream
        kStartUs = 5000000000LL,     // local clock at the first unit
        kPtsOriginUs = 123456789LL,  // any media origin
    };

    // A deterministic network jitter of 0 .. 30 ms; every 7th unit arrives with none.
    int64_t jitter_us( int i )
    {
        return i % 7 == 0 ? 0 : ( static_cast<int64_t>( i ) * 7919 ) % 30000;
    }

    struct Span
    {
        int64_t max_early = 0;  // how far a result fell below the jitter-free arrival
        int64_t max_late = 0;   // how far it stayed above it
        bool increasing = true;
        bool not_in_future = true;
    };

    // frames units of a 30 FPS stream whose sender clock drifts by ppm against
    // the local one; the error is measured after the first 100 units.
    Span run_stream( RtpClock& clk, int frames, int64_t ppm )
    {
        Span s;
        int64_t last = -1;
        int64_t prev_recv = 0;
        for ( int i = 0; i < frames; ++i )
        {
            const int64_t local = kStartUs + i * kFrameUs;
            const int64_t pts = kPtsOriginUs + i * kFrameUs + i * kFrameUs * ppm / 1000000;
            const int64_t ideal = local + kBaseDelayUs;
            const int64_t recv = std::max( ideal + jitter_us( i ), prev_recv + 100 );
            prev_recv = recv;
            const int64_t cap = clk.map( pts, recv );
            s.increasing = s.increasing && cap > last;
            s.not_in_future = s.not_in_future && cap <= recv;
            last = cap;
            if ( i < 100 )
                continue;
            s.max_early = std::max( s.max_early, ideal - cap );
            s.max_late = std::max( s.max_late, cap - ideal );
        }
        return s;
    }

    void test_jitter_and_drift( TestRun& t )
    {
        for ( const int64_t ppm : { int64_t { 0 }, int64_t { 100 }, int64_t { -100 } } )
        {
            RtpClock clk;
            const Span s = run_stream( clk, 18000, ppm );  // 10 minutes
            CHECK( t, s.increasing );
            CHECK( t, s.not_in_future );
            // The 0..30 ms jitter is filtered out to under 3 ms around the least delay.
            CHECK( t, s.max_early < 3000 );
            CHECK( t, s.max_late < 3000 );
            CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
        }
    }

    void test_delay_changes( TestRun& t )
    {
        RtpClock clk;
        CHECK_EQ( t, clk.map( 0, kStartUs ), int64_t { kStartUs } );
        // A 100 ms delay spike, a difference over kUpDiv * 100 us = 12 800 us: the clock rises by the cap, 100 us.
        CHECK_EQ( t, clk.map( kFrameUs, kStartUs + kFrameUs + 100000 ), int64_t { kStartUs + kFrameUs + 100 } );
        // A difference under 12 800 us: the clock rises by 1/128 of it, just under the cap and far under it.
        int64_t off = kStartUs + 100;
        CHECK_EQ( t, clk.map( 2 * kFrameUs, off + 2 * kFrameUs + 12672 ), off + 2 * kFrameUs + 99 );
        off += 99;
        CHECK_EQ( t, clk.map( 3 * kFrameUs, off + 3 * kFrameUs + 1280 ), off + 3 * kFrameUs + 10 );
        // The delay drops: the clock follows at once.
        const int64_t early = kStartUs + 4 * kFrameUs - 15000;
        CHECK_EQ( t, clk.map( 4 * kFrameUs, early ), early );
        CHECK_EQ( t, clk.map( 5 * kFrameUs, early + kFrameUs ), early + kFrameUs );
    }

    // 5 units held back by a Wi-Fi stall arrive back to back, each over 150 ms late, so every step hits the cap:
    // together they move the clock by 500 us.
    void test_late_burst( TestRun& t )
    {
        RtpClock clk;
        CHECK_EQ( t, clk.map( 0, kStartUs ), int64_t { kStartUs } );
        const int64_t burst_us = kStartUs + 5 * kFrameUs + 150000;
        int64_t shift = 0;
        for ( int i = 1; i <= 5; ++i )
        {
            shift = clk.map( i * kFrameUs, burst_us + i * 100 ) - ( kStartUs + i * kFrameUs );
            CHECK_EQ( t, shift, int64_t { i } * RtpClock::kMaxUpStepUs );
        }
        CHECK( t, shift <= 500 );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
    }

    // A lasting +100 ms step of the delay at 30 FPS: 95 ms of it is followed within 1000 units (33.3 s) and 99 ms
    // within 1210 (40.3 s). The integer 1/128 stops under 128 us short of the step.
    void test_lasting_step( TestRun& t )
    {
        RtpClock clk;
        CHECK_EQ( t, clk.map( 0, kStartUs ), int64_t { kStartUs } );
        int at_95ms = 0;
        int at_99ms = 0;
        int64_t shift = 0;
        for ( int i = 1; i <= 1800; ++i )  // 60 s
        {
            const int64_t local = kStartUs + i * kFrameUs;
            shift = clk.map( i * kFrameUs, local + 100000 ) - local;
            if ( at_95ms == 0 && shift >= 95000 )
                at_95ms = i;
            if ( at_99ms == 0 && shift >= 99000 )
                at_99ms = i;
        }
        CHECK( t, at_95ms > 0 && at_95ms <= 1000 );
        CHECK( t, at_99ms > 0 && at_99ms <= 1210 );
        CHECK_EQ( t, shift, int64_t { 99873 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
    }

    void test_loss_and_resync( TestRun& t )
    {
        RtpClock clk;
        CHECK_EQ( t, clk.map( 0, 1000000 ), int64_t { 1000000 } );
        // Lost units: a 1 s hole in both timelines is no resync.
        CHECK_EQ( t, clk.map( 1000000, 2000000 ), int64_t { 2000000 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
        // A gap over 2 s.
        CHECK_EQ( t, clk.map( 3500000, 4400000 ), int64_t { 4400000 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 1 } );
        // An RTP timestamp reset (reconnect).
        CHECK_EQ( t, clk.map( 0, 4500000 ), int64_t { 4500000 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 2 } );
        // A 32-bit wrap of the 90 kHz counter: 2^32 / 90000 s.
        constexpr int64_t wrap_us = 47721858844LL;
        CHECK_EQ( t, clk.map( wrap_us, 4600000 ), int64_t { 4600000 } );
        CHECK_EQ( t, clk.map( 33333, 4633333 ), int64_t { 4633333 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 4 } );
        // A step back over kBackStepUs (under 2 s) resyncs: the clock must not freeze.
        CHECK_EQ( t, clk.map( 1033333, 5633333 ), int64_t { 5633333 } );
        CHECK_EQ( t, clk.map( 533333, 5700000 ), int64_t { 5700000 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 5 } );
        // The same media step with a local stall over 2 s: the difference resyncs.
        CHECK_EQ( t, clk.map( 566666, 9000000 ), int64_t { 9000000 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 6 } );
        clk.reset();
        CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
        CHECK_EQ( t, clk.map( 999999999, 9100000 ), int64_t { 9100000 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
    }

    void test_no_pts_and_monotonic( TestRun& t )
    {
        RtpClock clk;
        CHECK_EQ( t, clk.map( RtpClock::kNoPts, 500 ), int64_t { 500 } );
        CHECK_EQ( t, clk.map( 0, 1000000 ), int64_t { 1000000 } );
        CHECK_EQ( t, clk.map( RtpClock::kNoPts, 1020000 ), int64_t { 1020000 } );
        // The media timeline survives a unit without a time.
        CHECK_EQ( t, clk.map( 33333, 1033333 ), int64_t { 1033333 } );
        CHECK_EQ( t, clk.resyncs(), uint64_t { 0 } );
        // A small step back (reordering): increasing wins, at most by 1 us per unit.
        CHECK_EQ( t, clk.map( 20000, 1033333 ), int64_t { 1033334 } );
        // The local clock did not advance: the last result + 1.
        CHECK_EQ( t, clk.map( RtpClock::kNoPts, 1033333 ), int64_t { 1033335 } );
        // reset() keeps the results increasing.
        clk.reset();
        CHECK_EQ( t, clk.map( 0, 1033000 ), int64_t { 1033336 } );
    }
}  // namespace

void test_rtp_clock( TestRun& t )
{
    test_jitter_and_drift( t );
    test_delay_changes( t );
    test_late_burst( t );
    test_lasting_step( t );
    test_loss_and_resync( t );
    test_no_pts_and_monotonic( t );
}
