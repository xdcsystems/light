#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "check.hpp"
#include "core/encode_pacer.hpp"
#include "core/net_perf.hpp"
#include "suites.hpp"

namespace
{
    void single_view( TestRun& t )
    {
        // VFR (fps <= 0): every live frame is encoded, however close.
        EncodePacer vfr( 1, 0 );
        CHECK( t, vfr.admit( 1000, 0, 1 ) );
        CHECK( t, vfr.admit( 1001, 0, 1 ) );
        CHECK( t, vfr.admit( 1001, EncodePacer::kBusyDepth - 1, 1 ) );
        CHECK( t, !vfr.admit( 1002, EncodePacer::kPauseDepth, 1 ) );

        // CFR (fps > 0): single camera respects 1000000 / fps pacing.
        EncodePacer cfr( 1, 25 );
        CHECK( t, cfr.admit( 100000, 0, 1 ) );
        CHECK( t, !cfr.admit( 110000, 0, 1 ) );
        CHECK( t, !cfr.admit( 139999, 0, 1 ) );
        CHECK( t, cfr.admit( 140000, 0, 1 ) );
    }

    void multi_cfr( TestRun& t )
    {
        // 25 fps: one encode per 40 ms; frames in between update the canvas only.
        EncodePacer p( 2, 25 );
        CHECK( t, p.admit( 100000, 0, 1 ) );  // the first frame of a session
        CHECK( t, !p.admit( 110000, 0, 1 ) );
        CHECK( t, !p.admit( 139999, 0, 1 ) );
        CHECK( t, p.admit( 140000, 0, 1 ) );  // measured from the last ENCODED frame
        CHECK( t, !p.admit( 170000, 5, 1 ) );  // queue depth below pause does not speed up CFR
        // No timestamp: always encoded, and the next frame starts over.
        CHECK( t, p.admit( -1, 0, 1 ) );
        CHECK( t, p.admit( 170001, 0, 1 ) );
    }

    void multi_vfr( TestRun& t )
    {
        // Follow the source: 33.3 ms (~30 fps), 40 ms (25 fps) at kHeavyDepth or more.
        EncodePacer p( 3, 0 );
        CHECK( t, p.admit( 0, 0, 1 ) );
        CHECK( t, !p.admit( 33332, 0, 1 ) );
        CHECK( t, p.admit( 33333, 0, 1 ) );
        CHECK( t, !p.admit( 66665, EncodePacer::kBusyDepth, 1 ) );
        CHECK( t, p.admit( 66666, EncodePacer::kBusyDepth, 1 ) );
        CHECK( t, !p.admit( 106665, EncodePacer::kHeavyDepth, 1 ) );
        CHECK( t, p.admit( 106666, EncodePacer::kHeavyDepth, 1 ) );
    }

    void epochs( TestRun& t )
    {
        // A new session: its first live frame is always encoded, whatever the
        // stamp of the previous session.
        EncodePacer p( 2, 25 );
        CHECK( t, p.admit( 0, 0, 1 ) );
        CHECK( t, !p.admit( 1000, 0, 1 ) );
        CHECK( t, p.admit( 1000, 0, 2 ) );
        CHECK( t, !p.admit( 2000, 0, 2 ) );
        // The same holds when the previous stamp lies in the future (sources
        // with different clocks): the new epoch drops it.
        CHECK( t, p.admit( 900000, 0, 2 ) );
        CHECK( t, p.admit( 500000, 0, 3 ) );
    }

    void idle( TestRun& t )
    {
        EncodePacer p( 2, 25 );
        // Idle frames share the budget with live ones.
        CHECK( t, p.admit_idle( 100000, 0, 1 ) );
        CHECK( t, !p.admit( 110000, 0, 1 ) );
        CHECK( t, p.admit( 140000, 0, 1 ) );
        // A busy queue skips the idle tick and leaves the stamp alone.
        CHECK( t, !p.admit_idle( 150000, EncodePacer::kBusyDepth, 1 ) );
        CHECK( t, !p.admit( 170000, 0, 1 ) );
        CHECK( t, p.admit( 180000, 0, 1 ) );
        // Idle frames are encoded however close, and in single view too.
        CHECK( t, p.admit_idle( 180001, 0, 1 ) );
        EncodePacer s( 1, 25 );
        CHECK( t, s.admit_idle( 0, EncodePacer::kBusyDepth - 1, 1 ) );
        CHECK( t, !s.admit_idle( 1, EncodePacer::kBusyDepth, 1 ) );
        // An idle frame in a new session stamps that session: a live frame right after it waits.
        CHECK( t, p.admit_idle( 0, 0, 2 ) );
        CHECK( t, !p.admit( 1000, 0, 2 ) );
        // A skipped idle tick still enters the new session: the stale stamp is dropped.
        CHECK( t, !p.admit_idle( 5000, EncodePacer::kBusyDepth, 3 ) );
        CHECK( t, p.admit( 6000, 0, 3 ) );
        // [M-1]: out-of-order or negative admit_idle must not rewind a newer last_ts_us_.
        CHECK( t, p.admit_idle( 4000, 0, 3 ) );
        CHECK( t, p.admit_idle( -1, 0, 3 ) );
        CHECK( t, !p.admit( 45000, 0, 3 ) );
        CHECK( t, p.admit( 46000, 0, 3 ) );
    }

    // Publishes `frames` frames of source src, dt us apart from 0; returns the last stamp.
    int64_t publish_every( EncodePacer& p, int src, int64_t dt, int frames = 4 )
    {
        for ( int k = 0; k < frames; ++k )
            p.observe_source( src, static_cast<int64_t>( k ) * dt );
        return static_cast<int64_t>( frames - 1 ) * dt;
    }

    // The step of one source after 3 intervals of dt us.
    int64_t solo_period( int64_t dt )
    {
        EncodePacer p( 1, 0 );
        const int64_t last = publish_every( p, 0, dt );
        return p.fastest_period_us( last );
    }

    // The step with a source of period dt (3 intervals) beside one at 50 ms, asked at the latter's last stamp.
    int64_t period_beside_50ms( int64_t dt )
    {
        EncodePacer p( 2, 0 );
        publish_every( p, 0, dt );
        const int64_t last = publish_every( p, 1, 50000 );
        return p.fastest_period_us( last );
    }

    // Both sources go stale one after the other: the step follows the fresh one, then the 33.3 ms default.
    void both_sources_stale( TestRun& t )
    {
        EncodePacer p( 2, 0 );
        publish_every( p, 1, 36000 );      // s1: last at 108000
        publish_every( p, 0, 50000, 13 );  // s0: last at 600000
        CHECK_EQ( t, p.fastest_period_us( 600000 ), 36000 );
        CHECK_EQ( t, p.fastest_period_us( 1108001 ), 50000 );  // s1 silent for more than 1 s
        CHECK_EQ( t, p.fastest_period_us( 1600001 ), 33333 );  // s0 too: the default, neither period
    }

    // The sample window [10 ms, 500 ms] and the step clamp [33.3 ms, 200 ms]. The lower clamp equals the
    // no-source default (33333), so the 50 ms neighbour tells a clamped sample from an ignored one.
    void fastest_period_limits( TestRun& t )
    {
        CHECK_EQ( t, solo_period( 20000 ), 33333 );
        CHECK_EQ( t, period_beside_50ms( 20000 ), 33333 );
        CHECK_EQ( t, solo_period( 300000 ), 200000 );
        CHECK_EQ( t, period_beside_50ms( 9999 ), 50000 );   // under 10 ms: ignored
        CHECK_EQ( t, period_beside_50ms( 10000 ), 33333 );  // 10 ms counts
        CHECK_EQ( t, solo_period( 500000 ), 200000 );       // 500 ms counts
        CHECK_EQ( t, solo_period( 500001 ), 33333 );        // over 500 ms: ignored, the default
    }

    // Head age alone (depth 0) raises the multi-view VFR step to 40 ms. Every call is within 80 ms of the
    // first one, which starts the step-down hold, so the backpressure level stays 0.
    void heavy_age_step( TestRun& t )
    {
        EncodePacer p( 2, 0 );
        CHECK( t, p.admit( 0, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK( t, !p.admit( 39999, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK( t, p.admit( 40000, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK_EQ( t, p.backpressure_level(), 0 );
        // 1 us younger: the 33.3 ms step stays.
        EncodePacer young( 2, 0 );
        CHECK( t, young.admit( 0, 0, 1, EncodePacer::kHeavyAgeUs - 1 ) );
        CHECK( t, young.admit( 33333, 0, 1, EncodePacer::kHeavyAgeUs - 1 ) );
        // A fastest source at 50 ms keeps its step: 40 ms is a floor, not a replacement.
        EncodePacer slow( 2, 0 );
        const int64_t t0 = publish_every( slow, 0, 50000 );
        CHECK( t, slow.admit( t0, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK( t, !slow.admit( t0 + 40000, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK( t, !slow.admit( t0 + 49999, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK( t, slow.admit( t0 + 50000, 0, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK_EQ( t, slow.backpressure_level(), 0 );
    }

    void fastest_source_and_grid( TestRun& t )
    {
        // s0 at 20 fps (50 ms), s1 at ~30 fps (33.3 ms) with a 189 ms Wi-Fi spike:
        // the p25 rejects the spike and paces to the faster s1.
        EncodePacer p( 2, 0 );
        for ( int k = 0; k < 6; ++k )
            p.observe_source( 0, static_cast<int64_t>( k ) * 50000 );
        const int64_t s1_ts[6] = { 0, 33333, 66666, 255666, 288999, 322332 };
        for ( const int64_t ts : s1_ts )
            p.observe_source( 1, ts );
        CHECK_EQ( t, p.fastest_period_us( 322332 ), 33333 );
        CHECK( t, p.admit( 322332, 0, 1 ) );
        CHECK( t, !p.admit( 355664, 0, 1 ) );
        // Late tick (+2 ms): grid stays phase-locked at 355665, so next tick is 388998 (31.3 ms later).
        CHECK( t, p.admit( 357665, 0, 1 ) );
        CHECK( t, !p.admit( 388997, 0, 1 ) );
        CHECK( t, p.admit( 388998, 0, 1 ) );
        // Stall (>1 full period late): resyncs grid without a catch-up burst.
        CHECK( t, p.admit( 520000, 0, 1 ) );
        CHECK( t, !p.admit( 553332, 0, 1 ) );
        CHECK( t, p.admit( 553333, 0, 1 ) );
        // s0 stays fresh at 50 ms while s1 goes silent after 322332 us.
        int64_t t0 = 300000;
        for ( int k = 0; k < 20; ++k )
        {
            t0 += 50000;
            p.observe_source( 0, t0 );
        }
        // s1 still counts at exactly 1 s of silence; 1 us later it is stale and the step falls back to s0.
        CHECK_EQ( t, p.fastest_period_us( 1322332 ), 33333 );
        CHECK_EQ( t, p.fastest_period_us( 1322333 ), 50000 );
        // Both sources stale: default step.
        CHECK_EQ( t, p.fastest_period_us( t0 + 1000001 ), 33333 );
        // s0 returns at 15 fps after a >1 s pause: old 50 ms history is dropped, so two intervals
        // are below kMinSamples (default step) and the third one yields the new cadence.
        const int64_t t1 = t0 + 1500000;
        for ( int k = 0; k < 3; ++k )
            p.observe_source( 0, t1 + static_cast<int64_t>( k ) * 66666 );
        CHECK_EQ( t, p.fastest_period_us( t1 + 133332 ), 33333 );
        p.observe_source( 0, t1 + 199998 );
        CHECK_EQ( t, p.fastest_period_us( t1 + 199998 ), 66666 );
        // Out-of-order timestamp behind grid is rejected without advancing grid.
        CHECK( t, p.admit( t1 + 300000, 0, 1 ) );
        CHECK( t, !p.admit( t1 + 290000, 0, 1 ) );
        both_sources_stale( t );
    }

    // Backpressure levels 1..3 floor the multi-view step over the fastest source's 33.3 ms.
    void backpressure_over_fastest( TestRun& t )
    {
        EncodePacer p( 2, 0 );
        for ( int k = 0; k < 5; ++k )
        {
            p.observe_source( 0, static_cast<int64_t>( k ) * 50000 );
            p.observe_source( 1, 66668 + static_cast<int64_t>( k ) * 33333 );
        }
        CHECK_EQ( t, p.fastest_period_us( 200000 ), 33333 );
        CHECK( t, p.admit( 200000, 0, 1 ) );
        p.observe_flush( 200000, 1 );  // level 1: 50 ms
        CHECK( t, !p.admit( 249999, 0, 1 ) );
        CHECK( t, p.admit( 250000, 0, 1 ) );
        p.observe_flush( 250000, 1 );  // level 2: 80 ms
        CHECK( t, !p.admit( 329999, 0, 1 ) );
        CHECK( t, p.admit( 330000, 0, 1 ) );
        p.observe_flush( 330000, 1 );  // level 3: 150 ms
        CHECK_EQ( t, p.backpressure_level(), 3 );
        CHECK( t, !p.admit( 479999, 0, 1 ) );
        CHECK( t, p.admit( 480000, 0, 1 ) );
    }

    // The encoder's perf histograms (net_perf.hpp): an edge value opens the next bucket of the < table and closes
    // its bucket of the <= table; NaN lands in the last bucket of both.
    void perf_buckets( TestRun& t )
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        EncPerfWindow enc;  // <10, 10-30, 30-50, 50-100, 100-250, >=250 ms
        const std::array<double, 11> enc_ms { 9.99, 10.0, 29.9, 30.0, 50.0, 99.0, 100.0, 249.0, 250.0, 1e9, nan };
        for ( const double ms : enc_ms )
            enc.add_dt_enc( ms );
        const std::array<uint32_t, 6> enc_want { 1, 2, 1, 2, 2, 3 };
        for ( size_t i = 0; i < enc_want.size(); ++i )
            CHECK_EQ( t, enc.dt_enc_hist[i], enc_want[i] );

        MuxPerfWindow mux;  // <=5, 5-20, 20-100, >100 ms
        const std::array<double, 7> mux_ms { 5.0, 5.01, 20.0, 20.5, 100.0, 100.1, nan };
        for ( const double ms : mux_ms )
            mux.add_mux_write( ms );
        const std::array<uint32_t, 4> mux_want { 1, 2, 2, 2 };
        for ( size_t i = 0; i < mux_want.size(); ++i )
            CHECK_EQ( t, mux.mux_write_hist[i], mux_want[i] );
    }
    void backpressure_hysteresis( TestRun& t )
    {
        // Pause-on-critical and hysteresis resume (8 -> 6).
        EncodePacer vfr( 1, 0 );
        CHECK( t, vfr.admit( 100000, 0, 1 ) );
        CHECK( t, !vfr.admit( 200000, EncodePacer::kPauseDepth, 1 ) );
        CHECK( t, vfr.backpressure_paused() );
        CHECK_EQ( t, vfr.backpressure_level(), 3 );
        // Still paused above kHeavyDepth.
        CHECK( t, !vfr.admit( 400000, EncodePacer::kHeavyDepth + 1, 1 ) );
        CHECK( t, vfr.backpressure_paused() );
        // Resumes once drained to <= kHeavyDepth (6), still throttled at level 3 (150 ms).
        CHECK( t, vfr.admit( 500000, EncodePacer::kHeavyDepth, 1 ) );
        CHECK( t, !vfr.backpressure_paused() );
        CHECK( t, !vfr.admit( 600000, 0, 1 ) );  // < 150 ms while at level 3
        CHECK( t, vfr.admit( 650000, 0, 1 ) );   // >= 150 ms

        // Anti-oscillation: 2 s clean is not enough to recover (< 8 s hold-down).
        CHECK( t, vfr.admit( 2650000, EncodePacer::kLowDepth, 1 ) );
        CHECK_EQ( t, vfr.backpressure_level(), 3 );
        // Continuous 8 s clean steps down one level at a time (3 -> 2 -> 1 -> 0).
        CHECK( t, vfr.admit( 8700000, EncodePacer::kLowDepth, 1 ) );
        CHECK_EQ( t, vfr.backpressure_level(), 2 );
        CHECK( t, vfr.admit( 16800000, EncodePacer::kLowDepth, 1 ) );
        CHECK_EQ( t, vfr.backpressure_level(), 1 );
        CHECK( t, vfr.admit( 24900000, EncodePacer::kLowDepth, 1 ) );
        CHECK_EQ( t, vfr.backpressure_level(), 0 );

        // Gradual step-down with 80 ms hold / 250 ms cooldown and immediate flush escalation.
        EncodePacer mp( 2, 0 );
        CHECK( t, mp.admit( 0, 0, 1 ) );
        CHECK( t, mp.admit( 100000, EncodePacer::kBusyDepth, 1 ) );    // transient < 80 ms
        CHECK_EQ( t, mp.backpressure_level(), 0 );
        CHECK( t, mp.admit( 180000, EncodePacer::kBusyDepth, 1 ) );    // sustained >= 80 ms -> level 1
        CHECK_EQ( t, mp.backpressure_level(), 1 );
        CHECK( t, mp.admit( 350000, EncodePacer::kHeavyDepth, 1 ) );   // cooldown < 250 ms
        CHECK_EQ( t, mp.backpressure_level(), 1 );
        CHECK( t, mp.admit( 430000, EncodePacer::kHeavyDepth, 1 ) );   // sustained >= 80 ms + cooldown >= 250 ms -> level 2
        CHECK_EQ( t, mp.backpressure_level(), 2 );
        mp.observe_flush( 480000, 1 );
        CHECK_EQ( t, mp.backpressure_level(), 3 );
        // admit_idle respects bp_level_ floor (150 ms at level 3).
        CHECK( t, !mp.admit_idle( 520000, 0, 1 ) );
        CHECK( t, mp.admit_idle( 580000, 0, 1 ) );

        // Age-driven backpressure works even at low depth (e.g. throttled FPS before 300 ms qflush).
        EncodePacer age_p( 2, 0 );
        CHECK( t, age_p.admit( 0, 0, 1, 0 ) );
        CHECK( t, age_p.admit( 100000, 2, 1, EncodePacer::kBusyAgeUs ) );  // seeds hold timer
        CHECK_EQ( t, age_p.backpressure_level(), 0 );
        CHECK( t, age_p.admit( 180000, 2, 1, EncodePacer::kBusyAgeUs ) );  // >= 80 ms -> level 1
        CHECK_EQ( t, age_p.backpressure_level(), 1 );
        CHECK( t, !age_p.admit_idle( 350000, 1, 1, EncodePacer::kBusyAgeUs ) );  // idle skipped on busy age
        CHECK( t, !age_p.admit( 400000, 2, 1, EncodePacer::kPauseAgeUs ) );      // pauses before 300 ms qflush
        CHECK( t, age_p.backpressure_paused() );
        CHECK_EQ( t, age_p.backpressure_level(), 3 );
        // Stays paused while age > kHeavyAgeUs even if depth <= kHeavyDepth.
        CHECK( t, !age_p.admit( 600000, 2, 1, EncodePacer::kHeavyAgeUs + 1 ) );
        CHECK( t, age_p.backpressure_paused() );
        // Resumes once age <= kHeavyAgeUs and depth <= kHeavyDepth.
        CHECK( t, age_p.admit( 700000, 2, 1, EncodePacer::kHeavyAgeUs ) );
        CHECK( t, !age_p.backpressure_paused() );
        // High age blocks recovery even when depth <= kLowDepth.
        CHECK( t, age_p.admit( 9000000, 1, 1, EncodePacer::kLowAgeUs + 1 ) );
        CHECK_EQ( t, age_p.backpressure_level(), 3 );
        CHECK( t, age_p.admit( 9200000, 1, 1, EncodePacer::kLowAgeUs ) );
        CHECK( t, age_p.admit( 17200000, 1, 1, EncodePacer::kLowAgeUs ) );
        CHECK_EQ( t, age_p.backpressure_level(), 2 );
        // Out-of-order stale timestamp must not seed or advance hysteresis timers.
        CHECK( t, mp.admit( 10000000, 0, 2 ) );
        CHECK( t, !mp.admit( 1000000, EncodePacer::kBusyDepth, 2 ) );  // stale (< 10 s)
        CHECK( t, mp.admit( 10050000, EncodePacer::kBusyDepth, 2 ) );
        CHECK_EQ( t, mp.backpressure_level(), 0 );  // only 50 ms since 10 s, not 9 s

        // ts_us < 0 at critical depth pauses and sets level 3.
        CHECK( t, !mp.admit( -1, EncodePacer::kPauseDepth, 2 ) );
        CHECK( t, mp.backpressure_paused() );
        CHECK_EQ( t, mp.backpressure_level(), 3 );

        // New session epoch resets backpressure cleanly.
        CHECK( t, mp.admit( 1300000, 0, 3 ) );
        CHECK_EQ( t, mp.backpressure_level(), 0 );
        CHECK( t, !mp.backpressure_paused() );
    }
    // Feeds `count` publishes of source src every period_us, the last one at last_us.
    void feed( EncodePacer& p, int src, int64_t period_us, int64_t last_us, int count = 8 )
    {
        for ( int i = count - 1; i >= 0; --i )
            p.observe_source( src, last_us - period_us * i );
    }

    // admit() refuses 1 us before the tick of next_tick_us() and accepts at it.
    void check_tick_matches_admit( TestRun& t, EncodePacer& p, int64_t want_tick_us, int depth = 0, int64_t age_us = 0 )
    {
        CHECK_EQ( t, p.next_tick_us( 0, depth, age_us ), want_tick_us );  // now_us 0: before any estimate
        CHECK( t, !p.admit( want_tick_us - 1, depth, 1, age_us ) );
        CHECK( t, p.admit( want_tick_us, depth, 1, age_us ) );
    }

    void next_tick_mixed_rates( TestRun& t )
    {
        // No grid before the first admitted frame, none in single view.
        const EncodePacer fresh( 2, 0 );
        CHECK_EQ( t, fresh.next_tick_us( 0, 0, 0 ), -1 );
        EncodePacer one( 1, 25 );
        CHECK( t, one.admit( 1000000, 0, 1 ) );
        CHECK_EQ( t, one.next_tick_us( 0, 0, 0 ), -1 );

        // Follow-source: a 20 fps camera alone, then with 25, 30 and 60 fps peers (the cap is ~30 fps).
        // The 60 fps one stands for a pre-decoded dma-buf source, with some arrival jitter.
        EncodePacer p( 4, 0 );
        feed( p, 0, 50000, 1000000 );
        CHECK( t, p.admit( 1000000, 0, 1 ) );
        check_tick_matches_admit( t, p, 1050000 );
        feed( p, 1, 40000, 1050000 );
        check_tick_matches_admit( t, p, 1090000 );
        feed( p, 2, 33400, 1090000 );
        check_tick_matches_admit( t, p, 1123400 );
        constexpr std::array<int64_t, 8> jitter { 16000, 17200, 16600, 16700, 16100, 17300, 16650, 16700 };
        int64_t at_us = 1000000;
        for ( const int64_t dt : jitter )
        {
            at_us += dt;
            p.observe_source( 3, at_us );
        }
        check_tick_matches_admit( t, p, 1123400 + 33333 );

        // CFR: 1 / fps whatever the sources do.
        EncodePacer cfr( 2, 25 );
        feed( cfr, 0, 16667, 2000000 );
        CHECK( t, cfr.admit( 2000000, 0, 1 ) );
        check_tick_matches_admit( t, cfr, 2040000 );
        check_tick_matches_admit( t, cfr, 2080000 );
    }

    void next_tick_stale_source( TestRun& t )
    {
        // The 30 fps source falls silent: it is stale at the tick it would set, so the 5 fps one paces.
        EncodePacer p( 2, 0 );
        feed( p, 0, 33333, 1000000 );
        feed( p, 1, 200000, 1990000 );
        CHECK( t, p.admit( 1990000, 0, 1 ) );
        check_tick_matches_admit( t, p, 2190000 );
    }

    void next_tick_overdue_stale_source( TestRun& t )
    {
        // The 30 fps source is still fresh at the tick it sets (1933333) but stale by now_us (> 1 s silent):
        // an overdue tick moves to the 5 fps one, as admit( now_us ) does, instead of staying in the past.
        EncodePacer p( 2, 0 );
        feed( p, 0, 33333, 1000000 );
        feed( p, 1, 200000, 1900000 );
        CHECK( t, p.admit( 1900000, 0, 1 ) );
        CHECK_EQ( t, p.next_tick_us( 1900000, 0, 0 ), 1933333 );  // not due yet
        CHECK_EQ( t, p.next_tick_us( 2000000, 0, 0 ), 1933333 );  // overdue, 1 s of silence is not stale yet
        CHECK_EQ( t, p.next_tick_us( 2000001, 0, 0 ), 2100000 );
        CHECK_EQ( t, p.next_tick_us( 2050000, 0, 0 ), 2100000 );
        CHECK( t, !p.admit( 2050000, 0, 1 ) );
        CHECK( t, !p.admit( 2099999, 0, 1 ) );
        CHECK( t, p.admit( 2100000, 0, 1 ) );
    }

    void next_tick_backpressure( TestRun& t )
    {
        EncodePacer p( 2, 0 );
        feed( p, 0, 33333, 5000000 );
        CHECK( t, p.admit( 5000000, 0, 1 ) );
        CHECK_EQ( t, p.next_tick_us( 0, 0, 0 ), 5033333 );                         // level 0
        CHECK_EQ( t, p.next_tick_us( 0, EncodePacer::kHeavyDepth, 0 ), 5040000 );  // a heavy backlog: 25 fps
        CHECK_EQ( t, p.next_tick_us( 0, 0, EncodePacer::kHeavyAgeUs ), 5040000 );
        p.observe_flush( 5001000, 1 );
        CHECK_EQ( t, p.backpressure_level(), 1 );
        CHECK_EQ( t, p.next_tick_us( 0, 0, 0 ), 5050000 );
        p.observe_flush( 5002000, 1 );
        CHECK_EQ( t, p.next_tick_us( 0, 0, 0 ), 5080000 );  // level 2
        p.observe_flush( 5003000, 1 );
        CHECK_EQ( t, p.backpressure_level(), 3 );
        CHECK_EQ( t, p.next_tick_us( 0, 0, 0 ), 5150000 );
        // Paused by a critical backlog: no tick until admit() sees it drained.
        CHECK( t, !p.admit( 5004000, EncodePacer::kPauseDepth, 1 ) );
        CHECK( t, p.backpressure_paused() );
        CHECK_EQ( t, p.next_tick_us( 0, 0, 0 ), -1 );
        // A new session has no grid again.
        CHECK( t, !p.admit_idle( 6000000, EncodePacer::kBusyDepth, 2 ) );
        CHECK_EQ( t, p.next_tick_us( 0, 0, 0 ), -1 );
    }

    // Publishes source src once per interval of dts, starting at at_us (the first call also seeds the source).
    template <size_t N>
    int64_t publish_intervals( EncodePacer& p, int src, int64_t at_us, const std::array<int64_t, N>& dts )
    {
        for ( const int64_t dt : dts )
        {
            at_us += dt;
            p.observe_source( src, at_us );
        }
        return at_us;
    }

    // A 30 fps Wi-Fi source beside a steady 20 fps camera: 120..185 ms stalls, each followed by a catch-up burst
    // of 3..8 ms (under kMinSampleUs: ignored), and 35..48 ms jitter. Only 7 of the 21 accepted intervals of a
    // cycle are at the nominal period, so a median would be a late one.
    void wifi_stalls_keep_the_step( TestRun& t )
    {
        constexpr std::array<int64_t, 28> cycle {
            33333, 38000, 120000, 3000, 5000, 33333, 42000, 48000, 33333,
            35000, 185000, 4000, 8000, 33333, 40000, 150000, 6000, 33333,
            36000, 45000, 33333, 135000, 7000, 3000, 33333, 47000, 39000, 44000 };
        EncodePacer p( 2, 0 );
        p.observe_source( 1, 0 );
        int64_t s1_us = publish_intervals( p, 1, 0, cycle );  // 21 accepted intervals: the window is full
        int64_t s0_us = 0;
        p.observe_source( 0, s0_us );
        int wrong = 0;
        for ( int k = 0; k < 5 * static_cast<int>( cycle.size() ); ++k )
        {
            s1_us += cycle[static_cast<size_t>( k ) % cycle.size()];
            p.observe_source( 1, s1_us );
            while ( s0_us + 50000 <= s1_us )
            {
                s0_us += 50000;
                p.observe_source( 0, s0_us );
            }
            wrong += static_cast<int>( p.fastest_period_us( s1_us ) != 33333 );
        }
        CHECK_EQ( t, wrong, 0 );
        // s1 disappears while s0 goes on: after 1 s of silence the step is s0's.
        while ( s0_us <= s1_us + 1000000 )
        {
            s0_us += 50000;
            p.observe_source( 0, s0_us );
        }
        CHECK_EQ( t, p.fastest_period_us( s1_us + 1000000 ), 33333 );
        CHECK_EQ( t, p.fastest_period_us( s1_us + 1000001 ), 50000 );
    }

    // The step of one source whose window holds `fast` intervals of 15 ms among kCadenceWindow of nominal_us,
    // spread over the window.
    int64_t period_with_fast_outliers( int64_t nominal_us, int fast )
    {
        std::array<int64_t, EncodePacer::kCadenceWindow> dts {};
        dts.fill( nominal_us );
        for ( int k = 0; k < fast; ++k )
            dts[static_cast<size_t>( k ) * 3U] = 15000;
        EncodePacer p( 1, 0 );
        p.observe_source( 0, 0 );
        const int64_t last = publish_intervals( p, 0, 0, dts );
        return p.fastest_period_us( last );
    }

    void fast_outliers_keep_the_step( TestRun& t )
    {
        constexpr std::array<int64_t, 2> nominal { 50000, 66666 };  // 20 and 15 fps
        for ( const int64_t period : nominal )
            for ( int fast = 2; fast <= 5; ++fast )
                CHECK_EQ( t, period_with_fast_outliers( period, fast ), period );
        // 6 of 21 short intervals are the lower quartile: they set the step (15 ms, clamped).
        CHECK_EQ( t, period_with_fast_outliers( 50000, 6 ), 33333 );
    }

    // The step after exactly 3 intervals.
    int64_t period_of_three( const std::array<int64_t, 3>& dts )
    {
        EncodePacer p( 1, 0 );
        p.observe_source( 0, 0 );
        const int64_t last = publish_intervals( p, 0, 0, dts );
        return p.fastest_period_us( last );
    }

    // At start the second of 3 intervals is taken: one outlier on either side does not set the step.
    void startup_outliers( TestRun& t )
    {
        CHECK_EQ( t, period_of_three( { 15000, 50000, 50000 } ), 50000 );
        CHECK_EQ( t, period_of_three( { 33333, 33333, 180000 } ), 33333 );
    }

    // The window holds the last 21 accepted intervals: 15 late ones among them keep the nominal step, 16 do not.
    void late_intervals_limit( TestRun& t )
    {
        EncodePacer p( 1, 0 );
        p.observe_source( 0, 0 );
        std::array<int64_t, 6> nominal {};
        nominal.fill( 33333 );
        std::array<int64_t, 15> late {};
        late.fill( 45000 );
        int64_t at_us = publish_intervals( p, 0, 0, nominal );
        at_us = publish_intervals( p, 0, at_us, late );
        CHECK_EQ( t, p.fastest_period_us( at_us ), 33333 );
        at_us = publish_intervals( p, 0, at_us, std::array<int64_t, 1> { 45000 } );  // drops one nominal interval
        CHECK_EQ( t, p.fastest_period_us( at_us ), 45000 );
    }

    void last_step_vfr( TestRun& t )
    {
        EncodePacer p( 2, 0 );
        CHECK_EQ( t, p.last_step_us(), 0 );
        CHECK( t, !p.admit( 0, EncodePacer::kPauseDepth, 1 ) );  // rejected before any admitted frame
        CHECK_EQ( t, p.last_step_us(), 0 );
        CHECK( t, p.admit( 100000, 0, 2 ) );  // the first frame of a session is unpaced
        CHECK_EQ( t, p.last_step_us(), 0 );
        CHECK( t, !p.admit( 110000, 0, 2 ) );
        CHECK_EQ( t, p.last_step_us(), 0 );
        CHECK( t, p.admit( 133333, 0, 2 ) );
        CHECK_EQ( t, p.last_step_us(), 33333 );
        // A heavy backlog (within the 80 ms step-down hold): 40 ms.
        CHECK( t, p.admit( 173333, EncodePacer::kHeavyDepth, 2 ) );
        CHECK_EQ( t, p.backpressure_level(), 0 );
        CHECK_EQ( t, p.last_step_us(), 40000 );
        // A rejected frame, an idle one and a pause keep the step of the last admitted one.
        CHECK( t, !p.admit( 180000, 0, 2 ) );
        CHECK( t, p.admit_idle( 190000, 0, 2 ) );
        CHECK( t, !p.admit( 200000, EncodePacer::kPauseDepth, 2 ) );
        CHECK_EQ( t, p.last_step_us(), 40000 );
        // An unpaced frame (no timestamp) clears it.
        CHECK( t, p.admit( -1, 0, 2 ) );
        CHECK_EQ( t, p.last_step_us(), 0 );
        // Backpressure level 1: 50 ms.
        CHECK( t, p.admit( 1000000, 0, 3 ) );
        p.observe_flush( 1000000, 3 );
        CHECK_EQ( t, p.backpressure_level(), 1 );
        CHECK( t, p.admit( 1050000, 0, 3 ) );
        CHECK_EQ( t, p.last_step_us(), 50000 );
        // A new session drops it, also when its first call is not a live admit.
        CHECK( t, !p.admit_idle( 2000000, EncodePacer::kBusyDepth, 4 ) );
        CHECK_EQ( t, p.last_step_us(), 0 );
    }

    void last_step_cfr_and_single_view( TestRun& t )
    {
        EncodePacer cfr( 2, 25 );
        CHECK( t, cfr.admit( 100000, 0, 1 ) );
        CHECK( t, cfr.admit( 140000, 0, 1 ) );
        CHECK_EQ( t, cfr.last_step_us(), 40000 );
        // Single-view VFR is unpaced at backpressure level 0.
        EncodePacer one( 1, 0 );
        CHECK( t, one.admit( 100000, 0, 1 ) );
        CHECK( t, one.admit( 133333, 0, 1 ) );
        CHECK_EQ( t, one.last_step_us(), 0 );
    }
}  // namespace

void test_encode_pacer( TestRun& t )
{
    single_view( t );
    multi_cfr( t );
    multi_vfr( t );
    epochs( t );
    idle( t );
    fastest_source_and_grid( t );
    fastest_period_limits( t );
    heavy_age_step( t );
    backpressure_over_fastest( t );
    perf_buckets( t );
    backpressure_hysteresis( t );
    next_tick_mixed_rates( t );
    next_tick_stale_source( t );
    next_tick_overdue_stale_source( t );
    next_tick_backpressure( t );
    wifi_stalls_keep_the_step( t );
    fast_outliers_keep_the_step( t );
    startup_outliers( t );
    late_intervals_limit( t );
    last_step_vfr( t );
    last_step_cfr_and_single_view( t );
}
