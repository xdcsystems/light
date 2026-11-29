#include <array>
#include <climits>
#include <cmath>
#include <cstdint>

#include "check.hpp"
#include "suites.hpp"
#include "core/tracker.hpp"

namespace
{
    enum : int64_t { kFrameUs = 40000 };  // 25 fps

    // Person detection from its center and size (Detection is top-left + size).
    Detection person( float cx, float cy, float w, float h )
    {
        return Detection { cx - w * 0.5f, cy - h * 0.5f, w, h, 0, 0.9f };
    }

    DetList one( const Detection& d )
    {
        DetList l;
        l.push( d );
        return l;
    }

    // Feeds the same standing person for `frames` frames starting at `ts`;
    // returns the timestamp of the next frame.
    int64_t stand( Tracker& trk, TrajList& out, int frames, int64_t ts )
    {
        for ( int i = 0; i < frames; ++i, ts += kFrameUs )
            trk.update( one( person( 500, 400, 100, 200 ) ), ts, out );
        return ts;
    }

    // A trail that ages out while the track lives restarts (#37): a confirmed
    // person stands still past kTrailMaxAgeMs (the step gate pushes nothing, the
    // spawn point ages out: n_pts 0 while CONF), then walks -- the trail grows again.
    void check_trail_restart( TestRun& t )
    {
        CHECK( t, Tracker {}.trail_max_age_us() == 4000000 );  // the 4 s the frame counts below rely on
        Tracker trk;
        TrajList out;
        int64_t ts = stand( trk, out, 101, 0 );  // ts 0 .. 4.0 s: the spawn point is still in
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF && out.d[0].n_pts == 1 );
        ts = stand( trk, out, 1, ts );  // 4.04 s: the spawn point ages out
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF && out.d[0].n_pts == 0 );
        for ( int i = 1; i <= 20; ++i, ts += kFrameUs )
            trk.update( one( person( 500.0f + 10.0f * static_cast<float>( i ), 400, 100, 200 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
        CHECK( t, out.d[0].n_pts >= 2 );
    }

    // A tentative track expires straight to FREE (never enters TRACK_DEAD or hogs a slot).
    void check_walk_and_recent( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        int64_t ts = 0;
        for ( int i = 0; i < 100; ++i, ts += kFrameUs )
            trk.update( one( person( 200.0f + 4.0f * static_cast<float>( i ), 400, 100, 200 ) ), ts, out );
        const float cx = 200.0f + 4.0f * 99.0f;  // the last fed position
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
        CHECK_NEAR( t, out.d[0].cx, cx, 6.0f );
        CHECK_NEAR( t, out.d[0].cy, 400.0f, 1.0f );
        CHECK_NEAR( t, out.d[0].vx, 100.0f, 10.0f );
        CHECK_NEAR( t, out.d[0].vy, 0.0f, 5.0f );
        CHECK( t, out.d[0].n_pts > 10 );

        std::array<TrajPoint, 20> pts {};
        const int n = trk.recent_points( 1, 1, pts );
        CHECK( t, n == 20 );  // capped by the buffer size
        bool ordered = true;
        for ( int k = 1; k < n; ++k )
            ordered = ordered && pts[k].ts_us > pts[k - 1].ts_us && pts[k].x > pts[k - 1].x;
        CHECK( t, ordered );
        CHECK_NEAR( t, pts[n - 1].x, cx, 20.0f );  // the newest point is always included

        std::array<TrajPoint, 20> sparse {};
        const int ns = trk.recent_points( 1, 4, sparse );
        CHECK( t, ns == ( out.d[0].n_pts + 3 ) / 4 || ns == 20 );
        CHECK( t, sparse[ns - 1].ts_us == pts[n - 1].ts_us );  // stride keeps the newest

        std::array<TrajPoint, 2> tail {};
        CHECK( t, trk.recent_points( 1, 1, tail ) == 2 );  // truncated to N: the two newest, oldest first
        CHECK( t, tail[0].ts_us == pts[n - 2].ts_us && tail[1].ts_us == pts[n - 1].ts_us );

        CHECK( t, trk.recent_points( 99, 1, pts ) == 0 );  // unknown id
        CHECK( t, trk.recent_points( 1, 0, pts ) == 0 );   // bad stride
        CHECK( t, trk.recent_points( 1, -1, pts ) == 0 );
    }

    void check_ch10_dead_eviction( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        int64_t ts = 0;
        for ( int f = 0; f < 3; ++f, ts += kFrameUs )
        {
            DetList crowd;
            for ( int i = 0; i < 16; ++i )
                crowd.push( person( 100.0f + static_cast<float>( i ) * 100.0f, 300.0f, 60.0f, 120.0f ) );
            trk.update( crowd, ts, out );
        }
        // Drop track idx 2 (id==3) first so it becomes oldest TRACK_DEAD (ts_last_match_us = 2*kFrameUs).
        // 10 frames at 40 ms = 400 ms > kConfMaxAgeMs (360 ms).
        for ( int f = 0; f < 10; ++f, ts += kFrameUs )
        {
            DetList fifteen;
            for ( int i = 0; i < 16; ++i )
            {
                if ( i != 2 )
                    fifteen.push( person( 100.0f + static_cast<float>( i ) * 100.0f, 300.0f, 60.0f, 120.0f ) );
            }
            trk.update( fifteen, ts, out );
        }
        for ( int f = 0; f < 10; ++f, ts += kFrameUs )
            trk.update( DetList {}, ts, out );
        CHECK( t, out.n == 16 );

        // 17th spawn must evict oldest TRACK_DEAD (id==3), leaving 15 DEAD + 1 TENT (id==17).
        trk.update( one( person( 2200.0f, 600.0f, 60.0f, 120.0f ) ), ts, out );
        bool saw_new = false;
        bool saw_id3 = false;
        for ( int k = 0; k < out.n; ++k )
        {
            saw_new = saw_new || ( out.d[k].id == 17 && out.d[k].state == TRACK_TENT );
            saw_id3 = saw_id3 || ( out.d[k].id == 3 );
        }
        CHECK( t, out.n == 16 && saw_new && !saw_id3 );

        const uint32_t prev_gen = out.d[0].gen;
        trk.reset();
        trk.update( one( person( 500.0f, 400.0f, 80.0f, 160.0f ) ), ts + kFrameUs, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].gen > prev_gen );
    }

    void check_ch11_clipped_ramp( TestRun& t )
    {
        // Sweep cy across [394..406] with bh=100 (delta in [+12..-12]); smooth ramp keeps steps small.
        float prev_cy = 0.0f;
        float max_step = 0.0f;
        for ( int step = 0; step <= 12; ++step )
        {
            Tracker trk;
            TrajList out;
            const int64_t ts = stand( trk, out, 5, 0 );
            const float det_cy = 394.0f + static_cast<float>( step );
            trk.update( one( person( 500.0f, det_cy, 100.0f, 100.0f ) ), ts, out );
            CHECK( t, out.n == 1 );
            if ( step > 0 )
                max_step = std::fmax( max_step, std::fabs( out.d[0].cy - prev_cy ) );
            prev_cy = out.d[0].cy;
        }
        CHECK( t, max_step < 15.0f );
    }

    void check_tent_expiry( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        trk.update( one( person( 500, 400, 100, 200 ) ), 0, out );
        trk.update( DetList {}, 1000000, out );
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_TENT );
        trk.update( DetList {}, 1040000, out );
        CHECK( t, out.n == 0 );

        // 16 transient 1-frame false positives must not starve a 17th person after 1.04 s.
        DetList crowd;
        for ( int i = 0; i < 16; ++i )
            crowd.push( person( 100.0f + static_cast<float>( i ) * 100.0f, 300.0f, 60.0f, 120.0f ) );
        trk.update( crowd, 2000000, out );
        CHECK( t, out.n == 16 );
        trk.update( DetList {}, 3040000, out );
        CHECK( t, out.n == 0 );
        trk.update( one( person( 600, 400, 100, 200 ) ), 3080000, out );
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_TENT );
    }

    // P2-9: Round-2 clipped box bottom-anchoring without size mutation + gentle downward hp decay.
    void check_p2_9( TestRun& t )
    {
        {
            Tracker trk;
            TrajList out;
            const int64_t ts = stand( trk, out, 5, 0 );  // cx=500, cy=400, w=100, h=200 (feet at y=500)
            // Squeezed upper-clipped box: h=80 -> rh=0.40 (< kSizeMin 0.50 -> round 2 only),
            // feet stay at y=500 -> cy_det = 460. Expect cy near 400 and bh/bw frozen.
            trk.update( one( person( 500, 460, 100, 80 ) ), ts, out );
            CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
            CHECK_NEAR( t, out.d[0].bh, 200.0f, 1e-2f );
            CHECK_NEAR( t, out.d[0].bw, 100.0f, 1e-2f );
            CHECK_NEAR( t, out.d[0].cy, 400.0f, 5.0f );
        }
        // Bottom-clipped box (legs occluded by a desk): top stays at y=300, h=80 -> cy_det=340.
        // Expect top-anchored cy near 400 instead of jumping up toward 280.
        {
            Tracker trk;
            TrajList out;
            const int64_t ts = stand( trk, out, 5, 0 );  // cx=500, cy=400, w=100, h=200 (top at y=300)
            trk.update( one( person( 500, 340, 100, 80 ) ), ts, out );
            CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
            CHECK_NEAR( t, out.d[0].bh, 200.0f, 1e-2f );
            CHECK_NEAR( t, out.d[0].cy, 400.0f, 5.0f );
        }
        {
            Tracker trk;
            TrajList out;
            int64_t ts = 0;
            for ( int i = 0; i < 3; ++i, ts += kFrameUs )
                trk.update( one( person( 500, 300, 120, 400 ) ), ts, out );
            for ( int i = 0; i < 5; ++i, ts += kFrameUs )
                trk.update( one( person( 500, 400, 120, 200 ) ), ts, out );
            CHECK( t, out.n == 1 && out.d[0].bh > 350.0f );
            for ( int i = 0; i < 25; ++i, ts += kFrameUs )
                trk.update( one( person( 500, 400, 120, 200 ) ), ts, out );
            CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].bh < 250.0f );
        }
    }

    void check_spawn_gates( TestRun& t )
    {
        // Nested sub-box suppression (kSpawnContainGate = 65%): a small head/torso
        // box (50x65) inside a full seated person (170x340) has IoU ~ 0.056 (< 0.15),
        // but IoA_min = 1.0, so it must not spawn a ghost person track either on the
        // same frame or against a live track.
        {
            Tracker trk;
            TrajList out;
            DetList dets;
            dets.push( person( 392.0f, 720.0f, 170.0f, 340.0f ) );
            dets.push( person( 368.0f, 605.0f, 50.0f, 65.0f ) );
            trk.update( dets, 0, out );
            CHECK( t, out.n == 1 );
            trk.update( one( person( 368.0f, 605.0f, 50.0f, 65.0f ) ), kFrameUs, out );
            CHECK( t, out.n == 1 && out.d[0].id == 1 );
        }
        // Spawn confidence gate (kInitConfPct = 35): a sub-0.35 detection cannot
        // spawn a new track, but can still update an existing track.
        {
            Tracker trk;
            TrajList out;
            Detection weak = person( 500, 400, 100, 200 );
            weak.conf = 0.28f;
            trk.update( one( weak ), 0, out );
            CHECK( t, out.n == 0 );
            Detection ok = person( 500, 400, 100, 200 );
            ok.conf = 0.36f;
            trk.update( one( ok ), kFrameUs, out );
            CHECK( t, out.n == 1 && out.d[0].id == 1 );
            trk.update( one( weak ), 2 * kFrameUs, out );
            CHECK( t, out.n == 1 && out.d[0].id == 1 );
        }
    }

    // Only track 1 is alive in `life`, and no detection has moved or resized it.
    bool only_untouched( const TrajList& out, TrackLife life )
    {
        return out.n == 1 && out.d[0].id == 1 && out.d[0].state == life && out.d[0].cx == 500.0f && out.d[0].bw == 100.0f;
    }

    // Spawn dedupe (kSpawnDedupeGate = Associator::kIoUGate / 2 = 15) against a coasting CONF track: a still
    // 100x200 person misses 1..4 frames (gap <= 160 ms, under kConfMaxAgeMs).
    void check_coasting_conf_dedupe( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        const int64_t ts = stand( trk, out, 5, 0 );  // last match at 160 ms
        trk.update( DetList {}, ts, out );
        CHECK( t, only_untouched( out, TRACK_CONF ) );
        // 320x200: 320 % of the track width fails both size gates (200 %, 300 %), and the area is over 1.15x
        // the track's, so no containment dedupe: the IoU 20000 / 64000 = 0.3125 alone suppresses it.
        trk.update( one( person( 500, 400, 320, 200 ) ), ts + kFrameUs, out );
        CHECK( t, only_untouched( out, TRACK_CONF ) );
        // Squeezed 30x200: 30 % of the width, under kSizeMin (40 %). IoU 0.30; it is nested too (IoA 1.0).
        trk.update( one( person( 500, 400, 30, 200 ) ), ts + 2 * kFrameUs, out );
        CHECK( t, only_untouched( out, TRACK_CONF ) );
        // 75 px aside: IoU 25 / 175 = 0.143 is under the round-2 and dedupe gates, IoA 0.25: a second person.
        trk.update( one( person( 575, 400, 100, 200 ) ), ts + 3 * kFrameUs, out );
        CHECK( t, out.n == 2 );
        CHECK( t, out.d[0].id == 1 && out.d[0].state == TRACK_CONF && out.d[0].cx == 500.0f );
        CHECK( t, out.d[1].id == 2 && out.d[1].state == TRACK_TENT );
    }

    // A 100x200 track seen once, one missed frame, then the same box `dx` px aside.
    TrajList beside_coasting_tent( float dx )
    {
        Tracker trk;
        TrajList out;
        trk.update( one( person( 500, 400, 100, 200 ) ), 0, out );
        trk.update( DetList {}, kFrameUs, out );
        trk.update( one( person( 500.0f + dx, 400, 100, 200 ) ), 2 * kFrameUs, out );
        return out;
    }

    // Round 2 never pairs a TENT track: a size-consistent box with 0.15 <= IoU < 0.30 misses round 1 and
    // meets only the spawn dedupe.
    void check_coasting_tent_dedupe( TestRun& t )
    {
        CHECK( t, only_untouched( beside_coasting_tent( 60.0f ), TRACK_TENT ) );  // IoU 40 / 160 = 0.25
        CHECK( t, only_untouched( beside_coasting_tent( 73.0f ), TRACK_TENT ) );  // IoU 27 / 173 = 0.156
        const TrajList apart = beside_coasting_tent( 75.0f );                     // IoU 25 / 175 = 0.143
        CHECK( t, apart.n == 2 );
        CHECK( t, apart.d[0].id == 1 && apart.d[0].state == TRACK_TENT && apart.d[0].cx == 500.0f );
        CHECK( t, apart.d[1].id == 2 && apart.d[1].state == TRACK_TENT );
    }

    // A DEAD ghost does not own its spot: a person at the very same place spawns at once.
    void check_dead_ghost_respawn( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        stand( trk, out, 5, 0 );                // last match at 160 ms
        trk.update( DetList {}, 600000, out );  // a 440 ms gap, over kConfMaxAgeMs
        // The spawn point of the trail is younger than 4 s: the ghost stays in out.
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_DEAD && out.d[0].n_pts > 0 );
        trk.update( one( person( 500, 400, 100, 200 ) ), 640000, out );
        CHECK( t, out.n == 2 );
        CHECK( t, out.d[0].id == 1 && out.d[0].state == TRACK_DEAD );
        CHECK( t, out.d[1].id == 2 && out.d[1].state == TRACK_TENT );
    }

    // M-14: a non-finite or empty person det neither spawns nor updates a
    // track; the live track keeps a finite state.
    void check_unusable_dets( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        const float nan = std::nanf( "" );
        Detection bad_nan = person( 500, 400, 100, 200 );
        bad_nan.x = nan;
        Detection bad_w = person( 500, 400, 100, 200 );
        bad_w.w = 0.0f;
        Detection bad_inf = person( 500, 400, 100, 200 );
        bad_inf.h = INFINITY;
        trk.update( one( bad_nan ), 0, out );
        trk.update( one( bad_w ), kFrameUs, out );
        trk.update( one( bad_inf ), 2 * kFrameUs, out );
        CHECK( t, out.n == 0 );
        const int64_t ts = stand( trk, out, 3, 3 * kFrameUs );
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF );
        trk.update( one( bad_nan ), ts, out );
        CHECK( t, out.n == 1 && std::isfinite( out.d[0].cx ) && std::isfinite( out.d[0].cy ) && std::isfinite( out.d[0].bw ) );
        CHECK_NEAR( t, out.d[0].cx, 500.0f, 1.0f );
    }

    // Confirmed track death is wall-clock time-based (> kConfMaxAgeMs = 360 ms),
    // independent of missed-frame count.
    void check_conf_death_timeout( TestRun& t )
    {
        {
            Tracker trk;
            TrajList out;
            int64_t ts = stand( trk, out, 5, 0 );  // last match at 160 ms
            CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF );
            for ( int miss = 1; miss <= 9; ++miss, ts += kFrameUs )  // up to 360 ms gap
            {
                trk.update( DetList {}, ts, out );
                CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF );
            }
            trk.update( DetList {}, ts, out );  // 400 ms > 360 ms
            CHECK( t, out.n == 1 && out.d[0].state == TRACK_DEAD && out.d[0].id == 1 );
            trk.update( DetList {}, ts + 5000000, out );
            CHECK( t, out.n == 0 );
        }
        {
            // High FPS (100 fps): 10 misses (100 ms) keeps track CONF; 361 ms kills it.
            Tracker trk;
            TrajList out;
            int64_t ts = 0;
            for ( int i = 0; i < 4; ++i, ts += 10000 )
                trk.update( one( person( 500, 400, 100, 200 ) ), ts, out );
            const int64_t last_match_us = ts - 10000;
            for ( int miss = 1; miss <= 10; ++miss, ts += 10000 )
            {
                trk.update( DetList {}, ts, out );
                CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF );
            }
            trk.update( DetList {}, last_match_us + 361000, out );
            CHECK( t, out.n == 1 && out.d[0].state == TRACK_DEAD && out.d[0].id == 1 );
        }
    }

    // Round-2 match allows gentle upward growth of bw/bh so partial-born tracks graduate back to round 1.
    void check_round2_box_growth( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        int64_t ts = 0;
        for ( int i = 0; i < 3; ++i, ts += kFrameUs )
            trk.update( one( person( 500, 400, 60, 120 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_CONF );
        CHECK_NEAR( t, out.d[0].bw, 60.0f, 1e-2f );
        CHECK_NEAR( t, out.d[0].bh, 120.0f, 1e-2f );

        // 135x270 is 2.25x of 60x120 (> 200% round-1 max, <= 300% round-2 max), IoU = 0.1975 (>= 0.15).
        trk.update( one( person( 500, 400, 135, 270 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
        CHECK_NEAR( t, out.d[0].bw, 67.5f, 1e-2f );
        CHECK_NEAR( t, out.d[0].bh, 135.0f, 1e-2f );

        for ( int i = 1; i < 20; ++i, ts += kFrameUs )
            trk.update( one( person( 500, 400, 135, 270 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
        CHECK( t, out.d[0].bw > 120.0f && out.d[0].bh > 240.0f );
    }

    // KalmanAxis::update() maintains covariance symmetry (P01 == P10) and non-negative diagonal (P00, P11 >= 0).
    void check_kalman_covariance( TestRun& t )
    {
        KalmanAxis kf;
        kf.reset( 100.0f, 1e6f, 1e6f );
        bool ok = true;
        for ( int i = 0; i < 50; ++i )
        {
            kf.predict( 0.001f, 2000.0f );
            const float z = 100.0f + ( ( i % 2 ) == 0 ? 50.0f : -50.0f );
            kf.update( z, 1e-4f, 500.0f );
            const auto& p = kf.p();
            ok = ok && std::isfinite( p[0] ) && std::isfinite( p[1] ) && std::isfinite( p[2] ) && std::isfinite( p[3] );
            ok = ok && ( p[1] == p[2] ) && ( p[0] >= 0.0f ) && ( p[3] >= 0.0f );
        }
        CHECK( t, ok );
    }
    // The |v| clamp follows the frame diagonal: 500 px/s at 1280x960.
    void check_v_clamp_scale( TestRun& t )
    {
        CHECK( t, tracker_v_clamp_pxs( 1280, 960 ) == 500.0f );
        CHECK( t, tracker_v_clamp_pxs( 960, 1280 ) == 500.0f );
        CHECK( t, tracker_v_clamp_pxs( 640, 480 ) == 250.0f );
        CHECK( t, tracker_v_clamp_pxs( 2560, 1920 ) == 1000.0f );
        CHECK( t, tracker_v_clamp_pxs( 3840, 2160 ) > 1300.0f );
        CHECK( t, tracker_v_clamp_pxs( 0, 0 ) == 500.0f );
        CHECK( t, tracker_v_clamp_pxs( -1, 960 ) == 500.0f );
        CHECK( t, tracker_v_clamp_pxs( 1280, 0 ) == 500.0f );
        CHECK( t, tracker_v_clamp_pxs( 16, 16 ) == 100.0f );
        CHECK( t, tracker_v_clamp_pxs( 100000, 100000 ) == 4000.0f );
        CHECK( t, tracker_v_clamp_pxs( INT_MAX, INT_MAX ) == 4000.0f );
    }

    // vx after a 600x1000 person stands 3 frames and jumps 300 px in one frame
    // (IoU 1/3: still a round-1 match; the unclamped velocity is about 1180 px/s).
    // The frame size only sets the clamp: the boxes need not fit inside it.
    float jump_vx( int frame_w, int frame_h )
    {
        Tracker trk;
        TrajList out;
        int64_t ts = 0;
        for ( int i = 0; i < 3; ++i, ts += kFrameUs )
            trk.update( one( person( 1000, 800, 600, 1000 ) ), ts, out, frame_w, frame_h );
        trk.update( one( person( 1300, 800, 600, 1000 ) ), ts, out, frame_w, frame_h );
        return ( out.n == 1 && out.d[0].id == 1 ) ? out.d[0].vx : -1.0f;
    }

    void check_v_clamp_update( TestRun& t )
    {
        const float vx_small = jump_vx( 640, 480 );
        const float vx_ref = jump_vx( 1280, 960 );
        const float vx_big = jump_vx( 2560, 1920 );
        CHECK( t, vx_small == 250.0f );
        CHECK( t, vx_ref == 500.0f );
        CHECK( t, vx_big == 1000.0f );
        CHECK( t, vx_small < vx_big );
        CHECK( t, jump_vx( 0, 0 ) == vx_ref );

        // The clamp belongs to the call: dimensions are not remembered by the next one.
        Tracker trk;
        TrajList out;
        int64_t ts = 0;
        for ( int i = 0; i < 3; ++i, ts += kFrameUs )
            trk.update( one( person( 1000, 800, 600, 1000 ) ), ts, out, 2560, 1920 );
        trk.update( one( person( 1300, 800, 600, 1000 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].vx == 500.0f );
    }

    // After a 2560x1920 session and reset(), default updates clamp at 500 px/s again. update() sets the
    // clamp on every call, so this pins the behaviour, not the assignment inside reset().
    void check_v_clamp_reset( TestRun& t )
    {
        Tracker trk;
        TrajList out;
        trk.update( one( person( 1000, 800, 600, 1000 ) ), 0, out, 2560, 1920 );
        trk.reset();
        int64_t ts = 0;
        for ( int i = 0; i < 3; ++i, ts += kFrameUs )
            trk.update( one( person( 1000, 800, 600, 1000 ) ), ts, out );
        trk.update( one( person( 1300, 800, 600, 1000 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].vx == 500.0f );
    }
}  // namespace

void test_tracker( TestRun& t )
{
    check_unusable_dets( t );
    // Lifecycle: tentative on the first sighting, confirmed on the 3rd match.
    {
        Tracker trk;
        TrajList out;
        trk.update( one( person( 500, 400, 100, 200 ) ), 0, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_TENT );
        CHECK_NEAR( t, out.d[0].cx, 500.0f, 1e-3f );
        CHECK_NEAR( t, out.d[0].cy, 400.0f, 1e-3f );
        CHECK( t, out.d[0].n_pts == 1 );  // spawn seeds the trail
        trk.update( one( person( 500, 400, 100, 200 ) ), kFrameUs, out );
        CHECK( t, out.n == 1 && out.d[0].state == TRACK_TENT );
        trk.update( one( person( 500, 400, 100, 200 ) ), 2 * kFrameUs, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
        CHECK_NEAR( t, out.d[0].bw, 100.0f, 1e-2f );
        CHECK_NEAR( t, out.d[0].bh, 200.0f, 1e-2f );
    }
    // Preallocated buffer contract: out is cleared at entry.
    {
        Tracker trk;
        TrajList out;
        out.push( TrackState {} );
        out.push( TrackState {} );
        trk.update( DetList {}, 0, out );
        CHECK( t, out.n == 0 );
    }
    // Only persons (class 0) are tracked.
    {
        Tracker trk;
        TrajList out;
        Detection chair = person( 500, 400, 100, 200 );
        chair.cls = 56;
        trk.update( one( chair ), 0, out );
        CHECK( t, out.n == 0 );
    }
    check_conf_death_timeout( t );
    // A brief dropout does not change the identity.
    {
        Tracker trk;
        TrajList out;
        const int64_t ts = stand( trk, out, 5, 0 );
        trk.update( DetList {}, ts, out );
        trk.update( DetList {}, ts + kFrameUs, out );
        stand( trk, out, 1, ts + 2 * kFrameUs );
        CHECK( t, out.n == 1 && out.d[0].id == 1 && out.d[0].state == TRACK_CONF );
    }
    check_tent_expiry( t );
    check_walk_and_recent( t );
    // Two persons far apart keep two distinct stable ids.
    {
        Tracker trk;
        TrajList out;
        for ( int i = 0; i < 10; ++i )
        {
            DetList dets;
            dets.push( person( 300, 400, 100, 200 ) );
            dets.push( person( 900, 400, 100, 200 ) );
            trk.update( dets, i * kFrameUs, out );
        }
        CHECK( t, out.n == 2 );
        CHECK( t, out.d[0].id == 1 && out.d[1].id == 2 );
        CHECK( t, out.d[0].state == TRACK_CONF && out.d[1].state == TRACK_CONF );
        CHECK_NEAR( t, out.d[0].cx, 300.0f, 1.0f );
        CHECK_NEAR( t, out.d[1].cx, 900.0f, 1.0f );
    }
    // Spawn dedupe: an unmatched detection overlapping a live track spawns nothing.
    {
        Tracker trk;
        TrajList out;
        DetList dets;
        dets.push( person( 500, 400, 100, 200 ) );
        dets.push( person( 505, 400, 100, 200 ) );
        trk.update( dets, 0, out );
        CHECK( t, out.n == 1 );
    }
    // Size-consistency gate: a box squeezed below 40% of the track size does not
    // match; it overlaps the track, so it is deduped instead of spawning.
    {
        Tracker trk;
        TrajList out;
        const int64_t ts = stand( trk, out, 5, 0 );
        trk.update( one( person( 500, 400, 30, 200 ) ), ts, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 );
        CHECK_NEAR( t, out.d[0].bw, 100.0f, 1e-2f );  // the squeezed box never reached the filter
    }
    check_spawn_gates( t );
    check_coasting_conf_dedupe( t );
    check_coasting_tent_dedupe( t );
    check_dead_ghost_respawn( t );
    // Capacity: 16 track slots; the 17th person is dropped.
    {
        Tracker trk;
        TrajList out;
        DetList dets;
        for ( int i = 0; i < 17; ++i )
            dets.push( person( 100.0f + 300.0f * static_cast<float>( i ), 400, 100, 200 ) );
        trk.update( dets, 0, out );
        CHECK( t, out.n == 16 );
        CHECK( t, out.d[15].id == 16 );
    }
    // reset() restarts the id sequence.
    {
        Tracker trk;
        TrajList out;
        stand( trk, out, 3, 0 );
        trk.reset();
        trk.update( DetList {}, 0, out );
        CHECK( t, out.n == 0 );
        trk.update( one( person( 500, 400, 100, 200 ) ), kFrameUs, out );
        CHECK( t, out.n == 1 && out.d[0].id == 1 );
    }
    check_p2_9( t );
    check_round2_box_growth( t );
    check_kalman_covariance( t );
    check_trail_restart( t );
    check_ch10_dead_eviction( t );
    check_ch11_clipped_ramp( t );
    check_v_clamp_scale( t );
    check_v_clamp_update( t );
    check_v_clamp_reset( t );
}
