#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

#include "check.hpp"
#include "core/global_track.hpp"
#include "core/reid_embedding.hpp"
#include "suites.hpp"

namespace
{
    ReidResult make_res( int src, int lid, uint32_t gen, int64_t ts, float a, float b, float c = 0.0f ) noexcept
    {
        ReidResult r {};
        r.src_idx = src;
        r.local_id = lid;
        r.gen = gen;
        r.ts_us = ts;
        r.dim = 4;
        r.ok = true;
        r.feat[0] = a;
        r.feat[1] = b;
        r.feat[2] = c;
        r.feat[3] = 0.0f;
        l2_normalize( r.feat.data(), 4 );
        return r;
    }

    // Applies kNewConfirmHits copies of `r` so an unmatched track allocates a new global id.
    bool apply_new( GlobalTrackTable& tab, const ReidResult& r, ReidDecision* out = nullptr ) noexcept
    {
        bool matched = false;
        for ( int i = 0; i < reid_cfg::kNewConfirmHits; ++i )
            matched = tab.apply_result( r, out );
        return matched;
    }

    void check_ch9_reid_gating( TestRun& t )
    {
        // Clipped / occluded tracks never reach the Re-ID queue: select_crops() refuses them up
        // front. Refused tracks come first, the clean one last, so the crop cap cannot hide a
        // refusal; the clean one is the positive control (same size, unbound, retry interval due).
        GlobalTrackTable tab( 0.62f );
        {
            TrajList gate {};
            // All pass the quality gate, so each refusal below is its own filter's.
            // Touches the left band edge.
            gate.push( TrackState { 11, TRACK_CONF, 40.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 11, 180.0f } );
            // Squeezed below its height prior (170 < 0.85 * 210).
            gate.push( TrackState { 12, TRACK_CONF, 500.0f, 360.0f, 0.0f, 0.0f, 80.0f, 170.0f, 3, 0, 12, 210.0f } );
            // An overlapping pair (IoU 0.6 >= 0.30): both refused.
            gate.push( TrackState { 13, TRACK_CONF, 800.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 13, 180.0f } );
            gate.push( TrackState { 14, TRACK_CONF, 820.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 14, 180.0f } );
            // Clean.
            gate.push( TrackState { 15, TRACK_CONF, 300.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 15, 180.0f } );
            tab.sync_cam( 2, gate, 100000 );
            ReidCropReq reqs[2] {};
            CHECK( t, tab.select_crops( 2, gate, { 0, 640, 80, 480 }, 1280, 720, 128, 256, reqs, 2 ) == 1 );
            CHECK( t, reqs[0].local_id == 15 && reqs[0].gen == 15 );
            TrajList none {};
            tab.sync_cam( 2, none, 110000 );
            CHECK( t, tab.active_global_count() == 0 );
        }

        // Populate gallery with 3 clean tracks: G1=[1,0,0], G2=[0,1,0], G3=[0,0,1].
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 200.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        cam0.push( TrackState { 2, TRACK_CONF, 600.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 0, cam0, 120000 );
        apply_new( tab, make_res( 0, 1, 1, 130000, 1.0f, 0.0f, 0.0f ) );
        apply_new( tab, make_res( 0, 2, 2, 130000, 0.0f, 1.0f, 0.0f ) );
        TrajList empty0 {};
        tab.sync_cam( 0, empty0, 140000 );
        TrajList cam1 {};
        cam1.push( TrackState { 3, TRACK_CONF, 400.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 3, 180.0f } );
        tab.sync_cam( 1, cam1, 150000 );
        apply_new( tab, make_res( 1, 3, 3, 150000, 0.0f, 0.0f, 1.0f ) );
        TrajList empty1 {};
        tab.sync_cam( 1, empty1, 160000 );

        // Bind cam1 track 4 to G1.
        TrajList cam1b {};
        cam1b.push( TrackState { 4, TRACK_CONF, 400.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 4, 180.0f } );
        tab.sync_cam( 1, cam1b, 200000 );
        tab.apply_result( make_res( 1, 4, 4, 200000, 1.0f, 0.0f, 0.0f ) );
        tab.sync_cam( 1, cam1b, 210000 );
        CHECK( t, cam1b.d[0].global_id == 1 );

        // Ambiguous bound switch (G2 vs G3 within kReidMargin=0.06) is blocked even after 2 hits.
        tab.apply_result( make_res( 1, 4, 4, 250000, 0.0f, 0.72f, 0.69f ) );
        tab.apply_result( make_res( 1, 4, 4, 260000, 0.0f, 0.72f, 0.69f ) );
        tab.sync_cam( 1, cam1b, 270000 );
        CHECK( t, cam1b.d[0].global_id == 1 );
    }

    // Low §3: the 64-slot gallery saturates without overflow -- the 65th
    // identity evicts the oldest inactive one (count stays 64); the evicted
    // appearance comes back as a new id, a kept one re-identifies.
    void check_saturation( TestRun& t )
    {
        constexpr int dim = 128;
        const auto one_hot = []( int lid, int64_t ts, int axis ) {
            ReidResult r {};
            r.src_idx = 0;
            r.local_id = lid;
            r.gen = static_cast<uint32_t>( lid );
            r.ts_us = ts;
            r.dim = dim;
            r.ok = true;
            r.feat[static_cast<size_t>( axis )] = 1.0f;
            return r;
        };
        const auto person = []( int lid ) {
            return TrackState { lid, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, static_cast<uint32_t>( lid ), 180.0f };
        };
        GlobalTrackTable tab( 0.62f );
        const TrajList empty {};
        // One identity at a time: bind, then leave (inactive, kept for the 45 s TTL).
        const auto show = [&]( int lid, int axis, int64_t ts, bool expect_new = false, ReidDecision* out = nullptr ) {
            TrajList cam {};
            cam.push( person( lid ) );
            tab.sync_cam( 0, cam, ts );
            const ReidResult r = one_hot( lid, ts, axis );
            if ( expect_new )
                apply_new( tab, r, out );
            else
                tab.apply_result( r, out );
            tab.sync_cam( 0, cam, ts + 1000 );
            const int gid = cam.d[0].global_id;
            TrajList gone = empty;
            tab.sync_cam( 0, gone, ts + 2000 );
            return gid;
        };
        int64_t ts = 1000000;
        bool ids_ok = true;
        for ( int i = 0; i < reid_cfg::kMaxGlobalTracks; ++i, ts += 100000 )
            ids_ok = ids_ok && show( i + 1, i, ts, true ) == i + 1;
        CHECK( t, ids_ok );
        CHECK( t, tab.active_global_count() == reid_cfg::kMaxGlobalTracks );

        ReidDecision evict {};
        CHECK( t, show( 100, 80, ts, true, &evict ) == reid_cfg::kMaxGlobalTracks + 1 );  // the 65th evicts the oldest (id 1)
        // All sims are 0, so the search ranks slot 0 best and the eviction reuses it: best_gid keeps the old id.
        CHECK( t, evict.decision == ReidDecisionKind::UnboundNew && evict.global_id == reid_cfg::kMaxGlobalTracks + 1 );
        CHECK( t, evict.best_gid == 1 );
        CHECK_NEAR( t, evict.best_sim, 0.0f, 1e-6f );
        CHECK( t, tab.active_global_count() == reid_cfg::kMaxGlobalTracks );
        ts += 100000;
        CHECK( t, show( 101, 5, ts ) == 6 );                                        // axis 5 is still in the gallery
        ts += 100000;
        CHECK( t, show( 102, 0, ts, true ) == reid_cfg::kMaxGlobalTracks + 2 );     // axis 0 was evicted: a new id
        CHECK( t, tab.active_global_count() == reid_cfg::kMaxGlobalTracks );
    }

    void check_m2_disconnect_cleanup( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        apply_new( tab, make_res( 0, 1, 1, 100000, 1.0f, 0.0f ) );
        CHECK( t, tab.active_global_count() == 1 );

        // Provisional single-cam slot (1 sample): stays alive at 7 s, expires past 8 s.
        TrajList empty {};
        tab.sync_cam( 0, empty, 200000 );
        tab.sync_cam( 0, empty, 100000 + 7LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 1 );
        tab.sync_cam( 0, empty, 100000 + 9LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 0 );
    }

    // 5. last_seen_us does not move backwards when a second camera has an older timestamp.
    void check_last_seen_monotonic( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 0, cam0, 1000000 );
        apply_new( tab, make_res( 0, 1, 1, 1000000, 1.0f, 0.0f ) );
        tab.sync_cam( 0, cam0, 50000000 );

        TrajList cam1 {};
        cam1.push( TrackState { 2, TRACK_CONF, 400.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 1, cam1, 10000000 );
        tab.apply_result( make_res( 1, 2, 2, 10000000, 1.0f, 0.0f ) );
        tab.sync_cam( 1, cam1, 10000000 );
        CHECK( t, cam1.d[0].global_id == 1 );

        const TrajList empty {};
        TrajList e1 = empty;
        tab.sync_cam( 1, e1, 11000000 );
        TrajList e0 = empty;
        tab.sync_cam( 0, e0, 50500000 );
        // 56 s is > 45 s past cam1's 10 s, but only 6 s past cam0's 50 s -> must NOT evict.
        e0 = empty;
        tab.sync_cam( 0, e0, 56000000 );
        CHECK( t, tab.active_global_count() == 1 );
        // 75 s is 25 s past 50 s (> 20 s single-cam TTL, < 45 s multi-cam TTL) -> still alive.
        e0 = empty;
        tab.sync_cam( 0, e0, 75000000 );
        CHECK( t, tab.active_global_count() == 1 );
        // 96 s is > 45 s past 50 s -> now evicted.
        e0 = empty;
        tab.sync_cam( 0, e0, 96000000 );
        CHECK( t, tab.active_global_count() == 0 );
    }

    // 6. select_crops() picks highest (need_init, frames_since_reid) even at tail of trajs.
    void check_select_crops_priority( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 200.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        cam0.push( TrackState { 2, TRACK_CONF, 448.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        cam0.push( TrackState { 3, TRACK_CONF, 700.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 3, 180.0f } );
        cam0.push( TrackState { 4, TRACK_CONF, 948.0f, 360.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 4, 180.0f } );

        int64_t ts = 100000;
        tab.sync_cam( 0, cam0, ts );
        apply_new( tab, make_res( 0, 1, 1, ts, 1.0f, 0.0f, 0.0f ) );
        apply_new( tab, make_res( 0, 2, 2, ts, 0.0f, 1.0f, 0.0f ) );
        apply_new( tab, make_res( 0, 3, 3, ts, 0.0f, 0.0f, 1.0f ) );
        tab.refresh_global_ids( 0, cam0 );

        tab.mark_dispatched( 0, 1, 1 );
        for ( int f = 0; f < 16; ++f )
        {
            ts += 33000;
            tab.sync_cam( 0, cam0, ts );
        }
        tab.mark_dispatched( 0, 2, 2 );
        for ( int f = 0; f < 15; ++f )
        {
            ts += 33000;
            tab.sync_cam( 0, cam0, ts );
        }

        // Tail track 4 is unbound (need_init=true); tail track 3 has highest age (46 > 31 > 15).
        ReidCropReq reqs[2] {};
        CHECK( t, tab.select_crops( 0, cam0, { 0, 640, 80, 480 }, 1280, 720, 128, 256, reqs, 2 ) == 2 );
        CHECK( t, reqs[0].local_id == 4 && reqs[1].local_id == 3 );

        // Once track 4 binds and resets, highest frames_since_reid (3=46, 1=31) wins over head track 2 (15).
        ReidResult r4 {};
        r4.src_idx = 0;
        r4.local_id = 4;
        r4.gen = 4;
        r4.ts_us = ts;
        r4.dim = 4;
        r4.ok = true;
        r4.feat[3] = 1.0f;
        apply_new( tab, r4 );
        tab.mark_dispatched( 0, 4, 4 );
        CHECK( t, tab.select_crops( 0, cam0, { 0, 640, 80, 480 }, 1280, 720, 128, 256, reqs, 2 ) == 2 );
        CHECK( t, reqs[0].local_id == 3 && reqs[1].local_id == 1 );
    }

    // 7. sync_cam before apply_result + refresh_global_ids: dead track result creates no phantom.
    void check_refresh_global_ids_dead_track( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList f0 {};
        f0.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 0, f0, 100000 );

        TrajList f1 {};
        f1.push( TrackState { 2, TRACK_CONF, 600.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 0, f1, 200000 );
        tab.apply_result( make_res( 0, 1, 1, 150000, 1.0f, 0.0f ) );
        CHECK( t, tab.active_global_count() == 0 );

        apply_new( tab, make_res( 0, 2, 2, 200000, 0.0f, 1.0f ) );
        tab.refresh_global_ids( 0, f1 );
        CHECK( t, tab.active_global_count() == 1 );
        CHECK( t, f1.d[0].global_id == 1 );
    }
    // A NaN / Inf feature component is refused before it reaches the gallery.
    void check_non_finite_feature( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        TrajList cam1 {};
        cam1.push( TrackState { 2, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 1, cam1, 100000 );
        for ( const float bad : { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity() } )
        {
            ReidResult r = make_res( 0, 1, 1, 110000, 1.0f, 0.0f );
            r.feat[3] = bad;  // the last component inside dim
            CHECK( t, !tab.apply_result( r ) );
            CHECK( t, tab.active_global_count() == 0 );
        }
        ReidResult past_dim = make_res( 0, 1, 1, 120000, 1.0f, 0.0f );
        past_dim.feat[4] = std::numeric_limits<float>::quiet_NaN();  // not part of the feature
        static_cast<void>( apply_new( tab, past_dim ) );
        CHECK( t, tab.active_global_count() == 1 );
        // The same person on cam 1: a NaN result does not bind, the clean one does.
        ReidResult r = make_res( 1, 2, 2, 130000, 1.0f, 0.0f );
        r.feat[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, !tab.apply_result( r ) );
        CHECK( t, tab.apply_result( make_res( 1, 2, 2, 140000, 1.0f, 0.0f ) ) );
    }
    // UnboundFull needs every slot active plus one more unbound local track; each active slot
    // holds a live local track of its own, so it cannot happen while this holds (name check only).
    static_assert( static_cast<int>( reid_cfg::kMaxSources ) * static_cast<int>( reid_cfg::kMaxLocalTracks ) <=
                       static_cast<int>( reid_cfg::kMaxGlobalTracks ),
                   "UnboundFull is reachable now: add a behaviour test for it" );

    void check_decision_names( TestRun& t )
    {
        const auto is = []( ReidDecisionKind kind, std::string_view name ) { return reid_decision_name( kind ) == name; };
        CHECK( t, is( ReidDecisionKind::Invalid, "invalid" ) );
        CHECK( t, is( ReidDecisionKind::DeadLocal, "dead_local" ) );
        CHECK( t, is( ReidDecisionKind::BoundKeep, "bound_keep" ) );
        CHECK( t, is( ReidDecisionKind::BoundPending, "bound_pending" ) );
        CHECK( t, is( ReidDecisionKind::BoundSwitch, "bound_switch" ) );
        CHECK( t, is( ReidDecisionKind::BoundMerge, "bound_merge" ) );
        CHECK( t, is( ReidDecisionKind::UnboundMatch, "unbound_match" ) );
        CHECK( t, is( ReidDecisionKind::UnboundAmbiguous, "unbound_ambiguous" ) );
        CHECK( t, is( ReidDecisionKind::UnboundPending, "unbound_pending" ) );
        CHECK( t, is( ReidDecisionKind::UnboundNew, "unbound_new" ) );
        CHECK( t, is( ReidDecisionKind::UnboundFull, "unbound_full" ) );
    }

    ReidResult with_meta( ReidResult r, int frame, int crop_w, int crop_h ) noexcept
    {
        r.frame = frame;
        r.crop_w = crop_w;
        r.crop_h = crop_h;
        return r;
    }

    // A record that every field of apply_result() has to overwrite.
    ReidDecision stale_decision() noexcept
    {
        return { 999, 999, 9, 999, 999u, 999, 999, 9.0f, 9.0f, 9.0f, ReidDecisionKind::UnboundFull, 999, 999 };
    }

    bool no_search( const ReidDecision& d ) noexcept
    {
        return d.global_id == 0 && d.best_gid == 0 && d.best_sim == -2.0f && d.second_sim == -2.0f && d.cur_sim == -2.0f;
    }

    // The --reid-log record: UnboundPending, UnboundNew, DeadLocal and Invalid.
    void check_decision_new_and_rejects( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 200.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 11, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        const ReidResult first = with_meta( make_res( 0, 1, 11, 130000, 1.0f, 0.0f ), 7, 40, 90 );
        ReidDecision d = stale_decision();
        CHECK( t, !tab.apply_result( first, &d ) );
        CHECK( t, d.decision == ReidDecisionKind::UnboundPending && no_search( d ) );
        CHECK( t, d.frame == 7 && d.ts_us == 130000 && d.src == 0 && d.local_id == 1 && d.gen == 11 );
        CHECK( t, d.crop_w == 40 && d.crop_h == 90 );

        for ( int i = 2; i < reid_cfg::kNewConfirmHits; ++i )
        {
            d = stale_decision();
            CHECK( t, !tab.apply_result( first, &d ) );
            CHECK( t, d.decision == ReidDecisionKind::UnboundPending && no_search( d ) );
        }
        d = stale_decision();
        CHECK( t, !tab.apply_result( first, &d ) );
        CHECK( t, d.decision == ReidDecisionKind::UnboundNew && d.global_id == 1 );
        CHECK( t, d.frame == 7 && d.ts_us == 130000 && d.src == 0 && d.local_id == 1 && d.gen == 11 );
        CHECK( t, d.crop_w == 40 && d.crop_h == 90 );
        CHECK( t, d.best_gid == 0 && d.best_sim == -2.0f && d.second_sim == -2.0f && d.cur_sim == -2.0f );

        const TrajList empty {};
        TrajList gone = empty;
        tab.sync_cam( 0, gone, 140000 );
        d = stale_decision();
        CHECK( t, !tab.apply_result( first, &d ) );
        CHECK( t, d.decision == ReidDecisionKind::DeadLocal && no_search( d ) );
        CHECK( t, d.frame == 7 && d.local_id == 1 && d.crop_w == 40 && d.crop_h == 90 );

        ReidResult failed = first;
        failed.ok = false;
        d = stale_decision();
        CHECK( t, !tab.apply_result( failed, &d ) );
        CHECK( t, d.decision == ReidDecisionKind::Invalid && no_search( d ) );
        CHECK( t, d.frame == 7 && d.ts_us == 130000 && d.crop_w == 40 && d.crop_h == 90 );
        ReidResult nan_feat = first;
        nan_feat.feat[1] = std::numeric_limits<float>::quiet_NaN();
        d = stale_decision();
        CHECK( t, !tab.apply_result( nan_feat, &d ) && d.decision == ReidDecisionKind::Invalid && no_search( d ) );
    }

    // A gallery of G1 = [1,0,0] and G2 = [0,1,0] with no camera bound.
    void seed_two_ids( GlobalTrackTable& tab ) noexcept
    {
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 200.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        cam0.push( TrackState { 2, TRACK_CONF, 700.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        apply_new( tab, make_res( 0, 1, 1, 100000, 1.0f, 0.0f ) );
        apply_new( tab, make_res( 0, 2, 2, 100000, 0.0f, 1.0f ) );
        TrajList gone {};
        tab.sync_cam( 0, gone, 120000 );
    }

    // UnboundAmbiguous, UnboundMatch, BoundKeep, BoundPending, BoundSwitch; a twin
    // table fed with a null out takes the same branches.
    void check_decision_match_and_switch( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        GlobalTrackTable twin( 0.62f );
        seed_two_ids( tab );
        seed_two_ids( twin );
        TrajList cam1 {};
        cam1.push( TrackState { 3, TRACK_CONF, 400.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 3, 180.0f } );
        TrajList cam1_twin = cam1;
        tab.sync_cam( 1, cam1, 200000 );
        twin.sync_cam( 1, cam1_twin, 200000 );
        ReidDecision d = stale_decision();
        bool same_returns = true;
        const auto step = [&]( const ReidResult& r ) {
            d = stale_decision();
            const bool matched = tab.apply_result( r, &d );
            same_returns = same_returns && twin.apply_result( r, nullptr ) == matched;
            return matched;
        };

        CHECK( t, !step( make_res( 1, 3, 3, 210000, 1.0f, 1.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::UnboundAmbiguous && d.global_id == 0 && d.best_gid != 0 );
        CHECK_NEAR( t, d.best_sim, 0.7071f, 1e-3f );
        CHECK_NEAR( t, d.second_sim, 0.7071f, 1e-3f );
        CHECK( t, d.cur_sim == -2.0f );

        CHECK( t, step( with_meta( make_res( 1, 3, 3, 220000, 0.96f, 0.28f ), 12, 48, 100 ) ) );
        CHECK( t, d.decision == ReidDecisionKind::UnboundMatch && d.global_id == 1 && d.best_gid == 1 );
        // Probe is the L2-normalized sum of this and the previous ambiguous crop: (1.667, 0.987) / 1.937.
        CHECK_NEAR( t, d.best_sim, 0.8605f, 2e-3f );
        CHECK_NEAR( t, d.second_sim, 0.5095f, 2e-3f );
        CHECK( t, d.cur_sim == -2.0f && d.frame == 12 && d.crop_w == 48 && d.crop_h == 100 );

        CHECK( t, !step( make_res( 1, 3, 3, 230000, 1.0f, 0.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundKeep && d.global_id == 1 && d.best_gid == 1 );
        CHECK( t, d.cur_sim > 0.99f && d.best_sim == d.cur_sim );
        CHECK_NEAR( t, d.second_sim, 0.0f, 1e-3f );

        CHECK( t, !step( make_res( 1, 3, 3, 240000, 0.0f, 1.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundPending && d.global_id == 1 && d.best_gid == 2 );
        CHECK_NEAR( t, d.best_sim, 1.0f, 1e-3f );
        CHECK( t, d.cur_sim < 0.52f && d.second_sim == d.cur_sim );

        CHECK( t, step( make_res( 1, 3, 3, 250000, 0.0f, 1.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundSwitch && d.global_id == 2 && d.best_gid == 2 );
        CHECK( t, d.cur_sim < 0.52f );

        tab.sync_cam( 1, cam1, 260000 );
        twin.sync_cam( 1, cam1_twin, 260000 );
        CHECK( t, same_returns && cam1.d[0].global_id == 2 && cam1_twin.d[0].global_id == 2 );
    }

    // Crop sizes in tensor pixels (1:1 letterbox, even edges): at least 40 x 112, height / width 1.0..4.5.
    void check_crop_quality_gate( TestRun& t )
    {
        struct Case
        {
            int w;
            int h;
            int picked;
        };
        constexpr std::array<Case, 10> cases { { { 26, 40, 0 },
                                                 { 34, 106, 0 },
                                                 { 42, 100, 0 },
                                                 { 30, 246, 0 },     // aspect 8.2
                                                 { 40, 200, 0 },     // aspect 5.0 alone
                                                 { 120, 118, 0 },    // wider than tall alone
                                                 { 40, 110, 0 },
                                                 { 40, 112, 1 },
                                                 { 40, 180, 1 },     // aspect 4.5
                                                 { 40, 120, 1 } } };
        GlobalTrackTable tab( 0.62f );
        int id = 0;
        for ( const Case& c : cases )
        {
            ++id;
            const float w = static_cast<float>( c.w );
            const float h = static_cast<float>( c.h );
            TrajList cam {};
            cam.push( TrackState { id, TRACK_CONF, 200.0f + w * 0.5f, 100.0f + h * 0.5f, 0.0f, 0.0f, w, h, 3, 0,
                                   static_cast<uint32_t>( id ), h } );
            tab.sync_cam( 0, cam, 100000 * id );
            ReidCropReq req {};
            CHECK( t, tab.select_crops( 0, cam, { 0, 640, 0, 640 }, 640, 640, 128, 256, &req, 1 ) == c.picked );
        }
    }

    // One confirmed track, id == local id == generation.
    TrajList one_track( int id ) noexcept
    {
        TrajList cam {};
        cam.push( TrackState { id, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, static_cast<uint32_t>( id ), 180.0f } );
        return cam;
    }

    // One result for track `lid` (generation == lid) of camera `src`.
    ReidDecision decide( GlobalTrackTable& tab, int src, int lid, int64_t ts, float a, float b, float c = 0.0f ) noexcept
    {
        ReidDecision d {};
        static_cast<void>( tab.apply_result( make_res( src, lid, static_cast<uint32_t>( lid ), ts, a, b, c ), &d ) );
        return d;
    }

    // Syncs a camera whose only live track is `lid` and feeds one result for it.
    ReidDecision show_on( GlobalTrackTable& tab, int src, int lid, int64_t ts, float a, float b, float c = 0.0f ) noexcept
    {
        TrajList cam = one_track( lid );
        tab.sync_cam( src, cam, ts );
        return decide( tab, src, lid, ts, a, b, c );
    }

    // Confirms a new global id for track `lid` (generation == lid) on camera `src`.
    ReidDecision decide_new( GlobalTrackTable& tab, int src, int lid, int64_t ts, float a, float b, float c = 0.0f ) noexcept
    {
        ReidDecision d {};
        static_cast<void>( apply_new( tab, make_res( src, lid, static_cast<uint32_t>( lid ), ts, a, b, c ), &d ) );
        return d;
    }

    // Syncs a camera whose only live track is `lid` and confirms a new global id for it.
    ReidDecision show_new( GlobalTrackTable& tab, int src, int lid, int64_t ts, float a, float b, float c = 0.0f ) noexcept
    {
        TrajList cam = one_track( lid );
        tab.sync_cam( src, cam, ts );
        return decide_new( tab, src, lid, ts, a, b, c );
    }

    void leave( GlobalTrackTable& tab, int src, int64_t ts ) noexcept
    {
        TrajList none {};
        tab.sync_cam( src, none, ts );
    }

    // The result of one crop that is not seed-quality: it may match, never seeds or mints.
    ReidResult unseeded( ReidResult r ) noexcept
    {
        r.seed_ok = false;
        return r;
    }

    // Each camera keeps up to kProtosPerCam = 4 diverse views (< 0.80 similar to its others), kMaxProtos = 8 in all.
    void check_multi_prototype( TestRun& t )
    {
        static_assert( reid_cfg::kProtosPerCam == 4 && reid_cfg::kMaxProtos == 8, "the views below fill two cameras" );
        // Views of one person: each is 0.70 similar to the first one (a), and < 0.75 to the others of its camera.
        enum
        {
            kA,
            kB,
            kC,
            kD,
            kDd,
            kE,
            kF
        };
        constexpr std::array<std::array<float, 3>, 7> v { { { 1.0f, 0.0f, 0.0f },
                                                            { 0.7f, 0.714f, 0.0f },
                                                            { 0.7f, -0.714f, 0.0f },
                                                            { 0.7f, 0.0f, 0.714f },
                                                            { 0.7f, 0.0f, -0.714f },
                                                            { 0.7f, -0.505f, -0.505f },
                                                            { 0.7f, 0.505f, 0.505f } } };
        GlobalTrackTable tab( 0.62f );
        int64_t ts = 100000;
        const auto cur = [&]( int src, int lid, int view ) {
            ts += 10000;
            return decide( tab, src, lid, ts, v[view][0], v[view][1], v[view][2] ).cur_sim;
        };
        CHECK( t, show_new( tab, 0, 1, ts, 1.0f, 0.0f ).global_id == 1 );
        // cam 0: three new views, each only 0.70 similar to a, are kept as prototypes
        for ( const int view : { kB, kC, kD } )
            CHECK_NEAR( t, cur( 0, 1, view ), 0.7f, 5e-3f );
        // cam 1 binds with a, then adds its own b, c and dd (dd is 0.70 to a: new to cam 1, unlike cam 0's d)
        ts += 10000;
        CHECK( t, show_on( tab, 1, 2, ts, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundMatch );
        CHECK_NEAR( t, cur( 1, 2, kB ), 1.0f, 1e-3f );
        CHECK_NEAR( t, cur( 1, 2, kC ), 1.0f, 1e-3f );
        CHECK_NEAR( t, cur( 1, 2, kDd ), 0.7f, 5e-3f );
        // a fifth view of cam 0 does not fit (4 per camera): it only moves a prototype, and does not become one
        CHECK( t, cur( 0, 1, kF ) < 0.95f );
        CHECK( t, cur( 0, 1, kF ) < 0.95f );
        // Re-seeing a, b and c on both cameras leaves cam 0's d and cam 1's dd the least sampled ones (d came first).
        for ( const int view : { kA, kB, kC } )
        {
            CHECK_NEAR( t, cur( 0, 1, view ), 1.0f, 2e-2f );
            CHECK_NEAR( t, cur( 1, 2, view ), 1.0f, 2e-2f );
        }

        // A third camera finds all eight slots taken: cam 0's d makes room for its view e.
        ts += 10000;
        CHECK( t, show_on( tab, 2, 3, ts, v[kE][0], v[kE][1], v[kE][2] ).decision == ReidDecisionKind::UnboundMatch );
        CHECK_NEAR( t, cur( 2, 3, kE ), 1.0f, 1e-3f );
        CHECK_NEAR( t, cur( 1, 2, kDd ), 1.0f, 1e-3f );  // cam 1's dd stays
        CHECK( t, cur( 0, 1, kD ) < 0.75f );             // cam 0's d is gone
        CHECK( t, tab.active_global_count() == 1 );
    }

    // The 2-cam lock-in: a clone born on cam 1 scores itself higher than the original, and still merges into the
    // older id after two confirmations in a row -- on the pooled probe it collected from its first crops on.
    void check_clone_merge( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        // 0.4 < xcam_thr (0.42): a new id, whose three crops stay pooled (the merge needs two pooled crops)
        CHECK( t, show_new( tab, 1, 2, 120000, 0.4f, 0.9165f ).global_id == 2 );
        CHECK( t, tab.probe_pool_used() == 1 );

        const ReidDecision first = decide( tab, 1, 2, 130000, 0.75f, 0.66f );
        CHECK( t, first.decision == ReidDecisionKind::BoundPending && first.global_id == 2 );
        CHECK( t, first.best_gid == 2 && first.cur_sim > 0.90f && first.second_sim >= 0.72f );
        // A crop that is not seed-quality restarts the count.
        ReidDecision d {};
        CHECK( t, !tab.apply_result( unseeded( make_res( 1, 2, 2, 140000, 0.75f, 0.66f ) ), &d ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundKeep );
        CHECK( t, decide( tab, 1, 2, 150000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundPending );
        CHECK( t, tab.apply_result( make_res( 1, 2, 2, 160000, 0.75f, 0.66f ), &d ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundMerge && d.global_id == 1 && d.best_gid == 2 );
        CHECK( t, tab.active_global_count() == 1 );
        CHECK( t, tab.probe_pool_used() == 0 );  // a merge gives the pooled sum back
        TrajList cam1 = one_track( 2 );
        tab.sync_cam( 1, cam1, 170000 );
        CHECK( t, cam1.d[0].global_id == 1 );
        // The clone's view moved along: id 1 alone scored 0.4 against it before.
        CHECK( t, decide( tab, 1, 2, 180000, 0.4f, 0.9165f ).cur_sim > 0.98f );
    }

    // Two older identities equally close to the pooled probe: the cross-camera margin refuses the merge until one of
    // them pulls ahead by kCrossCamMargin.
    void check_clone_merge_margin( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList both = one_track( 1 );
        both.push( one_track( 2 ).d[0] );
        tab.sync_cam( 0, both, 100000 );
        CHECK( t, decide_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        CHECK( t, decide_new( tab, 0, 2, 100000, 0.0f, 1.0f ).global_id == 2 );
        leave( tab, 0, 110000 );
        // Born on cam 1 at 0.2 to both (< xcam_thr).
        CHECK( t, show_new( tab, 1, 3, 120000, 0.2f, 0.2f, 0.96f ).global_id == 3 );

        int64_t ts = 130000;
        bool all_keep = true;
        for ( int i = 0; i < 5; ++i, ts += 10000 )  // the probe drifts to (0.6, 0.6, 0.5): above xcam_thr, a tie
            all_keep = all_keep && decide( tab, 1, 3, ts, 0.6f, 0.6f, 0.52f ).decision == ReidDecisionKind::BoundKeep;
        CHECK( t, all_keep );
        CHECK( t, tab.active_global_count() == 3 );

        bool saw_pending = false;
        ReidDecision last {};
        for ( int i = 0; i < 8 && last.decision != ReidDecisionKind::BoundMerge; ++i, ts += 10000 )
        {
            static_cast<void>( tab.apply_result( make_res( 1, 3, 3, ts, 0.75f, 0.45f, 0.5f ), &last ) );
            saw_pending = saw_pending || last.decision == ReidDecisionKind::BoundPending;
        }
        CHECK( t, saw_pending );
        CHECK( t, last.decision == ReidDecisionKind::BoundMerge && last.global_id == 1 );  // id 1 pulled ahead
        CHECK( t, tab.active_global_count() == 2 );
    }

    // A track still bound on another camera does not merge, switch confirmations do not count towards a merge, and
    // a camera whose prototype sits on the identity makes it a multi-camera one that is never merged.
    void check_merge_waits_for_other_cam( TestRun& t )
    {
        // The other camera stored a prototype on id 2: it stays what it is, after that camera left, too.
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        CHECK( t, show_new( tab, 1, 2, 120000, 0.4f, 0.9165f ).global_id == 2 );
        CHECK( t, show_on( tab, 2, 3, 130000, 0.4f, 0.9165f ).global_id == 2 );
        CHECK( t, decide( tab, 1, 2, 140000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundPending );  // switch, 1 of 2
        leave( tab, 2, 150000 );
        CHECK( t, decide( tab, 1, 2, 160000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, decide( tab, 1, 2, 170000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, tab.active_global_count() == 2 );

        // The other camera's crop was not seed-quality: it binds id 2 without a prototype, then leaves: the merge goes on.
        tab.reset();
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        CHECK( t, show_new( tab, 1, 2, 120000, 0.4f, 0.9165f ).global_id == 2 );
        TrajList cam2 = one_track( 3 );
        tab.sync_cam( 2, cam2, 130000 );
        ReidDecision d {};
        CHECK( t, tab.apply_result( unseeded( make_res( 2, 3, 3, 130000, 0.4f, 0.9165f ) ), &d ) );
        CHECK( t, d.decision == ReidDecisionKind::UnboundMatch && d.global_id == 2 );
        CHECK( t, decide( tab, 1, 2, 140000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundPending );  // switch, 1 of 2
        leave( tab, 2, 150000 );
        CHECK( t, decide( tab, 1, 2, 160000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundPending );  // merge, 1 of 2
        CHECK( t, decide( tab, 1, 2, 170000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundMerge );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // A tracker ID switch: the track no longer resembles its slot. It switches to the older id; no
    // prototype is copied, and the nascent slot it left (one sample) is dropped with it.
    void check_weak_cur_switches_not_merges( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        CHECK( t, show_new( tab, 1, 2, 120000, 0.0f, 1.0f ).global_id == 2 );
        CHECK( t, tab.probe_pool_used() == 1 );
        CHECK( t, decide( tab, 1, 2, 130000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundPending );
        const ReidDecision d = decide( tab, 1, 2, 140000, 1.0f, 0.0f );
        CHECK( t, d.decision == ReidDecisionKind::BoundSwitch && d.global_id == 1 );
        CHECK( t, tab.probe_pool_used() == 0 );  // the pooled sum belonged to the identity just left
        CHECK( t, tab.active_global_count() == 1 );
        CHECK( t, decide( tab, 1, 2, 150000, 0.0f, 1.0f ).cur_sim < 0.01f );  // id 1 did not get [0, 1]
    }

    // try_switch_bound() drops a vacated slot only while it is nascent (<= 2 samples); a seasoned one stays.
    void check_switch_evicts_nascent( TestRun& t )
    {
        for ( const bool seasoned : { false, true } )
        {
            GlobalTrackTable tab( 0.62f );
            CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
            leave( tab, 0, 110000 );
            CHECK( t, show_new( tab, 1, 2, 120000, 0.0f, 1.0f ).global_id == 2 );
            if ( seasoned )  // two consistent crops: id 2 holds 3 samples
            {
                CHECK( t, decide( tab, 1, 2, 130000, 0.0f, 1.0f ).decision == ReidDecisionKind::BoundKeep );
                CHECK( t, decide( tab, 1, 2, 140000, 0.0f, 1.0f ).decision == ReidDecisionKind::BoundKeep );
            }
            CHECK( t, decide( tab, 1, 2, 150000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundPending );
            CHECK( t, decide( tab, 1, 2, 160000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundSwitch );
            CHECK( t, tab.active_global_count() == ( seasoned ? 2 : 1 ) );
        }
    }

    // Two tracks one camera showed together never merge; an evicted slot takes its links with it.
    void check_cannot_link_and_eviction( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList both = one_track( 1 );
        both.push( one_track( 2 ).d[0] );
        tab.sync_cam( 0, both, 100000 );
        CHECK( t, decide_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        CHECK( t, decide_new( tab, 0, 2, 100000, 0.4f, 0.9165f ).global_id == 2 );
        // Track 1 leaves; track 2 now looks like it (0.90).
        for ( int i = 0; i < 3; ++i )
        {
            const ReidDecision d = show_on( tab, 0, 2, 200000 + 10000 * i, 0.9f, 0.4359f );
            CHECK( t, d.decision == ReidDecisionKind::BoundKeep && d.global_id == 2 );
        }
        CHECK( t, tab.active_global_count() == 2 );

        // Id 1 (one sample, one camera) expires; the next identity reuses its slot and has never been seen with id 2.
        const int64_t late = 47LL * 1000 * 1000;
        TrajList stay = one_track( 2 );
        tab.sync_cam( 0, stay, late );
        CHECK( t, tab.active_global_count() == 1 );
        // A view 0.26 similar to id 2 (< xcam_thr 0.42) mints id 3.
        const ReidDecision born = show_new( tab, 1, 3, late, 0.2f, 0.2f, 0.96f );
        CHECK( t, born.decision == ReidDecisionKind::UnboundNew && born.global_id == 3 );
        CHECK( t, decide( tab, 1, 3, late + 10000, 0.4f, 0.8f, 0.45f ).decision == ReidDecisionKind::BoundPending );
        const ReidDecision merged = decide( tab, 1, 3, late + 20000, 0.4f, 0.8f, 0.45f );
        CHECK( t, merged.decision == ReidDecisionKind::BoundMerge && merged.global_id == 2 );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // A unit vector (x, y) with x = s: similarity s to [1, 0].
    std::array<float, 2> sim_to_x( float s ) noexcept
    {
        return { s, std::sqrt( 1.0f - s * s ) };
    }

    // One identity [1, 0, 0] on cam 0 that left, in a fresh table of threshold sim_thr.
    void fresh_gallery_of_one( GlobalTrackTable& tab, float sim_thr ) noexcept
    {
        tab.reset();
        tab.set_sim_thr( sim_thr );
        static_cast<void>( show_new( tab, 0, 1, 100000, 1.0f, 0.0f ) );
        leave( tab, 0, 110000 );
    }

    // xcam_thr = clamp(sim_thr - 0.20, 0.30, sim_thr) = 0.42 for 0.62: the first crops of a camera without a prototype need
    // a pooled pair above it, or one crop 0.12 above it; the own camera needs sim_thr itself.
    void check_cross_cam_threshold( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        // 0.45: above xcam_thr, below the strong-match bonus: it waits for a second crop
        fresh_gallery_of_one( tab, 0.62f );
        const std::array<float, 2> v45 = sim_to_x( 0.45f );
        const ReidDecision p1 = show_on( tab, 1, 2, 120000, v45[0], v45[1] );
        CHECK( t, p1.decision == ReidDecisionKind::UnboundPending && p1.global_id == 0 );
        CHECK_NEAR( t, p1.best_sim, 0.45f, 1e-3f );
        const ReidDecision m1 = decide( tab, 1, 2, 130000, v45[0], v45[1] );
        CHECK( t, m1.decision == ReidDecisionKind::UnboundMatch && m1.global_id == 1 );

        // 0.56 >= 0.42 + 0.12: one crop is enough
        fresh_gallery_of_one( tab, 0.62f );
        const std::array<float, 2> v56 = sim_to_x( 0.56f );
        const ReidDecision strong = show_on( tab, 1, 2, 120000, v56[0], v56[1] );
        CHECK( t, strong.decision == ReidDecisionKind::UnboundMatch && strong.global_id == 1 );

        // 0.40 < xcam_thr: no match, however often: a new id on the third crop
        fresh_gallery_of_one( tab, 0.62f );
        const std::array<float, 2> v40 = sim_to_x( 0.40f );
        CHECK( t, show_on( tab, 1, 2, 120000, v40[0], v40[1] ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 1, 2, 130000, v40[0], v40[1] ).decision == ReidDecisionKind::UnboundPending );
        const ReidDecision born = decide( tab, 1, 2, 140000, v40[0], v40[1] );
        CHECK( t, born.decision == ReidDecisionKind::UnboundNew && born.global_id == 2 );
        CHECK_NEAR( t, born.best_sim, 0.40f, 1e-3f );

        // The own camera needs sim_thr: 0.55 never matches there (a new id on the third crop) ...
        fresh_gallery_of_one( tab, 0.62f );
        const std::array<float, 2> v55 = sim_to_x( 0.55f );
        CHECK( t, show_on( tab, 0, 2, 120000, v55[0], v55[1] ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 0, 2, 130000, v55[0], v55[1] ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 0, 2, 140000, v55[0], v55[1] ).decision == ReidDecisionKind::UnboundNew );
        // ... 0.64 clears it but, short of 0.62 + 0.12, waits for a second crop ...
        fresh_gallery_of_one( tab, 0.62f );
        const std::array<float, 2> v64 = sim_to_x( 0.64f );
        CHECK( t, show_on( tab, 0, 2, 120000, v64[0], v64[1] ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 0, 2, 130000, v64[0], v64[1] ).decision == ReidDecisionKind::UnboundMatch );
        // ... and 0.76 matches at once.
        fresh_gallery_of_one( tab, 0.62f );
        const std::array<float, 2> v76 = sim_to_x( 0.76f );
        CHECK( t, show_on( tab, 0, 2, 120000, v76[0], v76[1] ).decision == ReidDecisionKind::UnboundMatch );

        // The floor: sim_thr 0.45 gives xcam_thr 0.30 (0.25 clamped up), so 0.32 matches a pooled pair and 0.28 never does.
        fresh_gallery_of_one( tab, 0.45f );
        const std::array<float, 2> v32 = sim_to_x( 0.32f );
        CHECK( t, show_on( tab, 1, 2, 120000, v32[0], v32[1] ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 1, 2, 130000, v32[0], v32[1] ).decision == ReidDecisionKind::UnboundMatch );
        fresh_gallery_of_one( tab, 0.45f );
        const std::array<float, 2> v28 = sim_to_x( 0.28f );
        for ( int i = 0; i < 2; ++i )
            CHECK( t, show_on( tab, 1, 2, 120000 + 10000 * i, v28[0], v28[1] ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 1, 2, 150000, v28[0], v28[1] ).decision == ReidDecisionKind::UnboundNew );
    }

    // A bound track switches identity only when the candidate clears sim_thr_ + kSwitchExtra (0.48 + 0.07 = 0.55).
    void check_bound_switch_extra_margin( TestRun& t )
    {
        GlobalTrackTable tab( 0.48f );
        seed_two_ids( tab );
        const ReidDecision bound = show_on( tab, 1, 3, 130000, 1.0f, 0.0f );
        CHECK( t, bound.decision == ReidDecisionKind::UnboundMatch && bound.global_id == 1 );
        // Two consistent crops season id 1 (3+ samples): a seasoned binding is not rewritten by outliers.
        for ( int i = 0; i < 2; ++i )
            CHECK( t, decide( tab, 1, 3, 135000 + 1000 * i, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundKeep );

        // cur 0.20 < 0.43, best 0.53 >= 0.48 but < 0.55: the margin and the cur gap hold, the extra does not.
        for ( int i = 0; i < 2; ++i )
        {
            ReidDecision d {};
            const bool switched = tab.apply_result( make_res( 1, 3, 3, 140000 + 10000 * i, 0.20f, 0.53f, 0.8241f ), &d );
            CHECK( t, !switched && d.decision == ReidDecisionKind::BoundKeep && d.global_id == 1 );
        }

        // best 0.56 >= 0.55: pending first, then the switch.
        ReidDecision first {};
        CHECK( t, !tab.apply_result( make_res( 1, 3, 3, 170000, 0.20f, 0.56f, 0.8040f ), &first ) );
        CHECK( t, first.decision == ReidDecisionKind::BoundPending && first.global_id == 1 );
        ReidDecision second {};
        CHECK( t, tab.apply_result( make_res( 1, 3, 3, 180000, 0.20f, 0.56f, 0.8040f ), &second ) );
        CHECK( t, second.decision == ReidDecisionKind::BoundSwitch && second.global_id == 2 );
    }

    // Allocating a new global id requires kNewConfirmHits consecutive unmatched seed-quality crops.
    void check_new_id_confirm_hits( TestRun& t )
    {
        static_assert( reid_cfg::kNewConfirmHits == 3, "three hits below" );
        GlobalTrackTable tab( 0.62f );
        const ReidDecision first = show_on( tab, 0, 1, 100000, 1.0f, 0.0f );
        CHECK( t, first.decision == ReidDecisionKind::UnboundPending && first.global_id == 0 );
        CHECK( t, tab.active_global_count() == 0 );
        const ReidDecision second = decide( tab, 0, 1, 110000, 1.0f, 0.0f );
        CHECK( t, second.decision == ReidDecisionKind::UnboundPending && second.global_id == 0 );
        CHECK( t, tab.active_global_count() == 0 );
        const ReidDecision third = decide( tab, 0, 1, 120000, 1.0f, 0.0f );
        CHECK( t, third.decision == ReidDecisionKind::UnboundNew && third.global_id != 0 );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // A noisy unmatched crop stays pending; a clean match on the next crop binds to G1 with no clone.
    void check_pending_aborted_by_match( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        const ReidDecision g1 = show_new( tab, 0, 1, 100000, 1.0f, 0.0f );
        CHECK( t, g1.decision == ReidDecisionKind::UnboundNew && g1.global_id == 1 );
        leave( tab, 0, 110000 );

        const ReidDecision noisy = show_on( tab, 1, 2, 120000, 0.0f, 1.0f );
        CHECK( t, noisy.decision == ReidDecisionKind::UnboundPending && noisy.global_id == 0 );
        CHECK( t, tab.active_global_count() == 1 );

        ReidDecision matched {};
        CHECK( t, tab.apply_result( make_res( 1, 2, 2, 130000, 1.0f, 0.0f ), &matched ) );
        CHECK( t, matched.decision == ReidDecisionKind::UnboundMatch && matched.global_id == g1.global_id );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // An UnboundAmbiguous crop resets pending_new_hits so a new id still needs kNewConfirmHits consecutive misses.
    void check_pending_reset_on_ambiguous( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        seed_two_ids( tab );

        const ReidDecision p1 = show_on( tab, 1, 3, 200000, 0.0f, 0.0f, 1.0f );
        CHECK( t, p1.decision == ReidDecisionKind::UnboundPending && p1.global_id == 0 );
        CHECK( t, tab.active_global_count() == 2 );

        const ReidDecision amb = decide( tab, 1, 3, 210000, 1.0f, 1.0f, 0.0f );
        CHECK( t, amb.decision == ReidDecisionKind::UnboundAmbiguous && amb.global_id == 0 );
        CHECK( t, tab.active_global_count() == 2 );

        const ReidDecision p2 = decide( tab, 1, 3, 220000, 0.0f, 0.0f, 1.0f );
        CHECK( t, p2.decision == ReidDecisionKind::UnboundPending && p2.global_id == 0 );
        CHECK( t, tab.active_global_count() == 2 );

        const ReidDecision p3 = decide( tab, 1, 3, 230000, 0.0f, 0.0f, 1.0f );
        CHECK( t, p3.decision == ReidDecisionKind::UnboundPending && p3.global_id == 0 );
        CHECK( t, tab.active_global_count() == 2 );

        const ReidDecision born = decide( tab, 1, 3, 240000, 0.0f, 0.0f, 1.0f );
        CHECK( t, born.decision == ReidDecisionKind::UnboundNew && born.global_id == 3 );
        CHECK( t, tab.active_global_count() == 3 );
    }

    bool wait_retry_interval( GlobalTrackTable& tab, int src, TrajList& cam, int64_t& ts, int wait_frames ) noexcept
    {
        ReidCropReq req {};
        bool ok = true;
        for ( int f = 1; f < wait_frames; ++f )
        {
            ts += 33000;
            tab.sync_cam( src, cam, ts );
            ok = ok && tab.select_crops( src, cam, { 0, 640, 80, 480 }, 1280, 720, 128, 256, &req, 1 ) == 0;
        }
        ts += 33000;
        tab.sync_cam( src, cam, ts );
        return ok && tab.select_crops( src, cam, { 0, 640, 80, 480 }, 1280, 720, 128, 256, &req, 1 ) == 1;
    }

    // Unbound retry waits 5 frames while pending_new_hits > 0, and backs off 5 -> 10 -> 15 on UnboundAmbiguous.
    void check_unbound_retry_backoff( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 = one_track( 1 );
        int64_t ts = 100000;
        tab.sync_cam( 0, cam0, ts );
        ReidCropReq req {};
        CHECK( t, tab.select_crops( 0, cam0, { 0, 640, 80, 480 }, 1280, 720, 128, 256, &req, 1 ) == 1 );
        tab.mark_dispatched( 0, 1, 1 );
        CHECK( t, decide( tab, 0, 1, ts, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, wait_retry_interval( tab, 0, cam0, ts, 5 ) );

        tab.reset();
        seed_two_ids( tab );
        TrajList cam1 = one_track( 3 );
        ts = 200000;
        tab.sync_cam( 1, cam1, ts );
        CHECK( t, tab.select_crops( 1, cam1, { 0, 640, 80, 480 }, 1280, 720, 128, 256, &req, 1 ) == 1 );
        for ( const int wait : { 5, 10, 15 } )
        {
            tab.mark_dispatched( 1, 3, 3 );
            CHECK( t, decide( tab, 1, 3, ts, 1.0f, 1.0f ).decision == ReidDecisionKind::UnboundAmbiguous );
            CHECK( t, wait_retry_interval( tab, 1, cam1, ts, wait ) );
        }
    }

    void check_reid_embedding_types( TestRun& t )
    {
        std::array<float, 4> out {};
        float pre_norm = 0.0f;

        {
            const std::array<float, 2> raw { 3.0f, 4.0f };
            const reid_cfg::ReidExtractSpec spec { reid_cfg::ReidTensorType::Float32, 2, 0, 1.0f, 1e-6f };
            CHECK( t, reid_cfg::extract_reid_embedding( spec, raw.data(), out.data(), 4, &pre_norm ) ==
                          reid_cfg::ReidExtractErr::Ok );
            CHECK_NEAR( t, pre_norm, 5.0f, 1e-5f );
            CHECK_NEAR( t, out[0], 0.6f, 1e-5f );
            CHECK_NEAR( t, out[1], 0.8f, 1e-5f );
        }
        {
            const std::array<uint16_t, 3> raw { 0x3C00U, 0x4000U, 0x4000U };  // 1.0, 2.0, 2.0
            const reid_cfg::ReidExtractSpec spec { reid_cfg::ReidTensorType::Float16, 3, 0, 1.0f, 1e-6f };
            CHECK( t, reid_cfg::extract_reid_embedding( spec, raw.data(), out.data(), 4, &pre_norm ) ==
                          reid_cfg::ReidExtractErr::Ok );
            CHECK_NEAR( t, pre_norm, 3.0f, 1e-5f );
            CHECK_NEAR( t, out[0], 1.0f / 3.0f, 1e-5f );
            CHECK_NEAR( t, out[1], 2.0f / 3.0f, 1e-5f );
            CHECK_NEAR( t, out[2], 2.0f / 3.0f, 1e-5f );
        }
        {
            const std::array<int8_t, 2> raw { -4, -2 };  // (-4 - (-10))*0.5 = 3.0, (-2 - (-10))*0.5 = 4.0
            const reid_cfg::ReidExtractSpec spec { reid_cfg::ReidTensorType::Int8, 2, -10, 0.5f, 1e-6f };
            CHECK( t, reid_cfg::extract_reid_embedding( spec, raw.data(), out.data(), 4, &pre_norm ) ==
                          reid_cfg::ReidExtractErr::Ok );
            CHECK_NEAR( t, pre_norm, 5.0f, 1e-5f );
            CHECK_NEAR( t, out[0], 0.6f, 1e-5f );
            CHECK_NEAR( t, out[1], 0.8f, 1e-5f );
        }
        {
            const std::array<uint8_t, 2> raw { 140U, 144U };  // (140 - 128)*0.25 = 3.0, (144 - 128)*0.25 = 4.0
            const reid_cfg::ReidExtractSpec spec { reid_cfg::ReidTensorType::Uint8, 2, 128, 0.25f, 1e-6f };
            CHECK( t, reid_cfg::extract_reid_embedding( spec, raw.data(), out.data(), 4, &pre_norm ) ==
                          reid_cfg::ReidExtractErr::Ok );
            CHECK_NEAR( t, pre_norm, 5.0f, 1e-5f );
            CHECK_NEAR( t, out[0], 0.6f, 1e-5f );
            CHECK_NEAR( t, out[1], 0.8f, 1e-5f );
        }
    }

    void check_reid_embedding_errors( TestRun& t )
    {
        std::array<float, 4> out {};
        const std::array<float, 2> good { 3.0f, 4.0f };
        const reid_cfg::ReidExtractSpec f32_2 { reid_cfg::ReidTensorType::Float32, 2, 0, 1.0f, 1e-6f };

        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, nullptr, out.data(), 4 ) ==
                      reid_cfg::ReidExtractErr::NullInput );
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, good.data(), nullptr, 4 ) ==
                      reid_cfg::ReidExtractErr::NullInput );

        const reid_cfg::ReidExtractSpec dim_zero { reid_cfg::ReidTensorType::Float32, 0, 0, 1.0f, 1e-6f };
        const reid_cfg::ReidExtractSpec dim_neg { reid_cfg::ReidTensorType::Float32, -1, 0, 1.0f, 1e-6f };
        CHECK( t, reid_cfg::extract_reid_embedding( dim_zero, good.data(), out.data(), 4 ) ==
                      reid_cfg::ReidExtractErr::BadDim );
        CHECK( t, reid_cfg::extract_reid_embedding( dim_neg, good.data(), out.data(), 4 ) ==
                      reid_cfg::ReidExtractErr::BadDim );
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, good.data(), out.data(), 1 ) ==
                      reid_cfg::ReidExtractErr::BadDim );
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, good.data(), out.data(), 0 ) ==
                      reid_cfg::ReidExtractErr::BadDim );
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, good.data(), out.data(), -1 ) ==
                      reid_cfg::ReidExtractErr::BadDim );

        const reid_cfg::ReidExtractSpec unsup { reid_cfg::ReidTensorType::Unsupported, 2, 0, 1.0f, 1e-6f };
        CHECK( t, reid_cfg::extract_reid_embedding( unsup, good.data(), out.data(), 4 ) ==
                      reid_cfg::ReidExtractErr::UnsupportedType );

        const std::array<float, 2> nan_raw { std::numeric_limits<float>::quiet_NaN(), 1.0f };
        const std::array<float, 2> inf_raw { std::numeric_limits<float>::infinity(), 1.0f };
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, nan_raw.data(), out.data(), 4 ) ==
                      reid_cfg::ReidExtractErr::NonFinite );
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, inf_raw.data(), out.data(), 4 ) ==
                      reid_cfg::ReidExtractErr::NonFinite );

        float pre_norm = -1.0f;
        const std::array<float, 2> zero_raw { 0.0f, 0.0f };
        CHECK( t, reid_cfg::extract_reid_embedding( f32_2, zero_raw.data(), out.data(), 4, &pre_norm ) ==
                      reid_cfg::ReidExtractErr::NormTooSmall );
        CHECK_NEAR( t, pre_norm, 0.0f, 1e-6f );

        const std::array<float, 2> tiny_raw { 1e-4f, 0.0f };
        const reid_cfg::ReidExtractSpec tiny_spec { reid_cfg::ReidTensorType::Float32, 2, 0, 1.0f, 1e-3f };
        CHECK( t, reid_cfg::extract_reid_embedding( tiny_spec, tiny_raw.data(), out.data(), 4, &pre_norm ) ==
                      reid_cfg::ReidExtractErr::NormTooSmall );
        CHECK_NEAR( t, pre_norm, 1e-4f, 1e-6f );
    }

    // Non-seed crops (seed_ok == false): select_crops flags w < 80 or ar > 3.4, they can still match
    // an existing gallery entry without adding prototypes, and never mint a new GID.
    void check_seed_ok_gating( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        // select_crops: 60x180 (w < 80) and 80x280 (ar = 3.5 > 3.4) pass quality gate with seed_ok == false;
        // 80x180 (w >= 80, ar = 2.25) and 80x272 (ar = 3.4) get seed_ok == true.
        struct Case
        {
            int w;
            int h;
            bool seed_ok;
        };
        constexpr std::array<Case, 4> cases { { { 60, 180, false },
                                                { 80, 280, false },
                                                { 80, 180, true },
                                                { 80, 272, true } } };
        int id = 0;
        for ( const Case& c : cases )
        {
            ++id;
            const float w = static_cast<float>( c.w );
            const float h = static_cast<float>( c.h );
            TrajList cam {};
            cam.push( TrackState { id, TRACK_CONF, 200.0f + w * 0.5f, 100.0f + h * 0.5f, 0.0f, 0.0f, w, h, 3, 0,
                                   static_cast<uint32_t>( id ), h } );
            tab.sync_cam( 0, cam, 100000 * id );
            ReidCropReq req {};
            CHECK( t, tab.select_crops( 0, cam, { 0, 640, 0, 640 }, 640, 640, 128, 256, &req, 1 ) == 1 );
            CHECK( t, req.seed_ok == c.seed_ok );
        }

        // Unseeded misses never mint a new GID even after 6 consecutive crops.
        tab.reset();
        TrajList cam0 = one_track( 1 );
        tab.sync_cam( 0, cam0, 100000 );
        for ( int i = 0; i < 6; ++i )
        {
            ReidDecision d {};
            CHECK( t, !tab.apply_result( unseeded( make_res( 0, 1, 1, 100000 + 10000 * i, 1.0f, 0.0f ) ), &d ) );
            CHECK( t, d.decision == ReidDecisionKind::UnboundPending && d.global_id == 0 );
        }
        CHECK( t, tab.active_global_count() == 0 );
        CHECK( t, tab.probe_pool_used() == 0 );

        // Seed G1 = [1, 0, 0] on cam 0, then match it from cam 1 with a seed_ok == false crop at [0.7, 0.714, 0].
        // It must bind (UnboundMatch) without storing a cam-1 prototype (so G1 stays provisional 8 s TTL and
        // [0.7, 0.714, 0] still scores ~0.70 rather than 1.0).
        CHECK( t, show_new( tab, 0, 2, 200000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 210000 );
        TrajList cam1 = one_track( 3 );
        tab.sync_cam( 1, cam1, 220000 );
        ReidDecision matched {};
        CHECK( t, tab.apply_result( unseeded( make_res( 1, 3, 3, 220000, 0.7f, 0.714f ) ), &matched ) );
        CHECK( t, matched.decision == ReidDecisionKind::UnboundMatch && matched.global_id == 1 );
        ReidDecision check_keep {};
        CHECK( t, !tab.apply_result( unseeded( make_res( 1, 3, 3, 230000, 0.7f, 0.714f ) ), &check_keep ) );
        CHECK( t, check_keep.decision == ReidDecisionKind::BoundKeep );
        CHECK_NEAR( t, check_keep.cur_sim, 0.7f, 5e-3f );
        // Same-cam unseeded match binds on 1 crop even below sim_thr + 0.12 (0.65 >= 0.62) without updating protos.
        leave( tab, 1, 240000 );
        TrajList cam0b = one_track( 4 );
        tab.sync_cam( 0, cam0b, 250000 );
        const std::array<float, 2> v65 = sim_to_x( 0.65f );
        ReidDecision sc_match {};
        CHECK( t, tab.apply_result( unseeded( make_res( 0, 4, 4, 250000, v65[0], v65[1] ) ), &sc_match ) );
        CHECK( t, sc_match.decision == ReidDecisionKind::UnboundMatch && sc_match.global_id == 1 );
        leave( tab, 0, 260000 );
        // Still single-cam with 1 sample -> expires at > 8 s.
        leave( tab, 0, 260000 + 9LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 0 );
    }

    // probe_pool_ lifecycle: pooling across UnboundPending -> L2-normalized seeding on 3rd hit -> retention across
    // UnboundNew -> release on UnboundMatch, BoundKeep once multi-cam, track death, reset(), and full-pool fallback.
    void check_probe_pool_lifecycle( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        // 1. Accumulate 3 crops whose normalized sum is [1, 0, 0]: [0.8, 0.6, 0] + [0.8, -0.6, 0] + [1, 0, 0].
        TrajList cam0 = one_track( 1 );
        tab.sync_cam( 0, cam0, 100000 );
        CHECK( t, decide( tab, 0, 1, 100000, 0.8f, 0.6f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == 1 );
        CHECK( t, decide( tab, 0, 1, 110000, 0.8f, -0.6f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == 1 );
        const ReidDecision born = decide( tab, 0, 1, 120000, 0.8f, 0.0f );
        CHECK( t, born.decision == ReidDecisionKind::UnboundNew && born.global_id == 1 );
        CHECK( t, tab.probe_pool_used() == 1 );  // retained across UnboundNew for single-cam clone merge
        // Seeded prototype is the L2-normalized pooled sum [1, 0, 0].
        CHECK_NEAR( t, decide( tab, 0, 1, 130000, 1.0f, 0.0f ).cur_sim, 1.0f, 1e-3f );

        // 2. Second camera binds (UnboundMatch releases cam1's slot) and adds a cam-1 prototype; next BoundKeep on
        // cam0 sees has_other_cam_proto == true and releases cam0's pool slot too.
        CHECK( t, show_on( tab, 1, 2, 140000, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundMatch );
        CHECK( t, tab.probe_pool_used() == 1 );  // cam1 released, cam0 still held until next cam0 result
        CHECK( t, decide( tab, 0, 1, 150000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, tab.probe_pool_used() == 0 );  // released now that G1 is multi-cam

        // 3. Track disappearance in sync_cam releases its pool slot.
        tab.reset();
        CHECK( t, show_on( tab, 0, 1, 200000, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == 1 );
        leave( tab, 0, 210000 );
        CHECK( t, tab.probe_pool_used() == 0 );

        // 4. reset() releases all slots.
        CHECK( t, show_on( tab, 0, 1, 220000, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == 1 );
        tab.reset();
        CHECK( t, tab.probe_pool_used() == 0 );

        // 5. Pool exhaustion (all 16 slots occupied on cam 0): a 17th track on cam 1 falls back to unpooled scoring
        // without crashing, mints a new GID on 3 hits, and frees cleanly once cam 0 tracks leave.
        TrajList full_cam0 {};
        for ( int i = 0; i < reid_cfg::kProbePoolCap; ++i )
            full_cam0.push( TrackState { i + 1, TRACK_CONF, 100.0f + 40.0f * static_cast<float>( i ), 300.0f, 0.0f, 0.0f,
                                         80.0f, 180.0f, 3, 0, static_cast<uint32_t>( i + 1 ), 180.0f } );
        tab.sync_cam( 0, full_cam0, 300000 );
        for ( int i = 0; i < reid_cfg::kProbePoolCap; ++i )
            CHECK( t, decide( tab, 0, i + 1, 300000, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == reid_cfg::kProbePoolCap );

        // 17th track on cam 1 gets no pool slot, still mints GID 1 after kNewConfirmHits unpooled crops.
        const ReidDecision unpooled = show_new( tab, 1, 99, 310000, 0.0f, 1.0f );
        CHECK( t, unpooled.decision == ReidDecisionKind::UnboundNew && unpooled.global_id == 1 );
        CHECK( t, tab.probe_pool_used() == reid_cfg::kProbePoolCap );
        leave( tab, 0, 320000 );
        CHECK( t, tab.probe_pool_used() == 0 );
        // Now that the pool has free slots, cam 1's single-cam bound track acquires a slot on its next seed_ok crop.
        CHECK( t, decide( tab, 1, 99, 330000, 0.0f, 1.0f ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, tab.probe_pool_used() == 1 );

        // 6. Full pool, no livelock: a 17th seed-quality track (cam 2) matching the cam-1-only G1 in
        // [xcam_thr, xcam_thr + 0.12) cannot pool two crops, so it confirms on two consecutive hits instead.
        tab.reset();
        tab.sync_cam( 0, full_cam0, 400000 );
        for ( int i = 0; i < reid_cfg::kProbePoolCap; ++i )
            CHECK( t, decide( tab, 0, i + 1, 400000, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == reid_cfg::kProbePoolCap );
        CHECK( t, show_new( tab, 1, 99, 410000, 0.0f, 1.0f ).global_id == 1 );
        const std::array<float, 2> v45 = sim_to_x( 0.45f );  // similarity 0.45 to [0, 1, 0] when swapped
        const ReidDecision hit1 = show_on( tab, 2, 50, 420000, v45[1], v45[0] );
        CHECK( t, hit1.decision == ReidDecisionKind::UnboundPending && hit1.global_id == 0 );
        const ReidDecision hit2 = decide( tab, 2, 50, 430000, v45[1], v45[0] );
        CHECK( t, hit2.decision == ReidDecisionKind::UnboundMatch && hit2.global_id == 1 );
        CHECK( t, tab.probe_pool_used() == reid_cfg::kProbePoolCap );
    }

    // Same-camera veto: G1 ([1, 0, 0] on cam 0, A = [0.6, -0.3, 0.742] on cam 1) is a cross-camera candidate of the
    // cam-0 probe P = [0.1, 0, 0.995] (0.80 to A), but its own cam-0 prototype scores 0.10 < 0.30: (a) P never binds
    // to G1; (b) G1 still ranks, so with G2 (Q = [0, 0.55, 0.835], cam 1 only, 0.83 to P) on top it stays the xc
    // runner-up within kCrossCamMargin (0.03) and keeps the bind to G2 ambiguous.
    void check_same_cam_veto( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        fresh_gallery_of_one( tab, 0.62f );
        const ReidDecision g1_cam1 = show_on( tab, 1, 2, 120000, 0.6f, -0.3f, 0.742f );  // 0.60 >= 0.54: one crop
        CHECK( t, g1_cam1.decision == ReidDecisionKind::UnboundMatch && g1_cam1.global_id == 1 );
        leave( tab, 1, 130000 );

        // (a) 0.80 cross-camera (>= 0.42 + 0.12) would bind on one crop; the veto makes it a miss.
        const ReidDecision vetoed = show_on( tab, 0, 3, 140000, 0.1f, 0.0f, 0.995f );
        CHECK( t, vetoed.decision == ReidDecisionKind::UnboundPending && vetoed.global_id == 0 );
        CHECK( t, vetoed.best_gid == 1 );
        CHECK_NEAR( t, vetoed.best_sim, 0.80f, 5e-3f );
        leave( tab, 0, 150000 );

        // G2 on cam 1: 0.46 to G1's cam-1 prototype (< sim_thr), 0 to its cam-0 one, so a new id.
        CHECK( t, show_new( tab, 1, 4, 160000, 0.0f, 0.55f, 0.835f ).global_id == 2 );
        leave( tab, 1, 170000 );
        // (b) G2 is the xc best (0.83), the vetoed G1 the runner-up (0.80): ambiguous, no bind.
        const ReidDecision amb = show_on( tab, 0, 5, 180000, 0.1f, 0.0f, 0.995f );
        CHECK( t, amb.decision == ReidDecisionKind::UnboundAmbiguous && amb.global_id == 0 );
        CHECK( t, amb.best_gid == 2 );
        CHECK_NEAR( t, amb.second_sim, 0.80f, 5e-3f );
    }

    // A young slot (< 3 samples) seeds a pose down to xcam_thr, but a seed-quality foreign crop below it (a crossing
    // swap that does not switch) never becomes a prototype.
    void check_young_slot_floor( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 = one_track( 1 );
        tab.sync_cam( 0, cam0, 100000 );
        CHECK( t, decide_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );  // samples == 1
        const std::array<float, 2> v15 = sim_to_x( 0.15f );
        const ReidDecision outlier = decide( tab, 0, 1, 110000, v15[0], v15[1] );
        CHECK( t, outlier.decision == ReidDecisionKind::BoundKeep && outlier.global_id == 1 );
        CHECK_NEAR( t, outlier.cur_sim, 0.15f, 1e-3f );
        // Not absorbed: the outlier still scores ~0.15, not 1.0.
        CHECK_NEAR( t, decide( tab, 0, 1, 120000, v15[0], v15[1] ).cur_sim, 0.15f, 1e-3f );
        // A pose shift at 0.50 (>= xcam_thr 0.42) does seed the young slot.
        const std::array<float, 2> v50 = sim_to_x( 0.50f );
        CHECK_NEAR( t, decide( tab, 0, 1, 130000, v50[0], -v50[1] ).cur_sim, 0.50f, 1e-3f );
        CHECK_NEAR( t, decide( tab, 0, 1, 140000, v50[0], -v50[1] ).cur_sim, 1.0f, 1e-3f );
    }

    // Crops that are not seed-quality never count as pooled evidence: an unbound cam-1 track holding two pooled crops
    // still waits on an unseeded crop in [xcam_thr, xcam_thr + 0.12), and a fresh track without a probe slot does not
    // confirm a cross-camera bind on two such crops either.
    void check_unseeded_pooled_gate( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        const std::array<float, 2> v45 = sim_to_x( 0.45f );

        // pb.count == 2 from two unmatched seed-quality crops (a third would mint), then one unseeded 0.45 crop.
        fresh_gallery_of_one( tab, 0.62f );
        CHECK( t, show_on( tab, 1, 2, 120000, 0.0f, 1.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, decide( tab, 1, 2, 130000, 0.0f, 1.0f ).decision == ReidDecisionKind::UnboundPending );
        CHECK( t, tab.probe_pool_used() == 1 );
        ReidDecision weak {};
        CHECK( t, !tab.apply_result( unseeded( make_res( 1, 2, 2, 140000, v45[0], v45[1] ) ), &weak ) );
        CHECK( t, weak.decision == ReidDecisionKind::UnboundPending && weak.global_id == 0 );
        CHECK_NEAR( t, weak.best_sim, 0.45f, 1e-3f );

        // A fresh track (never seed-quality: no probe slot) stays pending on two consecutive unseeded 0.45 crops.
        fresh_gallery_of_one( tab, 0.62f );
        TrajList cam1 = one_track( 3 );
        tab.sync_cam( 1, cam1, 120000 );
        for ( int i = 0; i < 2; ++i )
        {
            ReidDecision d {};
            CHECK( t, !tab.apply_result( unseeded( make_res( 1, 3, 3, 120000 + 10000 * i, v45[0], v45[1] ) ), &d ) );
            CHECK( t, d.decision == ReidDecisionKind::UnboundPending && d.global_id == 0 );
        }
        CHECK( t, tab.probe_pool_used() == 0 );
    }

    // Same-camera clone healing: G1 holds cam 1's u1 and cam 0's u0; clone G2 was minted on cam 0 from v0 (0.60 to
    // u0, below sim_thr 0.62). Once its pooled probe clears sim_thr + kSwitchExtra (0.69) on G1's cam 0 prototype, it
    // merges into G1 after two confirmations; a probe that stays in [0.62, 0.69), or a cannot_link pair, does not.
    void check_same_cam_clone_merge( TestRun& t )
    {
        constexpr std::array<float, 3> u0 { 0.8352f, 0.0f, 0.55f };  // 0.55 to u1 = [0, 0, 1]
        constexpr std::array<float, 3> v0 { 0.7184f, 0.6956f, 0.0f };  // 0.60 to u0, 0 to u1
        // G1 minted on cam 1 from u1, then bound on cam 0 by one strong crop u0 (0.55 >= xcam_thr + 0.12), which seeds u0.
        const auto seed_g1 = [&]( GlobalTrackTable& tab ) {
            CHECK( t, show_new( tab, 1, 1, 100000, 0.0f, 0.0f, 1.0f ).global_id == 1 );
            const ReidDecision bound = show_on( tab, 0, 2, 110000, u0[0], u0[1], u0[2] );
            CHECK( t, bound.decision == ReidDecisionKind::UnboundMatch && bound.global_id == 1 );
            leave( tab, 0, 120000 );
            CHECK( t, show_new( tab, 0, 3, 130000, v0[0], v0[1], v0[2] ).global_id == 2 );
        };
        GlobalTrackTable tab( 0.62f );
        seed_g1( tab );
        // Raw cur_sim 0.60 >= 0.57 keeps BoundSwitch out; the pooled probe (3 x v0 + u0) scores ~0.76 on u0.
        const ReidDecision hit1 = decide( tab, 0, 3, 140000, u0[0], u0[1], u0[2] );
        CHECK( t, hit1.decision == ReidDecisionKind::BoundPending && hit1.global_id == 2 );
        const ReidDecision hit2 = decide( tab, 0, 3, 150000, u0[0], u0[1], u0[2] );
        CHECK( t, hit2.decision == ReidDecisionKind::BoundMerge && hit2.global_id == 1 );
        CHECK( t, tab.active_global_count() == 1 );

        // (a) w = 0.75 v0 + 0.25 u0: the pooled probe scores ~0.64, then ~0.67 on u0, never 0.69.
        tab.reset();
        seed_g1( tab );
        for ( const int64_t ts : { 140000, 150000, 160000 } )
            CHECK( t, decide( tab, 0, 3, ts, 0.7476f, 0.5217f, 0.1375f ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, tab.active_global_count() == 2 );

        // (b) G2 was minted while G1's track lived on cam 0 too: the cannot_link pair never merges.
        tab.reset();
        CHECK( t, show_new( tab, 1, 1, 100000, 0.0f, 0.0f, 1.0f ).global_id == 1 );
        TrajList both = one_track( 2 );
        both.push( one_track( 3 ).d[0] );
        tab.sync_cam( 0, both, 110000 );
        CHECK( t, decide( tab, 0, 2, 110000, u0[0], u0[1], u0[2] ).global_id == 1 );
        CHECK( t, decide_new( tab, 0, 3, 120000, v0[0], v0[1], v0[2] ).global_id == 2 );
        TrajList stay = one_track( 3 );
        tab.sync_cam( 0, stay, 130000 );
        for ( const int64_t ts : { 140000, 150000, 160000 } )
            CHECK( t, decide( tab, 0, 3, ts, u0[0], u0[1], u0[2] ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, tab.active_global_count() == 2 );
    }

    // Guarded first-on-cam seeding: a seasoned (>= 3 samples) cam 1 identity bound on cam 0 by a crop that was not
    // seed-quality takes its first cam 0 prototype from a seed-quality crop in [xcam_thr 0.36, sim_thr 0.56) -- only
    // as the uncontested best match (margin >= kCrossCamMargin over the runner-up).
    void check_first_on_cam_proto_seeding( TestRun& t )
    {
        // G1 = [1, 0, 0] seasoned on cam 1 (with_g2: G2 = [0, 1, 0] there too), bound on cam 0 by an unseeded 0.50 crop.
        const auto bind_g1 = [&]( GlobalTrackTable& tab, bool with_g2 ) {
            CHECK( t, show_new( tab, 1, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
            CHECK( t, decide( tab, 1, 1, 110000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundKeep );
            CHECK( t, decide( tab, 1, 1, 120000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundKeep );
            if ( with_g2 )
                CHECK( t, show_new( tab, 1, 3, 130000, 0.0f, 1.0f ).global_id == 2 );
            TrajList cam0 = one_track( 2 );
            tab.sync_cam( 0, cam0, 140000 );
            ReidDecision d {};
            CHECK( t, tab.apply_result( unseeded( make_res( 0, 2, 2, 140000, 0.5f, 0.0f, 0.866f ) ), &d ) );
            CHECK( t, d.decision == ReidDecisionKind::UnboundMatch && d.global_id == 1 );
        };
        GlobalTrackTable tab( 0.56f );
        bind_g1( tab, false );
        const ReidDecision seed = decide( tab, 0, 2, 150000, 0.45f, 0.0f, 0.893f );
        CHECK( t, seed.decision == ReidDecisionKind::BoundKeep && seed.global_id == 1 );
        CHECK_NEAR( t, seed.cur_sim, 0.45f, 1e-3f );
        CHECK_NEAR( t, decide( tab, 0, 2, 160000, 0.45f, 0.0f, 0.893f ).cur_sim, 1.0f, 1e-3f );  // absorbed on cam 0
        // Two cameras' prototypes: 45 s TTL, so G1 is still there after 25 s inactive (one camera's 20 s would drop it).
        leave( tab, 0, 170000 );
        leave( tab, 1, 170000 );
        const ReidDecision back = show_on( tab, 0, 4, 170000 + 25LL * 1000 * 1000, 0.45f, 0.0f, 0.893f );
        CHECK( t, back.decision == ReidDecisionKind::UnboundMatch && back.global_id == 1 );

        // Contested: margin 0.45 - 0.42 = 0.03 < 0.06, or G2 (0.50) ranks above G1 (0.45): no cam 0 prototype.
        constexpr std::array<std::array<float, 3>, 2> contested { { { 0.45f, 0.42f, 0.788f }, { 0.45f, 0.50f, 0.740f } } };
        for ( const std::array<float, 3>& v : contested )
        {
            tab.reset();
            bind_g1( tab, true );
            const ReidDecision d = decide( tab, 0, 2, 150000, v[0], v[1], v[2] );
            CHECK( t, d.decision == ReidDecisionKind::BoundKeep && d.global_id == 1 );
            CHECK_NEAR( t, decide( tab, 0, 2, 160000, v[0], v[1], v[2] ).cur_sim, 0.45f, 1e-3f );  // not absorbed
        }
    }

    // Q1.14 prototype storage keeps cosine similarity within 1e-3 of float32 across 512 dimensions.
    void check_q14_accuracy( TestRun& t )
    {
        constexpr int dim = reid_cfg::kReidDimMax;
        std::array<float, dim> a {};
        std::array<float, dim> b {};
        std::array<float, dim> c {};
        for ( int i = 0; i < dim; ++i )
        {
            const float x = static_cast<float>( i + 1 );
            a[i] = std::sin( x * 0.17f );
            b[i] = std::cos( x * 0.13f );
            c[i] = 0.6f * a[i] - 0.8f * b[i];
        }
        CHECK( t, l2_normalize( a.data(), dim ) );
        CHECK( t, l2_normalize( b.data(), dim ) );
        CHECK( t, l2_normalize( c.data(), dim ) );

        std::array<int16_t, dim> qa {};
        std::array<int16_t, dim> qb {};
        std::array<int16_t, dim> qc {};
        quantize_q14( a.data(), qa.data(), dim );
        quantize_q14( b.data(), qb.data(), dim );
        quantize_q14( c.data(), qc.data(), dim );

        CHECK_NEAR( t, dot_q14( a.data(), qa.data(), dim ), dot_feature( a.data(), a.data(), dim ), 1e-3f );
        CHECK_NEAR( t, dot_q14( a.data(), qb.data(), dim ), dot_feature( a.data(), b.data(), dim ), 1e-3f );
        CHECK_NEAR( t, dot_q14( a.data(), qc.data(), dim ), dot_feature( a.data(), c.data(), dim ), 1e-3f );
        CHECK_NEAR( t, dot_q14( b.data(), qc.data(), dim ), dot_feature( b.data(), c.data(), dim ), 1e-3f );

        // ema_update_q14 matches float32 0.80 * old + 0.20 * new + L2 normalize within 1e-3.
        std::array<float, dim> ref {};
        for ( int i = 0; i < dim; ++i )
            ref[i] = 0.80f * a[i] + 0.20f * b[i];
        CHECK( t, l2_normalize( ref.data(), dim ) );
        CHECK( t, ema_update_q14( qa.data(), b.data(), dim ) );
        CHECK_NEAR( t, dot_q14( ref.data(), qa.data(), dim ), 1.0f, 1e-3f );
        CHECK_NEAR( t, dot_q14( c.data(), qa.data(), dim ), dot_feature( c.data(), ref.data(), dim ), 1e-3f );
    }

}  // namespace

void test_global_track( TestRun& t )
{
    check_saturation( t );
    check_bound_switch_extra_margin( t );
    // 1. Person seen on cam 0, then matched across to cam 1 -> shared global_id.
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        apply_new( tab, make_res( 0, 1, 1, 100000, 1.0f, 0.0f ) );
        tab.sync_cam( 0, cam0, 140000 );
        CHECK( t, cam0.d[0].global_id == 1 );

        TrajList cam1 {};
        cam1.push( TrackState { 5, TRACK_CONF, 400.0f, 320.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 10, 180.0f } );
        tab.sync_cam( 1, cam1, 150000 );
        tab.apply_result( make_res( 1, 5, 10, 150000, 0.96f, 0.28f ) );
        tab.sync_cam( 1, cam1, 190000 );
        CHECK( t, cam1.d[0].global_id == 1 );

        // Short drop & respawn on cam 0: old local binding clears cleanly on disappearance
        // so the respawned local track re-attaches to global_id == 1.
        TrajList empty0 {};
        tab.sync_cam( 0, empty0, 200000 );
        TrajList respawn0 {};
        respawn0.push( TrackState { 2, TRACK_CONF, 310.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 0, respawn0, 240000 );
        tab.apply_result( make_res( 0, 2, 2, 240000, 0.98f, 0.20f ) );
        tab.sync_cam( 0, respawn0, 280000 );
        CHECK( t, respawn0.d[0].global_id == 1 );
    }

    // 2. Collision guard on the same camera: two simultaneous live tracks on cam 0
    // with similar appearance cannot take the same global_id.
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 150.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        cam0.push( TrackState { 2, TRACK_CONF, 500.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        apply_new( tab, make_res( 0, 1, 1, 100000, 1.0f, 0.0f ) );
        apply_new( tab, make_res( 0, 2, 2, 100000, 1.0f, 0.0f ) );
        tab.sync_cam( 0, cam0, 140000 );
        CHECK( t, cam0.d[0].global_id == 1 && cam0.d[1].global_id == 2 );
    }

    // 3. Switch hysteresis: requires 2 consecutive higher-margin matches to switch global_id.
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 200.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        cam0.push( TrackState { 2, TRACK_CONF, 700.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 2, 180.0f } );
        tab.sync_cam( 0, cam0, 100000 );
        apply_new( tab, make_res( 0, 1, 1, 100000, 1.0f, 0.0f ) );
        apply_new( tab, make_res( 0, 2, 2, 100000, 0.0f, 1.0f ) );
        TrajList empty0 {};
        tab.sync_cam( 0, empty0, 120000 );  // deactivate cam0 bindings while keeping gallery alive

        TrajList cam1 {};
        cam1.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 1, cam1, 200000 );
        tab.apply_result( make_res( 1, 1, 1, 200000, 0.90f, 0.44f ) );  // binds to global 1
        tab.sync_cam( 1, cam1, 210000 );
        CHECK( t, cam1.d[0].global_id == 1 );

        // 1st contradictory observation matching global 2 does NOT switch immediately.
        tab.apply_result( make_res( 1, 1, 1, 250000, 0.0f, 1.0f ) );
        tab.sync_cam( 1, cam1, 260000 );
        CHECK( t, cam1.d[0].global_id == 1 );

        // Contradictory observation BELOW sim_thr does NOT switch even if > cur_sim + 0.07.
        tab.apply_result( make_res( 1, 1, 1, 240000, 0.30f, 0.40f, 0.86f ) );
        tab.apply_result( make_res( 1, 1, 1, 245000, 0.30f, 0.40f, 0.86f ) );
        tab.sync_cam( 1, cam1, 246000 );
        CHECK( t, cam1.d[0].global_id == 1 );

        // 1st strong observation matching global 2 (>= sim_thr) does NOT switch immediately.
        tab.apply_result( make_res( 1, 1, 1, 250000, 0.0f, 1.0f ) );
        tab.sync_cam( 1, cam1, 260000 );
        CHECK( t, cam1.d[0].global_id == 1 );

        // 2nd consecutive observation matching global 2 triggers the switch and returns true.
        CHECK( t, tab.apply_result( make_res( 1, 1, 1, 300000, 0.0f, 1.0f ) ) );
        tab.sync_cam( 1, cam1, 310000 );
        CHECK( t, cam1.d[0].global_id == 2 );
    }

    // 4. 3-tier gallery TTL (8 s provisional, 20 s single-cam, 45 s multi-cam) + tiny crop filtering.
    {
        GlobalTrackTable tab( 0.62f );
        // Tier 1: provisional single-cam (1 sample) -> 8 s.
        TrajList cam0 = one_track( 1 );
        tab.sync_cam( 0, cam0, 1000000 );
        apply_new( tab, make_res( 0, 1, 1, 1000000, 1.0f, 0.0f ) );
        CHECK( t, tab.active_global_count() == 1 );
        TrajList empty {};
        tab.sync_cam( 0, empty, 1000000 );
        tab.sync_cam( 0, empty, 1000000 + 7LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 1 );
        tab.sync_cam( 0, empty, 1000000 + 9LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 0 );

        // Tier 2: seasoned single-cam (>= 3 samples) -> 20 s.
        tab.reset();
        tab.sync_cam( 0, cam0, 1000000 );
        apply_new( tab, make_res( 0, 1, 1, 1000000, 1.0f, 0.0f ) );
        tab.apply_result( make_res( 0, 1, 1, 1010000, 1.0f, 0.0f ) );
        tab.apply_result( make_res( 0, 1, 1, 1020000, 1.0f, 0.0f ) );
        tab.sync_cam( 0, empty, 1030000 );
        tab.sync_cam( 0, empty, 1000000 + 19LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 1 );
        tab.sync_cam( 0, empty, 1000000 + 21LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 0 );

        // Tier 3: multi-cam (2 distinct proto cameras, even with samples == 2) -> 45 s.
        tab.reset();
        tab.sync_cam( 0, cam0, 1000000 );
        apply_new( tab, make_res( 0, 1, 1, 1000000, 1.0f, 0.0f ) );
        TrajList cam1 = one_track( 2 );
        tab.sync_cam( 1, cam1, 1000000 );
        tab.apply_result( make_res( 1, 2, 2, 1000000, 1.0f, 0.0f ) );
        tab.sync_cam( 0, empty, 1000000 );
        tab.sync_cam( 1, empty, 1000000 );
        tab.sync_cam( 0, empty, 1000000 + 44LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 1 );
        tab.sync_cam( 0, empty, 1000000 + 46LL * 1000 * 1000 );
        CHECK( t, tab.active_global_count() == 0 );

        // Tiny crop (below the 40x112 quality gate in tensor coords) is skipped cleanly.
        TrajList tiny {};
        tiny.push( TrackState { 7, TRACK_CONF, 100.0f, 100.0f, 0.0f, 0.0f, 10.0f, 20.0f, 3, 0, 1, 20.0f } );
        tab.sync_cam( 0, tiny, 2000000 );
        ReidCropReq reqs[2] {};
        CHECK( t, tab.select_crops( 0, tiny, { 0, 640, 80, 480 }, 1280, 720, 128, 256, reqs, 2 ) == 0 );
    }
    check_ch9_reid_gating( t );
    check_m2_disconnect_cleanup( t );

    check_last_seen_monotonic( t );
    check_select_crops_priority( t );
    check_refresh_global_ids_dead_track( t );
    check_non_finite_feature( t );
    check_decision_names( t );
    check_decision_new_and_rejects( t );
    check_decision_match_and_switch( t );
    check_crop_quality_gate( t );
    check_multi_prototype( t );
    check_clone_merge( t );
    check_clone_merge_margin( t );
    check_merge_waits_for_other_cam( t );
    check_weak_cur_switches_not_merges( t );
    check_switch_evicts_nascent( t );
    check_cannot_link_and_eviction( t );
    check_cross_cam_threshold( t );
    check_new_id_confirm_hits( t );
    check_pending_aborted_by_match( t );
    check_pending_reset_on_ambiguous( t );
    check_unbound_retry_backoff( t );
    check_seed_ok_gating( t );
    check_probe_pool_lifecycle( t );
    check_same_cam_veto( t );
    check_young_slot_floor( t );
    check_unseeded_pooled_gate( t );
    check_same_cam_clone_merge( t );
    check_first_on_cam_proto_seeding( t );
    check_q14_accuracy( t );
    check_reid_embedding_types( t );
    check_reid_embedding_errors( t );
}
