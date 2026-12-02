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

        TrajList empty {};
        tab.sync_cam( 0, empty, 200000 );
        tab.sync_cam( 0, empty, 200000 + 46LL * 1000 * 1000 );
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
        CHECK_NEAR( t, d.best_sim, 0.96f, 1e-3f );
        CHECK_NEAR( t, d.second_sim, 0.28f, 1e-3f );
        CHECK( t, d.cur_sim == -2.0f && d.frame == 12 && d.crop_w == 48 && d.crop_h == 100 );

        CHECK( t, !step( make_res( 1, 3, 3, 230000, 1.0f, 0.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundKeep && d.global_id == 1 && d.best_gid == 1 );
        CHECK( t, d.cur_sim > 0.99f && d.best_sim == d.cur_sim );
        CHECK_NEAR( t, d.second_sim, 0.0f, 1e-3f );

        CHECK( t, !step( make_res( 1, 3, 3, 240000, 0.0f, 1.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundPending && d.global_id == 1 && d.best_gid == 2 );
        CHECK_NEAR( t, d.best_sim, 1.0f, 1e-3f );
        CHECK( t, d.cur_sim < 0.3f && d.second_sim == d.cur_sim );

        CHECK( t, step( make_res( 1, 3, 3, 250000, 0.0f, 1.0f ) ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundSwitch && d.global_id == 2 && d.best_gid == 2 );
        CHECK( t, d.cur_sim < 0.3f );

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

    // Each camera keeps its own appearance of one identity: two prototypes per camera, four in all.
    void check_multi_prototype( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        CHECK( t, show_on( tab, 1, 2, 110000, 0.6f, 0.8f ).decision == ReidDecisionKind::UnboundMatch );
        CHECK_NEAR( t, decide( tab, 0, 1, 120000, 1.0f, 0.0f ).cur_sim, 1.0f, 1e-5f );
        CHECK_NEAR( t, decide( tab, 1, 2, 130000, 0.6f, 0.8f ).cur_sim, 1.0f, 1e-5f );

        // A second view per camera (similarity 0.8 to the first) gets its own prototype.
        CHECK_NEAR( t, decide( tab, 0, 1, 140000, 0.8f, 0.0f, 0.6f ).cur_sim, 0.8f, 1e-5f );
        CHECK_NEAR( t, decide( tab, 1, 2, 150000, 0.48f, 0.64f, 0.6f ).cur_sim, 0.8f, 1e-5f );
        // Re-seeing three of the four leaves cam 0's second view the least sampled.
        CHECK_NEAR( t, decide( tab, 0, 1, 160000, 1.0f, 0.0f ).cur_sim, 1.0f, 1e-5f );
        CHECK_NEAR( t, decide( tab, 1, 2, 170000, 0.6f, 0.8f ).cur_sim, 1.0f, 1e-5f );
        CHECK_NEAR( t, decide( tab, 1, 2, 180000, 0.48f, 0.64f, 0.6f ).cur_sim, 1.0f, 1e-5f );

        // A third camera finds all four slots taken: that least sampled prototype makes room.
        CHECK( t, show_on( tab, 2, 3, 190000, 1.0f, 0.0f ).decision == ReidDecisionKind::UnboundMatch );
        CHECK_NEAR( t, decide( tab, 2, 3, 200000, 1.0f, 0.0f ).cur_sim, 1.0f, 1e-5f );
        CHECK_NEAR( t, decide( tab, 0, 1, 210000, 0.8f, 0.0f, 0.6f ).cur_sim, 0.8f, 1e-5f );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // The 2-cam lock-in: a clone born on cam 1 scores itself higher than the original, and still
    // merges into the older id after two confirmations in a row.
    void check_clone_merge( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        CHECK( t, show_new( tab, 1, 2, 120000, 0.4f, 0.9165f ).global_id == 2 );

        const ReidDecision first = decide( tab, 1, 2, 130000, 0.75f, 0.66f );
        CHECK( t, first.decision == ReidDecisionKind::BoundPending && first.global_id == 2 );
        CHECK( t, first.best_gid == 2 && first.cur_sim > 0.90f && first.second_sim >= 0.72f );
        // An observation without the candidate restarts the count.
        CHECK( t, decide( tab, 1, 2, 140000, 0.4f, 0.9165f ).decision == ReidDecisionKind::BoundKeep );
        CHECK( t, decide( tab, 1, 2, 150000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundPending );
        ReidDecision d {};
        CHECK( t, tab.apply_result( make_res( 1, 2, 2, 160000, 0.75f, 0.66f ), &d ) );
        CHECK( t, d.decision == ReidDecisionKind::BoundMerge && d.global_id == 1 && d.best_gid == 2 );
        CHECK( t, tab.active_global_count() == 1 );
        TrajList cam1 = one_track( 2 );
        tab.sync_cam( 1, cam1, 170000 );
        CHECK( t, cam1.d[0].global_id == 1 );
        // The clone's view moved along: id 1 alone scored 0.4 against it before.
        CHECK( t, decide( tab, 1, 2, 180000, 0.4f, 0.9165f ).cur_sim > 0.98f );
    }

    // A track still bound on another camera does not merge, and switch confirmations do not count
    // towards a merge.
    void check_merge_waits_for_other_cam( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        CHECK( t, show_new( tab, 1, 2, 120000, 0.4f, 0.9165f ).global_id == 2 );
        CHECK( t, show_on( tab, 2, 3, 130000, 0.4f, 0.9165f ).global_id == 2 );
        CHECK( t, decide( tab, 1, 2, 140000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundPending );  // switch, 1 of 2
        leave( tab, 2, 150000 );
        CHECK( t, decide( tab, 1, 2, 160000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundPending );  // merge, 1 of 2
        CHECK( t, decide( tab, 1, 2, 170000, 0.75f, 0.66f ).decision == ReidDecisionKind::BoundMerge );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // A tracker ID switch: the track no longer resembles its slot. It switches to the older id; no
    // prototype is copied and the slot it left stays.
    void check_weak_cur_switches_not_merges( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        CHECK( t, show_new( tab, 1, 2, 120000, 0.0f, 1.0f ).global_id == 2 );
        CHECK( t, decide( tab, 1, 2, 130000, 1.0f, 0.0f ).decision == ReidDecisionKind::BoundPending );
        const ReidDecision d = decide( tab, 1, 2, 140000, 1.0f, 0.0f );
        CHECK( t, d.decision == ReidDecisionKind::BoundSwitch && d.global_id == 1 );
        CHECK( t, tab.active_global_count() == 2 );
        CHECK( t, decide( tab, 1, 2, 150000, 0.0f, 1.0f ).cur_sim < 0.01f );  // id 1 did not get [0, 1]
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

        // Id 1 expires; the next identity reuses its slot and has never been seen with id 2.
        const int64_t late = 47LL * 1000 * 1000;
        TrajList stay = one_track( 2 );
        tab.sync_cam( 0, stay, late );
        CHECK( t, tab.active_global_count() == 1 );
        const ReidDecision born = show_new( tab, 1, 3, late, 0.35f, 0.4f, 0.847f );
        CHECK( t, born.decision == ReidDecisionKind::UnboundNew && born.global_id == 3 );
        CHECK( t, decide( tab, 1, 3, late + 10000, 0.55f, 0.68f, 0.485f ).decision == ReidDecisionKind::BoundPending );
        const ReidDecision merged = decide( tab, 1, 3, late + 20000, 0.55f, 0.68f, 0.485f );
        CHECK( t, merged.decision == ReidDecisionKind::BoundMerge && merged.global_id == 2 );
        CHECK( t, tab.active_global_count() == 1 );
    }

    // The first match from a camera without a prototype needs less: 0.62 - 0.10 with one candidate,
    // 0.62 - 0.08 with more.
    void check_cross_cam_threshold( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        const ReidDecision cross = show_on( tab, 1, 2, 120000, 0.53f, 0.848f );
        CHECK( t, cross.decision == ReidDecisionKind::UnboundMatch && cross.global_id == 1 );
        CHECK_NEAR( t, cross.best_sim, 0.53f, 1e-3f );

        tab.reset();
        CHECK( t, show_new( tab, 0, 1, 100000, 1.0f, 0.0f ).global_id == 1 );
        leave( tab, 0, 110000 );
        const ReidDecision same_p = show_on( tab, 0, 2, 120000, 0.55f, 0.8352f );
        CHECK( t, same_p.decision == ReidDecisionKind::UnboundPending && same_p.global_id == 0 );
        CHECK_NEAR( t, same_p.best_sim, 0.55f, 1e-3f );
        const ReidDecision same = decide( tab, 0, 2, 130000, 0.55f, 0.8352f );
        CHECK( t, same.decision == ReidDecisionKind::UnboundNew && same.global_id == 2 );
        CHECK_NEAR( t, same.best_sim, 0.55f, 1e-3f );

        tab.reset();
        seed_two_ids( tab );
        const ReidDecision two_p = show_on( tab, 1, 3, 130000, 0.53f, 0.2f, 0.824f );
        CHECK( t, two_p.decision == ReidDecisionKind::UnboundPending && two_p.second_sim > 0.19f );
        const ReidDecision two = decide( tab, 1, 3, 140000, 0.53f, 0.2f, 0.824f );
        CHECK( t, two.decision == ReidDecisionKind::UnboundNew && two.second_sim > 0.19f );
    }

    // A bound track switches identity only when the candidate clears sim_thr_ + kSwitchExtra (0.48 + 0.07 = 0.55).
    void check_bound_switch_extra_margin( TestRun& t )
    {
        GlobalTrackTable tab( 0.48f );
        seed_two_ids( tab );
        const ReidDecision bound = show_on( tab, 1, 3, 130000, 1.0f, 0.0f );
        CHECK( t, bound.decision == ReidDecisionKind::UnboundMatch && bound.global_id == 1 );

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

    // Allocating a new global id requires kNewConfirmHits consecutive unmatched crops.
    void check_new_id_confirm_two_hits( TestRun& t )
    {
        GlobalTrackTable tab( 0.62f );
        const ReidDecision first = show_on( tab, 0, 1, 100000, 1.0f, 0.0f );
        CHECK( t, first.decision == ReidDecisionKind::UnboundPending && first.global_id == 0 );
        CHECK( t, tab.active_global_count() == 0 );
        const ReidDecision second = decide( tab, 0, 1, 110000, 1.0f, 0.0f );
        CHECK( t, second.decision == ReidDecisionKind::UnboundNew && second.global_id != 0 );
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

    // An UnboundAmbiguous crop resets pending_new_hits so a new id still needs two consecutive misses.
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

        const ReidDecision born = decide( tab, 1, 3, 230000, 0.0f, 0.0f, 1.0f );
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

    // 4. Stale gallery eviction after 45 s + tiny crop (below the quality gate) filtering.
    {
        GlobalTrackTable tab( 0.62f );
        TrajList cam0 {};
        cam0.push( TrackState { 1, TRACK_CONF, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 180.0f, 3, 0, 1, 180.0f } );
        tab.sync_cam( 0, cam0, 1000000 );
        apply_new( tab, make_res( 0, 1, 1, 1000000, 1.0f, 0.0f ) );
        CHECK( t, tab.active_global_count() == 1 );

        TrajList empty {};
        tab.sync_cam( 0, empty, 1000000 );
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
    check_merge_waits_for_other_cam( t );
    check_weak_cur_switches_not_merges( t );
    check_cannot_link_and_eviction( t );
    check_cross_cam_threshold( t );
    check_new_id_confirm_two_hits( t );
    check_pending_aborted_by_match( t );
    check_pending_reset_on_ambiguous( t );
    check_unbound_retry_backoff( t );
    check_reid_embedding_types( t );
    check_reid_embedding_errors( t );
}
