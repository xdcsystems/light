#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "check.hpp"
#include "core/callout.hpp"
#include "core/glyph_font.hpp"
#include "suites.hpp"

namespace
{
    int overlap_area( const CalloutRect& a, const CalloutRect& b ) noexcept
    {
        const int ox = std::min( a.x1, b.x1 ) - std::max( a.x0, b.x0 );
        const int oy = std::min( a.y1, b.y1 ) - std::max( a.y0, b.y0 );
        return ( ox > 0 && oy > 0 ) ? ( ox * oy ) : 0;
    }

    bool inside_even( const CalloutRect& r, const LbGeom& lb ) noexcept
    {
        const int cl = ( lb.left & ~1 ) + 2;
        const int ct = ( lb.top & ~1 ) + 2;
        const int cr = ( lb.left & ~1 ) + ( lb.w & ~1 ) - 2;
        const int cb = ( lb.top & ~1 ) + ( lb.h & ~1 ) - 2;
        return r.x0 >= cl && r.y0 >= ct && r.x1 <= cr && r.y1 <= cb && r.x1 > r.x0 && r.y1 > r.y0;
    }

    void check_m4_m7_callout_fixes( TestRun& t )
    {
        // [M-7]: odd lb.left projects from lb.left (3) rather than even crop.x0 (2).
        const LbGeom odd { 3, 637, 15, 363 };
        {
            TrajList trajs {};
            trajs.push( TrackState { 1, TRACK_CONF, 20.0f, 100.0f, 0.0f, 0.0f, 40.0f, 80.0f, 2, 0, 1 } );
            CalloutList out {};
            compute_callouts( trajs, odd, 0.5f, 0.5f, { false }, out );
            CHECK( t, out.n == 1 && out.d[0].box.x0 == 3 );
        }
        // [M-7]: NaN/non-positive dimensions are skipped cleanly without crash or UB.
        {
            TrajList trajs {};
            trajs.push( TrackState { 1, TRACK_CONF, std::numeric_limits<float>::quiet_NaN(), 100.0f, 0.0f, 0.0f, 40.0f, 80.0f, 2, 0, 1 } );
            trajs.push( TrackState { 2, TRACK_CONF, 200.0f, 100.0f, 0.0f, 0.0f, 0.0f, 80.0f, 2, 0, 2 } );
            CalloutList out {};
            compute_callouts( trajs, { 0, 640, 140, 360 }, 0.5f, 0.5f, { false }, out );
            CHECK( t, out.n == 0 );
        }
        // [M-4]: (id, gen) hysteresis persists across global_id change, does not cross gen.
        {
            const LbGeom lb { 0, 640, 140, 360 };
            CalloutHistory hist {};
            CalloutList out {};
            TrajList tr1 {};
            tr1.push( TrackState { 1, TRACK_CONF, 1200.0f, 110.0f, 0.0f, 0.0f, 120.0f, 200.0f, 5, 0, 10 } );
            compute_callouts( tr1, lb, 0.5f, 0.5f, { false }, hist, out );
            CHECK( t, out.n == 1 && out.d[0].label.x1 <= out.d[0].box.x0 );  // left side (slot 7)

            TrajList tr2 {};
            tr2.push( TrackState { 1, TRACK_CONF, 640.0f, 110.0f, 0.0f, 0.0f, 100.0f, 200.0f, 5, 7, 10 } );
            compute_callouts( tr2, lb, 0.5f, 0.5f, { false }, hist, out );
            CHECK( t, out.n == 1 && std::string( out.d[0].text ) == "Person #7" );
            CHECK( t, out.d[0].label.x1 <= out.d[0].box.x0 );  // kept left side across global_id change

            TrajList tr3 {};
            tr3.push( TrackState { 1, TRACK_CONF, 640.0f, 110.0f, 0.0f, 0.0f, 100.0f, 200.0f, 5, 0, 11 } );
            compute_callouts( tr3, lb, 0.5f, 0.5f, { false }, hist, out );
            CHECK( t, out.n == 1 && out.d[0].label.x0 >= out.d[0].box.x1 );  // new gen resets to right side
        }
    }

    // #91 item 5: the same letter size on every output tile. The glyph scale is
    // divided by the tile scale, so scale * tile_scale (the size on the tile) is
    // the same for the USB 4:3 tile (1.0) and the phone portrait tile (0.75).
    void check_text_scale( TestRun& t )
    {
        CHECK_NEAR( t, callout_text_scale( 1, 1.0f ), 0.5f, 1e-6f );
        CHECK_NEAR( t, callout_text_scale( 1, 0.75f ), 2.0f / 3.0f, 1e-5f );
        CHECK_NEAR( t, callout_text_scale( 1, 0.75f ) * 0.75f, callout_text_scale( 1, 1.0f ) * 1.0f, 1e-6f );
        CHECK_NEAR( t, callout_text_scale( 2, 1.0f ), 1.0f, 1e-6f );
        CHECK_NEAR( t, callout_text_scale( 0, 1.0f ), 0.5f, 1e-6f );  // label_scale clamped to 1..4
        CHECK_NEAR( t, callout_text_scale( 9, 1.0f ), 2.0f, 1e-6f );
        CHECK_NEAR( t, callout_text_scale( 1, 0.0f ), 0.5f, 1e-6f );  // a bad tile scale counts as 1
        CHECK_NEAR( t, callout_text_scale( 1, -2.0f ), 0.5f, 1e-6f );
        CHECK_NEAR( t, callout_text_scale( 1, std::nanf( "" ) ), 0.5f, 1e-6f );

        // The phone tile's label is 4/3 as tall in the tensor, so it lands the same size on the tile.
        const LbGeom lb { 0, 640, 0, 640 };
        TrajList trajs {};
        trajs.push( TrackState { 1, TRACK_CONF, 320.0f, 400.0f, 0.0f, 0.0f, 120.0f, 300.0f, 5 } );
        CalloutList usb {};
        CalloutList phone {};
        compute_callouts( trajs, lb, 1.0f, 1.0f, { false, callout_text_scale( 1, 1.0f ) }, usb );
        compute_callouts( trajs, lb, 1.0f, 1.0f, { false, callout_text_scale( 1, 0.75f ) }, phone );
        CHECK( t, usb.n == 1 && phone.n == 1 );
        if ( usb.n == 1 && phone.n == 1 )
        {
            const float h_usb = static_cast<float>( usb.d[0].label.y1 - usb.d[0].label.y0 );
            const float h_phone = static_cast<float>( phone.d[0].label.y1 - phone.d[0].label.y0 );
            CHECK_NEAR( t, h_phone * 0.75f, h_usb, 2.0f );  // within the integer rounding of the rect
            // #97 item 1, #108: the scale follows the tile, so the text and its outline (baked,
            // kOutlinePx = 2 atlas px = 2 * scale) land the same size on both tiles: 1 px of
            // outline at the default, 1.33 px in the phone tensor.
            CHECK_NEAR( t, usb.d[0].scale, 0.5f, 1e-6f );
            CHECK_NEAR( t, phone.d[0].scale * 0.75f, usb.d[0].scale, 1e-5f );
            CHECK_NEAR( t, static_cast<float>( glyph_font::kOutlinePx ) * usb.d[0].scale, 1.0f, 1e-6f );
        }
        // At --label-scale 2 the phone outline is 2 * 1.333 = 2.667 px (2 px on the tile), but the layout
        // keeps the integer unit lround( 2 * 1.333 ) = 3: the paddings are 4 * 3 / 2 * 3 px as before.
        CalloutList phone2 {};
        compute_callouts( trajs, lb, 1.0f, 1.0f, { false, callout_text_scale( 2, 0.75f ) }, phone2 );
        CHECK( t, phone2.n == 1 );
        if ( phone2.n == 1 )
        {
            CHECK_NEAR( t, phone2.d[0].scale, 4.0f / 3.0f, 1e-5f );
            CHECK_NEAR( t, static_cast<float>( glyph_font::kOutlinePx ) * phone2.d[0].scale * 0.75f, 2.0f, 1e-5f );
            CHECK( t, phone2.d[0].text_x - phone2.d[0].label.x0 == 4 * 3 && phone2.d[0].text_y - phone2.d[0].label.y0 == 2 * 3 );
        }
        // A bad config scale falls back to the 11 px default instead of a degenerate label.
        CalloutList bad {};
        compute_callouts( trajs, lb, 1.0f, 1.0f, { false, std::nanf( "" ) }, bad );
        CHECK( t, bad.n == 1 && bad.d[0].scale == 0.5f );
        // An out-of-range config scale is clamped to [0.05, 8]; the label rect stays inside the band.
        const LbGeom wide { 0, 2048, 0, 2048 };
        CalloutList big {};
        compute_callouts( trajs, wide, 1.0f, 1.0f, { false, 1e9f }, big );
        CHECK( t, big.n == 1 && big.d[0].scale == 8.0f );
        CHECK( t, big.n == 1 && big.d[0].label.x0 >= 0 && big.d[0].label.x1 <= 2048 && big.d[0].label.y0 >= 0 &&
                      big.d[0].label.y1 <= 2048 );
        CalloutList tiny {};
        compute_callouts( trajs, lb, 1.0f, 1.0f, { false, 1e-6f }, tiny );
        CHECK( t, tiny.n == 1 && tiny.d[0].scale == 0.05f && tiny.d[0].label.x1 > tiny.d[0].label.x0 );
    }

    bool same_rect( const CalloutRect& a, const CalloutRect& b ) noexcept
    {
        return a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1;
    }

    // Every field of two callout items.
    bool same_item( const CalloutItem& a, const CalloutItem& b ) noexcept
    {
        const bool rects = same_rect( a.box, b.box ) && same_rect( a.label, b.label ) &&
                           same_rect( a.segs[0], b.segs[0] ) && same_rect( a.segs[1], b.segs[1] );
        const bool text = a.text_bytes == b.text_bytes && std::string( a.text ) == std::string( b.text ) &&
                          a.text_x == b.text_x && a.text_y == b.text_y && a.scale == b.scale;
        return rects && text && a.n_segs == b.n_segs && a.r == b.r && a.g == b.g && a.b == b.b;
    }

    bool same_layout( const CalloutList& a, const CalloutList& b ) noexcept
    {
        return a.n == b.n && std::equal( a.d.begin(), a.d.begin() + a.n, b.d.begin(), same_item );
    }

    bool same_history( const CalloutHistory& a, const CalloutHistory& b ) noexcept
    {
        const auto same_slot = []( const CalloutPrevSlot& x, const CalloutPrevSlot& y ) {
            return x.id == y.id && x.gen == y.gen && x.slot == y.slot;
        };
        return a.entries.n == b.entries.n &&
               std::equal( a.entries.d.begin(), a.entries.d.begin() + a.entries.n, b.entries.d.begin(), same_slot );
    }

    // Two frames of competing labels through one history; the second one is shifted.
    struct TwoFrames
    {
        CalloutList first {};
        CalloutList second {};
        CalloutHistory hist {};
    };

    TwoFrames run_order( const std::array<TrackState, 4>& tracks, const std::array<int, 4>& order )
    {
        const LbGeom lb { 0, 640, 80, 480 };
        TrajList f1 {};
        TrajList f2 {};
        for ( const int k : order )
        {
            f1.push( tracks[static_cast<size_t>( k )] );
            TrackState moved = tracks[static_cast<size_t>( k )];
            moved.cx += 14.0f;
            f2.push( moved );
        }
        TwoFrames r {};
        compute_callouts( f1, lb, 0.5f, 0.5f, { false }, r.hist, r.first );
        compute_callouts( f2, lb, 0.5f, 0.5f, { false }, r.hist, r.second );
        return r;
    }

    // Equal display ids: (id, gen) decide. gen runs against id here, so an order by gen alone fails.
    void check_display_id_ties( TestRun& t )
    {
        // All four show global id 5. Expected (id, gen): (2, 20), (4, 10), (4, 11), (6, 5).
        const std::array<TrackState, 4> tracks { {
            { 4, TRACK_CONF, 600.0f, 400.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 5, 11 },
            { 6, TRACK_CONF, 630.0f, 405.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 5, 5 },
            { 4, TRACK_CONF, 660.0f, 400.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 5, 10 },
            { 2, TRACK_CONF, 690.0f, 395.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 5, 20 },
        } };
        const TwoFrames base = run_order( tracks, { 0, 1, 2, 3 } );
        CHECK( t, base.first.n == 4 && base.second.n == 4 && base.hist.entries.n == 4 );
        const auto& h = base.hist.entries.d;
        CHECK( t, h[0].id == 2 && h[0].gen == 20 );
        CHECK( t, h[1].id == 4 && h[1].gen == 10 );
        CHECK( t, h[2].id == 4 && h[2].gen == 11 );
        CHECK( t, h[3].id == 6 && h[3].gen == 5 );

        std::array<int, 4> order { 0, 1, 2, 3 };
        int others = 0;
        while ( std::next_permutation( order.begin(), order.end() ) )
        {
            ++others;
            const TwoFrames r = run_order( tracks, order );
            CHECK( t, same_layout( base.first, r.first ) && same_layout( base.second, r.second ) &&
                          same_history( base.hist, r.hist ) );
        }
        CHECK_EQ( t, others, 23 );
    }

    // Placement is greedy, so its order must come from the track identity, not from
    // the position in trajs (the tracker's slot reuse).
    void check_permutation_invariance( TestRun& t )
    {
        // { id, state, cx, cy, vx, vy, bw, bh, n_pts, global_id, gen }: heavily
        // overlapping boxes; display ids 2 (global), 3, 5, 9 (global).
        const std::array<TrackState, 4> tracks { {
            { 7, TRACK_CONF, 600.0f, 400.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 2, 11 },
            { 3, TRACK_CONF, 630.0f, 405.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 0, 12 },
            { 5, TRACK_TENT, 660.0f, 400.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 0, 13 },
            { 1, TRACK_CONF, 690.0f, 395.0f, 0.0f, 0.0f, 200.0f, 400.0f, 4, 9, 14 },
        } };
        const TwoFrames base = run_order( tracks, { 0, 1, 2, 3 } );
        CHECK( t, base.first.n == 4 && base.second.n == 4 && base.hist.entries.n == 4 );
        // Listed in (display id, id, gen) order.
        const auto& h = base.hist.entries.d;
        CHECK( t, h[0].id == 7 && h[1].id == 3 && h[2].id == 5 && h[3].id == 1 );

        const std::array<std::array<int, 4>, 4> orders { {
            { 3, 2, 1, 0 }, { 1, 2, 3, 0 }, { 2, 3, 0, 1 }, { 1, 3, 0, 2 } } };
        for ( const std::array<int, 4>& order : orders )
        {
            const TwoFrames r = run_order( tracks, order );
            CHECK( t, same_layout( base.first, r.first ) );
            CHECK( t, same_layout( base.second, r.second ) );
            CHECK( t, same_history( base.hist, r.hist ) );
        }
        check_display_id_ties( t );
    }
}  // namespace

void test_callout_layout( TestRun& t )
{
    const LbGeom lb { 0, 640, 140, 360 };
    const float sx = 640.0f / 1280.0f;
    const float sy = 360.0f / 720.0f;

    // 1. Dead track ignored; tentative + confirmed included; global_id overrides display id.
    {
        TrajList trajs {};
        trajs.push( TrackState { 3, TRACK_DEAD, 300.0f, 300.0f, 0.0f, 0.0f, 80.0f, 160.0f, 5 } );
        const TrackState t1 { 2, TRACK_TENT, 400.0f, 320.0f, 0.0f, 0.0f, 90.0f, 180.0f, 1, 99 };
        trajs.push( t1 );
        CalloutList out {};
        compute_callouts( trajs, lb, sx, sy, { false }, out );
        CHECK( t, out.n == 1 );
        CHECK( t, std::string( out.d[0].text ) == "Person #99" );
        CHECK( t, inside_even( out.d[0].label, lb ) );
        // Default scale 0.5 (11 px): the label rect = the scaled text + 4 / 2 px padding, outline 2 * 0.5 = 1 px.
        const int text_w = ( glyph_font::text_width( "Person #99" ) + 1 ) / 2;
        CHECK( t, out.d[0].label.y1 - out.d[0].label.y0 >= ( glyph_font::kLineH + 1 ) / 2 + 2 * 2 );
        CHECK( t, out.d[0].label.x1 - out.d[0].label.x0 >= text_w + 2 * 4 );
        CHECK( t, out.d[0].scale == 0.5f );
        CHECK( t, out.d[0].text_x == out.d[0].label.x0 + 4 && out.d[0].text_y == out.d[0].label.y0 + 2 );
    }

    // 2. Russian label + up to 8 clustered people -> all labels stay inside band and non-overlapping.
    {
        TrajList trajs {};
        for ( int i = 0; i < 8; ++i )
        {
            const float cx = 260.0f + static_cast<float>( i % 4 ) * 190.0f;
            const int row = i / 4;
            const float cy = 220.0f + static_cast<float>( row ) * 220.0f;
            trajs.push( TrackState { i + 1, TRACK_CONF, cx, cy, 0.0f, 0.0f, 100.0f, 180.0f, 4 } );
        }
        CalloutList out {};
        compute_callouts( trajs, lb, sx, sy, { true }, out );
        CHECK( t, out.n == 8 );
        bool labels_ok = true;
        for ( int i = 0; i < out.n; ++i )
        {
            labels_ok = labels_ok && inside_even( out.d[i].label, lb );
            for ( int j = i + 1; j < out.n; ++j )
                labels_ok = labels_ok && ( overlap_area( out.d[i].label, out.d[j].label ) == 0 );
        }
        CHECK( t, labels_ok );
    }

    // 3. Tiny degenerate letterbox band narrower than label width skips cleanly (no std::clamp UB).
    {
        const LbGeom tiny { 10, 40, 20, 20 };
        TrajList trajs {};
        trajs.push( TrackState { 1, TRACK_CONF, 50.0f, 50.0f, 0.0f, 0.0f, 30.0f, 30.0f, 2 } );
        CalloutList out {};
        compute_callouts( trajs, tiny, 0.1f, 0.1f, { true }, out );
        CHECK( t, out.n == 0 );
    }

    // 4. Odd lb coordinates align to FrameComposer even crop + top-edge tracks clamp cleanly.
    {
        const LbGeom odd { 3, 637, 15, 363 };
        TrajList trajs {};
        trajs.push( TrackState { 5, TRACK_CONF, 20.0f, 10.0f, 0.0f, 0.0f, 40.0f, 40.0f, 2 } );
        CalloutList out {};
        compute_callouts( trajs, odd, 0.5f, 0.5f, { false }, out );
        CHECK( t, out.n == 1 && inside_even( out.d[0].label, odd ) );
    }

    // 5. Hysteresis prevents side flip-flop across 1-px width/center jitter when prior side fits.
    {
        CalloutHistory hist {};
        // Box sits near top edge so top candidates clip/overlap own box; sides (6 right, 7 left) are open.
        const float xs[4] = { 640.0f, 641.0f, 639.0f, 642.0f };
        const float ws[4] = { 100.0f, 101.0f, 99.0f, 102.0f };
        bool stayed_on_side = true;
        int first_side = 0;
        for ( int step = 0; step < 4; ++step )
        {
            TrajList trajs {};
            trajs.push( TrackState { 1, TRACK_CONF, xs[step], 110.0f, 0.0f, 0.0f, ws[step], 200.0f, 4 } );
            CalloutList out {};
            compute_callouts( trajs, lb, sx, sy, { false }, hist, out );
            CHECK( t, out.n == 1 );
            const int side = ( out.d[0].label.x0 >= out.d[0].box.x1 ) ? 1 : -1;
            if ( step == 0 )
                first_side = side;
            else
                stayed_on_side = stayed_on_side && ( side == first_side );
        }
        CHECK( t, first_side == 1 && stayed_on_side );

        // Pushing box to right boundary moves the label cleanly to the left and holds it there.
        TrajList edge_tr {};
        edge_tr.push( TrackState { 1, TRACK_CONF, 1200.0f, 110.0f, 0.0f, 0.0f, 120.0f, 200.0f, 5 } );
        CalloutList out_edge {};
        compute_callouts( edge_tr, lb, sx, sy, { false }, hist, out_edge );
        CHECK( t, out_edge.n == 1 && out_edge.d[0].label.x1 <= out_edge.d[0].box.x0 );
    }
    check_m4_m7_callout_fixes( t );
    check_text_scale( t );
    check_permutation_invariance( t );

    // Shared 8-color track accent palette wraps via (id & 7) and matches callout item RGB.
    {
        constexpr std::array<uint8_t, 3> c0 = track_accent_rgb( 0 );
        constexpr std::array<uint8_t, 3> c8 = track_accent_rgb( 8 );
        constexpr std::array<uint8_t, 3> c7 = track_accent_rgb( 7 );
        constexpr std::array<uint8_t, 3> cm1 = track_accent_rgb( -1 );
        CHECK( t, c0 == c8 && c0[0] == 255 && c0[1] == 255 && c0[2] == 0 );
        CHECK( t, c7 == cm1 && c7[0] == 255 && c7[1] == 64 && c7[2] == 64 );
        CHECK( t, track_accent_rgb( 1 ) != c0 );
    }
}
