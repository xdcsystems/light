// BoxFilter: the one display filter of every drawn box (#91 item 4; replaces
// BoxEnvelope in OverlaySink and BoxEnvelope + EMA in BoxSmoother).
//
// Two stages per box axis (cx, cy, w, h):
//   1. a One-Euro low-pass (Casiez, Roussel, Vogel, CHI 2012): the cutoff rises
//      with the axis speed, so a still box is smoothed hard and a moving one
//      follows with little lag;
//   2. a hysteresis dead zone (backlash): the output stays where it is while the
//      filtered value is within +-dz of it, and is dragged along at dz distance
//      once the filtered value pushes past. A standing box is rock-still (the
//      filtered jitter never reaches the edge), a moving box moves at the filtered
//      speed -- no lock / unlock state, so no freeze-then-jump on a slow walk and
//      no catch-up burst when motion starts (the BoxEnvelope faults of audit M-3).
//      The price: a moving box trails its filtered value by dz, and a box that
//      came to rest may sit up to dz off it.
// dz of an axis = max(dz_min_px, dz_frac * box size): cx and w scale with the
// width, cy and h with the height.
// The size axes (w, h) may carry their own profile (BoxFilterParams::size_*); an
// unset field falls back to the one of the position axes.
// Time-based (dt in seconds): variable frame rates are fine. A non-finite or
// empty input box, or dt <= 0, leaves the output as it was; a gap above max_dt_s
// restarts the filter at the input.
//
// TrackBoxFilters keeps one BoxFilter per live track of one source, keyed by
// (TrackState::id, gen): a track it did not see in the previous call starts
// fresh. Pure logic, no heap; the caller's thread only.

#pragma once

#include <algorithm>  // clamp, max, find_if
#include <cmath>      // fabs, isfinite
#include <cstdint>

#include "core/track.hpp"  // TrajList, TrackState
#include "core/pod_list.hpp"

struct BoxFilterParams
{
    float min_cutoff_hz = 0.5f;  // cutoff of a still axis
    float beta = 0.01f;          // cutoff gain, Hz per px/s of the filtered axis speed
    float d_cutoff_hz = 1.0f;    // cutoff of the speed estimate
    float dz_frac = 0.01f;       // dead zone: fraction of the box size on the axis...
    float dz_min_px = 2.0f;      // ...but at least this many px
    float max_dt_s = 0.5f;       // a longer gap restarts the filter at the input
    // Optional profile of the size axes (w, h); an unset value takes the field above.
    float size_min_cutoff_hz = 0.0f;  // <= 0 -> use min_cutoff_hz
    float size_beta = -1.0f;          // < 0  -> use beta
    float size_d_cutoff_hz = 0.0f;    // <= 0 -> use d_cutoff_hz
    float size_dz_frac = -1.0f;       // < 0  -> use dz_frac
    float size_dz_min_px = -1.0f;     // < 0  -> use dz_min_px
    // Opt-in speed taper of the POSITION dead zone (cx, cy only): full dead zone below
    // dz_taper_lo_pxs, linearly down to 0 at dz_taper_hi_pxs, so a walking person is not
    // held back by the backlash while a standing one stays still. 0 / 0 = disabled.
    float dz_taper_lo_pxs = 0.0f;  // position speed (px/s) where deadzone taper starts (0 = disabled)
    float dz_taper_hi_pxs = 0.0f;  // position speed (px/s) where position deadzone tapers to 0
};

// Center + size box (the TrackState convention).
struct BoxCWH
{
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

namespace box_filter
{
    enum
    {
        kAxes = 4  // cx, cy, w, h
    };

    // The two parameter sets of the project (#97 item 3), one definition for the
    // code and the tests. Namespace-scope constants: internal linkage, one copy per
    // TU -- use them in .cpp files (as BoxSmoother and OverlaySink do), not from an
    // inline function of a header.
    //
    // BoxSmoother, raw YOLO boxes of mostly static objects: jitter 2-4 px median,
    // 5-9 px p90 frame to frame (chairs in tests/data/ref_evening.csv) -- a low still
    // cutoff and a 2 % dead zone.
    constexpr BoxFilterParams kRawBoxParams { 0.5f, 0.01f, 1.0f, 0.02f, 2.0f, 0.5f };
    // OverlaySink, person boxes from the Kalman posterior, already smooth in
    // position: a higher still cutoff and speed gain than the raw boxes keep the box
    // on a walking person (the dead zone still holds a standing one still). cx / cy
    // values: the Optuna fit on tests/data/ref_evening.csv, together with Tracker's
    // kQAccel / kRMeas (tests/data/README); that fit used this one clip only.
    // w / h have a calmer profile of their own: the breathing of the size is most of
    // the jitter of a standing person. Chosen offline on 2-camera clips and
    // tests/data/ref_evening.csv.
    // Scale-aware set (K4, CandF3_scale_aware): a wide dead zone on the size axes and a
    // fraction-of-size one on position hold a standing person still at any distance; the
    // position dead zone tapers away between 15 and 50 px/s so a walk is followed.
    constexpr BoxFilterParams kTrackBoxParams {
        3.5f, 0.80f, 4.259f, 0.025f, 3.5f, 0.5f,
        3.0f, 0.10f, 1.0f,   0.12f,  6.0f,
        15.0f, 50.0f
    };

    // One axis of the One-Euro filter.
    struct Axis
    {
        float x = 0.0f;   // filtered value
        float dx = 0.0f;  // filtered speed, units/s
    };

    // Finite with a positive size: a box the filter accepts.
    inline bool usable( const BoxCWH& b ) noexcept
    {
        return std::isfinite( b.cx ) && std::isfinite( b.cy ) && std::isfinite( b.w ) && std::isfinite( b.h ) && b.w > 0.0f &&
               b.h > 0.0f;
    }

    // The parameters of axis i: p for cx / cy; for w / h every set size_* field replaces its base one.
    inline BoxFilterParams axis_params( int i, const BoxFilterParams& p ) noexcept
    {
        BoxFilterParams ap = p;
        if ( i < 2 )
            return ap;
        if ( p.size_min_cutoff_hz > 0.0f )
            ap.min_cutoff_hz = p.size_min_cutoff_hz;
        if ( p.size_beta >= 0.0f )
            ap.beta = p.size_beta;
        if ( p.size_d_cutoff_hz > 0.0f )
            ap.d_cutoff_hz = p.size_d_cutoff_hz;
        if ( p.size_dz_frac >= 0.0f )
            ap.dz_frac = p.size_dz_frac;
        if ( p.size_dz_min_px >= 0.0f )
            ap.dz_min_px = p.size_dz_min_px;
        return ap;
    }

    // Dead zone of axis i around box f (cx, cy, w, h): cx and w scale with the width, cy and h with the height.
    inline float dead_zone( int i, const float f[kAxes], const BoxFilterParams& p ) noexcept
    {
        const BoxFilterParams ap = axis_params( i, p );
        const float size = ( i == 0 || i == 2 ) ? f[2] : f[3];
        return std::max( ap.dz_min_px, ap.dz_frac * size );
    }

    // dead_zone() of axis i, tapered by the filtered axis speed dx (px/s) on the position axes (i < 2)
    // when the profile opts in (dz_taper_hi_pxs > dz_taper_lo_pxs); the size axes are never tapered.
    inline float tapered_dead_zone( int axis, const float f[kAxes], float dx, const BoxFilterParams& p ) noexcept
    {
        const float dz = dead_zone( axis, f, p );
        if ( axis < 2 && p.dz_taper_hi_pxs > p.dz_taper_lo_pxs && p.dz_taper_hi_pxs > 0.0f )
        {
            const float scale = std::clamp(
                ( p.dz_taper_hi_pxs - std::fabs( dx ) ) / ( p.dz_taper_hi_pxs - p.dz_taper_lo_pxs ), 0.0f, 1.0f );
            return dz * scale;
        }
        return dz;
    }

    // The One-Euro smoothing factor of a first-order low-pass at cutoff_hz.
    inline float alpha( float cutoff_hz, float dt_s ) noexcept
    {
        constexpr float two_pi = 6.2831853f;
        const float r = two_pi * cutoff_hz * dt_s;
        return r / ( r + 1.0f );
    }

    // One One-Euro step of axis a towards x; returns the filtered value.
    inline float one_euro( Axis& a, float x, float dt_s, const BoxFilterParams& p ) noexcept
    {
        const float dx_raw = ( x - a.x ) / dt_s;
        a.dx += alpha( p.d_cutoff_hz, dt_s ) * ( dx_raw - a.dx );
        const float fc = p.min_cutoff_hz + p.beta * std::fabs( a.dx );
        a.x += alpha( fc, dt_s ) * ( x - a.x );
        return a.x;
    }
}  // namespace box_filter

class BoxFilter
{
public:
    enum
    {
        kAxes = box_filter::kAxes
    };

    // Starts at b (output = b). An unusable b is ignored.
    void reset( const BoxCWH& b ) noexcept
    {
        if ( !box_filter::usable( b ) )
            return;
        const float v[kAxes] = { b.cx, b.cy, b.w, b.h };
        for ( int i = 0; i < kAxes; ++i )
        {
            ax_[i] = box_filter::Axis { v[i], 0.0f };
            out_[i] = v[i];
        }
        primed_ = true;
    }

    // One input box, dt_s after the previous one. The first usable box primes the filter.
    void step( const BoxCWH& b, float dt_s, const BoxFilterParams& p ) noexcept
    {
        if ( !box_filter::usable( b ) )
            return;
        if ( !primed_ )
        {
            reset( b );
            return;
        }
        if ( !std::isfinite( dt_s ) || !( dt_s > 0.0f ) )
            return;
        if ( dt_s > p.max_dt_s )
        {
            reset( b );
            return;
        }
        dt_s = std::max( dt_s, 1e-3f );
        const float v[kAxes] = { b.cx, b.cy, b.w, b.h };
        float f[kAxes] {};
        for ( int i = 0; i < kAxes; ++i )
            f[i] = box_filter::one_euro( ax_[i], v[i], dt_s, box_filter::axis_params( i, p ) );
        for ( int i = 0; i < kAxes; ++i )
        {
            const float dz = box_filter::tapered_dead_zone( i, f, ax_[i].dx, p );
            out_[i] = std::clamp( out_[i], f[i] - dz, f[i] + dz );
        }
    }

    BoxCWH out() const noexcept { return BoxCWH { out_[0], out_[1], out_[2], out_[3] }; }
    bool primed() const noexcept { return primed_; }

private:
    box_filter::Axis ax_[kAxes] {};
    float out_[kAxes] {};
    bool primed_ = false;
};

class TrackBoxFilters
{
public:
    void clear() noexcept { list_.clear(); }

    // Filters the box (cx, cy, bw, bh) of every TENT / CONF track of tracks in
    // place; other states pass through and drop their filter. ts_us: the frame time.
    void apply( TrajList& tracks, int64_t ts_us, const BoxFilterParams& p ) noexcept
    {
        next_.clear();
        for ( int k = 0; k < tracks.n; ++k )
        {
            TrackState& tr = tracks.d[k];
            if ( tr.state != TRACK_TENT && tr.state != TRACK_CONF )
                continue;
            const BoxCWH raw { tr.cx, tr.cy, tr.bw, tr.bh };
            Entry e { tr.id, tr.gen, ts_us, BoxFilter {} };
            const Entry* prev = find( tr.id, tr.gen );
            if ( prev != nullptr )
            {
                e.f = prev->f;
                e.f.step( raw, static_cast<float>( ts_us - prev->ts_us ) * 1e-6f, p );
            }
            else
            {
                e.f.reset( raw );
            }
            if ( e.f.primed() )
            {
                const BoxCWH o = e.f.out();
                tr.cx = o.cx;
                tr.cy = o.cy;
                tr.bw = o.w;
                tr.bh = o.h;
            }
            next_.push( e );
        }
        list_ = next_;
    }

private:
    struct Entry
    {
        int id = 0;
        uint32_t gen = 0;
        int64_t ts_us = 0;
        BoxFilter f {};
    };

    const Entry* find( int id, uint32_t gen ) const noexcept
    {
        const auto* const end = list_.d.begin() + list_.n;
        const auto* const it = std::find_if( list_.d.begin(), end, [id, gen]( const Entry& e ) {
            return e.id == id && e.gen == gen;
        } );
        return it != end ? it : nullptr;
    }

private:
    PodList<Entry, TrajList::cap> list_ {};
    PodList<Entry, TrajList::cap> next_ {};
};
