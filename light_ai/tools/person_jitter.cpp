// tools/person_jitter.cpp -- the jitter of the displayed person box on the Layer A
// replay (#97 item 4). Layer A (reference/ref_evening.csv, the --box-log of the
// replay) has no person display boxes: BoxSmoother skips cls 0, and Layer B
// (tests/test_reference_chain.cpp) stops at the tracker output (post == trajs).
// This probe feeds every `raw` line of the CSV through the real chain of the
// person boxes -- Tracker (raw detections, as Pipeline::publish_oldest() does) and the
// OverlaySink display filter, TrackBoxFilters with box_filter::kTrackBoxParams --
// and prints the frame-to-frame jitter of a CONF track's box before the filter
// (the Kalman posterior) and after it (the drawn box).
//
// The metric is the one of the static-chair figure of 6dc6a14 (docs/state.md):
// for two consecutive frames, max over x, y, w, h (top-left box, scene px) of
// |a - b|; mean and nearest-rank p90. The probe recomputes the chair figure from
// the `sm` lines of the same CSV with the same code (one box of the class in both
// frames): it must give chair (56) 0.95 / 1.87 px, which proves the metric.
// A person pair counts as still when the posterior speed of the later frame is
// below kStillPxS.
//
// Two more figures for tuning the Kalman and display filters, over the CONF
// tracks:
//   - the median (nearest rank) of the jitter above, and of the frame-to-frame
//     step of the displayed centre;
//   - the lag p90 (nearest rank; also the median): the distance from the
//     displayed centre to the centre of the raw person box of the same frame
//     with the highest IoU (> kLagMinIou) with the posterior box; a track with
//     no such box in the frame (coasting) gives no sample.
//
// Timestamps: by default frame * kStepUs, the clip's frame period (as Layer B),
// with no frame size. --ts reads real ones from a sidecar (light_ai --box-log-ts
// writes <box-log>.ts): "frame,ts_us" or "frame,ts_us,src_w,src_h" lines, empty
// lines and '#' comments skipped; every frame of the CSV needs one. The frame
// size (for the tracker's resolution-aware clamp) is --size if given, else the
// sidecar's src_w,src_h, else 0x0 (unknown). Exit codes: 0 done, 1 unreadable or
// bad input file, 2 bad command line.
// Host only, no SDK, not in the gate. Disposable probe: tools/ is exempt from
// the statics rule and owns its std::cout.
//
// Build and run (from light_ai/):
//   g++ -std=gnu++17 -O2 -Wall -Wextra -Werror -Iinclude -o build/person_jitter tools/person_jitter.cpp
//       src/core/tracker.cpp src/core/associator.cpp src/core/trail_window.cpp   (one command line)
//   ./build/person_jitter <box-log.csv> [--ts <sidecar.csv>] [--size <WxH>]   (options in any order)
//   ./build/person_jitter reference/ref_evening.csv

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "core/box_filter.hpp"
#include "core/detection.hpp"
#include "core/track.hpp"
#include "core/tracker.hpp"

namespace
{
    constexpr int64_t kStepUs = 47037;  // the clip's frame period: 1063 frames in 50 s (reference/README.md)
    constexpr float kStillPxS = 20.0f;  // a still person: posterior speed below 20 px/s (~0.9 px per frame)
    constexpr float kLagMinIou = 0.3f;  // a raw box below this IoU with the posterior is not the track's

    struct Frame
    {
        int frame = -1;
        std::vector<Detection> raw;
        std::vector<Detection> sm;
        int64_t ts_us = 0;  // set_times(): fixed or from the sidecar
        int w = 0;          // source size; 0x0: unknown
        int h = 0;
    };

    // One sidecar line.
    struct Stamp
    {
        int64_t ts_us = 0;
        int w = 0;
        int h = 0;
    };
    using Stamps = std::map<int64_t, Stamp>;  // by frame index

    struct Options
    {
        const char* csv = nullptr;
        const char* ts = nullptr;    // --ts; nullptr: fixed timestamps
        const char* size = nullptr;  // --size, as typed; nullptr: none
        int w = 0;                   // --size, parsed
        int h = 0;
    };

    struct Stats
    {
        std::vector<float> d;
        void add( float v ) { d.push_back( v ); }
        float mean() const
        {
            double s = 0.0;
            for ( const float v : d )
                s += v;
            return d.empty() ? 0.0f : static_cast<float>( s / static_cast<double>( d.size() ) );
        }
        float quantile( double q ) const  // nearest rank
        {
            if ( d.empty() )
                return 0.0f;
            std::vector<float> v = d;
            std::sort( v.begin(), v.end() );
            const auto rank = static_cast<std::size_t>( std::ceil( q * static_cast<double>( v.size() ) ) );
            return v[std::max<std::size_t>( rank, 1 ) - 1];
        }
        float median() const { return quantile( 0.5 ); }
        float p90() const { return quantile( 0.9 ); }
        int frozen() const  // pairs with no visible change at all
        {
            return static_cast<int>( std::count_if( d.begin(), d.end(), []( float v ) { return v < 1e-3f; } ) );
        }
    };

    // One field of p up to sep (',', 'x' or the end): a strict strtoll / strtof.
    // The one integer overload is int64_t: it is long on LP64, so a second one
    // for long could not be declared here.
    bool field( const char*& p, int64_t& v, char sep )
    {
        char* end = nullptr;
        errno = 0;
        v = std::strtoll( p, &end, 10 );
        const bool ok = end != p && errno == 0 && *end == sep;
        p = sep != '\0' && ok ? end + 1 : end;
        return ok;
    }
    bool field( const char*& p, float& v, char sep )
    {
        char* end = nullptr;
        errno = 0;
        v = std::strtof( p, &end );
        const bool ok = end != p && errno == 0 && *end == sep;
        p = sep != '\0' && ok ? end + 1 : end;
        return ok;
    }

    // "kind,cls,conf,x,y,w,h" -> d; false on another line.
    bool box_line( const std::string& line, const char* kind, Detection& d )
    {
        const std::string pre = std::string( kind ) + ",";
        if ( line.compare( 0, pre.size(), pre ) != 0 )
            return false;
        const char* p = line.c_str() + pre.size();
        int64_t cls = 0;
        const bool ok = field( p, cls, ',' ) && field( p, d.conf, ',' ) && field( p, d.x, ',' ) && field( p, d.y, ',' ) &&
                        field( p, d.w, ',' ) && field( p, d.h, '\0' );
        d.cls = static_cast<int>( cls );
        return ok;
    }

    // A frame header "frame,n_raw,n_sm" opens a frame; its raw / sm lines follow.
    bool read_csv( const char* path, std::vector<Frame>& out )
    {
        std::ifstream in( path );
        if ( !in )
            return false;
        std::string line;
        while ( std::getline( in, line ) )
        {
            Detection d {};
            if ( box_line( line, "raw", d ) )
            {
                if ( out.empty() )
                    return false;
                out.back().raw.push_back( d );
                continue;
            }
            if ( box_line( line, "sm", d ) )
            {
                if ( out.empty() )
                    return false;
                out.back().sm.push_back( d );
                continue;
            }
            const char* p = line.c_str();
            int64_t frame = 0;
            if ( !field( p, frame, ',' ) )
                return false;
            out.emplace_back();
            out.back().frame = static_cast<int>( frame );
        }
        return !out.empty();
    }

    bool fail( const std::string& what )
    {
        std::cerr << "person_jitter: " << what << '\n';
        return false;
    }

    // "frame,ts_us" or "frame,ts_us,src_w,src_h"; nullptr: accepted, else why not.
    const char* parse_stamp( const std::string& line, int64_t& frame, Stamp& s )
    {
        const auto commas = std::count( line.begin(), line.end(), ',' );
        if ( commas != 1 && commas != 3 )
            return "parse error (expected frame,ts_us or frame,ts_us,src_w,src_h)";
        const bool sized = commas == 3;
        const char* p = line.c_str();
        int64_t w = 0;
        int64_t h = 0;
        bool ok = field( p, frame, ',' ) && field( p, s.ts_us, sized ? ',' : '\0' );
        if ( ok && sized )
            ok = field( p, w, ',' ) && field( p, h, '\0' );
        if ( !ok )
            return "parse error (expected frame,ts_us or frame,ts_us,src_w,src_h)";
        if ( s.ts_us < 0 )
            return "negative ts_us";
        if ( w < 0 || h < 0 )
            return "negative src_w or src_h";
        if ( w > INT_MAX || h > INT_MAX )
            return "src_w or src_h out of range";
        s.w = static_cast<int>( w );
        s.h = static_cast<int>( h );
        return nullptr;
    }

    bool read_stamps( const char* path, Stamps& out )
    {
        std::ifstream in( path );
        if ( !in )
            return fail( std::string( "cannot read " ) + path );
        std::string line;
        int n = 0;
        while ( std::getline( in, line ) )
        {
            ++n;
            if ( line.empty() || line.front() == '#' )
                continue;
            int64_t frame = 0;
            Stamp s;
            const char* why = parse_stamp( line, frame, s );
            if ( why == nullptr && !out.emplace( frame, s ).second )
                why = "duplicate frame";
            if ( why != nullptr )
                return fail( std::string( path ) + ':' + std::to_string( n ) + ": " + why );
        }
        if ( in.bad() )
            return fail( std::string( "read error on " ) + path );
        return true;
    }

    // Every frame gets a timestamp and a size: fixed and 0x0, or the sidecar's
    // (every frame needs a line); --size overrides the size.
    bool set_times( const Options& opt, std::vector<Frame>& fr )
    {
        Stamps stamps;
        if ( opt.ts != nullptr && !read_stamps( opt.ts, stamps ) )
            return false;
        for ( Frame& f : fr )
        {
            f.ts_us = static_cast<int64_t>( f.frame ) * kStepUs;
            if ( opt.ts != nullptr )
            {
                const auto it = stamps.find( f.frame );
                if ( it == stamps.end() )
                    return fail( std::string( opt.ts ) + ": no line for frame " + std::to_string( f.frame ) );
                f.ts_us = it->second.ts_us;
                f.w = it->second.w;
                f.h = it->second.h;
            }
            if ( opt.size != nullptr )
            {
                f.w = opt.w;
                f.h = opt.h;
            }
        }
        return true;
    }

    // "WxH", both positive.
    bool parse_size( const char* s, int& w, int& h )
    {
        const char* p = s;
        int64_t vw = 0;
        int64_t vh = 0;
        if ( !field( p, vw, 'x' ) || !field( p, vh, '\0' ) )
            return false;
        if ( vw <= 0 || vh <= 0 || vw > INT_MAX || vh > INT_MAX )
            return false;
        w = static_cast<int>( vw );
        h = static_cast<int>( vh );
        return true;
    }

    // One CSV path plus --ts / --size, each at most once, in any order.
    bool parse_args( int argc, char** argv, Options& opt )
    {
        for ( int i = 1; i < argc; ++i )
        {
            const std::string a = argv[i];
            const char** dst = nullptr;
            if ( a == "--ts" )
                dst = &opt.ts;
            if ( a == "--size" )
                dst = &opt.size;
            if ( dst != nullptr )
            {
                if ( *dst != nullptr || i + 1 >= argc )
                    return false;
                *dst = argv[++i];
                continue;
            }
            if ( opt.csv != nullptr || a.compare( 0, 2, "--" ) == 0 )
                return false;
            opt.csv = argv[i];
        }
        if ( opt.size != nullptr && !parse_size( opt.size, opt.w, opt.h ) )
            return false;
        return opt.csv != nullptr;
    }

    // The second header line: where the timestamps and the frame size come from.
    void print_inputs( const Options& opt, const std::vector<Frame>& fr )
    {
        const std::string ts = opt.ts != nullptr ? std::string( "real (--ts " ) + opt.ts + ")"
                                                 : "fixed (" + std::to_string( kStepUs ) + " us)";
        const auto sized = std::count_if( fr.begin(), fr.end(), []( const Frame& f ) { return f.w > 0 && f.h > 0; } );
        std::string size = "off";
        if ( sized > 0 )
            size = "from --ts, on " + std::to_string( sized ) + " of " + std::to_string( fr.size() ) + " frames";
        if ( opt.size != nullptr )
            size = std::to_string( opt.w ) + "x" + std::to_string( opt.h ) + " (--size)";
        std::printf( "timestamps: %s; frame size: %s\n", ts.c_str(), size.c_str() );
    }

    float box_delta( float ax, float ay, float aw, float ah, float bx, float by, float bw, float bh )
    {
        return std::max( { std::fabs( ax - bx ), std::fabs( ay - by ), std::fabs( aw - bw ), std::fabs( ah - bh ) } );
    }

    float track_delta( const TrackState& a, const TrackState& b )
    {
        return box_delta( a.cx - 0.5f * a.bw, a.cy - 0.5f * a.bh, a.bw, a.bh, b.cx - 0.5f * b.bw, b.cy - 0.5f * b.bh, b.bw,
                          b.bh );
    }

    const Detection* only_of( const std::vector<Detection>& v, int cls )
    {
        const Detection* hit = nullptr;
        for ( const Detection& d : v )
        {
            if ( d.cls != cls )
                continue;
            if ( hit != nullptr )
                return nullptr;  // two boxes of the class: no pair
            hit = &d;
        }
        return hit;
    }

    void print( const char* what, const Stats& s )
    {
        std::printf( "  %-34s pairs %4zu  mean %5.2f px  p90 %5.2f px  frozen %4d\n", what, s.d.size(), s.mean(), s.p90(),
                     s.frozen() );
    }

    // The static-object figure of 6dc6a14 from the sm lines.
    void static_figure( const std::vector<Frame>& fr, int cls )
    {
        Stats s;
        for ( std::size_t k = 1; k < fr.size(); ++k )
        {
            if ( fr[k].frame != fr[k - 1].frame + 1 )
                continue;
            const Detection* a = only_of( fr[k - 1].sm, cls );
            const Detection* b = only_of( fr[k].sm, cls );
            if ( a != nullptr && b != nullptr )
                s.add( box_delta( a->x, a->y, a->w, a->h, b->x, b->y, b->w, b->h ) );
        }
        const std::string what = "cls " + std::to_string( cls ) + ", sm lines";
        print( what.c_str(), s );
    }

    const TrackState* find_conf( const TrajList& l, int id, uint32_t gen )
    {
        for ( int k = 0; k < l.n; ++k )
            if ( l.d[k].id == id && l.d[k].gen == gen && l.d[k].state == TRACK_CONF )
                return &l.d[k];
        return nullptr;
    }

    struct PersonStats
    {
        Stats pre_all;
        Stats post_all;
        Stats pre_still;
        Stats post_still;
        Stats centre_step;
        Stats lag;
    };

    // IoU of the track box (centre + size) with a top-left detection box.
    float iou( const TrackState& a, const Detection& d )
    {
        const float ix = std::max( 0.0f, std::min( a.cx + 0.5f * a.bw, d.x + d.w ) - std::max( a.cx - 0.5f * a.bw, d.x ) );
        const float iy = std::max( 0.0f, std::min( a.cy + 0.5f * a.bh, d.y + d.h ) - std::max( a.cy - 0.5f * a.bh, d.y ) );
        const float inter = ix * iy;
        const float uni = a.bw * a.bh + d.w * d.h - inter;
        return uni > 0.0f ? inter / uni : 0.0f;
    }

    // One lag sample per CONF track of this frame that has a raw person box.
    void add_lag( const TrajList& trajs, const TrajList& disp, const std::vector<Detection>& raw, Stats& lag )
    {
        for ( int k = 0; k < disp.n; ++k )
        {
            const TrackState& pre = trajs.d[k];
            if ( pre.state != TRACK_CONF )
                continue;
            const Detection* hit = nullptr;
            float best = kLagMinIou;
            for ( const Detection& d : raw )
            {
                const float o = d.cls == 0 ? iou( pre, d ) : 0.0f;
                if ( o <= best )
                    continue;
                best = o;
                hit = &d;
            }
            if ( hit != nullptr )
                lag.add( std::hypot( disp.d[k].cx - hit->x - 0.5f * hit->w, disp.d[k].cy - hit->y - 0.5f * hit->h ) );
        }
    }

    // The CONF tracks of this frame that were CONF in the previous one: one pair each.
    void add_pairs( const TrajList& trajs, const TrajList& disp, const TrajList& prev_trajs, const TrajList& prev_disp,
                    PersonStats& st )
    {
        for ( int k = 0; k < disp.n; ++k )
        {
            const TrackState& b_pre = trajs.d[k];
            const TrackState& b_post = disp.d[k];
            if ( b_pre.state != TRACK_CONF )
                continue;
            const TrackState* a_pre = find_conf( prev_trajs, b_pre.id, b_pre.gen );
            const TrackState* a_post = find_conf( prev_disp, b_pre.id, b_pre.gen );
            if ( a_pre == nullptr || a_post == nullptr )
                continue;
            const float d_pre = track_delta( *a_pre, b_pre );
            const float d_post = track_delta( *a_post, b_post );
            st.pre_all.add( d_pre );
            st.post_all.add( d_post );
            st.centre_step.add( std::hypot( disp.d[k].cx - a_post->cx, disp.d[k].cy - a_post->cy ) );
            if ( std::hypot( b_pre.vx, b_pre.vy ) >= kStillPxS )
                continue;
            st.pre_still.add( d_pre );
            st.post_still.add( d_post );
        }
    }

    // Tracker on the raw lines (as Pipeline::publish_oldest()), then the OverlaySink display filter.
    void person_figure( const std::vector<Frame>& fr )
    {
        Tracker tracker;
        TrackBoxFilters filt;
        TrajList trajs {};
        TrajList disp {};
        TrajList prev_trajs {};
        TrajList prev_disp {};
        PersonStats st;
        int prev_frame = -2;
        for ( const Frame& f : fr )
        {
            DetList raw {};
            for ( const Detection& d : f.raw )
                raw.push( d );
            tracker.update( raw, f.ts_us, trajs, f.w, f.h );
            disp = trajs;
            filt.apply( disp, f.ts_us, box_filter::kTrackBoxParams );
            add_lag( trajs, disp, f.raw, st.lag );
            if ( f.frame == prev_frame + 1 )
                add_pairs( trajs, disp, prev_trajs, prev_disp, st );
            prev_trajs = trajs;
            prev_disp = disp;
            prev_frame = f.frame;
        }
        print( "person CONF, posterior (pre)", st.pre_all );
        print( "person CONF, displayed (post)", st.post_all );
        std::printf( "  still: posterior speed < %.0f px/s\n", static_cast<double>( kStillPxS ) );
        print( "person CONF still, posterior (pre)", st.pre_still );
        print( "person CONF still, displayed (post)", st.post_still );
        std::printf( "  jitter median, displayed: box (max over x, y, w, h) %.3f px, centre %.3f px\n",
                     static_cast<double>( st.post_all.median() ), static_cast<double>( st.centre_step.median() ) );
        std::printf( "  lag, displayed centre to raw centre: median %.3f px, lag_p90 %.3f px (samples %zu)\n",
                     static_cast<double>( st.lag.median() ), static_cast<double>( st.lag.p90() ), st.lag.d.size() );
    }
}  // namespace

int main( int argc, char** argv )
{
    Options opt;
    if ( !parse_args( argc, argv, opt ) )
    {
        std::cerr << "usage: person_jitter <box-log.csv> [--ts <sidecar.csv>] [--size <WxH>]\n";
        return 2;
    }
    std::vector<Frame> fr;
    if ( !read_csv( opt.csv, fr ) )
    {
        std::cerr << "person_jitter: cannot read " << opt.csv << '\n';
        return 1;
    }
    if ( !set_times( opt, fr ) )
        return 1;
    std::printf( "%s: %zu frames, frame-to-frame jitter, max over x, y, w, h (scene px)\n", opt.csv, fr.size() );
    print_inputs( opt, fr );
    static_figure( fr, 56 );
    static_figure( fr, 58 );
    person_figure( fr );
    return 0;
}
