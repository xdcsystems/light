#include <array>
#include <chrono>
#include <cstdint>
#include <sstream>

#include "check.hpp"
#include "core/log.hpp"
#include "core/net_perf.hpp"
#include "core/perf_clock.hpp"
#include "core/perf_reporter.hpp"
#include "suites.hpp"

namespace
{
    // The two calls tick() makes per source: SourceSet::take_eagain_cnt and SourceChannel::skip_parts_cnt.
    struct FakeChan
    {
        uint64_t skip_parts_cnt() const noexcept { return skip; }

    public:
        uint64_t skip = 0;  // monotonic, as the channel's
    };

    struct FakeSrcs
    {
        int size() const { return n; }
        uint32_t take_eagain_cnt( int s )
        {
            const uint32_t v = eagain[static_cast<size_t>( s )];
            eagain[static_cast<size_t>( s )] = 0;
            return v;
        }
        FakeChan& operator[]( int s ) { return ch[static_cast<size_t>( s )]; }

    public:
        int n = 2;
        std::array<uint32_t, 4> eagain {};
        std::array<FakeChan, 4> ch {};
    };

    // OverlaySink's three perf calls; take_*() hand the window out and reset it, as the sink does.
    struct FakeSink
    {
        OverlayPerfWindow take_perf()
        {
            ++takes;
            const OverlayPerfWindow o = ovl;
            ovl.reset();
            return o;
        }
        EncPerfWindow take_enc_perf()
        {
            const EncPerfWindow e = enc;
            enc.reset();
            return e;
        }
        bool has_enc_perf() const { return has_enc; }

    public:
        OverlayPerfWindow ovl {};
        EncPerfWindow enc {};
        bool has_enc = true;
        int takes = 0;
    };

    PerfClock::time_point at_us( int64_t us )
    {
        return PerfClock::time_point( std::chrono::microseconds( 1000000 + us ) );
    }

    // The expected lines were printed by Pipeline::log_src_perf / log_enc_perf at b5dce21
    // from the same windows: the [perf] format is unchanged byte for byte (#110).
    void two_sources_two_windows( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        FakeSink sink;
        perf.start( at_us( 0 ) );

        // Window 1.
        perf.frame( 0, at_us( 10000 ) );
        perf.frame( 0, at_us( 43340 ) );  // dq gap 33.34 ms
        perf.decode( 0, 4.56 );
        perf.decode( 0, 2.0 );
        perf.frame( 1, at_us( 20000 ) );  // the first frame of s1: no gap
        perf.decode( 1, 7.04 );
        perf.orient( 1, 120.57 );
        perf.orient( 1, 80.0 );
        perf.frame( -1, at_us( 20000 ) );  // out of range: ignored
        perf.frame( 4, at_us( 20000 ) );
        perf.decode( 4, 99.0 );
        perf.step_done( at_us( 5000 ), at_us( 17460 ), srcs, sink );  // 12.46 ms
        perf.step_done( at_us( 20000 ), at_us( 21000 ), srcs, sink );
        perf.tick( at_us( 4999999 ), srcs, sink );  // the window is not over yet
        CHECK( t, out.str().empty() );
        CHECK_EQ( t, sink.takes, 0 );

        srcs.eagain = { 3, 0, 0, 0 };
        srcs.ch[0].skip = 5;
        sink.ovl.gpu_draw_ms_max = 1.23;
        sink.ovl.sync_cpu_ms_max = 0.47;
        sink.ovl.fence_tmo_cnt = 1;
        EncPerfWindow& e = sink.enc;
        e.enc_admit = 120;
        e.enc_skip = 3;
        e.idle_admit = 2;
        e.idle_skip = 1;
        for ( const double d : { 5.0, 15.0, 35.0, 75.0, 150.0, 300.0, 9.99 } )
            e.add_dt_enc( d );
        e.h264_ms_max = 6.78;
        e.compose_ms_max = 2.34;
        e.eagain_cnt = 4;
        e.pts_clamp_cnt = 1;
        e.q_flush_cnt = 2;
        perf.tick( at_us( 5000000 ), srcs, sink );

        // Window 2: every window and delta starts over, the dequeue gap does not.
        perf.frame( 0, at_us( 5010000 ) );  // 4966.66 ms after the last s0 frame
        srcs.ch[0].skip = 9;
        srcs.ch[1].skip = 2;
        srcs.eagain = { 0, 6, 0, 0 };
        perf.tick( at_us( 9000000 ), srcs, sink );  // 4 s into the window: nothing
        perf.tick( at_us( 10000000 ), srcs, sink );

        CHECK_STR_EQ( t, out.str(),
                      "[perf] src step_max=12.5 | s0 f=2 dq_max=33.3 eagain=3 dec_max=4.6 or_cnt=0 or_max=0.0 skip=5"
                      " pub_avg=0.0 pub_max=0.0"
                      " | s1 f=1 dq_max=0.0 eagain=0 dec_max=7.0 or_cnt=2 or_max=120.6 skip=0 pub_avg=0.0 pub_max=0.0\n"
                      "[perf] enc admit=120 skip=3 idle_a=2 idle_s=1 dt_max=300.0 dt_hist=[2,1,1,1,1,1] h264_max=6.8"
                      " cmp_max=2.3 eagain=4 clamp=1 qflush=2 lat_avg=0.0 lat_max=0.0 dlat_avg=0.0 dlat_max=0.0"
                      " | ovl gpu_max=1.2 sync_max=0.5 ftmo=1\n"
                      "[perf] src step_max=0.0 | s0 f=1 dq_max=4966.7 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=4"
                      " pub_avg=0.0 pub_max=0.0"
                      " | s1 f=0 dq_max=0.0 eagain=6 dec_max=0.0 or_cnt=0 or_max=0.0 skip=2 pub_avg=0.0 pub_max=0.0\n"
                      "[perf] enc admit=0 skip=0 idle_a=0 idle_s=0 dt_max=0.0 dt_hist=[0,0,0,0,0,0] h264_max=0.0"
                      " cmp_max=0.0 eagain=0 clamp=0 qflush=0 lat_avg=0.0 lat_max=0.0 dlat_avg=0.0 dlat_max=0.0"
                      " | ovl gpu_max=0.0 sync_max=0.0 ftmo=0\n" );
        CHECK_EQ( t, sink.takes, 2 );
        CHECK( t, err.str().empty() );

        // A detached source: its next frame has no gap to the old stream.
        out.str( "" );
        perf.source_reset( 0 );
        perf.source_reset( 7 );  // out of range: ignored
        perf.frame( 0, at_us( 10500000 ) );
        perf.frame( 0, at_us( 10520000 ) );
        perf.tick( at_us( 15000000 ), srcs, sink );
        CHECK( t, out.str().find( "[perf] src step_max=0.0 | s0 f=2 dq_max=20.0 eagain=0 " ) == 0 );
    }

    void one_source_no_encoder( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        srcs.n = 1;
        FakeSink sink;
        sink.has_enc = false;
        perf.start( at_us( 0 ) );
        perf.step_done( at_us( 0 ), at_us( 41060 ), srcs, sink );
        int64_t ts = 1000;
        perf.frame( 0, at_us( ts ) );
        for ( int i = 0; i < 148; ++i )
        {
            ts += 10000;
            perf.frame( 0, at_us( ts ) );
        }
        perf.frame( 0, at_us( ts + 66710 ) );  // 150 frames, the longest gap 66.71 ms
        perf.decode( 0, 3.33 );
        srcs.eagain = { 12, 0, 0, 0 };
        srcs.ch[0].skip = 1;
        sink.ovl.sync_cpu_ms_max = 2.71;
        perf.tick( at_us( 5000000 ), srcs, sink );
        CHECK_STR_EQ( t, out.str(),
                      "[perf] src step_max=41.1 | s0 f=150 dq_max=66.7 eagain=12 dec_max=3.3 or_cnt=0 or_max=0.0 skip=1"
                      " pub_avg=0.0 pub_max=0.0\n"
                      "[perf] ovl gpu_max=0.0 sync_max=2.7 ftmo=0\n" );
    }

    // --net off: no hook collects, nothing is logged, the sink is never asked.
    void disabled( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( false, log );
        FakeSrcs srcs;
        FakeSink sink;
        srcs.eagain = { 3, 0, 0, 0 };
        perf.start( at_us( 0 ) );
        perf.frame( 0, at_us( 1000 ) );
        perf.frame( 0, at_us( 2000 ) );
        perf.decode( 0, 1.0 );
        perf.orient( 0, 1.0 );
        perf.publish_latency( 0, 1.0 );
        perf.step_done( at_us( 0 ), at_us( 6000000 ), srcs, sink );
        perf.tick( at_us( 20000000 ), srcs, sink );
        CHECK( t, out.str().empty() && err.str().empty() );
        CHECK_EQ( t, sink.takes, 0 );
        CHECK_EQ( t, srcs.eagain[0], 3U );
    }

    void rt_telemetry( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        srcs.n = 1;
        FakeSink sink;
        sink.has_enc = false;
        perf.start( at_us( 0 ) );
        perf.enable_rt( 10.0 );
        perf.seed_rt_faults( 100, 1 );

        for ( int i = 0; i < 99; ++i )
            perf.step_done( at_us( i * 10000 ), at_us( i * 10000 + 5000 ), srcs, sink );
        perf.step_done( at_us( 990000 ), at_us( 990000 + 15000 ), srcs, sink );
        perf.note_rt_faults( 103, 1 );
        perf.tick( at_us( 5000000 ), srcs, sink );

        const std::string expected =
            "[perf] src step_max=15.0 | s0 f=0 dq_max=0.0 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=0"
            " pub_avg=0.0 pub_max=0.0\n"
            "[perf] ovl gpu_max=0.0 sync_max=0.0 ftmo=0\n"
            "[perf] rt step_p99=15.0 deadline_miss=1 minflt=3 majflt=0\n";
        CHECK_STR_EQ( t, out.str(), expected );
        CHECK( t, err.str().empty() );
    }
    void reid_telemetry( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        srcs.n = 1;
        FakeSink sink;
        sink.has_enc = false;

        perf.start( at_us( 0 ) );
        perf.record_reid( ReidPerfWindow { 12, 2, 3, 7.4 } );
        perf.record_reid( ReidPerfWindow { 5, 1, 1, 4.2 } );
        perf.tick( at_us( 5000000 ), srcs, sink );

        const std::string expected =
            "[perf] src step_max=0.0 | s0 f=0 dq_max=0.0 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=0"
            " pub_avg=0.0 pub_max=0.0\n"
            "[perf] ovl gpu_max=0.0 sync_max=0.0 ftmo=0\n"
            "[perf] reid crops=17 drops=3 matches=4 ms_max=7.4\n";
        CHECK_STR_EQ( t, out.str(), expected );
        CHECK( t, err.str().empty() );
    }

    // dequeue -> publish: the mean and the maximum per source, an untracked source ignored, a fresh window each time.
    void publish_latency_windows( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        FakeSink sink;
        sink.has_enc = false;
        perf.start( at_us( 0 ) );
        perf.publish_latency( 0, 10.0 );
        perf.publish_latency( 0, 20.0 );
        perf.publish_latency( 0, 60.0 );
        perf.publish_latency( 1, 5.25 );
        perf.publish_latency( -1, 900.0 );  // out of range: ignored
        perf.publish_latency( PerfReporter::kMaxSources, 900.0 );
        perf.tick( at_us( 5000000 ), srcs, sink );
        CHECK_STR_EQ( t, out.str(),
                      "[perf] src step_max=0.0 | s0 f=0 dq_max=0.0 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=0"
                      " pub_avg=30.0 pub_max=60.0"
                      " | s1 f=0 dq_max=0.0 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=0 pub_avg=5.2 pub_max=5.2\n"
                      "[perf] ovl gpu_max=0.0 sync_max=0.0 ftmo=0\n" );

        out.str( "" );
        perf.publish_latency( 1, 8.0 );  // s0: nothing this window
        perf.tick( at_us( 10000000 ), srcs, sink );
        CHECK_STR_EQ( t, out.str(),
                      "[perf] src step_max=0.0 | s0 f=0 dq_max=0.0 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=0"
                      " pub_avg=0.0 pub_max=0.0"
                      " | s1 f=0 dq_max=0.0 eagain=0 dec_max=0.0 or_cnt=0 or_max=0.0 skip=0 pub_avg=8.0 pub_max=8.0\n"
                      "[perf] ovl gpu_max=0.0 sync_max=0.0 ftmo=0\n" );
        CHECK( t, err.str().empty() );
    }

    // LatencyStat: add, merge, an empty window; the encoder window merges its own and prints it.
    void encode_latency_merge( TestRun& t )
    {
        CHECK_EQ( t, LatencyStat {}.avg(), 0.0 );  // cnt == 0: no division
        EncPerfWindow a;
        a.lat.add( 40.0 );
        a.lat.add( 50.0 );
        a.dirty_lat.add( 5.0 );
        EncPerfWindow b;
        b.lat.add( 90.0 );
        b.dirty_lat.add( 25.0 );
        EncPerfWindow sum;
        sum.merge( a );
        sum.merge( b );
        sum.merge( EncPerfWindow {} );  // an empty window changes nothing
        CHECK_EQ( t, sum.lat.cnt, 3U );
        CHECK_EQ( t, sum.lat.sum, 180.0 );
        CHECK_EQ( t, sum.lat.max, 90.0 );
        CHECK_EQ( t, sum.lat.avg(), 60.0 );
        CHECK_EQ( t, sum.dirty_lat.cnt, 2U );  // counted apart from lat
        CHECK_EQ( t, sum.dirty_lat.sum, 30.0 );
        CHECK_EQ( t, sum.dirty_lat.max, 25.0 );
        CHECK_EQ( t, sum.dirty_lat.avg(), 15.0 );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        srcs.n = 1;
        FakeSink sink;
        sink.enc = sum;
        perf.start( at_us( 0 ) );
        perf.tick( at_us( 5000000 ), srcs, sink );
        CHECK( t, out.str().find( " qflush=0 lat_avg=60.0 lat_max=90.0 dlat_avg=15.0 dlat_max=25.0 | ovl " ) != std::string::npos );

        out.str( "" );
        perf.tick( at_us( 10000000 ), srcs, sink );  // the sink handed its window out
        CHECK( t, out.str().find( " qflush=0 lat_avg=0.0 lat_max=0.0 dlat_avg=0.0 dlat_max=0.0 | ovl " ) != std::string::npos );
        sum.reset();
        CHECK_EQ( t, sum.lat.cnt, 0U );
        CHECK_EQ( t, sum.lat.avg(), 0.0 );
        CHECK_EQ( t, sum.dirty_lat.cnt, 0U );
    }
    // add_aoi() / tile_skew_ms(): which stamps count.
    void image_age_samples( TestRun& t )
    {
        EncPerfWindow w;
        w.add_aoi( 1000000, -1 );       // no capture time
        w.add_aoi( 1000000, 1000001 );  // ahead of the encode
        CHECK_EQ( t, w.aoi.cnt, 0U );
        w.add_aoi( 1000000, 1000000 );
        w.add_aoi( 1000000, 955000 );
        CHECK_EQ( t, w.aoi.cnt, 2U );
        CHECK_EQ( t, w.aoi.max, 45.0 );
        CHECK_EQ( t, w.aoi.avg(), 22.5 );

        double ms = -1.0;
        CHECK( t, !tile_skew_ms( std::array<int64_t, 4> { -1, -1, -1, -1 }, 5000000, ms ) );
        CHECK( t, !tile_skew_ms( std::array<int64_t, 4> { 4990000, -1, -1, -1 }, 5000000, ms ) );  // one cell
        CHECK( t, !tile_skew_ms( std::array<int64_t, 4> { 4990000, 2999999, -1, -1 }, 5000000, ms ) );  // one is stale
        CHECK( t, !tile_skew_ms( std::array<int64_t, 4> { 4990000, 5000001, -1, -1 }, 5000000, ms ) );  // one is ahead
        CHECK_EQ( t, ms, -1.0 );
        CHECK( t, tile_skew_ms( std::array<int64_t, 4> { 4990000, 3000000, -1, -1 }, 5000000, ms ) );  // exactly 2 s: fresh
        CHECK_EQ( t, ms, 1990.0 );
        CHECK( t, tile_skew_ms( std::array<int64_t, 4> { 4980000, -1, 4995500, 4990000 }, 5000000, ms ) );
        CHECK_EQ( t, ms, 15.5 );
        CHECK( t, tile_skew_ms( std::array<int64_t, 2> { 4990000, 4990000 }, 5000000, ms ) );
        CHECK_EQ( t, ms, 0.0 );
    }

    // [perf] enc: aoi= and skew= as avg/max, each only with samples, merged and reset like the others.
    void image_age_line( TestRun& t )
    {
        EncPerfWindow a;
        a.aoi.add( 30.0 );
        a.aoi.add( 50.0 );
        EncPerfWindow b;
        b.skew.add( 8.0 );
        b.skew.add( 21.25 );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        srcs.n = 1;
        FakeSink sink;
        perf.start( at_us( 0 ) );

        sink.enc = a;  // single view: aoi, no skew
        perf.tick( at_us( 5000000 ), srcs, sink );
        CHECK( t, out.str().find( " dlat_avg=0.0 dlat_max=0.0 aoi=40.0/50.0 | ovl " ) != std::string::npos );

        out.str( "" );
        sink.enc = a;
        sink.enc.merge( b );
        perf.tick( at_us( 10000000 ), srcs, sink );
        CHECK( t, out.str().find( " dlat_max=0.0 aoi=40.0/50.0 skew=14.6/21.2 | ovl " ) != std::string::npos );

        out.str( "" );
        perf.tick( at_us( 15000000 ), srcs, sink );  // the sink handed its window out
        CHECK( t, out.str().find( " dlat_max=0.0 | ovl " ) != std::string::npos );
        CHECK( t, out.str().find( "aoi=" ) == std::string::npos );
        a.reset();
        CHECK_EQ( t, a.aoi.cnt, 0U );
    }

    // add_pacer_step() and [perf] enc step=: avg/max in ms, only with samples, after skew=, merged and reset.
    void pacer_step_line( TestRun& t )
    {
        EncPerfWindow a;
        a.add_pacer_step( 0 );  // unpaced: no sample
        a.add_pacer_step( -1 );
        CHECK_EQ( t, a.pacer_step.cnt, 0U );
        a.add_pacer_step( 33333 );
        a.add_pacer_step( 33333 );
        EncPerfWindow b;
        b.add_pacer_step( 50000 );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        PerfReporter perf( true, log );
        FakeSrcs srcs;
        srcs.n = 1;
        FakeSink sink;
        perf.start( at_us( 0 ) );

        sink.enc = a;
        sink.enc.merge( b );
        sink.enc.merge( EncPerfWindow {} );
        perf.tick( at_us( 5000000 ), srcs, sink );
        CHECK( t, out.str().find( " dlat_max=0.0 step=38.9/50.0 | ovl " ) != std::string::npos );

        out.str( "" );
        sink.enc = a;
        sink.enc.skew.add( 8.0 );
        perf.tick( at_us( 10000000 ), srcs, sink );
        CHECK( t, out.str().find( " skew=8.0/8.0 step=33.3/33.3 | ovl " ) != std::string::npos );

        out.str( "" );
        perf.tick( at_us( 15000000 ), srcs, sink );  // the sink handed its window out
        CHECK( t, out.str().find( " dlat_max=0.0 | ovl " ) != std::string::npos );
        CHECK( t, out.str().find( "step=" ) == std::string::npos );
        a.reset();
        CHECK_EQ( t, a.pacer_step.cnt, 0U );
    }
}  // namespace

void test_perf_reporter( TestRun& t )
{
    two_sources_two_windows( t );
    one_source_no_encoder( t );
    disabled( t );
    rt_telemetry( t );
    reid_telemetry( t );
    publish_latency_windows( t );
    encode_latency_merge( t );
    image_age_samples( t );
    image_age_line( t );
    pacer_step_line( t );
}
