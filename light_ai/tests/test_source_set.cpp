// SourceSet over SourceChannels + fakes: configure, the round-robin from the
// cursor, non-Live channels skipped, errno -> FrameStatus, the 2 s stall
// detector, reset_stall_clocks, the blocking single-source dequeue, the
// absent mask, the busy-node list and the poll() waits (wait_any(), wait_extra_fd()).

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "check.hpp"
#include "core/log.hpp"
#include "core/source_failure.hpp"
#include "source/source_channel.hpp"
#include "source/source_set.hpp"
#include "source/usb_node_locator.hpp"
#include "source_fakes.hpp"
#include "suites.hpp"

namespace
{
    using Channel = BasicSourceChannel<FakeSrc, FakeDec>;
    using Locator = BasicUsbNodeLocator<FakeHost>;
    using clk = std::chrono::steady_clock;

    enum
    {
        kChannels = 3
    };
    using Set = BasicSourceSet<Channel, kChannels>;

    // Channel i runs on dev[i] / dec[i]; /dev/video20..22 present; logs captured.
    struct Rig
    {
        Rig() : log( out, err ), loc( host, log ), set( log, [this]( int i ) { return make( i ); } )
        {
            host.present = { "/dev/video20", "/dev/video21", "/dev/video22" };
            host.usb = { 20, 21, 22 };
        }
        Channel make( int i ) { return Channel( log, dev[static_cast<size_t>( i )], dec[static_cast<size_t>( i )] ); }
        void configure_v4l2( int n )
        {
            std::vector<SourceEndpoint> eps;
            eps.reserve( static_cast<size_t>( n ) );
            for ( int s = 0; s < n; ++s )
                eps.push_back( { SourceKind::V4L2, "/dev/video2" + std::to_string( s ) } );
            set.configure( eps, 640, 640 );
        }
        // n channels configured and Live (startup attach); every dequeue yields a frame.
        void live( int n )
        {
            configure_v4l2( n );
            for ( int s = 0; s < n; ++s )
            {
                Status why;
                set[s].attach( {}, loc, false, why );
                dev[static_cast<size_t>( s )].dq_buf = 0;
            }
        }
        void fail_all( int err_no )
        {
            for ( FakeDevice& d : dev )
            {
                d.dq_buf = -1;
                d.dq_err = err_no;
            }
        }

    public:
        std::ostringstream out;
        std::ostringstream err;
        const Log log;
        FakeHost host;
        std::array<FakeDevice, kChannels> dev {};
        std::array<FakeDecoderCtl, kChannels> dec {};
        Locator loc;
        Set set;
    };

    void configure( TestRun& t )
    {
        Rig r;
        bool threw = false;
        try
        {
            r.configure_v4l2( kChannels + 1 );
        }
        catch ( const std::runtime_error& e )
        {
            threw = std::string( e.what() ) == "pipeline: at most 3 sources are supported (one per NPU core)";
        }
        CHECK( t, threw );
        CHECK( t, r.set.size() == 0 );

        Rig z;
        z.configure_v4l2( 0 );
        CHECK( t, z.set.size() == 0 && !z.set.any_live() );
        CHECK( t, z.out.str().find( "sources configured: none - waiting for attach" ) != std::string::npos );

        Rig q;
        q.configure_v4l2( 2 );
        CHECK( t, q.set.size() == 2 && !q.set.any_live() );
        Status why;
        CHECK( t, q.set[1].attach( {}, q.loc, false, why ) == Channel::Attach::Live );
        CHECK( t, q.dev[1].opens == 1 && q.dev[0].opens == 0 );  // channel i is built on dev[i]
        CHECK( t, q.set[1].index() == 1 && q.set[1].node() == "/dev/video21" );
        CHECK( t, q.set.any_live() );
    }

    void round_robin( TestRun& t )
    {
        Rig r;
        r.live( kChannels );
        int seq[6] = {};
        for ( int& s : seq )
        {
            EncodedFrame f {};
            CHECK( t, r.set.next( 0, f ) == FrameStatus::Frame );
            s = f.src;
            static_cast<void>( r.set[f.src].decode( f ) );
        }
        CHECK( t, seq[0] == 1 && seq[1] == 2 && seq[2] == 0 && seq[3] == 1 && seq[4] == 2 && seq[5] == 0 );  // from cursor + 1

        r.set[1].detach();  // not Live: skipped
        bool saw1 = false;
        for ( int k = 0; k < 6; ++k )
        {
            EncodedFrame f {};
            CHECK( t, r.set.next( 0, f ) == FrameStatus::Frame );
            saw1 = saw1 || f.src == 1;
            static_cast<void>( r.set[f.src].decode( f ) );
        }
        CHECK( t, !saw1 );
        CHECK( t, r.dev[1].dequeues == 2 );  // only the first round polled it
    }

    void errno_mapping( TestRun& t )
    {
        Rig r;
        r.live( kChannels );
        r.fail_all( EAGAIN );
        EncodedFrame f {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::NotReady );
        CHECK( t, r.dev[0].dequeues == 1 && r.dev[1].dequeues == 1 && r.dev[2].dequeues == 1 );  // one full round

        r.dev[2].dq_err = ENODEV;
        f = {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Detached && f.src == 2 && f.st.sys() == ENODEV );

        r.dev[1].dq_err = EBADF;
        f = {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Fatal && f.src == 1 && f.st.sys() == EBADF );  // the cursor was 2: s0, s1
    }

    void stall_detector( TestRun& t )
    {
        Rig r;
        r.live( kChannels );
        r.fail_all( EAGAIN );
        r.set[1].stamp_ok( clk::now() - std::chrono::seconds( 3 ) );
        EncodedFrame f {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Detached && f.src == 1 && f.st.sys() == EIO );
        CHECK( t, r.err.str().find( "source s1: no frame in 2000 ms - treating as recoverable stall" ) != std::string::npos );

        r.set[1].stamp_ok( clk::now() - std::chrono::seconds( 3 ) );
        r.set.reset_stall_clocks( clk::now() );
        f = {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::NotReady );  // the clocks restarted: no stall

        // Neighbor s0 keeps an independent stall clock when s1 detaches.
        r.set[0].stamp_ok( clk::now() - std::chrono::milliseconds( 1900 ) );
        r.set[1].stamp_ok( clk::now() - std::chrono::seconds( 3 ) );
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Detached && f.src == 1 );
        r.set[1].detach();
        r.set[0].stamp_ok( clk::now() - std::chrono::milliseconds( 2050 ) );
        f = {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Detached && f.src == 0 && f.st.sys() == EIO );
    }

    void stall_via_poll_fd( TestRun& t )
    {
        // A silent pollable fd: next( 0 ) skips the dequeue, and the stall it reports must still name the channel.
        Rig r;
        r.live( kChannels );
        r.fail_all( EAGAIN );
        const int efd = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        CHECK( t, efd >= 0 );
        r.dev[1].poll_fd = efd;
        r.set[1].stamp_ok( clk::now() - std::chrono::seconds( 3 ) );
        EncodedFrame f {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Detached && f.src == 1 && f.st.sys() == EIO && r.dev[1].dequeues == 0 );
        // The previous frame's index must not survive in a reused frame.
        f = {};
        f.src = 0;
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Detached && f.src == 1 && f.st.sys() == EIO && r.dev[1].dequeues == 0 );
        ::close( efd );
    }

    void blocking( TestRun& t )
    {
        Rig r;
        r.live( 1 );
        EncodedFrame f {};
        CHECK( t, r.set.next_blocking( f ) == FrameStatus::Frame && f.src == 0 );
        static_cast<void>( r.set[0].decode( f ) );
        r.dev[0].dq_buf = -1;
        r.dev[0].dq_err = EIO;
        f = {};
        CHECK( t, r.set.next_blocking( f ) == FrameStatus::Detached && f.st.sys() == EIO );
        r.set[0].detach();
        const int dq = r.dev[0].dequeues;
        f = {};
        CHECK( t, r.set.next_blocking( f ) == FrameStatus::NotReady && r.dev[0].dequeues == dq );  // not Live: no dequeue

        Rig z;
        z.configure_v4l2( 0 );
        f = {};
        CHECK( t, z.set.next_blocking( f ) == FrameStatus::NotReady );
    }

    void absent_mask( TestRun& t )
    {
        Rig r;
        r.live( 2 );
        std::array<bool, kChannels> m {};
        CHECK( t, !r.set.absent_mask( m ) && !m[0] && !m[1] && !m[2] );  // all configured Live; s2 not configured
        r.set[1].detach();
        CHECK( t, r.set.absent_mask( m ) && !m[0] && m[1] && !m[2] );

        Rig z;
        z.configure_v4l2( 0 );
        m = { { true, true, true } };
        CHECK( t, !z.set.absent_mask( m ) && !m[0] && !m[1] && !m[2] );
    }

    void busy_nodes( TestRun& t )
    {
        Rig r;
        r.set.configure( { { SourceKind::V4L2, "/dev/video20" },
                           { SourceKind::V4L2, "/dev/video21" },
                           { SourceKind::NetMjpeg, "http://cam:8080/video" } },
                         640, 640 );
        const NodeList b0 = r.set.busy_nodes( 0 );
        CHECK( t, b0.size() == 1 && b0[0] == "/dev/video21" );  // self and the net source left out
        const NodeList b2 = r.set.busy_nodes( 2 );
        CHECK( t, b2.size() == 2 && node_listed( b2, "/dev/video20" ) && node_listed( b2, "/dev/video21" ) );

        Rig q;
        q.configure_v4l2( 1 );
        CHECK( t, q.set.busy_nodes( 0 ).empty() );  // only the configured channels count
    }
    void wait_any_poll( TestRun& t )
    {
        // Mock without pollable fd falls back cleanly (returns false).
        Rig r;
        r.live( 2 );
        CHECK( t, !r.set.wait_any( 1 ) );

        // Pipe-backed pollable fds wake immediately on POLLIN and select the ready channel.
        int p0[2] { -1, -1 };
        int p1[2] { -1, -1 };
        CHECK( t, ::pipe2( p0, O_CLOEXEC ) == 0 && ::pipe2( p1, O_CLOEXEC ) == 0 );
        r.dev[0].poll_fd = p0[0];
        r.dev[1].poll_fd = p1[0];
        const char b = 1;
        CHECK( t, ::write( p1[1], &b, 1 ) == 1 );
        CHECK( t, r.set.wait_any( 50 ) );
        r.dev[0].dq_buf = -1;
        r.dev[1].dq_buf = 0;
        EncodedFrame f;
        CHECK_EQ( t, r.set.next( 0, f ), FrameStatus::Frame );
        CHECK_EQ( t, f.src, 1 );
        char drain = 0;
        CHECK( t, ::read( p1[0], &drain, 1 ) == 1 );
        CHECK( t, r.set.wait_any( 1 ) );  // timeout (rc == 0) returns true
        ::close( p1[1] );                 // peer closed -> POLLHUP on p1[0] wakes wait_any
        CHECK( t, r.set.wait_any( 50 ) );
        ::close( p0[0] );
        ::close( p0[1] );
        ::close( p1[0] );
    }

    void wait_any_round_robin( TestRun& t )
    {
        // Both fds ready simultaneously: wait_any() + next() must alternate fairly instead of starving s1.
        Rig r;
        r.live( 2 );
        int p0[2] { -1, -1 };
        int p1[2] { -1, -1 };
        CHECK( t, ::pipe2( p0, O_CLOEXEC ) == 0 && ::pipe2( p1, O_CLOEXEC ) == 0 );
        r.dev[0].poll_fd = p0[0];
        r.dev[1].poll_fd = p1[0];
        const char b = 1;
        CHECK( t, ::write( p0[1], &b, 1 ) == 1 && ::write( p1[1], &b, 1 ) == 1 );
        r.dev[0].dq_buf = 0;
        r.dev[1].dq_buf = 0;

        EncodedFrame f;
        CHECK( t, r.set.wait_any( 50 ) );
        CHECK_EQ( t, r.set.next( 0, f ), FrameStatus::Frame );
        const int first = f.src;
        CHECK( t, r.set.wait_any( 50 ) );
        CHECK_EQ( t, r.set.next( 0, f ), FrameStatus::Frame );
        CHECK_EQ( t, f.src, 1 - first );
        CHECK( t, r.set.wait_any( 50 ) );
        CHECK_EQ( t, r.set.next( 0, f ), FrameStatus::Frame );
        CHECK_EQ( t, f.src, first );

        ::close( p0[0] );
        ::close( p0[1] );
        ::close( p1[0] );
        ::close( p1[1] );
    }

    void wait_any_wake_fd( TestRun& t )
    {
        // eventfd wakes wait_any() immediately even when signaled before wait_any() (no TOCTOU).
        Rig r;
        r.live( 1 );
        int p0[2] { -1, -1 };
        CHECK( t, ::pipe2( p0, O_CLOEXEC ) == 0 );
        const int efd = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        CHECK( t, efd >= 0 );
        r.dev[0].poll_fd = p0[0];
        r.set.set_wake_fd( efd );
        const uint64_t one = 1;
        CHECK_EQ( t, ::write( efd, &one, sizeof( one ) ), static_cast<ssize_t>( sizeof( one ) ) );
        const auto t0 = std::chrono::steady_clock::now();
        CHECK( t, r.set.wait_any( 2000 ) );
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0 )
                            .count();
        CHECK( t, el < 200 );
        ::close( efd );
        ::close( p0[0] );
        ::close( p0[1] );
    }

    int64_t elapsed_ms( clk::time_point t0 )
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>( clk::now() - t0 ).count();
    }

    bool signal_efd( int fd )
    {
        const uint64_t one = 1;
        return ::write( fd, &one, sizeof( one ) ) == static_cast<ssize_t>( sizeof( one ) );
    }

    bool drain_efd( int fd )
    {
        uint64_t val = 0;
        return ::read( fd, &val, sizeof( val ) ) == static_cast<ssize_t>( sizeof( val ) );
    }

    void wait_any_extra_fd( TestRun& t )
    {
        Rig r;
        r.live( 2 );
        const int extra = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        const int wake = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        CHECK( t, extra >= 0 && wake >= 0 );
        CHECK( t, !r.set.wait_any( 1, extra ) );  // a Live source without a pollable fd: the fallback stands

        int p0[2] { -1, -1 };
        int p1[2] { -1, -1 };
        CHECK( t, ::pipe2( p0, O_CLOEXEC ) == 0 && ::pipe2( p1, O_CLOEXEC ) == 0 );
        r.dev[0].poll_fd = p0[0];
        r.dev[1].poll_fd = p1[0];

        // Signalled before the call, with s0 ready too: returns at once and the cursor stays.
        const char b = 1;
        CHECK( t, ::write( p0[1], &b, 1 ) == 1 && signal_efd( extra ) );
        auto t0 = clk::now();
        CHECK( t, r.set.wait_any( 500, extra ) );
        CHECK( t, elapsed_ms( t0 ) < 250 );
        r.dev[0].poll_fd = -1;  // next( 0 ) now dequeues in cursor order
        r.dev[1].poll_fd = -1;
        EncodedFrame f {};
        CHECK( t, r.set.next( 0, f ) == FrameStatus::Frame && f.src == 1 );  // a moved cursor would give s0
        r.dev[0].poll_fd = p0[0];
        r.dev[1].poll_fd = p1[0];
        char drain = 0;
        CHECK( t, ::read( p0[0], &drain, 1 ) == 1 && drain_efd( extra ) );

        // Signalled by a second thread during the wait.
        bool wrote = false;
        t0 = clk::now();
        std::thread signaller(
            [&]
            {
                std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
                wrote = signal_efd( extra );
            } );
        CHECK( t, r.set.wait_any( 500, extra ) );
        const int64_t woken_ms = elapsed_ms( t0 );
        signaller.join();
        CHECK( t, wrote && woken_ms < 250 );
        CHECK( t, drain_efd( extra ) );

        // The wake fd and extra_fd are indexed independently: either one alone ends the wait.
        r.set.set_wake_fd( wake );
        CHECK( t, signal_efd( extra ) );
        t0 = clk::now();
        CHECK( t, r.set.wait_any( 500, extra ) );
        CHECK( t, elapsed_ms( t0 ) < 250 );
        CHECK( t, drain_efd( extra ) && signal_efd( wake ) );
        t0 = clk::now();
        CHECK( t, r.set.wait_any( 500, extra ) );
        CHECK( t, elapsed_ms( t0 ) < 250 );
        CHECK( t, drain_efd( wake ) );
        t0 = clk::now();
        CHECK( t, r.set.wait_any( 30, extra ) );  // both idle: only the timeout ends it
        CHECK( t, elapsed_ms( t0 ) >= 29 );

        for ( const int fd : { extra, wake, p0[0], p0[1], p1[0], p1[1] } )
            ::close( fd );
    }

    void wait_extra_fd_only( TestRun& t )
    {
        Rig r;
        r.live( 1 );
        const int extra = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        const int wake = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        int src[2] { -1, -1 };
        CHECK( t, extra >= 0 && wake >= 0 && ::pipe2( src, O_CLOEXEC ) == 0 );
        CHECK( t, !r.set.wait_extra_fd( 2000, -1 ) );

        // A ready source does not end this wait: only the timeout does.
        r.dev[0].poll_fd = src[0];
        const char b = 1;
        CHECK( t, ::write( src[1], &b, 1 ) == 1 );
        auto t0 = clk::now();
        CHECK( t, r.set.wait_extra_fd( 30, extra ) );
        CHECK( t, elapsed_ms( t0 ) >= 29 );

        // extra_fd signalled by a second thread during the wait.
        bool wrote = false;
        t0 = clk::now();
        std::thread signaller(
            [&]
            {
                std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
                wrote = signal_efd( extra );
            } );
        CHECK( t, r.set.wait_extra_fd( 2000, extra ) );
        const int64_t woken_ms = elapsed_ms( t0 );
        signaller.join();
        CHECK( t, wrote && woken_ms < 500 );
        CHECK( t, drain_efd( extra ) );

        // The wake fd ends the wait while extra_fd is idle.
        r.set.set_wake_fd( wake );
        CHECK( t, signal_efd( wake ) );
        t0 = clk::now();
        CHECK( t, r.set.wait_extra_fd( 2000, extra ) );
        CHECK( t, elapsed_ms( t0 ) < 500 );
        CHECK( t, drain_efd( wake ) );

        // A broken extra_fd: false, so the caller paces itself. POLLHUP, POLLERR, then POLLNVAL.
        int hup[2] { -1, -1 };
        int err[2] { -1, -1 };
        CHECK( t, ::pipe2( hup, O_CLOEXEC ) == 0 && ::pipe2( err, O_CLOEXEC ) == 0 );
        ::close( hup[1] );
        ::close( err[0] );
        CHECK( t, !r.set.wait_extra_fd( 2000, hup[0] ) );
        CHECK( t, !r.set.wait_extra_fd( 2000, err[1] ) );
        const int closed_fd = hup[0];
        ::close( closed_fd );
        CHECK( t, !r.set.wait_extra_fd( 2000, closed_fd ) );

        for ( const int fd : { extra, wake, src[0], src[1], err[1] } )
            ::close( fd );
    }

    // B2: invalid/closed or errored wake_fd / extra_fd must return false so the caller paces instead of busy-spinning.
    void wait_broken_wake_and_extra_fd( TestRun& t )
    {
        Rig r;
        r.live( 1 );
        int src[2] { -1, -1 };
        int hup[2] { -1, -1 };
        const int good_extra = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        const int good_wake = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        const int bad_fd = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        CHECK( t, ::pipe2( src, O_CLOEXEC ) == 0 && ::pipe2( hup, O_CLOEXEC ) == 0 );
        CHECK( t, good_extra >= 0 && good_wake >= 0 && bad_fd >= 0 );
        ::close( bad_fd );  // triggers POLLNVAL
        r.dev[0].poll_fd = src[0];

        // Closed wake_fd -> POLLNVAL in wait_any() and wait_extra_fd().
        r.set.set_wake_fd( bad_fd );
        CHECK( t, !r.set.wait_any( 50 ) );
        CHECK( t, !r.set.wait_any( 50, good_extra ) );
        CHECK( t, !r.set.wait_extra_fd( 50, good_extra ) );

        // Closed extra_fd -> POLLNVAL in wait_any() and wait_extra_fd().
        r.set.set_wake_fd( good_wake );
        CHECK( t, !r.set.wait_any( 50, bad_fd ) );
        CHECK( t, !r.set.wait_extra_fd( 50, bad_fd ) );

        // Both POLLIN and POLLHUP set on extra_fd -> error bits checked before POLLIN.
        const char b = 1;
        CHECK( t, ::write( hup[1], &b, 1 ) == 1 );
        ::close( hup[1] );
        CHECK( t, !r.set.wait_any( 50, hup[0] ) );
        CHECK( t, !r.set.wait_extra_fd( 50, hup[0] ) );

        for ( const int fd : { good_extra, good_wake, src[0], src[1], hup[0] } )
            ::close( fd );
    }

    // The policy of SourceSupervisor::handle_failure(): only Errc::Lost on a configured channel detaches.
    void failure_policy( TestRun& t )
    {
        CHECK( t, classify_source_failure( Errc::Lost, 0, 2 ) == SourceFailure::Detach );
        CHECK( t, classify_source_failure( Errc::Lost, 1, 2 ) == SourceFailure::Detach );
        CHECK( t, classify_source_failure( Errc::Lost, -1, 2 ) == SourceFailure::BadChannel );
        CHECK( t, classify_source_failure( Errc::Lost, 2, 2 ) == SourceFailure::BadChannel );
        CHECK( t, classify_source_failure( Errc::Lost, 0, 0 ) == SourceFailure::BadChannel );
        // Any other code is fatal whatever channel it names.
        for ( const Errc code : { Errc::Absent, Errc::Busy, Errc::Timeout, Errc::Invalid, Errc::Failed } )
            CHECK( t, classify_source_failure( code, 0, 2 ) == SourceFailure::Fatal );
        CHECK( t, classify_source_failure( Errc::Failed, -1, 2 ) == SourceFailure::Fatal );
    }
}  // namespace

void test_source_set( TestRun& t )
{
    configure( t );
    failure_policy( t );
    round_robin( t );
    errno_mapping( t );
    stall_detector( t );
    stall_via_poll_fd( t );
    blocking( t );
    absent_mask( t );
    busy_nodes( t );
    wait_any_poll( t );
    wait_any_round_robin( t );
    wait_any_wake_fd( t );
    wait_any_extra_fd( t );
    wait_extra_fd_only( t );
    wait_broken_wake_and_extra_fd( t );
}
