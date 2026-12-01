// The RtspJitterPacer hand-off of NetRtspSource between its rx and pacer
// threads, through the production push and wait (platform/rtsp_jitter_wait.hpp),
// and the StackThread of the pacer; also under ThreadSanitizer
// (light_ai_tests_tsan).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <vector>

#include "check.hpp"
#include "core/perf_clock.hpp"
#include "core/rtsp_jitter_pacer.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/rtsp_jitter_wait.hpp"
#include "platform/stack_thread.hpp"
#include "suites.hpp"

namespace
{
    using light_ai::platform::PiMutex;

    // The members NetRtspSource shares between the two threads.
    struct Shared
    {
        PiMutex mx;
        light_ai::platform::PiCondVar cv;
        RtspJitterPacer pacer;
        bool stop = false;
        bool rx_done = false;
        std::atomic<bool> worker_stop { false };
        std::vector<uint8_t> pace_au;
    };

    // What the pacer thread saw; read after its join.
    struct Seen
    {
        uint64_t units = 0;
        uint64_t resyncs = 0;
        uint64_t last_seq = 0;
        bool chain_ok = true;  // sequence numbers increase, and a hole is followed by a key unit or a Resync
        int64_t cpu_us = 0;    // CPU time of the pacer thread
    };

    int64_t now_us()
    {
        return steady_us( PerfClock::now() );
    }

    int64_t thread_cpu_us()
    {
        timespec ts {};
        ::clock_gettime( CLOCK_THREAD_CPUTIME_ID, &ts );
        return int64_t { ts.tv_sec } * 1000000 + ts.tv_nsec / 1000;
    }

    JitterHandoff handoff_of( Shared& s )
    {
        return { s.mx, s.cv, s.pacer, s.stop, s.rx_done, s.worker_stop };
    }

    // ahead_us: the unit's clock time against now.
    void push( Shared& s, uint64_t seq, bool key, int64_t ahead_us = 0 )
    {
        uint8_t bytes[sizeof( seq )];
        std::memcpy( bytes, &seq, sizeof( seq ) );
        push_paced_unit( handoff_of( s ), bytes, sizeof( bytes ), now_us() + ahead_us, key );
    }

    void corrupt( Shared& s )
    {
        drop_paced_units( handoff_of( s ) );
    }

    void finish_rx( Shared& s )
    {
        const std::lock_guard<PiMutex> lk( s.mx );
        s.rx_done = true;
        s.cv.notify_all();
    }

    void ask_stop( Shared& s )
    {
        s.worker_stop.store( true, std::memory_order_release );
        const std::lock_guard<PiMutex> lk( s.mx );
        s.stop = true;
        s.cv.notify_all();
    }

    // As close_session() does, with both threads joined.
    void restart( Shared& s )
    {
        s.stop = false;
        s.rx_done = false;
        s.worker_stop.store( false, std::memory_order_release );
        s.pacer.clear();
        s.pace_au.clear();
    }

    void pace( Shared& s, Seen& seen )
    {
        const JitterHandoff handoff = handoff_of( s );
        PacedUnit next;
        bool reset_seen = true;
        while ( wait_paced_unit( handoff, s.pace_au, next ) )
        {
            if ( next.resync )
            {
                ++seen.resyncs;
                reset_seen = true;
                continue;
            }
            uint64_t seq = 0;
            const bool sized = s.pace_au.size() == sizeof( seq );
            if ( sized )
                std::memcpy( &seq, s.pace_au.data(), sizeof( seq ) );
            seen.chain_ok = seen.chain_ok && sized && seq > seen.last_seq
                            && ( reset_seen || next.unit.is_key || seq == seen.last_seq + 1 );
            seen.last_seq = seq;
            ++seen.units;
            reset_seen = false;
        }
        seen.cpu_us = thread_cpu_us();
    }

    // An rx thread with bursts, pauses and damaged units against the pacer; the end is the rx side's own.
    void stress( TestRun& t, Shared& s, uint64_t units )
    {
        Seen seen;
        std::thread pacer( pace, std::ref( s ), std::ref( seen ) );
        std::thread rx( [&s, units] {
            for ( uint64_t seq = 1; seq <= units; ++seq )
            {
                push( s, seq, seq % 17 == 1 );
                if ( seq % 97 == 0 )
                    corrupt( s );
                if ( seq % 40 > 30 )
                    continue;  // a burst
                std::this_thread::sleep_for( std::chrono::microseconds( seq % 113 == 0 ? 8000 : 100 ) );
            }
            finish_rx( s );
        } );
        rx.join();
        pacer.join();
        CHECK( t, seen.chain_ok );
        CHECK( t, seen.units > 0 && seen.units <= units && seen.resyncs > 0 );
        CHECK( t, s.pacer.empty() );
    }

    // The rx side ends with units still queued: they are paced to the end, asleep in between.
    void tail_after_rx_end( TestRun& t, Shared& s )
    {
        restart( s );
        CHECK( t, s.pacer.init( 200 ).ok() );
        Seen seen;
        const int64_t start = now_us();
        std::thread pacer( pace, std::ref( s ), std::ref( seen ) );
        for ( uint64_t seq = 1; seq <= 3; ++seq )
            push( s, seq, seq == 1 );
        std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
        finish_rx( s );
        pacer.join();
        CHECK( t, seen.units == 3 && seen.chain_ok );
        CHECK( t, now_us() - start >= 200000 );
        CHECK( t, seen.cpu_us < 100000 );  // a spin would burn the whole 190 ms
    }

    // A teardown during a long timed wait, and during the wait on an empty ring: both end at once.
    void stop_while_waiting( TestRun& t, Shared& s, bool queued )
    {
        restart( s );
        CHECK( t, s.pacer.init( 500 ).ok() );
        Seen seen;
        std::thread pacer( pace, std::ref( s ), std::ref( seen ) );
        if ( queued )
            push( s, 1, true );
        std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
        const int64_t asked = now_us();
        ask_stop( s );
        pacer.join();
        CHECK( t, now_us() - asked < 250000 );
        CHECK( t, seen.units == 0 && s.pacer.depth() == ( queued ? 1 : 0 ) );  // the queued unit is not decoded
    }

    // A unit behind the awaited head wakes nobody, unless the ring then spans too much: the long wait ends at once.
    void overflow_wakes_a_timed_wait( TestRun& t, Shared& s )
    {
        restart( s );
        CHECK( t, s.pacer.init( 500 ).ok() );
        Seen seen;
        std::thread pacer( pace, std::ref( s ), std::ref( seen ) );
        push( s, 1, true );
        std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
        push( s, 2, false, 600000 );  // over B + kOverflowSlackUs behind the head, which is due 480 ms from now
        std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
        ask_stop( s );
        pacer.join();
        CHECK( t, seen.units == 1 && seen.last_seq == 1 && s.pacer.depth() == 1 );
    }

    // What a StackThread runs: its own stack size, as the C library reports it.
    struct StackProbe
    {
        void run() noexcept
        {
            pthread_attr_t attr;
            if ( ::pthread_getattr_np( ::pthread_self(), &attr ) != 0 )
                return;
            ::pthread_attr_getstacksize( &attr, &stack_bytes );
            ::pthread_attr_destroy( &attr );
            ++runs;
        }

    public:
        size_t stack_bytes = 0;
        int runs = 0;
    };

    // Apart from CHECK: the macro would split the template argument list.
    Status probe_on( StackThread& th, StackProbe& probe, size_t stack_bytes )
    {
        return th.start<StackProbe, &StackProbe::run>( probe, stack_bytes );
    }

    void stack_thread( TestRun& t )
    {
        constexpr size_t stack = size_t { 512 } * 1024;
        StackProbe probe;
        StackThread th;
        CHECK( t, !th.joinable() );
        th.join();  // nothing to join
        CHECK( t, probe_on( th, probe, stack ).ok() && th.joinable() );
        // A second start joins the first thread.
        CHECK( t, probe_on( th, probe, stack ).ok() && th.joinable() );
        th.join();
        CHECK( t, !th.joinable() && probe.runs == 2 );
        // Far from the 8 MiB default; the sanitizer or the C library may round it a little.
        CHECK( t, probe.stack_bytes >= stack - 64 * 1024 && probe.stack_bytes <= 2 * stack );
        // Under PTHREAD_STACK_MIN: raised, not refused.
        CHECK( t, probe_on( th, probe, 1 ).ok() );
        th.join();
        CHECK( t, probe.runs == 3 );
        // A stack over the address space: no thread, nothing to join.
        CHECK( t, !probe_on( th, probe, size_t { 1 } << 50 ).ok() && !th.joinable() );
        // The destructor joins.
        {
            StackThread scoped;
            CHECK( t, probe_on( scoped, probe, stack ).ok() );
        }
        CHECK( t, probe.runs == 4 );
    }

    // retire(): worker_stop alone, no notify. The rx thread notices it and ends, which wakes the pacer.
    void retire_while_waiting( TestRun& t, Shared& s )
    {
        restart( s );
        CHECK( t, s.pacer.init( 500 ).ok() );
        Seen seen;
        std::thread pacer( pace, std::ref( s ), std::ref( seen ) );
        std::thread rx( [&s] {
            uint64_t seq = 0;
            while ( !s.worker_stop.load( std::memory_order_acquire ) && seq < 100000 )
            {
                ++seq;
                if ( seq <= 5 )
                    push( s, seq, seq == 1 );
                std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
            }
            finish_rx( s );
        } );
        std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
        const int64_t asked = now_us();
        s.worker_stop.store( true, std::memory_order_release );
        rx.join();
        pacer.join();
        CHECK( t, now_us() - asked < 250000 );
        CHECK( t, seen.units == 0 );
    }
}  // namespace

void test_rtsp_jitter_threads( TestRun& t )
{
    Shared s;
    CHECK( t, s.pacer.init( 3 ).ok() );
    s.pace_au.reserve( RtspJitterPacer::kMaxAuBytes );
    // Reconnects on one object: clear(), then both threads again.
    for ( int session = 0; session < 5; ++session )
    {
        restart( s );
        stress( t, s, 600 );
    }
    tail_after_rx_end( t, s );
    stop_while_waiting( t, s, true );
    stop_while_waiting( t, s, false );
    retire_while_waiting( t, s );
    overflow_wakes_a_timed_wait( t, s );
    stack_thread( t );
    restart( s );
    CHECK( t, s.pacer.init( 3 ).ok() );
    stress( t, s, 600 );
}
