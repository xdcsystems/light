// The RtspJitterPacer hand-off of NetRtspSource between its rx and pacer
// threads, through the production wait (platform/rtsp_jitter_wait.hpp), also
// under ThreadSanitizer (light_ai_tests_tsan).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>
#include <vector>

#include "check.hpp"
#include "core/perf_clock.hpp"
#include "core/rtsp_jitter_pacer.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/rtsp_jitter_wait.hpp"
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

    void push( Shared& s, uint64_t seq, bool key )
    {
        uint8_t bytes[sizeof( seq )];
        std::memcpy( bytes, &seq, sizeof( seq ) );
        const std::lock_guard<PiMutex> lk( s.mx );
        s.pacer.push( bytes, sizeof( bytes ), now_us(), key );
        s.cv.notify_one();
    }

    void corrupt( Shared& s )
    {
        const std::lock_guard<PiMutex> lk( s.mx );
        s.pacer.on_corrupt();
        s.cv.notify_one();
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
        const JitterHandoff handoff { s.mx, s.cv, s.pacer, s.stop, s.rx_done, s.worker_stop };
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
    restart( s );
    CHECK( t, s.pacer.init( 3 ).ok() );
    stress( t, s, 600 );
}
