#include <atomic>
#include <chrono>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "check.hpp"
#include "core/fixed_fmt.hpp"
#include "core/log.hpp"
#include "platform/log_sink.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/posix_mutex.hpp"
#include "suites.hpp"

namespace
{
    // PosixMutex / PosixLockGuard: noexcept, never terminates, mutual exclusion under contention (TSan-verified).
    void test_posix_mutex( TestRun& t )
    {
        static_assert( noexcept( light_ai::platform::PosixMutex{} ) );
        const light_ai::platform::PosixMutex mx;
        CHECK( t, mx.init_ok() );
        CHECK( t, mx.init_error() == 0 );

        constexpr int k_threads = 4;
        constexpr int k_iters = 2000;
        long counter = 0;
        std::atomic<int> lock_failures { 0 };
        std::vector<std::thread> pool;
        pool.reserve( k_threads );
        for ( int id = 0; id < k_threads; ++id )
        {
            pool.emplace_back( [&mx, &counter, &lock_failures]() {
                for ( int n = 0; n < k_iters; ++n )
                {
                    const light_ai::platform::PosixLockGuard lk( mx );
                    if ( !lk.locked() )
                    {
                        lock_failures.fetch_add( 1, std::memory_order_relaxed );
                        continue;
                    }
                    ++counter;
                }
            } );
        }
        for ( std::thread& th : pool )
            th.join();
        CHECK( t, lock_failures.load() == 0 );
        CHECK( t, counter == static_cast<long>( k_threads ) * k_iters );

        const light_ai::platform::PosixLockGuard lk( mx );
        CHECK( t, lk.locked() && lk.rc() == 0 );
    }
}  // namespace

void test_pi_mutex( TestRun& t )
{
    // 1. PiMutex + PiCondVar producer/consumer handoff (TSan-verified).
    {
        light_ai::platform::PiMutex mx;
        CHECK( t, mx.prio_inherit_enabled() );
        light_ai::platform::PiCondVar cv;
        int value = 0;
        bool ready = false;
        bool stop = false;
        int sum = 0;

        std::thread consumer( [&]() {
            for ( bool done = false; !done; )
            {
                std::unique_lock<light_ai::platform::PiMutex> lk( mx );
                cv.wait( lk, [&]() { return ready || stop; } );
                if ( !ready && stop )
                {
                    done = true;
                    continue;
                }
                sum += value;
                ready = false;
                cv.notify_one();
            }
        } );

        for ( int i = 1; i <= 100; ++i )
        {
            std::unique_lock<light_ai::platform::PiMutex> lk( mx );
            cv.wait( lk, [&]() { return !ready; } );
            value = i;
            ready = true;
            cv.notify_one();
        }
        {
            std::unique_lock<light_ai::platform::PiMutex> lk( mx );
            cv.wait( lk, [&]() { return !ready; } );
            stop = true;
            cv.notify_all();
        }
        consumer.join();
        CHECK_EQ( t, sum, 5050 );

        // wait_for timeout check (including non-positive duration -> immediate ETIMEDOUT/exit).
        std::unique_lock<light_ai::platform::PiMutex> lk( mx );
        const bool pred = cv.wait_for( lk, std::chrono::milliseconds( 2 ), []() { return false; } );
        CHECK( t, !pred );
        const bool pred_zero = cv.wait_for( lk, std::chrono::milliseconds( 0 ), []() { return false; } );
        CHECK( t, !pred_zero );
        const bool pred_true = cv.wait_for( lk, std::chrono::milliseconds( 0 ), []() { return true; } );
        CHECK( t, pred_true );
    }

    // 2. AsyncLogSink multi-producer lock-free logging + Fixed/hex formatting.
    {
        std::ostringstream out;
        std::ostringstream err;
        {
            light_ai::platform::AsyncLogSink sink( out, err, false );
            const Log log( sink.sink_fn(), Log::Level::Info );
            log.info() << "fixed=" << Fixed { 12.34, 1 } << " hex=0x" << std::hex << 255 << std::dec << '\n';
            log.warn() << "warn_line\n";

            constexpr int k_threads = 4;
            constexpr int k_lines = 50;
            std::vector<std::thread> pool;
            pool.reserve( k_threads );
            for ( int id = 0; id < k_threads; ++id )
            {
                pool.emplace_back( [&log, id]() {
                    for ( int n = 0; n < k_lines; ++n )
                        log.info() << "async " << id << ' ' << n << '\n';
                } );
            }
            for ( std::thread& th : pool )
                th.join();
        }
        CHECK( t, out.str().find( "fixed=12.3 hex=0xff\n" ) != std::string::npos );
        CHECK( t, err.str().find( "warn_line\n" ) != std::string::npos );
    }

    test_posix_mutex( t );
}
