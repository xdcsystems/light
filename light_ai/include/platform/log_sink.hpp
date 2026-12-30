// AsyncLogSink: lock-free MPSC bounded ring buffer drained by a SCHED_OTHER
// background thread pinned to Cortex-A55 (cpu0-3), eliminating mutex/I/O
// priority inversion from RT threads. Drop-on-overflow with atomic counter.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <ostream>
#include <poll.h>
#include <thread>

#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "platform/cpu_pin.hpp"
#include "platform/event_fd.hpp"
#include "platform/joining_thread.hpp"

namespace light_ai
{
namespace platform
{
namespace detail
{
inline void pin_drainer_a55() noexcept
{
    static_cast<void>( pin_current_thread_cores( 0, 3 ) );
}

inline void cpu_relax() noexcept
{
#if defined( __aarch64__ )
    // NOLINTNEXTLINE(hicpp-no-assembler): ARMv8 spin-wait hint for lock-free contention
    __asm__ volatile( "yield" ::: "memory" );
#elif defined( __x86_64__ )
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}
}  // namespace detail

class AsyncLogSink : private NonMovable<AsyncLogSink>
{
public:
    enum
    {
        kCapacity = 512,
        kMask = kCapacity - 1,
        kMaxLineBytes = 504  // 8 B header + 504 B payload = 512 B (exact 8 cache lines)
    };
    static_assert( ( kCapacity & kMask ) == 0, "AsyncLogSink::kCapacity must be power of two" );

public:
    AsyncLogSink( std::ostream& out, std::ostream& err, bool pin_to_a55 = true )
      : out_( out ), err_( err ), pin_to_a55_( pin_to_a55 )
    {
        for ( uint32_t i = 0; i < kCapacity; ++i )
            slots_[i].seq.store( i, std::memory_order_relaxed );
        static_cast<void>( wake_.open() );  // on failure the drainer falls back to a timed wait
        drainer_ = JoiningThread( [this]() noexcept { drain_loop(); } );
    }

    ~AsyncLogSink()
    {
        stop_.store( true, std::memory_order_release );
        wake_.signal();
        drainer_.join();
    }

    LogSinkFn sink_fn() noexcept;

    bool push( bool is_err, const char* data, std::size_t len ) noexcept
    {
        if ( data == nullptr || len == 0 )
            return true;
        uint32_t pos = head_.load( std::memory_order_relaxed );
        bool done = false;
        bool ok = false;
        while ( !done )
        {
            Slot& slot = slots_[pos & kMask];
            const uint32_t seq = slot.seq.load( std::memory_order_acquire );
            const int32_t diff = static_cast<int32_t>( seq - pos );
            if ( diff == 0 )
            {
                if ( head_.compare_exchange_weak( pos, pos + 1, std::memory_order_relaxed ) )
                {
                    const std::size_t n = std::min<std::size_t>( len, kMaxLineBytes );
                    slot.is_err = is_err;
                    slot.len = static_cast<uint16_t>( n );
                    std::memcpy( slot.data.data(), data, n );
                    if ( len > n && data[len - 1] == '\n' )
                        slot.data[n - 1] = '\n';  // a cut line still ends its line
                    slot.seq.store( pos + 1, std::memory_order_release );
                    ok = true;
                    done = true;
                }
                continue;
            }
            if ( diff < 0 )
            {
                dropped_.fetch_add( 1, std::memory_order_relaxed );
                total_dropped_.fetch_add( 1, std::memory_order_relaxed );
                ok = false;
                done = true;
                continue;
            }
            detail::cpu_relax();
            pos = head_.load( std::memory_order_relaxed );
        }
        wake_if_parked();
        return ok;
    }

    uint64_t dropped_count() const noexcept { return total_dropped_.load( std::memory_order_relaxed ); }

private:
    struct alignas( 64 ) Slot
    {
        std::atomic<uint32_t> seq { 0 };
        bool is_err = false;
        uint16_t len = 0;
        std::array<char, kMaxLineBytes> data {};
    };

private:
    // Producer half of the parking protocol: no mutex, no allocation, and a system call only for the first push after
    // the drainer parked. A seq_cst fence orders prior slot/drop/stop writes before parked_.exchange(false) against
    // the drainer's matching fence between parked_.exchange(true) and has_work() (Dekker protocol).
    void wake_if_parked() noexcept
    {
        std::atomic_thread_fence( std::memory_order_seq_cst );
        if ( parked_.exchange( false, std::memory_order_acq_rel ) )
            wake_.signal();
    }

    bool has_work() const noexcept
    {
        return slots_[tail_ & kMask].seq.load( std::memory_order_acquire ) == tail_ + 1 ||
               dropped_.load( std::memory_order_relaxed ) != 0 || stop_.load( std::memory_order_acquire );
    }

    // Drainer half: announce, look again, then block until a producer or the destructor signals.
    void park() noexcept
    {
        bool waited = false;
        if ( wake_.valid() )
        {
            static_cast<void>( parked_.exchange( true, std::memory_order_acq_rel ) );
            std::atomic_thread_fence( std::memory_order_seq_cst );
            waited = has_work();
            if ( !waited )
            {
                pollfd pfd { wake_.fd(), POLLIN, 0 };
                waited = ::poll( &pfd, 1, -1 ) >= 0 || errno == EINTR;
            }
            static_cast<void>( parked_.exchange( false, std::memory_order_acq_rel ) );
            wake_.drain();
        }
        // Fallback only: no eventfd at startup, or poll() failed; logging must keep working.
        if ( !waited )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
    }

    bool drain_one() noexcept
    {
        Slot& slot = slots_[tail_ & kMask];
        const uint32_t seq = slot.seq.load( std::memory_order_acquire );
        if ( seq != tail_ + 1 )
            return false;
        try
        {
            std::ostream& os = slot.is_err ? err_ : out_;
            os.write( slot.data.data(), static_cast<std::streamsize>( slot.len ) );
        }
        catch ( const std::exception& )
        {
        }
        slot.seq.store( tail_ + kCapacity, std::memory_order_release );
        ++tail_;
        return true;
    }

    void flush_dropped() noexcept
    {
        const uint64_t d = dropped_.exchange( 0, std::memory_order_relaxed );
        if ( d == 0 )
            return;
        try
        {
            err_ << "log: dropped " << d << " lines\n";
        }
        catch ( const std::exception& )
        {
        }
    }

    void drain_loop() noexcept
    {
        if ( pin_to_a55_ )
            detail::pin_drainer_a55();
        bool drained_any = false;
        while ( !stop_.load( std::memory_order_acquire ) )
        {
            if ( drain_one() )
            {
                drained_any = true;
                continue;
            }
            flush_dropped();
            if ( drained_any )
            {
                try
                {
                    out_.flush();
                    err_.flush();
                }
                catch ( const std::exception& )
                {
                }
                drained_any = false;
            }
            park();
        }
        bool drained = true;
        while ( drained )
            drained = drain_one();
        flush_dropped();
        try
        {
            out_.flush();
            err_.flush();
        }
        catch ( const std::exception& )
        {
        }
    }

private:
    std::ostream& out_;
    std::ostream& err_;
    const bool pin_to_a55_;
    std::array<Slot, kCapacity> slots_ {};
    alignas( 64 ) std::atomic<uint32_t> head_ { 0 };
    alignas( 64 ) uint32_t tail_ = 0;
    alignas( 64 ) std::atomic<uint64_t> dropped_ { 0 };
    std::atomic<uint64_t> total_dropped_ { 0 };
    alignas( 64 ) std::atomic<bool> stop_ { false };
    alignas( 64 ) std::atomic<bool> parked_ { false };
    EventFd wake_;
    JoiningThread drainer_;
};

namespace detail
{
inline void async_log_write_cb( void* ctx, bool is_err, const char* data, std::size_t len ) noexcept
{
    if ( ctx != nullptr )
        static_cast<AsyncLogSink*>( ctx )->push( is_err, data, len );
}
}  // namespace detail

inline LogSinkFn AsyncLogSink::sink_fn() noexcept { return { this, &detail::async_log_write_cb }; }

}  // namespace platform
}  // namespace light_ai
