// SPDX-License-Identifier: MIT
// include/core/spsc_ring.hpp
// Zero-allocation lock-free single-producer single-consumer (SPSC) ring buffer.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>

#include "core/non_copyable.hpp"

template <typename T, std::size_t Capacity>
class SpscRing : private NonMovable<SpscRing<T, Capacity>>
{
    static_assert( ( Capacity >= 2u ) && ( ( Capacity & ( Capacity - 1u ) ) == 0u ),
                   "SpscRing Capacity must be a power of two >= 2" );
    static_assert( std::is_trivially_copyable_v<T>, "SpscRing T must be trivially copyable" );

public:
    SpscRing() noexcept = default;

    // Producer-only: copies up to `count` items into the ring without blocking.
    std::size_t push_n( const T* const src, const std::size_t count ) noexcept
    {
        if ( src == nullptr || count == 0u )
        {
            return 0u;
        }
        constexpr std::size_t mask = Capacity - 1u;
        const std::size_t w = write_idx_.load( std::memory_order_relaxed );
        const std::size_t r = read_idx_.load( std::memory_order_acquire );
        const std::size_t free_slots = Capacity - ( w - r );
        const std::size_t to_write = std::min( count, free_slots );
        if ( to_write == 0u )
        {
            return 0u;
        }
        const std::size_t pos = w & mask;
        const std::size_t first = std::min( to_write, Capacity - pos );
        std::copy_n( src, first, buf_.data() + pos );
        const std::size_t second = to_write - first;
        if ( second > 0u )
        {
            std::copy_n( src + first, second, buf_.data() );
        }
        write_idx_.store( w + to_write, std::memory_order_release );
        return to_write;
    }

    // Producer-only: atomically pushes all `count` items or none (false if free_slots < count).
    bool push_all( const T* const src, const std::size_t count ) noexcept
    {
        if ( count == 0u )
        {
            return true;
        }
        if ( src == nullptr )
        {
            return false;
        }
        constexpr std::size_t mask = Capacity - 1u;
        const std::size_t w = write_idx_.load( std::memory_order_relaxed );
        const std::size_t r = read_idx_.load( std::memory_order_acquire );
        const std::size_t free_slots = Capacity - ( w - r );
        if ( free_slots < count )
        {
            return false;
        }
        const std::size_t pos = w & mask;
        const std::size_t first = std::min( count, Capacity - pos );
        std::copy_n( src, first, buf_.data() + pos );
        const std::size_t second = count - first;
        if ( second > 0u )
        {
            std::copy_n( src + first, second, buf_.data() );
        }
        write_idx_.store( w + count, std::memory_order_release );
        return true;
    }

    // Consumer-only: pops up to `count` items from the ring without blocking.
    std::size_t pop_n( T* const dst, const std::size_t count ) noexcept
    {
        if ( dst == nullptr || count == 0u )
        {
            return 0u;
        }
        constexpr std::size_t mask = Capacity - 1u;
        const std::size_t r = read_idx_.load( std::memory_order_relaxed );
        const std::size_t w = write_idx_.load( std::memory_order_acquire );
        const std::size_t avail = w - r;
        const std::size_t to_read = std::min( count, avail );
        if ( to_read == 0u )
        {
            return 0u;
        }
        const std::size_t pos = r & mask;
        const std::size_t first = std::min( to_read, Capacity - pos );
        std::copy_n( buf_.data() + pos, first, dst );
        const std::size_t second = to_read - first;
        if ( second > 0u )
        {
            std::copy_n( buf_.data(), second, dst + first );
        }
        read_idx_.store( r + to_read, std::memory_order_release );
        return to_read;
    }

    // Consumer-only: discards all currently queued items atomically.
    void discard_all() noexcept
    {
        const std::size_t w = write_idx_.load( std::memory_order_acquire );
        read_idx_.store( w, std::memory_order_release );
    }

    // Single-threaded reset (call only before starting threads or after join).
    void clear() noexcept
    {
        write_idx_.store( 0u, std::memory_order_relaxed );
        read_idx_.store( 0u, std::memory_order_relaxed );
    }

    std::size_t size_approx() const noexcept
    {
        const std::size_t r = read_idx_.load( std::memory_order_acquire );
        const std::size_t w = write_idx_.load( std::memory_order_acquire );
        return std::min( w - r, Capacity );
    }

    constexpr std::size_t capacity() const noexcept { return Capacity; }

private:
    std::array<T, Capacity> buf_ {};
    alignas( 64 ) std::atomic<std::size_t> write_idx_ { 0u };
    alignas( 64 ) std::atomic<std::size_t> read_idx_ { 0u };
};
