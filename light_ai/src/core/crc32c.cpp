// SPDX-License-Identifier: MIT
// src/core/crc32c.cpp
// Castagnoli CRC32C (0x82F63B78): ARMv8.2-A hardware instructions + portable constexpr lookup table.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>

#include "core/crc32c.hpp"

namespace
{
    constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept
    {
        std::array<uint32_t, 256> table{};
        for ( uint32_t i = 0u; i < 256u; ++i )
        {
            uint32_t crc = i;
            for ( uint32_t bit = 0u; bit < 8u; ++bit )
            {
                const uint32_t mask = 0u - ( crc & 1u );
                crc = ( crc >> 1u ) ^ ( core::kCrc32cPolyReversed & mask );
            }
            table[i] = crc;
        }
        return table;
    }

    constexpr std::array<uint32_t, 256> kCrc32cTable = make_crc32c_table();

#if defined( __aarch64__ ) && defined( __ARM_FEATURE_CRC32 )
    inline uint32_t crc32c_hw_u64( uint32_t crc, const uint64_t value ) noexcept
    {
        __asm__( "crc32cx %w0, %w0, %x1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    inline uint32_t crc32c_hw_u32( uint32_t crc, const uint32_t value ) noexcept
    {
        __asm__( "crc32cw %w0, %w0, %w1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    inline uint32_t crc32c_hw_u16( uint32_t crc, const uint16_t value ) noexcept
    {
        __asm__( "crc32ch %w0, %w0, %w1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    inline uint32_t crc32c_hw_u8( uint32_t crc, const uint8_t value ) noexcept
    {
        __asm__( "crc32cb %w0, %w0, %w1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    uint32_t crc32c_update_hw( const uint32_t prev_crc, const uint8_t* ptr, size_t remaining ) noexcept
    {
        uint32_t crc = prev_crc ^ core::kCrc32cInit;

        while ( remaining >= 8u )
        {
            uint64_t chunk = 0u;
            std::memcpy( &chunk, ptr, sizeof( chunk ) );
            crc = crc32c_hw_u64( crc, chunk );
            ptr += sizeof( chunk );
            remaining -= sizeof( chunk );
        }
        if ( remaining >= 4u )
        {
            uint32_t chunk = 0u;
            std::memcpy( &chunk, ptr, sizeof( chunk ) );
            crc = crc32c_hw_u32( crc, chunk );
            ptr += sizeof( chunk );
            remaining -= sizeof( chunk );
        }
        if ( remaining >= 2u )
        {
            uint16_t chunk = 0u;
            std::memcpy( &chunk, ptr, sizeof( chunk ) );
            crc = crc32c_hw_u16( crc, chunk );
            ptr += sizeof( chunk );
            remaining -= sizeof( chunk );
        }
        if ( remaining >= 1u )
        {
            crc = crc32c_hw_u8( crc, *ptr );
        }

        return crc ^ core::kCrc32cInit;
    }
#endif
}  // namespace

namespace core
{
    uint32_t crc32c_update_sw( const uint32_t prev_crc, const void* const data, const size_t len ) noexcept
    {
        if ( data == nullptr || len == 0u )
        {
            return prev_crc;
        }

        const auto* const bytes = static_cast<const uint8_t*>( data );
        const uint32_t crc = std::accumulate( bytes, bytes + len, uint32_t { prev_crc ^ kCrc32cInit },
                                              []( const uint32_t acc, const uint8_t byte ) noexcept {
                                                  const uint32_t idx = ( acc ^ static_cast<uint32_t>( byte ) ) & 0xFFu;
                                                  return ( acc >> 8u ) ^ kCrc32cTable[idx];
                                              } );
        return crc ^ kCrc32cInit;
    }

    uint32_t crc32c_sw( const void* const data, const size_t len ) noexcept
    {
        return crc32c_update_sw( 0u, data, len );
    }

    uint32_t crc32c_update( const uint32_t prev_crc, const void* const data, const size_t len ) noexcept
    {
        if ( data == nullptr || len == 0u )
        {
            return prev_crc;
        }

#if defined( __aarch64__ ) && defined( __ARM_FEATURE_CRC32 )
        return crc32c_update_hw( prev_crc, static_cast<const uint8_t*>( data ), len );
#else
        return crc32c_update_sw( prev_crc, data, len );
#endif
    }

    uint32_t crc32c( const void* const data, const size_t len ) noexcept
    {
        return crc32c_update( 0u, data, len );
    }

    bool crc32c_has_hw() noexcept
    {
#if defined( __aarch64__ ) && defined( __ARM_FEATURE_CRC32 )
        return true;
#else
        return false;
#endif
    }
}  // namespace core
