// SPDX-License-Identifier: MIT
// src/core/crc32c.cpp
// Castagnoli CRC32C (0x82F63B78): ARMv8.2-A hardware instructions (3-way crc32cx + PMULL fold)
// and portable constexpr lookup table.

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
        // NOLINTNEXTLINE(hicpp-no-assembler): ARMv8.2-A CRC32C without <arm_acle.h> in core/
        __asm__( "crc32cx %w0, %w0, %x1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    inline uint32_t crc32c_hw_u32( uint32_t crc, const uint32_t value ) noexcept
    {
        // NOLINTNEXTLINE(hicpp-no-assembler): ARMv8.2-A CRC32C without <arm_acle.h> in core/
        __asm__( "crc32cw %w0, %w0, %w1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    inline uint32_t crc32c_hw_u16( uint32_t crc, const uint16_t value ) noexcept
    {
        // NOLINTNEXTLINE(hicpp-no-assembler): ARMv8.2-A CRC32C without <arm_acle.h> in core/
        __asm__( "crc32ch %w0, %w0, %w1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

    inline uint32_t crc32c_hw_u8( uint32_t crc, const uint8_t value ) noexcept
    {
        // NOLINTNEXTLINE(hicpp-no-assembler): ARMv8.2-A CRC32C without <arm_acle.h> in core/
        __asm__( "crc32cb %w0, %w0, %w1" : "+r"( crc ) : "r"( value ) );
        return crc;
    }

#if defined( __ARM_FEATURE_CRYPTO )
    constexpr uint32_t gf2_mul_mod( uint32_t a, uint32_t b ) noexcept
    {
        uint32_t res = 0u;
        for ( uint32_t bit = 0u; bit < 32u; ++bit )
        {
            const uint32_t take = 0u - ( ( a >> 31u ) & 1u );
            res ^= ( b & take );
            a <<= 1u;
            const uint32_t wrap = 0u - ( b & 1u );
            b = ( b >> 1u ) ^ ( core::kCrc32cPolyReversed & wrap );
        }
        return res;
    }

    constexpr uint32_t gf2_pow_x_mod( uint32_t exp ) noexcept
    {
        uint32_t res = 0x80000000u;
        uint32_t base = 0x40000000u;
        while ( exp > 0u )
        {
            if ( ( exp & 1u ) != 0u )
            {
                res = gf2_mul_mod( res, base );
            }
            base = gf2_mul_mod( base, base );
            exp >>= 1u;
        }
        return res;
    }

    constexpr size_t kStripeBytes = 1024u;
    constexpr size_t kBlockBytes = 3u * kStripeBytes;
    constexpr size_t kStripeChunks = kStripeBytes / sizeof( uint64_t );
    constexpr uint32_t kShift1024 = gf2_pow_x_mod( ( 8u * 1024u ) - 33u );
    constexpr uint32_t kShift2048 = gf2_pow_x_mod( ( 8u * 2048u ) - 33u );
    static_assert( kShift1024 == 0x170076FAu, "CRC32C x^(8*1024-33) mod P mismatch" );
    static_assert( kShift2048 == 0xA51B6135u, "CRC32C x^(8*2048-33) mod P mismatch" );

    inline uint64_t pmull_u64_lo( uint64_t a, const uint64_t b ) noexcept
    {
        // NOLINTNEXTLINE(hicpp-no-assembler): ARMv8.2-A PMULL without <arm_neon.h> in core/
        __asm__(
            "fmov d0, %x0\n\t"
            "fmov d1, %x1\n\t"
            "pmull v0.1q, v0.1d, v1.1d\n\t"
            "fmov %x0, d0"
            : "+r"( a )
            : "r"( b )
            : "v0", "v1" );
        return a;
    }

    inline uint64_t pmull_u32( const uint32_t a, const uint32_t b ) noexcept
    {
        return pmull_u64_lo( a, b );
    }

    uint32_t crc32c_fold_3072( const uint32_t crc, const uint8_t* const ptr ) noexcept
    {
        uint32_t crc0 = crc;
        uint32_t crc1 = 0u;
        uint32_t crc2 = 0u;
        for ( size_t i = 0u; i < kStripeChunks; ++i )
        {
            const size_t off = i * sizeof( uint64_t );
            uint64_t v0 = 0u;
            uint64_t v1 = 0u;
            uint64_t v2 = 0u;
            std::memcpy( &v0, ptr + off, sizeof( v0 ) );
            std::memcpy( &v1, ptr + kStripeBytes + off, sizeof( v1 ) );
            std::memcpy( &v2, ptr + ( 2u * kStripeBytes ) + off, sizeof( v2 ) );
            crc0 = crc32c_hw_u64( crc0, v0 );
            crc1 = crc32c_hw_u64( crc1, v1 );
            crc2 = crc32c_hw_u64( crc2, v2 );
        }
        const uint64_t folded = pmull_u32( crc0, kShift2048 ) ^ pmull_u32( crc1, kShift1024 );
        return crc32c_hw_u64( 0u, folded ) ^ crc2;
    }
#endif

    uint32_t crc32c_update_hw( const uint32_t prev_crc, const uint8_t* ptr, size_t remaining ) noexcept
    {
        uint32_t crc = prev_crc ^ core::kCrc32cInit;

#if defined( __ARM_FEATURE_CRYPTO )
        while ( remaining >= kBlockBytes )
        {
            crc = crc32c_fold_3072( crc, ptr );
            ptr += kBlockBytes;
            remaining -= kBlockBytes;
        }
#endif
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
