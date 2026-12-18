// SPDX-License-Identifier: MIT
// Unit tests for core/bit_cast.hpp and core/crc32c.hpp (RFC 3720 vector, incremental updates,
// HW-vs-SW parity across 3072-byte PMULL boundaries, and exhaustive GF(2) basis-vector silicon proof).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "check.hpp"
#include "core/bit_cast.hpp"
#include "core/crc32c.hpp"
#include "suites.hpp"

#if defined( __aarch64__ ) && !defined( __ARM_FEATURE_CRYPTO )
#error "aarch64 unit tests must be compiled with +crypto so PMULL CRC32C folding is active"
#endif

namespace
{
    void check_bit_cast_roundtrip( TestRun& t )
    {
        const uint64_t high_bit = 0xFEDCBA9876543210uLL;
        const auto as_signed = core::bit_cast<int64_t>( high_bit );
        CHECK( t, as_signed < 0 );
        CHECK_EQ( t, core::bit_cast<uint64_t>( as_signed ), high_bit );

        const uint64_t max_u64 = 0xFFFFFFFFFFFFFFFFuLL;
        CHECK_EQ( t, core::bit_cast<int64_t>( max_u64 ), static_cast<int64_t>( -1 ) );
        CHECK_EQ( t, core::bit_cast<uint64_t>( static_cast<int64_t>( -1 ) ), max_u64 );

        const float pi = 3.14159265f;
        const auto pi_bits = core::bit_cast<uint32_t>( pi );
        CHECK_EQ( t, core::bit_cast<float>( pi_bits ), pi );
    }

    void check_crc32c_vectors( TestRun& t )
    {
        const char rfc3720_input[] = "123456789";
        constexpr uint32_t expected_rfc3720 = 0xE3069283u;

        CHECK_EQ( t, core::crc32c_sw( rfc3720_input, 9u ), expected_rfc3720 );
        CHECK_EQ( t, core::crc32c( rfc3720_input, 9u ), expected_rfc3720 );

        // Empty and null inputs preserve seed
        CHECK_EQ( t, core::crc32c( nullptr, 0u ), 0u );
        CHECK_EQ( t, core::crc32c_sw( nullptr, 0u ), 0u );
        CHECK_EQ( t, core::crc32c_update( expected_rfc3720, nullptr, 0u ), expected_rfc3720 );

        // Incremental split matches single-shot
        const uint32_t part1 = core::crc32c_update( 0u, rfc3720_input, 4u );
        const uint32_t combined = core::crc32c_update( part1, rfc3720_input + 4u, 5u );
        CHECK_EQ( t, combined, expected_rfc3720 );

        const uint32_t part1_sw = core::crc32c_update_sw( 0u, rfc3720_input, 1u );
        const uint32_t part2_sw = core::crc32c_update_sw( part1_sw, rfc3720_input + 1u, 3u );
        const uint32_t combined_sw = core::crc32c_update_sw( part2_sw, rfc3720_input + 4u, 5u );
        CHECK_EQ( t, combined_sw, expected_rfc3720 );
    }

    void check_crc32c_hw_sw_parity( TestRun& t )
    {
#if defined( __aarch64__ ) && defined( __ARM_FEATURE_CRC32 )
        CHECK( t, core::crc32c_has_hw() );
#endif
        std::array<uint8_t, 6160> buf{};
        for ( size_t i = 0u; i < buf.size(); ++i )
        {
            buf[i] = static_cast<uint8_t>( ( i * 131u + 17u ) & 0xFFu );
        }

        const size_t lengths[] = {
            0u,    1u,    2u,    3u,    4u,    5u,    7u,    8u,    9u,    15u,   16u,   31u,   63u,   64u,
            255u,  1023u, 1024u, 1025u, 3071u, 3072u, 3073u, 3074u, 3075u, 4097u, 6143u, 6144u, 6145u, 6146u,
        };
        for ( const size_t len : lengths )
        {
            for ( size_t offset = 0u; offset < 8u; ++offset )
            {
                const uint32_t hw_crc = core::crc32c( buf.data() + offset, len );
                const uint32_t sw_crc = core::crc32c_sw( buf.data() + offset, len );
                CHECK_EQ( t, hw_crc, sw_crc );
            }
        }
    }

    void check_crc32c_large_buffers( TestRun& t )
    {
        // Single-shot 65536 bytes at misaligned offset +5
        std::array<uint8_t, 65544> page{};
        for ( size_t i = 0u; i < page.size(); ++i )
        {
            page[i] = static_cast<uint8_t>( ( i * 73u + 29u ) & 0xFFu );
        }
        CHECK_EQ( t, core::crc32c( page.data() + 5u, 65536u ), core::crc32c_sw( page.data() + 5u, 65536u ) );

        // Incremental 1 MiB + 17 bytes using misaligned 4096-byte chunks + 17-byte tail
        uint32_t hw_acc = 0u;
        uint32_t sw_acc = 0u;
        for ( size_t chunk = 0u; chunk < 256u; ++chunk )
        {
            const size_t off = ( chunk % 7u ) + 1u;
            hw_acc = core::crc32c_update( hw_acc, page.data() + off, 4096u );
            sw_acc = core::crc32c_update_sw( sw_acc, page.data() + off, 4096u );
        }
        hw_acc = core::crc32c_update( hw_acc, page.data() + 3u, 17u );
        sw_acc = core::crc32c_update_sw( sw_acc, page.data() + 3u, 17u );
        CHECK_EQ( t, hw_acc, sw_acc );
    }

    void check_crc32c_gf2_basis_3072( TestRun& t )
    {
        constexpr size_t block_bytes = 3072u;
        std::array<uint8_t, block_bytes> buf{};

        // 1. Zero vector
        CHECK_EQ( t, core::crc32c_update( 0u, buf.data(), block_bytes ), core::crc32c_update_sw( 0u, buf.data(), block_bytes ) );

        // 2. All 32 single-bit seed basis vectors
        size_t seed_mismatches = 0u;
        for ( uint32_t k = 0u; k < 32u; ++k )
        {
            const uint32_t seed = 1u << k;
            const uint32_t hw = core::crc32c_update( seed, buf.data(), block_bytes );
            const uint32_t sw = core::crc32c_update_sw( seed, buf.data(), block_bytes );
            if ( hw != sw )
            {
                ++seed_mismatches;
            }
        }
        CHECK_EQ( t, seed_mismatches, 0u );

        // 3. All 24,576 single-bit data basis vectors across the 3072-byte block
        size_t data_mismatches = 0u;
        for ( size_t byte = 0u; byte < block_bytes; ++byte )
        {
            for ( uint32_t bit = 0u; bit < 8u; ++bit )
            {
                buf[byte] = static_cast<uint8_t>( 1u << bit );
                const uint32_t hw = core::crc32c_update( 0u, buf.data(), block_bytes );
                const uint32_t sw = core::crc32c_update_sw( 0u, buf.data(), block_bytes );
                if ( hw != sw )
                {
                    ++data_mismatches;
                }
            }
            buf[byte] = 0u;
        }
        CHECK_EQ( t, data_mismatches, 0u );
    }

    void check_superposition_span( TestRun& t, const size_t len, const size_t offset )
    {
        std::array<uint8_t, 6168> a{};
        std::array<uint8_t, 6168> b{};
        std::array<uint8_t, 6168> ab{};
        const std::array<uint8_t, 6168> zero{};
        for ( size_t i = 0u; i < len; ++i )
        {
            a[offset + i] = static_cast<uint8_t>( ( ( i * 53u ) + 11u ) & 0xFFu );
            b[offset + i] = static_cast<uint8_t>( ( ( i * 97u ) + 23u ) & 0xFFu );
            ab[offset + i] = static_cast<uint8_t>( a[offset + i] ^ b[offset + i] );
        }
        constexpr uint32_t seed_a = 0x13579BDFu;
        constexpr uint32_t seed_b = 0x2468ACE0u;
        const uint32_t crc_a = core::crc32c_update( seed_a, a.data() + offset, len );
        const uint32_t crc_b = core::crc32c_update( seed_b, b.data() + offset, len );
        const uint32_t crc_z = core::crc32c_update( 0u, zero.data() + offset, len );
        const uint32_t crc_ab = core::crc32c_update( seed_a ^ seed_b, ab.data() + offset, len );
        const uint32_t crc_ab_sw = core::crc32c_update_sw( seed_a ^ seed_b, ab.data() + offset, len );

        CHECK_EQ( t, crc_ab, crc_a ^ crc_b ^ crc_z );
        CHECK_EQ( t, crc_ab, crc_ab_sw );
    }
}  // namespace

void test_bit_cast_crc32c( TestRun& t )
{
    check_bit_cast_roundtrip( t );
    check_crc32c_vectors( t );
    check_crc32c_hw_sw_parity( t );
    check_crc32c_large_buffers( t );
    check_crc32c_gf2_basis_3072( t );
    check_superposition_span( t, 3072u, 0u );
    check_superposition_span( t, 6144u + 19u, 3u );
}
