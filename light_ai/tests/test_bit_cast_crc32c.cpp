// SPDX-License-Identifier: MIT
// Unit tests for core/bit_cast.hpp and core/crc32c.hpp (RFC 3720 vector, incremental updates, HW-vs-SW parity).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "check.hpp"
#include "core/bit_cast.hpp"
#include "core/crc32c.hpp"
#include "suites.hpp"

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
        std::array<uint8_t, 4112> buf{};
        for ( size_t i = 0u; i < buf.size(); ++i )
        {
            buf[i] = static_cast<uint8_t>( ( i * 131u + 17u ) & 0xFFu );
        }

        const size_t lengths[] = { 0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 31u, 63u, 64u, 255u, 1024u, 4097u };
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
}  // namespace

void test_bit_cast_crc32c( TestRun& t )
{
    check_bit_cast_roundtrip( t );
    check_crc32c_vectors( t );
    check_crc32c_hw_sw_parity( t );
}
