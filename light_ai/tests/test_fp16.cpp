// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/fp16.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    uint32_t float_bits( const float f ) noexcept
    {
        uint32_t b = 0;
        std::memcpy( &b, &f, sizeof( b ) );
        return b;
    }

    float bits_to_float( const uint32_t b ) noexcept
    {
        float f = 0.0f;
        std::memcpy( &f, &b, sizeof( f ) );
        return f;
    }
    void check_f2h( TestRun& t, const float f, const uint16_t expected )
    {
        CHECK_EQ( t, float_to_fp16_soft( f ), expected );
        CHECK_EQ( t, float_to_fp16( f ), expected );
    }
}  // namespace

void test_fp16( TestRun& t )
{
    // The software path against known values (both targets).
    CHECK( t, float_bits( fp16_to_float_soft( 0x0000 ) ) == 0x00000000U );  // +0
    CHECK( t, float_bits( fp16_to_float_soft( 0x8000 ) ) == 0x80000000U );  // -0
    CHECK( t, fp16_to_float_soft( 0x3C00 ) == 1.0f );
    CHECK( t, fp16_to_float_soft( 0xC000 ) == -2.0f );
    CHECK( t, fp16_to_float_soft( 0x3555 ) == 0.333251953125f );
    CHECK( t, fp16_to_float_soft( 0x7BFF ) == 65504.0f );                   // largest normal
    CHECK( t, fp16_to_float_soft( 0x0400 ) == 6.103515625e-05f );           // smallest normal, 2^-14
    CHECK( t, fp16_to_float_soft( 0x0001 ) == 5.9604644775390625e-08f );    // smallest subnormal, 2^-24
    CHECK( t, fp16_to_float_soft( 0x03FF ) == 6.0975551605224609375e-05f ); // largest subnormal, 1023 * 2^-24
    CHECK( t, fp16_to_float_soft( 0x8200 ) == -3.0517578125e-05f );         // -512 * 2^-24
    CHECK( t, float_bits( fp16_to_float_soft( 0x7C00 ) ) == 0x7F800000U );  // +inf
    CHECK( t, float_bits( fp16_to_float_soft( 0xFC00 ) ) == 0xFF800000U );  // -inf
    CHECK( t, float_bits( fp16_to_float_soft( 0x7E00 ) ) == 0x7FC00000U );  // quiet NaN
    CHECK( t, float_bits( fp16_to_float_soft( 0x7D01 ) ) == 0x7FE02000U );  // signalling NaN: quieted, payload kept
    CHECK( t, float_bits( fp16_to_float_soft( 0xFE01 ) ) == 0xFFC02000U );  // negative NaN

    // Every bit pattern: the production path equals the software one bit for
    // bit. On aarch64 that is the hardware fcvt against the software path; on
    // another host both sides are the software path (the known values above
    // carry the check there).
    int mismatches = 0;
    int roundtrip_mismatches = 0;
    for ( uint32_t h = 0; h <= 0xFFFFU; ++h )
    {
        const auto v = static_cast<uint16_t>( h );
        const float f_soft = fp16_to_float_soft( v );
        if ( float_bits( fp16_to_float( v ) ) != float_bits( f_soft ) )
        {
            ++mismatches;
        }
        const uint16_t back_soft = float_to_fp16_soft( f_soft );
        const uint16_t back_hw = float_to_fp16( f_soft );
        if ( back_hw != back_soft )
        {
            ++mismatches;
        }
        const bool is_nan = ( ( h & 0x7C00U ) == 0x7C00U ) && ( ( h & 0x03FFU ) != 0U );
        if ( !is_nan && back_soft != v )
        {
            ++roundtrip_mismatches;
        }
        if ( is_nan && ( ( back_soft & 0x7E00U ) != 0x7E00U ) )
        {
            ++roundtrip_mismatches;
        }
    }
    CHECK_EQ( t, mismatches, 0 );
    CHECK_EQ( t, roundtrip_mismatches, 0 );

    // float_to_fp16 (soft + HW) boundary & RNE checks: +-0, overflow -> +-Inf, underflow -> +-0, ties-to-even, NaN.
    check_f2h( t, 0.0f, 0x0000U );
    check_f2h( t, -0.0f, 0x8000U );
    check_f2h( t, 65504.0f, 0x7BFFU );
    check_f2h( t, bits_to_float( 0x477FEFFFU ), 0x7BFFU );                   // just below +overflow halfway
    check_f2h( t, bits_to_float( 0xC77FEFFFU ), 0xFBFFU );                   // just below -overflow halfway
    check_f2h( t, bits_to_float( 0x7F800000U ), 0x7C00U );                   // +Inf -> +Inf
    check_f2h( t, bits_to_float( 0xFF800000U ), 0xFC00U );                   // -Inf -> -Inf
    check_f2h( t, 65520.0f, 0x7C00U );                                       // overflow -> +Inf
    check_f2h( t, -65520.0f, 0xFC00U );                                      // overflow -> -Inf
    check_f2h( t, 1e-12f, 0x0000U );                                         // underflow -> +0
    check_f2h( t, -1e-12f, 0x8000U );                                        // underflow -> -0
    check_f2h( t, 1.0f + ( 1.0f / 2048.0f ), 0x3C00U );                      // +tie -> even
    check_f2h( t, 1.0f + ( 3.0f / 2048.0f ), 0x3C02U );                      // +tie -> even
    check_f2h( t, -( 1.0f + ( 1.0f / 2048.0f ) ), 0xBC00U );                 // -tie -> even
    check_f2h( t, -( 1.0f + ( 3.0f / 2048.0f ) ), 0xBC02U );                 // -tie -> even
    check_f2h( t, bits_to_float( 0x33000000U ), 0x0000U );                   // +2^-25 tie -> +0
    check_f2h( t, bits_to_float( 0xB3000000U ), 0x8000U );                   // -2^-25 tie -> -0
    check_f2h( t, bits_to_float( 0x33000001U ), 0x0001U );                   // > 2^-25 -> +min subn
    check_f2h( t, bits_to_float( 0xB3000001U ), 0x8001U );                   // -min subnormal
    check_f2h( t, bits_to_float( 0x387FE000U ), 0x0400U );                   // subn->normal carry
    CHECK_EQ( t, float_to_fp16_soft( bits_to_float( 0x7F802000U ) ), static_cast<uint16_t>( 0x7E01U ) );  // sNaN quieted
    CHECK_EQ( t, float_to_fp16_soft( bits_to_float( 0x7FC00001U ) ), static_cast<uint16_t>( 0x7E00U ) );  // qNaN payload
    CHECK_EQ( t, float_to_fp16_soft( bits_to_float( 0xFFC00001U ) ), static_cast<uint16_t>( 0xFE00U ) );  // -qNaN
    CHECK( t, std::isnan( fp16_to_float( float_to_fp16( bits_to_float( 0x7F802000U ) ) ) ) );
    CHECK( t, std::isnan( fp16_to_float( float_to_fp16( bits_to_float( 0x7FC00001U ) ) ) ) );
    CHECK( t, std::isnan( fp16_to_float( float_to_fp16( bits_to_float( 0xFFC00001U ) ) ) ) );
}
