// SPDX-License-Identifier: MIT
// IEEE 754 binary16 (half) <-> binary32 (float): used by yolov5 output heads
// (fp16 NCHW, core/yolo_decoder.hpp) and VisionEmbeddingMailbox (vision/vision_latent_sdr.hpp).
//
// Every half is exactly representable as a float, so each bit pattern has
// exactly one correct result -- the two paths below must agree bit for bit
// (tests/test_fp16.cpp checks all 65536 patterns on the board):
//   - aarch64: the hardware type __fp16, a single fcvt (the production path);
//   - elsewhere (an x86 host build of the tests): fp16_to_float_soft / float_to_fp16_soft.
// NaN: fcvt quiets a signalling NaN (FPCR.DN = 0, the Linux default: the
// payload is kept, the quiet bit set); the software path does the same.

#pragma once

#include <cstdint>
#include <cstring>

// Exact software conversion, available on every target: the reference the
// hardware path is tested against.
inline float fp16_to_float_soft( const uint16_t h ) noexcept
{
    const uint32_t sign = static_cast<uint32_t>( h & 0x8000U ) << 16U;
    const uint32_t exp  = ( h >> 10U ) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = sign;  // +-0: exp == 0, mant == 0
    switch ( exp )
    {
        case 31:
            // inf (mant == 0) or NaN: the payload shifts up, a NaN comes out quiet
            bits |= 0x7F800000U | ( mant != 0 ? 0x00400000U : 0U ) | ( mant << 13U );
            break;
        case 0:
            if ( mant == 0 )
                break;

            // subnormal half (mant * 2^-24): a normal float -- shift the leading
            // one up to the implicit bit, one exponent step per shift
            {
                uint32_t e = 113U;  // float exponent of 2^-14, the half subnormal scale
                while ( ( mant & 0x0400U ) == 0 )
                {
                    mant <<= 1U;
                    --e;
                }
                bits = sign | ( e << 23U ) | ( ( mant & 0x03FFU ) << 13U );
            }
            break;
        default:
            bits |= ( ( exp + 112U ) << 23U ) | ( mant << 13U );  // rebias 15 -> 127
            break;
    }
    float out = 0.0f;
    std::memcpy( &out, &bits, sizeof( out ) );
    return out;
}

inline float fp16_to_float( const uint16_t h ) noexcept
{
#if defined( __aarch64__ )
    __fp16 f16 = 0;
    std::memcpy( &f16, &h, sizeof( f16 ) );
    return static_cast<float>( f16 );
#else
    return fp16_to_float_soft( h );
#endif
}

namespace fp16_detail
{
// Helper for IEEE-754 binary32 -> binary16 subnormal & underflow rounding (RNE, requires exp <= 0).
inline uint16_t float_to_fp16_subnormal( const uint16_t sign, const int32_t exp, const uint32_t mant ) noexcept
{
    if ( exp < -10 || exp > 0 )
    {
        return sign;  // magnitude < 2^-25 rounds to signed zero; guard prevents shift UB if misused
    }
    const uint32_t full_mant = mant | 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>( 14 - exp );
    const uint32_t half_mant = full_mant >> shift;
    const uint32_t rem_mask = ( 1U << shift ) - 1U;
    const uint32_t rem = full_mant & rem_mask;
    const uint32_t halfway = 1U << ( shift - 1U );
    const bool round_up = ( rem > halfway ) || ( ( rem == halfway ) && ( ( half_mant & 1U ) != 0U ) );
    return static_cast<uint16_t>( sign | static_cast<uint16_t>( half_mant + ( round_up ? 1U : 0U ) ) );
}
}  // namespace fp16_detail

// Exact software IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even (RNE).
inline uint16_t float_to_fp16_soft( const float f ) noexcept
{
    uint32_t bits = 0U;
    std::memcpy( &bits, &f, sizeof( bits ) );
    const auto sign = static_cast<uint16_t>( ( bits >> 16U ) & 0x8000U );
    const uint32_t exp_raw = ( bits >> 23U ) & 0xFFU;
    const uint32_t mant = bits & 0x007FFFFFU;

    if ( exp_raw == 0xFFU )
    {
        if ( mant == 0U )
        {
            return static_cast<uint16_t>( sign | 0x7C00U );  // +-Inf
        }
        const auto payload = static_cast<uint16_t>( mant >> 13U );
        return static_cast<uint16_t>( sign | 0x7E00U | payload );  // quiet NaN preserving top payload
    }

    const int32_t exp = static_cast<int32_t>( exp_raw ) - 112;  // rebias 127 -> 15
    if ( exp <= 0 )
    {
        return fp16_detail::float_to_fp16_subnormal( sign, exp, mant );
    }
    if ( exp >= 31 )
    {
        return static_cast<uint16_t>( sign | 0x7C00U );  // overflow -> +-Inf
    }

    const uint32_t rem = mant & 0x1FFFU;
    uint32_t half_mant = mant >> 13U;
    const bool round_up = ( rem > 0x1000U ) || ( ( rem == 0x1000U ) && ( ( half_mant & 1U ) != 0U ) );
    half_mant += round_up ? 1U : 0U;
    const uint32_t biased_exp = static_cast<uint32_t>( exp ) + ( half_mant >> 10U );
    if ( biased_exp >= 31U )
    {
        return static_cast<uint16_t>( sign | 0x7C00U );
    }
    return static_cast<uint16_t>( sign | ( biased_exp << 10U ) | ( half_mant & 0x03FFU ) );
}

inline uint16_t float_to_fp16( const float f ) noexcept
{
#if defined( __aarch64__ )
    const auto f16 = static_cast<__fp16>( f );
    uint16_t out = 0U;
    std::memcpy( &out, &f16, sizeof( out ) );
    return out;
#else
    return float_to_fp16_soft( f );
#endif
}
