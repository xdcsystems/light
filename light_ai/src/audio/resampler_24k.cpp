// SPDX-License-Identifier: MIT
// src/audio/resampler_24k.cpp
// Zero-allocation rational resamplers (24->48 kHz linear polyphase, 24->16 kHz 3:2 anti-aliased).

#include <algorithm>
#include <cmath>
#include <limits>

#include "audio/resampler_24k.hpp"

namespace light_ai::audio
{
namespace
{

constexpr float kS16Scale = 32767.0f;

bool all_finite( const float* const samples, const std::size_t count ) noexcept
{
    return std::all_of( samples, samples + count, []( const float v ) noexcept { return std::isfinite( v ); } );
}

int16_t float_to_s16_clamped( const float sample ) noexcept
{
    const float clamped = std::clamp( sample, -1.0f, 1.0f );
    const long rounded = std::lrintf( clamped * kS16Scale );
    const long bounded = std::clamp( rounded, -32767L, 32767L );
    return static_cast<int16_t>( bounded );
}

}  // namespace

void Upsampler24To48::reset() noexcept
{
    prev_sample_ = 0.0f;
    has_prev_ = false;
}

Status Upsampler24To48::process_float_to_s16( const float* const in_24k,
                                              const std::size_t in_count,
                                              int16_t* const out_48k,
                                              const std::size_t out_cap,
                                              std::size_t& out_written ) noexcept
{
    if ( in_count == 0u )
    {
        out_written = 0u;
        return {};
    }
    if ( in_24k == nullptr || out_48k == nullptr )
    {
        return make_status( Errc::Invalid, "resampler 24->48: null buffer" );
    }
    if ( in_count > ( std::numeric_limits<std::size_t>::max() / 2u ) || out_cap < ( in_count * 2u ) )
    {
        return make_status( Errc::Invalid, "resampler 24->48: output buffer too small" );
    }
    if ( !all_finite( in_24k, in_count ) )
    {
        return make_status( Errc::Invalid, "resampler 24->48: non-finite input sample" );
    }

    float prev = has_prev_ ? prev_sample_ : in_24k[0];
    for ( std::size_t i = 0u; i < in_count; ++i )
    {
        const float cur = in_24k[i];
        const float mid = 0.5f * ( prev + cur );
        out_48k[i * 2u] = float_to_s16_clamped( mid );
        out_48k[( i * 2u ) + 1u] = float_to_s16_clamped( cur );
        prev = cur;
    }
    prev_sample_ = prev;
    has_prev_ = true;
    out_written = in_count * 2u;
    return {};
}

void Downsampler24To16::reset() noexcept
{
    prev_sample_ = 0.0f;
    rem_.fill( 0.0f );
    rem_count_ = 0u;
}

Status Downsampler24To16::process_float_to_s16( const float* const in_24k,
                                                const std::size_t in_count,
                                                int16_t* const out_16k,
                                                const std::size_t out_cap,
                                                std::size_t& out_written ) noexcept
{
    if ( in_count == 0u )
    {
        out_written = 0u;
        return {};
    }
    if ( in_24k == nullptr || out_16k == nullptr )
    {
        return make_status( Errc::Invalid, "resampler 24->16: null buffer" );
    }
    if ( in_count > ( std::numeric_limits<std::size_t>::max() - rem_count_ ) )
    {
        return make_status( Errc::Invalid, "resampler 24->16: input length overflow" );
    }
    const std::size_t total_in = rem_count_ + in_count;
    const std::size_t triples = total_in / 3u;
    const std::size_t needed_out = triples * 2u;
    if ( out_cap < needed_out )
    {
        return make_status( Errc::Invalid, "resampler 24->16: output buffer too small" );
    }
    if ( !all_finite( in_24k, in_count ) )
    {
        return make_status( Errc::Invalid, "resampler 24->16: non-finite input sample" );
    }

    const auto sample_at = [this, in_24k]( const std::size_t idx ) noexcept -> float
    {
        if ( idx < rem_count_ )
        {
            return rem_[idx];
        }
        return in_24k[idx - rem_count_];
    };

    float prev = prev_sample_;
    std::size_t written = 0u;
    for ( std::size_t t = 0u; t < triples; ++t )
    {
        const std::size_t base = t * 3u;
        const float s0 = sample_at( base );
        const float s1 = sample_at( base + 1u );
        const float s2 = sample_at( base + 2u );
        const float y0 = ( 0.25f * prev ) + ( 0.5f * s0 ) + ( 0.25f * s1 );
        const float y1 = ( 0.5f * s1 ) + ( 0.5f * s2 );
        out_16k[written] = float_to_s16_clamped( y0 );
        out_16k[written + 1u] = float_to_s16_clamped( y1 );
        written += 2u;
        prev = s2;
    }

    const std::size_t consumed = triples * 3u;
    const std::size_t new_rem = total_in - consumed;
    std::array<float, 2u> next_rem {};
    for ( std::size_t r = 0u; r < new_rem; ++r )
    {
        next_rem[r] = sample_at( consumed + r );
    }
    rem_ = next_rem;
    rem_count_ = new_rem;
    prev_sample_ = prev;
    out_written = written;
    return {};
}

}  // namespace light_ai::audio
