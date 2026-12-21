// SPDX-License-Identifier: MIT
// src/audio/vocos_istft.cpp
// Zero-allocation Vocos iSTFT synthesis (1024-pt radix-2 Hermitian IFFT + periodic Hann OLA).

#include <algorithm>
#include <cmath>
#include <utility>

#include "audio/vocos_istft.hpp"
#include "core/fp16.hpp"

namespace light_ai::audio
{
namespace
{

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr uint32_t kFftLog2 = 10u;
// Periodic Hann window at 75% overlap (hop = N/4) satisfies sum_{k=0..3} w(n + k*hop)^2 == 1.5 exactly.
constexpr float kHannColaNorm = 1.5f;

uint16_t reverse_10bits( uint32_t v ) noexcept
{
    uint32_t rev = 0u;
    for ( uint32_t b = 0u; b < kFftLog2; ++b )
    {
        rev = ( rev << 1u ) | ( v & 1u );
        v >>= 1u;
    }
    return static_cast<uint16_t>( rev );
}

void radix2_ifft_1024( const std::array<uint16_t, kVocosFftSize>& bit_rev,
                       const std::array<float, kVocosFftSize / 2u>& tw_cos,
                       const std::array<float, kVocosFftSize / 2u>& tw_sin,
                       std::array<float, kVocosFftSize>& re,
                       std::array<float, kVocosFftSize>& im ) noexcept
{
    for ( std::size_t i = 0u; i < kVocosFftSize; ++i )
    {
        const std::size_t j = bit_rev[i];
        if ( i < j )
        {
            std::swap( re[i], re[j] );
            std::swap( im[i], im[j] );
        }
    }

    for ( std::size_t len = 2u; len <= kVocosFftSize; len <<= 1u )
    {
        const std::size_t half = len >> 1u;
        const std::size_t step = kVocosFftSize / len;
        for ( std::size_t start = 0u; start < kVocosFftSize; start += len )
        {
            for ( std::size_t k = 0u; k < half; ++k )
            {
                const std::size_t tw_idx = k * step;
                const float c = tw_cos[tw_idx];
                const float s = tw_sin[tw_idx];
                const std::size_t u = start + k;
                const std::size_t v = u + half;
                // IFFT twiddle is exp(+j * 2*pi*k/len) = c + j*s.
                const float tr = ( c * re[v] ) - ( s * im[v] );
                const float ti = ( s * re[v] ) + ( c * im[v] );
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }

    const float inv_n = 1.0f / static_cast<float>( kVocosFftSize );
    for ( float& x : re )
    {
        x *= inv_n;
    }
}

}  // namespace

VocosIstft::VocosIstft() noexcept
{
    for ( std::size_t i = 0u; i < kVocosFftSize; ++i )
    {
        bit_rev_[i] = reverse_10bits( static_cast<uint32_t>( i ) );
        const double angle = ( kTwoPi * static_cast<double>( i ) ) / static_cast<double>( kVocosFftSize );
        hann_window_[i] = static_cast<float>( 0.5 * ( 1.0 - std::cos( angle ) ) );
    }
    for ( std::size_t k = 0u; k < ( kVocosFftSize / 2u ); ++k )
    {
        const double angle = ( kTwoPi * static_cast<double>( k ) ) / static_cast<double>( kVocosFftSize );
        twiddle_cos_[k] = static_cast<float>( std::cos( angle ) );
        twiddle_sin_[k] = static_cast<float>( std::sin( angle ) );
    }
    reset();
}

void VocosIstft::reset() noexcept
{
    ola_tail_.fill( 0.0f );
}

bool VocosIstft::run_ifft_and_ola( float* const out_hop_256 ) noexcept
{
    // Enforce exact Hermitian symmetry for real-valued time-domain synthesis.
    work_im_[0] = 0.0f;
    work_im_[kVocosFreqBins - 1u] = 0.0f;
    for ( std::size_t k = 1u; k < ( kVocosFreqBins - 1u ); ++k )
    {
        work_re_[kVocosFftSize - k] = work_re_[k];
        work_im_[kVocosFftSize - k] = -work_im_[k];
    }

    radix2_ifft_1024( bit_rev_, twiddle_cos_, twiddle_sin_, work_re_, work_im_ );

    const float inv_cola = 1.0f / kHannColaNorm;
    for ( std::size_t i = 0u; i < kVocosFftSize; ++i )
    {
        work_re_[i] *= hann_window_[i] * inv_cola;
    }

    const auto is_fin = []( const float v ) noexcept { return std::isfinite( v ); };
    if ( !std::all_of( work_re_.begin(), work_re_.end(), is_fin ) )
    {
        return false;
    }
    if ( !std::all_of( ola_tail_.begin(), ola_tail_.end(), is_fin ) )
    {
        ola_tail_.fill( 0.0f );
        return false;
    }

    for ( std::size_t i = 0u; i < kVocosHopSize; ++i )
    {
        out_hop_256[i] = ola_tail_[i] + work_re_[i];
    }

    // Shift OLA tail by one hop (768 - 256 = 512 samples) and accumulate the remaining 768 samples.
    constexpr std::size_t keep = kVocosTailSize - kVocosHopSize;
    for ( std::size_t i = 0u; i < keep; ++i )
    {
        ola_tail_[i] = ola_tail_[i + kVocosHopSize] + work_re_[i + kVocosHopSize];
    }
    for ( std::size_t i = keep; i < kVocosTailSize; ++i )
    {
        ola_tail_[i] = work_re_[i + kVocosHopSize];
    }
    return true;
}

Status VocosIstft::synthesize_mag_phase_fp16( const uint16_t* const mag_fp16,
                                              const uint16_t* const phase_fp16,
                                              const std::size_t bin_count,
                                              float* const out_hop_256,
                                              const std::size_t out_cap ) noexcept
{
    if ( mag_fp16 == nullptr || phase_fp16 == nullptr || out_hop_256 == nullptr )
    {
        return make_status( Errc::Invalid, "vocos istft: null buffer" );
    }
    if ( bin_count != kVocosFreqBins || out_cap < kVocosHopSize )
    {
        return make_status( Errc::Invalid, "vocos istft: invalid bin_count or output capacity" );
    }

    std::array<float, kVocosFreqBins> tmp_re {};
    std::array<float, kVocosFreqBins> tmp_im {};
    for ( std::size_t k = 0u; k < kVocosFreqBins; ++k )
    {
        const float mag = fp16_to_float( mag_fp16[k] );
        const float phase = fp16_to_float( phase_fp16[k] );
        if ( !std::isfinite( mag ) || !std::isfinite( phase ) )
        {
            return make_status( Errc::Invalid, "vocos istft: non-finite fp16 bin" );
        }
        const float amp = std::min( std::exp( std::clamp( mag, kVocosMagClampMin, kVocosMagClampMax ) ),
                                    kVocosMaxMagnitude );
        tmp_re[k] = amp * std::cos( phase );
        tmp_im[k] = amp * std::sin( phase );
    }

    std::copy_n( tmp_re.data(), kVocosFreqBins, work_re_.data() );
    std::copy_n( tmp_im.data(), kVocosFreqBins, work_im_.data() );
    if ( !run_ifft_and_ola( out_hop_256 ) )
    {
        return make_status( Errc::Invalid, "vocos istft: non-finite synthesis output" );
    }
    return {};
}

Status VocosIstft::synthesize_real_imag_fp32( const float* const real_bins,
                                              const float* const imag_bins,
                                              const std::size_t bin_count,
                                              float* const out_hop_256,
                                              const std::size_t out_cap ) noexcept
{
    if ( real_bins == nullptr || imag_bins == nullptr || out_hop_256 == nullptr )
    {
        return make_status( Errc::Invalid, "vocos istft: null buffer" );
    }
    if ( bin_count != kVocosFreqBins || out_cap < kVocosHopSize )
    {
        return make_status( Errc::Invalid, "vocos istft: invalid bin_count or output capacity" );
    }
    const auto is_fin = []( const float v ) noexcept { return std::isfinite( v ); };
    if ( !std::all_of( real_bins, real_bins + kVocosFreqBins, is_fin ) ||
         !std::all_of( imag_bins, imag_bins + kVocosFreqBins, is_fin ) )
    {
        return make_status( Errc::Invalid, "vocos istft: non-finite complex bin" );
    }

    std::copy_n( real_bins, kVocosFreqBins, work_re_.data() );
    std::copy_n( imag_bins, kVocosFreqBins, work_im_.data() );
    if ( !run_ifft_and_ola( out_hop_256 ) )
    {
        return make_status( Errc::Invalid, "vocos istft: non-finite synthesis output" );
    }
    return {};
}

}  // namespace light_ai::audio
