// SPDX-License-Identifier: MIT
// src/audio/mel_frontend.cpp
// Fixed-capacity, zero-heap 80-bin log-Mel spectrogram frontend implementation.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "audio/mel_frontend.hpp"

namespace light_ai::audio
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr float kPcm16NormScale = 1.0f / 32768.0f;

// HTK Mel scale constants: m = 2595 * log10(1 + f / 700).
constexpr double kHtkScale = 2595.0;
constexpr double kHtkCornerHz = 700.0;

// Slaney (librosa) Mel scale constants: linear below 1000 Hz, log above 1000 Hz.
constexpr double kSlaneyMinLogHz = 1000.0;
constexpr double kSlaneyFsp = 200.0 / 3.0;
constexpr double kSlaneyMinLogMel = kSlaneyMinLogHz / kSlaneyFsp;
constexpr double kSlaneyLogStep = 0.06875177742094912;  // log(6.4) / 27.0

uint16_t reverse_bits( uint16_t value, std::size_t bits ) noexcept
{
    uint16_t result = 0;
    for ( std::size_t bit = 0; bit < bits; ++bit )
    {
        result = static_cast<uint16_t>( ( result << 1u ) | ( value & 1u ) );
        value = static_cast<uint16_t>( value >> 1u );
    }
    return result;
}

float compute_triangular_weight( double freq_hz, double left_hz, double center_hz, double right_hz ) noexcept
{
    if ( freq_hz <= left_hz || freq_hz >= right_hz )
        return 0.0f;
    if ( freq_hz <= center_hz )
    {
        const double denom = center_hz - left_hz;
        return denom > 0.0 ? static_cast<float>( ( freq_hz - left_hz ) / denom ) : 0.0f;
    }
    const double denom = right_hz - center_hz;
    return denom > 0.0 ? static_cast<float>( ( right_hz - freq_hz ) / denom ) : 0.0f;
}

}  // namespace

Status validate_mel_config( const MelConfig& cfg ) noexcept
{
    if ( cfg.sample_rate_hz != kMelSampleRateHz )
        return make_status( Errc::Invalid, "MelConfig sample_rate_hz must be 16000 Hz" );
    if ( !std::isfinite( cfg.fmin_hz ) || !std::isfinite( cfg.fmax_hz ) )
        return make_status( Errc::Invalid, "MelConfig frequency bounds must be finite" );
    const float nyquist = 0.5f * static_cast<float>( cfg.sample_rate_hz );
    if ( cfg.fmin_hz < 0.0f || cfg.fmax_hz > nyquist || cfg.fmin_hz >= cfg.fmax_hz )
        return make_status( Errc::Invalid, "MelConfig requires 0 <= fmin_hz < fmax_hz <= Nyquist" );
    if ( !std::isfinite( cfg.log_floor ) || cfg.log_floor <= 0.0f )
        return make_status( Errc::Invalid, "MelConfig log_floor must be finite and > 0" );
    if ( !std::isfinite( cfg.preemphasis ) || cfg.preemphasis < 0.0f || cfg.preemphasis >= 1.0f )
        return make_status( Errc::Invalid, "MelConfig preemphasis must be in [0, 1)" );
    if ( cfg.scale != MelScale::Htk && cfg.scale != MelScale::Slaney )
        return make_status( Errc::Invalid, "MelConfig scale is invalid" );
    return {};
}

float hz_to_mel( float hz, MelScale scale ) noexcept
{
    const double clamped = std::max( 0.0, static_cast<double>( hz ) );
    if ( scale == MelScale::Htk )
        return static_cast<float>( kHtkScale * std::log10( 1.0 + ( clamped / kHtkCornerHz ) ) );
    if ( clamped < kSlaneyMinLogHz )
        return static_cast<float>( clamped / kSlaneyFsp );
    return static_cast<float>( kSlaneyMinLogMel + ( std::log( clamped / kSlaneyMinLogHz ) / kSlaneyLogStep ) );
}

float mel_to_hz( float mel, MelScale scale ) noexcept
{
    const double clamped = std::max( 0.0, static_cast<double>( mel ) );
    if ( scale == MelScale::Htk )
        return static_cast<float>( kHtkCornerHz * ( std::pow( 10.0, clamped / kHtkScale ) - 1.0 ) );
    if ( clamped < kSlaneyMinLogMel )
        return static_cast<float>( clamped * kSlaneyFsp );
    return static_cast<float>( kSlaneyMinLogHz * std::exp( kSlaneyLogStep * ( clamped - kSlaneyMinLogMel ) ) );
}

MelFrontend::MelFrontend() noexcept
{
    init_window_and_fft_tables();
    build_filterbank( cfg_ );
}

Status MelFrontend::configure( const MelConfig& cfg ) noexcept
{
    const Status valid = validate_mel_config( cfg );
    if ( !valid.ok() )
        return valid;
    cfg_ = cfg;
    build_filterbank( cfg_ );
    reset();
    return {};
}

void MelFrontend::reset() noexcept
{
    overlap_pcm_.fill( 0 );
    filled_samples_ = 0;
    frames_emitted_ = 0;
}

void MelFrontend::init_window_and_fft_tables() noexcept
{
    for ( std::size_t n = 0; n < kMelWindowSamples; ++n )
    {
        const double phase = ( kTwoPi * static_cast<double>( n ) ) / static_cast<double>( kMelWindowSamples );
        hann_window_[n] = static_cast<float>( 0.5 - ( 0.5 * std::cos( phase ) ) );
    }
    for ( std::size_t i = 0; i < kMelFftSize; ++i )
        bit_rev_[i] = reverse_bits( static_cast<uint16_t>( i ), kMelFftLog2 );
    for ( std::size_t k = 0; k < ( kMelFftSize / 2u ); ++k )
    {
        const double angle = -( kTwoPi * static_cast<double>( k ) ) / static_cast<double>( kMelFftSize );
        twiddle_cos_[k] = static_cast<float>( std::cos( angle ) );
        twiddle_sin_[k] = static_cast<float>( std::sin( angle ) );
    }
}

void MelFrontend::build_filterbank( const MelConfig& cfg ) noexcept
{
    constexpr std::size_t edge_count = kMelBins + 2u;
    std::array<double, edge_count> edge_hz {};
    const double mel_min = static_cast<double>( hz_to_mel( cfg.fmin_hz, cfg.scale ) );
    const double mel_max = static_cast<double>( hz_to_mel( cfg.fmax_hz, cfg.scale ) );
    const double mel_step = ( mel_max - mel_min ) / static_cast<double>( kMelBins + 1u );
    for ( std::size_t i = 0; i < edge_count; ++i )
    {
        const float mel = static_cast<float>( mel_min + ( mel_step * static_cast<double>( i ) ) );
        edge_hz[i] = static_cast<double>( mel_to_hz( mel, cfg.scale ) );
    }

    const double bin_hz = static_cast<double>( cfg.sample_rate_hz ) / static_cast<double>( kMelFftSize );
    std::size_t write_pos = 0;
    filter_weights_.fill( 0.0f );

    for ( std::size_t m = 0; m < kMelBins; ++m )
    {
        const double left = edge_hz[m];
        const double center = edge_hz[m + 1u];
        const double right = edge_hz[m + 2u];
        const double norm = ( cfg.slaney_area_norm && ( right > left ) ) ? ( 2.0 / ( right - left ) ) : 1.0;

        MelFilterBand band {};
        band.weight_offset = static_cast<uint16_t>( write_pos );
        bool started = false;

        for ( std::size_t k = 0; k < kMelSpectrumBins; ++k )
        {
            const float raw_w = compute_triangular_weight( bin_hz * static_cast<double>( k ), left, center, right );
            if ( raw_w <= 0.0f )
                continue;
            if ( write_pos >= kMelMaxFilterWeights )
                break;
            if ( !started )
            {
                band.fft_bin_start = static_cast<uint16_t>( k );
                started = true;
            }
            filter_weights_[write_pos] = static_cast<float>( static_cast<double>( raw_w ) * norm );
            ++write_pos;
            ++band.fft_bin_count;
        }
        filter_bands_[m] = band;
    }
    filter_weight_count_ = write_pos;
}

void MelFrontend::fft_butterfly_stage( std::size_t len ) noexcept
{
    const std::size_t half = len >> 1u;
    const std::size_t twiddle_step = kMelFftSize / len;
    for ( std::size_t start = 0; start < kMelFftSize; start += len )
    {
        for ( std::size_t j = 0; j < half; ++j )
        {
            const std::size_t tw_idx = j * twiddle_step;
            const float wr = twiddle_cos_[tw_idx];
            const float wi = twiddle_sin_[tw_idx];
            const std::size_t even = start + j;
            const std::size_t odd = even + half;

            const float or_val = fft_re_[odd];
            const float oi_val = fft_im_[odd];
            const float tr = ( wr * or_val ) - ( wi * oi_val );
            const float ti = ( wr * oi_val ) + ( wi * or_val );

            const float er_val = fft_re_[even];
            const float ei_val = fft_im_[even];
            fft_re_[even] = er_val + tr;
            fft_im_[even] = ei_val + ti;
            fft_re_[odd] = er_val - tr;
            fft_im_[odd] = ei_val - ti;
        }
    }
}

void MelFrontend::apply_window_and_fft( const int16_t* pcm ) noexcept
{
    fft_re_.fill( 0.0f );
    fft_im_.fill( 0.0f );

    float prev_x = 0.0f;
    const float preemph = cfg_.preemphasis;
    for ( std::size_t n = 0; n < kMelWindowSamples; ++n )
    {
        const float cur_x = static_cast<float>( pcm[n] ) * kPcm16NormScale;
        const float emphasized = ( n > 0u && preemph > 0.0f ) ? ( cur_x - ( preemph * prev_x ) ) : cur_x;
        prev_x = cur_x;
        fft_re_[bit_rev_[n]] = emphasized * hann_window_[n];
    }

    for ( std::size_t len = 2u; len <= kMelFftSize; len <<= 1u )
        fft_butterfly_stage( len );

    for ( std::size_t k = 0; k < kMelSpectrumBins; ++k )
    {
        const float re = fft_re_[k];
        const float im = fft_im_[k];
        power_spec_[k] = ( re * re ) + ( im * im );
    }
}

void MelFrontend::project_mel_bins( std::array<float, kMelBins>& out_bins ) const noexcept
{
    const float floor_val = cfg_.log_floor;
    for ( std::size_t m = 0; m < kMelBins; ++m )
    {
        const MelFilterBand& band = filter_bands_[m];
        float energy = 0.0f;
        for ( uint16_t i = 0; i < band.fft_bin_count; ++i )
        {
            const std::size_t bin = static_cast<std::size_t>( band.fft_bin_start ) + i;
            const std::size_t w_idx = static_cast<std::size_t>( band.weight_offset ) + i;
            energy += filter_weights_[w_idx] * power_spec_[bin];
        }
        out_bins[m] = std::log( std::max( energy, floor_val ) );
    }
}

Status MelFrontend::compute_window( const int16_t* pcm, std::array<float, kMelBins>& out_bins ) noexcept
{
    if ( pcm == nullptr )
        return make_status( Errc::Invalid, "MelFrontend::compute_window requires non-null pcm" );
    apply_window_and_fft( pcm );
    project_mel_bins( out_bins );
    return {};
}

bool MelFrontend::push_hop( const int16_t* pcm, int64_t timestamp_ns, uint64_t seq, MelFrame& out_frame ) noexcept
{
    if ( pcm == nullptr )
        return false;

    if ( filled_samples_ < kMelWindowSamples )
    {
        const std::size_t space = kMelWindowSamples - filled_samples_;
        if ( space >= kMelHopSamples )
        {
            std::copy_n( pcm, kMelHopSamples, overlap_pcm_.begin() + static_cast<std::ptrdiff_t>( filled_samples_ ) );
            filled_samples_ += kMelHopSamples;
        }
        if ( space < kMelHopSamples )
        {
            const std::size_t shift = kMelHopSamples - space;
            std::copy( overlap_pcm_.begin() + static_cast<std::ptrdiff_t>( shift ),
                       overlap_pcm_.begin() + static_cast<std::ptrdiff_t>( filled_samples_ ),
                       overlap_pcm_.begin() );
            std::copy_n( pcm, kMelHopSamples, overlap_pcm_.begin() + static_cast<std::ptrdiff_t>( kMelWindowSamples - kMelHopSamples ) );
            filled_samples_ = kMelWindowSamples;
        }
        if ( filled_samples_ < kMelWindowSamples )
            return false;
    }
    if ( filled_samples_ == kMelWindowSamples && frames_emitted_ > 0u )
    {
        constexpr std::size_t keep_samples = kMelWindowSamples - kMelHopSamples;
        std::copy( overlap_pcm_.begin() + static_cast<std::ptrdiff_t>( kMelHopSamples ),
                   overlap_pcm_.end(),
                   overlap_pcm_.begin() );
        std::copy_n( pcm, kMelHopSamples, overlap_pcm_.begin() + static_cast<std::ptrdiff_t>( keep_samples ) );
    }

    apply_window_and_fft( overlap_pcm_.data() );
    project_mel_bins( out_frame.bins );
    out_frame.timestamp_ns = timestamp_ns;
    out_frame.seq = seq;
    ++frames_emitted_;
    return true;
}

bool MelFrontend::push_frame( const AudioFrame& frame, MelFrame& out_frame ) noexcept
{
    if ( frame.sample_count != kMelHopSamples )
        return false;
    return push_hop( frame.pcm.data(), frame.timestamp_ns, frame.seq, out_frame );
}

}  // namespace light_ai::audio
