// SPDX-License-Identifier: MIT
// src/audio/vad_trigger.cpp
// Pure-integer software VAD for A55 low-power wake detection (< 200 ms budget).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "audio/vad_trigger.hpp"

namespace light_ai::audio
{

namespace
{

int64_t compute_frame_mean_and_clip( const int16_t* samples, std::size_t count, bool& out_clipped ) noexcept
{
    int64_t sum = 0;
    bool clipped = false;
    const int16_t clip_min = std::numeric_limits<int16_t>::min();
    const int16_t clip_max = std::numeric_limits<int16_t>::max();
    for ( std::size_t i = 0; i < count; ++i )
    {
        const int16_t raw = samples[i];
        if ( raw == clip_min || raw == clip_max )
            clipped = true;
        sum += static_cast<int64_t>( raw );
    }
    out_clipped = clipped;
    return sum / static_cast<int64_t>( count );
}

uint32_t compute_ac_mean_square( const int16_t* samples, std::size_t count, int64_t dc_mean ) noexcept
{
    uint64_t sum_sq = 0;
    for ( std::size_t i = 0; i < count; ++i )
    {
        const int64_t centered = static_cast<int64_t>( samples[i] ) - dc_mean;
        sum_sq += static_cast<uint64_t>( centered * centered );
    }
    return static_cast<uint32_t>( sum_sq / static_cast<uint64_t>( count ) );
}

uint32_t compute_zcr_permille( const int16_t* samples, std::size_t count, int64_t dc_mean ) noexcept
{
    if ( count < 2u )
        return 0u;
    uint64_t crossings = 0;
    for ( std::size_t i = 1u; i < count; ++i )
    {
        const bool prev_neg = static_cast<int64_t>( samples[i - 1u] ) < dc_mean;
        const bool curr_neg = static_cast<int64_t>( samples[i] ) < dc_mean;
        if ( prev_neg != curr_neg )
            ++crossings;
    }
    constexpr uint64_t permille_scale = 1000u;
    return static_cast<uint32_t>( ( crossings * permille_scale ) / static_cast<uint64_t>( count - 1u ) );
}

uint64_t saturating_add_u64( uint64_t base, uint64_t delta ) noexcept
{
    const uint64_t limit = std::numeric_limits<uint64_t>::max();
    if ( delta > limit - base )
        return limit;
    return base + delta;
}

}  // namespace

Status validate_vad_config( const VadConfig& cfg ) noexcept
{
    constexpr uint32_t max_permille = 1000u;
    constexpr uint32_t max_margin = 64u;
    constexpr uint16_t max_onset = 100u;
    constexpr uint16_t max_hangover = 1000u;
    constexpr uint16_t max_shift = 12u;

    if ( cfg.energy_threshold == 0u )
        return make_status( Errc::Invalid, "vad energy_threshold must be > 0" );
    if ( cfg.max_noise_floor == 0u || cfg.max_noise_floor > kVadMaxNoiseFloorCeiling )
        return make_status( Errc::Invalid, "vad max_noise_floor out of range" );
    if ( cfg.adaptive_margin_ratio == 0u || cfg.adaptive_margin_ratio > max_margin )
        return make_status( Errc::Invalid, "vad adaptive_margin_ratio out of range" );
    if ( cfg.min_zcr_permille > cfg.max_zcr_permille || cfg.max_zcr_permille > max_permille )
        return make_status( Errc::Invalid, "vad zcr_permille bounds invalid" );
    if ( cfg.onset_frames == 0u || cfg.onset_frames > max_onset )
        return make_status( Errc::Invalid, "vad onset_frames out of range" );
    if ( cfg.hangover_frames > max_hangover )
        return make_status( Errc::Invalid, "vad hangover_frames out of range" );
    if ( cfg.noise_adapt_shift == 0u || cfg.noise_adapt_shift > max_shift )
        return make_status( Errc::Invalid, "vad noise_adapt_shift out of range" );
    if ( cfg.frame_duration_ns == 0u )
        return make_status( Errc::Invalid, "vad frame_duration_ns must be > 0" );
    return {};
}

Status VadTrigger::configure( const VadConfig& cfg ) noexcept
{
    const Status valid = validate_vad_config( cfg );
    if ( !valid.ok() )
        return valid;
    cfg_ = cfg;
    reset();
    return {};
}

void VadTrigger::reset() noexcept
{
    noise_floor_ = 0u;
    onset_count_ = 0u;
    hangover_left_ = 0u;
    silence_ns_ = 0u;
    noise_seeded_ = false;
    speech_active_ = false;
}

void VadTrigger::update_noise_floor( uint32_t mean_sq ) noexcept
{
    const uint32_t clamped = std::min( mean_sq, cfg_.max_noise_floor );
    if ( !noise_seeded_ )
    {
        noise_floor_ = clamped;
        noise_seeded_ = true;
        return;
    }
    const int64_t diff = static_cast<int64_t>( clamped ) - static_cast<int64_t>( noise_floor_ );
    int64_t step = diff / ( static_cast<int64_t>( 1 ) << cfg_.noise_adapt_shift );
    if ( step == 0 && diff != 0 )
        step = ( diff > 0 ) ? 1 : -1;
    const int64_t updated = static_cast<int64_t>( noise_floor_ ) + step;
    noise_floor_ = updated > 0 ? std::min( static_cast<uint32_t>( updated ), cfg_.max_noise_floor ) : 0u;
}

bool VadTrigger::on_speech_candidate() noexcept
{
    if ( onset_count_ < cfg_.onset_frames )
        ++onset_count_;
    hangover_left_ = cfg_.hangover_frames;
    if ( !speech_active_ && onset_count_ >= cfg_.onset_frames )
    {
        speech_active_ = true;
        silence_ns_ = 0u;
        return true;
    }
    return false;
}

void VadTrigger::on_silence( uint32_t mean_sq, bool clipped ) noexcept
{
    onset_count_ = 0u;
    if ( !speech_active_ && !clipped )
        update_noise_floor( mean_sq );
    if ( speech_active_ )
    {
        if ( hangover_left_ > 0u )
        {
            --hangover_left_;
            return;
        }
        speech_active_ = false;
    }
    silence_ns_ = saturating_add_u64( silence_ns_, cfg_.frame_duration_ns );
}

Status VadTrigger::process_frame( const int16_t* samples, std::size_t count, VadDecision& out ) noexcept
{
    if ( samples == nullptr || count == 0u || count > kAudioFrameSamples )
        return make_status( Errc::Invalid, "vad frame pointer or sample count invalid" );

    bool clipped = false;
    const int64_t dc_mean = compute_frame_mean_and_clip( samples, count, clipped );
    const uint32_t mean_sq = compute_ac_mean_square( samples, count, dc_mean );
    const uint32_t zcr = compute_zcr_permille( samples, count, dc_mean );

    const uint64_t adaptive_thr =
            static_cast<uint64_t>( noise_floor_ ) * static_cast<uint64_t>( cfg_.adaptive_margin_ratio );
    const uint64_t eff_thr = std::max<uint64_t>( cfg_.energy_threshold, adaptive_thr );
    const bool candidate = ( static_cast<uint64_t>( mean_sq ) >= eff_thr ) && ( zcr >= cfg_.min_zcr_permille ) &&
                           ( zcr <= cfg_.max_zcr_permille );

    bool wake_edge = false;
    if ( candidate )
        wake_edge = on_speech_candidate();
    if ( !candidate )
        on_silence( mean_sq, clipped );

    out.speech_active = speech_active_;
    out.wake_edge = wake_edge;
    out.clipped = clipped;
    out.energy_mean_sq = mean_sq;
    out.zcr_permille = zcr;
    out.noise_floor = noise_floor_;
    out.silence_ns = silence_ns_;
    return {};
}

}  // namespace light_ai::audio
