// SPDX-License-Identifier: MIT
// include/core/speech_tag_capture.hpp
// K-54 Task 1: SDK-free Tag-and-Capture speech RPE eligibility buffer (alice_otvet_008).
// Saturates tagged speech synapses at e=1.0 (Q24=16777216u) during [t_start, t_end],
// decays with Q24=15180653u only after t_end, checks freshness anchored to t_end (<= 250 ms),
// isolates untagged modalities (zero cross-modal contamination), and tracks speech_drift_share.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/status.hpp"

namespace light_ai::core
{

inline constexpr uint32_t kMaxSpeechTags = 4096u;
inline constexpr uint32_t kQ24One = 16777216u;  // 2^24 (e = 1.0)
inline constexpr uint32_t kQ24SpeechRpeEligDt20ms = 15180653u;  // round(exp(-20/200) * 2^24)
inline constexpr double kSpeechRpeTauWallMs = 200.0;
inline constexpr uint64_t kDefaultSpeechMaxDeliveryNs = 250'000'000uLL;

enum class SpeechTagState : uint8_t
{
    kIdle = 0u,
    kActiveUtterance = 1u,
    kPostUtteranceDecay = 2u,
};

struct SpeechTagEntry
{
    uint32_t syn_id = 0u;
    uint32_t elig_q24 = 0u;
};

struct SpeechRpeGainConfig
{
    float eta_snn = 0.01f;
    float event_scale_k = 1.0f;
    float max_eta_speech = 0.05f;
    float max_abs_delta_w = 0.02f;
    float max_speech_drift_share = 0.30f;
    uint64_t max_delivery_ns = kDefaultSpeechMaxDeliveryNs;
};

struct SpeechRpeApplyResult
{
    uint32_t updated_count = 0u;
    float eta_speech = 0.0f;
    float batch_l1_drift = 0.0f;
    float speech_drift_share = 0.0f;
    bool drift_share_exceeded = false;
};

inline uint32_t compute_speech_decay_q24( const uint32_t wall_step_ms ) noexcept
{
    if ( wall_step_ms == 0u )
        return kQ24One;
    if ( wall_step_ms == 20u )
        return kQ24SpeechRpeEligDt20ms;
    const double decayed = std::exp( -static_cast<double>( wall_step_ms ) / kSpeechRpeTauWallMs );
    if ( !std::isfinite( decayed ) || decayed <= 0.0 )
        return 0u;
    const double scaled = std::floor( decayed * static_cast<double>( kQ24One ) );
    if ( scaled >= static_cast<double>( kQ24One ) )
        return kQ24One;
    return static_cast<uint32_t>( scaled );
}

inline Status validate_speech_rpe_config( const SpeechRpeGainConfig& cfg ) noexcept
{
    if ( !std::isfinite( cfg.eta_snn ) || cfg.eta_snn < 0.0f )
        return make_status( Errc::Invalid, "SpeechRpeGainConfig eta_snn invalid" );
    if ( !std::isfinite( cfg.event_scale_k ) || cfg.event_scale_k < 0.0f )
        return make_status( Errc::Invalid, "SpeechRpeGainConfig event_scale_k invalid" );
    if ( !std::isfinite( cfg.max_eta_speech ) || cfg.max_eta_speech < 0.0f )
        return make_status( Errc::Invalid, "SpeechRpeGainConfig max_eta_speech invalid" );
    if ( !std::isfinite( cfg.max_abs_delta_w ) || cfg.max_abs_delta_w < 0.0f )
        return make_status( Errc::Invalid, "SpeechRpeGainConfig max_abs_delta_w invalid" );
    if ( !std::isfinite( cfg.max_speech_drift_share ) || cfg.max_speech_drift_share <= 0.0f ||
         cfg.max_speech_drift_share > 1.0f )
        return make_status( Errc::Invalid, "SpeechRpeGainConfig max_speech_drift_share out of (0, 1]" );
    return {};
}

// Fixed-capacity (~32 KiB) inline tag table; avoid tiny stacks and synchronize externally
// if accessed from separate audio and feedback threads (single-owner by default).
class SpeechTagTable
{
public:
    SpeechTagTable() noexcept = default;

    void begin_utterance( const uint64_t t_start_mono_ns ) noexcept
    {
        count_ = 0u;
        overflow_drops_ = 0u;
        t_start_mono_ns_ = t_start_mono_ns;
        t_end_mono_ns_ = 0uLL;
        has_end_ts_ = false;
        state_ = SpeechTagState::kActiveUtterance;
    }

    bool tag_synapse( const uint32_t syn_id ) noexcept
    {
        if ( state_ != SpeechTagState::kActiveUtterance )
            return false;
        for ( uint32_t i = 0u; i < count_; ++i )
        {
            if ( entries_[i].syn_id == syn_id )
            {
                entries_[i].elig_q24 = kQ24One;
                return true;
            }
        }
        if ( count_ >= kMaxSpeechTags )
        {
            ++overflow_drops_;
            return false;
        }
        entries_[count_] = SpeechTagEntry { syn_id, kQ24One };
        ++count_;
        return true;
    }

    Status end_utterance( const uint64_t t_end_mono_ns ) noexcept
    {
        if ( state_ != SpeechTagState::kActiveUtterance )
            return make_status( Errc::Invalid, "end_utterance requires kActiveUtterance state" );
        if ( t_end_mono_ns < t_start_mono_ns_ )
            return make_status( Errc::Invalid, "end_utterance timestamp precedes t_start_mono_ns" );
        t_end_mono_ns_ = t_end_mono_ns;
        has_end_ts_ = true;
        state_ = SpeechTagState::kPostUtteranceDecay;
        return {};
    }

    void step_wall_tick( const uint32_t wall_step_ms ) noexcept
    {
        if ( state_ != SpeechTagState::kPostUtteranceDecay || wall_step_ms == 0u || count_ == 0u )
            return;
        const uint32_t decay_q24 = compute_speech_decay_q24( wall_step_ms );
        uint32_t write_idx = 0u;
        for ( uint32_t i = 0u; i < count_; ++i )
        {
            const uint64_t prod = static_cast<uint64_t>( entries_[i].elig_q24 ) * static_cast<uint64_t>( decay_q24 );
            const uint32_t next_q24 = static_cast<uint32_t>( prod >> 24u );
            if ( next_q24 > 0u )
            {
                entries_[write_idx] = SpeechTagEntry { entries_[i].syn_id, next_q24 };
                ++write_idx;
            }
        }
        count_ = write_idx;
    }

    void record_external_l1_drift( const float non_speech_l1 ) noexcept
    {
        if ( !std::isfinite( non_speech_l1 ) || non_speech_l1 <= 0.0f )
            return;
        total_l1_drift_accum_ += static_cast<double>( non_speech_l1 );
    }

    Status apply_speech_rpe( const uint64_t now_mono_ns,
                             const uint64_t fb_ts_mono_ns,
                             const float rpe,
                             const SpeechRpeGainConfig& cfg,
                             float* const out_deltas,
                             const std::size_t out_deltas_len,
                             SpeechRpeApplyResult* const out_result ) noexcept
    {
        const Status chk = validate_apply_inputs( now_mono_ns, fb_ts_mono_ns, rpe, cfg, out_deltas, out_result );
        if ( !chk.ok() )
            return chk;

        std::fill_n( out_deltas, out_deltas_len, 0.0f );
        const float eta_speech = std::min( cfg.eta_snn * cfg.event_scale_k, cfg.max_eta_speech );
        double batch_l1 = 0.0;
        uint32_t updated = 0u;

        for ( uint32_t i = 0u; i < count_; ++i )
        {
            const uint32_t syn_id = entries_[i].syn_id;
            if ( syn_id >= out_deltas_len )
                continue;
            const float elig = static_cast<float>( entries_[i].elig_q24 ) / static_cast<float>( kQ24One );
            const float raw_delta = eta_speech * rpe * elig;
            const float clamped = std::clamp( raw_delta, -cfg.max_abs_delta_w, cfg.max_abs_delta_w );
            out_deltas[syn_id] = clamped;
            batch_l1 += static_cast<double>( std::fabs( clamped ) );
            ++updated;
        }

        speech_l1_drift_accum_ += batch_l1;
        total_l1_drift_accum_ += batch_l1;

        out_result->updated_count = updated;
        out_result->eta_speech = eta_speech;
        out_result->batch_l1_drift = static_cast<float>( batch_l1 );
        out_result->speech_drift_share = speech_drift_share();
        out_result->drift_share_exceeded = drift_share_exceeded( cfg.max_speech_drift_share );
        return {};
    }

    SpeechTagState state() const noexcept { return state_; }
    uint32_t active_count() const noexcept { return count_; }
    uint32_t overflow_drops() const noexcept { return overflow_drops_; }
    uint64_t t_end_mono_ns() const noexcept { return t_end_mono_ns_; }
    double speech_l1_drift_accum() const noexcept { return speech_l1_drift_accum_; }
    double total_l1_drift_accum() const noexcept { return total_l1_drift_accum_; }

    uint32_t elig_q24_for( const uint32_t syn_id ) const noexcept
    {
        for ( uint32_t i = 0u; i < count_; ++i )
        {
            if ( entries_[i].syn_id == syn_id )
                return entries_[i].elig_q24;
        }
        return 0u;
    }

    float speech_drift_share() const noexcept
    {
        if ( total_l1_drift_accum_ <= 0.0 )
            return 0.0f;
        return static_cast<float>( speech_l1_drift_accum_ / total_l1_drift_accum_ );
    }

    bool drift_share_exceeded( const float max_share ) const noexcept
    {
        return !std::isfinite( max_share ) || ( speech_drift_share() > max_share );
    }

private:
    Status validate_apply_inputs( const uint64_t now_mono_ns,
                                  const uint64_t fb_ts_mono_ns,
                                  const float rpe,
                                  const SpeechRpeGainConfig& cfg,
                                  const float* const out_deltas,
                                  const SpeechRpeApplyResult* const out_result ) const noexcept
    {
        if ( out_deltas == nullptr || out_result == nullptr )
            return make_status( Errc::Invalid, "apply_speech_rpe null output pointer" );
        if ( !has_end_ts_ || state_ != SpeechTagState::kPostUtteranceDecay )
            return make_status( Errc::Invalid, "apply_speech_rpe requires completed utterance" );
        if ( fb_ts_mono_ns < t_end_mono_ns_ )
            return make_status( Errc::Invalid, "apply_speech_rpe fb_ts_mono_ns precedes t_end_mono_ns" );
        if ( now_mono_ns < fb_ts_mono_ns )
            return make_status( Errc::Invalid, "apply_speech_rpe future fb_ts_mono_ns rejected" );
        if ( ( now_mono_ns - t_end_mono_ns_ ) > cfg.max_delivery_ns )
            return make_status( Errc::Timeout, "apply_speech_rpe feedback stale beyond max_delivery_ns from t_end" );
        if ( !std::isfinite( rpe ) )
            return make_status( Errc::Invalid, "apply_speech_rpe non-finite rpe rejected" );
        return validate_speech_rpe_config( cfg );
    }

    std::array<SpeechTagEntry, kMaxSpeechTags> entries_ {};
    uint32_t count_ = 0u;
    uint32_t overflow_drops_ = 0u;
    uint64_t t_start_mono_ns_ = 0uLL;
    uint64_t t_end_mono_ns_ = 0uLL;
    double speech_l1_drift_accum_ = 0.0;
    double total_l1_drift_accum_ = 0.0;
    SpeechTagState state_ = SpeechTagState::kIdle;
    bool has_end_ts_ = false;
};

}  // namespace light_ai::core
