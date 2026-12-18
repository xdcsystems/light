// SPDX-License-Identifier: MIT
// externals/biocore/src/curator_voice.cpp
// Reboot-safe CuratorVoice anti-spam SPEAK_INITIATE gate and tone/scene directive mapper.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "biocore/curator_voice.hpp"

namespace
{
    // One day clears every timer: a longer step is capped, so the cast stays defined and the sums cannot wrap.
    constexpr uint64_t kMaxStepNs = biocore::kNsPerDay;
    constexpr double kMaxStepSec = 86400.0;

    double sanitize_non_neg( const double v, const double fallback ) noexcept
    {
        return ( std::isfinite( v ) && v >= 0.0 ) ? v : fallback;
    }

    uint8_t select_tone_tag( const biocore::CuratorInputs& in ) noexcept
    {
        if ( in.circadian_phase == ipc::CircadianPhase::SleepQuiet || in.bio_phase == ipc::BioPhase::SleepConsolidation )
        {
            return 4u;  // sleepy
        }
        if ( in.ne_level > 0.75 && in.sht_level < 0.35 )
        {
            return 3u;  // cautious
        }
        if ( in.is_curiosity_candidate || in.ne_level > 0.65 )
        {
            return 2u;  // curious
        }
        if ( in.da_level > 0.65 )
        {
            return 1u;  // warm
        }
        return 0u;  // calm
    }

    uint8_t select_scene_tag( const biocore::CuratorInputs& in, const uint64_t min_absence_ns ) noexcept
    {
        if ( !in.person_present )
        {
            return 0u;  // empty
        }
        if ( in.person_absence_before_return_ns >= min_absence_ns )
        {
            return 2u;  // person_returned
        }
        return 1u;  // person_near
    }

    uint64_t saturating_sub( const uint64_t a, const uint64_t b ) noexcept
    {
        return ( a > b ) ? ( a - b ) : 0uLL;
    }
}  // namespace

namespace biocore
{
    CuratorVoice::CuratorVoice( const CuratorVoiceConfig& config ) noexcept
      : config_( config )
    {
        const CuratorVoiceConfig defaults{};
        config_.min_voice_energy = sanitize_non_neg( config_.min_voice_energy, defaults.min_voice_energy );
        config_.initiation_energy_cost = sanitize_non_neg( config_.initiation_energy_cost, defaults.initiation_energy_cost );
        config_.energy_recovery_per_sec =
            sanitize_non_neg( config_.energy_recovery_per_sec, defaults.energy_recovery_per_sec );
    }

    void CuratorVoice::load_state( const CuratorVoiceState& state ) noexcept
    {
        state_ = state;
        if ( !std::isfinite( state_.voice_energy ) )
        {
            state_.voice_energy = 0.0;
        }
        state_.voice_energy = std::clamp( state_.voice_energy, 0.0, 1.0 );
        if ( state_.backoff_stage > 2u )
        {
            state_.backoff_stage = 2u;
        }
        if ( state_.cooldown_remaining_ns > kCuratorBackoffStageNs[2] )
        {
            state_.cooldown_remaining_ns = kCuratorBackoffStageNs[2];
        }
        // Inside their windows: a corrupt value neither overflows the sums nor clears the caps on the next tick.
        state_.hour_elapsed_ns = std::min<uint64_t>( state_.hour_elapsed_ns, kNsPerHour - 1uLL );
        state_.day_elapsed_ns = std::min<uint64_t>( state_.day_elapsed_ns, kNsPerDay - 1uLL );
        has_last_now_ = false;
        last_now_ns_ = 0uLL;
    }

    void CuratorVoice::advance_timers( const uint64_t now_ns, const double dt_sec ) noexcept
    {
        uint64_t elapsed_ns = 0uLL;
        if ( has_last_now_ && now_ns > last_now_ns_ )
        {
            elapsed_ns = std::min( now_ns - last_now_ns_, kMaxStepNs );
        }
        if ( elapsed_ns == 0uLL && std::isfinite( dt_sec ) && dt_sec > 0.0 )
        {
            elapsed_ns = static_cast<uint64_t>( std::min( dt_sec, kMaxStepSec ) * static_cast<double>( kNsPerSec ) );
        }
        if ( !has_last_now_ || now_ns > last_now_ns_ )
        {
            last_now_ns_ = now_ns;
            has_last_now_ = true;
        }

        if ( elapsed_ns == 0uLL )
        {
            return;
        }
        const double elapsed_sec = static_cast<double>( elapsed_ns ) / static_cast<double>( kNsPerSec );
        state_.voice_energy = std::clamp( state_.voice_energy + ( config_.energy_recovery_per_sec * elapsed_sec ), 0.0, 1.0 );
        state_.cooldown_remaining_ns = saturating_sub( state_.cooldown_remaining_ns, elapsed_ns );
        state_.hour_elapsed_ns += elapsed_ns;
        if ( state_.hour_elapsed_ns >= kNsPerHour )
        {
            state_.hour_elapsed_ns %= kNsPerHour;
            state_.hourly_count = 0u;
        }
        state_.day_elapsed_ns += elapsed_ns;
        if ( state_.day_elapsed_ns >= kNsPerDay )
        {
            state_.day_elapsed_ns %= kNsPerDay;
            state_.daily_curiosity_count = 0u;
        }
    }

    bool CuratorVoice::check_proactive_gate( const CuratorInputs& in ) const noexcept
    {
        if ( !in.wants_proactive_speak || !in.person_present )
        {
            return false;
        }
        if ( in.circadian_phase == ipc::CircadianPhase::SleepQuiet )
        {
            return false;
        }
        if ( in.bio_phase == ipc::BioPhase::SleepConsolidation || in.bio_phase == ipc::BioPhase::DegradedFreeze )
        {
            return false;
        }
        if ( state_.cooldown_remaining_ns > 0uLL )
        {
            return false;
        }
        if ( state_.hourly_count >= config_.max_initiations_per_hour )
        {
            return false;
        }
        if ( in.is_curiosity_candidate && state_.daily_curiosity_count >= config_.max_curiosity_initiations_per_day )
        {
            return false;
        }
        if ( in.vad_silence_ns < config_.min_vad_silence_ns )
        {
            return false;
        }
        if ( !in.is_curiosity_candidate && in.person_absence_before_return_ns < config_.min_return_absence_ns )
        {
            return false;
        }
        return state_.voice_energy >= config_.min_voice_energy;
    }

    ipc::CuratorDirectivePayload CuratorVoice::evaluate( const CuratorInputs& in, const double dt_sec ) noexcept
    {
        advance_timers( in.now_ns, dt_sec );

        ipc::CuratorDirectivePayload out{};
        out.ts_mono_ns = in.now_ns;
        out.gen_id = in.gen_id;
        out.tone_tag = select_tone_tag( in );
        out.scene_tag = select_scene_tag( in, config_.min_return_absence_ns );
        out.topic_hash_hint = in.topic_hash_hint;
        out.proactive_allowed = 0u;

        if ( in.bio_phase == ipc::BioPhase::SleepConsolidation )
        {
            out.directive = static_cast<uint8_t>( ipc::ActionDirective::SleepConsolidate );
            return out;
        }
        if ( in.human_addressed )
        {
            out.directive = static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond );
            return out;
        }
        if ( check_proactive_gate( in ) )
        {
            out.directive = static_cast<uint8_t>( ipc::ActionDirective::SpeakInitiate );
            out.proactive_allowed = 1u;
            ++state_.hourly_count;
            if ( in.is_curiosity_candidate )
            {
                ++state_.daily_curiosity_count;
            }
            state_.voice_energy = std::clamp( state_.voice_energy - config_.initiation_energy_cost, 0.0, 1.0 );
            state_.cooldown_remaining_ns = kCuratorBackoffStageNs[state_.backoff_stage];
            return out;
        }

        out.directive = static_cast<uint8_t>( in.person_present ? ipc::ActionDirective::OrientTrack
                                                                : ipc::ActionDirective::SilentWatch );
        return out;
    }

    void CuratorVoice::on_human_replied() noexcept
    {
        state_.backoff_stage = 0u;
        state_.cooldown_remaining_ns = 0uLL;
    }

    void CuratorVoice::on_proactive_ignored() noexcept
    {
        if ( state_.backoff_stage < 2u )
        {
            ++state_.backoff_stage;
        }
        state_.cooldown_remaining_ns = kCuratorBackoffStageNs[state_.backoff_stage];
    }
}  // namespace biocore
