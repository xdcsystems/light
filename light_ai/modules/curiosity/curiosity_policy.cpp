// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_policy.cpp
// Boredom/hunger trigger, thermal/sleep gate, DA_curiosity <= 0.25*DA_social cap, no STDP.

#include <algorithm>
#include <cmath>

#include "curiosity_policy.hpp"

namespace light_ai::curiosity
{
    TriggerRejectReason evaluate_curiosity_trigger(
        const CuriosityTriggerConfig& cfg,
        const CuriosityTriggerInput& in ) noexcept
    {
        if ( !in.curiosity_enabled )
        {
            return TriggerRejectReason::Disabled;
        }
        if ( in.pause_curiosity != 0u )
        {
            return TriggerRejectReason::ThermalPaused;
        }
        if ( in.is_sleeping )
        {
            return TriggerRejectReason::Sleeping;
        }
        if ( in.vad_speech_active )
        {
            return TriggerRejectReason::VadActive;
        }
        if ( in.facts_today >= cfg.max_facts_per_day )
        {
            return TriggerRejectReason::DailyCapReached;
        }
        if ( in.last_fetch_mono_ns != 0u &&
             ( in.now_mono_ns < in.last_fetch_mono_ns || ( in.now_mono_ns - in.last_fetch_mono_ns ) < cfg.cooldown_ns ) )
        {
            return TriggerRejectReason::CooldownActive;
        }
        if ( !std::isfinite( in.boredom_score ) || !std::isfinite( in.novelty_ema ) || !std::isfinite( cfg.min_boredom ) ||
             !std::isfinite( cfg.max_novelty_ema ) )
        {
            return TriggerRejectReason::NonFiniteMetrics;
        }
        if ( in.boredom_score < cfg.min_boredom || in.novelty_ema > cfg.max_novelty_ema )
        {
            return TriggerRejectReason::LowBoredomOrHighNovelty;
        }
        return TriggerRejectReason::Allowed;
    }

    float clamp_curiosity_da( const float raw_curiosity_da, const float da_social ) noexcept
    {
        if ( !std::isfinite( raw_curiosity_da ) || !std::isfinite( da_social ) || raw_curiosity_da <= 0.0f || da_social <= 0.0f )
        {
            return 0.0f;
        }
        const float max_allowed = kCuriosityDaSocialRatioCap * da_social;
        return std::min( raw_curiosity_da, max_allowed );
    }

    ipc::EventCuriosityNovelty build_curiosity_novelty_event(
        const uint64_t ts_mono_ns,
        const uint64_t topic_hash,
        const float normalized_novelty,
        const uint32_t daily_curiosity_initiations ) noexcept
    {
        ipc::EventCuriosityNovelty ev{};
        ev.ts_mono_ns = ts_mono_ns;
        ev.topic_hash = topic_hash;
        if ( std::isfinite( normalized_novelty ) && normalized_novelty > 0.0f )
        {
            const float clamped = std::min( normalized_novelty, 1.0f );
            ev.novelty_q16 = static_cast<uint32_t>( std::lround( clamped * 65535.0f ) );
        }
        ev.flags = ( daily_curiosity_initiations < kCuriosityMaxInitiationsPerDay ) ? 1u : 0u;
        return ev;
    }
}  // namespace light_ai::curiosity
