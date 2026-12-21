// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_policy.hpp
// Boredom/hunger trigger, thermal/sleep gate, DA_curiosity <= 0.25*DA_social cap, no STDP.
#pragma once

#include <cstdint>

#include "core/ipc_contracts.hpp"

namespace light_ai::curiosity
{
    inline constexpr float kCuriosityDaSocialRatioCap = 0.25f;
    inline constexpr uint32_t kCuriosityMaxInitiationsPerDay = 1u;

    struct CuriosityTriggerConfig
    {
        float min_boredom = 0.65f;
        float max_novelty_ema = 0.25f;
        uint64_t cooldown_ns = 300000000000ull;  // 5 min default cooldown
        uint32_t max_facts_per_day = 24u;
    };

    struct CuriosityTriggerInput
    {
        float boredom_score = 0.0f;
        float novelty_ema = 1.0f;
        uint64_t now_mono_ns = 0u;
        uint64_t last_fetch_mono_ns = 0u;
        uint32_t facts_today = 0u;
        uint8_t pause_curiosity = 0u;  // 1 when thermal L1/L2/L3 active
        bool is_sleeping = false;
        bool vad_speech_active = false;
        bool person_present = false;
        bool curiosity_enabled = true;
    };

    enum class TriggerRejectReason : uint8_t
    {
        Allowed = 0u,
        Disabled = 1u,
        ThermalPaused = 2u,
        Sleeping = 3u,
        VadActive = 4u,
        DailyCapReached = 5u,
        CooldownActive = 6u,
        LowBoredomOrHighNovelty = 7u,
        NonFiniteMetrics = 8u
    };

    // Evaluates whether autonomous curiosity web-foraging may trigger now.
    // Fail-closed on thermal pause (pause_curiosity != 0), sleep, VAD speech,
    // daily fact cap, cooldown, or non-finite inputs.
    [[nodiscard]] TriggerRejectReason evaluate_curiosity_trigger(
        const CuriosityTriggerConfig& cfg,
        const CuriosityTriggerInput& in ) noexcept;

    // Enforces DA_curiosity <= 0.25 * DA_social (clamped to >= 0, fail-closed on NaN/Inf).
    [[nodiscard]] float clamp_curiosity_da( float raw_curiosity_da, float da_social ) noexcept;

    // Builds ipc::EventCuriosityNovelty with novelty_q16 clamped to [0, 65535]
    // and speak-candidate flag gated by daily_curiosity_initiations < 1.
    // Curiosity NEVER enables direct STDP (da_stdp_gate remains 0).
    [[nodiscard]] ipc::EventCuriosityNovelty build_curiosity_novelty_event(
        uint64_t ts_mono_ns,
        uint64_t topic_hash,
        float normalized_novelty,
        uint32_t daily_curiosity_initiations ) noexcept;
}  // namespace light_ai::curiosity
