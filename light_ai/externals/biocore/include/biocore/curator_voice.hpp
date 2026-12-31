// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/curator_voice.hpp
// CuratorVoice directive engine and SPEAK_INITIATE anti-spam gate (Master Plan v3.0 s2.2, s4.4.3).
#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

#include "core/ipc_contracts.hpp"

namespace biocore
{
    inline constexpr uint64_t kNsPerSec = 1000000000uLL;
    inline constexpr uint64_t kNsPerMin = 60uLL * kNsPerSec;
    inline constexpr uint64_t kNsPerHour = 3600uLL * kNsPerSec;
    inline constexpr uint64_t kNsPerDay = 24uLL * kNsPerHour;

    // Backoff ladder on ignored proactive speech: 5 -> 15 -> 45 min (Master Plan v3.0 s4.4.3).
    inline constexpr std::array<uint64_t, 3> kCuratorBackoffStageNs = { {
            5uLL * kNsPerMin,
            15uLL * kNsPerMin,
            45uLL * kNsPerMin,
    } };

    struct CuratorVoiceConfig
    {
        uint32_t max_initiations_per_hour = 3u;
        uint32_t max_curiosity_initiations_per_day = 1u;
        uint64_t min_vad_silence_ns = 4uLL * kNsPerSec;        // 3..5 s silence before initiating
        uint64_t min_return_absence_ns = 10uLL * kNsPerMin;    // 10..15 min absence return hysteresis
        double min_voice_energy = 0.35;
        double initiation_energy_cost = 0.30;
        double energy_recovery_per_sec = 0.002;
    };

    // Reboot-safe serializable state stored inside .bion v15 kSecSlowBioCurator.
    // Stores clock-independent remaining/elapsed durations rather than boot-relative monotonic deadlines.
    struct alignas( 8 ) CuratorVoiceState
    {
        uint64_t cooldown_remaining_ns = 0uLL;
        uint64_t hour_elapsed_ns = 0uLL;
        uint64_t day_elapsed_ns = 0uLL;
        double voice_energy = 1.0;
        uint32_t backoff_stage = 0u;  // 0 -> 5m, 1 -> 15m, 2 -> 45m
        uint32_t hourly_count = 0u;
        uint32_t daily_curiosity_count = 0u;
        uint32_t reserved = 0u;
    };
    static_assert( sizeof( CuratorVoiceState ) == 48 );
    static_assert( std::is_trivially_copyable_v<CuratorVoiceState> );

    struct CuratorInputs
    {
        uint64_t now_ns = 0uLL;
        ipc::CircadianPhase circadian_phase = ipc::CircadianPhase::Wake;
        ipc::BioPhase bio_phase = ipc::BioPhase::Awake;
        bool human_addressed = false;          // explicit user utterance awaiting response
        bool wants_proactive_speak = false;    // BioCore / BG wants SPEAK_INITIATE
        bool is_curiosity_candidate = false;   // proactive speak from curiosity ring
        bool person_present = false;
        uint64_t person_absence_before_return_ns = 0uLL;
        uint64_t vad_silence_ns = 0uLL;
        double da_level = 0.5;
        double ne_level = 0.5;
        double sht_level = 0.5;
        uint32_t gen_id = 0u;
        uint64_t topic_hash_hint = 0uLL;
        // Signal quality of a teacher episode, routed by core::TeacherAttentionGate; CuratorVoice does not read it.
        // The defaults score 0 (background, no online plasticity); the gate fails closed on NaN/Inf.
        float av_sync_score = 0.0f;           // lip/voice synchrony, [0, 1]
        float dr_ratio_db = 0.0f;             // direct-to-reverberant ratio
        float snr_db = 0.0f;
        bool explicit_lesson_marker = false;
    };

    class CuratorVoice
    {
    public:
        explicit CuratorVoice( const CuratorVoiceConfig& config = CuratorVoiceConfig{} ) noexcept;

        // Advances energy recovery and duration timers, then evaluates directive.
        ipc::CuratorDirectivePayload evaluate( const CuratorInputs& in, double dt_sec ) noexcept;

        // Feedback hooks for anti-spam backoff ladder.
        void on_human_replied() noexcept;
        void on_proactive_ignored() noexcept;

        // Re-anchors monotonic tracking cleanly after .bion restore / reboot while preserving durations and caps.
        void load_state( const CuratorVoiceState& state ) noexcept;
        const CuratorVoiceState& state() const noexcept { return state_; }
        const CuratorVoiceConfig& config() const noexcept { return config_; }

    private:
        bool check_proactive_gate( const CuratorInputs& in ) const noexcept;
        void advance_timers( uint64_t now_ns, double dt_sec ) noexcept;

    private:
        CuratorVoiceConfig config_;
        CuratorVoiceState state_{};
        uint64_t last_now_ns_ = 0uLL;
        bool has_last_now_ = false;
    };
    // import_bion_v15() copies the curator into its staging backend: the copy must not allocate or throw.
    static_assert( std::is_trivially_copyable_v<CuratorVoice> );
}  // namespace biocore
