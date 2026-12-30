// SPDX-License-Identifier: MIT
// Structural BG / curiosity autonomy guards with Protocol 007 ON/OFF ablation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace core {

inline constexpr uint64_t kBgGuardHourNs = 3600000000000ULL;
inline constexpr uint8_t kBgGuardSleepPhaseMin = 1u;
inline constexpr uint8_t kBgGuardSleepPhaseMax = 5u;
inline constexpr uint8_t kBgGuardMaxPhaseCode = 7u;

struct BgAutonomyGuardConfig {
    bool guard_enabled = true;
    uint32_t max_same_repeats = 3u;
    uint32_t max_same_per_hour = 6u;
    uint64_t base_cooldown_ns = 30000000000ULL;
    uint64_t max_cooldown_ns = 3600000000000ULL;
    uint32_t max_night_utterances = 2u;
    float curiosity_rpe_floor = -0.05f;
    float min_proactive_share = 0.05f;
    uint32_t collapse_days_threshold = 3u;
    float boredom_drive_boost = 0.15f;
};

struct BgUtteranceEval {
    float effective_rpe = 0.0f;
    uint32_t consecutive_repeats = 0u;
    uint32_t hourly_count = 0u;
    uint64_t cooldown_until_ns = 0u;
    bool habituated = false;
    bool in_cooldown = false;
    bool hourly_repeat_cap_hit = false;
    bool valid_input = true;
};

struct BgCollapseStatus {
    uint32_t low_share_days = 0u;
    float recommended_boredom_boost = 0.0f;
    bool quiet_watch_collapse_alert = false;
    bool valid_input = true;
};

namespace bg_guard_detail {

inline uint64_t saturating_add_u64( const uint64_t lhs, const uint64_t rhs ) noexcept {
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if ( lhs > max_u64 - rhs ) {
        return max_u64;
    }
    return lhs + rhs;
}

inline uint64_t saturating_mul_u64( const uint64_t lhs, const uint64_t rhs ) noexcept {
    if ( lhs == 0u || rhs == 0u ) {
        return 0u;
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if ( lhs > max_u64 / rhs ) {
        return max_u64;
    }
    return lhs * rhs;
}

inline uint32_t saturating_inc_u32( const uint32_t value ) noexcept {
    const uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
    if ( value >= max_u32 ) {
        return max_u32;
    }
    return value + 1u;
}

inline bool is_valid_config( const BgAutonomyGuardConfig& cfg ) noexcept {
    if ( cfg.max_same_repeats == 0u || cfg.max_same_per_hour == 0u || cfg.collapse_days_threshold == 0u ) {
        return false;
    }
    if ( cfg.max_cooldown_ns < cfg.base_cooldown_ns ) {
        return false;
    }
    if ( !std::isfinite( cfg.curiosity_rpe_floor ) || cfg.curiosity_rpe_floor > 0.0f ) {
        return false;
    }
    if ( !std::isfinite( cfg.min_proactive_share ) || cfg.min_proactive_share < 0.0f || cfg.min_proactive_share > 1.0f ) {
        return false;
    }
    if ( !std::isfinite( cfg.boredom_drive_boost ) || cfg.boredom_drive_boost <= 0.0f || cfg.boredom_drive_boost > 1.0f ) {
        return false;
    }
    const float sum_check = cfg.min_proactive_share + cfg.boredom_drive_boost;
    return std::isfinite( sum_check );
}

}  // namespace bg_guard_detail

class BgAutonomyGuard {
public:
    explicit BgAutonomyGuard( const BgAutonomyGuardConfig& cfg = BgAutonomyGuardConfig{} ) noexcept
        : cfg_( cfg ), config_valid_( bg_guard_detail::is_valid_config( cfg ) ) {}

    bool config_valid() const noexcept { return config_valid_; }
    const BgAutonomyGuardConfig& config() const noexcept { return cfg_; }
    uint32_t night_utterances_used() const noexcept { return night_utterances_used_; }
    uint32_t low_share_days() const noexcept { return low_share_days_; }

    void reset_night_budget() noexcept { night_utterances_used_ = 0u; }

    void reset_all() noexcept {
        has_last_utterance_ = false;
        last_utterance_id_ = 0u;
        last_world_hash_ = 0u;
        last_seen_ns_ = 0u;
        consecutive_repeats_ = 0u;
        hour_window_start_ns_ = 0u;
        hourly_count_ = 0u;
        cooldown_until_ns_ = 0u;
        night_utterances_used_ = 0u;
        low_share_days_ = 0u;
    }

    BgUtteranceEval evaluate_utterance_rpe(
        const uint32_t utterance_id,
        const uint64_t world_state_hash,
        const float raw_rpe,
        const uint64_t now_mono_ns ) noexcept {
        BgUtteranceEval out{};
        if ( !config_valid_ || !std::isfinite( raw_rpe ) ) {
            out.valid_input = false;
            return out;
        }
        if ( !cfg_.guard_enabled ) {
            out.effective_rpe = raw_rpe;
            out.valid_input = true;
            return out;
        }
        update_clock_and_window( utterance_id, now_mono_ns );
        update_repeat_counters( utterance_id, world_state_hash, now_mono_ns );
        const bool hit_repeat = ( consecutive_repeats_ >= cfg_.max_same_repeats );
        const bool hit_hourly = ( hourly_count_ > cfg_.max_same_per_hour );
        out.consecutive_repeats = consecutive_repeats_;
        out.hourly_count = hourly_count_;
        out.habituated = hit_repeat;
        out.hourly_repeat_cap_hit = hit_hourly;
        if ( hit_repeat || hit_hourly ) {
            const uint64_t repeat_mult = static_cast<uint64_t>( std::max<uint32_t>( consecutive_repeats_, 1u ) );
            const uint64_t raw_delta = bg_guard_detail::saturating_mul_u64( cfg_.base_cooldown_ns, repeat_mult );
            const uint64_t delta_ns = std::min( raw_delta, cfg_.max_cooldown_ns );
            cooldown_until_ns_ = bg_guard_detail::saturating_add_u64( now_mono_ns, delta_ns );
            out.effective_rpe = 0.0f;
            out.cooldown_until_ns = cooldown_until_ns_;
            out.in_cooldown = ( now_mono_ns < cooldown_until_ns_ );
            return out;
        }
        out.effective_rpe = raw_rpe;
        out.cooldown_until_ns = cooldown_until_ns_;
        out.in_cooldown = ( now_mono_ns < cooldown_until_ns_ );
        return out;
    }

    bool allow_night_vocalization(
        const uint8_t sleep_phase_code,
        const bool teacher_attn_confirmed,
        const bool wake_probe_passed ) noexcept {
        if ( !config_valid_ ) {
            return false;
        }
        if ( !cfg_.guard_enabled ) {
            return true;
        }
        if ( sleep_phase_code >= kBgGuardSleepPhaseMin && sleep_phase_code <= kBgGuardSleepPhaseMax ) {
            return false;
        }
        if ( sleep_phase_code > kBgGuardMaxPhaseCode ) {
            return false;
        }
        if ( !teacher_attn_confirmed || !wake_probe_passed ) {
            return false;
        }
        if ( night_utterances_used_ >= cfg_.max_night_utterances ) {
            return false;
        }
        night_utterances_used_ = bg_guard_detail::saturating_inc_u32( night_utterances_used_ );
        return true;
    }

    float clamp_curiosity_rpe( const float raw_rpe ) const noexcept {
        if ( !config_valid_ || !std::isfinite( raw_rpe ) ) {
            return 0.0f;
        }
        if ( !cfg_.guard_enabled ) {
            return raw_rpe;
        }
        if ( raw_rpe < cfg_.curiosity_rpe_floor ) {
            return cfg_.curiosity_rpe_floor;
        }
        return raw_rpe;
    }

    BgCollapseStatus record_bio_day_proactive_share( const float share ) noexcept {
        BgCollapseStatus status{};
        if ( !config_valid_ || !std::isfinite( share ) || share < 0.0f || share > 1.0f ) {
            status.low_share_days = low_share_days_;
            status.valid_input = false;
            return status;
        }
        if ( !cfg_.guard_enabled ) {
            status.valid_input = true;
            return status;
        }
        if ( share < cfg_.min_proactive_share ) {
            low_share_days_ = bg_guard_detail::saturating_inc_u32( low_share_days_ );
        } else {
            low_share_days_ = 0u;
        }
        const bool collapsed = ( low_share_days_ >= cfg_.collapse_days_threshold );
        status.low_share_days = low_share_days_;
        status.quiet_watch_collapse_alert = collapsed;
        status.recommended_boredom_boost = collapsed ? cfg_.boredom_drive_boost : 0.0f;
        status.valid_input = true;
        return status;
    }

private:
    void update_clock_and_window( const uint32_t utterance_id, const uint64_t now_mono_ns ) noexcept {
        const bool clock_rewound = ( has_last_utterance_ && now_mono_ns < last_seen_ns_ );
        if ( clock_rewound ) {
            cooldown_until_ns_ = 0u;
            hour_window_start_ns_ = now_mono_ns;
            hourly_count_ = 0u;
            return;
        }
        const bool utterance_changed = ( !has_last_utterance_ || utterance_id != last_utterance_id_ );
        const bool before_window = ( now_mono_ns < hour_window_start_ns_ );
        const bool window_expired = ( !before_window && ( now_mono_ns - hour_window_start_ns_ ) >= kBgGuardHourNs );
        if ( utterance_changed || before_window || window_expired ) {
            hour_window_start_ns_ = now_mono_ns;
            hourly_count_ = 0u;
        }
    }

    void update_repeat_counters(
        const uint32_t utterance_id,
        const uint64_t world_state_hash,
        const uint64_t now_mono_ns ) noexcept {
        const bool same_context =
            ( has_last_utterance_ && utterance_id == last_utterance_id_ && world_state_hash == last_world_hash_ );
        if ( same_context ) {
            consecutive_repeats_ = bg_guard_detail::saturating_inc_u32( consecutive_repeats_ );
        } else {
            consecutive_repeats_ = 1u;
            cooldown_until_ns_ = 0u;
        }
        hourly_count_ = bg_guard_detail::saturating_inc_u32( hourly_count_ );
        has_last_utterance_ = true;
        last_utterance_id_ = utterance_id;
        last_world_hash_ = world_state_hash;
        last_seen_ns_ = now_mono_ns;
    }

    BgAutonomyGuardConfig cfg_{};
    bool config_valid_ = false;
    bool has_last_utterance_ = false;
    uint32_t last_utterance_id_ = 0u;
    uint64_t last_world_hash_ = 0u;
    uint64_t last_seen_ns_ = 0u;
    uint32_t consecutive_repeats_ = 0u;
    uint64_t hour_window_start_ns_ = 0u;
    uint32_t hourly_count_ = 0u;
    uint64_t cooldown_until_ns_ = 0u;
    uint32_t night_utterances_used_ = 0u;
    uint32_t low_share_days_ = 0u;
};

}  // namespace core
