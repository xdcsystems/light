// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace core {

enum class AttentionRoutingMode : uint8_t {
    kLessonMode = 0,
    kBackgroundMode = 1
};

enum class NremReplayPriority : uint8_t {
    kLowCapped = 0,
    kHigh = 1
};

struct TeacherAttentionConfig {
    bool is_valid() const noexcept {
        const bool floats_finite = std::isfinite( w_av_sync ) && std::isfinite( w_dr_ratio ) && std::isfinite( w_snr )
                                   && std::isfinite( dr_min_db ) && std::isfinite( dr_max_db )
                                   && std::isfinite( snr_min_db ) && std::isfinite( snr_max_db )
                                   && std::isfinite( lesson_threshold ) && std::isfinite( explicit_lesson_floor );
        if ( !floats_finite ) {
            return false;
        }
        const bool weights_ok = ( w_av_sync >= 0.0f ) && ( w_dr_ratio >= 0.0f ) && ( w_snr >= 0.0f )
                                && ( ( w_av_sync + w_dr_ratio + w_snr ) > 0.0f );
        const bool ranges_ok = ( dr_max_db > dr_min_db ) && ( snr_max_db > snr_min_db );
        const bool thresh_ok = ( lesson_threshold >= 0.0f ) && ( lesson_threshold <= 1.0f )
                               && ( explicit_lesson_floor >= 0.0f ) && ( explicit_lesson_floor <= 1.0f );
        const bool quota_ok = ( max_total_nrem_episodes > 0u ) && ( max_bg_nrem_episodes <= max_total_nrem_episodes );
        return weights_ok && ranges_ok && thresh_ok && quota_ok;
    }

    float w_av_sync = 0.45f;
    float w_dr_ratio = 0.35f;
    float w_snr = 0.20f;
    float dr_min_db = 0.0f;
    float dr_max_db = 12.0f;
    float snr_min_db = 0.0f;
    float snr_max_db = 20.0f;
    float lesson_threshold = 0.45f;
    float explicit_lesson_floor = 0.50f;
    uint32_t max_total_nrem_episodes = 256u;
    uint32_t max_bg_nrem_episodes = 32u;
};

struct TeacherAttentionInput {
    float av_sync_score = 0.0f;
    float dr_ratio_db = 0.0f;
    float snr_db = 0.0f;
    bool explicit_lesson_marker = false;
};

// kBackgroundMode contract (zero online plasticity, passive night replay):
//   online:    plasticity_scale == 0, no tag capture, no RPE channel. These three fields rule the awake path only.
//   admission: try_admit_episode( kBackgroundMode ) grants at most max_bg_nrem_episodes (32) of the
//              max_total_nrem_episodes (256) slots per night, in arrival order.
//   night:     passive_nrem_replay == true. The offline NREM replay of an admitted episode does not read
//              plasticity_scale: it may consolidate the episode passively, at kLowCapped priority, without tags or RPE.
//   invalid:   fail_closed also reports kBackgroundMode, but with passive_nrem_replay == false: the caller drops
//              the episode and never passes its mode to try_admit_episode().
// kLessonMode episodes learn online and replay at kHigh priority, so passive_nrem_replay stays false for them.
struct TeacherAttentionDecision {
    AttentionRoutingMode mode = AttentionRoutingMode::kBackgroundMode;
    float attention_weight = 0.0f;
    float plasticity_scale = 0.0f;
    bool tag_capture_enabled = false;
    bool rpe_channel_enabled = false;
    NremReplayPriority nrem_priority = NremReplayPriority::kLowCapped;
    bool fail_closed = false;
    bool passive_nrem_replay = false;
};

class TeacherAttentionGate {
public:
    explicit TeacherAttentionGate( const TeacherAttentionConfig& config = TeacherAttentionConfig {} ) noexcept
        : config_( config ) {}

    TeacherAttentionDecision evaluate( const TeacherAttentionInput& input ) const noexcept {
        TeacherAttentionDecision fail_decision {};
        fail_decision.fail_closed = true;
        const bool inputs_finite = std::isfinite( input.av_sync_score ) && std::isfinite( input.dr_ratio_db )
                                   && std::isfinite( input.snr_db );
        if ( !config_.is_valid() || !inputs_finite ) {
            return fail_decision;
        }

        const float n_av = std::clamp( input.av_sync_score, 0.0f, 1.0f );
        const float n_dr = std::clamp( ( input.dr_ratio_db - config_.dr_min_db ) / ( config_.dr_max_db - config_.dr_min_db ),
                                       0.0f, 1.0f );
        const float n_snr = std::clamp( ( input.snr_db - config_.snr_min_db ) / ( config_.snr_max_db - config_.snr_min_db ),
                                        0.0f, 1.0f );
        const float w_sum = config_.w_av_sync + config_.w_dr_ratio + config_.w_snr;
        const float raw_weight = ( config_.w_av_sync * n_av + config_.w_dr_ratio * n_dr + config_.w_snr * n_snr ) / w_sum;
        if ( !std::isfinite( raw_weight ) ) {
            return fail_decision;
        }
        const float weight = std::clamp( raw_weight, 0.0f, 1.0f );

        TeacherAttentionDecision decision {};
        decision.attention_weight = weight;
        const bool is_lesson = input.explicit_lesson_marker || ( weight >= config_.lesson_threshold );
        if ( !is_lesson ) {
            decision.passive_nrem_replay = true;
            return decision;
        }

        decision.mode = AttentionRoutingMode::kLessonMode;
        decision.plasticity_scale = input.explicit_lesson_marker ? std::max( weight, config_.explicit_lesson_floor ) : weight;
        decision.tag_capture_enabled = true;
        decision.rpe_channel_enabled = true;
        decision.nrem_priority = NremReplayPriority::kHigh;
        return decision;
    }

    bool try_admit_episode( const AttentionRoutingMode mode ) noexcept {
        if ( !config_.is_valid() ) {
            return false;
        }
        if ( bg_admitted_ > config_.max_total_nrem_episodes ) {
            return false;
        }
        const uint32_t remaining_total = config_.max_total_nrem_episodes - bg_admitted_;
        if ( lesson_admitted_ >= remaining_total ) {
            return false;
        }
        switch ( mode ) {
            case AttentionRoutingMode::kLessonMode:
                ++lesson_admitted_;
                return true;
            case AttentionRoutingMode::kBackgroundMode:
                if ( bg_admitted_ >= config_.max_bg_nrem_episodes ) {
                    return false;
                }
                ++bg_admitted_;
                return true;
        }
        return false;
    }

    void reset_nightly_quota() noexcept {
        lesson_admitted_ = 0u;
        bg_admitted_ = 0u;
    }

    uint32_t total_admitted() const noexcept { return lesson_admitted_ + bg_admitted_; }

    uint32_t lesson_admitted() const noexcept { return lesson_admitted_; }

    uint32_t bg_admitted() const noexcept { return bg_admitted_; }

    const TeacherAttentionConfig& config() const noexcept { return config_; }

private:
    TeacherAttentionConfig config_ {};
    uint32_t lesson_admitted_ = 0u;
    uint32_t bg_admitted_ = 0u;
};

} // namespace core
