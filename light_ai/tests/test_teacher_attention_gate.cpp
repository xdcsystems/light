// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdint>
#include <limits>

#include "check.hpp"
#include "core/teacher_attention_gate.hpp"
#include "suites.hpp"

namespace {

void test_live_human_and_tv_rejection( TestRun& t ) {
    const core::TeacherAttentionGate gate {};

    // Live human near mic (~0.5 m): high av_sync, high D/R, high SNR -> kLessonMode
    const core::TeacherAttentionInput live_in { 0.90f, 10.0f, 18.0f, false };
    const core::TeacherAttentionDecision live_dec = gate.evaluate( live_in );
    CHECK( t, !live_dec.fail_closed );
    CHECK( t, live_dec.mode == core::AttentionRoutingMode::kLessonMode );
    CHECK( t, live_dec.attention_weight > 0.85f && live_dec.attention_weight <= 1.0f );
    CHECK( t, std::fabs( live_dec.plasticity_scale - live_dec.attention_weight ) < 1.0e-6f );
    CHECK( t, live_dec.tag_capture_enabled );
    CHECK( t, live_dec.rpe_channel_enabled );
    CHECK( t, live_dec.nrem_priority == core::NremReplayPriority::kHigh );

    // TV with large face on screen but desynchronized lips and reverberant far-field D/R -> kBackgroundMode
    const core::TeacherAttentionInput tv_in { 0.15f, 1.0f, 8.0f, false };
    const core::TeacherAttentionDecision tv_dec = gate.evaluate( tv_in );
    CHECK( t, !tv_dec.fail_closed );
    CHECK( t, tv_dec.mode == core::AttentionRoutingMode::kBackgroundMode );
    CHECK( t, tv_dec.attention_weight > 0.0f && tv_dec.attention_weight < 0.45f );
    CHECK( t, tv_dec.plasticity_scale == 0.0f );
    CHECK( t, !tv_dec.tag_capture_enabled );
    CHECK( t, !tv_dec.rpe_channel_enabled );
    CHECK( t, tv_dec.nrem_priority == core::NremReplayPriority::kLowCapped );
}

void test_owner_half_turned_and_explicit_marker( TestRun& t ) {
    const core::TeacherAttentionGate gate {};

    // Owner turned half-away: av_sync drops, but near-field D/R + SNR keeps continuous weight above threshold
    const core::TeacherAttentionInput turned_in { 0.25f, 10.0f, 16.0f, false };
    const core::TeacherAttentionDecision turned_dec = gate.evaluate( turned_in );
    CHECK( t, !turned_dec.fail_closed );
    CHECK( t, turned_dec.mode == core::AttentionRoutingMode::kLessonMode );
    CHECK( t, turned_dec.attention_weight > 0.50f && turned_dec.attention_weight < 0.65f );
    CHECK( t, turned_dec.rpe_channel_enabled && turned_dec.tag_capture_enabled );

    // Explicit lesson marker overrides low raw cues with configured floor
    const core::TeacherAttentionInput explicit_in { 0.10f, 2.0f, 6.0f, true };
    const core::TeacherAttentionDecision explicit_dec = gate.evaluate( explicit_in );
    CHECK( t, !explicit_dec.fail_closed );
    CHECK( t, explicit_dec.mode == core::AttentionRoutingMode::kLessonMode );
    CHECK( t, explicit_dec.plasticity_scale >= 0.50f );
    CHECK( t, explicit_dec.tag_capture_enabled && explicit_dec.rpe_channel_enabled );
}

void test_nrem_quota_non_displacement( TestRun& t ) {
    core::TeacherAttentionGate gate {};
    uint32_t bg_ok = 0u;
    for ( uint32_t i = 0u; i < 40u; ++i ) {
        if ( gate.try_admit_episode( core::AttentionRoutingMode::kBackgroundMode ) ) {
            ++bg_ok;
        }
    }
    CHECK( t, bg_ok == 32u );
    CHECK( t, gate.bg_admitted() == 32u );

    // Lesson episodes still get all remaining 224 slots up to 256 total
    uint32_t lesson_ok = 0u;
    for ( uint32_t i = 0u; i < 230u; ++i ) {
        if ( gate.try_admit_episode( core::AttentionRoutingMode::kLessonMode ) ) {
            ++lesson_ok;
        }
    }
    CHECK( t, lesson_ok == 224u );
    CHECK( t, gate.total_admitted() == 256u );
    CHECK( t, !gate.try_admit_episode( core::AttentionRoutingMode::kLessonMode ) );

    gate.reset_nightly_quota();
    CHECK( t, gate.total_admitted() == 0u && gate.lesson_admitted() == 0u && gate.bg_admitted() == 0u );
}

void test_fail_closed_nan_inf_inputs_and_config( TestRun& t ) {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    const core::TeacherAttentionGate gate {};

    // NaN/Inf in inputs MUST fail-closed even when explicit_lesson_marker == true
    const core::TeacherAttentionInput bad_inputs[4] = {
        { nan_val, 10.0f, 18.0f, true },
        { 0.9f, inf_val, 18.0f, true },
        { 0.9f, 10.0f, -inf_val, true },
        { nan_val, nan_val, nan_val, false },
    };
    for ( const core::TeacherAttentionInput& bad_in : bad_inputs ) {
        const core::TeacherAttentionDecision dec = gate.evaluate( bad_in );
        CHECK( t, dec.fail_closed );
        CHECK( t, dec.mode == core::AttentionRoutingMode::kBackgroundMode );
        CHECK( t, dec.plasticity_scale == 0.0f && dec.attention_weight == 0.0f );
        CHECK( t, !dec.tag_capture_enabled && !dec.rpe_channel_enabled );
    }

    // Invalid config (NaN threshold or bg cap > total cap) must fail-closed on both evaluate and try_admit_episode
    core::TeacherAttentionConfig bad_cfg {};
    bad_cfg.lesson_threshold = nan_val;
    core::TeacherAttentionGate bad_gate( bad_cfg );
    const core::TeacherAttentionInput good_in { 0.95f, 12.0f, 20.0f, true };
    const core::TeacherAttentionDecision cfg_dec = bad_gate.evaluate( good_in );
    CHECK( t, cfg_dec.fail_closed && cfg_dec.mode == core::AttentionRoutingMode::kBackgroundMode );
    CHECK( t, !bad_gate.try_admit_episode( core::AttentionRoutingMode::kLessonMode ) );

    core::TeacherAttentionConfig bad_quota_cfg {};
    bad_quota_cfg.max_total_nrem_episodes = 64u;
    bad_quota_cfg.max_bg_nrem_episodes = 128u;
    core::TeacherAttentionGate bad_quota_gate( bad_quota_cfg );
    CHECK( t, !bad_quota_gate.try_admit_episode( core::AttentionRoutingMode::kBackgroundMode ) );
}

} // namespace

void test_teacher_attention_gate( TestRun& t ) {
    test_live_human_and_tv_rejection( t );
    test_owner_half_turned_and_explicit_marker( t );
    test_nrem_quota_non_displacement( t );
    test_fail_closed_nan_inf_inputs_and_config( t );
}
