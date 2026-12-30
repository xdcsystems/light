// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdint>
#include <limits>

#include "check.hpp"
#include "core/bg_autonomy_guard.hpp"

namespace {

void check_guard1_habituation( TestRun& t ) {
    core::BgAutonomyGuardConfig cfg{};
    cfg.max_same_repeats = 3u;
    cfg.max_same_per_hour = 4u;
    cfg.base_cooldown_ns = 1000ULL;
    cfg.max_cooldown_ns = 10000ULL;
    core::BgAutonomyGuard guard( cfg );
    CHECK( t, guard.config_valid() );

    const core::BgUtteranceEval e1 = guard.evaluate_utterance_rpe( 7u, 100ULL, 0.5f, 1000ULL );
    CHECK( t, e1.valid_input );
    CHECK_NEAR( t, e1.effective_rpe, 0.5f, 1e-6f );
    CHECK_EQ( t, e1.consecutive_repeats, 1u );
    CHECK( t, !e1.habituated );

    const core::BgUtteranceEval e2 = guard.evaluate_utterance_rpe( 7u, 100ULL, 0.5f, 2000ULL );
    CHECK_NEAR( t, e2.effective_rpe, 0.5f, 1e-6f );
    CHECK_EQ( t, e2.consecutive_repeats, 2u );

    const core::BgUtteranceEval e3 = guard.evaluate_utterance_rpe( 7u, 100ULL, 0.5f, 3000ULL );
    CHECK_NEAR( t, e3.effective_rpe, 0.0f, 1e-6f );
    CHECK_EQ( t, e3.consecutive_repeats, 3u );
    CHECK( t, e3.habituated );
    CHECK( t, e3.in_cooldown );
    CHECK_EQ( t, e3.cooldown_until_ns, 6000ULL );

    const core::BgUtteranceEval e4 = guard.evaluate_utterance_rpe( 7u, 100ULL, 0.5f, 4000ULL );
    CHECK_NEAR( t, e4.effective_rpe, 0.0f, 1e-6f );
    CHECK_EQ( t, e4.cooldown_until_ns, 8000ULL );
    CHECK( t, !e4.hourly_repeat_cap_hit );

    const core::BgUtteranceEval e5 = guard.evaluate_utterance_rpe( 7u, 200ULL, 0.6f, 5000ULL );
    CHECK_EQ( t, e5.consecutive_repeats, 1u );
    CHECK_EQ( t, e5.hourly_count, 5u );
    CHECK( t, e5.hourly_repeat_cap_hit );
    CHECK_NEAR( t, e5.effective_rpe, 0.0f, 1e-6f );

    const core::BgUtteranceEval e6 = guard.evaluate_utterance_rpe( 7u, 300ULL, 0.6f, 5000ULL + core::kBgGuardHourNs );
    CHECK_EQ( t, e6.consecutive_repeats, 1u );
    CHECK_EQ( t, e6.hourly_count, 1u );
    CHECK( t, !e6.hourly_repeat_cap_hit );
    CHECK_NEAR( t, e6.effective_rpe, 0.6f, 1e-6f );

    const core::BgUtteranceEval e7 = guard.evaluate_utterance_rpe( 8u, 300ULL, 0.4f, 6000ULL + core::kBgGuardHourNs );
    CHECK_EQ( t, e7.consecutive_repeats, 1u );
    CHECK_NEAR( t, e7.effective_rpe, 0.4f, 1e-6f );
}

void check_guard1_overflow_and_clock( TestRun& t ) {
    core::BgAutonomyGuardConfig cfg{};
    cfg.max_same_repeats = 1u;
    cfg.base_cooldown_ns = std::numeric_limits<uint64_t>::max() / 2u;
    cfg.max_cooldown_ns = std::numeric_limits<uint64_t>::max();
    core::BgAutonomyGuard guard( cfg );

    const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 10ULL;
    const core::BgUtteranceEval e1 = guard.evaluate_utterance_rpe( 1u, 1ULL, 0.3f, near_max );
    CHECK( t, e1.valid_input );
    CHECK( t, e1.habituated );
    CHECK_EQ( t, e1.cooldown_until_ns, std::numeric_limits<uint64_t>::max() );

    const core::BgUtteranceEval e_rewind = guard.evaluate_utterance_rpe( 2u, 2ULL, 0.2f, 500ULL );
    CHECK( t, e_rewind.valid_input );
    CHECK_EQ( t, e_rewind.hourly_count, 1u );

    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    const core::BgUtteranceEval e_nan = guard.evaluate_utterance_rpe( 2u, 2ULL, nan_val, 600ULL );
    CHECK( t, !e_nan.valid_input );
    CHECK_NEAR( t, e_nan.effective_rpe, 0.0f, 1e-6f );
    const core::BgUtteranceEval e_inf = guard.evaluate_utterance_rpe( 2u, 2ULL, inf_val, 700ULL );
    CHECK( t, !e_inf.valid_input );
}

void check_guard2_night_vocalization( TestRun& t ) {
    core::BgAutonomyGuardConfig cfg{};
    cfg.max_night_utterances = 2u;
    core::BgAutonomyGuard guard( cfg );

    for ( uint8_t phase = 1u; phase <= 5u; ++phase ) {
        CHECK( t, !guard.allow_night_vocalization( phase, true, true ) );
    }
    CHECK( t, !guard.allow_night_vocalization( 8u, true, true ) );
    CHECK( t, !guard.allow_night_vocalization( 0u, false, true ) );
    CHECK( t, !guard.allow_night_vocalization( 6u, true, false ) );

    CHECK( t, guard.allow_night_vocalization( 0u, true, true ) );
    CHECK( t, guard.allow_night_vocalization( 7u, true, true ) );
    CHECK_EQ( t, guard.night_utterances_used(), 2u );
    CHECK( t, !guard.allow_night_vocalization( 6u, true, true ) );

    guard.reset_night_budget();
    CHECK_EQ( t, guard.night_utterances_used(), 0u );
    CHECK( t, guard.allow_night_vocalization( 6u, true, true ) );
}

void check_guard3_curiosity_and_collapse( TestRun& t ) {
    core::BgAutonomyGuardConfig cfg{};
    cfg.curiosity_rpe_floor = -0.05f;
    cfg.min_proactive_share = 0.05f;
    cfg.collapse_days_threshold = 3u;
    cfg.boredom_drive_boost = 0.20f;
    core::BgAutonomyGuard guard( cfg );

    CHECK_NEAR( t, guard.clamp_curiosity_rpe( -0.50f ), -0.05f, 1e-6f );
    CHECK_NEAR( t, guard.clamp_curiosity_rpe( -0.02f ), -0.02f, 1e-6f );
    CHECK_NEAR( t, guard.clamp_curiosity_rpe( 0.40f ), 0.40f, 1e-6f );
    CHECK_NEAR( t, guard.clamp_curiosity_rpe( std::numeric_limits<float>::quiet_NaN() ), 0.0f, 1e-6f );
    CHECK_NEAR( t, guard.clamp_curiosity_rpe( -std::numeric_limits<float>::infinity() ), 0.0f, 1e-6f );

    const core::BgCollapseStatus d1 = guard.record_bio_day_proactive_share( 0.04f );
    CHECK( t, d1.valid_input );
    CHECK( t, !d1.quiet_watch_collapse_alert );
    CHECK_EQ( t, d1.low_share_days, 1u );

    const core::BgCollapseStatus d2 = guard.record_bio_day_proactive_share( 0.02f );
    CHECK( t, !d2.quiet_watch_collapse_alert );
    CHECK_EQ( t, d2.low_share_days, 2u );

    const core::BgCollapseStatus d_bad = guard.record_bio_day_proactive_share( -0.1f );
    CHECK( t, !d_bad.valid_input );
    CHECK_EQ( t, guard.low_share_days(), 2u );

    const core::BgCollapseStatus d3 = guard.record_bio_day_proactive_share( 0.01f );
    CHECK( t, d3.valid_input );
    CHECK( t, d3.quiet_watch_collapse_alert );
    CHECK_NEAR( t, d3.recommended_boredom_boost, 0.20f, 1e-6f );

    const core::BgCollapseStatus d_rec = guard.record_bio_day_proactive_share( 0.12f );
    CHECK( t, d_rec.valid_input );
    CHECK( t, !d_rec.quiet_watch_collapse_alert );
    CHECK_EQ( t, d_rec.low_share_days, 0u );
}

void check_ablation_and_invalid_config( TestRun& t ) {
    core::BgAutonomyGuardConfig off_cfg{};
    off_cfg.guard_enabled = false;
    off_cfg.max_same_repeats = 1u;
    core::BgAutonomyGuard off_guard( off_cfg );
    CHECK( t, off_guard.config_valid() );

    const core::BgUtteranceEval ev = off_guard.evaluate_utterance_rpe( 1u, 1ULL, 0.7f, 100ULL );
    CHECK( t, ev.valid_input );
    CHECK( t, !ev.habituated );
    CHECK_NEAR( t, ev.effective_rpe, 0.7f, 1e-6f );
    CHECK( t, off_guard.allow_night_vocalization( 3u, false, false ) );
    CHECK_NEAR( t, off_guard.clamp_curiosity_rpe( -0.8f ), -0.8f, 1e-6f );
    const core::BgCollapseStatus st = off_guard.record_bio_day_proactive_share( 0.0f );
    CHECK( t, st.valid_input );
    CHECK( t, !st.quiet_watch_collapse_alert );

    core::BgAutonomyGuardConfig bad_cfg{};
    bad_cfg.guard_enabled = false;
    bad_cfg.curiosity_rpe_floor = std::numeric_limits<float>::quiet_NaN();
    core::BgAutonomyGuard bad_guard( bad_cfg );
    CHECK( t, !bad_guard.config_valid() );
    CHECK( t, !bad_guard.evaluate_utterance_rpe( 1u, 1ULL, 0.5f, 100ULL ).valid_input );
    CHECK( t, !bad_guard.allow_night_vocalization( 0u, true, true ) );
    CHECK_NEAR( t, bad_guard.clamp_curiosity_rpe( 0.5f ), 0.0f, 1e-6f );
    CHECK( t, !bad_guard.record_bio_day_proactive_share( 0.5f ).valid_input );
}

}  // namespace

void test_bg_autonomy_guard( TestRun& t ) {
    check_guard1_habituation( t );
    check_guard1_overflow_and_clock( t );
    check_guard2_night_vocalization( t );
    check_guard3_curiosity_and_collapse( t );
    check_ablation_and_invalid_config( t );
}
