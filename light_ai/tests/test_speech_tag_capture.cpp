// SPDX-License-Identifier: MIT
// tests/test_speech_tag_capture.cpp
// K-54 Task 1 unit tests for SpeechTagTable (alice_otvet_008):
// 600 ms word saturation, post-t_end 200 ms decay to ~1/e, cross-modal isolation,
// fail-closed freshness/NaN/overflow guards, eta_speech clamp, and speech_drift_share telemetry.

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "check.hpp"
#include "core/speech_tag_capture.hpp"
#include "suites.hpp"

namespace
{

using light_ai::core::kMaxSpeechTags;
using light_ai::core::kQ24One;
using light_ai::core::kQ24SpeechRpeEligDt20ms;
using light_ai::core::SpeechRpeApplyResult;
using light_ai::core::SpeechRpeGainConfig;
using light_ai::core::SpeechTagState;
using light_ai::core::SpeechTagTable;

void test_600ms_saturation_and_post_end_decay( TestRun& t )
{
    SpeechTagTable table;
    const uint64_t t_start = 1'000'000'000uLL;
    const uint64_t t_end = 1'600'000'000uLL;

    table.begin_utterance( t_start );
    CHECK_EQ( t, static_cast<uint8_t>( table.state() ), static_cast<uint8_t>( SpeechTagState::kActiveUtterance ) );
    CHECK( t, table.tag_synapse( 7u ) );

    // 600 ms word = 30 ticks of 20 ms during kActiveUtterance: initial phoneme stays saturated at 100%.
    for ( uint32_t tick = 0u; tick < 30u; ++tick )
        table.step_wall_tick( 20u );
    CHECK_EQ( t, table.elig_q24_for( 7u ), kQ24One );
    CHECK_EQ( t, kQ24One, 16777216u );
    CHECK_EQ( t, kQ24SpeechRpeEligDt20ms, 15180653u );

    // After end_utterance, 10 ticks of 20 ms = 200 ms -> decays to ~1/e = 0.36788 within 1e-3.
    CHECK( t, table.end_utterance( t_end ).ok() );
    CHECK_EQ( t, static_cast<uint8_t>( table.state() ), static_cast<uint8_t>( SpeechTagState::kPostUtteranceDecay ) );
    for ( uint32_t tick = 0u; tick < 10u; ++tick )
        table.step_wall_tick( 20u );

    const double decayed = static_cast<double>( table.elig_q24_for( 7u ) ) / static_cast<double>( kQ24One );
    const double expected_inv_e = std::exp( -1.0 );
    CHECK( t, std::fabs( decayed - expected_inv_e ) <= 1.0e-3 );

    // Continuing decay cleans zeroed entries completely (no floor-stuck residue).
    for ( uint32_t tick = 0u; tick < 250u; ++tick )
        table.step_wall_tick( 20u );
    CHECK_EQ( t, table.active_count(), 0u );
}

void test_isolation_clamp_and_drift_share( TestRun& t )
{
    SpeechTagTable table;
    const uint64_t t_start = 2'000'000'000uLL;
    const uint64_t t_end = 2'400'000'000uLL;
    const uint64_t fb_ts = 2'450'000'000uLL;
    const uint64_t now_ts = 2'550'000'000uLL;

    table.begin_utterance( t_start );
    CHECK( t, table.tag_synapse( 3u ) );
    CHECK( t, table.tag_synapse( 9u ) );
    CHECK( t, table.end_utterance( t_end ).ok() );

    // Pre-fill deltas with non-zero sentinels to verify untagged modalities receive strictly 0.0f.
    std::array<float, 16> deltas {};
    deltas.fill( 99.0f );

    SpeechRpeGainConfig cfg {};
    cfg.eta_snn = 0.02f;
    cfg.event_scale_k = 5.0f;  // 0.10 > max_eta_speech (0.05) -> must clamp to 0.05
    cfg.max_eta_speech = 0.05f;
    cfg.max_abs_delta_w = 0.02f;
    cfg.max_speech_drift_share = 0.30f;

    // Record external non-speech drift so share stays below 0.30 first.
    table.record_external_l1_drift( 0.16f );

    SpeechRpeApplyResult res {};
    CHECK( t, table.apply_speech_rpe( now_ts, fb_ts, 1.0f, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK_EQ( t, res.updated_count, 2u );
    CHECK( t, std::fabs( res.eta_speech - 0.05f ) <= 1.0e-6f );
    CHECK( t, std::fabs( deltas[3] - 0.02f ) <= 1.0e-6f );
    CHECK( t, std::fabs( deltas[9] - 0.02f ) <= 1.0e-6f );
    CHECK( t, std::fabs( res.batch_l1_drift - 0.04f ) <= 1.0e-6f );
    CHECK( t, !res.drift_share_exceeded );

    // Untagged synapses (other modalities) must be strictly 0.0f.
    for ( std::size_t idx = 0u; idx < deltas.size(); ++idx )
    {
        if ( idx == 3u || idx == 9u )
            continue;
        CHECK_EQ( t, deltas[idx], 0.0f );
    }

    // Second large speech batch pushes speech_drift_share > 0.30 -> warning flag triggers.
    SpeechRpeApplyResult res2 {};
    CHECK( t, table.apply_speech_rpe( now_ts, fb_ts, -1.0f, cfg, deltas.data(), deltas.size(), &res2 ).ok() );
    CHECK( t, std::fabs( deltas[3] + 0.02f ) <= 1.0e-6f );
    CHECK( t, res2.speech_drift_share > 0.30f );
    CHECK( t, res2.drift_share_exceeded );
    CHECK( t, table.drift_share_exceeded( 0.30f ) );
}

void test_fail_closed_guards_and_overflow( TestRun& t )
{
    SpeechTagTable table;
    const uint64_t t_start = 5'000'000'000uLL;
    const uint64_t t_end = 5'500'000'000uLL;
    const SpeechRpeGainConfig cfg {};

    table.begin_utterance( t_start );
    // Deduplication: tagging same syn_id twice keeps active_count == 1.
    CHECK( t, table.tag_synapse( 0u ) );
    CHECK( t, table.tag_synapse( 0u ) );
    CHECK_EQ( t, table.active_count(), 1u );
    CHECK_EQ( t, table.overflow_drops(), 0u );

    // Fill remaining capacity up to kMaxSpeechTags, then verify overflow drop without UB.
    for ( uint32_t syn = 1u; syn < kMaxSpeechTags; ++syn )
        CHECK( t, table.tag_synapse( syn ) );
    CHECK_EQ( t, table.active_count(), kMaxSpeechTags );
    CHECK( t, !table.tag_synapse( kMaxSpeechTags ) );
    CHECK_EQ( t, table.overflow_drops(), 1u );

    // Reject end_utterance with t_end < t_start.
    CHECK( t, !table.end_utterance( t_start - 1uLL ).ok() );
    CHECK( t, table.end_utterance( t_end ).ok() );

    std::array<float, 8> deltas {};
    deltas.fill( 42.0f );
    SpeechRpeApplyResult res {};

    // 1. Stale feedback: (now - fb_ts) = 250 ms + 1 ns -> fail-closed, deltas untouched.
    const uint64_t stale_now = t_end + cfg.max_delivery_ns + 1uLL;
    CHECK( t, !table.apply_speech_rpe( stale_now, t_end, 0.5f, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK_EQ( t, deltas[0], 42.0f );

    // 2. Future timestamp: now < fb_ts -> fail-closed.
    CHECK( t, !table.apply_speech_rpe( t_end + 10uLL, t_end + 11uLL, 0.5f, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK_EQ( t, deltas[0], 42.0f );

    // 3. Feedback anchored before t_end: fb_ts < t_end -> fail-closed.
    CHECK( t, !table.apply_speech_rpe( t_end + 10uLL, t_end - 1uLL, 0.5f, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK_EQ( t, deltas[0], 42.0f );

    // 4. Non-finite RPE (NaN / Inf) -> fail-closed.
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    CHECK( t, !table.apply_speech_rpe( t_end + 10uLL, t_end, nan_val, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK( t, !table.apply_speech_rpe( t_end + 10uLL, t_end, inf_val, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK_EQ( t, deltas[0], 42.0f );

    // 5. Null pointer -> fail-closed.
    CHECK( t, !table.apply_speech_rpe( t_end + 10uLL, t_end, 0.5f, cfg, nullptr, deltas.size(), &res ).ok() );
    CHECK( t, !table.apply_speech_rpe( t_end + 10uLL, t_end, 0.5f, cfg, deltas.data(), deltas.size(), nullptr ).ok() );
}

void test_b1_t_end_anchor_and_edge_cases( TestRun& t )
{
    SpeechTagTable table;
    const SpeechRpeGainConfig cfg {};
    std::array<float, 8> deltas {};
    deltas.fill( 17.0f );
    SpeechRpeApplyResult res {};

    // tag_synapse must reject in kIdle; apply_speech_rpe must reject before end_utterance.
    CHECK( t, !table.tag_synapse( 1u ) );
    CHECK( t, !table.apply_speech_rpe( 100uLL, 100uLL, 0.5f, cfg, deltas.data(), deltas.size(), &res ).ok() );

    const uint64_t t_start = 8'000'000'000uLL;
    const uint64_t t_end = 8'500'000'000uLL;
    table.begin_utterance( t_start );
    CHECK( t, table.tag_synapse( 2u ) );
    CHECK( t, !table.apply_speech_rpe( t_end, t_end, 0.5f, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK( t, table.end_utterance( t_end ).ok() );
    CHECK( t, !table.tag_synapse( 3u ) );  // rejected in kPostUtteranceDecay

    // B1 bypass 1: fb_ts = t_end + max_delivery_ns + 1, now = fb_ts (now - fb_ts == 0) -> must reject.
    const uint64_t late_fb = t_end + cfg.max_delivery_ns + 1uLL;
    const Status s_b1a = table.apply_speech_rpe( late_fb, late_fb, 0.5f, cfg, deltas.data(), deltas.size(), &res );
    CHECK( t, !s_b1a.ok() && s_b1a.code() == Errc::Timeout );
    CHECK_EQ( t, deltas[0], 17.0f );

    // B1 bypass 2: fb_ts = t_end + 200 ms, now = t_end + 250 ms + 1 ns -> must reject.
    const uint64_t mid_fb = t_end + 200'000'000uLL;
    const uint64_t late_now = t_end + cfg.max_delivery_ns + 1uLL;
    const Status s_b1b = table.apply_speech_rpe( late_now, mid_fb, 0.5f, cfg, deltas.data(), deltas.size(), &res );
    CHECK( t, !s_b1b.ok() && s_b1b.code() == Errc::Timeout );
    CHECK_EQ( t, deltas[0], 17.0f );

    // Exact boundary: now = t_end + max_delivery_ns -> must succeed.
    const uint64_t exact_now = t_end + cfg.max_delivery_ns;
    CHECK( t, table.apply_speech_rpe( exact_now, mid_fb, 0.5f, cfg, deltas.data(), deltas.size(), &res ).ok() );
    CHECK_EQ( t, res.updated_count, 1u );

    // N2: drift_share_exceeded(NaN) must fail closed (return true).
    CHECK( t, table.drift_share_exceeded( std::numeric_limits<float>::quiet_NaN() ) );

    // N4: invalid configs rejected.
    SpeechRpeGainConfig bad_neg = cfg;
    bad_neg.eta_snn = -0.01f;
    CHECK( t, !light_ai::core::validate_speech_rpe_config( bad_neg ).ok() );
    SpeechRpeGainConfig bad_share = cfg;
    bad_share.max_speech_drift_share = 1.5f;
    CHECK( t, !light_ai::core::validate_speech_rpe_config( bad_share ).ok() );
    SpeechRpeGainConfig bad_nan = cfg;
    bad_nan.max_abs_delta_w = std::numeric_limits<float>::quiet_NaN();
    CHECK( t, !light_ai::core::validate_speech_rpe_config( bad_nan ).ok() );

    // N4: compute_speech_decay_q24 for 0, 10, 20, and huge steps.
    CHECK_EQ( t, light_ai::core::compute_speech_decay_q24( 0u ), kQ24One );
    const uint32_t d10 = light_ai::core::compute_speech_decay_q24( 10u );
    CHECK( t, d10 > kQ24SpeechRpeEligDt20ms && d10 < kQ24One );
    CHECK_EQ( t, light_ai::core::compute_speech_decay_q24( 20u ), kQ24SpeechRpeEligDt20ms );
    CHECK_EQ( t, light_ai::core::compute_speech_decay_q24( 1'000'000u ), 0u );
}

}  // namespace

void test_speech_tag_capture( TestRun& t )
{
    test_600ms_saturation_and_post_end_decay( t );
    test_isolation_clamp_and_drift_share( t );
    test_fail_closed_guards_and_overflow( t );
    test_b1_t_end_anchor_and_edge_cases( t );
}
