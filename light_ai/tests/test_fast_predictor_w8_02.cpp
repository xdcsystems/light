// SPDX-License-Identifier: MIT
// tests/test_fast_predictor_w8_02.cpp
// Wave 8 (PR-W8-02) unit tests: zero-heap online head (< 8 KiB), determinism, self-voice veto,
// PlayingA/PlayingB & EventBargeIn reset, exponential trust decay, and atomic CRC32C A/B .fpred fallback.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <string>
#include <unistd.h>

#include "audio/fast_predictor_head.hpp"
#include "check.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{

using light_ai::audio::ArbiterState;
using light_ai::audio::FastPredStepVeto;
using light_ai::audio::FastPredictorHeadConfig;
using light_ai::audio::FastPredictorHeadParams;
using light_ai::audio::FastPredictorOnlineHead;
using light_ai::audio::FastPredictorPrediction;

FastPredictorHeadParams make_demo_params( const float class1_bias ) noexcept
{
    FastPredictorHeadParams p {};
    p.num_classes = 3u;
    p.tau = 0.8f;
    p.trust_q16 = light_ai::audio::kFastPredMaxTrustQ16;
    p.weights[0u * light_ai::audio::kFastPredFeatureDim + 0u] = 2.0f;
    p.weights[1u * light_ai::audio::kFastPredFeatureDim + 1u] = 2.5f;
    p.weights[2u * light_ai::audio::kFastPredFeatureDim + 2u] = 2.0f;
    p.biases[1] = class1_bias;
    return p;
}

void test_zero_heap_and_determinism( TestRun& t )
{
    CHECK( t, sizeof( FastPredictorOnlineHead ) < 8192u );
    CHECK( t, sizeof( FastPredictorHeadParams ) < 4096u );

    const FastPredictorHeadParams p = make_demo_params( 0.25f );
    std::array<float, light_ai::audio::kFastPredFeatureDim> feat {};
    feat[1] = 1.5f;
    feat[0] = 0.2f;

    FastPredictorPrediction r1 {};
    FastPredictorPrediction r2 {};
    CHECK( t, light_ai::audio::infer_fast_predictor_head( p, feat, r1 ).ok() );
    CHECK( t, light_ai::audio::infer_fast_predictor_head( p, feat, r2 ).ok() );
    CHECK_EQ( t, r1.pred_class, 1u );
    CHECK_EQ( t, r2.pred_class, 1u );
    CHECK_EQ( t, r1.confidence, r2.confidence );
    CHECK_EQ( t, r1.margin, r2.margin );
    CHECK( t, r1.confidence > 0.90f );

    // Non-finite feature must fail-closed without mutating output.
    feat[7] = std::numeric_limits<float>::quiet_NaN();
    FastPredictorPrediction sentinel {};
    sentinel.pred_class = 5u;
    CHECK( t, !light_ai::audio::infer_fast_predictor_head( p, feat, sentinel ).ok() );
    CHECK_EQ( t, sentinel.pred_class, 5u );
}

void test_vad_self_voice_reset_and_trust_decay( TestRun& t )
{
    FastPredictorOnlineHead head;
    FastPredictorHeadConfig cfg {};
    cfg.min_trust_q16 = 16384u;
    cfg.agreement_threshold = 0.60f;
    cfg.trust_decay_factor = 0.50f;
    CHECK( t, head.load_params( make_demo_params( 0.2f ), cfg ).ok() );

    std::array<float, light_ai::audio::kFastPredFeatureDim> feat {};
    feat[1] = 1.4f;

    // VAD inactive -> vetoed.
    const FastPredictorPrediction no_vad = head.step( 1'000'000'000uLL, false, 0u, ArbiterState::Idle, feat );
    CHECK( t, !no_vad.triggered );
    CHECK_EQ( t, static_cast<uint8_t>( no_vad.veto ), static_cast<uint8_t>( FastPredStepVeto::VadInactive ) );

    // Self-voice flag -> strict veto.
    const FastPredictorPrediction self_v =
        head.step( 1'000'000'000uLL, true, light_ai::audio::kAudioFlagSelfVoice, ArbiterState::Idle, feat );
    CHECK( t, !self_v.triggered );
    CHECK_EQ( t, static_cast<uint8_t>( self_v.veto ), static_cast<uint8_t>( FastPredStepVeto::SelfVoice ) );

    // Valid VAD step -> triggers.
    const FastPredictorPrediction ok1 = head.step( 1'000'000'000uLL, true, 0u, ArbiterState::Idle, feat );
    CHECK( t, ok1.triggered );
    CHECK_EQ( t, ok1.pred_class, 1u );

    // 50 ms later -> rate-limited (> 10 Hz).
    const FastPredictorPrediction rl = head.step( 1'050'000'000uLL, true, 0u, ArbiterState::Idle, feat );
    CHECK( t, !rl.triggered );
    CHECK_EQ( t, static_cast<uint8_t>( rl.veto ), static_cast<uint8_t>( FastPredStepVeto::RateLimited ) );

    // PlayingA resets runtime state immediately (clears rate-limit history & vetoes).
    const uint64_t resets_before = head.reset_count();
    const FastPredictorPrediction play_a = head.step( 1'060'000'000uLL, true, 0u, ArbiterState::PlayingA, feat );
    CHECK( t, !play_a.triggered );
    CHECK_EQ( t, static_cast<uint8_t>( play_a.veto ), static_cast<uint8_t>( FastPredStepVeto::PlaybackOrBargeIn ) );
    CHECK_EQ( t, head.reset_count(), resets_before + 1u );

    // PlayingB also resets.
    head.on_arbiter_state( ArbiterState::PlayingB );
    CHECK_EQ( t, head.reset_count(), resets_before + 2u );

    // EventBargeIn resets immediately.
    ipc::EventBargeIn ev {};
    ev.ts_mono_ns = 1'070'000'000uLL;
    ev.gen_id = 42u;
    ev.stage = 1u;
    head.on_barge_in( ev );
    CHECK_EQ( t, head.reset_count(), resets_before + 3u );

    // Exponential trust decay on slow-path disagreement (< 0.6) -> fail-closed disable.
    head.observe_slow_path_agreement( 0.40f );  // ~32767
    head.observe_slow_path_agreement( 0.30f );  // ~16383 < 16384 -> disabled
    CHECK( t, !head.trust_enabled() );
    const FastPredictorPrediction low_trust = head.step( 1'200'000'000uLL, true, 0u, ArbiterState::Idle, feat );
    CHECK( t, !low_trust.triggered );
    CHECK_EQ( t, static_cast<uint8_t>( low_trust.veto ), static_cast<uint8_t>( FastPredStepVeto::LowTrust ) );
}

void test_fpred_ab_crc32c_rollback( TestRun& t )
{
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ( "light_ai_w8_02_fpred_" + std::to_string( static_cast<long>( ::getpid() ) ) );
    std::error_code ec;
    std::filesystem::remove_all( dir, ec );
    CHECK( t, std::filesystem::create_directories( dir, ec ) );

    const FastPredictorHeadParams p_gen2 = make_demo_params( 0.25f );
    const FastPredictorHeadParams p_gen3 = make_demo_params( 0.75f );
    std::string path_a;
    std::string path_b;

    CHECK( t, light_ai::audio::save_fpred_ab( dir.string(), p_gen2, 2uLL, &path_a ).ok() );
    CHECK( t, light_ai::audio::save_fpred_ab( dir.string(), p_gen3, 3uLL, &path_b ).ok() );

    FastPredictorHeadParams loaded {};
    uint64_t gen = 0uLL;
    char slot = '?';
    CHECK( t, light_ai::audio::load_fpred_ab( dir.string(), loaded, gen, &slot ).ok() );
    CHECK_EQ( t, gen, 3uLL );
    CHECK_EQ( t, slot, 'B' );
    CHECK_EQ( t, loaded.biases[1], 0.75f );

    // Corrupt slot B (generation 3) with a single bit flip -> fail-closed rollback to slot A (generation 2).
    {
        const light_ai::platform::UniqueFd fd( ::open( path_b.c_str(), O_RDWR | O_CLOEXEC ) );
        CHECK( t, fd.valid() );
        uint8_t byte = 0u;
        CHECK_EQ( t, ::pread( fd.get(), &byte, 1u, 16 ), 1 );
        byte ^= 0x5Au;
        CHECK_EQ( t, ::pwrite( fd.get(), &byte, 1u, 16 ), 1 );
    }

    FastPredictorHeadParams fallback {};
    uint64_t fb_gen = 0uLL;
    char fb_slot = '?';
    CHECK( t, light_ai::audio::load_fpred_ab( dir.string(), fallback, fb_gen, &fb_slot ).ok() );
    CHECK_EQ( t, fb_gen, 2uLL );
    CHECK_EQ( t, fb_slot, 'A' );
    CHECK_EQ( t, fallback.biases[1], 0.25f );

    // Corrupt slot A too -> load fails without mutating out_params/out_generation.
    {
        const light_ai::platform::UniqueFd fd( ::open( path_a.c_str(), O_RDWR | O_CLOEXEC ) );
        CHECK( t, fd.valid() );
        uint8_t byte = 0u;
        CHECK_EQ( t, ::pread( fd.get(), &byte, 1u, 16 ), 1 );
        byte ^= 0xFFu;
        CHECK_EQ( t, ::pwrite( fd.get(), &byte, 1u, 16 ), 1 );
    }
    FastPredictorHeadParams untouched = p_gen2;
    uint64_t untouched_gen = 99uLL;
    CHECK( t, !light_ai::audio::load_fpred_ab( dir.string(), untouched, untouched_gen ).ok() );
    CHECK_EQ( t, untouched_gen, 99uLL );
    CHECK_EQ( t, untouched.biases[1], 0.25f );

    std::filesystem::remove_all( dir, ec );
}

}  // namespace

void test_fast_predictor_w8_02( TestRun& t )
{
    test_zero_heap_and_determinism( t );
    test_vad_self_voice_reset_and_trust_decay( t );
    test_fpred_ab_crc32c_rollback( t );
}
