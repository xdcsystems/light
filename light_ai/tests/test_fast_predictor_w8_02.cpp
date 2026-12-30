// SPDX-License-Identifier: MIT
// tests/test_fast_predictor_w8_02.cpp
// Wave 8 (PR-W8-02 + K-53 Task 2) unit tests: zero-heap online head (< 8 KiB), determinism, self-voice veto,
// PlayingA/PlayingB & EventBargeIn reset, exponential trust decay, atomic CRC32C A/B .fpred fallback,
// .bion/.fpred split-brain guard (Windows W1/W2), PairManifest A/B + symlink rejection, and 40x speech RPE timescale.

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
#include "core/rpe_timescale.hpp"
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
using light_ai::audio::FpredPairMatch;
using light_ai::audio::PairManifest;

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

void test_fpred_bion_pairing_windows_w1_w2( TestRun& t )
{
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ( "light_ai_k53_pair_" + std::to_string( static_cast<long>( ::getpid() ) ) );
    std::error_code ec;
    std::filesystem::remove_all( dir, ec );
    CHECK( t, std::filesystem::create_directories( dir, ec ) );

    const FastPredictorHeadParams p_g = make_demo_params( 0.30f );
    const FastPredictorHeadParams p_g1 = make_demo_params( 0.80f );
    constexpr uint64_t bion_gen_g = 100uLL;
    constexpr uint64_t bion_gen_g1 = 101uLL;

    // Window W1: .bion advanced to G+1, but .fpred only has slot A paired to G -> kMismatchFailClosed.
    CHECK( t, light_ai::audio::save_fpred_ab( dir.string(), p_g, 2uLL, nullptr, bion_gen_g ).ok() );

    FastPredictorHeadParams loaded = p_g1;
    uint64_t loaded_gen = 77uLL;
    char slot = '?';
    const FpredPairMatch w1 =
        light_ai::audio::load_fpred_ab_for_bion( dir.string(), bion_gen_g1, loaded, loaded_gen, &slot );
    CHECK_EQ( t, static_cast<uint8_t>( w1 ), static_cast<uint8_t>( FpredPairMatch::kMismatchFailClosed ) );
    CHECK_EQ( t, loaded_gen, 77uLL );
    CHECK_EQ( t, loaded.biases[1], 0.80f );

    // Caller fail-closed action on kMismatchFailClosed: zero trust_q16 and disable FastPredictorFeedback.
    FastPredictorOnlineHead head;
    CHECK( t, head.load_params( p_g ).ok() );
    CHECK( t, head.trust_enabled() );
    head.disable_trust_fail_closed();
    CHECK_EQ( t, head.trust_q16(), 0u );
    CHECK( t, !head.trust_enabled() );

    // Primary match for G on slot A.
    const FpredPairMatch ok_g =
        light_ai::audio::load_fpred_ab_for_bion( dir.string(), bion_gen_g, loaded, loaded_gen, &slot );
    CHECK_EQ( t, static_cast<uint8_t>( ok_g ), static_cast<uint8_t>( FpredPairMatch::kMatchedPrimary ) );
    CHECK_EQ( t, loaded_gen, 2uLL );
    CHECK_EQ( t, slot, 'A' );

    // Window W2: slot B updated to G+1 (gen 3), slot A still at G (gen 2), .bion rolls back to G -> fallback slot A!
    CHECK( t, light_ai::audio::save_fpred_ab( dir.string(), p_g1, 3uLL, nullptr, bion_gen_g1 ).ok() );
    const FpredPairMatch w2 =
        light_ai::audio::load_fpred_ab_for_bion( dir.string(), bion_gen_g, loaded, loaded_gen, &slot );
    CHECK_EQ( t, static_cast<uint8_t>( w2 ), static_cast<uint8_t>( FpredPairMatch::kMatchedFallbackSlot ) );
    CHECK_EQ( t, loaded_gen, 2uLL );
    CHECK_EQ( t, slot, 'A' );
    CHECK_EQ( t, loaded.biases[1], 0.30f );

    // Primary match for G+1 picks slot B.
    const FpredPairMatch ok_g1 =
        light_ai::audio::load_fpred_ab_for_bion( dir.string(), bion_gen_g1, loaded, loaded_gen, &slot );
    CHECK_EQ( t, static_cast<uint8_t>( ok_g1 ), static_cast<uint8_t>( FpredPairMatch::kMatchedPrimary ) );
    CHECK_EQ( t, loaded_gen, 3uLL );
    CHECK_EQ( t, slot, 'B' );
    CHECK_EQ( t, loaded.biases[1], 0.80f );

    // Empty dir -> kIoError.
    const std::filesystem::path empty_dir = dir / "empty";
    CHECK( t, std::filesystem::create_directories( empty_dir, ec ) );
    const FpredPairMatch io_err =
        light_ai::audio::load_fpred_ab_for_bion( empty_dir.string(), bion_gen_g, loaded, loaded_gen, &slot );
    CHECK_EQ( t, static_cast<uint8_t>( io_err ), static_cast<uint8_t>( FpredPairMatch::kIoError ) );

    std::filesystem::remove_all( dir, ec );
}

void test_pair_manifest_ab_crc_and_symlink( TestRun& t )
{
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ( "light_ai_k53_manifest_" + std::to_string( static_cast<long>( ::getpid() ) ) );
    std::error_code ec;
    std::filesystem::remove_all( dir, ec );
    CHECK( t, std::filesystem::create_directories( dir, ec ) );

    const FastPredictorHeadParams p_g = make_demo_params( 0.45f );
    PairManifest m0 {};
    m0.pair_seq = 10uLL;
    m0.bion_gen_id = 100uLL;
    m0.fpred_gen_id = 2uLL;
    m0.fpred_crc32c = light_ai::audio::compute_fpred_image_crc32c( p_g, 2uLL, 100uLL );

    PairManifest m1 {};
    m1.pair_seq = 11uLL;
    m1.bion_gen_id = 101uLL;
    m1.fpred_gen_id = 3uLL;
    m1.fpred_crc32c = light_ai::audio::compute_fpred_image_crc32c( p_g, 3uLL, 101uLL );

    std::string path_a;
    std::string path_b;
    CHECK( t, light_ai::audio::save_pair_manifest_ab( dir.string(), m0, &path_a ).ok() );
    CHECK( t, light_ai::audio::save_pair_manifest_ab( dir.string(), m1, &path_b ).ok() );

    // Load picks max pair_seq (slot B, pair_seq == 11).
    PairManifest loaded {};
    char slot = '?';
    CHECK( t, light_ai::audio::load_pair_manifest_ab( dir.string(), loaded, &slot ).ok() );
    CHECK_EQ( t, loaded.pair_seq, 11uLL );
    CHECK_EQ( t, loaded.bion_gen_id, 101uLL );
    CHECK_EQ( t, loaded.fpred_gen_id, 3uLL );
    CHECK_EQ( t, loaded.fpred_crc32c, m1.fpred_crc32c );
    CHECK_EQ( t, slot, 'B' );

    // Corrupt CRC32C of slot B -> falls back to slot A (pair_seq == 10).
    {
        const light_ai::platform::UniqueFd fd( ::open( path_b.c_str(), O_RDWR | O_CLOEXEC ) );
        CHECK( t, fd.valid() );
        uint8_t byte = 0u;
        CHECK_EQ( t, ::pread( fd.get(), &byte, 1u, 12 ), 1 );
        byte ^= 0x3Cu;
        CHECK_EQ( t, ::pwrite( fd.get(), &byte, 1u, 12 ), 1 );
    }
    PairManifest fb {};
    char fb_slot = '?';
    CHECK( t, light_ai::audio::load_pair_manifest_ab( dir.string(), fb, &fb_slot ).ok() );
    CHECK_EQ( t, fb.pair_seq, 10uLL );
    CHECK_EQ( t, fb.bion_gen_id, 100uLL );
    CHECK_EQ( t, fb_slot, 'A' );

    // Symlink rejection on both write and read.
    const std::filesystem::path sym_dir = dir / "sym_test";
    CHECK( t, std::filesystem::create_directories( sym_dir, ec ) );
    const std::filesystem::path target_a = sym_dir / "pair_manifest_a.bin";
    std::filesystem::create_symlink( path_a, target_a, ec );
    CHECK( t, !ec );
    CHECK( t, !light_ai::audio::save_pair_manifest_ab( sym_dir.string(), m0 ).ok() );
    PairManifest untouched = m1;
    CHECK( t, !light_ai::audio::load_pair_manifest_ab( sym_dir.string(), untouched ).ok() );
    CHECK_EQ( t, untouched.pair_seq, 11uLL );

    std::filesystem::remove_all( dir, ec );
}

void test_speech_rpe_40x_timescale_and_freshness( TestRun& t )
{
    using light_ai::core::compute_wall_clock_elig_decay_q24;
    using light_ai::core::is_voice_rpe_fresh;
    using light_ai::core::kQ24One;
    using light_ai::core::kQ24SpeechRpeEligDt20ms;
    using light_ai::core::kVoiceRpeDefaultMaxAgeNs;

    CHECK_EQ( t, kQ24SpeechRpeEligDt20ms, 15180653u );
    CHECK_EQ( t, compute_wall_clock_elig_decay_q24( 20.0, 200.0 ), kQ24SpeechRpeEligDt20ms );

    // 10 ticks of 20 ms = 200 ms wall-clock -> exp(-1) = 0.36787944 within 1e-4 (not 0.9753 from 40x shift).
    double trace = 1.0;
    const double decay = static_cast<double>( kQ24SpeechRpeEligDt20ms ) / static_cast<double>( kQ24One );
    for ( uint32_t tick = 0u; tick < 10u; ++tick )
        trace *= decay;
    const double expected_e_inv = std::exp( -1.0 );
    CHECK( t, std::fabs( trace - expected_e_inv ) <= 1.0e-4 );
    CHECK( t, trace < 0.50 );

    // Fail-closed invalid inputs for compute_wall_clock_elig_decay_q24.
    CHECK_EQ( t, compute_wall_clock_elig_decay_q24( 0.0, 200.0 ), 0u );
    CHECK_EQ( t, compute_wall_clock_elig_decay_q24( -20.0, 200.0 ), 0u );
    CHECK_EQ( t, compute_wall_clock_elig_decay_q24( 20.0, 0.0 ), 0u );
    CHECK_EQ( t, compute_wall_clock_elig_decay_q24( std::numeric_limits<double>::quiet_NaN(), 200.0 ), 0u );
    CHECK_EQ( t, compute_wall_clock_elig_decay_q24( 20.0, std::numeric_limits<double>::infinity() ), 0u );

    // Freshness edge cases: 0 ns, exact 250 ms, 250 ms + 1 ns (stale), and future timestamp.
    constexpr uint64_t base_ns = 5'000'000'000uLL;
    CHECK_EQ( t, kVoiceRpeDefaultMaxAgeNs, 250'000'000uLL );
    CHECK( t, is_voice_rpe_fresh( base_ns, base_ns ) );
    CHECK( t, is_voice_rpe_fresh( base_ns + kVoiceRpeDefaultMaxAgeNs, base_ns ) );
    CHECK( t, !is_voice_rpe_fresh( base_ns + kVoiceRpeDefaultMaxAgeNs + 1uLL, base_ns ) );
    CHECK( t, !is_voice_rpe_fresh( base_ns, base_ns + 1uLL ) );
}

}  // namespace

void test_fast_predictor_w8_02( TestRun& t )
{
    test_zero_heap_and_determinism( t );
    test_vad_self_voice_reset_and_trust_decay( t );
    test_fpred_ab_crc32c_rollback( t );
    test_fpred_bion_pairing_windows_w1_w2( t );
    test_pair_manifest_ab_crc_and_symlink( t );
    test_speech_rpe_40x_timescale_and_freshness( t );
}
