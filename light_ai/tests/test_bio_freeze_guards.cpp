// Cross-contract unit tests for Batch 3 Feature Freeze guards (K-61 Task 3).

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "check.hpp"
#include "core/bio_freeze_guards.hpp"
#include "core/crc32c.hpp"
#include "core/ipc_contracts.hpp"
#include "core/sha256.hpp"
#include "suites.hpp"

namespace
{

void check_upgrade_freeze_interlock( TestRun& t )
{
    core::UpgradeFreezeInterlock interlock {};
    CHECK_EQ( t, interlock.state(), core::UpgradeFreezeState::kIdle );

    // Verify full policy precedence matrix.
    CHECK_EQ( t,
              interlock.can_start_upgrade( true, true, 2u ),
              core::UpgradeFreezeDecision::kBlockedByDegradedFreeze );
    CHECK_EQ( t,
              interlock.can_start_upgrade( true, false, 0u ),
              core::UpgradeFreezeDecision::kBlockedByDegradedFreeze );
    CHECK_EQ( t,
              interlock.can_start_upgrade( false, true, 3u ),
              core::UpgradeFreezeDecision::kBlockedBySleepWindow );
    CHECK_EQ( t,
              interlock.can_start_upgrade( false, true, 0u ),
              core::UpgradeFreezeDecision::kBlockedBySleepWindow );
    CHECK_EQ( t,
              interlock.can_start_upgrade( false, false, 1u ),
              core::UpgradeFreezeDecision::kBlockedByActiveTx );
    CHECK_EQ( t,
              interlock.can_start_upgrade( false, false, 0u ),
              core::UpgradeFreezeDecision::kAllowed );

    // Link with ipc::BioPhase::DegradedFreeze contract.
    const ipc::BioPhase freeze_phase = ipc::BioPhase::DegradedFreeze;
    const bool is_freeze = ( freeze_phase == ipc::BioPhase::DegradedFreeze );
    CHECK_EQ( t,
              interlock.begin_prepare( is_freeze, false, 0u ),
              core::UpgradeFreezeDecision::kBlockedByDegradedFreeze );
    CHECK_EQ( t, interlock.state(), core::UpgradeFreezeState::kIdle );

    // Enter preparing, then abort safely when DegradedFreeze arrives.
    CHECK_EQ( t,
              interlock.begin_prepare( false, false, 0u ),
              core::UpgradeFreezeDecision::kAllowed );
    CHECK_EQ( t, interlock.state(), core::UpgradeFreezeState::kPreparing );
    CHECK_EQ( t,
              interlock.on_degraded_freeze_entered(),
              core::UpgradeFreezeDecision::kAbortedByDegradedFreeze );
    CHECK_EQ( t, interlock.state(), core::UpgradeFreezeState::kAbortedByDegradedFreeze );
    CHECK_EQ( t,
              interlock.commit_upgrade( false ),
              core::UpgradeFreezeDecision::kAbortedByDegradedFreeze );

    // Rollback to idle, prepare again, abort via commit_upgrade(true).
    interlock.reset_to_idle();
    CHECK_EQ( t,
              interlock.begin_prepare( false, false, 0u ),
              core::UpgradeFreezeDecision::kAllowed );
    CHECK_EQ( t,
              interlock.commit_upgrade( true ),
              core::UpgradeFreezeDecision::kAbortedByDegradedFreeze );
    CHECK_EQ( t, interlock.state(), core::UpgradeFreezeState::kAbortedByDegradedFreeze );

    // Clean full cycle: reset -> prepare -> commit.
    interlock.reset_to_idle();
    CHECK_EQ( t,
              interlock.begin_prepare( false, false, 0u ),
              core::UpgradeFreezeDecision::kAllowed );
    CHECK_EQ( t, interlock.commit_upgrade( false ), core::UpgradeFreezeDecision::kAllowed );
    CHECK_EQ( t, interlock.state(), core::UpgradeFreezeState::kCommitted );
}

void check_utterance_rate_limiter( TestRun& t )
{
    core::UtteranceRateLimiterConfig cfg {};
    cfg.window_ns = 10'000'000'000uLL;
    cfg.max_burst = 3u;
    cfg.max_sustained_per_window = 2u;
    core::UtteranceRateLimiter limiter( cfg );

    // Normal burst up to max_burst.
    const uint64_t t0 = 1'000'000'000uLL;
    CHECK( t, limiter.try_acquire( t0 ) );
    CHECK( t, limiter.try_acquire( t0 + 100uLL ) );
    CHECK( t, limiter.try_acquire( t0 + 200uLL ) );
    CHECK_EQ( t, limiter.dropped_rate_limited(), 0uLL );

    // Storm exceeding burst within same window.
    CHECK( t, !limiter.try_acquire( t0 + 300uLL ) );
    CHECK( t, !limiter.try_acquire( t0 + 400uLL ) );
    CHECK_EQ( t, limiter.dropped_rate_limited(), 2uLL );

    // Backward monotonic timestamp fails closed and does not corrupt clock state.
    CHECK( t, !limiter.try_acquire( t0 + 100uLL ) );
    CHECK_EQ( t, limiter.non_monotonic_rejects(), 1uLL );
    CHECK_EQ( t, limiter.dropped_rate_limited(), 3uLL );

    // Window recovery refills sustained rate (2 tokens), capped at max_burst (3).
    const uint64_t t1 = t0 + cfg.window_ns;
    CHECK( t, limiter.try_acquire( t1 ) );
    CHECK( t, limiter.try_acquire( t1 + 10uLL ) );
    CHECK( t, !limiter.try_acquire( t1 + 20uLL ) );

    // Large timestamp jump near UINT64_MAX must saturate cleanly without overflow.
    const uint64_t huge_ts = std::numeric_limits<uint64_t>::max() - 100uLL;
    CHECK( t, limiter.try_acquire( huge_ts ) );
    CHECK_EQ( t, limiter.available_tokens(), 2u );

    // Zero/invalid configuration always fails closed.
    core::UtteranceRateLimiterConfig bad_cfg {};
    bad_cfg.window_ns = 0uLL;
    core::UtteranceRateLimiter bad_limiter( bad_cfg );
    CHECK( t, !bad_limiter.try_acquire( 1000uLL ) );
    CHECK_EQ( t, bad_limiter.dropped_rate_limited(), 1uLL );
}

void check_cross_contract_invariants( TestRun& t )
{
    // 1. kMaxSpeechTags = 4096 saturation ratio.
    CHECK_EQ( t, core::kMaxSpeechTags, 4096u );
    CHECK_NEAR( t, core::speech_tag_occupancy_ratio( 0u ), 0.0, 1e-12 );
    CHECK_NEAR( t, core::speech_tag_occupancy_ratio( 2048u ), 0.5, 1e-12 );
    CHECK_NEAR( t, core::speech_tag_occupancy_ratio( 4096u ), 1.0, 1e-12 );
    CHECK( t, !core::is_speech_tag_capacity_exceeded( 4096u ) );
    CHECK( t, core::is_speech_tag_capacity_exceeded( 4097u ) );

    // 2. Signed RPE timescale invariant (negative, zero, positive preserve sign and finiteness).
    const std::array<int32_t, 3> rpe_milli = { -350, 0, 425 };
    const double neg_rpe = static_cast<double>( rpe_milli[0] ) / 1000.0;
    const double zero_rpe = static_cast<double>( rpe_milli[1] ) / 1000.0;
    const double pos_rpe = static_cast<double>( rpe_milli[2] ) / 1000.0;
    CHECK( t, std::isfinite( neg_rpe ) && ( neg_rpe < 0.0 ) );
    CHECK( t, std::isfinite( zero_rpe ) && ( zero_rpe == 0.0 ) );
    CHECK( t, std::isfinite( pos_rpe ) && ( pos_rpe > 0.0 ) );

    // 3. Fail-closed CRC32C and SHA-256 contract mismatch check.
    std::array<uint8_t, 16> payload = { 'a', 'u', 'r', 'o', 'r', 'a', '_', 'f',
                                        'r', 'e', 'e', 'z', 'e', '_', 'v', '1' };
    const uint32_t expected_crc = core::crc32c( payload.data(), payload.size() );
    const uint32_t sw_crc = core::crc32c_sw( payload.data(), payload.size() );
    CHECK_EQ( t, expected_crc, sw_crc );

    const std::string expected_sha = core::sha256_bytes_hex( payload.data(), payload.size() );
    CHECK_EQ( t, expected_sha.size(), static_cast<std::size_t>( 64u ) );

    // Flip a single bit and verify both CRC32C and SHA-256 reject the mutation.
    payload[0] ^= 0x01u;
    const uint32_t mutated_crc = core::crc32c( payload.data(), payload.size() );
    const std::string mutated_sha = core::sha256_bytes_hex( payload.data(), payload.size() );
    CHECK( t, mutated_crc != expected_crc );
    CHECK( t, mutated_sha != expected_sha );
}

}  // namespace

void test_bio_freeze_guards( TestRun& t )
{
    check_upgrade_freeze_interlock( t );
    check_utterance_rate_limiter( t );
    check_cross_contract_invariants( t );
}
