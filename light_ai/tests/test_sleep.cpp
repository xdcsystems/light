// SPDX-License-Identifier: MIT
// tests/test_sleep.cpp
// Unit tests for non-motor NREM SWR and cognitive/emotional REM replay planners (PR-W4-02).

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "biocore/basal_ganglia.hpp"
#include "biocore/sleep_replay_planner.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{

using biocore::is_in_motor_or_bg_slice;
using biocore::kBgMotorSliceBegin;
using biocore::kBgMotorSliceEnd;
using biocore::kSleepAbortPollStride;
using biocore::kSleepMinReadoutMargin;
using biocore::plan_nrem_swr_replay;
using biocore::plan_rem_non_motor;
using biocore::SleepEpisodeCandidate;
using biocore::SleepReplayPlan;

SleepEpisodeCandidate make_cand( const uint64_t id,
                                 const double abs_rpe,
                                 const uint32_t recall_count,
                                 const float emotion,
                                 const float margin ) noexcept
{
    SleepEpisodeCandidate c {};
    c.episode_id = id;
    c.tier1_attr_id = static_cast<uint32_t>( id );
    c.neuron_idx = 10u;
    c.abs_rpe = abs_rpe;
    c.recall_count = recall_count;
    c.emotion_valence = emotion;
    c.readout_margin = margin;
    return c;
}

void test_nrem_priority_and_ghost_filter( TestRun& t )
{
    std::array<SleepEpisodeCandidate, 7> cands {};
    cands[0] = make_cand( 10u, 0.5, 0u, 0.1f, 0.50f );   // score = 0.5
    cands[1] = make_cand( 20u, 0.5, 3u, 0.1f, 0.50f );   // score = 0.5 * 3 = 1.5
    cands[2] = make_cand( 30u, 1.5, 0u, 0.1f, 0.50f );   // score = 1.5 (tie with 20 -> 20 wins)
    cands[3] = make_cand( 40u, 9.0, 9u, 0.9f, 0.50f );   // self_voice ghost
    cands[3].is_self_voice = true;
    cands[4] = make_cand( 50u, 9.0, 9u, 0.9f, 0.05f );   // low readout margin ghost
    cands[5] = make_cand( 60u, 9.0, 9u, 0.9f, 0.50f );   // quarantined ghost
    cands[5].quarantined = true;
    cands[6] = make_cand( 70u, std::nan( "" ), 1u, 0.1f, 0.50f );  // invalid RPE

    const std::atomic<bool> abort_flag { false };
    SleepReplayPlan plan {};
    const Status st = plan_nrem_swr_replay( cands.data(), cands.size(), abort_flag, kSleepMinReadoutMargin, plan );
    CHECK( t, st.ok() );
    CHECK_EQ( t, plan.nrem_count, 3u );
    CHECK_EQ( t, plan.ghost_rejected, 4u );
    CHECK_EQ( t, plan.nrem_ids[0], 20uLL );
    CHECK_EQ( t, plan.nrem_ids[1], 30uLL );
    CHECK_EQ( t, plan.nrem_ids[2], 10uLL );
}

void test_rem_rejects_motor_bg_slice_and_locked( TestRun& t )
{
    CHECK( t, !is_in_motor_or_bg_slice( static_cast<uint16_t>( kBgMotorSliceBegin - 1u ) ) );
    CHECK( t, is_in_motor_or_bg_slice( kBgMotorSliceBegin ) );
    CHECK( t, is_in_motor_or_bg_slice( static_cast<uint16_t>( kBgMotorSliceEnd - 1u ) ) );
    CHECK( t, !is_in_motor_or_bg_slice( kBgMotorSliceEnd ) );

    std::array<SleepEpisodeCandidate, 5> cands {};
    cands[0] = make_cand( 1u, 0.1, 0u, -0.8f, 0.40f );  // accepted (strong negative emotion)
    cands[1] = make_cand( 2u, 0.1, 1u, 0.3f, 0.40f );   // accepted (score = 0.6)
    cands[2] = make_cand( 3u, 0.9, 5u, 1.0f, 0.90f );   // rejected: motor/cerebellar
    cands[2].is_motor_or_cerebellar = true;
    cands[3] = make_cand( 4u, 0.9, 5u, 1.0f, 0.90f );   // rejected: inside BG [208, 256)
    cands[3].neuron_idx = kBgMotorSliceBegin;
    cands[4] = make_cand( 5u, 0.9, 5u, 1.0f, 0.90f );   // rejected: structural_locked
    cands[4].structural_locked = true;

    const std::atomic<bool> abort_flag { false };
    SleepReplayPlan plan {};
    const Status st = plan_rem_non_motor( cands.data(), cands.size(), abort_flag, kSleepMinReadoutMargin, plan );
    CHECK( t, st.ok() );
    CHECK_EQ( t, plan.rem_count, 2u );
    CHECK_EQ( t, plan.motor_rejected, 2u );
    CHECK_EQ( t, plan.locked_rejected, 1u );
    CHECK_EQ( t, plan.rem_ids[0], 1uLL );
    CHECK_EQ( t, plan.rem_ids[1], 2uLL );
}

void test_abort_flag_preserves_out_plan( TestRun& t )
{
    CHECK_EQ( t, kSleepAbortPollStride, 64u );
    std::array<SleepEpisodeCandidate, 128> cands {};
    for ( std::size_t i = 0u; i < cands.size(); ++i )
    {
        cands[i] = make_cand( static_cast<uint64_t>( i + 1u ), 0.5, 0u, 0.5f, 0.5f );
    }

    SleepReplayPlan sentinel {};
    sentinel.nrem_count = 7u;
    sentinel.rem_count = 3u;
    sentinel.nrem_ids[0] = 999uLL;
    sentinel.rem_ids[0] = 888uLL;

    const std::atomic<bool> abort_flag { true };
    const Status nrem_st = plan_nrem_swr_replay( cands.data(), cands.size(), abort_flag, kSleepMinReadoutMargin, sentinel );
    CHECK_EQ( t, static_cast<int>( nrem_st.code() ), static_cast<int>( Errc::Timeout ) );
    CHECK_EQ( t, sentinel.nrem_count, 7u );
    CHECK_EQ( t, sentinel.nrem_ids[0], 999uLL );

    const Status rem_st = plan_rem_non_motor( cands.data(), cands.size(), abort_flag, kSleepMinReadoutMargin, sentinel );
    CHECK_EQ( t, static_cast<int>( rem_st.code() ), static_cast<int>( Errc::Timeout ) );
    CHECK_EQ( t, sentinel.rem_count, 3u );
    CHECK_EQ( t, sentinel.rem_ids[0], 888uLL );
}

void test_nrem_rejects_motor_bg_slice_and_locked( TestRun& t )
{
    std::array<SleepEpisodeCandidate, 4> cands {};
    cands[0] = make_cand( 10uLL, 2.0, 0u, 0.5f, 0.5f );
    cands[0].neuron_idx = 207u;  // just below BG slice [208, 256)
    cands[1] = make_cand( 20uLL, 9.0, 0u, 0.5f, 0.5f );
    cands[1].neuron_idx = 208u;  // BG slice start (rejected)
    cands[2] = make_cand( 30uLL, 9.0, 0u, 0.5f, 0.5f );
    cands[2].is_motor_or_cerebellar = true;
    cands[3] = make_cand( 40uLL, 9.0, 0u, 0.5f, 0.5f );
    cands[3].structural_locked = true;

    const std::atomic<bool> abort_flag { false };
    SleepReplayPlan plan {};
    const Status st = plan_nrem_swr_replay( cands.data(), cands.size(), abort_flag, kSleepMinReadoutMargin, plan );
    CHECK( t, st.ok() );
    CHECK_EQ( t, plan.nrem_count, 1u );
    CHECK_EQ( t, plan.nrem_ids[0], 10uLL );
    CHECK_EQ( t, plan.motor_rejected, 2u );
    CHECK_EQ( t, plan.locked_rejected, 1u );

    // Empty count with nullptr is valid and zeroes output count.
    const Status empty_st = plan_nrem_swr_replay( nullptr, 0u, abort_flag, kSleepMinReadoutMargin, plan );
    CHECK( t, empty_st.ok() );
    CHECK_EQ( t, plan.nrem_count, 0u );
}

}  // namespace

void test_sleep( TestRun& t )
{
    test_nrem_priority_and_ghost_filter( t );
    test_rem_rejects_motor_bg_slice_and_locked( t );
    test_nrem_rejects_motor_bg_slice_and_locked( t );
    test_abort_flag_preserves_out_plan( t );
}
