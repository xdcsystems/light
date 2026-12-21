// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/sleep_replay_planner.hpp
// Non-motor NREM SWR replay planner and cognitive/emotional REM planner (zero cerebellum/motor).

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {

        inline constexpr std::size_t kSleepAbortPollStride = kAbortPollStride;
        inline constexpr uint32_t kSleepMaxReplayItems = 256u;
        inline constexpr uint32_t kSleepMaxRemItems = 64u;
        inline constexpr float kSleepMinReadoutMargin = 0.15f;

        enum class SleepReplayMode : uint8_t
        {
            kNone = 0u,
            kNremSwr = 1u,
            kRemNonMotor = 2u,
        };

        struct SleepEpisodeCandidate
        {
            uint64_t episode_id { 0uLL };
            uint32_t tier1_attr_id { 0u };
            uint16_t neuron_idx { 0u };
            double abs_rpe { 0.0 };
            uint32_t recall_count { 0u };
            float emotion_valence { 0.0f };
            float readout_margin { 0.0f };
            uint8_t context_modality { 0u };
            bool is_self_voice { false };
            bool is_motor_or_cerebellar { false };
            bool quarantined { false };
            bool structural_locked { false };
        };

        struct SleepReplayPlan
        {
            uint32_t nrem_count { 0u };
            uint32_t rem_count { 0u };
            uint32_t ghost_rejected { 0u };
            uint32_t motor_rejected { 0u };
            uint32_t locked_rejected { 0u };
            std::array<uint64_t, kSleepMaxReplayItems> nrem_ids {};
            std::array<uint64_t, kSleepMaxRemItems> rem_ids {};
        };

        // Reuses kBgMotorSliceBegin/End [208, 256) from basal_ganglia.hpp.
        bool is_in_motor_or_bg_slice( uint16_t neuron_idx ) noexcept;

        // Deterministic zero-alloc NREM SWR replay planner (Tse 2007 priority: |RPE| * (1 + log2(1 + recall_count))).
        // Polls abort_flag every kSleepAbortPollStride (64) iterations; leaves out_plan untouched on error/abort.
        Status plan_nrem_swr_replay( const SleepEpisodeCandidate* candidates,
                                               std::size_t count,
                                               const std::atomic<bool>& abort_flag,
                                               float min_readout_margin,
                                               SleepReplayPlan& out_plan ) noexcept;

        // Deterministic zero-alloc non-motor cognitive/emotional REM planner (strictly rejects motor/cerebellar,
        // structural locks, ghosts, and neurons in [208, 256)). Leaves out_plan untouched on error/abort.
        Status plan_rem_non_motor( const SleepEpisodeCandidate* candidates,
                                             std::size_t count,
                                             const std::atomic<bool>& abort_flag,
                                             float min_readout_margin,
                                             SleepReplayPlan& out_plan ) noexcept;

    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
