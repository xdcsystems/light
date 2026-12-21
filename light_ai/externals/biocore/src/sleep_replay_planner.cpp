// SPDX-License-Identifier: MIT
// externals/biocore/src/sleep_replay_planner.cpp
// Deterministic zero-alloc NREM SWR and non-motor REM replay planners for PR-W4-02.

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "biocore/sleep_replay_planner.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        namespace
        {
            static_assert( kSleepAbortPollStride > 0u && ( kSleepAbortPollStride & ( kSleepAbortPollStride - 1u ) ) == 0u,
                           "kSleepAbortPollStride must be a positive power of two" );

            bool check_sleep_abort( const std::atomic<bool>& abort_flag, const std::size_t iter ) noexcept
            {
                if ( ( iter & ( kSleepAbortPollStride - 1u ) ) != 0u )
                {
                    return false;
                }
                return abort_flag.load( std::memory_order_acquire );
            }

            bool is_ghost_candidate( const SleepEpisodeCandidate& cand, const float min_margin ) noexcept
            {
                if ( cand.is_self_voice || cand.quarantined )
                {
                    return true;
                }
                if ( !std::isfinite( cand.readout_margin ) || cand.readout_margin < min_margin )
                {
                    return true;
                }
                return cand.episode_id == 0uLL;
            }

            bool is_nrem_score_valid( const SleepEpisodeCandidate& cand ) noexcept
            {
                return std::isfinite( cand.abs_rpe ) && cand.abs_rpe >= 0.0;
            }

            double compute_nrem_priority( const SleepEpisodeCandidate& cand ) noexcept
            {
                const double boost = 1.0 + std::log2( 1.0 + static_cast<double>( cand.recall_count ) );
                return cand.abs_rpe * boost;
            }

            double compute_rem_priority( const SleepEpisodeCandidate& cand ) noexcept
            {
                const double mag = std::fabs( static_cast<double>( cand.emotion_valence ) );
                const double boost = 1.0 + std::log2( 1.0 + static_cast<double>( cand.recall_count ) );
                return mag * boost;
            }

            bool better_priority( const double score_a,
                                  const uint64_t id_a,
                                  const double score_b,
                                  const uint64_t id_b ) noexcept
            {
                if ( score_a > score_b )
                {
                    return true;
                }
                if ( score_a < score_b )
                {
                    return false;
                }
                return id_a < id_b;
            }

            template <std::size_t kCap>
            void insert_top_k( const uint64_t id,
                               const double score,
                               std::array<uint64_t, kCap>& ids,
                               std::array<double, kCap>& scores,
                               uint32_t& count ) noexcept
            {
                std::size_t pos = static_cast<std::size_t>( count );
                if ( pos == kCap && !better_priority( score, id, scores[kCap - 1u], ids[kCap - 1u] ) )
                {
                    return;
                }
                if ( pos < kCap )
                {
                    ++count;
                }
                if ( pos == kCap )
                {
                    pos = kCap - 1u;
                }
                while ( pos > 0u && better_priority( score, id, scores[pos - 1u], ids[pos - 1u] ) )
                {
                    ids[pos] = ids[pos - 1u];
                    scores[pos] = scores[pos - 1u];
                    --pos;
                }
                ids[pos] = id;
                scores[pos] = score;
            }

        }  // namespace

        bool is_in_motor_or_bg_slice( const uint16_t neuron_idx ) noexcept
        {
            return neuron_idx >= kBgMotorSliceBegin && neuron_idx < kBgMotorSliceEnd;
        }

        Status plan_nrem_swr_replay( const SleepEpisodeCandidate* const candidates,
                                               const std::size_t count,
                                               const std::atomic<bool>& abort_flag,
                                               const float min_readout_margin,
                                               SleepReplayPlan& out_plan ) noexcept
        {
            if ( ( count > 0u && candidates == nullptr ) || !std::isfinite( min_readout_margin ) )
            {
                return make_status( Errc::Invalid, "sleep_nrem_invalid_args" );
            }
            std::array<uint64_t, kSleepMaxReplayItems> ids {};
            std::array<double, kSleepMaxReplayItems> scores {};
            uint32_t out_count = 0u;
            uint32_t ghost_rej = 0u;
            uint32_t motor_rej = 0u;
            uint32_t locked_rej = 0u;
            for ( std::size_t i = 0u; i < count; ++i )
            {
                if ( check_sleep_abort( abort_flag, i ) )
                {
                    return make_status( Errc::Timeout, "sleep_nrem_aborted" );
                }
                const SleepEpisodeCandidate& cand = candidates[i];
                if ( is_ghost_candidate( cand, min_readout_margin ) || !is_nrem_score_valid( cand ) )
                {
                    ++ghost_rej;
                    continue;
                }
                if ( cand.is_motor_or_cerebellar || is_in_motor_or_bg_slice( cand.neuron_idx ) )
                {
                    ++motor_rej;
                    continue;
                }
                if ( cand.structural_locked )
                {
                    ++locked_rej;
                    continue;
                }
                const double prio = compute_nrem_priority( cand );
                if ( !std::isfinite( prio ) )
                {
                    ++ghost_rej;
                    continue;
                }
                insert_top_k( cand.episode_id, prio, ids, scores, out_count );
            }
            out_plan.nrem_count = out_count;
            out_plan.ghost_rejected = ghost_rej;
            out_plan.motor_rejected = motor_rej;
            out_plan.locked_rejected = locked_rej;
            out_plan.nrem_ids = ids;
            return Status {};
        }

        Status plan_rem_non_motor( const SleepEpisodeCandidate* const candidates,
                                             const std::size_t count,
                                             const std::atomic<bool>& abort_flag,
                                             const float min_readout_margin,
                                             SleepReplayPlan& out_plan ) noexcept
        {
            if ( ( count > 0u && candidates == nullptr ) || !std::isfinite( min_readout_margin ) )
            {
                return make_status( Errc::Invalid, "sleep_rem_invalid_args" );
            }
            std::array<uint64_t, kSleepMaxRemItems> ids {};
            std::array<double, kSleepMaxRemItems> scores {};
            uint32_t out_count = 0u;
            uint32_t ghost_rej = 0u;
            uint32_t motor_rej = 0u;
            uint32_t locked_rej = 0u;
            for ( std::size_t i = 0u; i < count; ++i )
            {
                if ( check_sleep_abort( abort_flag, i ) )
                {
                    return make_status( Errc::Timeout, "sleep_rem_aborted" );
                }
                const SleepEpisodeCandidate& cand = candidates[i];
                if ( is_ghost_candidate( cand, min_readout_margin ) || !std::isfinite( cand.emotion_valence ) )
                {
                    ++ghost_rej;
                    continue;
                }
                if ( cand.is_motor_or_cerebellar || is_in_motor_or_bg_slice( cand.neuron_idx ) )
                {
                    ++motor_rej;
                    continue;
                }
                if ( cand.structural_locked )
                {
                    ++locked_rej;
                    continue;
                }
                const double prio = compute_rem_priority( cand );
                if ( !std::isfinite( prio ) )
                {
                    ++ghost_rej;
                    continue;
                }
                insert_top_k( cand.episode_id, prio, ids, scores, out_count );
            }
            out_plan.rem_count = out_count;
            out_plan.ghost_rejected = ghost_rej;
            out_plan.motor_rejected = motor_rej;
            out_plan.locked_rejected = locked_rej;
            out_plan.rem_ids = ids;
            return Status {};
        }

    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
