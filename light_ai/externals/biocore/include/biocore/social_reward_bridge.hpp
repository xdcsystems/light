// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "biocore/flavour.hpp"
#include "core/ipc_contracts.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // G5 canonical DA-STDP clamp amplitude (exact IEEE-754 binary power of two, 2^-2).
        inline constexpr double kSocialRewardDaClampAbs = 0.25;
        inline constexpr double kSocialRewardQ16Scale = 1.0 / 65536.0;
        inline constexpr uint32_t kMaxVoiceRingDrainPerCall = 64u;

        enum class SocialRewardReject : uint8_t
        {
            kNone = 0u,
            kUnknownType = 1u,
            kBadLen = 2u,
            kNullBuf = 3u,
            kInt32Min = 4u,
            kEngineFaulted = 5u,
            kEngineUninit = 6u,
            kGuardHeldOrArming = 7u,
            kTeacherBackground = 8u,
        };

        struct SocialRewardDecodeResult
        {
            bool ok { false };
            bool clamped { false };
            float da_delta { 0.0f };
            uint64_t ts_mono_ns { 0uLL };
            uint64_t episode_id { 0uLL };
            uint32_t knowledge_id { 0u };
            int32_t raw_q16 { 0 };
            SocialRewardReject reject_reason { SocialRewardReject::kNone };
        };

        struct SocialRewardDrainStats
        {
            uint32_t popped { 0u };
            uint32_t accepted { 0u };
            uint32_t clamped { 0u };
            uint32_t rejected { 0u };
        };

        // Pure, zero-alloc, fail-closed validator/decoder for ipc::EventSocialReward.
        // Rejects INT32_MIN, wrong msg_type, wrong msg_len, or null buf; clamps Q16.16 to [-0.25, +0.25].
        inline SocialRewardDecodeResult decode_social_reward_payload( const ipc::EventSocialReward& ev ) noexcept
        {
            SocialRewardDecodeResult res {};
            res.ts_mono_ns = ev.ts_mono_ns;
            res.episode_id = ev.episode_id;
            res.knowledge_id = ev.knowledge_id;
            res.raw_q16 = ev.da_social_q16;
            if ( ev.da_social_q16 == std::numeric_limits<int32_t>::min() )
            {
                res.reject_reason = SocialRewardReject::kInt32Min;
                return res;
            }
            const double raw_fp64 = static_cast<double>( ev.da_social_q16 ) * kSocialRewardQ16Scale;
            const double clamped_fp64 = std::clamp( raw_fp64, -kSocialRewardDaClampAbs, kSocialRewardDaClampAbs );
            res.clamped = ( clamped_fp64 != raw_fp64 );
            res.da_delta = static_cast<float>( clamped_fp64 );
            res.ok = true;
            return res;
        }

        inline SocialRewardDecodeResult decode_event_social_reward( const uint16_t msg_type, const uint16_t msg_len,
                                                                    const uint8_t* const buf ) noexcept
        {
            SocialRewardDecodeResult res {};
            if ( buf == nullptr )
            {
                res.reject_reason = SocialRewardReject::kNullBuf;
                return res;
            }
            if ( msg_type != static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ) )
            {
                res.reject_reason = SocialRewardReject::kUnknownType;
                return res;
            }
            if ( msg_len != static_cast<uint16_t>( sizeof( ipc::EventSocialReward ) ) )
            {
                res.reject_reason = SocialRewardReject::kBadLen;
                return res;
            }
            ipc::EventSocialReward ev {};
            std::memcpy( &ev, buf, sizeof( ev ) );
            return decode_social_reward_payload( ev );
        }
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
