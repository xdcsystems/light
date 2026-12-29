// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/ec_split_and_frozen_gate.hpp
// Isolated deterministic verification contracts for:
// 1. Col 8 EC_MEM split-stream routing (V2_IT/ATL_SEM -> LEC "what" vs PAR_ATT -> MEC "where")
//    in Profile A1 macro-connectome (fail-closed on cross-stream leakage, 0 NaN/Inf, 0 heap).
// 2. Frozen-Core Feedback Gate: fail-closed predicate verifying da_stdp_gate == 0 whenever
//    feedback (FastPredictorFeedback Wave 8 Phase 2 or self-speech babble P2) is enabled
//    during frozen-core calibration before explicit unlock.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "biocore/area_registry.hpp"
#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    inline constexpr std::size_t kProfileA1EcSplitRouteCount = 3u;

    enum class EcStreamKind : uint8_t
    {
        kNone = 0u,
        kLecWhat = 1u,   // Lateral Entorhinal Cortex ("what": V2_IT, ATL_SEM)
        kMecWhere = 2u,  // Medial Entorhinal Cortex ("where": PAR_ATT)
    };

    struct EcRouteEdge
    {
        CorticalAreaId src_area = CorticalAreaId::V1Ret;
        CorticalAreaId dst_area = CorticalAreaId::EcMem;
        EcStreamKind target_stream = EcStreamKind::kNone;
        float weight = 0.0f;
    };

    struct EcSplitStreamReport
    {
        uint32_t lec_what_edges = 0u;
        uint32_t mec_where_edges = 0u;
        uint32_t leakage_edges = 0u;
        uint32_t invalid_edges = 0u;
        bool profile_a1_ok = false;
        bool passed = false;
    };

    enum class FeedbackSourceKind : uint8_t
    {
        kNone = 0u,
        kFastPredictorWave8 = 1u,
        kSelfSpeechBabbleP2 = 2u,
    };

    struct FrozenCoreFeedbackGateInput
    {
        bool feedback_enabled = false;
        FeedbackSourceKind source = FeedbackSourceKind::kNone;
        bool frozen_core_unlocked = false;
        uint32_t da_stdp_gate = 0u;
    };

    // Returns the authorized Col 8 EC_MEM sub-stream for a cortical source area.
    // V2_IT and ATL_SEM map strictly to LEC ("what"); PAR_ATT maps strictly to MEC ("where").
    constexpr EcStreamKind expected_ec_stream_for_source( const CorticalAreaId src ) noexcept
    {
        if ( ( src == CorticalAreaId::V2It ) || ( src == CorticalAreaId::AtlSem ) )
        {
            return EcStreamKind::kLecWhat;
        }
        if ( src == CorticalAreaId::ParAtt )
        {
            return EcStreamKind::kMecWhere;
        }
        return EcStreamKind::kNone;
    }

    // Returns the canonical Profile A1 split-stream routing edges into Col 8 EC_MEM.
    std::array<EcRouteEdge, kProfileA1EcSplitRouteCount> make_profile_a1_ec_split_routes() noexcept;

    // Verifies that all edges targeting Col 8 EC_MEM obey strict LEC ("what") vs MEC ("where")
    // stream separation in Profile A1 with finite positive weights, zero cross-stream leakage,
    // and both streams populated. Fail-closed: never mutates out_report on invalid pointer/empty input.
    Status verify_ec_mem_split_stream( const EcRouteEdge* edges,
                                       std::size_t edge_count,
                                       EcSplitStreamReport& out_report ) noexcept;

    // Fail-closed Frozen-Core Feedback Gate: returns Errc::Invalid if feedback is enabled with an
    // unknown source or if da_stdp_gate != 0 before frozen_core_unlocked == true.
    Status check_frozen_core_feedback_gate( const FrozenCoreFeedbackGateInput& in ) noexcept;

    // Enforces da_stdp_gate == 0 while feedback is enabled and frozen core is locked.
    constexpr uint32_t enforce_frozen_core_da_stdp_gate( const bool feedback_enabled,
                                                         const bool frozen_core_unlocked,
                                                         const uint32_t requested_da_stdp_gate ) noexcept
    {
        if ( feedback_enabled && !frozen_core_unlocked )
        {
            return 0u;
        }
        return requested_da_stdp_gate;
    }
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
