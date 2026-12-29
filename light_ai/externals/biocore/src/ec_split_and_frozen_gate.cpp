// SPDX-License-Identifier: MIT
// externals/biocore/src/ec_split_and_frozen_gate.cpp
// Deterministic zero-heap implementation of Col 8 EC_MEM split-stream verification
// and Frozen-Core Feedback Gate.

#include <cmath>

#include "biocore/ec_split_and_frozen_gate.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        bool is_valid_area_id( const CorticalAreaId area ) noexcept
        {
            return static_cast<uint8_t>( area ) < kAreaRegistryCount;
        }

        bool is_valid_feedback_source( const FeedbackSourceKind src ) noexcept
        {
            return ( src == FeedbackSourceKind::kFastPredictorWave8 ) ||
                   ( src == FeedbackSourceKind::kSelfSpeechBabbleP2 );
        }

        bool verify_profile_a1_ec_areas() noexcept
        {
            const auto specs = make_profile_a1_specs();
            const std::size_t v2_idx = static_cast<std::size_t>( CorticalAreaId::V2It );
            const std::size_t par_idx = static_cast<std::size_t>( CorticalAreaId::ParAtt );
            const std::size_t atl_idx = static_cast<std::size_t>( CorticalAreaId::AtlSem );
            const std::size_t ec_idx = static_cast<std::size_t>( CorticalAreaId::EcMem );
            if ( ( specs[v2_idx].col_id != static_cast<uint8_t>( CorticalAreaId::V2It ) ) ||
                 ( specs[par_idx].col_id != static_cast<uint8_t>( CorticalAreaId::ParAtt ) ) ||
                 ( specs[atl_idx].col_id != static_cast<uint8_t>( CorticalAreaId::AtlSem ) ) ||
                 ( specs[ec_idx].col_id != static_cast<uint8_t>( CorticalAreaId::EcMem ) ) )
            {
                return false;
            }
            return ( specs[v2_idx].n_neurons > 0u ) && ( specs[par_idx].n_neurons > 0u ) &&
                   ( specs[atl_idx].n_neurons > 0u ) && ( specs[ec_idx].n_neurons > 0u );
        }

        bool is_valid_ec_edge( const EcRouteEdge& edge ) noexcept
        {
            const bool areas_valid = is_valid_area_id( edge.src_area ) && is_valid_area_id( edge.dst_area );
            const bool weight_valid = std::isfinite( edge.weight ) && ( edge.weight > 0.0f );
            return areas_valid && weight_valid;
        }

        void accumulate_ec_route_edge( const EcRouteEdge& edge, EcSplitStreamReport& rep ) noexcept
        {
            if ( !is_valid_ec_edge( edge ) )
            {
                ++rep.invalid_edges;
                return;
            }
            if ( edge.dst_area != CorticalAreaId::EcMem )
            {
                return;
            }
            const EcStreamKind expected = expected_ec_stream_for_source( edge.src_area );
            if ( ( expected == EcStreamKind::kNone ) || ( edge.target_stream != expected ) )
            {
                ++rep.leakage_edges;
                return;
            }
            if ( expected == EcStreamKind::kLecWhat )
            {
                ++rep.lec_what_edges;
            }
            if ( expected == EcStreamKind::kMecWhere )
            {
                ++rep.mec_where_edges;
            }
        }
    }  // namespace

    std::array<EcRouteEdge, kProfileA1EcSplitRouteCount> make_profile_a1_ec_split_routes() noexcept
    {
        return std::array<EcRouteEdge, kProfileA1EcSplitRouteCount> {
            EcRouteEdge { CorticalAreaId::V2It, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 1.0f },
            EcRouteEdge { CorticalAreaId::AtlSem, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 1.0f },
            EcRouteEdge { CorticalAreaId::ParAtt, CorticalAreaId::EcMem, EcStreamKind::kMecWhere, 1.0f },
        };
    }

    Status verify_ec_mem_split_stream( const EcRouteEdge* const edges,
                                       const std::size_t edge_count,
                                       EcSplitStreamReport& out_report ) noexcept
    {
        if ( ( edges == nullptr ) || ( edge_count == 0u ) )
        {
            return make_status( Errc::Invalid, "ec_split: empty or null route edge table" );
        }

        EcSplitStreamReport rep {};
        rep.profile_a1_ok = verify_profile_a1_ec_areas();
        if ( !rep.profile_a1_ok )
        {
            out_report = rep;
            return make_status( Errc::Invalid, "ec_split: Profile A1 EC/source area registry invalid" );
        }

        for ( std::size_t i = 0u; i < edge_count; ++i )
        {
            accumulate_ec_route_edge( edges[i], rep );
        }

        rep.passed = rep.profile_a1_ok && ( rep.invalid_edges == 0u ) && ( rep.leakage_edges == 0u ) &&
                     ( rep.lec_what_edges > 0u ) && ( rep.mec_where_edges > 0u );
        out_report = rep;
        if ( !rep.passed )
        {
            return make_status( Errc::Invalid, "ec_split: Col 8 EC_MEM split-stream contract violated" );
        }
        return {};
    }

    Status check_frozen_core_feedback_gate( const FrozenCoreFeedbackGateInput& in ) noexcept
    {
        if ( !in.feedback_enabled )
        {
            return {};
        }
        if ( !is_valid_feedback_source( in.source ) )
        {
            return make_status( Errc::Invalid, "frozen_core_gate: feedback enabled with unknown source" );
        }
        if ( !in.frozen_core_unlocked && ( in.da_stdp_gate != 0u ) )
        {
            return make_status( Errc::Invalid, "frozen_core_gate: da_stdp_gate must be 0 before frozen-core unlock" );
        }
        return {};
    }
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
