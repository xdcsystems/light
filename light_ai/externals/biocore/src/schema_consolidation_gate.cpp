// SPDX-License-Identifier: MIT
// externals/biocore/src/schema_consolidation_gate.cpp
// Deterministic zero-heap opt-in Schema-Consistent Consolidation Gate (Tse et al., 2007).

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "biocore/schema_consolidation_gate.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        uint32_t popcount64_portable( uint64_t x ) noexcept
        {
            uint32_t cnt = 0u;
            while ( x != 0uLL )
            {
                x &= ( x - 1uLL );
                ++cnt;
            }
            return cnt;
        }
    }  // namespace

    Status validate_schema_config( const SchemaConsolidationConfig& cfg ) noexcept
    {
        if ( !std::isfinite( cfg.min_consistency_threshold ) || ( cfg.min_consistency_threshold <= 0.0 ) ||
             ( cfg.min_consistency_threshold > 1.0 ) )
        {
            return make_status( Errc::Invalid, "schema_gate: invalid min_consistency_threshold" );
        }
        if ( !std::isfinite( cfg.max_boost ) || ( cfg.max_boost < kSchemaMinAllowedBoost ) ||
             ( cfg.max_boost > kSchemaMaxAllowedBoost ) )
        {
            return make_status( Errc::Invalid, "schema_gate: max_boost out of [1.0, 2.0]" );
        }
        return {};
    }

    Status compute_sdr256_similarity( const std::array<uint64_t, kSchemaSdrWords>& episode_sdr,
                                      const std::array<uint64_t, kSchemaSdrWords>& schema_sdr,
                                      double& out_jaccard,
                                      double& out_cosine ) noexcept
    {
        uint32_t pop_ep = 0u;
        uint32_t pop_sc = 0u;
        uint32_t pop_inter = 0u;
        uint32_t pop_union = 0u;

        for ( uint32_t w = 0u; w < kSchemaSdrWords; ++w )
        {
            pop_ep += popcount64_portable( episode_sdr[w] );
            pop_sc += popcount64_portable( schema_sdr[w] );
            pop_inter += popcount64_portable( episode_sdr[w] & schema_sdr[w] );
            pop_union += popcount64_portable( episode_sdr[w] | schema_sdr[w] );
        }

        if ( ( pop_ep == 0u ) || ( pop_sc == 0u ) || ( pop_union == 0u ) )
        {
            return make_status( Errc::Invalid, "schema_gate: empty SDR-256 input" );
        }

        const double jac = static_cast<double>( pop_inter ) / static_cast<double>( pop_union );
        const double denom = std::sqrt( static_cast<double>( pop_ep ) * static_cast<double>( pop_sc ) );
        const double cos_sim = ( denom > 0.0 ) ? ( static_cast<double>( pop_inter ) / denom ) : 0.0;

        out_jaccard = std::clamp( jac, 0.0, 1.0 );
        out_cosine = std::clamp( cos_sim, 0.0, 1.0 );
        return {};
    }

    Status evaluate_schema_consolidation( const SchemaConsolidationConfig& cfg,
                                          const SchemaEpisodeContext& ctx,
                                          SchemaConsolidationDecision& out_decision ) noexcept
    {
        const Status cfg_st = validate_schema_config( cfg );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( !std::isfinite( ctx.base_consolidation_rate ) || ( ctx.base_consolidation_rate <= 0.0 ) )
        {
            return make_status( Errc::Invalid, "schema_gate: invalid base_consolidation_rate" );
        }

        double jac = 0.0;
        double cos_sim = 0.0;
        const Status sim_st = compute_sdr256_similarity( ctx.episode_sdr, ctx.schema_sdr, jac, cos_sim );
        if ( !sim_st.ok() )
        {
            return sim_st;
        }

        SchemaConsolidationDecision dec {};
        dec.jaccard = jac;
        dec.cosine = cos_sim;
        dec.consistency = 0.5 * ( jac + cos_sim );
        dec.boost_factor = 1.0;
        dec.effective_rate = ctx.base_consolidation_rate;

        if ( !cfg.enabled )
        {
            out_decision = dec;
            return {};
        }

        const bool safety_ok = ( !ctx.seizure_detected ) && ( ctx.in_sleep_phase || ( ctx.da_stdp_gate_active == 0u ) );
        if ( !safety_ok )
        {
            dec.blocked_by_safety = true;
            out_decision = dec;
            return {};
        }

        if ( dec.consistency >= cfg.min_consistency_threshold )
        {
            const double span = 1.0 - cfg.min_consistency_threshold;
            const double frac = ( span > 0.0 ) ? std::clamp( ( dec.consistency - cfg.min_consistency_threshold ) / span, 0.0, 1.0 ) : 1.0;
            const double raw_boost = 1.0 + ( frac * ( cfg.max_boost - 1.0 ) );
            dec.boost_factor = std::clamp( raw_boost, kSchemaMinAllowedBoost, std::min( cfg.max_boost, kSchemaMaxAllowedBoost ) );
            dec.effective_rate = ctx.base_consolidation_rate * dec.boost_factor;
            dec.boost_applied = ( dec.boost_factor > 1.0 );
        }

        out_decision = dec;
        return {};
    }
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
