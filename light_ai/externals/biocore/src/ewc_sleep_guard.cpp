// SPDX-License-Identifier: MIT
// externals/biocore/src/ewc_sleep_guard.cpp
// Deterministic zero-heap opt-in EWC synaptic protection guard during SLEEP_CONSOLIDATION.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "biocore/ewc_sleep_guard.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        constexpr double kU8MaxScale = 255.0;

        Status validate_finite_float_slice( const float* const data,
                                            const uint32_t count,
                                            const bool require_non_negative ) noexcept
        {
            if ( data == nullptr )
            {
                return make_status( Errc::Invalid, "ewc_sleep_guard: null float slice" );
            }
            for ( uint32_t i = 0u; i < count; ++i )
            {
                if ( !std::isfinite( data[i] ) )
                {
                    return make_status( Errc::Invalid, "ewc_sleep_guard: non-finite float value" );
                }
                if ( require_non_negative && ( data[i] < 0.0f ) )
                {
                    return make_status( Errc::Invalid, "ewc_sleep_guard: negative grad_sq value" );
                }
            }
            return {};
        }

        uint8_t quantize_importance_u8( const double prev_u8,
                                        const double grad_sq,
                                        const double decay,
                                        bool& out_sat ) noexcept
        {
            const double scaled_grad = std::min( grad_sq * kU8MaxScale, kU8MaxScale );
            const double blended = ( prev_u8 * decay ) + ( scaled_grad * ( 1.0 - decay ) );
            const double clamped = std::clamp( blended, 0.0, kU8MaxScale );
            out_sat = ( clamped >= kU8MaxScale );
            return static_cast<uint8_t>( std::llround( clamped ) );
        }
    }  // namespace

    Status validate_ewc_sleep_config( const EwcSleepGuardConfig& cfg, const uint32_t synapse_count ) noexcept
    {
        if ( ( cfg.max_protected_synapses == 0u ) || ( cfg.max_protected_synapses > kEwcMaxBudgetBytes ) )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: max_protected_synapses exceeds 2 MiB budget" );
        }
        if ( ( synapse_count == 0u ) || ( synapse_count > cfg.max_protected_synapses ) ||
             ( synapse_count > kEwcMaxBudgetBytes ) )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: synapse_count violates protected budget" );
        }
        if ( !std::isfinite( cfg.lambda_strength ) || ( cfg.lambda_strength < 0.0 ) ||
             ( cfg.lambda_strength > kEwcMaxLambdaStrength ) )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: invalid lambda_strength" );
        }
        if ( !std::isfinite( cfg.importance_decay ) || ( cfg.importance_decay < 0.0 ) ||
             ( cfg.importance_decay >= 1.0 ) )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: invalid importance_decay" );
        }
        if ( !std::isfinite( cfg.max_damping_ratio ) || ( cfg.max_damping_ratio < 0.0 ) ||
             ( cfg.max_damping_ratio > kEwcMaxAllowedDamping ) )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: invalid max_damping_ratio" );
        }
        return {};
    }

    Status update_ewc_importance_sample( const EwcSleepGuardConfig& cfg,
                                         uint8_t* const importance,
                                         const uint32_t count,
                                         const float* const grad_sq,
                                         uint32_t& out_saturated ) noexcept
    {
        const Status cfg_st = validate_ewc_sleep_config( cfg, count );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( importance == nullptr )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: null importance buffer" );
        }
        const Status grad_st = validate_finite_float_slice( grad_sq, count, true );
        if ( !grad_st.ok() )
        {
            return grad_st;
        }
        if ( !cfg.enabled )
        {
            out_saturated = 0u;
            return {};
        }

        uint32_t sat_count = 0u;
        for ( uint32_t i = 0u; i < count; ++i )
        {
            bool sat = false;
            importance[i] = quantize_importance_u8(
                static_cast<double>( importance[i] ), static_cast<double>( grad_sq[i] ), cfg.importance_decay, sat );
            if ( sat )
            {
                ++sat_count;
            }
        }
        out_saturated = sat_count;
        return {};
    }

    Status damp_sleep_delta_w( const EwcSleepGuardConfig& cfg,
                               const bool in_sleep_consolidation,
                               const uint8_t* const importance,
                               const uint32_t count,
                               const float* const raw_delta_w,
                               float* const out_damped_delta_w,
                               EwcDampStats& out_stats ) noexcept
    {
        const Status cfg_st = validate_ewc_sleep_config( cfg, count );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( ( importance == nullptr ) || ( out_damped_delta_w == nullptr ) )
        {
            return make_status( Errc::Invalid, "ewc_sleep_guard: null importance or output buffer" );
        }
        const Status dw_st = validate_finite_float_slice( raw_delta_w, count, false );
        if ( !dw_st.ok() )
        {
            return dw_st;
        }

        EwcDampStats stats {};
        stats.processed_count = count;
        stats.budget_bytes = count;
        const bool active = cfg.enabled && in_sleep_consolidation;
        stats.guard_active = active;

        if ( !active )
        {
            for ( uint32_t i = 0u; i < count; ++i )
            {
                out_damped_delta_w[i] = raw_delta_w[i];
            }
            out_stats = stats;
            return {};
        }

        for ( uint32_t i = 0u; i < count; ++i )
        {
            const double imp_norm = static_cast<double>( importance[i] ) / kU8MaxScale;
            const double penalty = cfg.lambda_strength * imp_norm;
            const double raw_damp = ( penalty > 0.0 ) ? ( penalty / ( 1.0 + penalty ) ) : 0.0;
            const double damp = std::clamp( raw_damp, 0.0, cfg.max_damping_ratio );
            out_damped_delta_w[i] = static_cast<float>( static_cast<double>( raw_delta_w[i] ) * ( 1.0 - damp ) );
            if ( damp > 0.0 )
            {
                ++stats.damped_count;
                if ( damp > stats.max_damping_applied )
                {
                    stats.max_damping_applied = damp;
                }
            }
        }
        out_stats = stats;
        return {};
    }
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
