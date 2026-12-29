// SPDX-License-Identifier: MIT
// include/training/weight_norm.hpp
// Pure noexcept global synaptic weight norm (L2 & max-abs) with overflow/underflow-safe
// scaling and fail-closed non-finite detection (0 SDK dependencies, 0 heap allocations).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace training
{
    struct WeightNormStats
    {
        double l2_norm = 0.0;
        double max_abs = 0.0;
        uint32_t count = 0u;
        bool all_finite = true;
    };

    // Computes global L2 norm and max |w| over weights[0..count).
    // Uses two-pass max_abs scaling to avoid intermediate square overflow/underflow.
    // Fail-closed: returns false and sets out = {0.0, 0.0, 0u, false} on nullptr with
    // count > 0, count > UINT32_MAX, any NaN/Inf weight, or non-finite L2 result.
    inline bool compute_weight_norm( const double* const weights,
                                     const std::size_t count,
                                     WeightNormStats& out ) noexcept
    {
        if ( count > static_cast<std::size_t>( std::numeric_limits<uint32_t>::max() ) )
        {
            out = WeightNormStats { 0.0, 0.0, 0u, false };
            return false;
        }
        if ( count == 0u )
        {
            out = WeightNormStats { 0.0, 0.0, 0u, true };
            return true;
        }
        if ( weights == nullptr )
        {
            out = WeightNormStats { 0.0, 0.0, 0u, false };
            return false;
        }

        double max_abs = 0.0;
        for ( std::size_t i = 0u; i < count; ++i )
        {
            const double w = weights[i];
            if ( !std::isfinite( w ) )
            {
                out = WeightNormStats { 0.0, 0.0, 0u, false };
                return false;
            }
            const double abs_w = std::fabs( w );
            if ( abs_w > max_abs )
            {
                max_abs = abs_w;
            }
        }

        const uint32_t count_u32 = static_cast<uint32_t>( count );
        if ( max_abs == 0.0 )
        {
            out = WeightNormStats { 0.0, 0.0, count_u32, true };
            return true;
        }

        double sum_sq_scaled = 0.0;
        for ( std::size_t i = 0u; i < count; ++i )
        {
            const double scaled = std::fabs( weights[i] ) / max_abs;
            sum_sq_scaled += scaled * scaled;
        }
        const double l2_norm = max_abs * std::sqrt( sum_sq_scaled );
        if ( !std::isfinite( l2_norm ) )
        {
            out = WeightNormStats { 0.0, 0.0, 0u, false };
            return false;
        }

        out = WeightNormStats { l2_norm, max_abs, count_u32, true };
        return true;
    }
}  // namespace training
