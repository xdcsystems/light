// SPDX-License-Identifier: MIT
// tools/bench_stats.hpp
// Shared latency percentile helpers reused across biocore_mali_bench and adex_tier1_bench.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace bench
{
    struct LatencyPercentiles
    {
        double p50 = 0.0;
        double p95 = 0.0;
        double p99 = 0.0;
        double max = 0.0;
    };

    template <typename Sorted>
    inline double nearest_rank( const Sorted& sorted, const double p ) noexcept
    {
        if ( sorted.empty() )
        {
            return 0.0;
        }
        const auto rank = static_cast<std::size_t>( std::ceil( p * static_cast<double>( sorted.size() ) ) );
        return sorted[std::min( sorted.size(), std::max<std::size_t>( rank, 1u ) ) - 1u];
    }

    inline LatencyPercentiles compute_latency_percentiles( std::vector<double> samples )
    {
        LatencyPercentiles st {};
        if ( samples.empty() )
        {
            return st;
        }
        std::sort( samples.begin(), samples.end() );
        st.p50 = nearest_rank( samples, 0.50 );
        st.p95 = nearest_rank( samples, 0.95 );
        st.p99 = nearest_rank( samples, 0.99 );
        st.max = samples.back();
        return st;
    }
}  // namespace bench
