// SPDX-License-Identifier: MIT
// Ion homeostasis soak: 2 h of biological time (144,000,000 ticks @ dt = 0.05 ms). Without restoring fluxes the resting K+
// current empties the intracellular pool in under an hour, while ion_drift_max still looks perfect: so the levels of
// Na+ / K+ / Ca2+ / Cl- are checked after every step, besides the drift.
// The fluxes are local to a compartment, so 2 neurons (soma + dendrite each, mutually connected) cover them all; about
// 2-3 min on one A76 core.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hines_cn_sg.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    constexpr uint32_t kFusedK = 20u;                     // 1 ms per step_fused() call
    constexpr uint32_t kTotalMs = 2u * 3600u * 1000u;     // 2 h
    constexpr uint32_t kQuietFromMs = 110u * 60u * 1000u;  // the last 10 min without input
    // The trend check compares two windows of 50 min under the same periodic load, past the start-up transient.
    constexpr uint32_t kEarlyFromMs = 10u * 60u * 1000u;
    constexpr uint32_t kLateFromMs = 60u * 60u * 1000u;
    constexpr double kTrendTolerance = 1.0e-4;  // of the resting level
    // Of the resting level. The small extracellular K+ pool moves most: about 2.5 % at this load, 20 spikes/s per neuron
    // (and 7.6 % at a continuous 84 spikes/s), the others stay within 1 %.
    constexpr double kLevelTolerance = 0.05;
    constexpr double kRestTolerance = 0.005;  // after 10 min without input

    // The worst relative distance of any pool of any ion from its resting level.
    double worst_level_error( const biocore::CpuNeonFp64Backend& cpu )
    {
        double worst = 0.0;
        for ( uint32_t ion = 0u; ion < biocore::kIonCount; ++ion )
        {
            const biocore::IonLevels l = cpu.ion_levels( ion );
            const double rest_in = biocore::kRestIntraMol[ion];
            const double rest_ex = biocore::kRestExtraMol[ion];
            worst = std::max( { worst,
                                std::fabs( l.intra_min - rest_in ) / rest_in,
                                std::fabs( l.intra_max - rest_in ) / rest_in,
                                std::fabs( l.extra_min - rest_ex ) / rest_ex,
                                std::fabs( l.extra_max - rest_ex ) / rest_ex } );
        }
        return worst;
    }

    // The worst level error of the whole run and of the two trend windows.
    struct LevelTrack
    {
        void add( const uint32_t ms, const double level )
        {
            worst = std::max( worst, level );
            if ( ms >= kEarlyFromMs && ms < kLateFromMs )
            {
                early = std::max( early, level );
            }
            if ( ms >= kLateFromMs )
            {
                late = std::max( late, level );
            }
        }

        double worst = 0.0;
        double early = 0.0;
        double late = 0.0;
    };
}  // namespace

void test_biocore_ion_soak_2h( TestRun& t )
{
    biocore::CpuNeonFp64Backend cpu{};
    CHECK( t, cpu.init( { 2u, 4u, 2u, kFusedK, nullptr } ).ok() );

    const uint16_t idx[2] = { 0u, 1u };
    const float cur_first[2] = { 20.0f, 0.0f };
    const float cur_second[2] = { 0.0f, 20.0f };
    const biocore::SensorySpikeBatch first{ idx, 2u, cur_first, 2u };
    const biocore::SensorySpikeBatch second{ idx, 2u, cur_second, 2u };
    const biocore::SensorySpikeBatch quiet{};

    uint32_t failed_steps = 0u;
    uint64_t active_spikes = 0uLL;
    uint64_t quiet_spikes = 0uLL;
    double worst_drift = 0.0;
    LevelTrack levels{};
    for ( uint32_t ms = 0u; ms < kTotalMs && failed_steps == 0u; ++ms )
    {
        // Two 20 ms bursts per 100 ms, neuron 1 right after neuron 0; the dopamine sign alternates every second.
        const bool driven = ms < kQuietFromMs;
        const uint32_t phase = ms % 100u;
        const biocore::SensorySpikeBatch& late = ( driven && phase >= 20u && phase < 40u ) ? second : quiet;
        const biocore::SensorySpikeBatch& batch = ( driven && phase < 20u ) ? first : late;
        const float da = ( ( ms / 1000u ) % 2u == 0u ) ? 0.5f : -0.5f;
        const uint8_t slow_pass = static_cast<uint8_t>( ( phase % 50u ) == 49u ? 1 : 0 );
        const biocore::FastStepConfig cfg{ 0.05, kFusedK, da, 1u, slow_pass, { 0u, 0u } };
        biocore::FastStepMetrics m{};
        const Status st = cpu.step_fused( cfg, batch, -1, -1, m );
        failed_steps += ( st.ok() && m.nan_inf_detected == 0u ) ? 0u : 1u;
        ( driven ? active_spikes : quiet_spikes ) += m.spike_count;
        worst_drift = std::max( worst_drift, m.ion_drift_max );
        levels.add( ms, worst_level_error( cpu ) );
    }

    CHECK_EQ( t, failed_steps, 0u );
    CHECK_EQ( t, cpu.tick_count(), static_cast<uint64_t>( kTotalMs ) * kFusedK );
    CHECK( t, active_spikes >= 2uLL * ( kQuietFromMs / 100u ) );  // at least one spike per burst
    CHECK( t, quiet_spikes <= 2uLL );
    CHECK( t, worst_drift <= biocore::kIonConservationMaxRelErr );
    CHECK( t, levels.worst <= kLevelTolerance );
    CHECK_NEAR( t, levels.late, levels.early, kTrendTolerance );  // no slow run-down
    CHECK( t, worst_level_error( cpu ) <= kRestTolerance );
    CHECK( t, cpu.synapse_weight( 0u ) > 0.05 && cpu.synapse_weight( 0u ) < 3.9 );  // not stuck at a weight clamp
    CHECK( t, cpu.synapse_weight( 1u ) > 0.05 && cpu.synapse_weight( 1u ) < 3.9 );
}
