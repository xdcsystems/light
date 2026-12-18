// SPDX-License-Identifier: MIT
// Stage 1 Go/No-Go: 16N CuratorVoice 10-minute biological soak (600 s simulated time @ dt = 0.05 ms).
// Verifies 0 NaN/Inf, ion conservation <= 1e-9, bounded CuratorVoice energy/backoff, and 0 RT PRNG calls.

#include <cstdint>
#include <cstring>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "check.hpp"
#include "suites.hpp"

void test_biocore_soak_16n( TestRun& t )
{
    biocore::CpuNeonFp64Backend cpu{};
    const biocore::BioBackendInitConfig cfg{ 16u, 48u, 64u, 20u, nullptr, 0u, 0u, 0u };
    CHECK( t, cpu.init( cfg ).ok() );

    const auto rng_start = cpu.rng_state();
    const uint16_t stim_idx[4] = { 0u, 4u, 8u, 12u };
    const float stim_cur[4] = { 16.0f, 12.0f, 14.0f, 10.0f };
    const biocore::SensorySpikeBatch active_batch{ stim_idx, 4u, stim_cur, 4u };
    const biocore::SensorySpikeBatch quiet_batch{};

    // 600 s simulated biological time = 600,000 ms @ dt = 0.05 ms -> 12,000,000 ticks = 600,000 fused K=20 steps (1 ms each).
    constexpr uint32_t fused_k = 20u;
    constexpr uint32_t total_ms_blocks = 600000u;
    constexpr double dt_ms = 0.05;

    uint32_t total_spikes = 0u;
    uint32_t nan_events = 0u;
    double worst_ion_drift = 0.0;
    uint32_t proactive_count = 0u;

    for ( uint32_t ms = 0u; ms < total_ms_blocks; ++ms )
    {
        const bool stim_on = ( ms % 200u ) < 20u;
        const bool slow_stdp = ( ms % 50u ) == 0u;
        const uint8_t stdp_flag = static_cast<uint8_t>( slow_stdp ? 1u : 0u );
        const biocore::FastStepConfig step_cfg{ dt_ms, fused_k, slow_stdp ? 0.25f : 0.0f, 1u, stdp_flag, { 0u, 0u } };
        biocore::FastStepMetrics m{};
        const Status st = cpu.step_fused( step_cfg, stim_on ? active_batch : quiet_batch, -1, -1, m );
        if ( !st.ok() || m.nan_inf_detected != 0u )
        {
            ++nan_events;
            break;
        }
        total_spikes += m.spike_count;
        if ( m.ion_drift_max > worst_ion_drift )
        {
            worst_ion_drift = m.ion_drift_max;
        }

        // Evaluate CuratorVoice every 1 s of biological time
        if ( ( ms % 1000u ) == 999u )
        {
            biocore::CuratorInputs ci{};
            ci.now_ns = static_cast<uint64_t>( ms + 1u ) * 1000000uLL;
            ci.circadian_phase = ipc::CircadianPhase::Wake;
            ci.bio_phase = ipc::BioPhase::Awake;
            ci.person_present = true;
            ci.wants_proactive_speak = ( ms > 10000u );
            ci.person_absence_before_return_ns = 15uLL * biocore::kNsPerMin;
            ci.vad_silence_ns = 5uLL * biocore::kNsPerSec;
            ci.da_level = cpu.neuromodulators().da;
            ci.ne_level = cpu.neuromodulators().ne;
            ci.sht_level = cpu.neuromodulators().sht;
            const ipc::CuratorDirectivePayload dir = cpu.curator().evaluate( ci, 1.0 );
            if ( dir.proactive_allowed != 0u )
            {
                ++proactive_count;
            }
        }
    }

    CHECK_EQ( t, nan_events, 0u );
    CHECK_EQ( t, cpu.tick_count(), static_cast<uint64_t>( total_ms_blocks ) * fused_k );
    CHECK( t, total_spikes > 0u );
    CHECK( t, worst_ion_drift <= biocore::kIonConservationMaxRelErr );
    CHECK( t, proactive_count >= 1u && proactive_count <= 3u );
    CHECK_EQ( t, std::memcmp( &rng_start, &cpu.rng_state(), sizeof( rng_start ) ), 0 );
}
