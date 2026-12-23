// SPDX-License-Identifier: MIT
// tests/test_adex_tier1_soa.cpp
// Unit and mathematical parity tests for PR-W4-05 (PR-TIER1-L1-SOA-INT16):
// SoA 12 B/N hot + 4 B/E cold se u32, Q1.14 eligibility + saturation, Q24 LUT,
// Weyl phases, Gronwall gate (<= 0.1025 mV at dt=1.0 ms), E[elig] ~= r*tau,
// Wasserstein-1 <= 0.5 ms vs FP32 oracle, bit-exact determinism, and AC-05-N1.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/adex_tier1_soa.hpp"
#include "biocore/gronwall_horizon.hpp"
#include "check.hpp"

namespace
{
    namespace bc = biocore;

    void check_memory_budgets( TestRun& t )
    {
        const bc::SoaTier1MemoryBudget b15k = bc::compute_soa_tier1_budget( 15000u, 600000u );
        CHECK_EQ( t, b15k.hot_bytes, 180000uLL );
        CHECK_EQ( t, b15k.syn_total_bytes, 4800000uLL );
        CHECK_EQ( t, b15k.total_bytes, 5040004uLL );
        CHECK( t, b15k.hot_bytes <= bc::kSoaMaxHotL2Bytes );

        const bc::SoaTier1MemoryBudget b65k = bc::compute_soa_tier1_budget( 65535u, 65535u * 40u );
        CHECK_EQ( t, b65k.hot_bytes, 786420uLL );
        CHECK( t, b65k.hot_bytes <= bc::kSoaMaxHotL2Bytes );
        CHECK_EQ( t, b65k.syn_total_bytes, 20971200uLL );
    }

    void check_packing_q114_and_q24_lut( TestRun& t )
    {
        const uint32_t vw = bc::pack_soa_vw( -17920, 960 );  // -70.0 mV, +60.0 pA
        CHECK_EQ( t, bc::unpack_soa_v_q78( vw ), -17920 );
        CHECK_EQ( t, bc::unpack_soa_w_q114( vw ), 960 );

        const uint32_t ft = bc::pack_soa_ft( 4321u, 173u, 64u );
        CHECK_EQ( t, bc::unpack_soa_last_fire_tick( ft ), 4321u );
        CHECK_EQ( t, bc::unpack_soa_weyl_phi( ft ), 173u );
        CHECK_EQ( t, bc::unpack_soa_post_trace_q26( ft ), 64u );

        const uint32_t se = bc::pack_soa_se( 12800, 16384 );  // 100.0 pA, 1.0 Q1.14
        CHECK_EQ( t, bc::unpack_soa_shadow_w_q87( se ), 12800 );
        CHECK_EQ( t, bc::unpack_soa_elig_q114( se ), 16384 );

        uint32_t sat = 0u;
        CHECK_EQ( t, bc::quantize_q114_sat( 1.0f, sat ), 16384 );
        CHECK_EQ( t, sat, 0u );
        CHECK_EQ( t, bc::quantize_q114_sat( -2.0f, sat ), -32768 );
        CHECK_EQ( t, sat, 0u );
        CHECK_EQ( t, bc::quantize_q114_sat( 2.5f, sat ), 32767 );
        CHECK( t, ( sat & bc::kSoaSatElig ) != 0u );

        sat = 0u;
        CHECK_EQ( t, bc::add_q114_sat( 30000, 5000, sat ), 32767 );
        CHECK( t, ( sat & bc::kSoaSatElig ) != 0u );

        bc::SoaQ24DecayLut lut05{};
        CHECK( t, bc::resolve_soa_q24_lut( 0.5f, lut05 ).ok() );
        const double err_exc = std::fabs( static_cast<double>( lut05.decay_exc_q24 ) / 16777216.0 - std::exp( -0.5 / 5.0 ) );
        const double err_elig = std::fabs( static_cast<double>( lut05.decay_elig_q24 ) / 16777216.0 - std::exp( -0.5 / 200.0 ) );
        CHECK( t, err_exc < 5e-8 );
        CHECK( t, err_elig < 5e-8 );

        bc::SoaQ24DecayLut bad_lut{};
        CHECK( t, !bc::resolve_soa_q24_lut( 2.0f, bad_lut ).ok() );

        // 64-bit intermediate overflow check on large Q23.8 currents.
        const int32_t large_i = 50000000;
        const int32_t dec_i = bc::apply_q24_decay( large_i, lut05.decay_exc_q24 );
        CHECK( t, dec_i > 45000000 && dec_i < large_i );

        // Negative Q24 decay must converge symmetrically to 0 (no permanent -1 hang).
        CHECK_EQ( t, bc::apply_q24_decay( -1, lut05.decay_elig_q24 ), 0 );
        CHECK_EQ( t, bc::apply_q24_decay( -100, lut05.decay_elig_q24 ), -99 );

        // Deterministic Weyl phases span [0..255] without collision on first 16 neurons.
        CHECK_EQ( t, bc::compute_weyl_phase_u8( 0u ), 0u );
        for ( uint32_t a = 0u; a < 16u; ++a )
        {
            for ( uint32_t b = a + 1u; b < 16u; ++b )
            {
                CHECK( t, bc::compute_weyl_phase_u8( a ) != bc::compute_weyl_phase_u8( b ) );
            }
        }
    }

    void check_gronwall_gate_dt1ms( TestRun& t )
    {
        // Subthreshold voltage drift between Q7.8 SoA and FP32 oracle at dt = 1.0 ms
        // must satisfy Gronwall ball sup|dV| <= 0.1025 mV (Master Plan v1.5 PR-W4-05).
        bc::AdexTier1Topology topo{};
        CHECK( t, bc::build_balanced_kwta_topology( 64u, 4u, 0.0f, topo ) );
        bc::AdexTier1SoaCore core;
        bc::AdexSoaConfig cfg{};
        cfg.n_neurons = 64u;
        cfg.dt_ms = bc::kAdexDt10Ms;
        cfg.enable_weyl_phase = false;
        CHECK( t, core.init( cfg, topo ).ok() );

        for ( uint32_t i = 0u; i < 64u; ++i )
        {
            CHECK( t, core.inject_ext_current_pa( i, 120.0f ).ok() );
        }

        bc::AdexTier1StepConfig scfg{};
        scfg.recall_gate = true;
        double sup_dv = 0.0;
        for ( int step_idx = 0; step_idx < 50; ++step_idx )
        {
            bc::AdexSoaStepMetrics m_soa{};
            bc::AdexSoaStepMetrics m_ref{};
            CHECK( t, core.step( scfg, m_soa ).ok() );
            CHECK( t, core.step_fp32_oracle( scfg, m_ref ).ok() );
            CHECK_EQ( t, m_soa.sat_flag, 0u );
            for ( uint32_t i = 0u; i < 64u; ++i )
            {
                const double dv = std::fabs( static_cast<double>( core.read_v_mv( i ) ) -
                                             static_cast<double>( core.read_oracle_v_mv( i ) ) );
                if ( dv > sup_dv )
                {
                    sup_dv = dv;
                }
            }
        }
        CHECK( t, sup_dv <= bc::kSoaGronwallMaxDvMvAtDt1Ms );

        // Cross-check with certified Gronwall horizon evaluator (contractive mu = -g_L/C_m = -0.05 ms^-1).
        const double lsb_local = 0.5 * static_cast<double>( bc::kSoaInvVmScale );  // 0.001953125 mV
        bc::GronwallParams gp{};
        gp.mu_per_sec = -50.0;
        gp.dt_sec = 0.001;
        gp.delta_local = lsb_local;
        gp.initial_error = 0.0;
        gp.eps_max = bc::kSoaGronwallMaxDvMvAtDt1Ms;
        const double ball_mv = bc::gronwall_eval_error_bound( gp, 50uLL );
        CHECK( t, std::isfinite( ball_mv ) && ball_mv <= bc::kSoaGronwallMaxDvMvAtDt1Ms );
    }

    void check_lockstep_wasserstein_determinism_and_elig_calib( TestRun& t )
    {
        bc::AdexTier1Topology topo{};
        CHECK( t, bc::build_balanced_kwta_topology( 64u, 8u, 0.0f, topo ) );
        bc::AdexTier1SoaCore core_a;
        bc::AdexTier1SoaCore core_b;
        bc::AdexSoaConfig cfg{};
        cfg.n_neurons = 64u;
        cfg.dt_ms = bc::kAdexDt05Ms;
        cfg.enable_weyl_phase = true;
        CHECK( t, core_a.init( cfg, topo ).ok() );
        CHECK( t, core_b.init( cfg, topo ).ok() );

        for ( uint32_t i = 0u; i < 64u; ++i )
        {
            const float cur = ( ( i % 4u ) == 0u ) ? 280.0f : 150.0f;
            CHECK( t, core_a.inject_ext_current_pa( i, cur ).ok() );
            CHECK( t, core_b.inject_ext_current_pa( i, cur ).ok() );
        }

        std::vector<double> soa_times;
        std::vector<double> ref_times;
        bc::AdexTier1StepConfig scfg{};
        scfg.recall_gate = true;
        scfg.write_gate = true;
        scfg.da_delta = 0.0f;

        for ( uint32_t k = 1u; k <= 400u; ++k )  // 200 ms at dt = 0.5 ms
        {
            bc::AdexSoaStepMetrics ma{};
            bc::AdexSoaStepMetrics mb{};
            bc::AdexSoaStepMetrics mr{};
            CHECK( t, core_a.step( scfg, ma ).ok() );
            CHECK( t, core_b.step( scfg, mb ).ok() );
            CHECK( t, core_a.step_fp32_oracle( scfg, mr ).ok() );
            CHECK_EQ( t, ma.spike_count, mb.spike_count );
            CHECK_EQ( t, ma.sat_flag, 0u );

            const double t_ms = static_cast<double>( k ) * 0.5;
            for ( size_t s = 0u; s < core_a.spike_list().size(); ++s )
            {
                soa_times.push_back( t_ms );
            }
            for ( size_t s = 0u; s < core_a.oracle_spike_list().size(); ++s )
            {
                ref_times.push_back( t_ms );
            }
        }

        // Bit-exact determinism between independent runs.
        CHECK( t, core_a.hot_vw() == core_b.hot_vw() );
        CHECK( t, core_a.hot_i() == core_b.hot_i() );
        CHECK( t, core_a.hot_ft() == core_b.hot_ft() );
        CHECK( t, core_a.cold_se() == core_b.cold_se() );

        // Lock-step A/B spike-timing parity: Wasserstein-1 <= 0.5 ms.
        CHECK( t, !soa_times.empty() && !ref_times.empty() );
        const double w1_ms = bc::compute_wasserstein_1_ms( soa_times, ref_times );
        CHECK( t, std::isfinite( w1_ms ) && w1_ms <= bc::kSoaWassersteinMaxMs );

        // Calibration check: eligibility stays non-zero and unsaturated (sat_flag == 0).
        double max_elig = 0.0;
        for ( uint32_t e = 0u; e < core_a.n_edges(); ++e )
        {
            const double el = static_cast<double>( core_a.read_elig( e ) );
            if ( el > max_elig )
            {
                max_elig = el;
            }
        }
        CHECK( t, max_elig > 0.05 && max_elig < 1.95 );
        CHECK_EQ( t, core_a.sat_flag(), 0u );

        // Dopamine-gated shadow_w plasticity (WRITE gate + non-zero da_delta) updates weights.
        double sum_w_before = 0.0;
        for ( uint32_t e = 0u; e < core_a.n_edges(); ++e )
        {
            sum_w_before += static_cast<double>( core_a.read_shadow_w_pa( e ) );
        }
        scfg.da_delta = 0.20f;
        bc::AdexSoaStepMetrics m_da{};
        CHECK( t, core_a.step( scfg, m_da ).ok() );
        double sum_w_after = 0.0;
        for ( uint32_t e = 0u; e < core_a.n_edges(); ++e )
        {
            sum_w_after += static_cast<double>( core_a.read_shadow_w_pa( e ) );
        }
        CHECK( t, sum_w_after > sum_w_before );
    }

    void check_ac05_n1_bottleneck_parity( TestRun& t )
    {
        std::vector<bc::AdexBottleneckPoint> pts05_fp32;
        std::vector<bc::AdexBottleneckPoint> pts05_soa;
        std::vector<bc::AdexBottleneckPoint> pts10_fp32;
        uint32_t sat05_fp32 = 0u;
        uint32_t sat05_soa = 0u;
        uint32_t sat10_fp32 = 0u;

        bc::evaluate_adex_bottleneck_grid( bc::kAdexDt05Ms, false, pts05_fp32, sat05_fp32 );
        bc::evaluate_adex_bottleneck_grid( bc::kAdexDt05Ms, true, pts05_soa, sat05_soa );
        bc::evaluate_adex_bottleneck_grid( bc::kAdexDt10Ms, false, pts10_fp32, sat10_fp32 );

        CHECK_EQ( t, pts05_fp32.size(), 9u );
        CHECK_EQ( t, sat05_soa, 0u );

        // 1.05x and 1.10x do not spike due to adaptation w.
        CHECK( t, !pts05_fp32[0].oracle_spiked && !pts05_fp32[0].test_spiked );
        CHECK( t, !pts05_fp32[1].oracle_spiked && !pts05_fp32[1].test_spiked );

        double max_err_05_fp32 = 0.0;
        double max_err_05_soa = 0.0;
        double max_err_10_fp32 = 0.0;
        for ( size_t i = 2u; i < pts05_fp32.size(); ++i )
        {
            CHECK( t, pts05_fp32[i].oracle_spiked && pts05_fp32[i].test_spiked );
            CHECK( t, pts05_soa[i].oracle_spiked && pts05_soa[i].test_spiked );
            CHECK( t, pts10_fp32[i].oracle_spiked && pts10_fp32[i].test_spiked );
            max_err_05_fp32 = std::max( max_err_05_fp32, std::fabs( pts05_fp32[i].dt_err_ms ) );
            max_err_05_soa = std::max( max_err_05_soa, std::fabs( pts05_soa[i].dt_err_ms ) );
            max_err_10_fp32 = std::max( max_err_10_fp32, std::fabs( pts10_fp32[i].dt_err_ms ) );
        }
        CHECK( t, max_err_05_fp32 <= bc::kSoaBottleneckMaxDtMs );
        CHECK( t, max_err_05_soa <= bc::kSoaBottleneckMaxDtMs );
        CHECK( t, max_err_10_fp32 > bc::kSoaBottleneckMaxDtMs );
    }

    void check_fail_closed_and_no_mutation( TestRun& t )
    {
        bc::AdexTier1Topology topo{};
        CHECK( t, bc::build_balanced_kwta_topology( 32u, 4u, 0.0f, topo ) );
        bc::AdexTier1SoaCore core;
        bc::AdexSoaConfig cfg{};
        cfg.n_neurons = 32u;
        cfg.dt_ms = bc::kAdexDt05Ms;
        CHECK( t, core.init( cfg, topo ).ok() );

        // Huge finite current latches kSoaSatI cleanly without signed overflow UB.
        CHECK( t, core.inject_ext_current_pa( 0u, 1.0e20f ).ok() );
        CHECK( t, ( core.sat_flag() & bc::kSoaSatI ) != 0u );
        CHECK( t, core.inject_ext_current_pa( 0u, 0.0f ).ok() );

        // Non-finite t_max_ms fails closed without UB.
        double t1_dummy = 0.0;
        uint32_t sat_dummy = 0u;
        const float inf_val = std::numeric_limits<float>::infinity();
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, !bc::simulate_adex_single_fp32_first_spike( 300.0f, 0.5f, inf_val, t1_dummy ) );
        CHECK( t, !bc::simulate_adex_single_fp32_first_spike( 300.0f, 0.5f, nan_val, t1_dummy ) );
        CHECK( t, !bc::simulate_adex_single_soa_first_spike( 300.0f, 0.5f, inf_val, t1_dummy, sat_dummy ) );
        CHECK( t, ( sat_dummy & bc::kSoaSatNonFinite ) != 0u );

        // Bad re-init must not corrupt active state.
        bc::AdexSoaConfig bad_cfg{};
        bad_cfg.n_neurons = 32u;
        bad_cfg.dt_ms = 2.0f;
        CHECK( t, !core.init( bad_cfg, topo ).ok() );
        CHECK( t, core.initialized() );
        CHECK_EQ( t, core.n_neurons(), 32u );

        // Non-finite da_delta fails closed.
        bc::AdexTier1StepConfig bad_step{};
        bad_step.da_delta = std::numeric_limits<float>::quiet_NaN();
        bc::AdexSoaStepMetrics metrics{};
        CHECK( t, !core.step( bad_step, metrics ).ok() );
    }

    void check_lazy_oracle_allocation( TestRun& t )
    {
        bc::AdexTier1Topology topo{};
        CHECK( t, bc::build_balanced_kwta_topology( 32u, 4u, 0.0f, topo ) );

        // Compact mode (enable_oracle = false): 0 bytes allocated, oracle step fails closed.
        bc::AdexTier1SoaCore compact_core;
        bc::AdexSoaConfig compact_cfg{};
        compact_cfg.n_neurons = 32u;
        compact_cfg.dt_ms = bc::kAdexDt05Ms;
        compact_cfg.enable_oracle = false;
        CHECK( t, compact_core.init( compact_cfg, topo ).ok() );
        CHECK_EQ( t, compact_core.oracle_memory_bytes(), 0uLL );
        CHECK_EQ( t, compact_core.read_oracle_v_mv( 0u ), 0.0f );
        CHECK( t, compact_core.oracle_spike_list().empty() );

        const bc::AdexTier1StepConfig scfg{};
        bc::AdexSoaStepMetrics sentinel{};
        sentinel.spike_count = 123u;
        sentinel.sat_flag = 7u;
        const Status oracle_st = compact_core.step_fp32_oracle( scfg, sentinel );
        CHECK( t, oracle_st.code() == Errc::Invalid );
        CHECK_EQ( t, sentinel.spike_count, 123u );
        CHECK_EQ( t, sentinel.sat_flag, 7u );

        // Default mode (enable_oracle = true): allocates oracle buffers and preserves full parity.
        bc::AdexTier1SoaCore oracle_core;
        bc::AdexSoaConfig oracle_cfg{};
        oracle_cfg.n_neurons = 32u;
        oracle_cfg.dt_ms = bc::kAdexDt05Ms;
        CHECK( t, oracle_cfg.enable_oracle );
        CHECK( t, oracle_core.init( oracle_cfg, topo ).ok() );
        const uint64_t min_oracle_bytes =
            32uLL * ( ( 3uLL * sizeof( float ) ) + sizeof( uint32_t ) );
        CHECK( t, oracle_core.oracle_memory_bytes() >= min_oracle_bytes );

        CHECK( t, compact_core.inject_ext_current_pa( 0u, 150.0f ).ok() );
        CHECK( t, oracle_core.inject_ext_current_pa( 0u, 150.0f ).ok() );
        for ( uint32_t step_idx = 0u; step_idx < 10u; ++step_idx )
        {
            bc::AdexSoaStepMetrics m_compact{};
            bc::AdexSoaStepMetrics m_oracle_soa{};
            bc::AdexSoaStepMetrics m_oracle_ref{};
            CHECK( t, compact_core.step( scfg, m_compact ).ok() );
            CHECK( t, oracle_core.step( scfg, m_oracle_soa ).ok() );
            CHECK( t, oracle_core.step_fp32_oracle( scfg, m_oracle_ref ).ok() );
            CHECK_EQ( t, m_compact.spike_count, m_oracle_soa.spike_count );
            CHECK_EQ( t, m_compact.sat_flag, 0u );
        }
        CHECK( t, compact_core.hot_vw() == oracle_core.hot_vw() );
        const double dv = std::fabs( static_cast<double>( oracle_core.read_v_mv( 0u ) ) -
                                     static_cast<double>( oracle_core.read_oracle_v_mv( 0u ) ) );
        CHECK( t, dv <= bc::kSoaGronwallMaxDvMvAtDt1Ms );

        compact_core.reset();
        CHECK_EQ( t, compact_core.oracle_memory_bytes(), 0uLL );
        CHECK_EQ( t, compact_core.read_oracle_v_mv( 0u ), 0.0f );
    }
}  // namespace

void test_adex_tier1_soa( TestRun& t )
{
    check_memory_budgets( t );
    check_packing_q114_and_q24_lut( t );
    check_gronwall_gate_dt1ms( t );
    check_lockstep_wasserstein_determinism_and_elig_calib( t );
    check_ac05_n1_bottleneck_parity( t );
    check_fail_closed_and_no_mutation( t );
    check_lazy_oracle_allocation( t );
}
