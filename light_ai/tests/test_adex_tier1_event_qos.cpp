// SPDX-License-Identifier: MIT
// Unit tests for PR-W4-06 (PR-TIER1-L2-EVENT-QOS):
// - Sparse event-driven == dense exact equivalence on 15K (0 spike mismatches, W_1 <= 0.1 ms)
// - Static-scene <= 5% updated neurons & >= 3x speedup (AC-06-N3)
// - Runtime Sigma W_hot_active <= 768 KiB gate pass/reject (AC-06-N2)
// - GPU QoS cascade slicing P0..P3 (P1 <= 30% frame)
// - Offline sparse CSR spectral radius power iteration (AC-06-N1, <= 60 iters, <= 1e-6, 3-strike freeze)
// - Lyapunov checkerboard mask determinism & full parity coverage
// - Fail-closed invalid config & zero error-path mutation

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/adex_tier1_soa.hpp"
#include "check.hpp"
#include "core/audit_log.hpp"
#include "suites.hpp"

namespace
{
    namespace bc = biocore;

    Status collect_audit_rec( void* const ctx, const core::AuditRecord& rec ) noexcept
    {
        auto* const out = static_cast<std::vector<core::AuditRecord>*>( ctx );
        if ( out != nullptr )
        {
            out->push_back( rec );
        }
        return {};
    }

    void init_15k_pair( TestRun& t, bc::AdexTier1SoaCore& dense_core, bc::AdexTier1SoaCore& sparse_core,
                        bc::AdexTier1EventState& ev )
    {
        constexpr uint32_t n_neurons = 15000u;
        constexpr uint32_t fanout = 40u;
        bc::AdexTier1Topology topo {};
        CHECK( t, bc::build_balanced_kwta_topology( n_neurons, fanout, 0.0f, topo ) );

        bc::AdexSoaConfig soa_cfg {};
        soa_cfg.n_neurons = n_neurons;
        soa_cfg.dt_ms = bc::kAdexDt05Ms;
        soa_cfg.enable_weyl_phase = true;
        CHECK( t, dense_core.init( soa_cfg, topo ).ok() );
        CHECK( t, sparse_core.init( soa_cfg, topo ).ok() );

        bc::EventTickConfig ev_cfg {};
        ev_cfg.dt_ms = bc::kAdexDt05Ms;
        ev_cfg.tau_max_ms = 20.0f;
        CHECK( t, ev.init( n_neurons, ev_cfg ).ok() );
    }

    void check_sparse_dense_equiv_15k( TestRun& t )
    {
        bc::AdexTier1SoaCore dense_core;
        bc::AdexTier1SoaCore sparse_core;
        bc::AdexTier1EventState ev;
        init_15k_pair( t, dense_core, sparse_core, ev );
        CHECK_EQ( t, ev.t_full_ticks(), 200u );

        // Inject suprathreshold stimulus into 120 neurons (0.8% of 15K).
        for ( uint32_t i = 0u; i < 120u; ++i )
        {
            const uint32_t idx = i * 100u;
            CHECK( t, dense_core.inject_ext_current_pa( idx, 420.0f ).ok() );
            CHECK( t, sparse_core.inject_ext_current_pa( idx, 420.0f ).ok() );
        }
        ev.sync_external_inputs( sparse_core );

        bc::AdexTier1StepConfig sc {};
        sc.recall_gate = true;
        sc.write_gate = false;
        sc.da_delta = 0.0f;

        std::vector<double> dense_times;
        std::vector<double> sparse_times;
        uint32_t total_mismatches = 0u;

        for ( uint32_t step = 0u; step < 60u; ++step )
        {
            bc::AdexSoaStepMetrics dm {};
            bc::EventStepMetrics sm {};
            CHECK( t, dense_core.step( sc, dm ).ok() );
            CHECK( t, ev.step_event( sparse_core, sc, sm ).ok() );

            const auto& d_spk = dense_core.spike_list();
            const auto& s_spk = sparse_core.spike_list();
            if ( d_spk != s_spk )
            {
                ++total_mismatches;
            }
            const double t_ms = static_cast<double>( step + 1u ) * static_cast<double>( bc::kAdexDt05Ms );
            for ( uint32_t k = 0u; k < d_spk.size(); ++k )
            {
                dense_times.push_back( t_ms );
            }
            for ( uint32_t k = 0u; k < s_spk.size(); ++k )
            {
                sparse_times.push_back( t_ms );
            }
        }

        CHECK_EQ( t, total_mismatches, 0u );
        CHECK( t, !dense_times.empty() );
        const double w1 = bc::compute_wasserstein_1_ms( dense_times, sparse_times );
        CHECK( t, w1 <= 0.1 );
        CHECK_EQ( t, sparse_core.sat_flag(), 0u );
        CHECK( t, dense_core.hot_vw() == sparse_core.hot_vw() );
        CHECK( t, dense_core.hot_i() == sparse_core.hot_i() );
        CHECK( t, dense_core.hot_ft() == sparse_core.hot_ft() );
    }

    void check_static_scene_speedup_ac06_n3( TestRun& t )
    {
        bc::AdexTier1SoaCore dense_core;
        bc::AdexTier1SoaCore sparse_core;
        bc::AdexTier1EventState ev;
        init_15k_pair( t, dense_core, sparse_core, ev );

        bc::AdexTier1StepConfig sc {};
        sc.recall_gate = true;
        sc.write_gate = false;

        // Warmup until quiescent resting fixed point (~220 ticks SoA, ~500 ticks FP32 at dt=0.5 ms).
        for ( uint32_t step = 0u; step < 500u; ++step )
        {
            bc::EventStepMetrics wm {};
            CHECK( t, ev.step_event( sparse_core, sc, wm ).ok() );
            bc::AdexSoaStepMetrics dm {};
            CHECK( t, dense_core.step( sc, dm ).ok() );
        }

        // Stimulate 1% (150 neurons) subthreshold static input to model a static scene.
        for ( uint32_t i = 0u; i < 150u; ++i )
        {
            const uint32_t idx = i * 97u;
            CHECK( t, dense_core.inject_ext_current_pa( idx, 50.0f ).ok() );
            CHECK( t, sparse_core.inject_ext_current_pa( idx, 50.0f ).ok() );
        }
        ev.sync_external_inputs( sparse_core );

        using Clock = std::chrono::steady_clock;

        const auto t0_dense = Clock::now();
        for ( uint32_t step = 0u; step < 40u; ++step )
        {
            bc::AdexSoaStepMetrics dm {};
            CHECK( t, dense_core.step( sc, dm ).ok() );
        }
        const auto t1_dense = Clock::now();

        double max_active_frac = 0.0;
        const auto t0_sparse = Clock::now();
        for ( uint32_t step = 0u; step < 40u; ++step )
        {
            bc::EventStepMetrics sm {};
            CHECK( t, ev.step_event( sparse_core, sc, sm ).ok() );
            if ( sm.active_frac > max_active_frac )
            {
                max_active_frac = sm.active_frac;
            }
        }
        const auto t1_sparse = Clock::now();

        const double dense_us = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>( t1_dense - t0_dense ).count() );
        const double sparse_us = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>( t1_sparse - t0_sparse ).count() );

        CHECK( t, max_active_frac <= 0.05 );
        CHECK( t, sparse_us > 0.0 );
        CHECK( t, ( dense_us / sparse_us ) >= 3.0 );
        CHECK_EQ( t, sparse_core.sat_flag(), 0u );
    }

    void check_runtime_l2_hot_gate_ac06_n2( TestRun& t )
    {
        bc::HotActiveBreakdown bd {};
        // 65,535 N at 5% active (3,277 N) + Tier 0 185.5 KiB + dual-bank SDR 176 KiB -> PASS.
        CHECK( t, bc::check_w_hot_active_budget( bc::kDefaultTier0HotBytes, 3277u, bc::kAdexMaxNeurons,
                                                 bc::kDefaultSdrDualBankBytes, bd ).ok() );
        CHECK( t, bd.within_budget );
        CHECK( t, bd.total_hot_active_bytes <= static_cast<uint64_t>( bc::kL2HotBudgetBytes ) );

        // 65,535 N dense + Tier 0 + single-bank SDR -> exceeds 768 KiB -> FAIL CLOSED.
        bc::HotActiveBreakdown bd_fail {};
        const Status st_fail = bc::check_w_hot_active_budget( bc::kDefaultTier0HotBytes, bc::kAdexMaxNeurons,
                                                              bc::kAdexMaxNeurons, bc::kDefaultSdrSingleBankBytes,
                                                              bd_fail );
        CHECK( t, !st_fail.ok() );
        CHECK_EQ( t, st_fail.code(), Errc::NoMemory );
        CHECK( t, !bd_fail.within_budget );

        // Active > total -> Invalid, no mutation.
        const bc::HotActiveBreakdown saved = bd;
        const Status st_inv = bc::check_w_hot_active_budget( 0uLL, 100u, 50u, 0uLL, bd );
        CHECK( t, !st_inv.ok() );
        CHECK_EQ( t, st_inv.code(), Errc::Invalid );
        CHECK_EQ( t, bd.total_hot_active_bytes, saved.total_hot_active_bytes );

        // uint64_t overflow guard.
        const Status st_ovf = bc::check_w_hot_active_budget( std::numeric_limits<uint64_t>::max(), 1u, 10u, 100uLL, bd );
        CHECK( t, !st_ovf.ok() );
        CHECK_EQ( t, st_ovf.code(), Errc::NoMemory );
    }

    void check_gpu_qos_cascade_slicing( TestRun& t )
    {
        bc::GpuQosBudget b {};
        b.frame_budget_ms = 10.0;
        b.p0_reserved_ms = 1.5;
        b.p1_max_ms = 5.0;  // Intentionally > 30% to verify hard 30% frame cap (3.0 ms).
        b.p2_max_ms = 1.5;
        b.p3_min_slack_ms = 1.0;

        bc::GpuQosDecision dec {};
        CHECK( t, bc::compute_gpu_qos_schedule( b, 1.2, 0.01, 1000u, true, dec ).ok() );
        CHECK( t, dec.allow_p0 );
        CHECK( t, dec.allow_p1 );
        CHECK_EQ( t, dec.p1_edge_budget, 300u );
        CHECK( t, dec.p1_allocated_ms <= ( b.frame_budget_ms * bc::kQosP1MaxFrameFrac ) + 1e-9 );
        CHECK( t, dec.allow_p2 );
        CHECK( t, dec.allow_p3 );
        CHECK( t, !dec.overrun );

        // Tight P0 (8.5 ms): remaining 1.5 ms -> P1 gets 1.5 ms (150 edges), P2 & P3 shed.
        bc::GpuQosDecision tight {};
        CHECK( t, bc::compute_gpu_qos_schedule( b, 8.5, 0.01, 1000u, true, tight ).ok() );
        CHECK( t, tight.allow_p0 );
        CHECK( t, tight.allow_p1 );
        CHECK_EQ( t, tight.p1_edge_budget, 150u );
        CHECK( t, !tight.allow_p2 );
        CHECK( t, !tight.allow_p3 );
        CHECK( t, !tight.overrun );

        // Overrun (P0 >= frame_budget): only P0 allowed, overrun = true.
        bc::GpuQosDecision ovr {};
        CHECK( t, bc::compute_gpu_qos_schedule( b, 10.5, 0.01, 1000u, true, ovr ).ok() );
        CHECK( t, ovr.allow_p0 );
        CHECK( t, !ovr.allow_p1 );
        CHECK( t, !ovr.allow_p2 );
        CHECK( t, !ovr.allow_p3 );
        CHECK( t, ovr.overrun );

        // Invalid NaN budget fails closed without mutating out.
        bc::GpuQosBudget bad = b;
        bad.frame_budget_ms = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !bc::compute_gpu_qos_schedule( bad, 1.0, 0.01, 10u, false, ovr ).ok() );
        CHECK( t, ovr.overrun );
    }

    void check_csr_spectral_radius_power_iter( TestRun& t )
    {
        // Known 2x2 diagonal matrix: diag(0.5, 0.8) with weight_scale=1.0 -> rho = 0.8.
        const std::vector<uint32_t> row_ptr = { 0u, 1u, 2u };
        const std::vector<uint32_t> syn_ok = {
            bc::pack_adex_synapse( 0u, 0.5f, false, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 0.8f, false, bc::kAdexMaxWeightPa ),
        };

        bc::SpectralRadiusGate gate;
        CHECK( t, gate.init( 2u ).ok() );

        bc::SpectralGateConfig cfg {};
        cfg.max_iters = bc::kSpectralMaxIters;
        cfg.residual_tol = bc::kSpectralResidualTol;
        cfg.sigma_max_threshold = 0.9;
        cfg.freeze_streak_threshold = 3u;
        cfg.mode = bc::SpectralMatrixMode::ExcitatoryOnly;
        cfg.weight_scale = 1.0;
        cfg.homeo_scale = 1.0;

        core::AuditLog audit;
        bc::SpectralGateResult res {};
        CHECK( t, gate.evaluate_csr( row_ptr.data(), syn_ok.data(), 2u, cfg, res, &audit, 1000uLL ).ok() );
        CHECK( t, res.converged );
        CHECK( t, !res.violated );
        CHECK( t, !res.plasticity_frozen );
        CHECK( t, res.iters_run <= bc::kSpectralMaxIters );
        CHECK( t, res.residual <= bc::kSpectralResidualTol );
        CHECK( t, std::fabs( res.rho_est - 0.8 ) < 0.02 );
        CHECK_EQ( t, audit.pending(), 0 );

        // Signed effective matrix with inhibition + homeostasis scaling: diag(0.6, -1.2) * homeo 0.5 -> rho = 0.6.
        const std::vector<uint32_t> syn_signed = {
            bc::pack_adex_synapse( 0u, 0.6f, false, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 1.2f, true, bc::kAdexMaxWeightPa ),
        };
        bc::SpectralGateConfig cfg_s = cfg;
        cfg_s.mode = bc::SpectralMatrixMode::EffectiveSigned;
        cfg_s.homeo_scale = 0.5;
        CHECK( t, gate.evaluate_csr( row_ptr.data(), syn_signed.data(), 2u, cfg_s, res, &audit, 2000uLL ).ok() );
        CHECK( t, res.converged );
        CHECK( t, !res.violated );
        CHECK( t, std::fabs( res.rho_est - 0.6 ) < 0.02 );

        // 3 consecutive violations -> freeze + AuditLog events.
        const std::vector<uint32_t> syn_high = {
            bc::pack_adex_synapse( 0u, 1.5f, false, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 0.5f, false, bc::kAdexMaxWeightPa ),
        };
        for ( uint32_t strike = 1u; strike <= 3u; ++strike )
        {
            CHECK( t, gate.evaluate_csr( row_ptr.data(), syn_high.data(), 2u, cfg, res, &audit, 3000uLL + strike ).ok() );
            CHECK( t, res.violated );
            CHECK_EQ( t, res.consecutive_violations, strike );
            CHECK_EQ( t, res.plasticity_frozen, ( strike >= 3u ) );
        }
        CHECK( t, gate.frozen() );
        CHECK_EQ( t, audit.pending(), 4 );  // 3 SpectralGateViolation + 1 PlasticityFrozen

        // Clean pass resets streak but does NOT auto-clear freeze until reset_freeze().
        CHECK( t, gate.evaluate_csr( row_ptr.data(), syn_ok.data(), 2u, cfg, res, &audit, 4000uLL ).ok() );
        CHECK( t, !res.violated );
        CHECK_EQ( t, res.consecutive_violations, 0u );
        CHECK( t, gate.frozen() );
        gate.reset_freeze();
        CHECK( t, !gate.frozen() );

        // Zero-edge CSR -> rho = 0, converged = true.
        const std::vector<uint32_t> empty_row = { 0u, 0u, 0u };
        CHECK( t, gate.evaluate_csr( empty_row.data(), nullptr, 2u, cfg, res, nullptr, 0uLL ).ok() );
        CHECK( t, res.converged );
        CHECK_EQ( t, res.rho_est, 0.0 );
    }

    void check_lyapunov_checkerboard_determinism( TestRun& t )
    {
        constexpr uint32_t n_neurons = 128u;
        bc::AdexTier1Topology topo {};
        CHECK( t, bc::build_balanced_kwta_topology( n_neurons, 8u, 0.0f, topo ) );

        bc::AdexSoaConfig soa_cfg {};
        soa_cfg.n_neurons = n_neurons;
        soa_cfg.dt_ms = bc::kAdexDt05Ms;
        bc::AdexTier1SoaCore core_a;
        bc::AdexTier1SoaCore core_b;
        CHECK( t, core_a.init( soa_cfg, topo ).ok() );
        CHECK( t, core_b.init( soa_cfg, topo ).ok() );

        bc::EventTickConfig ev_cfg {};
        ev_cfg.dt_ms = bc::kAdexDt05Ms;
        ev_cfg.enable_lyapunov_mask = true;
        bc::AdexTier1EventState ev_a;
        bc::AdexTier1EventState ev_b;
        CHECK( t, ev_a.init( n_neurons, ev_cfg ).ok() );
        CHECK( t, ev_b.init( n_neurons, ev_cfg ).ok() );

        // Parity coverage: across ticks 1 and 2, every neuron is allowed exactly once.
        uint32_t cov_ok = 0u;
        for ( uint32_t i = 0u; i < n_neurons; ++i )
        {
            const bool p1 = bc::lyapunov_checkerboard_allow( i, 1u, true );
            const bool p2 = bc::lyapunov_checkerboard_allow( i, 2u, true );
            if ( p1 != p2 )
            {
                ++cov_ok;
            }
        }
        CHECK_EQ( t, cov_ok, n_neurons );

        const bc::AdexTier1StepConfig sc {};
        for ( uint32_t step = 0u; step < 12u; ++step )
        {
            bc::EventStepMetrics ma {};
            bc::EventStepMetrics mb {};
            CHECK( t, ev_a.step_event( core_a, sc, ma ).ok() );
            CHECK( t, ev_b.step_event( core_b, sc, mb ).ok() );
            CHECK_EQ( t, ma.updated_neurons, mb.updated_neurons );
            CHECK_EQ( t, ma.spike_count, mb.spike_count );
        }
        CHECK( t, core_a.hot_vw() == core_b.hot_vw() );
        CHECK( t, core_a.hot_i() == core_b.hot_i() );
        CHECK( t, core_a.hot_ft() == core_b.hot_ft() );
    }

    void check_fail_closed_and_non_mutation( TestRun& t )
    {
        CHECK_EQ( t, bc::compute_t_full_ticks( -1.0f, 0.5f ), 0u );
        CHECK_EQ( t, bc::compute_t_full_ticks( 20.0f, std::numeric_limits<float>::quiet_NaN() ), 0u );

        bc::EventTickConfig good_cfg {};
        good_cfg.dt_ms = bc::kAdexDt05Ms;
        bc::AdexTier1EventState ev;
        CHECK( t, ev.init( 64u, good_cfg ).ok() );

        // Bad re-init must NOT mutate initialized state.
        bc::EventTickConfig bad_cfg = good_cfg;
        bad_cfg.dt_ms = 2.0f;
        CHECK( t, !ev.init( 64u, bad_cfg ).ok() );
        CHECK( t, ev.initialized() );
        CHECK_EQ( t, ev.n_neurons(), 64u );

        // Malformed CSR (non-monotonic row_ptr) fails closed on SpectralRadiusGate without mutating state.
        bc::SpectralRadiusGate gate;
        CHECK( t, gate.init( 2u ).ok() );
        const std::vector<uint32_t> bad_row = { 0u, 2u, 1u };
        const std::vector<uint32_t> dummy_syn = { 0u, 0u };
        const bc::SpectralGateConfig cfg {};
        bc::SpectralGateResult res {};
        CHECK( t, !gate.evaluate_csr( bad_row.data(), dummy_syn.data(), 2u, cfg, res ).ok() );
        CHECK_EQ( t, gate.consecutive_violations(), 0u );
        CHECK( t, !gate.frozen() );
    }

    void check_dt1ms_and_write_gate_elig_recovery( TestRun& t )
    {
        constexpr uint32_t n_neurons = 256u;
        bc::AdexTier1Topology topo {};
        CHECK( t, bc::build_balanced_kwta_topology( n_neurons, 8u, 0.0f, topo ) );

        bc::AdexSoaConfig soa_cfg {};
        soa_cfg.n_neurons = n_neurons;
        soa_cfg.dt_ms = bc::kAdexDt10Ms;
        soa_cfg.enable_weyl_phase = true;

        bc::AdexTier1SoaCore dense_core;
        bc::AdexTier1SoaCore sparse_core;
        CHECK( t, dense_core.init( soa_cfg, topo ).ok() );
        CHECK( t, sparse_core.init( soa_cfg, topo ).ok() );

        bc::EventTickConfig ev_cfg {};
        ev_cfg.dt_ms = bc::kAdexDt10Ms;
        ev_cfg.tau_max_ms = 20.0f;
        bc::AdexTier1EventState ev;
        CHECK( t, ev.init( n_neurons, ev_cfg ).ok() );
        CHECK_EQ( t, ev.t_full_ticks(), 100u );

        for ( uint32_t i = 0u; i < 16u; ++i )
        {
            CHECK( t, dense_core.inject_ext_current_pa( i * 8u, 450.0f ).ok() );
            CHECK( t, sparse_core.inject_ext_current_pa( i * 8u, 450.0f ).ok() );
        }
        ev.sync_external_inputs( sparse_core );

        bc::AdexTier1StepConfig sc {};
        sc.recall_gate = true;
        sc.write_gate = true;
        sc.da_delta = 0.5f;

        // First 5 steps in dense mode on both, then switch sparse_core to event mode.
        for ( uint32_t step = 0u; step < 5u; ++step )
        {
            bc::AdexSoaStepMetrics d1 {};
            bc::AdexSoaStepMetrics d2 {};
            CHECK( t, dense_core.step( sc, d1 ).ok() );
            CHECK( t, sparse_core.step( sc, d2 ).ok() );
        }
        ev.mark_all_active();

        for ( uint32_t step = 0u; step < 25u; ++step )
        {
            bc::AdexSoaStepMetrics dm {};
            bc::EventStepMetrics sm {};
            CHECK( t, dense_core.step( sc, dm ).ok() );
            CHECK( t, ev.step_event( sparse_core, sc, sm ).ok() );
            CHECK( t, dense_core.spike_list() == sparse_core.spike_list() );
        }
        CHECK( t, dense_core.hot_vw() == sparse_core.hot_vw() );
        CHECK( t, dense_core.cold_se() == sparse_core.cold_se() );

        // Clear external current and let eligibility decay to 0 -> elig_dirty() recovers to false.
        sparse_core.clear_ext_current();
        sc.write_gate = false;
        sc.da_delta = 0.0f;
        for ( uint32_t step = 0u; step < 2400u; ++step )
        {
            bc::EventStepMetrics sm {};
            CHECK( t, ev.step_event( sparse_core, sc, sm ).ok() );
            if ( !sparse_core.elig_dirty() && ( step > 50u ) )
            {
                break;
            }
        }
        CHECK( t, !sparse_core.elig_dirty() );
    }

    void check_spectral_complex_signed_and_audit( TestRun& t )
    {
        const std::vector<uint32_t> row_2x2 = { 0u, 2u, 4u };
        bc::SpectralRadiusGate gate;
        CHECK( t, gate.init( 2u ).ok() );

        bc::SpectralGateConfig cfg {};
        cfg.mode = bc::SpectralMatrixMode::EffectiveSigned;
        cfg.sigma_max_threshold = 0.9;
        cfg.freeze_streak_threshold = 3u;

        // 1. Zero-sum dominant eigenvector: [[0.2, -0.8], [-0.8, 0.2]] -> eigenvalues -0.6 and +1.0 (rho = 1.0 > 0.9).
        const std::vector<uint32_t> syn_zsum = {
            bc::pack_adex_synapse( 0u, 0.2f, false, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 0.8f, true, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 0u, 0.8f, true, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 0.2f, false, bc::kAdexMaxWeightPa ),
        };
        core::AuditLog audit;
        bc::SpectralGateResult res {};
        CHECK( t, gate.evaluate_csr( row_2x2.data(), syn_zsum.data(), 2u, cfg, res, &audit, 100uLL ).ok() );
        CHECK( t, res.converged );
        CHECK( t, res.violated );
        CHECK( t, std::fabs( res.rho_est - 1.0 ) < 0.02 );

        // 2. Stable complex-conjugate pair: [[0.3, 0.4], [-0.4, 0.3]] -> rho = 0.5 < 0.9 (must PASS, not freeze).
        const std::vector<uint32_t> syn_cplx = {
            bc::pack_adex_synapse( 0u, 0.3f, false, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 0.4f, true, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 0u, 0.4f, false, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 1u, 0.3f, false, bc::kAdexMaxWeightPa ),
        };
        CHECK( t, gate.evaluate_csr( row_2x2.data(), syn_cplx.data(), 2u, cfg, res, &audit, 200uLL ).ok() );
        CHECK( t, res.converged );
        CHECK( t, !res.violated );
        CHECK( t, std::fabs( res.rho_est - 0.5 ) < 0.02 );

        // 3. Skew-symmetric [[0, 1], [-1, 0]] -> rho = 1.0 > 0.9, audit record has non-zero rho_q16.
        const std::vector<uint32_t> row_skew = { 0u, 1u, 2u };
        const std::vector<uint32_t> syn_skew = {
            bc::pack_adex_synapse( 1u, 1.0f, true, bc::kAdexMaxWeightPa ),
            bc::pack_adex_synapse( 0u, 1.0f, false, bc::kAdexMaxWeightPa ),
        };
        CHECK( t, gate.evaluate_csr( row_skew.data(), syn_skew.data(), 2u, cfg, res, &audit, 300uLL ).ok() );
        CHECK( t, res.converged );
        CHECK( t, res.violated );
        CHECK( t, std::fabs( res.rho_est - 1.0 ) < 0.02 );

        std::vector<core::AuditRecord> recs;
        CHECK( t, audit.flush( collect_audit_rec, &recs ).ok() );
        CHECK_EQ( t, recs.size(), size_t { 2u } );
        CHECK_EQ( t, recs[0].kind, static_cast<uint16_t>( core::AuditEventKind::SpectralGateViolation ) );
        CHECK( t, ( recs[0].payload_a >= 60000uLL ) && ( recs[0].payload_a <= 72000uLL ) );
        CHECK( t, core::verify_audit_chain( recs.data(), recs.size() ) );
    }

    void check_t_full_refresh_and_l2_step_reject( TestRun& t )
    {
        constexpr uint32_t n_neurons = 128u;
        bc::AdexTier1Topology topo {};
        CHECK( t, bc::build_balanced_kwta_topology( n_neurons, 4u, 0.0f, topo ) );

        bc::AdexSoaConfig soa_cfg {};
        soa_cfg.n_neurons = n_neurons;
        soa_cfg.dt_ms = bc::kAdexDt05Ms;
        bc::AdexTier1SoaCore core;
        CHECK( t, core.init( soa_cfg, topo ).ok() );

        bc::EventTickConfig ev_cfg {};
        ev_cfg.dt_ms = bc::kAdexDt05Ms;
        ev_cfg.t_full_ticks = 32u;
        bc::AdexTier1EventState ev;
        CHECK( t, ev.init( n_neurons, ev_cfg ).ok() );

        const bc::AdexTier1StepConfig sc {};
        // Let all neurons settle to rest.
        for ( uint32_t step = 0u; step < 260u; ++step )
        {
            bc::EventStepMetrics sm {};
            CHECK( t, ev.step_event( core, sc, sm ).ok() );
        }

        // Inject suprathreshold current WITHOUT sync_external_inputs(): T_full refresh must wake neuron 77.
        CHECK( t, core.inject_ext_current_pa( 77u, 500.0f ).ok() );
        uint32_t woke_spikes = 0u;
        for ( uint32_t step = 0u; step < 80u; ++step )
        {
            bc::EventStepMetrics sm {};
            CHECK( t, ev.step_event( core, sc, sm ).ok() );
            woke_spikes += sm.spike_count;
        }
        CHECK( t, woke_spikes > 0u );

        // core.reset() without ev.reset() -> fail closed with Errc::Invalid.
        core.reset();
        bc::EventStepMetrics bad_m {};
        const Status desync_st = ev.step_event( core, sc, bad_m );
        CHECK( t, !desync_st.ok() );
        CHECK_EQ( t, desync_st.code(), Errc::Invalid );

        // End-to-end AC-06-N2 step_event() rejection when active working set exceeds 768 KiB.
        ev.reset();
        bc::EventTickConfig tight_cfg {};
        tight_cfg.dt_ms = bc::kAdexDt05Ms;
        tight_cfg.tier0_hot_bytes = static_cast<uint64_t>( bc::kL2HotBudgetBytes ) - 100uLL;
        bc::AdexTier1EventState tight_ev;
        CHECK( t, tight_ev.init( n_neurons, tight_cfg ).ok() );
        const Status oom_st = tight_ev.step_event( core, sc, bad_m );
        CHECK( t, !oom_st.ok() );
        CHECK_EQ( t, oom_st.code(), Errc::NoMemory );
    }
}  // namespace

void test_adex_tier1_event_qos( TestRun& t )
{
    check_sparse_dense_equiv_15k( t );
    check_static_scene_speedup_ac06_n3( t );
    check_runtime_l2_hot_gate_ac06_n2( t );
    check_gpu_qos_cascade_slicing( t );
    check_csr_spectral_radius_power_iter( t );
    check_lyapunov_checkerboard_determinism( t );
    check_fail_closed_and_non_mutation( t );
    check_dt1ms_and_write_gate_elig_recovery( t );
    check_spectral_complex_signed_and_audit( t );
    check_t_full_refresh_and_l2_step_reject( t );
}
