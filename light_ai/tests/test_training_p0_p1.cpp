// SPDX-License-Identifier: MIT
// tests/test_training_p0_p1.cpp
// Deterministic unit tests for PR-W2-03 (PR-C3-TRAINING-P0-P1):
// RetinaTemporalDiff (dark-frame, 50 Hz flicker rejection, motion contrast, fail-closed),
// sync_fd negative tests, Phase 0 homeostasis, Phase 1 DA-STDP invariants (w_curr invariance,
// kD1/kD2 polarity, zero-mean clamp, [208,256) motor slice), firing-rate governor,
// 9-trigger Hard Abort + pinned_backup_slot_ rollback, and INI config validation.

#include <fcntl.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/da_stdp_math.hpp"
#include "biocore/gen0_seed.hpp"
#include "biocore/retina_temporal_diff.hpp"
#include "biocore/retina_y8.hpp"
#include "check.hpp"
#include "core/audit_log.hpp"
#include "core/thermal_policy.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"
#include "training_harness_lib.hpp"

namespace
{
    constexpr uint32_t kTestRetinaW = 64u;
    constexpr uint32_t kTestRetinaH = 64u;
    constexpr uint32_t kTestNeurons = 256u;

    biocore::RetinaGeometry make_test_geo( TestRun& t )
    {
        biocore::RetinaGeometry geo {};
        const Status st = biocore::make_retina_geometry( kTestRetinaW, kTestRetinaH, kTestRetinaW, kTestNeurons, geo );
        CHECK( t, st.ok() );
        return geo;
    }

    void test_retina_temporal_diff_dark_and_50hz( TestRun& t )
    {
        const biocore::RetinaGeometry geo = make_test_geo( t );
        biocore::RetinaTemporalDiff diff;
        const biocore::RetinaTemporalDiffConfig cfg { 0.05f, 0.05f, 1.0f };
        CHECK( t, diff.init( kTestNeurons, cfg ).ok() );

        std::vector<uint8_t> frame( static_cast<std::size_t>( kTestRetinaW ) * kTestRetinaH, 4u );
        std::array<float, kTestNeurons> out {};

        // Dark frame (uniform low luminance): output must stay <= 0.1 nA and [208, 256) strictly 0.
        for ( uint32_t f = 0u; f < 6u; ++f )
        {
            CHECK( t, diff.process_frame( frame.data(), geo, kTestNeurons, out.data() ).ok() );
            const float max_val = *std::max_element( out.begin(), out.end() );
            CHECK( t, max_val <= 0.1f );
            for ( uint32_t n = biocore::kBgMotorSliceBegin; n < biocore::kBgMotorSliceEnd; ++n )
            {
                CHECK_EQ( t, out[n], 0.0f );
            }
        }

        // 50 Hz EU mains flicker sampled at 30 FPS: exact 120-deg phase step cancels in 3-frame notch.
        diff.reset_history();
        constexpr double two_pi = 6.28318530717958647692;
        uint32_t false_captures = 0u;
        for ( uint32_t f = 0u; f < 24u; ++f )
        {
            const double angle = two_pi * ( 50.0 / 30.0 ) * static_cast<double>( f );
            const double luma = 128.0 + ( 96.0 * std::sin( angle ) );
            const uint8_t px = static_cast<uint8_t>( std::lround( std::clamp( luma, 0.0, 255.0 ) ) );
            std::fill( frame.begin(), frame.end(), px );
            CHECK( t, diff.process_frame( frame.data(), geo, kTestNeurons, out.data() ).ok() );
            const float peak = *std::max_element( out.begin(), out.end() );
            if ( peak > 0.1f )
            {
                ++false_captures;
            }
        }
        CHECK_EQ( t, false_captures, 0u );
    }

    void test_retina_temporal_diff_motion_and_errors( TestRun& t )
    {
        const biocore::RetinaGeometry geo = make_test_geo( t );
        biocore::RetinaTemporalDiff diff;
        CHECK( t, diff.init( kTestNeurons, biocore::RetinaTemporalDiffConfig { 0.05f, 0.05f, 1.0f } ).ok() );

        std::vector<uint8_t> frame( static_cast<std::size_t>( kTestRetinaW ) * kTestRetinaH, 20u );
        std::array<float, kTestNeurons> out {};
        for ( uint32_t f = 0u; f < 4u; ++f )
        {
            CHECK( t, diff.process_frame( frame.data(), geo, kTestNeurons, out.data() ).ok() );
        }

        // Inject bright contrast step strictly in cell 0 (top-left 4x4) and motor cell 210.
        for ( uint32_t y = 0u; y < 4u; ++y )
        {
            for ( uint32_t x = 0u; x < 4u; ++x )
            {
                frame[static_cast<std::size_t>( y ) * kTestRetinaW + x] = 240u;
            }
        }
        CHECK( t, diff.process_frame( frame.data(), geo, kTestNeurons, out.data() ).ok() );
        CHECK( t, out[0] > 0.5f );
        CHECK_EQ( t, out[1], 0.0f );
        CHECK_EQ( t, out[biocore::kBgMotorSliceBegin], 0.0f );

        // Error paths: zero mutation of caller buffer and frame_count.
        const uint64_t count_before = diff.frames_processed();
        std::array<float, kTestNeurons> sentinel {};
        sentinel.fill( 1.25f );
        const biocore::RetinaGeometry disabled_geo {};
        CHECK_EQ( t, diff.process_frame( nullptr, geo, kTestNeurons, sentinel.data() ).code(), Errc::Invalid );
        CHECK_EQ( t, diff.process_frame( frame.data(), disabled_geo, kTestNeurons, sentinel.data() ).code(), Errc::Invalid );
        biocore::RetinaGeometry small_geo = geo;
        small_geo.height = 16u;
        CHECK_EQ( t, diff.process_frame( frame.data(), small_geo, kTestNeurons, sentinel.data() ).code(), Errc::Invalid );
        CHECK_EQ( t, diff.process_frame( frame.data(), geo, 128u, sentinel.data() ).code(), Errc::Invalid );
        CHECK_EQ( t, diff.frames_processed(), count_before );
        CHECK_EQ( t, sentinel[0], 1.25f );

        // Invalid init configs must fail closed without mutating initialized state.
        CHECK_EQ( t, diff.init( 0u, biocore::RetinaTemporalDiffConfig {} ).code(), Errc::Invalid );
        CHECK_EQ( t, diff.init( kTestNeurons, biocore::RetinaTemporalDiffConfig { std::numeric_limits<float>::quiet_NaN(), 0.05f, 1.0f } )
                      .code(),
                  Errc::Invalid );
        CHECK_EQ( t, diff.frames_processed(), count_before );
    }

    void test_sync_fd_negative_and_zero_ticks( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        biocore::BioEngine engine;
        CHECK( t, engine.init( backend, static_cast<uint16_t>( backend.active_neurons() ),
                            static_cast<uint16_t>( backend.active_compartments() ),
                            static_cast<uint16_t>( backend.active_synapses() ) )
                   .ok() );

        const uint64_t digest_before = backend.compute_state_digest().fnv1a_64;
        const uint64_t ticks_before = backend.tick_count();

        // 1. Unsignalled eventfd -> Errc::Timeout (5 ms timeout).
        const light_ai::platform::UniqueFd efd( ::eventfd( 0u, EFD_NONBLOCK | EFD_CLOEXEC ) );
        CHECK( t, efd.valid() );
        CHECK_EQ( t, biocore::wait_sync_fence( efd.get(), 5 ).code(), Errc::Timeout );

        // 2. Closed fd -> POLLNVAL -> Errc::Invalid.
        const int bad_fd = ::fcntl( efd.get(), F_DUPFD_CLOEXEC, 0 );
        CHECK( t, bad_fd >= 0 );
        (void) ::close( bad_fd );
        CHECK_EQ( t, biocore::wait_sync_fence( bad_fd, 5 ).code(), Errc::Invalid );

        // 3. Signalled eventfd -> Errc::Ok.
        const uint64_t one = 1uLL;
        CHECK_EQ( t, ::write( efd.get(), &one, sizeof( one ) ), static_cast<ssize_t>( sizeof( one ) ) );
        CHECK( t, biocore::wait_sync_fence( efd.get(), 5 ).ok() );

        // 4. Passing fence fd without valid DMA-BUF to BioEngine::step_fused -> Errc::Invalid, 0 ticks advanced.
        const biocore::FastStepConfig scfg { 0.05, 10u, 0.0f, 0u, 0u, { 0u, 0u } };
        const biocore::SensorySpikeBatch empty_spikes {};
        biocore::FastStepMetrics m {};
        CHECK_EQ( t, engine.step_fused( scfg, empty_spikes, -1, efd.get(), m ).code(), Errc::Invalid );
        CHECK_EQ( t, backend.tick_count(), ticks_before );
        CHECK_EQ( t, backend.compute_state_digest().fnv1a_64, digest_before );
        CHECK( t, !engine.faulted() );
    }

    void test_phase1_dastdp_invariants( TestRun& t )
    {
        // 1. w_curr invariance when da_stdp_gate == 0 (0 ULP change).
        const double w_before = 1.234567;
        const double w_gated = biocore::da_apply( w_before, 0.8, 0.25, 0.05, 0.01, 4.0, 0u, biocore::SynType::kD1 );
        CHECK_EQ( t, w_gated, w_before );

        // 2. kD1 potentiates on +da_delta while kD2 depresses on +da_delta (and opposite on -da_delta).
        const double d1_pos = biocore::da_apply( 1.0, 0.5, 0.20, 0.1, 0.01, 4.0, 1u, biocore::SynType::kD1 );
        const double d2_pos = biocore::da_apply( 1.0, 0.5, 0.20, 0.1, 0.01, 4.0, 1u, biocore::SynType::kD2 );
        const double d1_neg = biocore::da_apply( 1.0, 0.5, -0.20, 0.1, 0.01, 4.0, 1u, biocore::SynType::kD1 );
        const double d2_neg = biocore::da_apply( 1.0, 0.5, -0.20, 0.1, 0.01, 4.0, 1u, biocore::SynType::kD2 );
        CHECK( t, d1_pos > 1.0 );
        CHECK( t, d2_pos < 1.0 );
        CHECK( t, d1_neg < 1.0 );
        CHECK( t, d2_neg > 1.0 );

        // 3. Zero-mean da_delta clamping [-0.25, +0.25] and non-finite rejection.
        CHECK_EQ( t, training::clamp_zero_mean_da_delta( 1.5, 0.25 ), 0.25f );
        CHECK_EQ( t, training::clamp_zero_mean_da_delta( -1.5, 0.25 ), -0.25f );
        CHECK_EQ( t, training::clamp_zero_mean_da_delta( std::numeric_limits<double>::quiet_NaN(), 0.25 ), 0.0f );
        CHECK_EQ( t, training::clamp_zero_mean_da_delta( std::numeric_limits<double>::infinity(), 0.25 ), 0.0f );
    }

    void test_governor_and_hard_abort_matrix( TestRun& t )
    {
        training::FiringRateGovernor gov( 1.0, 80.0 );
        CHECK_EQ( t, gov.observe_window( 5.0, 1.0, 1u ), 1u );
        CHECK_EQ( t, gov.observe_window( 0.5, 1.0, 1u ), 0u );
        CHECK_EQ( t, gov.observe_window( 85.0, 2.0, 1u ), 0u );
        CHECK( t, gov.high_hz_sec() >= 2.0 );
        CHECK_EQ( t, gov.observe_window( 0.0, 6.0, 1u ), 0u );
        CHECK_EQ( t, gov.high_hz_sec(), 0.0 );
        CHECK( t, gov.zero_hz_sec() >= 6.0 );
        CHECK_EQ( t, gov.gate_blocks(), 3u );

        const training::TrainingConfig cfg {};
        const training::HardAbortSample clean {};
        CHECK_EQ( t, training::evaluate_hard_abort( clean, cfg ), training::AbortReason::None );

        struct AbortRow
        {
            training::HardAbortSample sample {};
            training::AbortReason expected = training::AbortReason::None;
        };
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const std::array<AbortRow, 12> rows { {
            { { false, true, 1.0001e-9, 0.0, 0.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::IonDrift },
            { { true, true, 0.0, 0.0, 0.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::NanOrInvariant },
            { { false, true, 0.0, 10.01, 0.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::ZeroHzTimeout },
            { { false, true, 0.0, 0.0, 5.01, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::HighHzTimeout },
            { { false, true, 0.0, 0.0, 0.0, 0.1001, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::SynapseSaturation },
            { { false, true, 0.0, 0.0, 0.0, 0.0, biocore::kL2HotBudgetBytes + 1uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::WHotBudget },
            { { false, true, 0.0, 0.0, 0.0, 0.0, 0uLL, 2.01, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::RtJitter },
            { { false, true, 0.0, 0.0, 0.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Emergency, 0uLL },
              training::AbortReason::ThermalEmergency },
            { { false, true, 0.0, 0.0, 0.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, training::kHardRssCeilingBytes + 1uLL },
              training::AbortReason::RssLimit },
            { { false, true, 1.0e-9, 10.0, 5.0, 0.10, biocore::kL2HotBudgetBytes, 2.0, core::ThermalLevel::Throttle2,
                training::kHardRssCeilingBytes },
              training::AbortReason::None },
            { { false, true, 0.0, nan_v, 0.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::NanOrInvariant },
            { { false, true, 0.0, 0.0, -1.0, 0.0, 0uLL, 0.0, core::ThermalLevel::Normal, 0uLL },
              training::AbortReason::NanOrInvariant },
        } };
        for ( const auto& row : rows )
        {
            CHECK_EQ( t, training::evaluate_hard_abort( row.sample, cfg ), row.expected );
        }
    }

    void test_phase0_session_and_rollback( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_train_test_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const uint64_t seed_digest = backend.compute_state_digest().fnv1a_64;

        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = tmp_dir.string();
        ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        biocore::BionAbWriter writer( ab_cfg );
        CHECK( t, writer.arm_fresh_state().ok() );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK( t, writer.write_next_slot( seed_bytes.data(), seed_bytes.size(), slot ).ok() );
        CHECK_EQ( t, slot, biocore::BionSlotId::SlotA );

        // Fast deterministic Phase 0 run (3200 ticks = 160 ms, 1 sleep cycle, da_stdp_gate == 0).
        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 3200u;
        cfg.window_steps = 80u;
        cfg.run_sleep_cycles = 1u;
        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        CHECK( t, training::run_training_session( cfg, backend, writer, tmp_dir.string(), &audit_log, summary ).ok() );
        CHECK_EQ( t, summary.ticks_executed, 3200uLL );
        CHECK_EQ( t, summary.sleep_cycles_completed, 1u );
        CHECK( t, summary.mean_rate_hz >= cfg.target_min_hz );
        CHECK( t, summary.mean_rate_hz <= cfg.target_max_hz );
        CHECK( t, summary.max_ion_drift <= training::kHardIonDriftCeiling );
        CHECK( t, summary.saturated_fraction <= training::kHardSatFracCeiling );
        CHECK( t, backend.motor_slice_locked() );
        CHECK_EQ( t, writer.pinned_backup_slot(), biocore::BionSlotId::SlotA );

        // Live Hard Abort automatic rollback inside run_training_session (ZeroHzTimeout).
        training::TrainingConfig abort_cfg = cfg;
        abort_cfg.bias_current_na = 0.0;
        abort_cfg.zero_hz_abort_sec = 0.05;
        training::TrainingSummary abort_sum {};
        const Status ast = training::run_training_session( abort_cfg, backend, writer, tmp_dir.string(), &audit_log, abort_sum );
        CHECK_EQ( t, ast.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, abort_sum.abort_reason, training::AbortReason::ZeroHzTimeout );
        CHECK( t, abort_sum.rolled_back );
        CHECK_EQ( t, backend.compute_state_digest().fnv1a_64, seed_digest );
        CHECK( t, audit_log.pending() >= 1 );

        std::filesystem::remove_all( tmp_dir, ec );
    }

    void test_phase1_session_with_retina_preflight( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_train_p1_test_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = tmp_dir.string();
        ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        biocore::BionAbWriter writer( ab_cfg );
        CHECK( t, writer.arm_fresh_state().ok() );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK( t, writer.write_next_slot( seed_bytes.data(), seed_bytes.size(), slot ).ok() );

        training::TrainingConfig cfg {};
        cfg.phase = 1u;
        cfg.da_stdp_gate = 1u;
        cfg.target_ticks = 4000u;
        cfg.window_steps = 100u;
        cfg.bias_current_na = 10.0;
        cfg.pulse_active_steps = 10u;
        cfg.pulse_period_steps = 100u;
        cfg.pulse_subset_stride = 4u;
        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        CHECK( t, training::run_training_session( cfg, backend, writer, tmp_dir.string(), &audit_log, summary ).ok() );
        CHECK_EQ( t, summary.ticks_executed, 4000uLL );
        CHECK_EQ( t, summary.sleep_cycles_completed, 1u );
        CHECK( t, summary.mean_rate_hz >= cfg.target_min_hz );
        CHECK( t, summary.mean_rate_hz <= cfg.target_max_hz );
        CHECK( t, backend.motor_slice_locked() );

        std::filesystem::remove_all( tmp_dir, ec );
    }

    void test_training_ini_configs( TestRun& t )
    {
        const std::string cfg_dir = std::string( LIGHT_AI_TEST_DATA_DIR ) + "/../../config/training/";
        training::TrainingConfig p0 {};
        training::TrainingConfig p1 {};
        CHECK( t, training::load_training_ini_file( cfg_dir + "phase0_homeostasis.ini", p0 ).ok() );
        CHECK_EQ( t, p0.phase, 0u );
        CHECK_EQ( t, p0.da_stdp_gate, 0u );
        CHECK( t, p0.target_ticks >= 20000u );
        CHECK_EQ( t, p0.rss_limit_bytes, training::kHardRssCeilingBytes );
        CHECK( t, training::load_training_ini_file( cfg_dir + "phase1_retina.ini", p1 ).ok() );
        CHECK_EQ( t, p1.phase, 1u );
        CHECK_EQ( t, p1.da_stdp_gate, 1u );
        CHECK_EQ( t, p1.rss_limit_bytes, training::kHardRssCeilingBytes );
        CHECK( t, p1.bias_current_na < 8.0 );

        training::TrainingConfig bad_p1 = p1;
        bad_p1.da_stdp_gate = 0u;
        CHECK_EQ( t, training::validate_training_config( bad_p1 ).code(), Errc::Invalid );
        bad_p1 = p1;
        bad_p1.run_sleep_cycles = 0u;
        CHECK_EQ( t, training::validate_training_config( bad_p1 ).code(), Errc::Invalid );
        bad_p1 = p1;
        bad_p1.rss_limit_bytes = 3435973836uLL;
        CHECK_EQ( t, training::validate_training_config( bad_p1 ).code(), Errc::Invalid );

        const std::array<const char*, 8> bad_inis { {
            "",
            "[training]\nphase = 0\n",
            "[unknown]\nphase = 0\n",
            "[training]\nphase = 0\nphase = 0\ntarget_ticks = 100\ndt_ms = 0.05\nfused_k = 10\nda_stdp_gate = 0\n"
            "runtime_stochastic_enabled = 0\nrun_sleep_cycles = 1\nallow_neurogenesis = 0\n[hard_abort]\nion_drift_limit = 1e-9\n",
            "[training]\nphase = 0\ntarget_ticks = 105\ndt_ms = 0.05\nfused_k = 10\nda_stdp_gate = 0\n"
            "runtime_stochastic_enabled = 0\nrun_sleep_cycles = 1\nallow_neurogenesis = 0\n[hard_abort]\nion_drift_limit = 1e-9\n",
            "[training]\nphase = 0\ntarget_ticks = 100\ndt_ms = nan\nfused_k = 10\nda_stdp_gate = 0\n"
            "runtime_stochastic_enabled = 0\nrun_sleep_cycles = 1\nallow_neurogenesis = 0\n[hard_abort]\nion_drift_limit = 1e-9\n",
            "[training]\nphase = 0\ntarget_ticks = 100\ndt_ms = 0.05\nfused_k = 10\nda_stdp_gate = 0\n"
            "runtime_stochastic_enabled = 0\nrun_sleep_cycles = 1\nallow_neurogenesis = 0\n[stimulus]\nunknown_key = 1\n"
            "[hard_abort]\nion_drift_limit = 1e-9\n",
            "[training]\nphase = 0\n# \xC3\xA9 non-ascii\n",
        } };
        for ( const char* const bad : bad_inis )
        {
            training::TrainingConfig probe = p0;
            CHECK_EQ( t, training::parse_training_ini( bad, probe ).code(), Errc::Invalid );
            CHECK_EQ( t, probe.target_ticks, p0.target_ticks );
        }
    }
    void test_w_curr_saturation_and_checked_export( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        CHECK_EQ( t, training::compute_saturated_synapse_fraction( backend ), 0.0 );

        // Mutate w_curr directly (w_late stays 0.5): 1.0 must NOT saturate on [0.0, 4.0] scale,
        // while 0.02, 3.8, and NaN MUST be counted as saturated.
        const uint32_t total = backend.active_synapses();
        CHECK( t, total >= 4u );
        backend.debug_set_synapse_weight_raw( 0u, 1.0 );
        CHECK_EQ( t, training::compute_saturated_synapse_fraction( backend ), 0.0 );
        backend.debug_set_synapse_weight_raw( 1u, training::kSynapseSatLow );
        backend.debug_set_synapse_weight_raw( 2u, training::kSynapseSatHigh );
        backend.debug_set_synapse_weight_raw( 3u, std::numeric_limits<double>::quiet_NaN() );
        const double expected_frac = 3.0 / static_cast<double>( total );
        CHECK( t, std::abs( training::compute_saturated_synapse_fraction( backend ) - expected_frac ) < 1.0e-12 );

        // Clean backend exports OK; perturbed ion_drift_max fails closed with empty out_bytes.
        biocore::CpuNeonFp64Backend clean_be;
        CHECK( t, clean_be.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        std::vector<uint8_t> out_bytes( 16u, 0xAAu );
        CHECK( t, training::export_bion_v15_checked( clean_be, training::kHardIonDriftCeiling, 1uLL, 1000uLL, out_bytes ).ok() );
        CHECK( t, out_bytes.size() >= bion::kHeaderBytes );

        clean_be.debug_perturb_ion( 0u, 0u, 1.0e-5 );
        const Status bad_exp =
            training::export_bion_v15_checked( clean_be, training::kHardIonDriftCeiling, 2uLL, 2000uLL, out_bytes );
        CHECK_EQ( t, bad_exp.code(), Errc::BlowUpDetected );
        CHECK( t, out_bytes.empty() );
    }
}  // namespace

void test_training_p0_p1( TestRun& t )
{
    test_retina_temporal_diff_dark_and_50hz( t );
    test_retina_temporal_diff_motion_and_errors( t );
    test_sync_fd_negative_and_zero_ticks( t );
    test_phase1_dastdp_invariants( t );
    test_w_curr_saturation_and_checked_export( t );
    test_governor_and_hard_abort_matrix( t );
    test_phase0_session_and_rollback( t );
    test_phase1_session_with_retina_preflight( t );
    test_training_ini_configs( t );
}
