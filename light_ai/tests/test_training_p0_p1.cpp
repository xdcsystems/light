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
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/da_stdp_math.hpp"
#include "biocore/gen0_seed.hpp"
#include "biocore/retina_temporal_diff.hpp"
#include "biocore/retina_y8.hpp"
#include "check.hpp"
#include "core/audit_log.hpp"
#include "core/crc32c.hpp"
#include "core/thermal_policy.hpp"
#include "platform/audit_file_sink.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"
#include "training/lesson_format.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"

namespace
{
    bool fake_test_mem_ok( uint64_t& out_bytes, const void* /*ctx*/ ) noexcept
    {
        out_bytes = 64uLL * 1024uLL * 1024uLL;
        return true;
    }

    double fake_test_step_ms_steady( const uint32_t /*step_idx*/, const void* /*ctx*/ ) noexcept
    {
        return 0.1;
    }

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

        training::TrainingConfig cfg {};
        cfg.zero_hz_abort_sec = 10.0;
        cfg.high_hz_abort_sec = 5.0;
        cfg.rss_limit_bytes = training::kHardRssCeilingBytes;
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

    std::string hex_u32_lower( const uint32_t v )
    {
        constexpr std::string_view hex_digits = "0123456789abcdef";
        std::string out( 8u, '0' );
        for ( std::size_t i = 0u; i < 8u; ++i )
        {
            out[7u - i] = hex_digits[( v >> ( i * 4u ) ) & 0xFu];
        }
        return out;
    }

    std::string build_valid_lesson_text( const uint32_t phase,
                                         const uint32_t base_crc32c,
                                         const std::string& base_sha256,
                                         const uint32_t readout_c0,
                                         const uint32_t readout_c1,
                                         const char* const stim_na_str,
                                         const uint32_t n_trials )
    {
        std::string body = "H,format,1\n";
        body += "H,lesson_seq,7\n";
        body += "H,phase," + std::to_string( phase ) + "\n";
        body += "H,base_generation,0\n";
        body += "H,base_sha256," + base_sha256 + "\n";
        body += "H,base_crc32c," + hex_u32_lower( base_crc32c ) + "\n";
        body += "H,seed,12345\n";
        body += "H,da_abs_q16,16384\n";
        body += "H,margin_spikes,1\n";
        body += "H,stim_ticks,1000\n";
        body += "H,resp_begin,0\n";
        body += "H,resp_end,1000\n";
        body += "H,trial_ticks,1020\n";
        body += "R,0," + std::to_string( readout_c0 ) + "\n";
        body += "R,1," + std::to_string( readout_c1 ) + "\n";
        body += "B," + std::to_string( readout_c0 ) + ",7.9\n";
        body += "B," + std::to_string( readout_c1 ) + ",7.9\n";
        for ( uint32_t n = 0u; n < 4u; ++n )
        {
            body += "P,0," + std::to_string( n ) + "," + std::string( stim_na_str ) + "\n";
        }
        for ( uint32_t n = 16u; n < 20u; ++n )
        {
            body += "P,1," + std::to_string( n ) + "," + std::string( stim_na_str ) + "\n";
        }
        for ( uint32_t i = 0u; i < n_trials; ++i )
        {
            const uint32_t cls = i & 1u;
            body += "T," + std::to_string( i ) + "," + std::to_string( cls ) + "," + std::to_string( cls ) + "\n";
        }
        const uint32_t total_records = 13u + 2u + 2u + 8u + n_trials;
        const uint32_t crc = core::crc32c( body.data(), body.size() );
        body += "E," + std::to_string( total_records ) + "," + hex_u32_lower( crc ) + "\n";
        return body;
    }

    struct CountingStopCtx
    {
        uint32_t limit = 3u;
        mutable uint32_t calls = 0u;
    };

    bool stop_after_n_calls( const void* const ctx_void ) noexcept
    {
        const auto* const ctx = static_cast<const CountingStopCtx*>( ctx_void );
        if ( ctx == nullptr )
        {
            return false;
        }
        ++ctx->calls;
        return ctx->calls >= ctx->limit;
    }

    void test_phase0_session_and_rollback( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const uint64_t seed_digest = backend.compute_state_digest().fnv1a_64;

        // Fast deterministic Phase 0 run (3200 ticks = 160 ms, 1 sleep cycle, da_stdp_gate == 0).
        // Must match pre-Part-3 baseline bit-for-bit (weight hashes + state digest).
        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 3200u;
        cfg.window_steps = 80u;
        cfg.zero_hz_abort_sec = 0.12;
        cfg.high_hz_abort_sec = 0.12;
        cfg.run_sleep_cycles = 1u;
        cfg.memory_reader = &fake_test_mem_ok;
        cfg.step_duration_ms_fn = &fake_test_step_ms_steady;
        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        CHECK( t, training::run_training_session( cfg, backend, &audit_log, summary, 0uLL ).ok() );
        CHECK_EQ( t, summary.ticks_executed, 3200uLL );
        CHECK_EQ( t, summary.total_spikes, 208uLL );
        CHECK_EQ( t, summary.sleep_cycles_completed, 1u );
        CHECK( t, summary.mean_rate_hz >= cfg.target_min_hz );
        CHECK( t, summary.mean_rate_hz <= cfg.target_max_hz );
        CHECK( t, summary.max_ion_drift <= training::kHardIonDriftCeiling );
        CHECK( t, summary.saturated_fraction <= training::kHardSatFracCeiling );
        CHECK( t, backend.motor_slice_locked() );

        std::vector<double> w_curr;
        training::snapshot_active_w_curr( backend, w_curr );
        CHECK_EQ( t, training::hash_weights_fnv1a( w_curr ), 0x9d0fe12f64f54c45uLL );
        CHECK_EQ( t, training::hash_weights_fnv1a( backend.w_late_view() ), 0x9d0fe12f64f54c45uLL );
        const biocore::StateDigest p0_dig = backend.compute_state_digest();
        CHECK_EQ( t, p0_dig.fnv1a_64, 0x0a7fac457fcbd9a5uLL );
        CHECK_EQ( t, p0_dig.crc32c, 0xb400d8abu );

        // Live Hard Abort automatic rollback inside run_training_session (ZeroHzTimeout, no A/B writes).
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        training::TrainingConfig abort_cfg = cfg;
        abort_cfg.bias_current_na = 0.0;
        abort_cfg.zero_hz_abort_sec = 0.05;
        training::TrainingSummary abort_sum {};
        const Status ast = training::run_training_session( abort_cfg, backend, &audit_log, abort_sum, 0uLL );
        CHECK_EQ( t, ast.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, abort_sum.abort_reason, training::AbortReason::ZeroHzTimeout );
        CHECK( t, abort_sum.rolled_back );
        CHECK_EQ( t, backend.compute_state_digest().fnv1a_64, seed_digest );
        CHECK( t, audit_log.pending() >= 1 );

        // Phase 0 signal stop via TrialStepHook exits cleanly at step boundary.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const CountingStopCtx stop_ctx { 2u, 0u };
        const training::TrialStepHook hook { &stop_after_n_calls, &stop_ctx };
        training::TrainingSummary sig_sum {};
        const Status sst = training::run_training_session( cfg, backend, &audit_log, sig_sum, 0uLL, &hook );
        CHECK( t, !sst.ok() );
        CHECK( t, sig_sum.signal_stopped );
        CHECK( t, sig_sum.ticks_executed < 3200uLL );
        CHECK_EQ( t, sig_sum.sleep_cycles_completed, 0u );
    }

    void test_check_lesson_and_secure_reader( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_chk_lesson_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        const std::string sha( 64u, 'a' );
        const std::string valid_text = build_valid_lesson_text( 1u, 0x1234abcdU, sha, 4u, 20u, "14", 2u );
        const std::filesystem::path valid_path = tmp_dir / "valid.lesson";
        {
            std::ofstream ofs( valid_path, std::ios::binary );
            ofs << valid_text;
        }
        std::string ok_line;
        CHECK( t, training::check_lesson_file( valid_path.string(), ok_line ).ok() );
        const std::string expected =
            "LESSON_OK seq=7 phase=1 base_generation=0 base_sha256=" + sha + " base_crc32c=1234abcd trials=2";
        CHECK_EQ( t, ok_line, expected );

        // Symlink must be rejected (O_NOFOLLOW -> ELOOP -> Errc::Invalid).
        const std::filesystem::path sym_path = tmp_dir / "link.lesson";
        std::filesystem::create_symlink( valid_path, sym_path, ec );
        std::string sentinel = "unchanged";
        CHECK_EQ( t, training::check_lesson_file( sym_path.string(), sentinel ).code(), Errc::Invalid );
        CHECK_EQ( t, sentinel, std::string( "unchanged" ) );

        // Oversize file (> 256 KiB) must be rejected without mutating output.
        const std::filesystem::path big_path = tmp_dir / "oversize.lesson";
        {
            std::ofstream ofs( big_path, std::ios::binary );
            const std::string chunk( 4096u, 'x' );
            for ( uint32_t i = 0u; i < 65u; ++i )
            {
                ofs << chunk;
            }
        }
        CHECK_EQ( t, training::check_lesson_file( big_path.string(), sentinel ).code(), Errc::Invalid );
        CHECK_EQ( t, sentinel, std::string( "unchanged" ) );

        std::filesystem::remove_all( tmp_dir, ec );
    }

    void check_phase1_preconditions_and_controls( TestRun& t,
                                                  const training::LessonHarnessRequest& base_req,
                                                  const training::Lesson& lesson,
                                                  const std::vector<uint8_t>& seed_bytes,
                                                  const uint32_t seed_crc,
                                                  const std::string& sha,
                                                  biocore::CpuNeonFp64Backend& backend,
                                                  core::AuditLog& audit_log,
                                                  light_ai::platform::AuditFileSink& sink )
    {
        training::LessonHarnessRequest req = base_req;
        training::LessonHarnessResult res {};
        req.base_sha256 = std::string( 64u, 'c' );
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, res ).code(),
                  Errc::Invalid );
        req.base_sha256 = sha;
        req.has_cli_crc32c = true;
        req.cli_crc32c = seed_crc ^ 1u;
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, res ).code(),
                  Errc::Invalid );
        req.has_cli_crc32c = false;

        training::Lesson bad_t3 {};
        const std::string bad_t3_txt = build_valid_lesson_text( 1u, seed_crc, sha, 100u, 120u, "14", 2u );
        CHECK( t, training::parse_lesson_v1( bad_t3_txt, bad_t3 ).ok() );
        CHECK_EQ( t, training::run_lesson_harness_session( req, bad_t3, seed_bytes, backend, &audit_log, nullptr, res ).code(),
                  Errc::Invalid );

        const std::array<training::TrialMode, 3> ctrl_modes {
            training::TrialMode::Zero,
            training::TrialMode::Gate0,
            training::TrialMode::Eval,
        };
        for ( const training::TrialMode m : ctrl_modes )
        {
            CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
            req.mode = m;
            training::LessonHarnessResult cres {};
            CHECK( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &sink, cres ).ok() );
            CHECK_EQ( t, cres.exit_code, 0 );
            CHECK_EQ( t, cres.sleep_cycles_completed, 0u );
            CHECK( t, !cres.candidate_written );
            CHECK_EQ( t, cres.trial_summary.w_curr_hash_after, cres.trial_summary.w_curr_hash_before );
            CHECK_EQ( t, audit_log.pending(), 0 );
        }
    }

    void check_phase1_learning_and_t13( TestRun& t,
                                        const training::LessonHarnessRequest& base_req,
                                        const training::Lesson& lesson,
                                        const std::vector<uint8_t>& seed_bytes,
                                        const uint32_t seed_crc,
                                        const std::string& sha,
                                        const std::filesystem::path& tmp_dir,
                                        biocore::CpuNeonFp64Backend& backend,
                                        core::AuditLog& audit_log,
                                        light_ai::platform::AuditFileSink& sink )
    {
        training::LessonHarnessRequest req = base_req;
        req.lesson_sha256 = sha;
        for ( const training::TrialMode m : { training::TrialMode::Lesson, training::TrialMode::Shuffled } )
        {
            CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
            req.mode = m;
            training::LessonHarnessResult lres {};
            CHECK( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &sink, lres ).ok() );
            CHECK_EQ( t, lres.exit_code, 0 );
            CHECK_EQ( t, lres.sleep_cycles_completed, 1u );
            CHECK( t, lres.candidate_written );
            CHECK( t, std::filesystem::exists( lres.candidate_path ) );
            const std::string expected_tag =
                ( m == training::TrialMode::Lesson ) ? "candidate_phase1_lesson_seq7_gen1.bion"
                                                     : "candidate_phase1_shuffled_seq7_gen1.bion";
            CHECK( t, lres.candidate_path.find( expected_tag ) != std::string::npos );
            CHECK( t, !std::filesystem::exists( tmp_dir / "slot_A.bion" ) );
            CHECK( t, !std::filesystem::exists( tmp_dir / "slot_B.bion" ) );
        }

        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        training::Lesson silent_lesson {};
        const std::string silent_txt = build_valid_lesson_text( 1u, seed_crc, sha, 4u, 20u, "0.1", 2u );
        CHECK( t, training::parse_lesson_v1( silent_txt, silent_lesson ).ok() );
        req.mode = training::TrialMode::Lesson;
        req.cfg.zero_hz_abort_sec = 0.101;
        training::LessonHarnessResult t13_res {};
        CHECK( t, !training::run_lesson_harness_session( req, silent_lesson, seed_bytes, backend, &audit_log, &sink, t13_res ).ok() );
        CHECK_EQ( t, t13_res.exit_code, training::kTrialExitLessonZeroWeightChange );
        CHECK_EQ( t, t13_res.sleep_cycles_completed, 0u );
        CHECK( t, !t13_res.candidate_written );
    }

    void check_phase1_signal_stop_and_audit_drop( TestRun& t,
                                                  const training::LessonHarnessRequest& base_req,
                                                  const training::Lesson& lesson,
                                                  const std::vector<uint8_t>& seed_bytes,
                                                  const std::string& aud_path,
                                                  biocore::CpuNeonFp64Backend& backend,
                                                  core::AuditLog& audit_log,
                                                  light_ai::platform::AuditFileSink& sink )
    {
        training::LessonHarnessRequest req = base_req;
        req.mode = training::TrialMode::Lesson;

        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const CountingStopCtx stop_ctx { 2u, 0u };
        const training::TrialStepHook hook { &stop_after_n_calls, &stop_ctx };
        training::LessonHarnessResult sig_res {};
        const Status sig_st =
            training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &sink, sig_res, &hook );
        CHECK_EQ( t, sig_st.code(), Errc::Lost );
        CHECK_EQ( t, sig_res.exit_code, training::kTrialExitSignalStop );
        CHECK_EQ( t, sig_res.sleep_cycles_completed, 0u );
        CHECK( t, !sig_res.candidate_written );
        CHECK_EQ( t, audit_log.pending(), 0 );
        CHECK( t, sink.close().ok() );
        CHECK( t, std::filesystem::file_size( aud_path ) >= 64u );

        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        core::AuditLog full_log;
        for ( uint32_t k = 0u; k < core::kAuditDefaultCap; ++k )
        {
            (void) full_log.record( core::AuditEventKind::TrainingReward, 1uLL, k, 0uLL, 0LL, 0u );
        }
        training::LessonHarnessResult drop_res {};
        const Status drop_st =
            training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &full_log, &sink, drop_res );
        CHECK_EQ( t, drop_st.code(), Errc::Failed );
        CHECK( t, !drop_res.candidate_written );
    }

    void test_phase1_lesson_harness_and_controls( TestRun& t )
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
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        training::TrainingConfig cfg {};
        cfg.phase = 1u;
        cfg.da_stdp_gate = 1u;
        cfg.target_ticks = 4000u;
        cfg.window_steps = 10u;
        cfg.zero_hz_abort_sec = 0.02;
        cfg.high_hz_abort_sec = 0.02;
        cfg.run_sleep_cycles = 1u;
        cfg.memory_reader = &fake_test_mem_ok;
        cfg.step_duration_ms_fn = &fake_test_step_ms_steady;
        core::AuditLog audit_log;
        training::TrainingSummary legacy_sum {};
        CHECK_EQ( t, training::run_training_session( cfg, backend, &audit_log, legacy_sum, 0uLL ).code(), Errc::Invalid );

        training::Lesson lesson {};
        const std::string ltxt = build_valid_lesson_text( 1u, seed_crc, sha, 4u, 20u, "14", 2u );
        CHECK( t, training::parse_lesson_v1( ltxt, lesson ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.mode = training::TrialMode::Zero;
        req.base_generation_id = 0uLL;
        req.base_sha256 = sha;
        req.candidate_dir = tmp_dir.string();

        const std::string aud_path = ( tmp_dir / "p1_audit.bin" ).string();
        light_ai::platform::AuditFileSink sink;
        uint64_t lseq = 0uLL;
        uint32_t lcrc = 0u;
        CHECK( t, sink.open( aud_path, lseq, lcrc ).ok() );

        check_phase1_preconditions_and_controls( t, req, lesson, seed_bytes, seed_crc, sha, backend, audit_log, sink );
        check_phase1_learning_and_t13( t, req, lesson, seed_bytes, seed_crc, sha, tmp_dir, backend, audit_log, sink );
        check_phase1_signal_stop_and_audit_drop( t, req, lesson, seed_bytes, aud_path, backend, audit_log, sink );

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
        CHECK_EQ( t, p0.rss_limit_bytes, training::kDefaultRssLimitBytes );
        CHECK( t, training::load_training_ini_file( cfg_dir + "phase1_retina.ini", p1 ).ok() );
        CHECK_EQ( t, p1.phase, 1u );
        CHECK_EQ( t, p1.da_stdp_gate, 1u );
        CHECK_EQ( t, p1.rss_limit_bytes, training::kDefaultRssLimitBytes );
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
    bool fake_rss_fail( uint64_t& /*out_bytes*/ ) noexcept { return false; }

    bool fake_rss_over_limit( uint64_t& out_bytes ) noexcept
    {
        out_bytes = training::kHardRssCeilingBytes + 4096uLL;
        return true;
    }

    core::ThermalSample fake_thermal_emergency() noexcept
    {
        core::ThermalSample s {};
        s.ts_mono_ns = 1000000000uLL;
        s.soc_c = 98.0f;
        return s;
    }

    void test_lesson_per_trial_hard_aborts( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );

        training::Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( build_valid_lesson_text( 1u, seed_crc, sha, 4u, 20u, "14", 2u ), lesson ).ok() );

        training::LessonHarnessRequest base_req {};
        base_req.cfg.phase = 1u;
        base_req.cfg.da_stdp_gate = 1u;
        base_req.cfg.target_ticks = 4000u;
        base_req.cfg.window_steps = 10u;
        base_req.cfg.zero_hz_abort_sec = 0.02;
        base_req.cfg.high_hz_abort_sec = 0.02;
        base_req.cfg.run_sleep_cycles = 1u;
        base_req.cfg.memory_reader = &fake_test_mem_ok;
        base_req.cfg.step_duration_ms_fn = &fake_test_step_ms_steady;
        base_req.mode = training::TrialMode::Eval;
        base_req.base_sha256 = sha;

        biocore::CpuNeonFp64Backend backend;

        // 1a. RSS read failure MUST abort (not return 0), even in Eval with null audit.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        training::LessonHarnessRequest req = base_req;
        req.rss_reader = &fake_rss_fail;
        training::LessonHarnessResult res {};
        const Status st_rss_fail =
            training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res );
        CHECK_EQ( t, st_rss_fail.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, res.abort_reason, training::AbortReason::RssLimit );

        // 1b. RSS limit exceeded aborts.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        req = base_req;
        req.rss_reader = &fake_rss_over_limit;
        const Status st_rss_hi =
            training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res );
        CHECK_EQ( t, st_rss_hi.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, res.abort_reason, training::AbortReason::RssLimit );

        // 1c. Thermal emergency aborts.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        req = base_req;
        req.thermal_reader = &fake_thermal_emergency;
        const Status st_th = training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res );
        CHECK_EQ( t, st_th.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, res.abort_reason, training::AbortReason::ThermalEmergency );

        // 1d. Weight saturation > INI limit aborts in lesson mode.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const uint32_t total_syn = backend.active_synapses();
        const uint32_t sat_n = ( total_syn / 5u ) + 1u;
        for ( uint32_t s = 0u; s < sat_n; ++s )
        {
            backend.debug_set_synapse_weight_raw( s, training::kSynapseSatHigh );
        }
        req = base_req;
        const Status st_sat = training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res );
        CHECK_EQ( t, st_sat.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, res.abort_reason, training::AbortReason::SynapseSaturation );

        // 1e. w_hot budget exceeded aborts.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        req = base_req;
        req.cfg.w_hot_limit_bytes = 1uLL;
        const Status st_whot = training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res );
        CHECK_EQ( t, st_whot.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, res.abort_reason, training::AbortReason::WHotBudget );
        CHECK( t, !res.trial_summary.trials.empty() );
        CHECK( t, res.trial_summary.trials[0].max_w_hot_bytes > 0uLL );
    }

    void test_lesson_preconditions_and_t10_audit( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );

        training::Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( build_valid_lesson_text( 1u, seed_crc, sha, 4u, 20u, "14", 2u ), lesson ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg.phase = 1u;
        req.cfg.da_stdp_gate = 1u;
        req.cfg.target_ticks = 4000u;
        req.cfg.window_steps = 10u;
        req.cfg.zero_hz_abort_sec = 0.02;
        req.cfg.high_hz_abort_sec = 0.02;
        req.cfg.run_sleep_cycles = 1u;
        req.cfg.memory_reader = &fake_test_mem_ok;
        req.cfg.step_duration_ms_fn = &fake_test_step_ms_steady;
        req.mode = training::TrialMode::Lesson;
        req.base_sha256 = sha;
        req.candidate_dir = ".";

        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink sink;
        training::LessonHarnessResult res {};

        // Item 2: uninitialized backend rejected.
        biocore::CpuNeonFp64Backend uninit_be;
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, uninit_be, &audit_log, &sink, res ).code(),
                  Errc::Invalid );

        // Item 2: sub-256-neuron backend rejected by production precondition.
        biocore::CpuNeonFp64Backend small_be;
        CHECK( t, small_be.init( biocore::BioBackendInitConfig { 64u, 64u, 64u } ).ok() );
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, small_be, &audit_log, &sink, res ).code(),
                  Errc::Invalid );

        biocore::CpuNeonFp64Backend backend;

        // Item 5: learning modes require BOTH audit_log and audit_sink (T10); Eval allows nullptr.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, &sink, res ).code(),
                  Errc::Invalid );
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, res ).code(),
                  Errc::Invalid );
        req.mode = training::TrialMode::Shuffled;
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, res ).code(),
                  Errc::Invalid );
        req.mode = training::TrialMode::Eval;
        CHECK( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res ).ok() );

        // Item 10: lesson_seq >= 2^32 rejected.
        training::Lesson hi_seq = lesson;
        hi_seq.header.lesson_seq = ( 1uLL << 32u );
        CHECK_EQ( t, training::run_lesson_harness_session( req, hi_seq, seed_bytes, backend, nullptr, nullptr, res ).code(),
                  Errc::Invalid );
    }

    void test_candidate_noreplace( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_train_059_nr_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        // Item 3: write_candidate_atomic MUST fail closed with EEXIST (Errc::Invalid) and NOT overwrite.
        const std::array<uint8_t, 4> payload_a { { 0x11u, 0x22u, 0x33u, 0x44u } };
        const std::array<uint8_t, 4> payload_b { { 0xAAu, 0xBBu, 0xCCu, 0xDDu } };
        std::string out_path;
        CHECK( t, training::write_candidate_atomic( tmp_dir.string(), "cand_once.bion", payload_a.data(), payload_a.size(),
                                                    out_path ).ok() );
        std::string out_path_dup;
        const Status dup_st = training::write_candidate_atomic( tmp_dir.string(), "cand_once.bion", payload_b.data(),
                                                                payload_b.size(), out_path_dup );
        CHECK_EQ( t, dup_st.code(), Errc::Invalid );
        std::vector<uint8_t> read_back;
        CHECK( t, core::read_file_bytes( out_path, read_back, 1u, 64u ).ok() );
        CHECK_EQ( t, read_back.size(), payload_a.size() );
        CHECK_EQ( t, read_back[0], payload_a[0] );

        std::filesystem::remove_all( tmp_dir, ec );
    }

    void check_audit_tail_kind( TestRun& t, const std::string& aud_path, const core::AuditEventKind expected )
    {
        std::vector<uint8_t> aud_bytes;
        CHECK( t, core::read_file_bytes( aud_path, aud_bytes, sizeof( core::AuditRecord ), 65536u ).ok() );
        core::AuditRecord last_rec {};
        std::memcpy( &last_rec, aud_bytes.data() + aud_bytes.size() - sizeof( core::AuditRecord ), sizeof( last_rec ) );
        CHECK_EQ( t, last_rec.kind, static_cast<uint16_t>( expected ) );
    }

    void test_generation_overflow_abort_audit( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_train_059_ovf_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        training::Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( build_valid_lesson_text( 1u, seed_crc, sha, 4u, 20u, "14", 2u ), lesson ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg.phase = 1u;
        req.cfg.da_stdp_gate = 1u;
        req.cfg.target_ticks = 4000u;
        req.cfg.window_steps = 10u;
        req.cfg.zero_hz_abort_sec = 0.02;
        req.cfg.high_hz_abort_sec = 0.02;
        req.cfg.run_sleep_cycles = 1u;
        req.cfg.memory_reader = &fake_test_mem_ok;
        req.cfg.step_duration_ms_fn = &fake_test_step_ms_steady;
        req.mode = training::TrialMode::Lesson;
        req.base_generation_id = std::numeric_limits<uint64_t>::max();
        req.base_sha256 = sha;
        req.candidate_dir = tmp_dir.string();

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const std::string ovf_aud = ( tmp_dir / "ovf_audit.bin" ).string();
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink sink;
        uint64_t lseq = 0uLL;
        uint32_t lcrc = 0u;
        CHECK( t, sink.open( ovf_aud, lseq, lcrc ).ok() );

        training::LessonHarnessResult res {};
        CHECK_EQ( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &sink, res ).code(),
                  Errc::Invalid );
        CHECK( t, !res.candidate_written );
        CHECK_EQ( t, audit_log.pending(), 0 );
        CHECK( t, sink.close().ok() );
        check_audit_tail_kind( t, ovf_aud, core::AuditEventKind::TrainingAbort );

        std::filesystem::remove_all( tmp_dir, ec );
    }

    void test_audit_before_candidate_order( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_train_059_ck_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        training::Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( build_valid_lesson_text( 1u, seed_crc, sha, 4u, 20u, "14", 2u ), lesson ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg.phase = 1u;
        req.cfg.da_stdp_gate = 1u;
        req.cfg.target_ticks = 4000u;
        req.cfg.window_steps = 10u;
        req.cfg.zero_hz_abort_sec = 0.02;
        req.cfg.high_hz_abort_sec = 0.02;
        req.cfg.run_sleep_cycles = 1u;
        req.cfg.memory_reader = &fake_test_mem_ok;
        req.cfg.step_duration_ms_fn = &fake_test_step_ms_steady;
        req.mode = training::TrialMode::Lesson;
        req.base_generation_id = 5uLL;
        req.base_sha256 = sha;
        req.candidate_dir = tmp_dir.string();

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink closed_sink;
        training::LessonHarnessResult fin_res {};
        std::vector<double> start_w_curr;
        training::snapshot_active_w_curr( backend, start_w_curr );
        CHECK( t, !training::io_detail::finalize_lesson_learning_session( req, lesson, start_w_curr, backend, &audit_log, &closed_sink,
                                                                          nullptr, fin_res ).ok() );
        CHECK( t, !fin_res.candidate_written );
        const std::string expected_name = training::build_lesson_candidate_filename( 1u, training::TrialMode::Lesson, 7uLL, 6uLL );
        CHECK( t, !std::filesystem::exists( tmp_dir / expected_name ) );

        std::filesystem::remove_all( tmp_dir, ec );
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
    test_check_lesson_and_secure_reader( t );
    test_phase1_lesson_harness_and_controls( t );
    test_lesson_per_trial_hard_aborts( t );
    test_lesson_preconditions_and_t10_audit( t );
    test_candidate_noreplace( t );
    test_generation_overflow_abort_audit( t );
    test_audit_before_candidate_order( t );
    test_training_ini_configs( t );
}
