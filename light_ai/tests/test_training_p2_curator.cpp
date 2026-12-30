// SPDX-License-Identifier: MIT
// tests/test_training_p2_curator.cpp
// Deterministic unit tests for PR-W3-01c (PR-TRAINING-P2-CURATOR):
// Phase 2 INI validation, Phase 2 session (gen-2 -> gen-3_curator.bion), .bion v15 r3
// cold-reboot 0-ULP parity (StateDigest, CuratorVoiceState, BgState, m_total_ref_mol),
// CuratorVoice anti-spam backoff ladder & monotonic re-anchoring across reboot,
// BioEngine SleepConsolidation abort (Errc::Timeout + 0-ULP unchanged state),
// per-channel BG credit assignment without cross-channel lock-in, and Hard Abort rollback.

#include <unistd.h>

#include <cstdlib>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "biocore/gen0_seed.hpp"
#include "biocore/retina_y8.hpp"
#include "check.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "platform/audit_file_sink.hpp"
#include "training/lesson_format.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"

namespace
{
    class ScopedTempDir
    {
    public:
        explicit ScopedTempDir( const char* const tag )
        {
            std::string tmpl = std::string( "/tmp/light_ai_" ) + tag + "_XXXXXX";
            if ( ::mkdtemp( tmpl.data() ) != nullptr )
            {
                path_ = tmpl;
            }
        }
        ~ScopedTempDir()
        {
            if ( !path_.empty() )
            {
                std::error_code ec;
                std::filesystem::remove_all( path_, ec );
            }
        }
        ScopedTempDir( const ScopedTempDir& ) = delete;
        ScopedTempDir& operator=( const ScopedTempDir& ) = delete;
        const std::string& path() const noexcept { return path_; }

    private:
        std::string path_;
    };

    std::string hex_u32_p2( const uint32_t v )
    {
        constexpr std::string_view hex_digits = "0123456789abcdef";
        std::string out( 8u, '0' );
        for ( std::size_t i = 0u; i < 8u; ++i )
        {
            out[7u - i] = hex_digits[( v >> ( i * 4u ) ) & 0xFu];
        }
        return out;
    }

    training::Lesson make_phase2_lesson( TestRun& t, const uint32_t base_crc, const std::string& sha, const char* const stim_na_str )
    {
        std::string body = "H,format,1\nH,lesson_seq,9\nH,phase,2\nH,base_generation,2\n";
        body += "H,base_sha256," + sha + "\n";
        body += "H,base_crc32c," + hex_u32_p2( base_crc ) + "\n";
        body += "H,seed,99\nH,da_abs_q16,16384\nH,margin_spikes,1\nH,stim_ticks,200\nH,resp_begin,0\nH,resp_end,200\nH,trial_ticks,220\n";
        body += "R,0,2\nR,1,6\nB,2,6\nB,6,6\n";
        body += "P,0,0," + std::string( stim_na_str ) + "\n";
        body += "P,1,4," + std::string( stim_na_str ) + "\n";
        body += "T,0,0,0\nT,1,1,1\n";
        const uint32_t crc = core::crc32c( body.data(), body.size() );
        body += "E,21," + hex_u32_p2( crc ) + "\n";
        training::Lesson out {};
        CHECK( t, training::parse_lesson_v1( body, out ).ok() );
        return out;
    }

    biocore::CpuNeonFp64Backend make_seeded_backend( TestRun& t, std::vector<uint8_t>& out_seed_bytes )
    {
        biocore::CpuNeonFp64Backend backend;
        biocore::Gen0SeedConfig scfg {};
        scfg.seed = 42uLL;
        scfg.timestamp_utc_ns = 1000000uLL;
        biocore::Gen0SeedResult ssum {};
        const Status sst = biocore::build_gen0_seed_bion( scfg, out_seed_bytes, ssum );
        CHECK( t, sst.ok() );
        CHECK( t, backend.import_bion_v15( out_seed_bytes.data(), out_seed_bytes.size() ).ok() );
        return backend;
    }

    bool fake_p2_mem_ok( uint64_t& out_bytes, const void* /*ctx*/ ) noexcept
    {
        out_bytes = 64uLL * 1024uLL * 1024uLL;
        return true;
    }

    double fake_p2_step_ms_steady( const uint32_t /*step_idx*/, const void* /*ctx*/ ) noexcept
    {
        return 0.1;
    }

    double fake_p2_step_ms_high_jitter( const uint32_t step_idx, const void* /*ctx*/ ) noexcept
    {
        return ( ( step_idx % 10u ) == 9u ) ? 3.5 : 0.1;
    }

    training::TrainingConfig make_fast_phase2_cfg() noexcept
    {
        training::TrainingConfig cfg {};
        cfg.memory_reader = &fake_p2_mem_ok;
        cfg.step_duration_ms_fn = &fake_p2_step_ms_steady;
        cfg.phase = 2u;
        cfg.target_ticks = 4000u;
        cfg.dt_ms = 0.05;
        cfg.fused_k = 10u;
        cfg.da_stdp_gate = 1u;
        cfg.runtime_stochastic_enabled = 0u;
        cfg.run_sleep_cycles = 1u;
        cfg.allow_neurogenesis = 0u;
        cfg.bias_current_na = 12.0;
        cfg.pulse_active_steps = 10u;
        cfg.pulse_period_steps = 100u;
        cfg.pulse_subset_stride = 4u;
        cfg.window_steps = 10u;
        cfg.zero_hz_abort_sec = 0.02;
        cfg.high_hz_abort_sec = 0.02;
        return cfg;
    }

    void check_phase2_ini_validation( TestRun& t )
    {
        const std::string ini_path = std::string( LIGHT_AI_TEST_DATA_DIR ) + "/../../config/training/phase2_curator.ini";
        training::TrainingConfig cfg {};
        CHECK( t, training::load_training_ini_file( ini_path, cfg ).ok() );
        CHECK( t, cfg.phase == 2u );
        CHECK( t, cfg.da_stdp_gate == 1u );
        CHECK( t, cfg.runtime_stochastic_enabled == 0u );
        CHECK( t, cfg.allow_neurogenesis == 0u );
        CHECK( t, cfg.run_sleep_cycles >= 1u );
        CHECK( t, cfg.ion_drift_limit <= training::kHardIonDriftCeiling );
        CHECK( t, cfg.rss_limit_bytes == training::kDefaultRssLimitBytes );
        CHECK( t, cfg.bias_current_na < 8.0 );

        // Fail-closed ceiling check above kMaxTrainingPhase (7).
        training::TrainingConfig bad = cfg;
        bad.phase = training::kMaxTrainingPhase + 1u;
        CHECK( t, !training::validate_training_config( bad ).ok() );

        // Phases 3..6 require DA-STDP enabled and sleep >= 1.
        for ( uint32_t ph = 3u; ph <= 6u; ++ph )
        {
            training::TrainingConfig ok_ph = cfg;
            ok_ph.phase = ph;
            CHECK( t, training::validate_training_config( ok_ph ).ok() );
            training::TrainingConfig bad_ph = ok_ph;
            bad_ph.da_stdp_gate = 0u;
            CHECK( t, !training::validate_training_config( bad_ph ).ok() );
        }

        // Phase 7 (locked production) requires da_stdp_gate == 0.
        training::TrainingConfig p7_bad = cfg;
        p7_bad.phase = training::kMaxTrainingPhase;
        p7_bad.da_stdp_gate = 1u;
        CHECK( t, !training::validate_training_config( p7_bad ).ok() );
        training::TrainingConfig p7_ok = p7_bad;
        p7_ok.da_stdp_gate = 0u;
        CHECK( t, training::validate_training_config( p7_ok ).ok() );

        // Fail-closed rejections for Phase 2 invariants.

        bad = cfg;
        bad.da_stdp_gate = 0u;
        CHECK( t, !training::validate_training_config( bad ).ok() );

        bad = cfg;
        bad.run_sleep_cycles = 0u;
        CHECK( t, !training::validate_training_config( bad ).ok() );

        bad = cfg;
        bad.allow_neurogenesis = 1u;
        CHECK( t, !training::validate_training_config( bad ).ok() );

        bad = cfg;
        bad.runtime_stochastic_enabled = 1u;
        CHECK( t, !training::validate_training_config( bad ).ok() );

        bad = cfg;
        bad.ion_drift_limit = 2.0e-9;
        CHECK( t, !training::validate_training_config( bad ).ok() );

        // Reject non-ASCII INI text without mutating caller output.
        const training::TrainingConfig sentinel = cfg;
        training::TrainingConfig out = sentinel;
        const std::string bad_ascii = "[training]\nphase = 2\n# \xC3\xA9\n";
        CHECK( t, !training::parse_training_ini( bad_ascii, out ).ok() );
        CHECK( t, out.phase == sentinel.phase );
    }

    void verify_phase2_cold_reboot_parity( TestRun& t, biocore::CpuNeonFp64Backend& backend )
    {
        std::vector<uint8_t> gen3_bytes;
        CHECK( t, backend.export_bion_v15( 3uLL, 9000000000uLL, gen3_bytes ).ok() );
        const biocore::StateDigest before_digest = backend.compute_state_digest();
        const biocore::CuratorVoiceState before_cur = backend.curator().state();
        const biocore::BgState before_bg = backend.bg_state();

        biocore::CpuNeonFp64Backend rebooted;
        biocore::BioBackendInitConfig rcfg {};
        rcfg.active_neurons = 256u;
        rcfg.active_compartments = 768u;
        rcfg.active_synapses = 1024u;
        rcfg.retina_width = 160u;
        rcfg.retina_height = 120u;
        rcfg.retina_stride_bytes = 160u;
        CHECK( t, rebooted.init( rcfg ).ok() );
        CHECK( t, rebooted.import_bion_v15( gen3_bytes.data(), gen3_bytes.size() ).ok() );

        const biocore::StateDigest after_digest = rebooted.compute_state_digest();
        CHECK( t, after_digest.fnv1a_64 == before_digest.fnv1a_64 );
        CHECK( t, after_digest.crc32c == before_digest.crc32c );
        CHECK( t, std::memcmp( &rebooted.curator().state(), &before_cur, sizeof( before_cur ) ) == 0 );
        CHECK( t, std::memcmp( &rebooted.bg_state(), &before_bg, sizeof( before_bg ) ) == 0 );
        for ( std::size_t ion = 0u; ion < biocore::kIonCount; ++ion )
        {
            CHECK( t, rebooted.get_m_total_ref_mol( ion ) == backend.get_m_total_ref_mol( ion ) );
        }

        bion::HeaderV15 legacy_hdr {};
        legacy_hdr.struct_schema_hash = biocore::schema_fnv1a_64( "biocore/v15/r2:legacy" );
        const Status compat = bion::validate_schema_compatibility( legacy_hdr, biocore::kBioCoreSchemaHashV15 );
        CHECK( t, !compat.ok() );
        CHECK( t, compat.code() == Errc::Unsupported );
    }

    void check_phase2_session_and_bion_v15_r3_reboot( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::CpuNeonFp64Backend backend = make_seeded_backend( t, seed_bytes );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );

        const training::TrainingConfig cfg = make_fast_phase2_cfg();
        core::AuditLog audit_log;
        // Legacy Phase 2 run_training_session without lesson must fail closed.
        training::TrainingSummary legacy_sum {};
        CHECK_EQ( t, training::run_training_session( cfg, backend, &audit_log, legacy_sum, 2uLL ).code(), Errc::Invalid );

        const training::Lesson lesson = make_phase2_lesson( t, seed_crc, sha, "14" );
        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.base_generation_id = 2uLL;
        req.base_sha256 = sha;

        // T17: Phase 2 forbids all modes except eval.
        for ( const training::TrialMode forbidden :
              { training::TrialMode::Lesson, training::TrialMode::Shuffled, training::TrialMode::Zero,
                training::TrialMode::Gate0 } )
        {
            req.mode = forbidden;
            training::LessonHarnessResult bad_res {};
            CHECK_EQ( t,
                      training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, bad_res ).code(),
                      Errc::Invalid );
        }

        // Phase 2 eval mode succeeds, skips sleep, writes no candidate, and preserves weights & channels 2..4.
        req.mode = training::TrialMode::Eval;
        training::LessonHarnessResult eval_res {};
        CHECK( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, eval_res ).ok() );
        CHECK_EQ( t, eval_res.exit_code, 0 );
        CHECK_EQ( t, eval_res.sleep_cycles_completed, 0u );
        CHECK( t, !eval_res.candidate_written );
        CHECK_EQ( t, eval_res.trial_summary.trials_executed, 2u );
        CHECK_EQ( t, eval_res.trial_summary.w_curr_hash_after, eval_res.trial_summary.w_curr_hash_before );
        CHECK_EQ( t, eval_res.trial_summary.w_late_hash_after, eval_res.trial_summary.w_late_hash_before );
        CHECK( t, eval_res.trial_summary.max_ion_drift <= training::kHardIonDriftCeiling );
        CHECK( t, backend.bg_state().go[2] == 0.0 );
        CHECK( t, backend.bg_state().go[3] == 0.0 );
        CHECK( t, backend.bg_state().go[4] == 0.0 );
        CHECK( t, backend.motor_slice_locked() );
        CHECK( t, training::verify_curator_state_bounds( backend.curator() ) );
        CHECK( t, training::verify_bg_state_bounds( backend.bg_state() ) );
        CHECK( t, training::verify_grn_matrix_bounds( backend ) );

        verify_phase2_cold_reboot_parity( t, backend );
    }

    void check_curator_backoff_caps_and_reboot_reanchor( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend;
        biocore::Gen0SeedConfig scfg {};
        scfg.seed = 43uLL;
        scfg.timestamp_utc_ns = 2000000uLL;
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult ssum {};
        CHECK( t, biocore::build_gen0_seed_bion( scfg, seed_bytes, ssum ).ok() );
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        biocore::CuratorInputs in {};
        in.now_ns = 100uLL * biocore::kNsPerSec;
        in.person_present = true;
        in.wants_proactive_speak = true;
        in.is_curiosity_candidate = true;
        in.vad_silence_ns = backend.curator().config().min_vad_silence_ns;
        in.person_absence_before_return_ns = backend.curator().config().min_return_absence_ns;

        const ipc::CuratorDirectivePayload d0 = backend.curator().evaluate( in, 0.5 );
        CHECK( t, d0.directive == static_cast<uint8_t>( ipc::ActionDirective::SpeakInitiate ) );
        CHECK( t, backend.curator().state().hourly_count == 1u );
        CHECK( t, backend.curator().state().daily_curiosity_count == 1u );

        // Initial proactive initiation arms stage-0 cooldown (5m); ignored replies escalate 5m -> 15m -> 45m.
        CHECK( t, backend.curator().state().backoff_stage == 0u );
        CHECK( t, backend.curator().state().cooldown_remaining_ns == biocore::kCuratorBackoffStageNs[0] );

        backend.curator().on_proactive_ignored();
        CHECK( t, backend.curator().state().backoff_stage == 1u );
        CHECK( t, backend.curator().state().cooldown_remaining_ns == biocore::kCuratorBackoffStageNs[1] );

        backend.curator().on_proactive_ignored();
        CHECK( t, backend.curator().state().backoff_stage == 2u );
        CHECK( t, backend.curator().state().cooldown_remaining_ns == biocore::kCuratorBackoffStageNs[2] );

        // Persist across simulated cold reboot where CLOCK_MONOTONIC resets to near zero.
        std::vector<uint8_t> saved;
        CHECK( t, backend.export_bion_v15( 4uLL, 3000000uLL, saved ).ok() );
        biocore::CpuNeonFp64Backend rebooted;
        CHECK( t, rebooted.import_bion_v15( saved.data(), saved.size() ).ok() );
        CHECK( t, rebooted.curator().state().backoff_stage == 2u );
        CHECK( t, rebooted.curator().state().cooldown_remaining_ns == biocore::kCuratorBackoffStageNs[2] );
        CHECK( t, rebooted.curator().state().hourly_count == 1u );
        CHECK( t, rebooted.curator().state().daily_curiosity_count == 1u );

        // Monotonic clock reset to 1000 ns after reboot: cooldown must still block initiation.
        in.now_ns = 1000uLL;
        const ipc::CuratorDirectivePayload d1 = rebooted.curator().evaluate( in, 0.5 );
        CHECK( t, d1.directive != static_cast<uint8_t>( ipc::ActionDirective::SpeakInitiate ) );
        CHECK( t, rebooted.curator().state().cooldown_remaining_ns > 0uLL );

        // Real human reply resets backoff stage and clears cooldown.
        rebooted.curator().on_human_replied();
        CHECK( t, rebooted.curator().state().backoff_stage == 0u );
        CHECK( t, rebooted.curator().state().cooldown_remaining_ns == 0uLL );
    }

    void abort_during_rebuild_hook( const biocore::SleepPhase phase, void* const ctx ) noexcept
    {
        if ( ( phase == biocore::SleepPhase::kRebuilding ) && ( ctx != nullptr ) )
        {
            static_cast<biocore::BioEngine*>( ctx )->request_abort();
        }
    }

    void check_sleep_abort_zero_ulp_parity( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend;
        biocore::Gen0SeedConfig scfg {};
        scfg.seed = 44uLL;
        scfg.timestamp_utc_ns = 4000000uLL;
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult ssum {};
        CHECK( t, biocore::build_gen0_seed_bion( scfg, seed_bytes, ssum ).ok() );
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        biocore::BioEngine engine;
        CHECK( t, engine.init( backend, static_cast<uint16_t>( backend.active_neurons() ),
                               static_cast<uint16_t>( backend.active_compartments() ),
                               static_cast<uint16_t>( backend.active_synapses() ) )
                      .ok() );
        engine.set_phase_hook( &abort_during_rebuild_hook, &engine );

        const biocore::StateDigest before_digest = backend.compute_state_digest();
        const biocore::CuratorVoiceState before_cur = backend.curator().state();
        const biocore::BgState before_bg = backend.bg_state();

        const Status slst = engine.run_sleep_consolidation();
        CHECK( t, !slst.ok() );
        CHECK( t, slst.code() == Errc::Timeout );

        const biocore::StateDigest after_digest = backend.compute_state_digest();
        CHECK( t, after_digest.fnv1a_64 == before_digest.fnv1a_64 );
        CHECK( t, after_digest.crc32c == before_digest.crc32c );
        CHECK( t, std::memcmp( &backend.curator().state(), &before_cur, sizeof( before_cur ) ) == 0 );
        CHECK( t, std::memcmp( &backend.bg_state(), &before_bg, sizeof( before_bg ) ) == 0 );
    }

    void check_per_channel_bg_credit_and_fail_closed( TestRun& t )
    {
        biocore::BgState bg {};
        for ( uint32_t i = 0u; i < 9u; ++i )
        {
            biocore::bg_update_channel( bg, 1u, 1.0 );
        }
        CHECK( t, bg.go[1] > bg.conflict_threshold );
        for ( std::size_t ch = 0u; ch < biocore::kBgChannelCount; ++ch )
        {
            if ( ch != 1u )
            {
                CHECK( t, bg.go[ch] < bg.conflict_threshold );
            }
        }
        CHECK( t, biocore::select_action( bg ) != core::BgActionDirective::kQuietWatch );

        // Eligibility vector updates only eligible channels.
        biocore::BgState bg2 {};
        const std::array<double, biocore::kBgChannelCount> elig { 0.0, 0.0, 1.0, 0.5, 0.0 };
        biocore::bg_update_eligible( bg2, elig, 0.8 );
        CHECK( t, bg2.go[0] == 0.0 );
        CHECK( t, bg2.go[1] == 0.0 );
        CHECK( t, bg2.go[2] > bg2.go[3] );
        CHECK( t, bg2.go[3] > 0.0 );
        CHECK( t, bg2.go[4] == 0.0 );

        // Fail-closed zero mutation on invalid channel, NaN RPE, +Inf eligibility, negative eligibility.
        const biocore::BgState snap = bg2;
        biocore::bg_update_channel( bg2, biocore::kBgChannelCount, 0.5 );
        CHECK( t, std::memcmp( &bg2, &snap, sizeof( snap ) ) == 0 );

        biocore::bg_update_channel( bg2, 0u, std::numeric_limits<double>::quiet_NaN() );
        CHECK( t, std::memcmp( &bg2, &snap, sizeof( snap ) ) == 0 );

        const std::array<double, biocore::kBgChannelCount> neg_elig { -0.1, 0.0, 0.0, 0.0, 0.0 };
        biocore::bg_update_eligible( bg2, neg_elig, 0.5 );
        CHECK( t, std::memcmp( &bg2, &snap, sizeof( snap ) ) == 0 );

        const std::array<double, biocore::kBgChannelCount> inf_elig {
                std::numeric_limits<double>::infinity(), 0.0, 0.0, 0.0, 0.0
        };
        biocore::bg_update_eligible( bg2, inf_elig, 0.5 );
        CHECK( t, std::memcmp( &bg2, &snap, sizeof( snap ) ) == 0 );
    }

    void check_phase2_hard_abort_rollback( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::CpuNeonFp64Backend backend = make_seeded_backend( t, seed_bytes );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );

        const biocore::CuratorVoiceState pinned_cur = backend.curator().state();
        const biocore::BgState pinned_bg = backend.bg_state();

        // Force governor ZeroHzAbort in Phase 2 eval mode via sub-threshold stimulus and short zero_hz_abort_sec.
        training::TrainingConfig cfg = make_fast_phase2_cfg();
        cfg.zero_hz_abort_sec = 0.005;
        cfg.window_steps = 10u;

        const training::Lesson silent_lesson = make_phase2_lesson( t, seed_crc, sha, "0.1" );
        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.mode = training::TrialMode::Eval;
        req.base_generation_id = 2uLL;
        req.base_sha256 = sha;

        core::AuditLog audit_log;
        training::LessonHarnessResult res {};
        const Status sst = training::run_lesson_harness_session( req, silent_lesson, seed_bytes, backend, &audit_log, nullptr, res );
        CHECK( t, !sst.ok() );
        CHECK_EQ( t, res.exit_code, training::kTrialExitGovernorAbort );
        CHECK_EQ( t, res.trial_summary.outcome, training::TrialSessionStatus::GovernorZeroHzAbort );
        CHECK_EQ( t, res.sleep_cycles_completed, 0u );
        CHECK( t, !res.candidate_written );
        CHECK_EQ( t, res.trial_summary.w_curr_hash_after, res.trial_summary.w_curr_hash_before );
        CHECK( t, audit_log.pending() >= 1 );
        CHECK( t, std::memcmp( &backend.curator().state(), &pinned_cur, sizeof( pinned_cur ) ) == 0 );
        CHECK( t, std::memcmp( &backend.bg_state(), &pinned_bg, sizeof( pinned_bg ) ) == 0 );
    }

    core::ThermalSample read_critical_thermal_for_test() noexcept
    {
        return core::ThermalSample { 1000uLL, 95.0f, 95.0f, 95.0f, 95.0f, 95.0f };
    }

    struct IonFaultHookCtx
    {
        biocore::CpuNeonFp64Backend* backend = nullptr;
        uint32_t* calls = nullptr;
        bool* injected = nullptr;
    };

    bool inject_ion_fault_on_step( const void* const ctx_void ) noexcept
    {
        const auto* const fctx = static_cast<const IonFaultHookCtx*>( ctx_void );
        if ( ( fctx != nullptr ) && ( fctx->backend != nullptr ) && ( fctx->calls != nullptr ) &&
             ( fctx->injected != nullptr ) )
        {
            const uint32_t call_idx = *fctx->calls;
            *fctx->calls = call_idx + 1u;
            if ( ( call_idx == 1u ) && !*fctx->injected )
            {
                fctx->backend->debug_perturb_ion( 0u, 0u, 1.0e-3 );
                *fctx->injected = true;
            }
        }
        return false;
    }

    void check_lesson_harness_ion_drift_abort( TestRun& t )
    {
        std::vector<uint8_t> ion_seed;
        biocore::CpuNeonFp64Backend ion_backend = make_seeded_backend( t, ion_seed );
        const uint32_t ion_crc = core::crc32c( ion_seed.data(), ion_seed.size() );
        const std::string sha = core::sha256_bytes_hex( ion_seed.data(), ion_seed.size() );
        const training::Lesson ion_lesson = make_phase2_lesson( t, ion_crc, sha, "12.0" );

        uint32_t hook_calls = 0u;
        bool injected = false;
        const IonFaultHookCtx fault_ctx { &ion_backend, &hook_calls, &injected };
        const training::TrialStepHook fault_hook { &inject_ion_fault_on_step, &fault_ctx };

        training::LessonHarnessRequest ion_req {};
        ion_req.cfg = make_fast_phase2_cfg();
        ion_req.mode = training::TrialMode::Eval;
        ion_req.base_generation_id = 2uLL;
        ion_req.base_sha256 = sha;

        core::AuditLog ion_audit;
        training::LessonHarnessResult ion_res {};
        const Status ion_st = training::run_lesson_harness_session(
            ion_req, ion_lesson, ion_seed, ion_backend, &ion_audit, nullptr, ion_res, &fault_hook );
        CHECK( t, injected );
        CHECK( t, !ion_st.ok() );
        CHECK_EQ( t, ion_res.exit_code, training::kTrialExitInvariantAbort );
        CHECK_EQ( t, ion_res.trial_summary.outcome, training::TrialSessionStatus::IonDriftAbort );
        CHECK_EQ( t, ion_res.abort_reason, training::AbortReason::IonDrift );
        CHECK( t, !ion_res.candidate_written );
        CHECK( t, ion_audit.pending() >= 2 );
    }

    void check_lesson_harness_thermal_hard_abort( TestRun& t )
    {
        std::vector<uint8_t> th_seed;
        biocore::CpuNeonFp64Backend th_backend = make_seeded_backend( t, th_seed );
        const uint32_t th_crc = core::crc32c( th_seed.data(), th_seed.size() );
        const std::string sha = core::sha256_bytes_hex( th_seed.data(), th_seed.size() );
        const training::Lesson th_lesson = make_phase2_lesson( t, th_crc, sha, "12.0" );

        training::LessonHarnessRequest th_req {};
        th_req.cfg = make_fast_phase2_cfg();
        th_req.mode = training::TrialMode::Eval;
        th_req.base_generation_id = 2uLL;
        th_req.base_sha256 = sha;
        th_req.thermal_reader = &read_critical_thermal_for_test;

        core::AuditLog th_audit;
        training::LessonHarnessResult th_res {};
        const Status th_st = training::run_lesson_harness_session(
            th_req, th_lesson, th_seed, th_backend, &th_audit, nullptr, th_res );
        CHECK( t, !th_st.ok() );
        CHECK_EQ( t, th_st.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, th_res.exit_code, training::kTrialExitError );
        CHECK_EQ( t, th_res.trial_summary.outcome, training::TrialSessionStatus::HardAbort );
        CHECK_EQ( t, th_res.abort_reason, training::AbortReason::ThermalEmergency );
        CHECK( t, !th_res.candidate_written );
        CHECK( t, th_audit.pending() >= 2 );
    }

    struct AuditCloseHookCtx
    {
        light_ai::platform::AuditFileSink* sink = nullptr;
        bool* closed = nullptr;
    };

    bool close_audit_sink_on_step( const void* const ctx_void ) noexcept
    {
        const auto* const actx = static_cast<const AuditCloseHookCtx*>( ctx_void );
        if ( ( actx != nullptr ) && ( actx->sink != nullptr ) && ( actx->closed != nullptr ) && !*actx->closed )
        {
            const Status cst = actx->sink->close();
            *actx->closed = cst.ok();
        }
        return false;
    }

    void check_lesson_harness_audit_write_failed( TestRun& t )
    {
        std::vector<uint8_t> aud_seed;
        biocore::CpuNeonFp64Backend aud_backend = make_seeded_backend( t, aud_seed );
        const uint32_t aud_crc = core::crc32c( aud_seed.data(), aud_seed.size() );
        const std::string sha = core::sha256_bytes_hex( aud_seed.data(), aud_seed.size() );
        const training::Lesson aud_lesson = make_phase2_lesson( t, aud_crc, sha, "12.0" );

        const ScopedTempDir tmp( "p2_audit_fail" );
        CHECK( t, !tmp.path().empty() );
        light_ai::platform::AuditFileSink sink;
        uint64_t last_seq = 0uLL;
        uint32_t last_crc = 0u;
        CHECK( t, sink.open( tmp.path() + "/audit.bin", last_seq, last_crc ).ok() );

        bool sink_closed = false;
        const AuditCloseHookCtx close_ctx { &sink, &sink_closed };
        const training::TrialStepHook close_hook { &close_audit_sink_on_step, &close_ctx };

        training::LessonHarnessRequest aud_req {};
        aud_req.cfg = make_fast_phase2_cfg();
        aud_req.mode = training::TrialMode::Eval;
        aud_req.base_generation_id = 2uLL;
        aud_req.base_sha256 = sha;

        core::AuditLog aud_log;
        training::LessonHarnessResult aud_res {};
        const Status aud_st = training::run_lesson_harness_session(
            aud_req, aud_lesson, aud_seed, aud_backend, &aud_log, &sink, aud_res, &close_hook );
        CHECK( t, sink_closed );
        CHECK( t, !aud_st.ok() );
        CHECK( t, aud_st.code() != Errc::BlowUpDetected );
        CHECK_EQ( t, aud_res.exit_code, training::kTrialExitError );
        CHECK_EQ( t, aud_res.trial_summary.outcome, training::TrialSessionStatus::AuditWriteFailed );
        CHECK_EQ( t, aud_res.abort_reason, training::AbortReason::None );
        CHECK( t, !aud_res.candidate_written );
    }

    void check_lesson_harness_rt_jitter_abort( TestRun& t )
    {
        std::vector<uint8_t> jit_seed;
        biocore::CpuNeonFp64Backend jit_backend = make_seeded_backend( t, jit_seed );
        const uint32_t jit_crc = core::crc32c( jit_seed.data(), jit_seed.size() );
        const std::string sha = core::sha256_bytes_hex( jit_seed.data(), jit_seed.size() );
        const training::Lesson jit_lesson = make_phase2_lesson( t, jit_crc, sha, "12.0" );

        training::LessonHarnessRequest jit_req {};
        jit_req.cfg = make_fast_phase2_cfg();
        jit_req.cfg.step_duration_ms_fn = &fake_p2_step_ms_high_jitter;
        jit_req.mode = training::TrialMode::Eval;
        jit_req.base_generation_id = 2uLL;
        jit_req.base_sha256 = sha;

        core::AuditLog jit_audit;
        training::LessonHarnessResult jit_res {};
        const Status jit_st = training::run_lesson_harness_session(
            jit_req, jit_lesson, jit_seed, jit_backend, &jit_audit, nullptr, jit_res );
        CHECK( t, !jit_st.ok() );
        CHECK_EQ( t, jit_st.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, jit_res.exit_code, training::kTrialExitError );
        CHECK_EQ( t, jit_res.trial_summary.outcome, training::TrialSessionStatus::HardAbort );
        CHECK_EQ( t, jit_res.abort_reason, training::AbortReason::RtJitter );
        CHECK_EQ( t, jit_res.trial_summary.trials_executed, 1u );
        CHECK( t, !jit_res.candidate_written );
    }
}  // namespace

void test_training_p2_curator( TestRun& t )
{
    check_phase2_ini_validation( t );
    check_phase2_session_and_bion_v15_r3_reboot( t );
    check_curator_backoff_caps_and_reboot_reanchor( t );
    check_sleep_abort_zero_ulp_parity( t );
    check_per_channel_bg_credit_and_fail_closed( t );
    check_phase2_hard_abort_rollback( t );
    check_lesson_harness_ion_drift_abort( t );
    check_lesson_harness_thermal_hard_abort( t );
    check_lesson_harness_audit_write_failed( t );
    check_lesson_harness_rt_jitter_abort( t );
}
