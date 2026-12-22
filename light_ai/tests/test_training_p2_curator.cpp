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
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "biocore/gen0_seed.hpp"
#include "biocore/retina_y8.hpp"
#include "check.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "suites.hpp"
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

    biocore::CpuNeonFp64Backend make_seeded_backend( TestRun& t,
                                                     biocore::BionAbWriter& writer,
                                                     std::vector<uint8_t>& out_seed_bytes )
    {
        biocore::CpuNeonFp64Backend backend;
        biocore::Gen0SeedConfig scfg {};
        scfg.seed = 42uLL;
        scfg.timestamp_utc_ns = 1000000uLL;
        biocore::Gen0SeedResult ssum {};
        const Status sst = biocore::build_gen0_seed_bion( scfg, out_seed_bytes, ssum );
        CHECK( t, sst.ok() );
        CHECK( t, backend.import_bion_v15( out_seed_bytes.data(), out_seed_bytes.size() ).ok() );
        CHECK( t, writer.arm_fresh_state().ok() );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK( t, writer.write_next_slot( out_seed_bytes.data(), out_seed_bytes.size(), slot ).ok() );
        return backend;
    }

    training::TrainingConfig make_fast_phase2_cfg() noexcept
    {
        training::TrainingConfig cfg {};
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
        cfg.window_steps = 100u;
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
        CHECK( t, cfg.rss_limit_bytes == training::kHardRssCeilingBytes );
        CHECK( t, cfg.bias_current_na < 8.0 );

        // Fail-closed rejections for Phase 2 invariants.
        training::TrainingConfig bad = cfg;
        bad.phase = 3u;
        CHECK( t, !training::validate_training_config( bad ).ok() );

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

    void check_phase2_session_and_bion_v15_r3_reboot( TestRun& t )
    {
        const ScopedTempDir tmp_dir( "p2_session" );
        const std::string& ab_dir = tmp_dir.path();
        CHECK( t, !ab_dir.empty() );
        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = ab_dir;
        ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        biocore::BionAbWriter writer( ab_cfg );
        std::vector<uint8_t> seed_bytes;
        biocore::CpuNeonFp64Backend backend = make_seeded_backend( t, writer, seed_bytes );

        const training::TrainingConfig cfg = make_fast_phase2_cfg();
        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        const Status sst = training::run_training_session( cfg, backend, writer, ab_dir, &audit_log, summary );
        CHECK( t, sst.ok() );
        CHECK( t, summary.abort_reason == training::AbortReason::None );
        CHECK( t, !summary.rolled_back );
        CHECK( t, summary.ticks_executed == cfg.target_ticks );
        CHECK( t, summary.sleep_cycles_completed == cfg.run_sleep_cycles );
        CHECK( t, summary.max_ion_drift <= training::kHardIonDriftCeiling );
        CHECK( t, summary.curator_initiations >= 2u );
        CHECK( t, summary.curator_ignored >= 1u );
        CHECK( t, summary.curator_replies >= 1u );
        CHECK( t, summary.curator_gate_blocks >= 1u );
        CHECK( t, summary.bg_updates >= 18u );
        CHECK( t, summary.bg_conflict_brakes >= 1u );
        // Channels 2..4 were never targeted and must remain untouched (zero cross-channel lock-in).
        CHECK( t, backend.bg_state().go[2] == 0.0 );
        CHECK( t, backend.bg_state().go[3] == 0.0 );
        CHECK( t, backend.bg_state().go[4] == 0.0 );
        CHECK( t, backend.motor_slice_locked() );
        CHECK( t, training::verify_curator_state_bounds( backend.curator() ) );
        CHECK( t, training::verify_bg_state_bounds( backend.bg_state() ) );
        CHECK( t, training::verify_grn_matrix_bounds( backend ) );

        // Export gen-3_curator.bion and verify 0-ULP cold-reboot parity into a fresh initialized backend.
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

        // Pre-r3 schema hash must fail closed with Errc::Unsupported.
        bion::HeaderV15 legacy_hdr {};
        legacy_hdr.struct_schema_hash = biocore::schema_fnv1a_64( "biocore/v15/r2:legacy" );
        const Status compat = bion::validate_schema_compatibility( legacy_hdr, biocore::kBioCoreSchemaHashV15 );
        CHECK( t, !compat.ok() );
        CHECK( t, compat.code() == Errc::Unsupported );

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
        const ScopedTempDir tmp_dir( "p2_abort" );
        const std::string& ab_dir = tmp_dir.path();
        CHECK( t, !ab_dir.empty() );
        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = ab_dir;
        ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        biocore::BionAbWriter writer( ab_cfg );
        std::vector<uint8_t> seed_bytes;
        biocore::CpuNeonFp64Backend backend = make_seeded_backend( t, writer, seed_bytes );

        const biocore::StateDigest pinned_digest = backend.compute_state_digest();
        const biocore::CuratorVoiceState pinned_cur = backend.curator().state();
        const biocore::BgState pinned_bg = backend.bg_state();

        // Force ZeroHzTimeout by setting bias_current_na = 0 and a short zero_hz_abort_sec.
        training::TrainingConfig cfg = make_fast_phase2_cfg();
        cfg.bias_current_na = 0.0;
        cfg.pulse_active_steps = 0u;
        cfg.zero_hz_abort_sec = 0.02;
        cfg.window_steps = 50u;
        cfg.target_ticks = 2000u;

        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        const Status sst = training::run_training_session( cfg, backend, writer, ab_dir, &audit_log, summary );
        CHECK( t, !sst.ok() );
        CHECK( t, summary.abort_reason == training::AbortReason::ZeroHzTimeout );
        CHECK( t, summary.rolled_back );
        CHECK( t, summary.curator_initiations > 0u );
        CHECK( t, summary.bg_updates > 0u );
        CHECK( t, audit_log.pending() >= 1 );

        // Verify exact restoration of pinned gen-2 state including CuratorVoiceState and BgState.
        const biocore::StateDigest restored_digest = backend.compute_state_digest();
        CHECK( t, restored_digest.fnv1a_64 == pinned_digest.fnv1a_64 );
        CHECK( t, restored_digest.crc32c == pinned_digest.crc32c );
        CHECK( t, std::memcmp( &backend.curator().state(), &pinned_cur, sizeof( pinned_cur ) ) == 0 );
        CHECK( t, std::memcmp( &backend.bg_state(), &pinned_bg, sizeof( pinned_bg ) ) == 0 );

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
}
