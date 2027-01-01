// SPDX-License-Identifier: MIT
// tools/training_harness.cpp
// Standalone Phase 0 (homeostasis), Lesson v1 (Phase 1 / Phase 2 eval), and --promote CLI.
// Training runs write candidates + session cards atomically to --candidate-dir (never A/B slots).
// Only explicit --promote with operator-verified SHA-256 writes to inactive A/B slots (T16).

#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "core/ipc_contracts.hpp"
#include "core/perf_clock.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "platform/audit_file_sink.hpp"
#include "sys/guard_shm_reader.hpp"
#include "training/lesson_format.hpp"
#include "training/weight_norm.hpp"
#include "training_cross_route_runner.hpp"
#include "training_guard_telem.hpp"
#include "training_harness_cli.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"
#include "training_promote.hpp"
#include "training_rss_probe.hpp"
#include "training_session_card.hpp"
#include "training_trial.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitError = 1;
    constexpr int kExitUsage = 2;

    using CliArgs = training::TrainingCliArgs;

    void emit_weight_norm_diag( std::ostream& os, const biocore::CpuNeonFp64Backend& backend )
    {
        std::vector<double> active_weights;
        training::snapshot_active_w_curr( backend, active_weights );
        training::WeightNormStats wstats {};
        if ( training::compute_weight_norm( active_weights.data(), active_weights.size(), wstats ) )
        {
            os << " weight_norm_l2=" << wstats.l2_norm << " weight_norm_max_abs=" << wstats.max_abs;
            return;
        }
        os << " weight_norm_l2=nonfinite weight_norm_max_abs=nonfinite";
    }

    void print_usage()
    {
        std::cerr << "Usage:\n"
                  << "  training_harness --measure-rss-a1 | --measure-rss-b1d | --rss-profile a1|b1d"
                  << " [--trace-format none|int16|fp32] [--trainable-synapses N]\n"
                  << "  training_harness --check-lesson <lesson_file>\n"
                  << "  training_harness --eval-cross-route <manifest> --readout-fc-config <ini>\n"
                  << "  training_harness --promote <candidate.bion> --expected-sha256 <64hex> --slot-dir <dir> "
                  << "[--quarantine-slots <dir>] [--session-card <card>] [--emmc-backup-dir <dir>] "
                  << "[--allow-fresh-slots] [--audit-log <path>]\n"
                  << "  training_harness --config <ini> --input <gen.bion> --base-card <card> "
                  << "[--candidate-dir <dir>] [--lesson <file>] [--mode lesson|shuffled|zero|gate0|eval] "
                  << "[--base-crc32c <8hex>] [--base-sha256 <64hex>] [--audit-log <path>] "
                  << "[--guard-shm <name>] [--telemetry-shm <name|none>] [--target-ticks <N>]\n";
    }

    int run_eval_cross_route_cli( const CliArgs& cli )
    {
        return training::run_eval_cross_route( cli, std::cout, std::cerr );
    }

    int run_promote_cli( const CliArgs& cli )
    {
        training::PromoteRequest req {};
        req.candidate_path = cli.promote_candidate_path;
        req.expected_sha256 = cli.expected_sha256;
        req.slot_dir = cli.slot_dir;
        req.quarantine_slots_dir = cli.quarantine_slots_dir;
        req.session_card_path = cli.session_card_path;
        req.emmc_backup_dir = cli.emmc_backup_dir;
        req.audit_path = cli.audit_path;
        req.allow_fresh_slots = cli.allow_fresh_slots;
        training::PromoteResult res {};
        const Status pst = training::promote_candidate_to_slot( req, res );
        if ( !pst.ok() )
        {
            std::cerr << "training_harness: promote error: " << pst.what() << "\n";
            if ( res.rollback_failed )
            {
                std::cerr << "training_harness: CRITICAL: rollback failed; quarantined slots remain at: "
                          << res.rollback_quarantine_paths << "\n";
            }
            return kExitError;
        }
        std::cout << training::format_promote_ok_line( res ) << "\n";
        return kExitOk;
    }

    Status open_audit_sink_if_needed( const std::string& audit_path,
                                      core::AuditLog& audit_log,
                                      light_ai::platform::AuditFileSink& audit_sink )
    {
        if ( audit_path.empty() )
        {
            return {};
        }
        uint64_t last_seq = 0uLL;
        uint32_t last_crc = 0u;
        const Status ost = audit_sink.open( audit_path, last_seq, last_crc );
        if ( !ost.ok() )
        {
            return ost;
        }
        if ( last_seq > 0uLL )
        {
            audit_log.seed_chain( last_seq, last_crc );
        }
        return {};
    }

    Status setup_session_guard_and_telem( const CliArgs& cli,
                                          const training::TrainingConfig& cfg,
                                          const biocore::CpuNeonFp64Backend& backend,
                                          const uint64_t base_gen,
                                          const uint64_t lesson_seq,
                                          const bool guard_required,
                                          const training::SignalStopGuard& sig_guard,
                                          ::sys::GuardShmReader& guard_reader,
                                          training::TelemetryShmPublisher& telem_pub,
                                          training::SessionGuardContext& guard_ctx )
    {
        const std::string telem_name = cli.telemetry_shm.empty()
                                           ? std::string( training::kDefaultTelemetryShmName )
                                           : cli.telemetry_shm;
        training::TelemetryShmPublisher* pub_ptr = nullptr;
        if ( telem_name != "none" )
        {
            const Status tst = telem_pub.open( telem_name, false );
            if ( !tst.ok() )
            {
                return tst;
            }
            pub_ptr = &telem_pub;
        }

        const bool open_guard = guard_required || !cli.guard_shm.empty();
        ::sys::GuardShmReader* guard_ptr = nullptr;
        if ( open_guard )
        {
            const std::string guard_name = cli.guard_shm.empty()
                                               ? std::string( ipc::kDefaultGuardShmName )
                                               : cli.guard_shm;
            const Status gst = guard_reader.open_ro( guard_name.c_str() );
            if ( !gst.ok() )
            {
                return gst;
            }
            guard_ptr = &guard_reader;
        }

        training::init_session_guard_context( &sig_guard, guard_ptr, pub_ptr, backend, cfg, base_gen, lesson_seq,
                                              guard_required, guard_ctx );
        training::publish_training_telemetry( guard_ctx, true );
        if ( open_guard )
        {
            return training::wait_for_guard_armed( guard_ctx );
        }
        return {};
    }

    int validate_lesson_cli_flags( const CliArgs& cli,
                                   const training::TrainingConfig& cfg,
                                   training::TrialMode& out_mode )
    {
        if ( cli.lesson_path.empty() || cli.mode_str.empty() )
        {
            std::cerr << "training_harness: Phases 1 and 2 require both --lesson and --mode\n";
            return kExitError;
        }
        if ( !training::parse_trial_mode( cli.mode_str, out_mode ) )
        {
            std::cerr << "training_harness: unknown --mode '" << cli.mode_str << "'\n";
            return kExitUsage;
        }
        if ( ( cfg.phase == 2u ) && ( out_mode != training::TrialMode::Eval ) )
        {
            std::cerr << "training_harness: Phase 2 allows only --mode eval (T17)\n";
            return kExitError;
        }
        if ( cli.guard_shm == "none" )
        {
            std::cerr << "training_harness: Phases 1 and 2 require aurora-guard (cannot use --guard-shm none)\n";
            return kExitError;
        }
        if ( training::mode_allows_learning( out_mode ) && cli.audit_path.empty() )
        {
            std::cerr << "training_harness: CLI modes lesson and shuffled require --audit-log (T8/T10)\n";
            return kExitError;
        }
        return kExitOk;
    }

    Status load_config_and_genome( const CliArgs& cli,
                                   training::TrainingConfig& cfg,
                                   std::vector<uint8_t>& input_bytes,
                                   uint64_t& base_gen,
                                   biocore::CpuNeonFp64Backend& backend )
    {
        const Status cst = training::load_training_ini_file( cli.config_path, cfg );
        if ( !cst.ok() )
        {
            return cst;
        }
        if ( cli.target_ticks_override > 0u )
        {
            cfg.target_ticks = cli.target_ticks_override;
            const Status vst = training::validate_training_config( cfg );
            if ( !vst.ok() )
            {
                return vst;
            }
        }
        const Status fst = core::read_file_bytes( cli.input_bion, input_bytes, bion::kHeaderBytes, training::kMaxBionFileBytes );
        if ( !fst.ok() )
        {
            return fst;
        }
        const Status gst = training::extract_bion_generation_id( input_bytes, base_gen );
        if ( !gst.ok() )
        {
            return gst;
        }
        return backend.import_bion_v15( input_bytes.data(), input_bytes.size() );
    }

    int validate_phase0_cli_flags( const CliArgs& cli,
                                   const std::vector<uint8_t>& input_bytes,
                                   training::SessionCard& out_base_card )
    {
        if ( !cli.lesson_path.empty() || !cli.mode_str.empty() )
        {
            std::cerr << "training_harness: --lesson and --mode are forbidden in Phase 0\n";
            return kExitError;
        }
        if ( cli.candidate_dir.empty() )
        {
            std::cerr << "training_harness: Phase 0 requires --candidate-dir\n";
            return kExitError;
        }
        const Status vst =
            training::verify_base_genome_phase0( input_bytes, cli.has_base_crc32c, cli.base_crc32c, cli.base_sha256 );
        if ( !vst.ok() )
        {
            std::cerr << "training_harness: base genome check failed: " << vst.what() << "\n";
            return kExitError;
        }
        const Status cst = training::verify_genome_bytes_against_card( cli.base_card_path, input_bytes, out_base_card );
        if ( !cst.ok() )
        {
            std::cerr << "training_harness: base session card check failed: " << cst.what() << "\n";
            return kExitError;
        }
        return kExitOk;
    }

    int handle_guard_setup_failure( const std::string& audit_path,
                                    core::AuditLog& audit_log,
                                    light_ai::platform::AuditFileSink& audit_sink,
                                    const Status& gst,
                                    const training::SessionGuardContext& guard_ctx,
                                    const bool write_abort_audit )
    {
        int rc = guard_ctx.guard_latched ? training::kTrialExitGuardAbort : kExitError;
        if ( gst.code() == Errc::Lost )
        {
            rc = training::kTrialExitSignalStop;
        }
        if ( write_abort_audit && !audit_path.empty() )
        {
            static_cast<void>( training::record_abort_audit( &audit_log, &audit_sink, 0uLL, rc, 0u ) );
        }
        static_cast<void>( training::finalize_audit_sink_file( audit_path, audit_log, audit_sink ) );
        std::cerr << "training_harness: guard/telemetry setup error: " << gst.what() << "\n";
        return rc;
    }

    void emit_leftover_artifact_warnings( const std::string& candidate_path, const std::string& card_path )
    {
        const std::string warning = training::format_leftover_artifact_warnings( candidate_path, card_path );
        if ( !warning.empty() )
        {
            std::cerr << warning;
        }
    }

    int run_phase0_cli( const CliArgs& cli,
                        const training::TrainingConfig& cfg,
                        const std::vector<uint8_t>& input_bytes,
                        const uint64_t base_gen,
                        biocore::CpuNeonFp64Backend& backend,
                        const training::SignalStopGuard& sig_guard,
                        core::AuditLog& audit_log,
                        light_ai::platform::AuditFileSink& audit_sink )
    {
        training::SessionCard base_card {};
        const int vrc = validate_phase0_cli_flags( cli, input_bytes, base_card );
        if ( vrc != kExitOk )
        {
            return vrc;
        }
        core::AuditLog* const log_ptr = cli.audit_path.empty() ? nullptr : &audit_log;
        light_ai::platform::AuditFileSink* const sink_ptr = cli.audit_path.empty() ? nullptr : &audit_sink;
        const Status aud_st = training::record_session_start_audit(
            log_ptr, sink_ptr, 0uLL, 0u, 0u, cli.base_crc32c, base_card.result_sha256 );
        if ( !aud_st.ok() )
        {
            std::cerr << "training_harness: audit error: " << aud_st.what() << "\n";
            return kExitError;
        }
        ::sys::GuardShmReader guard_reader;
        training::TelemetryShmPublisher telem_pub;
        training::SessionGuardContext guard_ctx {};
        const Status gst = setup_session_guard_and_telem(
            cli, cfg, backend, base_gen, 0uLL, false, sig_guard, guard_reader, telem_pub, guard_ctx );
        if ( !gst.ok() )
        {
            return handle_guard_setup_failure( cli.audit_path, audit_log, audit_sink, gst, guard_ctx, true );
        }
        const training::TrialStepHook step_hook = training::make_session_step_hook( guard_ctx, guard_ctx );
        training::TrainingSummary summary {};
        const Status rst = training::run_training_session( cfg, backend, log_ptr, summary, base_gen, &step_hook );
        if ( summary.signal_stopped )
        {
            (void) training::record_abort_audit( log_ptr, sink_ptr, 0uLL, training::kTrialExitSignalStop, 0u );
            (void) training::finalize_audit_sink_file( cli.audit_path, audit_log, audit_sink );
            training::finalize_session_telemetry( guard_ctx, false );
            std::cerr << "training_harness: stopped by signal (no candidate written)\n";
            return training::kTrialExitSignalStop;
        }
        if ( !rst.ok() )
        {
            const int rc = ( summary.abort_reason == training::AbortReason::GuardSafeHold )
                               ? training::kTrialExitGuardAbort
                               : kExitError;
            (void) training::record_abort_audit( log_ptr, sink_ptr, 0uLL, rc, 0u );
            (void) training::finalize_audit_sink_file( cli.audit_path, audit_log, audit_sink );
            training::finalize_session_telemetry( guard_ctx, false );
            std::cerr << "training_harness: session aborted (" << training::abort_reason_name( summary.abort_reason )
                      << ", rolled_back=" << ( summary.rolled_back ? "true" : "false" )
                      << ", real_sec_per_bio_sec=" << training::compute_real_sec_per_bio_sec( guard_ctx )
                      << "): " << rst.what() << "\n";
            return rc;
        }
        std::string cand_path;
        std::string card_path;
        const Status cst = training::export_phase0_candidate_and_finalize(
            cli.candidate_dir, cli.audit_path, cfg, base_gen, backend, log_ptr, sink_ptr, audit_log, audit_sink,
            guard_ctx, &step_hook, cand_path, base_card.result_sha256, cli.base_crc32c, &card_path );
        if ( !cst.ok() )
        {
            if ( cst.code() == Errc::Lost )
            {
                std::cerr << "training_harness: stopped by signal before candidate export (no candidate written)\n";
                return training::kTrialExitSignalStop;
            }
            if ( guard_ctx.guard_latched )
            {
                static_cast<void>( backend.import_bion_v15( input_bytes.data(), input_bytes.size() ) );
                std::cerr << "training_harness: guard safe-hold before candidate export (rolled back, no candidate written)\n";
                return training::kTrialExitGuardAbort;
            }
            std::cerr << "training_harness: candidate error: " << cst.what() << "\n";
            emit_leftover_artifact_warnings( cand_path, card_path );
            return kExitError;
        }
        std::cout << "training_harness: phase=0 ticks=" << summary.ticks_executed << " rate_hz=" << summary.mean_rate_hz
                  << " ion_drift=" << summary.max_ion_drift << " sat_frac=" << summary.saturated_fraction
                  << " sleep=" << summary.sleep_cycles_completed
                  << " real_sec_per_bio_sec=" << training::compute_real_sec_per_bio_sec( guard_ctx )
                  << " biocore_time_scale=" << training::compute_session_biocore_time_scale( guard_ctx )
                  << " max_post_step_pause_ms=" << training::compute_max_post_step_pause_ms( guard_ctx );
        emit_weight_norm_diag( std::cout, backend );
        std::cout << " candidate=" << cand_path << " card=" << card_path << "\n";
        return kExitOk;
    }

    bool load_and_parse_lesson( const std::string& lesson_path,
                                training::Lesson& out_lesson,
                                std::string& out_lesson_sha256 )
    {
        std::string lesson_text;
        const Status lst = training::read_lesson_file_secure( lesson_path, lesson_text );
        if ( !lst.ok() )
        {
            std::cerr << "training_harness: lesson read error: " << lst.what() << "\n";
            return false;
        }
        const Status pst = training::parse_lesson_v1( lesson_text, out_lesson );
        if ( !pst.ok() )
        {
            std::cerr << "training_harness: lesson parse error: " << pst.what() << "\n";
            return false;
        }
        out_lesson_sha256 =
            core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( lesson_text.data() ), lesson_text.size() );
        return true;
    }

    training::LessonHarnessRequest build_lesson_harness_request( const CliArgs& cli,
                                                                 const training::TrainingConfig& cfg,
                                                                 const training::TrialMode mode,
                                                                 const uint64_t base_gen,
                                                                 const std::string& lesson_sha256 )
    {
        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.mode = mode;
        req.base_generation_id = base_gen;
        req.base_sha256 = cli.base_sha256;
        req.base_card_path = cli.base_card_path;
        req.require_base_card = true;
        req.lesson_sha256 = lesson_sha256;
        req.candidate_dir = cli.candidate_dir;
        req.has_cli_crc32c = cli.has_base_crc32c;
        req.cli_crc32c = cli.base_crc32c;
        return req;
    }

    void emit_lesson_summary_line( const training::TrainingConfig& cfg,
                                   const training::TrialMode mode,
                                   const uint64_t lesson_seq,
                                   const training::LessonHarnessResult& res,
                                   const training::SessionGuardContext& guard_ctx,
                                   const biocore::CpuNeonFp64Backend& backend )
    {
        std::cout << "training_harness: phase=" << cfg.phase << " mode=" << training::trial_mode_name( mode )
                  << " seq=" << lesson_seq << " trials=" << res.trial_summary.trials_executed
                  << " correct=" << res.trial_summary.correct_count
                  << " incorrect=" << res.trial_summary.incorrect_count
                  << " no_resp=" << res.trial_summary.no_response_count << " sleep=" << res.sleep_cycles_completed
                  << " real_sec_per_bio_sec=" << training::compute_real_sec_per_bio_sec( guard_ctx )
                  << " biocore_time_scale=" << training::compute_session_biocore_time_scale( guard_ctx )
                  << " max_post_step_pause_ms=" << training::compute_max_post_step_pause_ms( guard_ctx );
        emit_weight_norm_diag( std::cout, backend );
        if ( res.candidate_written )
        {
            std::cout << " candidate=" << res.candidate_path << " card=" << res.session_card_path;
        }
        std::cout << "\n";
    }

    int run_lesson_cli( const CliArgs& cli,
                        const training::TrainingConfig& cfg,
                        const std::vector<uint8_t>& input_bytes,
                        const uint64_t base_gen,
                        biocore::CpuNeonFp64Backend& backend,
                        const training::SignalStopGuard& sig_guard,
                        core::AuditLog& audit_log,
                        light_ai::platform::AuditFileSink& audit_sink )
    {
        training::TrialMode mode = training::TrialMode::Eval;
        const int vrc = validate_lesson_cli_flags( cli, cfg, mode );
        if ( vrc != kExitOk )
        {
            return vrc;
        }
        training::Lesson lesson {};
        std::string lesson_sha256;
        if ( !load_and_parse_lesson( cli.lesson_path, lesson, lesson_sha256 ) )
        {
            return kExitError;
        }
        ::sys::GuardShmReader guard_reader;
        training::TelemetryShmPublisher telem_pub;
        training::SessionGuardContext guard_ctx {};
        const bool guard_req = training::mode_requires_guard( mode );
        const Status gst = setup_session_guard_and_telem(
            cli, cfg, backend, base_gen, lesson.header.lesson_seq, guard_req, sig_guard, guard_reader, telem_pub, guard_ctx );
        if ( !gst.ok() )
        {
            return handle_guard_setup_failure( cli.audit_path, audit_log, audit_sink, gst, guard_ctx, false );
        }

        const training::LessonHarnessRequest req = build_lesson_harness_request( cli, cfg, mode, base_gen, lesson_sha256 );
        const training::TrialStepHook step_hook = training::make_session_step_hook( guard_ctx, guard_ctx );
        core::AuditLog* const log_ptr = cli.audit_path.empty() ? nullptr : &audit_log;
        light_ai::platform::AuditFileSink* const sink_ptr = cli.audit_path.empty() ? nullptr : &audit_sink;
        training::LessonHarnessResult res {};
        const Status rst =
            training::run_lesson_harness_session( req, lesson, input_bytes, backend, log_ptr, sink_ptr, res, &step_hook );
        training::invoke_post_step_hook( &step_hook );
        const Status ast = training::finalize_audit_sink_file( cli.audit_path, audit_log, audit_sink );
        training::finalize_session_telemetry( guard_ctx, rst.ok() && ast.ok() );
        if ( !rst.ok() )
        {
            std::cerr << "training_harness: lesson session failed (exit=" << res.exit_code
                      << ", real_sec_per_bio_sec=" << training::compute_real_sec_per_bio_sec( guard_ctx )
                      << "): " << rst.what() << "\n";
            emit_leftover_artifact_warnings( res.candidate_path, res.session_card_path );
            return ( res.exit_code != kExitOk ) ? res.exit_code : kExitError;
        }
        if ( !ast.ok() )
        {
            std::cerr << "training_harness: audit close error: " << ast.what() << "\n";
            emit_leftover_artifact_warnings( res.candidate_path, res.session_card_path );
            return kExitError;
        }
        emit_lesson_summary_line( cfg, mode, lesson.header.lesson_seq, res, guard_ctx, backend );
        return kExitOk;
    }

    int run_rss_probe_cli( const CliArgs& cli )
    {
        training::A1RssProbeOptions opts {};
        opts.profile = cli.measure_rss_b1d ? training::RssProbeProfile::ProfileB1d
                                           : training::RssProbeProfile::ProfileA1;
        if ( !cli.trace_format_str.empty() &&
             !training::parse_rss_probe_trace_format( cli.trace_format_str, opts.trace_format ) )
        {
            print_usage();
            return kExitUsage;
        }
        if ( cli.trainable_synapses > 0uLL )
        {
            opts.trainable_synapses = cli.trainable_synapses;
        }
        training::A1RssProbeReport rep {};
        const Status pst = training::run_profile_a1_rss_probe( opts, rep );
        if ( !pst.ok() )
        {
            std::cerr << "training_harness: rss probe error: " << pst.what() << "\n";
            return kExitError;
        }
        std::cout << training::format_a1_rss_probe_json( rep ) << "\n";
        return kExitOk;
    }

    int run_check_lesson_cli( const std::string& lesson_path )
    {
        std::string line;
        const Status cst = training::check_lesson_file( lesson_path, line );
        if ( !cst.ok() )
        {
            std::cerr << cst.what() << "\n";
            return kExitError;
        }
        std::cout << line << "\n";
        return kExitOk;
    }

    int run_training_session_cli( const CliArgs& cli )
    {
        training::SignalStopGuard sig_guard;
        const Status sgt = sig_guard.arm();
        if ( !sgt.ok() )
        {
            std::cerr << "training_harness: signal setup error: " << sgt.what() << "\n";
            return kExitError;
        }
        training::TrainingConfig cfg {};
        std::vector<uint8_t> input_bytes;
        uint64_t base_gen = 0uLL;
        biocore::CpuNeonFp64Backend backend;
        const Status lst = load_config_and_genome( cli, cfg, input_bytes, base_gen, backend );
        if ( !lst.ok() )
        {
            std::cerr << "training_harness: setup error: " << lst.what() << "\n";
            return kExitError;
        }
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink audit_sink;
        const Status ast = open_audit_sink_if_needed( cli.audit_path, audit_log, audit_sink );
        if ( !ast.ok() )
        {
            std::cerr << "training_harness: audit open error: " << ast.what() << "\n";
            return kExitError;
        }
        if ( cfg.phase == 0u )
        {
            return run_phase0_cli( cli, cfg, input_bytes, base_gen, backend, sig_guard, audit_log, audit_sink );
        }
        return run_lesson_cli( cli, cfg, input_bytes, base_gen, backend, sig_guard, audit_log, audit_sink );
    }
}  // namespace

int main( const int argc, char* const* const argv )
{
    training::set_training_process_comm();
    CliArgs cli {};
    if ( !training::parse_training_cli( argc, argv, cli ) )
    {
        print_usage();
        return kExitUsage;
    }
    if ( cli.measure_rss_a1 || cli.measure_rss_b1d )
    {
        return run_rss_probe_cli( cli );
    }
    if ( !cli.check_lesson_path.empty() )
    {
        return run_check_lesson_cli( cli.check_lesson_path );
    }
    if ( !cli.eval_cross_route_path.empty() )
    {
        return run_eval_cross_route_cli( cli );
    }
    if ( !cli.promote_candidate_path.empty() )
    {
        return run_promote_cli( cli );
    }
    return run_training_session_cli( cli );
}
