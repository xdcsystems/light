// SPDX-License-Identifier: MIT
// tools/training_harness.cpp
// Standalone Phase 0 (homeostasis) and Lesson v1 (Phase 1 / Phase 2 eval) offline training CLI.
// Writes candidates atomically to --candidate-dir (never writes A/B slots).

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
#include "core/status.hpp"
#include "platform/audit_file_sink.hpp"
#include "training/lesson_format.hpp"
#include "sys/guard_shm_reader.hpp"
#include "training_guard_telem.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"
#include "training_trial.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitError = 1;
    constexpr int kExitUsage = 2;

    struct CliArgs
    {
        std::string check_lesson_path;
        std::string config_path;
        std::string input_bion;
        std::string candidate_dir;
        std::string lesson_path;
        std::string mode_str;
        std::string base_sha256;
        std::string audit_path;
        std::string guard_shm;
        std::string telemetry_shm;
        bool has_base_crc32c = false;
        uint32_t base_crc32c = 0u;
        uint32_t target_ticks_override = 0u;
    };

    void print_usage()
    {
        std::cerr << "Usage:\n"
                  << "  training_harness --check-lesson <lesson_file>\n"
                  << "  training_harness --config <ini> --input <gen.bion> [--candidate-dir <dir>] "
                  << "[--lesson <file>] [--mode lesson|shuffled|zero|gate0|eval] "
                  << "[--base-crc32c <8hex>] [--base-sha256 <64hex>] [--audit-log <path>] "
                  << "[--guard-shm <name>] [--telemetry-shm <name|none>] [--target-ticks <N>]\n";
    }

    bool consume_path_option( const std::string_view arg, const char* const val, CliArgs& out )
    {
        if ( arg == "--check-lesson" )
        {
            out.check_lesson_path = val;
            return true;
        }
        if ( arg == "--config" )
        {
            out.config_path = val;
            return true;
        }
        if ( arg == "--input" )
        {
            out.input_bion = val;
            return true;
        }
        if ( arg == "--candidate-dir" )
        {
            out.candidate_dir = val;
            return true;
        }
        if ( arg == "--lesson" )
        {
            out.lesson_path = val;
            return true;
        }
        if ( arg == "--audit-log" )
        {
            out.audit_path = val;
            return true;
        }
        if ( arg == "--guard-shm" )
        {
            out.guard_shm = val;
            return true;
        }
        if ( arg == "--telemetry-shm" )
        {
            out.telemetry_shm = val;
            return true;
        }
        return false;
    }

    bool consume_cli_option( const int argc, const char* const* const argv, int& idx, CliArgs& out )
    {
        const std::string_view arg( argv[idx] );
        if ( ( idx + 1 ) >= argc )
        {
            return false;
        }
        const char* const val = argv[++idx];
        if ( consume_path_option( arg, val, out ) )
        {
            return true;
        }
        if ( arg == "--mode" )
        {
            out.mode_str = val;
            return true;
        }
        if ( arg == "--base-crc32c" )
        {
            out.has_base_crc32c = true;
            return training::parse_hex_u32_exact( val, out.base_crc32c );
        }
        if ( arg == "--base-sha256" )
        {
            out.base_sha256 = val;
            return true;
        }
        if ( arg == "--target-ticks" )
        {
            return training::parse_u32_strict( val, out.target_ticks_override ) && ( out.target_ticks_override != 0u );
        }
        return false;
    }

    bool parse_cli( const int argc, const char* const* const argv, CliArgs& out )
    {
        for ( int i = 1; i < argc; ++i )
        {
            if ( !consume_cli_option( argc, argv, i, out ) )
            {
                return false;
            }
        }
        if ( !out.check_lesson_path.empty() )
        {
            return out.config_path.empty() && out.input_bion.empty() && out.candidate_dir.empty() &&
                   out.lesson_path.empty() && out.mode_str.empty() && out.base_sha256.empty() &&
                   out.audit_path.empty() && out.guard_shm.empty() && out.telemetry_shm.empty() &&
                   !out.has_base_crc32c && ( out.target_ticks_override == 0u );
        }
        return !out.config_path.empty() && !out.input_bion.empty();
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

    int validate_phase0_cli_flags( const CliArgs& cli, const std::vector<uint8_t>& input_bytes )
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
        const Status vst = training::verify_base_genome_phase0( input_bytes, cli.has_base_crc32c, cli.base_crc32c );
        if ( !vst.ok() )
        {
            std::cerr << "training_harness: base genome check failed: " << vst.what() << "\n";
            return kExitError;
        }
        if ( !cli.base_sha256.empty() && !training::is_valid_sha256_hex( cli.base_sha256 ) )
        {
            std::cerr << "training_harness: invalid --base-sha256 hex\n";
            return kExitError;
        }
        return kExitOk;
    }

    int handle_guard_setup_failure( const std::string& audit_path,
                                    core::AuditLog& audit_log,
                                    light_ai::platform::AuditFileSink& audit_sink,
                                    const Status& gst,
                                    const training::SessionGuardContext& guard_ctx )
    {
        (void) training::finalize_audit_sink_file( audit_path, audit_log, audit_sink );
        std::cerr << "training_harness: guard/telemetry setup error: " << gst.what() << "\n";
        if ( gst.code() == Errc::Lost )
        {
            return training::kTrialExitSignalStop;
        }
        return guard_ctx.guard_latched ? training::kTrialExitGuardAbort : kExitError;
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
        const int vrc = validate_phase0_cli_flags( cli, input_bytes );
        if ( vrc != kExitOk )
        {
            return vrc;
        }
        core::AuditLog* const log_ptr = cli.audit_path.empty() ? nullptr : &audit_log;
        light_ai::platform::AuditFileSink* const sink_ptr = cli.audit_path.empty() ? nullptr : &audit_sink;
        const Status aud_st =
            training::record_session_start_audit( log_ptr, sink_ptr, 0uLL, 0u, 0u, cli.base_crc32c, cli.base_sha256 );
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
            return handle_guard_setup_failure( cli.audit_path, audit_log, audit_sink, gst, guard_ctx );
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
        const Status cst = training::export_phase0_candidate_and_finalize(
            cli.candidate_dir, cli.audit_path, cfg, base_gen, backend, log_ptr, sink_ptr,
            audit_log, audit_sink, guard_ctx, &step_hook, cand_path );
        if ( !cst.ok() )
        {
            if ( cst.code() == Errc::Lost )
            {
                std::cerr << "training_harness: stopped by signal before candidate export (no candidate written)\n";
                return training::kTrialExitSignalStop;
            }
            std::cerr << "training_harness: candidate error: " << cst.what() << "\n";
            return kExitError;
        }
        std::cout << "training_harness: phase=0 ticks=" << summary.ticks_executed << " rate_hz=" << summary.mean_rate_hz
                  << " ion_drift=" << summary.max_ion_drift << " sat_frac=" << summary.saturated_fraction
                  << " sleep=" << summary.sleep_cycles_completed
                  << " real_sec_per_bio_sec=" << training::compute_real_sec_per_bio_sec( guard_ctx )
                  << " biocore_time_scale=" << training::compute_session_biocore_time_scale( guard_ctx )
                  << " max_post_step_pause_ms=" << training::compute_max_post_step_pause_ms( guard_ctx )
                  << " candidate=" << cand_path << "\n";
        return kExitOk;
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
        std::string lesson_text;
        const Status lst = training::read_lesson_file_secure( cli.lesson_path, lesson_text );
        if ( !lst.ok() )
        {
            std::cerr << "training_harness: lesson read error: " << lst.what() << "\n";
            return kExitError;
        }
        training::Lesson lesson {};
        const Status pst = training::parse_lesson_v1( lesson_text, lesson );
        if ( !pst.ok() )
        {
            std::cerr << "training_harness: lesson parse error: " << pst.what() << "\n";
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
            return handle_guard_setup_failure( cli.audit_path, audit_log, audit_sink, gst, guard_ctx );
        }

        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.mode = mode;
        req.base_generation_id = base_gen;
        req.base_sha256 = cli.base_sha256;
        req.candidate_dir = cli.candidate_dir;
        req.has_cli_crc32c = cli.has_base_crc32c;
        req.cli_crc32c = cli.base_crc32c;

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
            return ( res.exit_code != kExitOk ) ? res.exit_code : kExitError;
        }
        if ( !ast.ok() )
        {
            std::cerr << "training_harness: audit close error: " << ast.what() << "\n";
            return kExitError;
        }
        std::cout << "training_harness: phase=" << cfg.phase << " mode=" << training::trial_mode_name( mode )
                  << " seq=" << lesson.header.lesson_seq << " trials=" << res.trial_summary.trials_executed
                  << " correct=" << res.trial_summary.correct_count << " incorrect=" << res.trial_summary.incorrect_count
                  << " no_resp=" << res.trial_summary.no_response_count << " sleep=" << res.sleep_cycles_completed
                  << " real_sec_per_bio_sec=" << training::compute_real_sec_per_bio_sec( guard_ctx )
                  << " biocore_time_scale=" << training::compute_session_biocore_time_scale( guard_ctx )
                  << " max_post_step_pause_ms=" << training::compute_max_post_step_pause_ms( guard_ctx ) << "\n";
        return kExitOk;
    }
}  // namespace

int main( const int argc, char* const* const argv )
{
    CliArgs cli {};
    if ( !parse_cli( argc, argv, cli ) )
    {
        print_usage();
        return kExitUsage;
    }
    if ( !cli.check_lesson_path.empty() )
    {
        std::string line;
        const Status cst = training::check_lesson_file( cli.check_lesson_path, line );
        if ( !cst.ok() )
        {
            std::cerr << cst.what() << "\n";
            return kExitError;
        }
        std::cout << line << "\n";
        return kExitOk;
    }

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
