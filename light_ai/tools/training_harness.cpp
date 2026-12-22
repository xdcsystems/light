// SPDX-License-Identifier: MIT
// tools/training_harness.cpp
// Standalone Phase 0 (homeostasis), Phase 1 (retina DA-STDP), and Phase 2 (curator) offline training CLI.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "platform/audit_file_sink.hpp"
#include "training_harness_lib.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitUsage = 2;
    constexpr int kExitError = 1;

    struct CliArgs
    {
        std::string config_path;
        std::string input_bion;
        std::string ab_dir;
        std::string audit_path;
        uint32_t target_ticks_override = 0u;
    };

    void print_usage()
    {
        std::cerr << "Usage: training_harness --config <ini> --input <gen.bion> --ab-dir <dir> "
                     "[--audit-log <path>] [--target-ticks <N>]\n";
    }

    bool consume_cli_option( const int argc, const char* const* const argv, int& idx, CliArgs& out )
    {
        const std::string_view arg( argv[idx] );
        if ( ( idx + 1 ) >= argc )
        {
            return false;
        }
        const char* const val = argv[++idx];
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
        if ( arg == "--ab-dir" )
        {
            out.ab_dir = val;
            return true;
        }
        if ( arg == "--audit-log" )
        {
            out.audit_path = val;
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
        return !out.config_path.empty() && !out.input_bion.empty() && !out.ab_dir.empty();
    }

    Status init_writer_and_seed( const std::string& ab_dir,
                                 const std::vector<uint8_t>& input_bytes,
                                 biocore::BionAbWriter& writer )
    {
        biocore::BionRecoveryResult rec {};
        if ( writer.recover_latest( rec ).ok() )
        {
            const std::string slot_path = training::slot_file_path( ab_dir, writer.active_slot() );
            std::vector<uint8_t> existing;
            const Status rst = core::read_file_bytes( slot_path, existing, bion::kHeaderBytes, training::kMaxBionFileBytes );
            if ( !rst.ok() || ( existing.size() != input_bytes.size() ) ||
                 !std::equal( existing.begin(), existing.end(), input_bytes.begin() ) )
            {
                return make_status( Errc::Busy, "ab-dir active slot does not match --input genome" );
            }
            return {};
        }
        const Status ast = writer.arm_fresh_state();
        if ( !ast.ok() )
        {
            return ast;
        }
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        return writer.write_next_slot( input_bytes.data(), input_bytes.size(), slot );
    }

    Status export_result_slot( const biocore::CpuNeonFp64Backend& backend,
                               const double ion_drift_limit,
                               biocore::BionAbWriter& writer )
    {
        if ( writer.active_generation_id() == std::numeric_limits<uint64_t>::max() )
        {
            return make_status( Errc::Invalid, "generation_id overflow" );
        }
        const uint64_t next_gen = writer.active_generation_id() + 1uLL;
        const uint64_t now_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
        std::vector<uint8_t> out_bytes;
        const Status est = training::export_bion_v15_checked( backend, ion_drift_limit, next_gen, now_ns, out_bytes );
        if ( !est.ok() )
        {
            return est;
        }
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        return writer.write_next_slot( out_bytes.data(), out_bytes.size(), slot );
    }

    Status prepare_harness_state( const CliArgs& cli,
                                  training::TrainingConfig& cfg,
                                  biocore::CpuNeonFp64Backend& backend,
                                  biocore::BionAbWriter& writer,
                                  core::AuditLog& audit_log,
                                  light_ai::platform::AuditFileSink& audit_sink )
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
        std::vector<uint8_t> input_bytes;
        const Status fst = core::read_file_bytes( cli.input_bion, input_bytes, bion::kHeaderBytes, training::kMaxBionFileBytes );
        if ( !fst.ok() )
        {
            return fst;
        }
        const Status ist = backend.import_bion_v15( input_bytes.data(), input_bytes.size() );
        if ( !ist.ok() )
        {
            return ist;
        }
        const Status wst = init_writer_and_seed( cli.ab_dir, input_bytes, writer );
        if ( !wst.ok() )
        {
            return wst;
        }
        if ( cli.audit_path.empty() )
        {
            return {};
        }
        uint64_t last_seq = 0uLL;
        uint32_t last_crc = 0u;
        const Status ost = audit_sink.open( cli.audit_path, last_seq, last_crc );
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

    Status finalize_audit_sink( const CliArgs& cli,
                                core::AuditLog& audit_log,
                                light_ai::platform::AuditFileSink& audit_sink )
    {
        if ( cli.audit_path.empty() )
        {
            return {};
        }
        const Status fst = audit_sink.flush_ring( audit_log );
        const Status cst = audit_sink.close();
        return fst.ok() ? cst : fst;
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

    training::TrainingConfig cfg {};
    biocore::CpuNeonFp64Backend backend;
    biocore::BionAbConfig ab_cfg {};
    ab_cfg.state_dir = cli.ab_dir;
    ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
    biocore::BionAbWriter writer( ab_cfg );
    core::AuditLog audit_log;
    light_ai::platform::AuditFileSink audit_sink;

    const Status pst = prepare_harness_state( cli, cfg, backend, writer, audit_log, audit_sink );
    if ( !pst.ok() )
    {
        std::cerr << "training_harness: setup error: " << pst.what() << "\n";
        return kExitError;
    }

    training::TrainingSummary summary {};
    const Status rst = training::run_training_session( cfg, backend, writer, cli.ab_dir, &audit_log, summary );
    if ( !rst.ok() )
    {
        (void) finalize_audit_sink( cli, audit_log, audit_sink );
        std::cerr << "training_harness: session aborted (" << training::abort_reason_name( summary.abort_reason )
                  << ", rolled_back=" << ( summary.rolled_back ? "true" : "false" ) << "): " << rst.what() << "\n";
        return kExitError;
    }

    const Status xst = export_result_slot( backend, cfg.ion_drift_limit, writer );
    const Status ast = finalize_audit_sink( cli, audit_log, audit_sink );
    if ( !xst.ok() || !ast.ok() )
    {
        std::cerr << "training_harness: commit/audit error: " << ( xst.ok() ? ast.what() : xst.what() ) << "\n";
        return kExitError;
    }

    std::cout << "training_harness: phase=" << cfg.phase << " ticks=" << summary.ticks_executed
              << " rate_hz=" << summary.mean_rate_hz << " ion_drift=" << summary.max_ion_drift
              << " sat_frac=" << summary.saturated_fraction << " sleep=" << summary.sleep_cycles_completed;
    if ( cfg.phase == 2u )
    {
        std::cout << " curator_init=" << summary.curator_initiations << " curator_ign=" << summary.curator_ignored
                  << " curator_rep=" << summary.curator_replies << " curator_blk=" << summary.curator_gate_blocks
                  << " bg_upd=" << summary.bg_updates << " bg_brakes=" << summary.bg_conflict_brakes;
    }
    std::cout << "\n";
    return kExitOk;
}
