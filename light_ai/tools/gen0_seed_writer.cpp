// SPDX-License-Identifier: MIT
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/gen0_seed.hpp"
#include "core/audit_log.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "gen0_seed_card.hpp"
#include "gen0_seed_cli.hpp"
#include "platform/audit_file_sink.hpp"

namespace
{
    using gen0_cli::CliArgs;
    using gen0_cli::kCardMaxBionVerifyBytes;
    using gen0_cli::kExitError;
    using gen0_cli::kExitOk;

    void print_usage()
    {
        std::cerr << "Usage: gen0_seed_writer --out <path.bion> [options]\n"
                  << "       gen0_seed_writer --verify-only <path.bion>\n"
                  << "       gen0_seed_writer --emit-card-existing <path.bion> --card <path.card> [build options]\n"
                  << "Options:\n"
                  << "  --seed <u64>              Deterministic SplitMix64 seed (dec or 0x hex, default 0)\n"
                  << "  --neurons <u16>           Active neurons [1..384] (default 256)\n"
                  << "  --comps-per-neuron <u16>  Compartments per neuron [1..5] (default 3)\n"
                  << "  --synapses <u16>          Active synapses [0..16384] (default 1024)\n"
                  << "  --min-delay <u16>         Min axonal delay ticks (default 10)\n"
                  << "  --timestamp-ns <u64>      UTC timestamp ns (default 0 for deterministic output)\n"
                  << "  --card <path.card>        Write atomic T19 gen-0 session card\n"
                  << "  --verify                  Re-read and verify written file from disk\n"
                  << "  --ab-dir <dir>            Also seed a fresh BionAbWriter state_dir (slot_A.bion)\n"
                  << "  --audit-log <path>        Append durable Gen0SeedWrite record to core audit log\n"
                  << "  -h, --help                Show this help\n";
    }

    Status flush_gen0_audit( light_ai::platform::AuditFileSink& sink, const uint64_t last_seq, const uint32_t last_crc,
                             const uint64_t seed, const biocore::Gen0SeedResult& info ) noexcept
    {
        core::AuditLog log {};
        if ( !log.seed_chain( last_seq, last_crc ) )
        {
            return make_status( Errc::Failed, "gen0_seed_writer: audit chain seed failed" );
        }
        const uint64_t now_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
        const bool ok = log.record( core::AuditEventKind::Gen0SeedWrite, now_ns, seed, info.file_bytes,
                                    static_cast<int64_t>( info.total_file_crc32c ),
                                    static_cast<uint32_t>( info.active_neurons ), 0u );
        if ( !ok )
        {
            return make_status( Errc::Failed, "gen0_seed_writer: audit record failed" );
        }
        const Status fl_st = sink.flush_ring( log, 16u );
        if ( !fl_st.ok() )
        {
            return fl_st;
        }
        return sink.close();
    }

    Status write_to_ab_dir( const std::string& ab_dir, const std::vector<uint8_t>& bytes ) noexcept
    {
        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = ab_dir;
        ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        biocore::BionAbWriter writer( std::move( ab_cfg ) );
        const Status arm_st = writer.arm_fresh_state();
        if ( !arm_st.ok() )
        {
            return arm_st;
        }
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        return writer.write_next_slot( bytes.data(), static_cast<uint64_t>( bytes.size() ), slot );
    }

    int run_verify_only( const std::string& path )
    {
        std::vector<uint8_t> disk_bytes;
        const Status rd_st =
            core::read_file_bytes( path, disk_bytes, sizeof( bion::HeaderV15 ), kCardMaxBionVerifyBytes );
        if ( !rd_st.ok() )
        {
            std::cerr << "gen0_seed_writer: read failed: " << rd_st.what() << "\n";
            return kExitError;
        }
        biocore::Gen0SeedResult info {};
        const Status ver_st =
            biocore::verify_gen0_seed_bion( disk_bytes.data(), static_cast<uint64_t>( disk_bytes.size() ), info );
        if ( !ver_st.ok() )
        {
            std::cerr << "gen0_seed_writer: verify failed: " << ver_st.what() << "\n";
            return kExitError;
        }
        std::cout << "OK verify path=" << path << " bytes=" << info.file_bytes << " neurons=" << info.active_neurons
                  << " comps=" << info.active_compartments << " syn=" << info.active_synapses << " crc32c=0x"
                  << std::hex << std::setw( 8 ) << std::setfill( '0' ) << info.total_file_crc32c << " digest=0x"
                  << std::setw( 16 ) << info.state_digest << std::dec << "\n";
        return kExitOk;
    }

    int run_emit_card_existing( const CliArgs& args )
    {
        biocore::Gen0SeedResult info {};
        const Status est = gen0_cli::emit_gen0_card_for_existing_file(
            args.cfg, args.emit_card_existing_path, args.card_path, info );
        if ( !est.ok() )
        {
            std::cerr << "gen0_seed_writer: emit-card-existing failed: " << est.what() << "\n";
            return kExitError;
        }
        std::cout << "OK card path=" << args.card_path << " existing=" << args.emit_card_existing_path
                  << " seed=" << args.cfg.seed << " bytes=" << info.file_bytes << " crc32c=0x" << std::hex
                  << std::setw( 8 ) << std::setfill( '0' ) << info.total_file_crc32c << std::dec << "\n";
        return kExitOk;
    }

    int run_write_gen0( const CliArgs& args )
    {
        std::vector<uint8_t> bion_bytes;
        biocore::Gen0SeedResult info {};
        const Status build_st = biocore::build_gen0_seed_bion( args.cfg, bion_bytes, info );
        if ( !build_st.ok() )
        {
            std::cerr << "gen0_seed_writer: build failed: " << build_st.what() << "\n";
            return kExitError;
        }
        light_ai::platform::AuditFileSink audit_sink {};
        uint64_t audit_seq = 0uLL;
        uint32_t audit_crc = 0u;
        if ( args.seen_audit_log )
        {
            const Status au_open = audit_sink.open( args.audit_path, audit_seq, audit_crc );
            if ( !au_open.ok() )
            {
                std::cerr << "gen0_seed_writer: audit log open failed: " << au_open.what() << "\n";
                return kExitError;
            }
        }
        const Status wr_st = gen0_cli::write_bytes_atomic( args.out_path, bion_bytes.data(), bion_bytes.size() );
        if ( !wr_st.ok() )
        {
            std::cerr << "gen0_seed_writer: atomic write failed: " << wr_st.what() << "\n";
            return kExitError;
        }
        if ( args.seen_card )
        {
            const Status card_st =
                gen0_cli::write_gen0_session_card_atomic( args.cfg, bion_bytes, info, args.card_path );
            if ( !card_st.ok() )
            {
                std::cerr << "gen0_seed_writer: card write failed: " << card_st.what() << "\n";
                return kExitError;
            }
        }
        if ( args.seen_ab_dir )
        {
            const Status ab_st = write_to_ab_dir( args.ab_dir, bion_bytes );
            if ( !ab_st.ok() )
            {
                std::cerr << "gen0_seed_writer: ab-dir seed failed: " << ab_st.what() << "\n";
                return kExitError;
            }
        }
        if ( args.verify_after_write )
        {
            const int vrc = run_verify_only( args.out_path );
            if ( vrc != kExitOk )
            {
                return vrc;
            }
        }
        if ( args.seen_audit_log )
        {
            const Status au_st = flush_gen0_audit( audit_sink, audit_seq, audit_crc, args.cfg.seed, info );
            if ( !au_st.ok() )
            {
                std::cerr << "gen0_seed_writer: audit log flush failed: " << au_st.what() << "\n";
                return kExitError;
            }
        }
        std::cout << "OK gen0 path=" << args.out_path << " seed=" << args.cfg.seed << " bytes=" << info.file_bytes
                  << " neurons=" << info.active_neurons << " comps=" << info.active_compartments
                  << " syn=" << info.active_synapses << " crc32c=0x" << std::hex << std::setw( 8 )
                  << std::setfill( '0' ) << info.total_file_crc32c << " digest=0x" << std::setw( 16 )
                  << info.state_digest << std::dec << "\n";
        return kExitOk;
    }
}  // namespace

int main( const int argc, char* const* const argv )
{
    CliArgs args {};
    std::string err;
    const int parse_rc = gen0_cli::parse_cli( argc, argv, args, err );
    if ( parse_rc != kExitOk )
    {
        std::cerr << err << "\n";
        return parse_rc;
    }
    if ( args.help_requested )
    {
        print_usage();
        return kExitOk;
    }
    const int val_rc = gen0_cli::validate_cli( args, err );
    if ( val_rc != kExitOk )
    {
        std::cerr << err << "\n";
        return val_rc;
    }
    if ( args.seen_verify_only )
    {
        return run_verify_only( args.verify_only_path );
    }
    if ( args.seen_emit_card_existing )
    {
        return run_emit_card_existing( args );
    }
    return run_write_gen0( args );
}
