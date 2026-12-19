// SPDX-License-Identifier: MIT
// tools/bion_inspect.cpp -- inspect and verify .bion v15 snapshots using core/ contracts only.

#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/bion_format.hpp"
#include "core/crc32c.hpp"

namespace
{
    constexpr uint64_t kMaxBionFileBytes = 256ULL * 1024ULL * 1024ULL;
    constexpr int kExitOk = 0;
    constexpr int kExitError = 1;
    constexpr int kExitBadCli = 2;
    constexpr int kExitHorizonOrQuarantine = 4;

    void print_usage()
    {
        std::cerr << "Usage: bion_inspect <path.bion> [--schema-hash <hex64>] [--verify-only]\n";
    }

    bool parse_hex64( std::string_view text, uint64_t& out_value ) noexcept
    {
        if ( text.size() >= 2U && text[0] == '0' && ( text[1] == 'x' || text[1] == 'X' ) )
        {
            text.remove_prefix( 2U );
        }
        if ( text.empty() || text.size() > 16U )
        {
            return false;
        }
        const char* const first = text.data();
        const char* const last = first + text.size();
        uint64_t parsed = 0ULL;
        const std::from_chars_result res = std::from_chars( first, last, parsed, 16 );
        if ( res.ec != std::errc {} || res.ptr != last )
        {
            return false;
        }
        out_value = parsed;
        return true;
    }

    bool parse_args( const std::vector<std::string_view>& args,
                     std::string& out_path,
                     bool& out_has_schema,
                     uint64_t& out_schema_hash,
                     bool& out_verify_only )
    {
        out_path.clear();
        out_has_schema = false;
        out_schema_hash = 0ULL;
        out_verify_only = false;

        if ( args.size() < 2U )
        {
            return false;
        }

        for ( size_t i = 1U; i < args.size(); ++i )
        {
            const std::string_view arg = args[i];
            if ( arg == "--verify-only" )
            {
                out_verify_only = true;
                continue;
            }
            if ( arg == "--schema-hash" )
            {
                if ( out_has_schema || i + 1U >= args.size() )
                {
                    return false;
                }
                ++i;
                if ( !parse_hex64( args[i], out_schema_hash ) )
                {
                    return false;
                }
                out_has_schema = true;
                continue;
            }
            if ( !arg.empty() && arg[0] == '-' )
            {
                return false;
            }
            if ( !out_path.empty() )
            {
                return false;
            }
            out_path = arg;
        }
        return !out_path.empty();
    }

    bool read_file_bytes( const std::string& path, std::vector<uint8_t>& out_bytes )
    {
        std::ifstream ifs( path, std::ios::binary | std::ios::ate );
        if ( !ifs.is_open() )
        {
            std::cerr << "Error: cannot open file: " << path << "\n";
            return false;
        }
        const std::streampos end_pos = ifs.tellg();
        if ( end_pos < 0 )
        {
            std::cerr << "Error: failed to determine file size: " << path << "\n";
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>( end_pos );
        if ( file_size < bion::kHeaderBytes || file_size > kMaxBionFileBytes )
        {
            std::cerr << "Error: file size out of range (" << file_size << " bytes)\n";
            return false;
        }
        ifs.seekg( 0, std::ios::beg );
        out_bytes.resize( static_cast<size_t>( file_size ) );
        const std::streamsize byte_count = static_cast<std::streamsize>( out_bytes.size() );
        ifs.read( reinterpret_cast<char*>( out_bytes.data() ), byte_count );
        if ( ifs.gcount() != byte_count )
        {
            std::cerr << "Error: short read on file: " << path << "\n";
            return false;
        }
        return true;
    }

    void print_sections( const bion::HeaderV15& hdr )
    {
        std::cout << "sections:\n";
        for ( uint32_t i = 0U; i < bion::kSecCount; ++i )
        {
            const bion::SectionEntry& sec = hdr.sections[i];
            std::cout << "  [" << i << "] id=" << sec.section_id << " flags=0x" << std::hex << std::setw( 8 )
                      << std::setfill( '0' ) << sec.flags << std::dec << " offset=" << sec.offset_bytes
                      << " length=" << sec.length_bytes << " crc32c=0x" << std::hex << std::setw( 8 )
                      << std::setfill( '0' ) << sec.section_crc32c << std::dec << "\n";
        }
    }

    void print_header_summary( const bion::HeaderV15& hdr, const uint32_t computed_hdr_crc )
    {
        std::cout << "generation_id: " << hdr.generation_id << "\n";
        std::cout << "struct_schema_hash: 0x" << std::hex << std::setw( 16 ) << std::setfill( '0' )
                  << hdr.struct_schema_hash << std::dec << "\n";
        std::cout << "total_file_bytes: " << hdr.total_file_bytes << "\n";
        std::cout << "active_neurons: " << hdr.active_neurons << "\n";
        std::cout << "active_compartments: " << hdr.active_compartments << "\n";
        std::cout << "active_synapses: " << hdr.active_synapses << "\n";
        std::cout << "min_axonal_delay_ticks: " << hdr.min_axonal_delay_ticks << "\n";
        std::cout << std::setprecision( 12 ) << "m_total_ref_mol: [Na+=" << hdr.m_total_ref_mol[0]
                  << ", K+=" << hdr.m_total_ref_mol[1] << ", Ca2+=" << hdr.m_total_ref_mol[2]
                  << ", Cl-=" << hdr.m_total_ref_mol[3] << "]\n";
        print_sections( hdr );
        std::cout << "header_crc32c: 0x" << std::hex << std::setw( 8 ) << std::setfill( '0' ) << hdr.header_crc32c
                  << " (computed: 0x" << std::setw( 8 ) << computed_hdr_crc << ")\n";
        std::cout << "total_file_crc32c: 0x" << std::setw( 8 ) << std::setfill( '0' ) << hdr.total_file_crc32c
                  << std::dec << "\n";
    }
}  // namespace

int main( int argc, char** argv )
{
    std::string file_path;
    bool has_schema_hash = false;
    uint64_t expected_schema_hash = 0ULL;
    bool verify_only = false;

    if ( !parse_args( std::vector<std::string_view>( argv, argv + argc ), file_path, has_schema_hash, expected_schema_hash, verify_only ) )
    {
        print_usage();
        return kExitBadCli;
    }

    std::vector<uint8_t> bytes;
    if ( !read_file_bytes( file_path, bytes ) )
    {
        return kExitError;
    }

    const Status file_status = bion::validate_file_v15( bytes.data(), bytes.size() );
    if ( !file_status.ok() )
    {
        std::cerr << "Error: invalid BION v15 file: " << file_status.what() << "\n";
        return kExitError;
    }

    bion::HeaderV15 hdr{};
    std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );

    if ( has_schema_hash )
    {
        const Status schema_status = bion::validate_schema_compatibility( hdr, expected_schema_hash );
        if ( !schema_status.ok() )
        {
            std::cerr << "Error: schema hash mismatch: " << schema_status.what() << "\n";
            return kExitError;
        }
    }

    bool has_horizon = false;
    bion::BionHorizonContract horizon{};
    const Status horizon_status = bion::extract_horizon_contract_v15( bytes.data(), bytes.size(), has_horizon, horizon );
    if ( !horizon_status.ok() )
    {
        std::cerr << "Error: invalid horizon contract: " << horizon_status.what() << "\n";
        return kExitError;
    }

    const uint32_t computed_hdr_crc = core::crc32c( bytes.data(), bion::kHeaderBytes - 8U );
    if ( !verify_only )
    {
        print_header_summary( hdr, computed_hdr_crc );
        if ( has_horizon )
        {
            std::cout << "horizon: start=" << horizon.certified_step_start
                      << " valid_steps=" << horizon.valid_horizon_steps
                      << " current=" << horizon.current_step_idx
                      << " dt_sec=" << horizon.dt_sec
                      << " max_ion_drift_certified=" << horizon.max_ion_drift_certified
                      << " snapshot_reason=" << horizon.snapshot_reason
                      << " backend_pair_mask=0x" << std::hex << horizon.backend_pair_mask << std::dec << "\n";
        }
    }

    if ( has_horizon )
    {
        if ( horizon.snapshot_reason != bion::kSnapshotNormal )
        {
            std::cerr << "Quarantined snapshot: snapshot_reason=" << horizon.snapshot_reason << "\n";
            return kExitHorizonOrQuarantine;
        }
        if ( !bion::horizon_contract_within_bounds( horizon ) )
        {
            std::cerr << "Horizon exceeded: current_step_idx=" << horizon.current_step_idx
                      << " exceeds certified_step_start=" << horizon.certified_step_start
                      << " + valid_horizon_steps=" << horizon.valid_horizon_steps << "\n";
            return kExitHorizonOrQuarantine;
        }
    }
    return kExitOk;
}
