// SPDX-License-Identifier: MIT
// tools/bion_inspect.cpp -- inspect and verify .bion v15 and v16 snapshots using core/ contracts only.

#include <charconv>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/bion_format.hpp"
#include "core/bion_format_v16.hpp"
#include "core/file_io.hpp"

namespace
{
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
        const Status st = core::read_file_bytes( path, out_bytes, bion::kHeaderBytes, bion::kMaxBionFileBytes );
        if ( !st.ok() )
        {
            std::cerr << "Error: " << st.what() << ": " << path << "\n";
            return false;
        }
        return true;
    }

    void print_sections_array( const bion::SectionEntry* const sections, const uint32_t count )
    {
        std::cout << "sections:\n";
        for ( uint32_t i = 0U; i < count; ++i )
        {
            const bion::SectionEntry& sec = sections[i];
            std::cout << "  [" << i << "] id=" << sec.section_id << " flags=0x" << std::hex << std::setw( 8 )
                      << std::setfill( '0' ) << sec.flags << std::dec << " offset=" << sec.offset_bytes
                      << " length=" << sec.length_bytes << " crc32c=0x" << std::hex << std::setw( 8 )
                      << std::setfill( '0' ) << sec.section_crc32c << std::dec << "\n";
        }
    }

    template <typename HeaderT>
    void print_common_header( const HeaderT& hdr,
                              const uint32_t sec_count,
                              const uint32_t computed_hdr_crc )
    {
        std::cout << "format_version: " << hdr.format_version << "\n";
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
        print_sections_array( hdr.sections, sec_count );
        std::cout << "header_crc32c: 0x" << std::hex << std::setw( 8 ) << std::setfill( '0' ) << hdr.header_crc32c
                  << " (computed: 0x" << std::setw( 8 ) << computed_hdr_crc << ")\n";
        std::cout << "total_file_crc32c: 0x" << std::setw( 8 ) << std::setfill( '0' ) << hdr.total_file_crc32c
                  << std::dec << "\n";
    }

    void print_horizon( const bion::BionHorizonContract& horizon )
    {
        std::cout << "horizon: start=" << horizon.certified_step_start
                  << " valid_steps=" << horizon.valid_horizon_steps
                  << " current=" << horizon.current_step_idx
                  << " dt_sec=" << horizon.dt_sec
                  << " max_ion_drift_certified=" << horizon.max_ion_drift_certified
                  << " snapshot_reason=" << horizon.snapshot_reason
                  << " backend_pair_mask=0x" << std::hex << horizon.backend_pair_mask << std::dec << "\n";
    }

    int check_horizon_exit( const bool has_horizon, const bion::BionHorizonContract& horizon )
    {
        if ( !has_horizon )
        {
            return kExitOk;
        }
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
        return kExitOk;
    }

    int inspect_v15( const std::vector<uint8_t>& bytes,
                     const bool has_schema_hash,
                     const uint64_t expected_schema_hash,
                     const bool verify_only )
    {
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
        if ( !verify_only )
        {
            print_common_header( hdr, bion::kSecCount, bion::compute_header_crc32c( hdr ) );
            if ( has_horizon )
            {
                print_horizon( horizon );
            }
        }
        return check_horizon_exit( has_horizon, horizon );
    }

    int inspect_v16( const std::vector<uint8_t>& bytes,
                     const bool has_schema_hash,
                     const uint64_t expected_schema_hash,
                     const bool verify_only )
    {
        bion::HeaderV16 hdr{};
        std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );
        if ( has_schema_hash )
        {
            const Status schema_status =
                bion::validate_schema_compatibility_v16( bytes.data(), bytes.size(), expected_schema_hash );
            if ( !schema_status.ok() )
            {
                std::cerr << "Error: schema compatibility failed: " << schema_status.what() << "\n";
                return kExitError;
            }
        }
        bool has_horizon = false;
        bion::BionHorizonContract horizon{};
        const Status horizon_status = bion::extract_horizon_contract_v16( bytes.data(), bytes.size(), has_horizon, horizon );
        if ( !horizon_status.ok() )
        {
            std::cerr << "Error: invalid horizon contract: " << horizon_status.what() << "\n";
            return kExitError;
        }
        bool has_t1_r2 = false;
        bion::Tier1SchemaMetaV16R2 t1_meta{};
        const Status t1_status = bion::extract_tier1_meta_v16( bytes.data(), bytes.size(), has_t1_r2, t1_meta );
        if ( !t1_status.ok() )
        {
            std::cerr << "Error: invalid Tier 1 r2 metadata: " << t1_status.what() << "\n";
            return kExitError;
        }
        if ( !verify_only )
        {
            print_common_header( hdr, bion::kSecCountV16, bion::compute_header_crc32c_v16( hdr ) );
            if ( !has_t1_r2 )
            {
                std::cout << "tier1_schema_revision: 1\n";
            }
            if ( has_t1_r2 )
            {
                std::cout << "tier1_schema_revision: " << t1_meta.schema_revision << "\n"
                          << "integrator_mode: " << t1_meta.integrator_mode << " (euler)\n"
                          << "dt_us: " << t1_meta.dt_us << "\n"
                          << "soa_layout: " << t1_meta.state_bytes_per_neuron << "B/N (vw u32, I int32, ft u32)\n"
                          << "syn_layout: " << t1_meta.syn_bytes_per_edge << "B/edge (se u32, elig Q1."
                          << t1_meta.elig_frac_bits << ")\n"
                          << "tier1_neurons: " << t1_meta.tier1_neurons << "\n"
                          << "tier1_synapses: " << t1_meta.tier1_synapses << "\n";
            }
            if ( has_horizon )
            {
                print_horizon( horizon );
            }
        }
        return check_horizon_exit( has_horizon, horizon );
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

    bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
    const Status file_status = bion::validate_file_any( bytes.data(), bytes.size(), tag );
    if ( !file_status.ok() )
    {
        std::cerr << "Error: invalid BION file: " << file_status.what() << "\n";
        return kExitError;
    }
    if ( tag == bion::BionFormatTag::V16 )
    {
        return inspect_v16( bytes, has_schema_hash, expected_schema_hash, verify_only );
    }
    return inspect_v15( bytes, has_schema_hash, expected_schema_hash, verify_only );
}
