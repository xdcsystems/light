// SPDX-License-Identifier: MIT
// Unit tests for core/bion_format.hpp (non-cyclic CRC32C, 64B alignment, zero padding, corruption & schema checks).

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "check.hpp"
#include "core/bion_format.hpp"
#include "suites.hpp"

namespace
{
    std::vector<uint8_t> build_valid_bion_v15( bion::HeaderV15& out_header, const uint64_t slow_len = 40u )
    {
        const uint64_t lengths[bion::kSecCount] = { 130u, 96u, 65u, slow_len, 19u };
        uint64_t offset = bion::kHeaderBytes;

        out_header = bion::HeaderV15{};
        std::memcpy( out_header.magic, bion::kMagic.data(), bion::kMagic.size() );
        out_header.format_version = bion::kFormatVersion;
        out_header.endian_marker = bion::kEndianMarker;
        out_header.header_bytes = bion::kHeaderBytes;
        out_header.generation_id = 7uLL;
        out_header.timestamp_utc_ns = 1700000000000000000uLL;
        out_header.struct_schema_hash = 0x1122334455667788uLL;
        out_header.active_neurons = 256u;
        out_header.active_compartments = 1280u;
        out_header.active_synapses = 8192u;
        out_header.min_axonal_delay_ticks = 4u;
        out_header.m_total_ref_mol[0] = 1.0;

        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            out_header.sections[i].section_id = i;
            out_header.sections[i].flags = 0u;
            out_header.sections[i].offset_bytes = offset;
            out_header.sections[i].length_bytes = lengths[i];
            offset = bion::align_up_64( offset + lengths[i] );
        }
        out_header.total_file_bytes = offset;

        std::vector<uint8_t> buf( static_cast<size_t>( offset ), 0u );
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            const bion::SectionEntry& sec = out_header.sections[i];
            for ( uint64_t k = 0u; k < sec.length_bytes; ++k )
            {
                buf[static_cast<size_t>( sec.offset_bytes + k )] = static_cast<uint8_t>( ( ( i + 1u ) * 37u + k ) & 0xFFu );
            }
        }

        const Status st = bion::finalize_header_v15( out_header, buf.data(), offset );
        if ( st.ok() )
        {
            std::memcpy( buf.data(), &out_header, sizeof( out_header ) );
        }
        return buf;
    }

    void check_valid_file_and_non_cyclic_crc( TestRun& t )
    {
        CHECK_EQ( t, bion::align_up_64( 0u ), 0u );
        CHECK_EQ( t, bion::align_up_64( 1u ), 64u );
        CHECK_EQ( t, bion::align_up_64( 64u ), 64u );
        CHECK_EQ( t, bion::align_up_64( 65u ), 128u );

        bion::HeaderV15 hdr{};
        const std::vector<uint8_t> file = build_valid_bion_v15( hdr );
        CHECK( t, bion::validate_header_v15( hdr, file.size() ).ok() );
        CHECK( t, bion::validate_file_v15( file.data(), file.size() ).ok() );
        CHECK( t, bion::validate_schema_compatibility( hdr, 0x1122334455667788uLL ).ok() );
        CHECK( t, !bion::validate_schema_compatibility( hdr, 0x9999999999999999uLL ).ok() );

        // Non-cyclic property: changing total_file_crc32c does NOT change compute_header_crc32c
        bion::HeaderV15 copy = hdr;
        copy.total_file_crc32c ^= 0xFFFFFFFFu;
        CHECK_EQ( t, bion::compute_header_crc32c( copy ), hdr.header_crc32c );
    }

    void check_corruption_detection( TestRun& t )
    {
        bion::HeaderV15 hdr{};
        const std::vector<uint8_t> clean = build_valid_bion_v15( hdr );

        // Flip 1 bit in header metadata
        std::vector<uint8_t> bad_hdr = clean;
        bad_hdr[24] ^= 0x01u;
        CHECK( t, !bion::validate_file_v15( bad_hdr.data(), bad_hdr.size() ).ok() );

        // Flip 1 bit in section payload
        std::vector<uint8_t> bad_sec = clean;
        bad_sec[static_cast<size_t>( hdr.sections[2].offset_bytes + 5u )] ^= 0x80u;
        CHECK( t, !bion::validate_file_v15( bad_sec.data(), bad_sec.size() ).ok() );

        // Non-zero byte in 64-byte padding tail must be rejected even if total_file_crc32c is recomputed
        std::vector<uint8_t> bad_pad = clean;
        const size_t pad_pos = static_cast<size_t>( hdr.sections[0].offset_bytes + hdr.sections[0].length_bytes );
        bad_pad[pad_pos] = 0xAAu;
        bion::HeaderV15 pad_hdr = hdr;
        pad_hdr.total_file_crc32c = bion::compute_total_file_crc32c( bad_pad.data(), bad_pad.size() );
        std::memcpy( bad_pad.data(), &pad_hdr, sizeof( pad_hdr ) );
        CHECK( t, !bion::validate_file_v15( bad_pad.data(), bad_pad.size() ).ok() );

        // Truncated file size mismatch
        CHECK( t, !bion::validate_file_v15( clean.data(), clean.size() - 64u ).ok() );
    }

    void check_bad_metadata_rejection( TestRun& t )
    {
        bion::HeaderV15 hdr{};
        const std::vector<uint8_t> clean = build_valid_bion_v15( hdr );

        // Bad magic
        bion::HeaderV15 bad_magic = hdr;
        bad_magic.magic[0] = 'X';
        CHECK( t, !bion::validate_header_v15( bad_magic, clean.size() ).ok() );

        // Bad version
        bion::HeaderV15 bad_ver = hdr;
        bad_ver.format_version = 14u;
        CHECK_EQ( t, bion::validate_header_v15( bad_ver, clean.size() ).code(), Errc::Unsupported );

        // Bad endian marker
        bion::HeaderV15 bad_endian = hdr;
        bad_endian.endian_marker = 0x3412u;
        CHECK_EQ( t, bion::validate_header_v15( bad_endian, clean.size() ).code(), Errc::Unsupported );

        // Unaligned section offset
        bion::HeaderV15 bad_align = hdr;
        bad_align.sections[1].offset_bytes += 8u;
        CHECK( t, !bion::validate_header_v15( bad_align, clean.size() ).ok() );

        // Neuron pool overflow (> 384)
        bion::HeaderV15 bad_neurons = hdr;
        bad_neurons.active_neurons = 385u;
        CHECK( t, !bion::validate_header_v15( bad_neurons, clean.size() ).ok() );
    }

    void check_invalid_ion_ref_rejection( TestRun& t )
    {
        bion::HeaderV15 hdr{};
        std::vector<uint8_t> clean = build_valid_bion_v15( hdr );

        // Zero molar reference is valid metadata
        bion::HeaderV15 zero_hdr = hdr;
        zero_hdr.m_total_ref_mol[0] = 0.0;
        zero_hdr.m_total_ref_mol[1] = 0.0;
        zero_hdr.m_total_ref_mol[2] = 0.0;
        zero_hdr.m_total_ref_mol[3] = 0.0;
        CHECK( t, bion::finalize_header_v15( zero_hdr, clean.data(), clean.size() ).ok() );
        std::memcpy( clean.data(), &zero_hdr, sizeof( zero_hdr ) );
        CHECK( t, bion::validate_header_v15( zero_hdr, clean.size() ).ok() );
        CHECK( t, bion::validate_file_v15( clean.data(), clean.size() ).ok() );

        const std::array<double, 5> bad_vals = {
            -1.0,
            -1e-12,
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
        };
        for ( size_t i = 0u; i < bad_vals.size(); ++i )
        {
            bion::HeaderV15 bad_hdr = zero_hdr;
            bad_hdr.m_total_ref_mol[i % 4u] = bad_vals[i];
            CHECK_EQ( t, bion::finalize_header_v15( bad_hdr, clean.data(), clean.size() ).code(), Errc::Invalid );
            CHECK_EQ( t, bion::validate_header_v15( bad_hdr, clean.size() ).code(), Errc::Invalid );

            std::vector<uint8_t> bad_file = clean;
            std::memcpy( bad_file.data(), &bad_hdr, sizeof( bad_hdr ) );
            CHECK_EQ( t, bion::validate_file_v15( bad_file.data(), bad_file.size() ).code(), Errc::Invalid );
        }
    }

    void check_section_reserved_and_flags_rejection( TestRun& t )
    {
        bion::HeaderV15 clean_hdr {};
        const std::vector<uint8_t> clean = build_valid_bion_v15( clean_hdr );

        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            bion::HeaderV15 bad_res = clean_hdr;
            bad_res.sections[i].reserved = 1u;
            bad_res.header_crc32c = bion::compute_header_crc32c( bad_res );
            const bion::HeaderV15 before_mut = bad_res;
            CHECK_EQ( t, bion::finalize_header_v15( bad_res, clean.data(), clean.size() ).code(), Errc::Invalid );
            CHECK( t, std::memcmp( &bad_res, &before_mut, sizeof( bad_res ) ) == 0 );
            CHECK_EQ( t, bion::validate_header_v15( bad_res, clean.size() ).code(), Errc::Invalid );

            std::vector<uint8_t> bad_res_file = clean;
            std::memcpy( bad_res_file.data(), &bad_res, sizeof( bad_res ) );
            CHECK_EQ( t, bion::validate_file_v15( bad_res_file.data(), bad_res_file.size() ).code(), Errc::Invalid );

            bion::HeaderV15 bad_flag = clean_hdr;
            bad_flag.sections[i].flags = ( i == bion::kSecSlowBioCurator ) ? ( 1u << 1 ) : 1u;
            bad_flag.header_crc32c = bion::compute_header_crc32c( bad_flag );
            const bion::HeaderV15 before_flag_mut = bad_flag;
            CHECK_EQ( t, bion::finalize_header_v15( bad_flag, clean.data(), clean.size() ).code(), Errc::Invalid );
            CHECK( t, std::memcmp( &bad_flag, &before_flag_mut, sizeof( bad_flag ) ) == 0 );
            CHECK_EQ( t, bion::validate_header_v15( bad_flag, clean.size() ).code(), Errc::Invalid );

            std::vector<uint8_t> bad_flag_file = clean;
            std::memcpy( bad_flag_file.data(), &bad_flag, sizeof( bad_flag ) );
            CHECK_EQ( t, bion::validate_file_v15( bad_flag_file.data(), bad_flag_file.size() ).code(), Errc::Invalid );
        }

        // Bit 0 (kSecFlagHasHorizonContract) on kSecSlowBioCurator with < 56B payload:
        // header validation accepts the flag, while full file validation rejects truncated horizon payload.
        bion::HeaderV15 short_flag_hdr = clean_hdr;
        short_flag_hdr.sections[bion::kSecSlowBioCurator].flags = bion::kSecFlagHasHorizonContract;
        std::vector<uint8_t> short_flag_file = clean;
        CHECK( t, bion::finalize_header_v15( short_flag_hdr, short_flag_file.data(), short_flag_file.size() ).ok() );
        std::memcpy( short_flag_file.data(), &short_flag_hdr, sizeof( short_flag_hdr ) );
        CHECK( t, bion::validate_header_v15( short_flag_hdr, short_flag_file.size() ).ok() );
        CHECK_EQ( t, bion::validate_file_v15( short_flag_file.data(), short_flag_file.size() ).code(), Errc::Invalid );

        // Bit 0 (kSecFlagHasHorizonContract) with a valid trailing 56-byte horizon contract passes full validation.
        bion::HeaderV15 ok_flag_hdr {};
        std::vector<uint8_t> ok_flag_file = build_valid_bion_v15( ok_flag_hdr, 64u );
        ok_flag_hdr.sections[bion::kSecSlowBioCurator].flags = bion::kSecFlagHasHorizonContract;
        const bion::SectionEntry& slow_sec = ok_flag_hdr.sections[bion::kSecSlowBioCurator];
        CHECK( t, slow_sec.length_bytes >= bion::kHorizonContractBytes );
        bion::BionHorizonContract hc {};
        hc.certified_step_start = 0uLL;
        hc.valid_horizon_steps = 100uLL;
        hc.current_step_idx = 0uLL;
        hc.dt_sec = 0.0005;
        hc.max_ion_drift_certified = 1.0e-12;
        hc.snapshot_reason = 1u;
        hc.backend_pair_mask = 1u;
        hc.reserved_zero = 0uLL;
        const uint64_t tail_off = slow_sec.offset_bytes + ( slow_sec.length_bytes - bion::kHorizonContractBytes );
        bion::serialize_horizon_contract_le( hc, ok_flag_file.data() + tail_off );
        CHECK( t, bion::finalize_header_v15( ok_flag_hdr, ok_flag_file.data(), ok_flag_file.size() ).ok() );
        std::memcpy( ok_flag_file.data(), &ok_flag_hdr, sizeof( ok_flag_hdr ) );
        CHECK( t, bion::validate_header_v15( ok_flag_hdr, ok_flag_file.size() ).ok() );
        CHECK( t, bion::validate_file_v15( ok_flag_file.data(), ok_flag_file.size() ).ok() );
    }
}  // namespace

void test_bion_format( TestRun& t )
{
    check_valid_file_and_non_cyclic_crc( t );
    check_corruption_detection( t );
    check_bad_metadata_rejection( t );
    check_invalid_ion_ref_rejection( t );
    check_section_reserved_and_flags_rejection( t );
}
