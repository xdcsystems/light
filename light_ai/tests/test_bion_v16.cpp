// SPDX-License-Identifier: MIT
// tests/test_bion_v16.cpp
// Unit tests for .bion v16 binary schema, one-way v15->v16 migration, fail-closed v16->v15 rejection,
// 64 MiB cap, BionReadScratch reuse, and 64-cycle A/B v16 checkpoint soak (0 FD delta).

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "check.hpp"
#include "core/bion_format.hpp"
#include "core/bion_format_v16.hpp"
#include "core/file_io.hpp"
#include "platform/unique_dir.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{
    constexpr uint64_t kTestSchemaHash = 0x1122334455667788uLL;

    bion::BionHorizonContract make_test_horizon( const uint32_t snapshot_reason ) noexcept
    {
        bion::BionHorizonContract hc{};
        hc.certified_step_start = 100uLL;
        hc.valid_horizon_steps = 5000uLL;
        hc.current_step_idx = 250uLL;
        hc.dt_sec = 0.0001;
        hc.max_ion_drift_certified = 1.0e-12;
        hc.snapshot_reason = snapshot_reason;
        hc.backend_pair_mask = 0x3u;
        return hc;
    }

    std::vector<uint8_t> build_v15_snapshot( const uint64_t gen_id,
                                             const uint32_t snapshot_reason,
                                             bion::HeaderV15& out_hdr )
    {
        const uint64_t sec_lens[bion::kSecCount] = { 130u, 96u, 65u, sizeof( bion::BionHorizonContract ) + 16u, 19u };
        uint64_t offset = bion::kHeaderBytes;

        out_hdr = bion::HeaderV15{};
        std::memcpy( out_hdr.magic, bion::kMagic.data(), bion::kMagic.size() );
        out_hdr.format_version = bion::kFormatVersion;
        out_hdr.endian_marker = bion::kEndianMarker;
        out_hdr.header_bytes = bion::kHeaderBytes;
        out_hdr.generation_id = gen_id;
        out_hdr.timestamp_utc_ns = 1700000000000000000uLL + gen_id;
        out_hdr.struct_schema_hash = kTestSchemaHash;
        out_hdr.active_neurons = 256u;
        out_hdr.active_compartments = 1280u;
        out_hdr.active_synapses = 8192u;
        out_hdr.min_axonal_delay_ticks = 4u;
        out_hdr.m_total_ref_mol[0] = 1.25;
        out_hdr.m_total_ref_mol[1] = 2.50;
        out_hdr.m_total_ref_mol[2] = 0.01;
        out_hdr.m_total_ref_mol[3] = 1.75;

        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            out_hdr.sections[i].section_id = i;
            out_hdr.sections[i].flags = ( i == bion::kSecSlowBioCurator ) ? bion::kSecFlagHasHorizonContract : 0u;
            out_hdr.sections[i].offset_bytes = offset;
            out_hdr.sections[i].length_bytes = sec_lens[i];
            offset = bion::align_up_64( offset + sec_lens[i] );
        }
        out_hdr.total_file_bytes = offset;

        std::vector<uint8_t> buf( static_cast<size_t>( offset ), 0u );
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            const bion::SectionEntry& sec = out_hdr.sections[i];
            for ( uint64_t k = 0u; k < sec.length_bytes; ++k )
            {
                buf[static_cast<size_t>( sec.offset_bytes + k )] = static_cast<uint8_t>( ( ( i + 1u ) * 29u + k + gen_id ) & 0xFFu );
            }
        }
        const bion::BionHorizonContract hc = make_test_horizon( snapshot_reason );
        const bion::SectionEntry& slow_sec = out_hdr.sections[bion::kSecSlowBioCurator];
        const uint64_t tail_off = slow_sec.offset_bytes + ( slow_sec.length_bytes - bion::kHorizonContractBytes );
        bion::serialize_horizon_contract_le( hc, buf.data() + tail_off );

        const Status st = bion::finalize_header_v15( out_hdr, buf.data(), offset );
        if ( st.ok() )
        {
            std::memcpy( buf.data(), &out_hdr, sizeof( out_hdr ) );
        }
        return buf;
    }

    std::vector<uint8_t> build_v16_snapshot( const uint64_t gen_id,
                                             const uint32_t snapshot_reason,
                                             bion::HeaderV16& out_hdr )
    {
        bion::HeaderV15 base_hdr{};
        const std::vector<uint8_t> v15 = build_v15_snapshot( gen_id, snapshot_reason, base_hdr );
        const std::array<uint8_t, 80> csr_blob = { 0x11u, 0x22u, 0x33u, 0x44u };
        const std::array<uint8_t, 128> adex_blob = { 0x55u, 0x66u, 0x77u, 0x88u };
        const std::array<uint8_t, 72> shadow_blob = { 0x99u, 0xAAu, 0xBBu, 0xCCu };

        bion::Tier1SectionBlobs t1{};
        t1.csr_data = csr_blob.data();
        t1.csr_bytes = csr_blob.size();
        t1.adex_data = adex_blob.data();
        t1.adex_bytes = adex_blob.size();
        t1.shadow_data = shadow_blob.data();
        t1.shadow_bytes = shadow_blob.size();

        std::vector<uint8_t> v16;
        const Status st = bion::migrate_v15_to_v16( v15.data(), v15.size(), t1, v16 );
        if ( st.ok() && v16.size() >= sizeof( out_hdr ) )
        {
            std::memcpy( &out_hdr, v16.data(), sizeof( out_hdr ) );
        }
        return v16;
    }

    bool write_raw_file( const std::string& path, const std::vector<uint8_t>& bytes ) noexcept
    {
        const light_ai::platform::UniqueFd fd( ::open( path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644 ) );
        if ( !fd.valid() )
        {
            return false;
        }
        const ssize_t wr = ::write( fd.get(), bytes.data(), bytes.size() );
        return wr == static_cast<ssize_t>( bytes.size() );
    }

    int count_open_fds() noexcept
    {
        const light_ai::platform::UniqueDir dir( ::opendir( "/proc/self/fd" ) );
        if ( !dir.valid() )
        {
            return -1;
        }
        int count = 0;
        const dirent* ent = ::readdir( dir.get() );
        while ( ent != nullptr )
        {
            if ( ent->d_name[0] != '.' )
            {
                ++count;
            }
            ent = ::readdir( dir.get() );
        }
        return count;
    }

    void remove_dir_files( const std::string& dir_path ) noexcept
    {
        const light_ai::platform::UniqueDir dir( ::opendir( dir_path.c_str() ) );
        if ( !dir.valid() )
        {
            return;
        }
        const dirent* ent = ::readdir( dir.get() );
        while ( ent != nullptr )
        {
            if ( ent->d_name[0] != '.' )
            {
                const std::string full = dir_path + "/" + ent->d_name;
                static_cast<void>( ::unlink( full.c_str() ) );
            }
            ent = ::readdir( dir.get() );
        }
        static_cast<void>( ::rmdir( dir_path.c_str() ) );
    }

    void check_v16_layout_and_roundtrip( TestRun& t )
    {
        CHECK_EQ( t, sizeof( bion::HeaderV16 ), static_cast<size_t>( 384u ) );
        CHECK_EQ( t, bion::kHeaderBytesV16, 384u );

        bion::HeaderV16 hdr{};
        const std::vector<uint8_t> v16 = build_v16_snapshot( 7uLL, bion::kSnapshotNormal, hdr );
        CHECK( t, !v16.empty() );
        CHECK_EQ( t, v16.size() % bion::kSectionAlignBytes, static_cast<size_t>( 0u ) );
        for ( const bion::SectionEntry& sec : hdr.sections )
        {
            CHECK_EQ( t, sec.offset_bytes % bion::kSectionAlignBytes, 0uLL );
        }
        CHECK_EQ( t, static_cast<uint8_t>( bion::detect_bion_version( v16.data(), v16.size() ) ),
                  static_cast<uint8_t>( bion::BionFormatTag::V16 ) );
        CHECK( t, bion::validate_header_v16( hdr, v16.size() ).ok() );
        CHECK( t, bion::validate_file_v16( v16.data(), v16.size() ).ok() );
        CHECK( t, bion::validate_schema_compatibility_v16( hdr, kTestSchemaHash ).ok() );
        CHECK( t, !bion::validate_schema_compatibility_v16( hdr, 0xDEADBEEFuLL ).ok() );

        bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
        CHECK( t, bion::validate_file_any( v16.data(), v16.size(), tag ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( tag ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );

        // v15 validator must fail closed with Unsupported on v16 file.
        const Status v15_st = bion::validate_file_v15( v16.data(), v16.size() );
        CHECK_EQ( t, static_cast<int>( v15_st.code() ), static_cast<int>( Errc::Unsupported ) );

        // Non-cyclic CRC check.
        bion::HeaderV16 copy = hdr;
        copy.total_file_crc32c ^= 0xFFFFFFFFu;
        CHECK_EQ( t, bion::compute_header_crc32c_v16( copy ), hdr.header_crc32c );

        // Horizon contract preserved in section 3.
        bool has_horizon = false;
        bion::BionHorizonContract hc{};
        CHECK( t, bion::extract_horizon_contract_v16( v16.data(), v16.size(), has_horizon, hc ).ok() );
        CHECK( t, has_horizon );
        CHECK_EQ( t, hc.current_step_idx, 250uLL );
        CHECK_EQ( t, hc.snapshot_reason, bion::kSnapshotNormal );

        // BionReadScratch reserve honors 64 MiB cap.
        bion::BionReadScratch scratch;
        CHECK( t, scratch.reserve( 4096u ).ok() );
        CHECK( t, scratch.capacity() >= 4096u );
        CHECK_EQ( t, static_cast<int>( scratch.reserve( static_cast<size_t>( bion::kMaxBionFileBytes + 64uLL ) ).code() ),
                  static_cast<int>( Errc::Invalid ) );
    }

    void check_v16_corruption_and_bounds( TestRun& t )
    {
        bion::HeaderV16 hdr{};
        const std::vector<uint8_t> clean = build_v16_snapshot( 10uLL, bion::kSnapshotNormal, hdr );
        CHECK( t, clean.size() >= bion::kHeaderBytesV16 );
        if ( clean.size() < bion::kHeaderBytesV16 )
        {
            return;
        }

        // Flip header metadata bit.
        std::vector<uint8_t> bad_hdr = clean;
        bad_hdr[24] ^= 0x01u;
        CHECK( t, !bion::validate_file_v16( bad_hdr.data(), bad_hdr.size() ).ok() );

        // Flip Tier 1 AdEx state payload bit.
        std::vector<uint8_t> bad_t1 = clean;
        bad_t1[static_cast<size_t>( hdr.sections[bion::kSecTier1AdexState].offset_bytes + 3u )] ^= 0x40u;
        CHECK( t, !bion::validate_file_v16( bad_t1.data(), bad_t1.size() ).ok() );

        // Non-zero reserved_zero rejected even with recomputed header CRC.
        std::vector<uint8_t> bad_res = clean;
        bion::HeaderV16 res_hdr = hdr;
        res_hdr.reserved_zero[2] = 1uLL;
        res_hdr.header_crc32c = bion::compute_header_crc32c_v16( res_hdr );
        std::memcpy( bad_res.data(), &res_hdr, sizeof( res_hdr ) );
        CHECK( t, !bion::validate_file_v16( bad_res.data(), bad_res.size() ).ok() );

        // Unknown section 3 flag bit rejected even with recomputed header CRC.
        std::vector<uint8_t> bad_flag = clean;
        bion::HeaderV16 flag_hdr = hdr;
        flag_hdr.sections[bion::kSecV16SlowBioCurator].flags |= ( 1u << 7 );
        flag_hdr.header_crc32c = bion::compute_header_crc32c_v16( flag_hdr );
        std::memcpy( bad_flag.data(), &flag_hdr, sizeof( flag_hdr ) );
        CHECK( t, !bion::validate_file_v16( bad_flag.data(), bad_flag.size() ).ok() );

        // Non-zero byte in 64B padding tail rejected even with recomputed total_file_crc32c.
        std::vector<uint8_t> bad_pad = clean;
        const size_t pad_pos = static_cast<size_t>( hdr.sections[bion::kSecTier1CsrTopology].offset_bytes +
                                                    hdr.sections[bion::kSecTier1CsrTopology].length_bytes );
        bad_pad[pad_pos] = 0x5Au;
        bion::HeaderV16 pad_hdr = hdr;
        pad_hdr.total_file_crc32c = bion::compute_total_file_crc32c_v16( bad_pad.data(), bad_pad.size() );
        std::memcpy( bad_pad.data(), &pad_hdr, sizeof( pad_hdr ) );
        CHECK( t, !bion::validate_file_v16( bad_pad.data(), bad_pad.size() ).ok() );

        // Truncated file and oversize > 64 MiB cap rejected across header and file validators.
        CHECK( t, !bion::validate_file_v16( clean.data(), clean.size() - 64u ).ok() );
        CHECK_EQ( t, static_cast<int>( bion::validate_header_v16( hdr, bion::kMaxBionFileBytes + 64uLL ).code() ),
                  static_cast<int>( Errc::Invalid ) );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( clean.data(), bion::kMaxBionFileBytes + 64uLL ).code() ),
                  static_cast<int>( Errc::Invalid ) );
    }

    void check_v15_to_v16_migration_and_zero_mutation( TestRun& t )
    {
        bion::HeaderV15 hdr15{};
        const std::vector<uint8_t> v15 = build_v15_snapshot( 3uLL, bion::kSnapshotNormal, hdr15 );

        // Empty Tier 1 migration succeeds with 0-length Tier 1 sections.
        const bion::Tier1SectionBlobs empty_t1{};
        std::vector<uint8_t> v16_empty;
        CHECK( t, bion::migrate_v15_to_v16( v15.data(), v15.size(), empty_t1, v16_empty ).ok() );
        CHECK( t, bion::validate_file_v16( v16_empty.data(), v16_empty.size() ).ok() );

        bion::HeaderV16 hdr16{};
        std::memcpy( &hdr16, v16_empty.data(), sizeof( hdr16 ) );
        CHECK_EQ( t, hdr16.sections[bion::kSecTier1CsrTopology].length_bytes, 0uLL );
        CHECK_EQ( t, hdr16.sections[bion::kSecTier1AdexState].length_bytes, 0uLL );
        CHECK_EQ( t, hdr16.sections[bion::kSecTier1ShadowWeights].length_bytes, 0uLL );
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            const bion::SectionEntry& s15 = hdr15.sections[i];
            const bion::SectionEntry& s16 = hdr16.sections[i];
            CHECK_EQ( t, s16.length_bytes, s15.length_bytes );
            CHECK( t, std::equal( v15.begin() + static_cast<ptrdiff_t>( s15.offset_bytes ),
                                  v15.begin() + static_cast<ptrdiff_t>( s15.offset_bytes + s15.length_bytes ),
                                  v16_empty.begin() + static_cast<ptrdiff_t>( s16.offset_bytes ) ) );
        }

        // Passing v16 to migrate_v15_to_v16 fails closed with Unsupported and zero out_v16 mutation.
        const std::vector<uint8_t> sentinel = { 0xDEu, 0xADu, 0xBEu, 0xEFu };
        std::vector<uint8_t> out_guard = sentinel;
        const Status dup_st = bion::migrate_v15_to_v16( v16_empty.data(), v16_empty.size(), empty_t1, out_guard );
        CHECK_EQ( t, static_cast<int>( dup_st.code() ), static_cast<int>( Errc::Unsupported ) );
        CHECK( t, out_guard == sentinel );

        // Oversized Tier 1 blob fails closed with Invalid and zero mutation.
        const uint8_t dummy = 0u;
        bion::Tier1SectionBlobs huge_t1{};
        huge_t1.csr_data = &dummy;
        huge_t1.csr_bytes = bion::kMaxBionFileBytes + 64uLL;
        const Status huge_st = bion::migrate_v15_to_v16( v15.data(), v15.size(), huge_t1, out_guard );
        CHECK_EQ( t, static_cast<int>( huge_st.code() ), static_cast<int>( Errc::Invalid ) );
        CHECK( t, out_guard == sentinel );

        // Null Tier 1 data with non-zero length fails closed with zero mutation.
        bion::Tier1SectionBlobs bad_t1{};
        bad_t1.csr_data = nullptr;
        bad_t1.csr_bytes = 64uLL;
        const Status bad_st = bion::migrate_v15_to_v16( v15.data(), v15.size(), bad_t1, out_guard );
        CHECK_EQ( t, static_cast<int>( bad_st.code() ), static_cast<int>( Errc::Invalid ) );
        CHECK( t, out_guard == sentinel );
    }

    void check_ab_writer_downgrade_rejection( TestRun& t )
    {
        char tmpl[] = "/tmp/light_ai_v16_dg_XXXXXX";
        const char* const dir_cstr = ::mkdtemp( tmpl );
        CHECK( t, dir_cstr != nullptr );
        if ( dir_cstr == nullptr )
        {
            return;
        }
        const std::string dir_path( dir_cstr );

        biocore::BionAbConfig cfg{};
        cfg.state_dir = dir_path;
        cfg.expected_schema_hash = kTestSchemaHash;
        cfg.min_free_margin_bytes = 0uLL;

        biocore::BionAbWriter writer( cfg );
        CHECK( t, writer.arm_fresh_state().ok() );

        bion::HeaderV15 h15_1{};
        const std::vector<uint8_t> v15_g1 = build_v15_snapshot( 1uLL, bion::kSnapshotNormal, h15_1 );
        biocore::BionSlotId written = biocore::BionSlotId::None;
        CHECK( t, writer.write_next_slot( v15_g1.data(), v15_g1.size(), written ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( writer.active_format() ), static_cast<uint8_t>( bion::BionFormatTag::V15 ) );

        bion::HeaderV16 h16_2{};
        const std::vector<uint8_t> v16_g2 = build_v16_snapshot( 2uLL, bion::kSnapshotNormal, h16_2 );
        CHECK( t, writer.write_next_slot( v16_g2.data(), v16_g2.size(), written ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( writer.active_format() ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );
        const biocore::BionSlotId slot_before = writer.active_slot();

        // Attempting to write v15 gen 3 after v16 gen 2 MUST fail closed with Unsupported and zero state mutation.
        bion::HeaderV15 h15_3{};
        const std::vector<uint8_t> v15_g3 = build_v15_snapshot( 3uLL, bion::kSnapshotNormal, h15_3 );
        biocore::BionSlotId dg_slot = biocore::BionSlotId::SlotA;
        const Status dg_st = writer.write_next_slot( v15_g3.data(), v15_g3.size(), dg_slot );
        CHECK_EQ( t, static_cast<int>( dg_st.code() ), static_cast<int>( Errc::Unsupported ) );
        CHECK_EQ( t, static_cast<uint8_t>( dg_slot ), static_cast<uint8_t>( biocore::BionSlotId::None ) );
        CHECK_EQ( t, writer.active_generation_id(), 2uLL );
        CHECK_EQ( t, static_cast<uint8_t>( writer.active_slot() ), static_cast<uint8_t>( slot_before ) );
        CHECK_EQ( t, static_cast<uint8_t>( writer.active_format() ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );

        // Explicit reject_v16_to_v15_downgrade helper check.
        CHECK_EQ( t, static_cast<int>( bion::reject_v16_to_v15_downgrade( v16_g2.data(), v16_g2.size() ).code() ),
                  static_cast<int>( Errc::Unsupported ) );

        remove_dir_files( dir_path );
    }

    void check_mixed_slot_recovery_downgrade_rejection( TestRun& t )
    {
        char tmpl[] = "/tmp/light_ai_v16_mix_XXXXXX";
        const char* const dir_cstr = ::mkdtemp( tmpl );
        CHECK( t, dir_cstr != nullptr );
        if ( dir_cstr == nullptr )
        {
            return;
        }
        const std::string dir_path( dir_cstr );

        bion::HeaderV16 h16_5{};
        const std::vector<uint8_t> v16_g5 = build_v16_snapshot( 5uLL, bion::kSnapshotNormal, h16_5 );
        bion::HeaderV15 h15_6{};
        const std::vector<uint8_t> v15_g6 = build_v15_snapshot( 6uLL, bion::kSnapshotNormal, h15_6 );
        bion::HeaderV15 h15_5{};
        const std::vector<uint8_t> v15_g5 = build_v15_snapshot( 5uLL, bion::kSnapshotNormal, h15_5 );
        bion::HeaderV16 h16_6{};
        const std::vector<uint8_t> v16_g6 = build_v16_snapshot( 6uLL, bion::kSnapshotNormal, h16_6 );

        biocore::BionAbConfig cfg{};
        cfg.state_dir = dir_path;
        cfg.expected_schema_hash = kTestSchemaHash;
        cfg.min_free_margin_bytes = 0uLL;

        // Case 1: slot_A = v16(gen 5), slot_B = v15(gen 6) -> fail closed with Unsupported, writer disarmed.
        CHECK( t, write_raw_file( dir_path + "/slot_A.bion", v16_g5 ) );
        CHECK( t, write_raw_file( dir_path + "/slot_B.bion", v15_g6 ) );
        biocore::BionAbWriter w1( cfg );
        biocore::BionRecoveryResult rec{};
        CHECK_EQ( t, static_cast<int>( w1.recover_latest( rec ).code() ), static_cast<int>( Errc::Unsupported ) );
        CHECK( t, !w1.ready_for_writes() );

        // Case 2: equal gen tie (slot_A = v15(gen 5), slot_B = v16(gen 5)) -> fail closed with Unsupported.
        CHECK( t, write_raw_file( dir_path + "/slot_A.bion", v15_g5 ) );
        CHECK( t, write_raw_file( dir_path + "/slot_B.bion", v16_g5 ) );
        biocore::BionAbWriter w2( cfg );
        CHECK_EQ( t, static_cast<int>( w2.recover_latest( rec ).code() ), static_cast<int>( Errc::Unsupported ) );
        CHECK( t, !w2.ready_for_writes() );

        // Case 3: valid forward migration (slot_A = v15(gen 5), slot_B = v16(gen 6)) -> recovers SlotB v16.
        CHECK( t, write_raw_file( dir_path + "/slot_B.bion", v16_g6 ) );
        biocore::BionAbWriter w3( cfg );
        CHECK( t, w3.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.active_slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotB ) );
        CHECK_EQ( t, static_cast<uint8_t>( rec.format_tag ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );
        CHECK_EQ( t, rec.generation_id, 6uLL );
        CHECK( t, w3.ready_for_writes() );

        remove_dir_files( dir_path );
    }

    void check_ab_writer_v16_soak_and_postmortem( TestRun& t )
    {
        char tmpl[] = "/tmp/light_ai_v16_soak_XXXXXX";
        const char* const dir_cstr = ::mkdtemp( tmpl );
        CHECK( t, dir_cstr != nullptr );
        if ( dir_cstr == nullptr )
        {
            return;
        }
        const std::string dir_path( dir_cstr );

        const int fd_before = count_open_fds();
        {
        biocore::BionAbConfig cfg{};
        cfg.state_dir = dir_path;
        cfg.expected_schema_hash = kTestSchemaHash;
        cfg.min_free_margin_bytes = 0uLL;

        biocore::BionAbWriter writer( cfg );
        CHECK( t, writer.arm_fresh_state().ok() );

        size_t high_water_cap = 0u;
        for ( uint64_t gen = 1uLL; gen <= 64uLL; ++gen )
        {
            bion::HeaderV16 hdr{};
            const std::vector<uint8_t> snap = build_v16_snapshot( gen, bion::kSnapshotNormal, hdr );
            biocore::BionSlotId slot = biocore::BionSlotId::None;
            CHECK( t, writer.write_next_slot( snap.data(), snap.size(), slot ).ok() );
            const biocore::BionSlotId expected_slot = ( ( gen & 1uLL ) != 0uLL ) ? biocore::BionSlotId::SlotA : biocore::BionSlotId::SlotB;
            CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( expected_slot ) );
            if ( ( gen % 8uLL ) == 0uLL )
            {
                biocore::BionRecoveryResult rec{};
                CHECK( t, writer.recover_latest( rec ).ok() );
                CHECK_EQ( t, rec.generation_id, gen );
                CHECK_EQ( t, static_cast<uint8_t>( rec.format_tag ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );
                if ( high_water_cap == 0u )
                {
                    high_water_cap = writer.read_scratch_capacity();
                }
                CHECK( t, high_water_cap > 0u );
                CHECK_EQ( t, writer.read_scratch_capacity(), high_water_cap );
            }
        }

        // Quarantined post-mortem supports v16, validates on disk, and rejects Normal v16.
        bion::HeaderV16 q_hdr{};
        const std::vector<uint8_t> q_snap = build_v16_snapshot( 99uLL, bion::kSnapshotCanaryMismatch, q_hdr );
        std::string pm_path;
        CHECK( t, biocore::write_quarantined_postmortem( dir_path, 250uLL, q_snap.data(), q_snap.size(), pm_path ).ok() );
        CHECK( t, !pm_path.empty() );
        std::vector<uint8_t> pm_bytes;
        CHECK( t, core::read_file_bytes( pm_path, pm_bytes, bion::kHeaderBytesV16, bion::kMaxBionFileBytes ).ok() );
        CHECK( t, bion::validate_file_v16( pm_bytes.data(), pm_bytes.size() ).ok() );

        bion::HeaderV16 n_hdr{};
        const std::vector<uint8_t> n_snap = build_v16_snapshot( 100uLL, bion::kSnapshotNormal, n_hdr );
        std::string bad_pm;
        CHECK( t, !biocore::write_quarantined_postmortem( dir_path, 251uLL, n_snap.data(), n_snap.size(), bad_pm ).ok() );

        }
        const int fd_after = count_open_fds();
        CHECK_EQ( t, fd_after, fd_before );

        remove_dir_files( dir_path );
    }

    struct ScopedTempDir
    {
        std::string path;

        explicit ScopedTempDir( const char* const prefix )
        {
            const std::string tmpl = std::string( prefix ) + "_XXXXXX";
            std::vector<char> buf( tmpl.begin(), tmpl.end() );
            buf.push_back( '\0' );
            const char* const created = ::mkdtemp( buf.data() );
            if ( created != nullptr )
            {
                path.assign( created );
            }
        }

        ScopedTempDir( const ScopedTempDir& ) = delete;
        ScopedTempDir& operator=( const ScopedTempDir& ) = delete;
        ScopedTempDir( ScopedTempDir&& ) = delete;
        ScopedTempDir& operator=( ScopedTempDir&& ) = delete;

        ~ScopedTempDir()
        {
            if ( !path.empty() )
            {
                remove_dir_files( path );
            }
        }

        bool valid() const noexcept { return !path.empty(); }
    };

    enum class CorruptKind : uint8_t
    {
        Zeroed12 = 0,
        ZeroedFull = 1,
        BadMagic = 2,
        BadPayload = 3,
        TruncEmpty = 4,
        Trunc11 = 5,
        TruncMidHeader = 6,
        TruncMidSection = 7,
    };

    std::vector<uint8_t> make_versioned_stub( const char ( &magic )[8], const uint16_t version, const size_t total_len )
    {
        std::vector<uint8_t> buf( total_len, 0u );
        if ( total_len >= 12u )
        {
            std::memcpy( buf.data(), magic, 8u );
            std::memcpy( buf.data() + 8u, &version, sizeof( version ) );
            const uint16_t endian = bion::kEndianMarker;
            std::memcpy( buf.data() + 10u, &endian, sizeof( endian ) );
        }
        return buf;
    }

    std::vector<uint8_t> resign_v16_header( const std::vector<uint8_t>& base, const bion::HeaderV16& mutated_hdr )
    {
        std::vector<uint8_t> out = base;
        bion::HeaderV16 hdr = mutated_hdr;
        hdr.total_file_crc32c = bion::compute_total_file_crc32c_v16( out.data(), out.size() );
        hdr.header_crc32c = bion::compute_header_crc32c_v16( hdr );
        std::memcpy( out.data(), &hdr, sizeof( hdr ) );
        return out;
    }

    std::vector<uint8_t> make_corrupt_variant( const std::vector<uint8_t>& healthy,
                                               const size_t payload_flip_off,
                                               const CorruptKind kind )
    {
        switch ( kind )
        {
            case CorruptKind::Zeroed12:
                return std::vector<uint8_t>( 12u, 0u );
            case CorruptKind::ZeroedFull:
                return std::vector<uint8_t>( healthy.size(), 0u );
            case CorruptKind::BadMagic:
            {
                std::vector<uint8_t> out = healthy;
                constexpr std::array<uint8_t, 8> bad_magic = { { 'X', 'B', 'A', 'D', '!', '?', '1', '2' } };
                std::memcpy( out.data(), bad_magic.data(), bad_magic.size() );
                return out;
            }
            case CorruptKind::BadPayload:
            {
                std::vector<uint8_t> out = healthy;
                if ( payload_flip_off < out.size() )
                {
                    out[payload_flip_off] ^= 0x40u;
                }
                return out;
            }
            case CorruptKind::TruncEmpty:
                return {};
            case CorruptKind::Trunc11:
                return std::vector<uint8_t>( healthy.begin(), healthy.begin() + 11 );
            case CorruptKind::TruncMidHeader:
                return std::vector<uint8_t>( healthy.begin(), healthy.begin() + 100 );
            case CorruptKind::TruncMidSection:
                return std::vector<uint8_t>( healthy.begin(), healthy.end() - 80 );
        }
        return {};
    }

    void assert_recovers_healthy_slot( TestRun& t,
                                       const std::string& dir,
                                       const std::vector<uint8_t>& healthy,
                                       const std::vector<uint8_t>& corrupt,
                                       const bool corrupt_in_a,
                                       const bion::BionFormatTag expected_tag,
                                       const uint64_t expected_gen )
    {
        const std::string path_a = dir + "/slot_A.bion";
        const std::string path_b = dir + "/slot_B.bion";
        CHECK( t, write_raw_file( path_a, corrupt_in_a ? corrupt : healthy ) );
        CHECK( t, write_raw_file( path_b, corrupt_in_a ? healthy : corrupt ) );

        biocore::BionAbConfig cfg{};
        cfg.state_dir = dir;
        cfg.expected_schema_hash = kTestSchemaHash;
        cfg.min_free_margin_bytes = 0uLL;

        biocore::BionAbWriter writer( cfg );
        biocore::BionRecoveryResult rec{};
        const Status st = writer.recover_latest( rec );
        CHECK( t, st.ok() );
        const biocore::BionSlotId expected_slot =
            corrupt_in_a ? biocore::BionSlotId::SlotB : biocore::BionSlotId::SlotA;
        CHECK_EQ( t, static_cast<uint8_t>( rec.active_slot ), static_cast<uint8_t>( expected_slot ) );
        CHECK_EQ( t, static_cast<uint8_t>( rec.format_tag ), static_cast<uint8_t>( expected_tag ) );
        CHECK_EQ( t, rec.generation_id, expected_gen );
        CHECK( t, rec.bytes == healthy );
        CHECK( t, writer.ready_for_writes() );
    }

    void check_ab_corrupt_slot_fallback( TestRun& t )
    {
        const ScopedTempDir tmp( "/tmp/light_ai_v16_failover" );
        CHECK( t, tmp.valid() );
        if ( !tmp.valid() )
        {
            return;
        }

        bion::HeaderV15 h15{};
        const std::vector<uint8_t> v15 = build_v15_snapshot( 5uLL, bion::kSnapshotNormal, h15 );
        const size_t flip_v15 = static_cast<size_t>( h15.sections[bion::kSecSlowBioCurator].offset_bytes );

        bion::HeaderV16 h16{};
        const std::vector<uint8_t> v16 = build_v16_snapshot( 7uLL, bion::kSnapshotNormal, h16 );
        const size_t flip_v16 = static_cast<size_t>( h16.sections[bion::kSecTier1AdexState].offset_bytes );

        // Direct B1 contract: garbage magic and zeroed >=12B buffers return Errc::Invalid (never Unsupported).
        bion::BionFormatTag tag = bion::BionFormatTag::V16;
        const std::vector<uint8_t> bad_magic_v16 = make_corrupt_variant( v16, flip_v16, CorruptKind::BadMagic );
        const std::vector<uint8_t> zero12 = make_corrupt_variant( v16, flip_v16, CorruptKind::Zeroed12 );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_any( bad_magic_v16.data(), bad_magic_v16.size(), tag ).code() ),
                  static_cast<int>( Errc::Invalid ) );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_any( zero12.data(), zero12.size(), tag ).code() ),
                  static_cast<int>( Errc::Invalid ) );
        CHECK_EQ( t, static_cast<uint8_t>( tag ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );

        constexpr std::array<CorruptKind, 8> kinds = {
            CorruptKind::Zeroed12,   CorruptKind::ZeroedFull,     CorruptKind::BadMagic,       CorruptKind::BadPayload,
            CorruptKind::TruncEmpty, CorruptKind::Trunc11,        CorruptKind::TruncMidHeader, CorruptKind::TruncMidSection,
        };
        for ( const CorruptKind kind : kinds )
        {
            const std::vector<uint8_t> c15 = make_corrupt_variant( v15, flip_v15, kind );
            assert_recovers_healthy_slot( t, tmp.path, v15, c15, true, bion::BionFormatTag::V15, 5uLL );
            assert_recovers_healthy_slot( t, tmp.path, v15, c15, false, bion::BionFormatTag::V15, 5uLL );

            const std::vector<uint8_t> c16 = make_corrupt_variant( v16, flip_v16, kind );
            assert_recovers_healthy_slot( t, tmp.path, v16, c16, true, bion::BionFormatTag::V16, 7uLL );
            assert_recovers_healthy_slot( t, tmp.path, v16, c16, false, bion::BionFormatTag::V16, 7uLL );
        }
    }

    void check_garbage_backup_falls_back_to_seed( TestRun& t )
    {
        const ScopedTempDir root( "/tmp/light_ai_v16_seed" );
        CHECK( t, root.valid() );
        if ( !root.valid() )
        {
            return;
        }
        const std::string state_dir = root.path + "/state";
        const std::string backup_dir = root.path + "/backup";
        const std::string seed_path = root.path + "/seed_genome.bion";
        CHECK_EQ( t, ::mkdir( state_dir.c_str(), 0755 ), 0 );
        CHECK_EQ( t, ::mkdir( backup_dir.c_str(), 0755 ), 0 );

        bion::HeaderV16 h_seed{};
        const std::vector<uint8_t> seed_v16 = build_v16_snapshot( 0uLL, bion::kSnapshotNormal, h_seed );
        CHECK( t, write_raw_file( seed_path, seed_v16 ) );

        // Place garbage-magic and zeroed .bion files in backup_dir and truncated slots in state_dir.
        const std::vector<uint8_t> garbage( 512u, 0xABu );
        const std::vector<uint8_t> zeroed( 64u, 0u );
        const std::vector<uint8_t> trunc11( 11u, 0x55u );
        CHECK( t, write_raw_file( backup_dir + "/garbage_magic.bion", garbage ) );
        CHECK( t, write_raw_file( backup_dir + "/zeroed.bion", zeroed ) );
        CHECK( t, write_raw_file( state_dir + "/slot_A.bion", trunc11 ) );
        CHECK( t, write_raw_file( state_dir + "/slot_B.bion", zeroed ) );

        biocore::BionAbConfig cfg{};
        cfg.state_dir = state_dir;
        cfg.emmc_backup_dir = backup_dir;
        cfg.seed_genome_path = seed_path;
        cfg.expected_schema_hash = kTestSchemaHash;
        cfg.min_free_margin_bytes = 0uLL;

        biocore::BionAbWriter writer( cfg );
        biocore::BionRecoveryResult rec{};
        const Status st = writer.recover_latest( rec );
        CHECK( t, st.ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::SeedGenome ) );
        CHECK_EQ( t, static_cast<uint8_t>( rec.format_tag ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );
        CHECK_EQ( t, rec.generation_id, 0uLL );
        CHECK( t, rec.bytes == seed_v16 );
        CHECK( t, writer.ready_for_writes() );

        remove_dir_files( state_dir );
        remove_dir_files( backup_dir );
    }

    void check_version_gates_and_future_slot_fail_closed( TestRun& t )
    {
        const ScopedTempDir tmp( "/tmp/light_ai_v16_ver" );
        CHECK( t, tmp.valid() );
        if ( !tmp.valid() )
        {
            return;
        }

        const char magic_v14[8] = { 'B', 'I', 'O', 'N', 'V', '1', '4', '\0' };
        const char magic_v17[8] = { 'B', 'I', 'O', 'N', 'V', '1', '7', '\0' };
        const char magic_v16[8] = { 'B', 'I', 'O', 'N', 'V', '1', '6', '\0' };
        const std::vector<uint8_t> old_v14 = make_versioned_stub( magic_v14, 14u, bion::kHeaderBytesV16 );
        const std::vector<uint8_t> future_v17 = make_versioned_stub( magic_v17, 17u, bion::kHeaderBytesV16 );
        const std::vector<uint8_t> mismatch_v16 = make_versioned_stub( magic_v16, 17u, bion::kHeaderBytesV16 );

        // Direct validate_file_any checks with zero out_tag mutation on error.
        bion::BionFormatTag tag = bion::BionFormatTag::V16;
        CHECK_EQ( t, static_cast<int>( bion::validate_file_any( old_v14.data(), old_v14.size(), tag ).code() ),
                  static_cast<int>( Errc::Unsupported ) );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_any( future_v17.data(), future_v17.size(), tag ).code() ),
                  static_cast<int>( Errc::Unsupported ) );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_any( mismatch_v16.data(), mismatch_v16.size(), tag ).code() ),
                  static_cast<int>( Errc::Unsupported ) );
        CHECK_EQ( t, static_cast<uint8_t>( tag ), static_cast<uint8_t>( bion::BionFormatTag::V16 ) );

        // Future-version slot in BionAbWriter must fail closed with Unsupported and leave disk untouched.
        bion::HeaderV16 h16{};
        const std::vector<uint8_t> healthy_v16 = build_v16_snapshot( 5uLL, bion::kSnapshotNormal, h16 );
        const std::string path_a = tmp.path + "/slot_A.bion";
        const std::string path_b = tmp.path + "/slot_B.bion";
        CHECK( t, write_raw_file( path_a, healthy_v16 ) );
        CHECK( t, write_raw_file( path_b, future_v17 ) );

        biocore::BionAbConfig cfg{};
        cfg.state_dir = tmp.path;
        cfg.expected_schema_hash = kTestSchemaHash;
        cfg.min_free_margin_bytes = 0uLL;

        biocore::BionAbWriter writer( cfg );
        biocore::BionRecoveryResult rec{};
        CHECK_EQ( t, static_cast<int>( writer.recover_latest( rec ).code() ), static_cast<int>( Errc::Unsupported ) );
        CHECK( t, !writer.ready_for_writes() );
        CHECK( t, rec.bytes.empty() );

        std::vector<uint8_t> disk_b;
        CHECK( t, core::read_file_bytes( path_b, disk_b, 1u, bion::kMaxBionFileBytes ).ok() );
        CHECK( t, disk_b == future_v17 );
    }

    void check_v16_header_boundary_values( TestRun& t )
    {
        bion::HeaderV16 hdr{};
        const std::vector<uint8_t> clean = build_v16_snapshot( 12uLL, bion::kSnapshotNormal, hdr );
        CHECK( t, clean.size() >= bion::kHeaderBytesV16 );
        if ( clean.size() < bion::kHeaderBytesV16 )
        {
            return;
        }

        // m_total_ref_mol non-finite and negative values with recomputed valid CRC.
        const std::array<double, 4> bad_ions = {
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -1.0e-12,
        };
        for ( const double bad_val : bad_ions )
        {
            bion::HeaderV16 mut = hdr;
            mut.m_total_ref_mol[0] = bad_val;
            const std::vector<uint8_t> buf0 = resign_v16_header( clean, mut );
            CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf0.data(), buf0.size() ).code() ),
                      static_cast<int>( Errc::Invalid ) );

            bion::HeaderV16 mut3 = hdr;
            mut3.m_total_ref_mol[3] = bad_val;
            const std::vector<uint8_t> buf3 = resign_v16_header( clean, mut3 );
            CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf3.data(), buf3.size() ).code() ),
                      static_cast<int>( Errc::Invalid ) );
        }

        // Topology counter exact upper bounds (OK) and out-of-bounds (Invalid) with recomputed CRC.
        bion::HeaderV16 max_ok = hdr;
        max_ok.active_neurons = bion::kMaxNeuronsPool;
        max_ok.active_compartments = bion::kMaxCompsPool;
        max_ok.active_synapses = bion::kMaxSynapsesPool;
        const std::vector<uint8_t> ok_buf = resign_v16_header( clean, max_ok );
        CHECK( t, bion::validate_file_v16( ok_buf.data(), ok_buf.size() ).ok() );

        bion::HeaderV16 zero_n = hdr;
        zero_n.active_neurons = 0u;
        const std::vector<uint8_t> zn_buf = resign_v16_header( clean, zero_n );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( zn_buf.data(), zn_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        bion::HeaderV16 over_n = hdr;
        over_n.active_neurons = static_cast<uint16_t>( bion::kMaxNeuronsPool + 1u );
        const std::vector<uint8_t> on_buf = resign_v16_header( clean, over_n );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( on_buf.data(), on_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        bion::HeaderV16 over_c = hdr;
        over_c.active_compartments = static_cast<uint16_t>( bion::kMaxCompsPool + 1u );
        const std::vector<uint8_t> oc_buf = resign_v16_header( clean, over_c );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( oc_buf.data(), oc_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        bion::HeaderV16 over_s = hdr;
        over_s.active_synapses = static_cast<uint16_t>( bion::kMaxSynapsesPool + 1u );
        const std::vector<uint8_t> os_buf = resign_v16_header( clean, over_s );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( os_buf.data(), os_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );
    }

    void check_v16_section_overlap_overflow_and_flags( TestRun& t )
    {
        bion::HeaderV16 hdr{};
        const std::vector<uint8_t> clean = build_v16_snapshot( 13uLL, bion::kSnapshotNormal, hdr );
        CHECK( t, clean.size() >= bion::kHeaderBytesV16 );
        if ( clean.size() < bion::kHeaderBytesV16 )
        {
            return;
        }

        // Overlapping sections (AdEx offset pulled back to CSR offset) with recomputed valid CRC.
        bion::HeaderV16 ov = hdr;
        ov.sections[bion::kSecTier1AdexState].offset_bytes = ov.sections[bion::kSecTier1CsrTopology].offset_bytes;
        const std::vector<uint8_t> ov_buf = resign_v16_header( clean, ov );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( ov_buf.data(), ov_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        // Section offset before end of header (384 - 64 = 320, still 64B-aligned).
        bion::HeaderV16 before_hdr = hdr;
        before_hdr.sections[0].offset_bytes = bion::kHeaderBytesV16 - 64uLL;
        const std::vector<uint8_t> bh_buf = resign_v16_header( clean, before_hdr );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( bh_buf.data(), bh_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        // length_bytes overflow (UINT64_MAX) and offset_bytes wrap with recomputed valid CRC.
        bion::HeaderV16 len_of = hdr;
        len_of.sections[bion::kSecTier1ShadowWeights].length_bytes = std::numeric_limits<uint64_t>::max();
        const std::vector<uint8_t> lo_buf = resign_v16_header( clean, len_of );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( lo_buf.data(), lo_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        bion::HeaderV16 off_of = hdr;
        off_of.sections[bion::kSecTier1ShadowWeights].offset_bytes = std::numeric_limits<uint64_t>::max() - 63uLL;
        off_of.sections[bion::kSecTier1ShadowWeights].length_bytes = 128uLL;
        const std::vector<uint8_t> oo_buf = resign_v16_header( clean, off_of );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( oo_buf.data(), oo_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        // N4: non-zero SectionEntry.reserved and unknown flags on non-slow section rejected with recomputed CRC.
        bion::HeaderV16 bad_sec_res = hdr;
        bad_sec_res.sections[bion::kSecTier1CsrTopology].reserved = 1u;
        const std::vector<uint8_t> sr_buf = resign_v16_header( clean, bad_sec_res );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( sr_buf.data(), sr_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        bion::HeaderV16 bad_sec_flag = hdr;
        bad_sec_flag.sections[bion::kSecV16FastState].flags = 1u;
        const std::vector<uint8_t> sf_buf = resign_v16_header( clean, bad_sec_flag );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( sf_buf.data(), sf_buf.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );
    }

    void check_v15_migration_rejects_corrupt_input( TestRun& t )
    {
        bion::HeaderV15 h15{};
        const std::vector<uint8_t> v15 = build_v15_snapshot( 9uLL, bion::kSnapshotNormal, h15 );
        const size_t flip_v15 = static_cast<size_t>( h15.sections[bion::kSecSlowBioCurator].offset_bytes );

        const bion::Tier1SectionBlobs empty_t1{};
        const std::vector<uint8_t> sentinel = { 0xDEu, 0xADu, 0xBEu, 0xEFu, 0x12u };
        std::vector<uint8_t> out_guard = sentinel;

        CHECK_EQ( t, static_cast<int>( bion::migrate_v15_to_v16( nullptr, 0uLL, empty_t1, out_guard ).code() ),
                  static_cast<int>( Errc::Invalid ) );
        CHECK( t, out_guard == sentinel );

        constexpr std::array<CorruptKind, 5> bad_kinds = {
            CorruptKind::Zeroed12, CorruptKind::BadMagic, CorruptKind::BadPayload, CorruptKind::Trunc11,
            CorruptKind::TruncMidSection,
        };
        for ( const CorruptKind kind : bad_kinds )
        {
            const std::vector<uint8_t> bad_v15 = make_corrupt_variant( v15, flip_v15, kind );
            const Status st = bion::migrate_v15_to_v16( bad_v15.data(), bad_v15.size(), empty_t1, out_guard );
            CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Invalid ) );
            CHECK( t, out_guard == sentinel );
        }
    }

    std::vector<uint8_t> build_v16_r2_snapshot( const uint32_t tier1_n,
                                                const uint32_t tier1_e,
                                                const bion::Tier1SchemaMetaV16R2& meta,
                                                const bool set_r2_flag,
                                                const uint64_t override_state_len,
                                                const uint64_t override_shadow_len )
    {
        const uint64_t state_len = ( override_state_len > 0uLL )
                                       ? override_state_len
                                       : ( static_cast<uint64_t>( tier1_n ) * 12uLL + bion::kTier1MetaR2Bytes );
        const uint64_t shadow_len = ( override_shadow_len > 0uLL )
                                        ? override_shadow_len
                                        : ( static_cast<uint64_t>( tier1_e ) * 4uLL );

        const std::array<uint64_t, bion::kSecCountV16> lens = {
            64uLL, 64uLL, 64uLL, 64uLL, 64uLL, 64uLL, state_len, shadow_len
        };
        uint64_t cursor = bion::kHeaderBytesV16;
        bion::HeaderV16 hdr{};
        std::memcpy( hdr.magic, bion::kMagicV16.data(), sizeof( hdr.magic ) );
        hdr.format_version = bion::kFormatVersionV16;
        hdr.endian_marker = bion::kEndianMarker;
        hdr.header_bytes = bion::kHeaderBytesV16;
        hdr.generation_id = 42uLL;
        hdr.timestamp_utc_ns = 1766320000000000000uLL;
        hdr.struct_schema_hash = 0x123456789ABCDEF0uLL;
        hdr.active_neurons = 16u;
        hdr.active_compartments = 32u;
        hdr.active_synapses = 64u;
        hdr.min_axonal_delay_ticks = 1u;
        hdr.m_total_ref_mol[0] = 1.0;
        hdr.m_total_ref_mol[1] = 1.0;
        hdr.m_total_ref_mol[2] = 0.5;
        hdr.m_total_ref_mol[3] = 2.0;

        for ( uint32_t i = 0u; i < bion::kSecCountV16; ++i )
        {
            hdr.sections[i].section_id = i;
            hdr.sections[i].flags = ( i == bion::kSecTier1AdexState && set_r2_flag ) ? bion::kSecFlagTier1SoaInt16R2 : 0u;
            hdr.sections[i].offset_bytes = cursor;
            hdr.sections[i].length_bytes = lens[i];
            cursor = bion::align_up_64( cursor + lens[i] );
        }
        hdr.total_file_bytes = cursor;

        std::vector<uint8_t> buf( static_cast<size_t>( cursor ), 0u );
        if ( set_r2_flag && state_len >= bion::kTier1MetaR2Bytes )
        {
            const uint64_t meta_off = hdr.sections[bion::kSecTier1AdexState].offset_bytes +
                                      ( state_len - bion::kTier1MetaR2Bytes );
            bion::serialize_tier1_meta_r2_le( meta, buf.data() + meta_off );
        }
        (void)bion::finalize_header_v16( hdr, buf.data(), buf.size() );
        std::memcpy( buf.data(), &hdr, sizeof( hdr ) );
        return buf;
    }

    void check_v16_r2_tier1_metadata_and_compat( TestRun& t )
    {
        CHECK_EQ( t, sizeof( bion::HeaderV16 ), 384u );
        CHECK_EQ( t, sizeof( bion::Tier1SchemaMetaV16R2 ), 32u );

        bion::Tier1SchemaMetaV16R2 good{};
        good.schema_revision = bion::kSchemaRevisionV16R2;
        good.integrator_mode = bion::kIntegratorModeEuler;
        good.dt_us = 500u;
        good.state_bytes_per_neuron = 12u;
        good.syn_bytes_per_edge = 4u;
        good.elig_frac_bits = 14u;
        good.tier1_neurons = 128u;
        good.tier1_synapses = 512u;

        // Valid r2 roundtrip & compatibility check.
        const std::vector<uint8_t> r2_ok = build_v16_r2_snapshot( 128u, 512u, good, true, 0uLL, 0uLL );
        CHECK( t, bion::validate_file_v16( r2_ok.data(), r2_ok.size() ).ok() );
        CHECK( t, bion::validate_schema_compatibility_v16( r2_ok.data(), r2_ok.size(), 0x123456789ABCDEF0uLL ).ok() );
        CHECK_EQ( t,
                  static_cast<int>(
                      bion::validate_schema_compatibility_v16( r2_ok.data(), r2_ok.size(), 0xDEADBEEFuLL ).code() ),
                  static_cast<int>( Errc::Unsupported ) );

        bool has_r2 = false;
        bion::Tier1SchemaMetaV16R2 parsed{};
        CHECK( t, bion::extract_tier1_meta_v16( r2_ok.data(), r2_ok.size(), has_r2, parsed ).ok() );
        CHECK( t, has_r2 );
        CHECK_EQ( t, parsed.schema_revision, 2u );
        CHECK_EQ( t, parsed.integrator_mode, 0u );
        CHECK_EQ( t, parsed.dt_us, 500u );
        CHECK_EQ( t, parsed.tier1_neurons, 128u );
        CHECK_EQ( t, parsed.tier1_synapses, 512u );

        // Valid r1 (flag unset) passes with has_r2 == false.
        const std::vector<uint8_t> r1_ok = build_v16_r2_snapshot( 128u, 512u, good, false, 64uLL, 64uLL );
        CHECK( t, bion::validate_file_v16( r1_ok.data(), r1_ok.size() ).ok() );
        has_r2 = true;
        CHECK( t, bion::extract_tier1_meta_v16( r1_ok.data(), r1_ok.size(), has_r2, parsed ).ok() );
        CHECK( t, !has_r2 );

        // Unknown schema_revision -> Unsupported.
        bion::Tier1SchemaMetaV16R2 bad_rev = good;
        bad_rev.schema_revision = 3u;
        const std::vector<uint8_t> buf_bad_rev = build_v16_r2_snapshot( 128u, 512u, bad_rev, true, 0uLL, 0uLL );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf_bad_rev.data(), buf_bad_rev.size() ).code() ),
                  static_cast<int>( Errc::Unsupported ) );

        // Unknown integrator_mode != 0 -> Unsupported.
        bion::Tier1SchemaMetaV16R2 bad_int = good;
        bad_int.integrator_mode = 1u;
        const std::vector<uint8_t> buf_bad_int = build_v16_r2_snapshot( 128u, 512u, bad_int, true, 0uLL, 0uLL );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf_bad_int.data(), buf_bad_int.size() ).code() ),
                  static_cast<int>( Errc::Unsupported ) );

        // Bad layout constants / non-zero reserved / payload mismatch / short section -> Invalid.
        bion::Tier1SchemaMetaV16R2 bad_layout = good;
        bad_layout.elig_frac_bits = 12u;
        const std::vector<uint8_t> buf_bad_lay = build_v16_r2_snapshot( 128u, 512u, bad_layout, true, 0uLL, 0uLL );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf_bad_lay.data(), buf_bad_lay.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        bion::Tier1SchemaMetaV16R2 bad_res = good;
        bad_res.reserved_zero = 1uLL;
        const std::vector<uint8_t> buf_bad_res = build_v16_r2_snapshot( 128u, 512u, bad_res, true, 0uLL, 0uLL );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf_bad_res.data(), buf_bad_res.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        const std::vector<uint8_t> buf_bad_len = build_v16_r2_snapshot( 128u, 512u, good, true, 0uLL, 1024uLL );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf_bad_len.data(), buf_bad_len.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );

        const std::vector<uint8_t> buf_short = build_v16_r2_snapshot( 128u, 512u, good, true, 16uLL, 0uLL );
        CHECK_EQ( t, static_cast<int>( bion::validate_file_v16( buf_short.data(), buf_short.size() ).code() ),
                  static_cast<int>( Errc::Invalid ) );
    }
}  // namespace

void test_bion_v16( TestRun& t )
{
    check_v16_layout_and_roundtrip( t );
    check_v16_corruption_and_bounds( t );
    check_v15_to_v16_migration_and_zero_mutation( t );
    check_ab_writer_downgrade_rejection( t );
    check_mixed_slot_recovery_downgrade_rejection( t );
    check_ab_writer_v16_soak_and_postmortem( t );
    check_ab_corrupt_slot_fallback( t );
    check_garbage_backup_falls_back_to_seed( t );
    check_version_gates_and_future_slot_fail_closed( t );
    check_v16_header_boundary_values( t );
    check_v16_section_overlap_overflow_and_flags( t );
    check_v15_migration_rejects_corrupt_input( t );
    check_v16_r2_tier1_metadata_and_compat( t );
}
