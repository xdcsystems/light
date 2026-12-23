// SPDX-License-Identifier: MIT
// tests/test_bion_v16_r3_sidecar.cpp
// PR-W7-05a tests: .bion v16 r1/r2/r3 dual-read, NVMe sidecar manifest CRC32C + bion_generation_id pin,
// 4.58 MiB ping-pong staging, A/B rollback, power-loss tear, emmc_backup.cpp recovery contract,
// 0-write-to-eMMC guard, and 100k-step deterministic fast fuzzer.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/bion_sidecar_store.hpp"
#include "check.hpp"
#include "core/bion_format.hpp"
#include "core/bion_format_v16.hpp"
#include "core/bion_sidecar.hpp"
#include "core/crc32c.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{
    constexpr uint64_t kTestSchemaHash = 0x55AA112233447788uLL;

    uint64_t splitmix64_next( uint64_t& state ) noexcept
    {
        state += 0x9E3779B97F4A7C15uLL;
        uint64_t z = state;
        z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
        z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
        return z ^ ( z >> 31u );
    }

    std::vector<uint8_t> build_valid_v15_image( const uint64_t gen_id )
    {
        const std::array<uint64_t, bion::kSecCount> sec_lens = { { 64u, 64u, 64u, 64u, 64u } };
        uint64_t offset = bion::kHeaderBytes;
        bion::HeaderV15 hdr {};
        std::copy_n( bion::kMagic.data(), bion::kMagic.size(), hdr.magic );
        hdr.format_version = bion::kFormatVersion;
        hdr.endian_marker = bion::kEndianMarker;
        hdr.header_bytes = bion::kHeaderBytes;
        hdr.generation_id = gen_id;
        hdr.timestamp_utc_ns = 1798000000000000000uLL + gen_id;
        hdr.struct_schema_hash = kTestSchemaHash;
        hdr.active_neurons = 256u;
        hdr.active_compartments = 1024u;
        hdr.active_synapses = 4096u;
        hdr.min_axonal_delay_ticks = 4u;
        hdr.m_total_ref_mol[0] = 1.0;
        hdr.m_total_ref_mol[1] = 2.0;
        hdr.m_total_ref_mol[2] = 0.5;
        hdr.m_total_ref_mol[3] = 1.5;

        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            hdr.sections[i].section_id = i;
            hdr.sections[i].flags = 0u;
            hdr.sections[i].offset_bytes = offset;
            hdr.sections[i].length_bytes = sec_lens[i];
            offset = bion::align_up_64( offset + sec_lens[i] );
        }
        hdr.total_file_bytes = offset;

        std::vector<uint8_t> buf( static_cast<size_t>( offset ), uint8_t { 0u } );
        for ( uint32_t i = 0u; i < bion::kSecCount; ++i )
        {
            const uint64_t base = hdr.sections[i].offset_bytes;
            for ( uint64_t k = 0u; k < hdr.sections[i].length_bytes; ++k )
            {
                buf[static_cast<size_t>( base + k )] = static_cast<uint8_t>( ( i * 17u + k + gen_id ) & 0xFFu );
            }
        }
        const Status fin = bion::finalize_header_v15( hdr, buf.data(), offset );
        if ( fin.ok() )
        {
            std::memcpy( buf.data(), &hdr, sizeof( hdr ) );
        }
        return buf;
    }

    std::vector<uint8_t> build_v16_r1_image( const uint64_t gen_id )
    {
        const std::vector<uint8_t> v15 = build_valid_v15_image( gen_id );
        const std::array<uint8_t, 64> csr = { { 1u, 2u, 3u, 4u } };
        const std::array<uint8_t, 64> adex = { { 5u, 6u, 7u, 8u } };
        const std::array<uint8_t, 64> shadow = { { 9u, 10u, 11u, 12u } };
        const bion::Tier1SectionBlobs blobs { csr.data(), csr.size(), adex.data(), adex.size(), shadow.data(),
                                              shadow.size() };
        std::vector<uint8_t> out;
        const Status st = bion::migrate_v15_to_v16( v15.data(), v15.size(), blobs, out );
        if ( !st.ok() )
        {
            out.clear();
        }
        return out;
    }

    std::vector<uint8_t> build_v16_r2_image( const uint64_t gen_id )
    {
        const std::vector<uint8_t> v15 = build_valid_v15_image( gen_id );
        bion::Tier1SchemaMetaV16R2 meta {};
        meta.schema_revision = bion::kSchemaRevisionV16R2;
        meta.integrator_mode = bion::kIntegratorModeEuler;
        meta.dt_us = 500u;
        meta.tier1_neurons = 4u;
        meta.tier1_synapses = 8u;

        const size_t adex_len = ( static_cast<size_t>( meta.tier1_neurons ) * bion::kTier1SoaStateBytesPerNeuron ) +
                                bion::kTier1MetaR2Bytes;
        std::vector<uint8_t> adex( adex_len, uint8_t { 0x33u } );
        bion::serialize_tier1_meta_r2_le( meta, adex.data() + ( adex_len - bion::kTier1MetaR2Bytes ) );
        const std::vector<uint8_t> shadow(
            static_cast<size_t>( meta.tier1_synapses ) * bion::kTier1SoaSynBytesPerEdge, uint8_t { 0x44u } );
        const std::array<uint8_t, 64> csr = { { 0x11u, 0x22u } };
        const bion::Tier1SectionBlobs blobs { csr.data(), csr.size(), adex.data(), adex.size(), shadow.data(),
                                              shadow.size() };
        const std::array<uint32_t, 3> flags = { { 0u, bion::kSecFlagTier1SoaInt16R2, 0u } };
        std::vector<uint8_t> out;
        const Status st = bion::rewrap_v15_to_v16_preserving_flags( v15.data(), v15.size(), blobs, flags, out );
        if ( !st.ok() )
        {
            out.clear();
        }
        return out;
    }

    std::vector<uint8_t> build_v16_r3_image( const uint64_t gen_id,
                                             const uint16_t shard_count,
                                             const uint32_t total_neurons,
                                             const uint32_t sidecar_manifest_crc32c )
    {
        const std::vector<uint8_t> v15 = build_valid_v15_image( gen_id );
        bion::Tier1SchemaMetaV16R3 meta {};
        meta.schema_revision = bion::kSchemaRevisionV16R3;
        meta.integrator_mode = bion::kIntegratorModeEuler;
        meta.dt_us = bion::kTier1R3RequiredDtUs;
        meta.active_columns = 16u;
        meta.shard_count = shard_count;
        meta.max_neurons_per_shard = bion::kTier1R3MaxNeuronsPerShard;
        meta.total_neurons = total_neurons;
        meta.total_synapses = total_neurons * 40u;
        meta.sidecar_manifest_crc32c = sidecar_manifest_crc32c;
        meta.bion_generation_id = gen_id;

        std::vector<uint8_t> adex( bion::kTier1MetaR3Bytes + 16u, uint8_t { 0x5Au } );
        bion::serialize_tier1_meta_r3_le( meta, adex.data() + 16u );
        const std::array<uint8_t, 64> csr = { { 0xA1u, 0xB2u } };
        const std::array<uint8_t, 32> shadow = { { 0xC3u, 0xD4u } };
        const bion::Tier1SectionBlobs blobs { csr.data(), csr.size(), adex.data(), adex.size(), shadow.data(),
                                              shadow.size() };
        const std::array<uint32_t, 3> flags = { { 0u, bion::kSecFlagTier1CompactModular, 0u } };
        std::vector<uint8_t> out;
        const Status st = bion::rewrap_v15_to_v16_preserving_flags( v15.data(), v15.size(), blobs, flags, out );
        if ( !st.ok() )
        {
            out.clear();
        }
        return out;
    }

    bool write_bytes_file( const std::string& path, const std::vector<uint8_t>& data ) noexcept
    {
        const light_ai::platform::UniqueFd fd(
            ::open( path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644 ) );
        if ( !fd.valid() )
        {
            return false;
        }
        const ssize_t n = ::write( fd.get(), data.data(), data.size() );
        return n == static_cast<ssize_t>( data.size() );
    }

    void test_dual_read_r1_r2_r3( TestRun& t )
    {
        const std::vector<uint8_t> r1 = build_v16_r1_image( 10uLL );
        const std::vector<uint8_t> r2 = build_v16_r2_image( 11uLL );
        const std::vector<uint8_t> r3 = build_v16_r3_image( 12uLL, 2u, 1200u, 0xDEADBEEFu );

        CHECK( t, !r1.empty() && bion::validate_file_v16( r1.data(), r1.size() ).ok() );
        CHECK( t, !r2.empty() && bion::validate_file_v16( r2.data(), r2.size() ).ok() );
        CHECK( t, !r3.empty() && bion::validate_file_v16( r3.data(), r3.size() ).ok() );

        bion::Tier1SchemaKind k1 = bion::Tier1SchemaKind::Unknown;
        bion::Tier1SchemaKind k2 = bion::Tier1SchemaKind::Unknown;
        bion::Tier1SchemaKind k3 = bion::Tier1SchemaKind::Unknown;
        CHECK( t, bion::detect_tier1_schema_kind_v16( r1.data(), r1.size(), k1 ).ok() );
        CHECK( t, bion::detect_tier1_schema_kind_v16( r2.data(), r2.size(), k2 ).ok() );
        CHECK( t, bion::detect_tier1_schema_kind_v16( r3.data(), r3.size(), k3 ).ok() );
        CHECK_EQ( t, static_cast<int>( k1 ), static_cast<int>( bion::Tier1SchemaKind::V16R1 ) );
        CHECK_EQ( t, static_cast<int>( k2 ), static_cast<int>( bion::Tier1SchemaKind::V16R2 ) );
        CHECK_EQ( t, static_cast<int>( k3 ), static_cast<int>( bion::Tier1SchemaKind::V16R3 ) );

        bool has_r2 = true;
        bion::Tier1SchemaMetaV16R2 m2 {};
        CHECK( t, bion::extract_tier1_meta_v16( r3.data(), r3.size(), has_r2, m2 ).ok() );
        CHECK( t, !has_r2 );

        bool has_r3 = false;
        bion::Tier1SchemaMetaV16R3 m3 {};
        CHECK( t, bion::extract_tier1_meta_v16_r3( r3.data(), r3.size(), has_r3, m3 ).ok() );
        CHECK( t, has_r3 );
        CHECK_EQ( t, m3.schema_revision, bion::kSchemaRevisionV16R3 );
        CHECK_EQ( t, m3.dt_us, 500u );
        CHECK_EQ( t, m3.shard_count, 2u );
        CHECK_EQ( t, m3.total_neurons, 1200u );
        CHECK_EQ( t, m3.sidecar_manifest_crc32c, 0xDEADBEEFu );
        CHECK_EQ( t, m3.bion_generation_id, 12uLL );

        // Reject conflicting r2 | r3 flags.
        const std::vector<uint8_t> v15 = build_valid_v15_image( 13uLL );
        const std::array<uint8_t, 64> dummy = { { 1u } };
        const bion::Tier1SectionBlobs dummy_blobs { dummy.data(), dummy.size(), dummy.data(), dummy.size(),
                                                    dummy.data(), dummy.size() };
        const std::array<uint32_t, 3> conflict_flags = {
            { 0u, bion::kSecFlagTier1SoaInt16R2 | bion::kSecFlagTier1CompactModular, 0u }
        };
        std::vector<uint8_t> bad_out;
        CHECK( t, !bion::rewrap_v15_to_v16_preserving_flags(
                      v15.data(), v15.size(), dummy_blobs, conflict_flags, bad_out ).ok() );

        // Reject dt_us = 1000 in r3 (strict AC-05-N1).
        bion::Tier1SchemaMetaV16R3 bad_dt = m3;
        bad_dt.dt_us = 1000u;
        CHECK( t, !bion::validate_tier1_meta_r3( bad_dt ).ok() );

        // Reject shard_count > 510 and max_neurons_per_shard > 600.
        bion::Tier1SchemaMetaV16R3 bad_shards = m3;
        bad_shards.shard_count = 511u;
        CHECK( t, !bion::validate_tier1_meta_r3( bad_shards ).ok() );
        bion::Tier1SchemaMetaV16R3 bad_n = m3;
        bad_n.max_neurons_per_shard = 601u;
        CHECK( t, !bion::validate_tier1_meta_r3( bad_n ).ok() );
    }

    void test_ping_pong_and_manifest_codec( TestRun& t )
    {
        CHECK_EQ( t, bion::kSidecarPingPongTotalBytes, 4802560u );
        CHECK_EQ( t, bion::kSidecarMaxShards, 510u );
        CHECK_EQ( t, bion::kSidecarMaxNeuronsPerShard, 600u );

        bion::SidecarPingPongBuffer pp;
        CHECK( t, pp.init( 4096u ).ok() );
        CHECK_EQ( t, pp.total_capacity(), 8192u );

        const std::vector<uint8_t> payload_a( 256u, uint8_t { 0xA5u } );
        uint32_t slot_idx = 99u;
        CHECK( t, pp.stage_dirty_payload( payload_a.data(), static_cast<uint32_t>( payload_a.size() ), slot_idx ).ok() );
        CHECK_EQ( t, slot_idx, 1u );
        pp.flip_active();
        CHECK_EQ( t, pp.active_index(), 1u );
        CHECK_EQ( t, pp.active_size(), 256u );
        CHECK_EQ( t, pp.active_data()[0], uint8_t { 0xA5u } );

        // Reject oversized payload cleanly without mutating active buffer.
        const std::vector<uint8_t> too_big( 4097u, uint8_t { 0x11u } );
        CHECK( t, !pp.stage_dirty_payload( too_big.data(), static_cast<uint32_t>( too_big.size() ), slot_idx ).ok() );
        CHECK_EQ( t, pp.active_size(), 256u );

        bion::SidecarManifest man {};
        man.header.bion_generation_id = 42uLL;
        man.header.struct_schema_hash = kTestSchemaHash;
        man.header.shard_count = 2u;
        man.header.total_neurons = 1200u;
        man.header.max_neurons_per_shard = 600u;
        man.entries.push_back( bion::SidecarShardEntry { 0u, 0u, 600u, 256u, 0x12345678u, 42uLL } );
        man.entries.push_back( bion::SidecarShardEntry { 1u, 1u, 600u, 256u, 0x87654321u, 42uLL } );

        std::vector<uint8_t> wire;
        uint32_t crc = 0u;
        CHECK( t, bion::serialize_sidecar_manifest( man, wire, crc ).ok() );
        CHECK( t, crc != 0u );

        bion::SidecarManifest decoded {};
        CHECK( t, bion::deserialize_sidecar_manifest( wire.data(), wire.size(), decoded ).ok() );
        CHECK( t, bion::verify_sidecar_manifest_pin( decoded, 42uLL, crc, kTestSchemaHash ).ok() );
        CHECK( t, !bion::verify_sidecar_manifest_pin( decoded, 43uLL, crc, kTestSchemaHash ).ok() );
        CHECK( t, !bion::verify_sidecar_manifest_pin( decoded, 42uLL, crc ^ 1u, kTestSchemaHash ).ok() );

        // Tamper 1 byte -> fail-closed CRC rejection.
        wire[wire.size() - 1u] ^= 0x01u;
        bion::SidecarManifest bad_dec {};
        CHECK( t, !bion::deserialize_sidecar_manifest( wire.data(), wire.size(), bad_dec ).ok() );
    }

    void verify_sidecar_rollback_and_emmc( TestRun& t,
                                           const biocore::BionSidecarStore& store,
                                           const std::string& nvme_dir,
                                           const std::vector<uint8_t>& bion_a,
                                           const std::vector<uint8_t>& bion_b )
    {
        biocore::BionRecoveryResult rec_b {};
        rec_b.source = biocore::RecoverySource::SlotB;
        rec_b.active_slot = biocore::BionSlotId::SlotB;
        rec_b.format_tag = bion::BionFormatTag::V16;
        rec_b.generation_id = 11uLL;
        rec_b.bytes = bion_b;

        biocore::BionSidecarRecoveryResult sc_res {};
        CHECK( t, store.recover_paired_with_bion( rec_b, biocore::BionSlotId::SlotA,
                                                  bion_a.data(), bion_a.size(), sc_res ).ok() );
        CHECK_EQ( t, static_cast<int>( sc_res.action ),
                  static_cast<int>( biocore::SidecarRecoveryAction::LoadedPrimary ) );
        CHECK_EQ( t, sc_res.generation_id, 11uLL );
        CHECK_EQ( t, sc_res.verified_shards, 2u );

        // Power-loss tear: corrupt shard_1_g11.bin + leave dangling .tmp -> must roll back to SlotA (gen 10).
        const std::vector<uint8_t> torn( 512u, uint8_t { 0xFFu } );
        CHECK( t, write_bytes_file( nvme_dir + "/shard_1_g11.bin", torn ) );
        CHECK( t, write_bytes_file( nvme_dir + "/shard_1_g12.bin.tmp", torn ) );

        uint32_t removed_tmp = 0u;
        CHECK( t, store.cleanup_orphan_tmp_files( removed_tmp ).ok() );
        CHECK_EQ( t, removed_tmp, 1u );

        biocore::BionSidecarRecoveryResult rb_res {};
        CHECK( t, store.recover_paired_with_bion( rec_b, biocore::BionSlotId::SlotA,
                                                  bion_a.data(), bion_a.size(), rb_res ).ok() );
        CHECK_EQ( t, static_cast<int>( rb_res.action ),
                  static_cast<int>( biocore::SidecarRecoveryAction::RolledBackToPreviousSlot ) );
        CHECK_EQ( t, static_cast<int>( rb_res.active_slot ), static_cast<int>( biocore::BionSlotId::SlotA ) );
        CHECK_EQ( t, rb_res.generation_id, 10uLL );

        // emmc_backup.cpp recovery contract: EmmcBackup NEVER loads orphan NVMe shards -> ColdReinitFromSeed.
        biocore::BionRecoveryResult rec_emmc = rec_b;
        rec_emmc.source = biocore::RecoverySource::EmmcBackup;
        rec_emmc.active_slot = biocore::BionSlotId::SlotA;
        rec_emmc.bytes = bion_a;
        biocore::BionSidecarRecoveryResult emmc_res {};
        CHECK( t, store.recover_paired_with_bion( rec_emmc, biocore::BionSlotId::SlotB,
                                                  bion_b.data(), bion_b.size(), emmc_res ).ok() );
        CHECK_EQ( t, static_cast<int>( emmc_res.action ),
                  static_cast<int>( biocore::SidecarRecoveryAction::ColdReinitFromSeed ) );
        CHECK_EQ( t, emmc_res.verified_shards, 0u );
    }

    void test_sidecar_store_ab_rollback_and_emmc_contract( TestRun& t )
    {
        namespace fs = std::filesystem;
        const std::string base = "/tmp/light_ai_test_w7_05a_sidecar_" + std::to_string( ::getpid() );
        const std::string nvme_dir = base + "/nvme_sidecar";
        const std::string emmc_dir = base + "/emmc_backup";
        std::error_code ec;
        fs::remove_all( base, ec );
        CHECK( t, fs::create_directories( nvme_dir, ec ) );
        CHECK( t, fs::create_directories( emmc_dir, ec ) );

        // 0 writes to eMMC: reject nvme_sidecar_dir overlapping emmc_backup_dir.
        biocore::BionSidecarStore bad_store;
        const biocore::BionSidecarStoreConfig same_cfg { emmc_dir, emmc_dir, 4096u };
        CHECK( t, !bad_store.init( same_cfg ).ok() );
        const biocore::BionSidecarStoreConfig child_cfg { emmc_dir + "/sub", emmc_dir, 4096u };
        CHECK( t, !bad_store.init( child_cfg ).ok() );

        biocore::BionSidecarStore store;
        const biocore::BionSidecarStoreConfig ok_cfg { nvme_dir, emmc_dir, 8192u };
        CHECK( t, store.init( ok_cfg ).ok() );

        // Commit generation 10 on SlotA (2 shards x 600N = 1200N).
        const std::vector<uint8_t> s0_g10( 512u, uint8_t { 0x1Au } );
        const std::vector<uint8_t> s1_g10( 512u, uint8_t { 0x2Bu } );
        bion::SidecarShardEntry e0_g10 {};
        bion::SidecarShardEntry e1_g10 {};
        CHECK( t, store.write_dirty_shard_atomic( 0u, 0u, 600u, 10uLL, s0_g10.data(), 512u, e0_g10 ).ok() );
        CHECK( t, store.write_dirty_shard_atomic( 1u, 1u, 600u, 10uLL, s1_g10.data(), 512u, e1_g10 ).ok() );

        bion::SidecarManifest man_a {};
        man_a.header.bion_generation_id = 10uLL;
        man_a.header.struct_schema_hash = kTestSchemaHash;
        man_a.header.shard_count = 2u;
        man_a.header.total_neurons = 1200u;
        man_a.header.max_neurons_per_shard = 600u;
        man_a.entries = { e0_g10, e1_g10 };
        uint32_t crc_a = 0u;
        CHECK( t, store.commit_manifest_slot_atomic( biocore::BionSlotId::SlotA, man_a, crc_a ).ok() );
        const std::vector<uint8_t> bion_a = build_v16_r3_image( 10uLL, 2u, 1200u, crc_a );
        CHECK( t, !bion_a.empty() );

        // Commit generation 11 on SlotB (only shard 1 dirty; shard 0 reused from gen 10).
        const std::vector<uint8_t> s1_g11( 512u, uint8_t { 0x99u } );
        bion::SidecarShardEntry e1_g11 {};
        CHECK( t, store.write_dirty_shard_atomic( 1u, 1u, 600u, 11uLL, s1_g11.data(), 512u, e1_g11 ).ok() );

        bion::SidecarManifest man_b {};
        man_b.header.bion_generation_id = 11uLL;
        man_b.header.struct_schema_hash = kTestSchemaHash;
        man_b.header.shard_count = 2u;
        man_b.header.total_neurons = 1200u;
        man_b.header.max_neurons_per_shard = 600u;
        man_b.entries = { e0_g10, e1_g11 };
        uint32_t crc_b = 0u;
        CHECK( t, store.commit_manifest_slot_atomic( biocore::BionSlotId::SlotB, man_b, crc_b ).ok() );
        const std::vector<uint8_t> bion_b = build_v16_r3_image( 11uLL, 2u, 1200u, crc_b );
        CHECK( t, !bion_b.empty() );

        verify_sidecar_rollback_and_emmc( t, store, nvme_dir, bion_a, bion_b );
        CHECK( t, fs::is_empty( emmc_dir, ec ) );
        fs::remove_all( base, ec );
    }

    void test_fast_fuzzer_100k_v16_r1_r2_r3_and_sidecar( TestRun& t )
    {
        const std::vector<uint8_t> seed_r1 = build_v16_r1_image( 1uLL );
        const std::vector<uint8_t> seed_r2 = build_v16_r2_image( 2uLL );
        const std::vector<uint8_t> seed_r3 = build_v16_r3_image( 3uLL, 1u, 600u, 0x11223344u );

        bion::SidecarManifest seed_man {};
        seed_man.header.bion_generation_id = 3uLL;
        seed_man.header.struct_schema_hash = kTestSchemaHash;
        seed_man.header.shard_count = 1u;
        seed_man.header.total_neurons = 600u;
        seed_man.header.max_neurons_per_shard = 600u;
        seed_man.entries.push_back( bion::SidecarShardEntry { 0u, 0u, 600u, 128u, 0xABCDEF01u, 3uLL } );
        std::vector<uint8_t> seed_wire;
        uint32_t seed_crc = 0u;
        CHECK( t, bion::serialize_sidecar_manifest( seed_man, seed_wire, seed_crc ).ok() );

        uint64_t rng = 0xC001B10DF00DCAFEuLL;
        uint32_t rejected_bion = 0u;
        uint32_t rejected_manifest = 0u;
        std::vector<uint8_t> scratch;
        constexpr uint32_t fuzz_steps = 100000u;

        for ( uint32_t step = 0u; step < fuzz_steps; ++step )
        {
            const uint64_t r = splitmix64_next( rng );
            const uint32_t mode = static_cast<uint32_t>( r & 3uLL );
            if ( mode < 3u )
            {
                const std::vector<uint8_t>& src = ( mode == 0u ) ? seed_r1 : ( ( mode == 1u ) ? seed_r2 : seed_r3 );
                scratch = src;
                const size_t pos = static_cast<size_t>( ( r >> 8u ) % scratch.size() );
                const uint8_t mask = static_cast<uint8_t>( ( ( r >> 24u ) & 0xFFuLL ) | 1uLL );
                scratch[pos] ^= mask;
                const size_t len = ( ( r >> 32u ) & 7uLL ) == 0uLL ? ( pos % scratch.size() ) : scratch.size();
                bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
                if ( !bion::validate_file_any( scratch.data(), len, tag ).ok() )
                {
                    ++rejected_bion;
                }
                continue;
            }
            scratch = seed_wire;
            const size_t pos = static_cast<size_t>( ( r >> 8u ) % scratch.size() );
            const uint8_t mask = static_cast<uint8_t>( ( ( r >> 24u ) & 0xFFuLL ) | 1uLL );
            scratch[pos] ^= mask;
            const size_t len = ( ( r >> 32u ) & 7uLL ) == 0uLL ? ( pos % scratch.size() ) : scratch.size();
            bion::SidecarManifest out_man {};
            if ( !bion::deserialize_sidecar_manifest( scratch.data(), len, out_man ).ok() )
            {
                ++rejected_manifest;
            }
        }
        CHECK( t, rejected_bion > 70000u );
        CHECK( t, rejected_manifest > 20000u );
    }
    void test_emmc_guard_canonical_and_symlinks( TestRun& t )
    {
        namespace fs = std::filesystem;
        const std::string base = "/tmp/light_ai_bion_v16_r3_guard_" + std::to_string( ::getpid() );
        std::error_code ec;
        fs::remove_all( base, ec );
        const std::string nvme_dir = base + "/nvme_sidecar";
        const std::string emmc_dir = base + "/emmc_backup";
        const std::string sub_dir = nvme_dir + "/sub";
        fs::create_directories( sub_dir, ec );
        fs::create_directories( emmc_dir, ec );
        CHECK( t, !ec );

        biocore::BionSidecarStore store;
        // (a) '..' traversal into emmc_backup_dir rejected
        CHECK( t, !store.init( { nvme_dir + "/../emmc_backup", emmc_dir, 4096u } ).ok() );
        CHECK( t, !store.init( { nvme_dir, emmc_dir + "/../nvme_sidecar", 4096u } ).ok() );

        // (b) '//' duplicate slashes and '.' segments resolving into emmc_backup_dir rejected
        CHECK( t, !store.init( { base + "//./emmc_backup//.", emmc_dir, 4096u } ).ok() );
        CHECK( t, !store.init( { nvme_dir + "/./", nvme_dir, 4096u } ).ok() );

        // (c) Symlink nvme_sidecar_dir pointing into emmc_backup_dir (and symlink parent) rejected
        const std::string link_emmc = base + "/link_to_emmc";
        const std::string link_escape = nvme_dir + "/escape";
        fs::create_directory_symlink( emmc_dir, link_emmc, ec );
        CHECK( t, !ec );
        fs::create_directory_symlink( emmc_dir, link_escape, ec );
        CHECK( t, !ec );
        CHECK( t, !store.init( { link_emmc, emmc_dir, 4096u } ).ok() );
        CHECK( t, !store.init( { link_emmc + "/", emmc_dir, 4096u } ).ok() );
        CHECK( t, !store.init( { link_escape, emmc_dir, 4096u } ).ok() );
        const std::string emmc_child = emmc_dir + "/nested";
        fs::create_directories( emmc_child, ec );
        CHECK( t, !ec );
        CHECK( t, !store.init( { link_emmc + "/nested", emmc_dir, 4096u } ).ok() );

        // (d) Non-existent emmc_backup_dir whose ancestor/canonical path overlaps nvme_sidecar_dir rejected
        CHECK( t, !store.init( { nvme_dir, nvme_dir + "/future_emmc/sub", 4096u } ).ok() );
        CHECK( t, !store.init( { sub_dir, nvme_dir + "/nonexistent/../sub", 4096u } ).ok() );

        // (h) Near-1024-byte directory path rejected eagerly in init() (39-byte worst-case shard tmp probe)
        std::string long_dir = base;
        while ( long_dir.size() < 988u )
        {
            long_dir += "/d0123456789abcdef0123456789abcdef";
        }
        fs::create_directories( long_dir, ec );
        CHECK( t, !ec );
        CHECK( t, !store.init( { long_dir, emmc_dir, 4096u } ).ok() );

        fs::remove_all( base, ec );
    }

    void test_fix1_manifest_into_and_consistency( TestRun& t )
    {
        namespace fs = std::filesystem;
        const std::string base = "/tmp/light_ai_bion_v16_r3_consist_" + std::to_string( ::getpid() );
        std::error_code ec;
        fs::remove_all( base, ec );
        const std::string nvme_dir = base + "/nvme_sidecar";
        const std::string emmc_dir = base + "/emmc_backup";
        fs::create_directories( nvme_dir, ec );
        fs::create_directories( emmc_dir, ec );
        CHECK( t, !ec );

        biocore::BionSidecarStore store;
        CHECK( t, store.init( { nvme_dir, emmc_dir, 4096u } ).ok() );

        const std::vector<uint8_t> payload( 128u, uint8_t { 0x5Au } );
        bion::SidecarShardEntry entry {};
        CHECK( t, store.write_dirty_shard_atomic( 0u, 1u, 400u, 33uLL, payload.data(),
                                                  static_cast<uint32_t>( payload.size() ), entry ).ok() );

        bion::SidecarManifest man {};
        man.header.shard_count = 1u;
        man.header.bion_generation_id = 33uLL;
        man.header.struct_schema_hash = kTestSchemaHash;
        man.header.total_neurons = 400u;
        man.header.max_neurons_per_shard = 512u;
        man.entries.push_back( entry );

        // (g) serialize_sidecar_manifest_into roundtrip + buffer-too-small fail-closed
        std::array<uint8_t, bion::kSidecarMaxManifestBytes> fixed_buf {};
        size_t written = 0u;
        uint32_t fixed_crc = 0u;
        CHECK( t, bion::serialize_sidecar_manifest_into(
                      man, fixed_buf.data(), fixed_buf.size(), written, fixed_crc ).ok() );
        CHECK( t, written == bion::kSidecarManifestHeaderBytes + bion::kSidecarShardEntryBytes );
        std::vector<uint8_t> vec_wire;
        uint32_t vec_crc = 0u;
        CHECK( t, bion::serialize_sidecar_manifest( man, vec_wire, vec_crc ).ok() );
        CHECK( t, fixed_crc == vec_crc );
        CHECK( t, vec_wire.size() == written );
        CHECK( t, std::memcmp( fixed_buf.data(), vec_wire.data(), written ) == 0 );
        size_t untouched_len = 777u;
        uint32_t untouched_crc = 0x12345678u;
        CHECK( t, !bion::serialize_sidecar_manifest_into(
                      man, fixed_buf.data(), written - 1u, untouched_len, untouched_crc ).ok() );
        CHECK( t, untouched_len == 777u );
        CHECK( t, untouched_crc == 0x12345678u );

        // (e) max_neurons_per_shard mismatch (manifest=512 vs r3 meta=600) rejected fail-closed
        uint32_t commit_crc = 0u;
        CHECK( t, store.commit_manifest_slot_atomic( biocore::BionSlotId::SlotA, man, commit_crc ).ok() );
        const std::vector<uint8_t> bion_mismatch = build_v16_r3_image( 33uLL, 1u, 400u, commit_crc );
        biocore::BionRecoveryResult primary {};
        primary.source = biocore::RecoverySource::SlotA;
        primary.active_slot = biocore::BionSlotId::SlotA;
        primary.format_tag = bion::BionFormatTag::V16;
        primary.generation_id = 33uLL;
        primary.bytes = bion_mismatch;
        biocore::BionSidecarRecoveryResult rec {};
        CHECK( t, store.recover_paired_with_bion( primary, biocore::BionSlotId::None, nullptr, 0uLL, rec ).ok() );
        CHECK( t, rec.action == biocore::SidecarRecoveryAction::ColdReinitFromSeed );

        // (f) active_slot vs source mismatch rejected by recover_paired_with_bion
        primary.source = biocore::RecoverySource::SlotA;
        primary.active_slot = biocore::BionSlotId::SlotB;
        CHECK( t, !store.recover_paired_with_bion( primary, biocore::BionSlotId::None, nullptr, 0uLL, rec ).ok() );
        primary.source = biocore::RecoverySource::SlotB;
        primary.active_slot = biocore::BionSlotId::SlotA;
        CHECK( t, !store.recover_paired_with_bion( primary, biocore::BionSlotId::None, nullptr, 0uLL, rec ).ok() );

        fs::remove_all( base, ec );
    }
    void test_sidecar_readonly_latch_on_io_fault( TestRun& t )
    {
        namespace fs = std::filesystem;
        const fs::path base = fs::temp_directory_path() /
                              ( "light_ai_sidecar_ro_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        fs::remove_all( base, ec );
        const fs::path nvme_dir = base / "nvme";
        const fs::path emmc_dir = base / "emmc";
        fs::create_directories( nvme_dir, ec );
        fs::create_directories( emmc_dir, ec );

        biocore::BionSidecarStoreConfig cfg {};
        cfg.nvme_sidecar_dir = nvme_dir.string();
        cfg.emmc_backup_dir = emmc_dir.string();
        cfg.ping_pong_half_bytes = 64u * 1024u;

        biocore::BionSidecarStore store;
        CHECK( t, store.init( cfg ).ok() );
        CHECK( t, !store.read_only() );

        const std::vector<uint8_t> payload( 128u, static_cast<uint8_t>( 0x5Au ) );
        bion::SidecarShardEntry ok_entry {};
        CHECK( t, store.write_dirty_shard_atomic( 0u, 1u, 100u, 1uLL, payload.data(),
                                                  static_cast<uint32_t>( payload.size() ), ok_entry ).ok() );

        // Make sidecar directory read-only (EACCES) if running non-root.
        if ( ::geteuid() != 0 )
        {
            CHECK_EQ( t, ::chmod( nvme_dir.c_str(), 0555 ), 0 );
            bion::SidecarShardEntry fail_entry {};
            const Status fail_st = store.write_dirty_shard_atomic(
                1u, 1u, 100u, 2uLL, payload.data(), static_cast<uint32_t>( payload.size() ), fail_entry );
            CHECK( t, !fail_st.ok() );
            CHECK( t, store.read_only() );

            // Even after restoring directory permissions, latched read-only store refuses writes fail-closed.
            CHECK_EQ( t, ::chmod( nvme_dir.c_str(), 0755 ), 0 );
            const Status latched_st = store.write_dirty_shard_atomic(
                1u, 1u, 100u, 2uLL, payload.data(), static_cast<uint32_t>( payload.size() ), fail_entry );
            CHECK( t, !latched_st.ok() );
        }
        fs::remove_all( base, ec );
    }
}  // namespace

void test_bion_v16_r3_sidecar( TestRun& t )
{
    test_dual_read_r1_r2_r3( t );
    test_ping_pong_and_manifest_codec( t );
    test_sidecar_store_ab_rollback_and_emmc_contract( t );
    test_emmc_guard_canonical_and_symlinks( t );
    test_fix1_manifest_into_and_consistency( t );
    test_fast_fuzzer_100k_v16_r1_r2_r3_and_sidecar( t );
    test_sidecar_readonly_latch_on_io_fault( t );
}
