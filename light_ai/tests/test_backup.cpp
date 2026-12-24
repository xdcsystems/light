// SPDX-License-Identifier: MIT
// tests/test_backup.cpp
// Unit tests for two-phase atomic paired eMMC backup (.bion + episodic.db, PR-W4-02).

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

#include "check.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "speech/emmc_backup.hpp"
#include "speech/sqlite_wal_store.hpp"
#include "suites.hpp"

namespace
{

using core::crc32c;
using light_ai::speech::check_emmc_capacity_75pct;
using light_ai::speech::cleanup_orphan_backup_tmp_dirs;
using light_ai::speech::ContextModality;
using light_ai::speech::EmmcBackupConfig;
using light_ai::speech::EmmcBackupResult;
using light_ai::speech::EpisodicRecord;
using light_ai::speech::run_paired_emmc_backup;
using light_ai::speech::SourceTrust;
using light_ai::speech::SqliteConfig;
using light_ai::speech::SqliteWalStore;

std::string read_text_file( const std::string& path )
{
    std::ifstream ifs( path, std::ios::binary );
    return std::string( ( std::istreambuf_iterator<char>( ifs ) ), std::istreambuf_iterator<char>() );
}

void write_bytes_file( const std::string& path, const std::string& content )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    ofs.write( content.data(), static_cast<std::streamsize>( content.size() ) );
}

std::string sql_file_path( const char* const filename )
{
#ifdef LIGHT_AI_SQL_DIR
    return std::string( LIGHT_AI_SQL_DIR ) + "/" + filename;
#else
    return std::string( "config/sql/" ) + filename;
#endif
}

void test_paired_backup_and_orphan_recovery( TestRun& t )
{
    const std::string root = "/tmp/light_ai_test_backup_" + std::to_string( ::getpid() );
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root );

    const std::string bion_src = root + "/active_state.bion";
    const std::string bion_payload = "BION_V16_TEST_SNAPSHOT_PAYLOAD_0123456789";
    write_bytes_file( bion_src, bion_payload );
    const uint32_t expected_bion_crc = crc32c( bion_payload.data(), bion_payload.size() );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    EpisodicRecord rec {};
    rec.tier0_key = 42uLL;
    rec.tier1_attr_id = 7u;
    rec.ts_utc_ms = 1700000000000LL;
    rec.clip_id = "clip_backup";
    rec.clip_path = "/tmp/clip_backup.h265";
    rec.summary = "paired backup test";
    rec.source_trust = SourceTrust::CuratorVerified;
    rec.context_modality = ContextModality::kVision;
    int64_t rowid = 0;
    CHECK( t, store.insert_episode( rec, rowid ).ok() );
    CHECK( t, rowid > 0 );

    // Simulate leftover .tmp dir from SIGKILL and an existing finalized snapshot.
    const std::string orphan_tmp = root + "/backup_20261220_g1.tmp";
    const std::string old_final = root + "/backup_20261220_g1";
    std::filesystem::create_directories( orphan_tmp );
    write_bytes_file( orphan_tmp + "/partial.bin", "stale" );
    std::filesystem::create_directories( old_final );
    write_bytes_file( old_final + "/manifest.json", "{\"old\":true}" );

    EmmcBackupConfig bcfg {};
    bcfg.backup_root_dir = root;
    bcfg.bion_source_path = bion_src;
    bcfg.backup_date_tag = "20261221";
    bcfg.bion_generation_id = 99uLL;
    bcfg.enforce_used_limit_75pct = false;

    EmmcBackupResult res {};
    const Status st = run_paired_emmc_backup( bcfg, store, res );
    CHECK( t, st.ok() );
    CHECK_EQ( t, res.orphans_removed, 1u );
    CHECK( t, !std::filesystem::exists( orphan_tmp ) );
    CHECK( t, std::filesystem::exists( old_final + "/manifest.json" ) );
    CHECK_EQ( t, res.bion_generation_id, 99uLL );
    CHECK_EQ( t, res.bion_bytes, static_cast<uint64_t>( bion_payload.size() ) );
    CHECK_EQ( t, res.bion_crc32c, expected_bion_crc );

    const std::string snap_db = res.final_dir + "/episodic.db";
    const std::string snap_db_bytes = read_text_file( snap_db );
    CHECK_EQ( t, res.db_crc32c, crc32c( snap_db_bytes.data(), snap_db_bytes.size() ) );

    const std::string manifest = read_text_file( res.manifest_path );
    CHECK( t, manifest.find( "\"bion_generation_id\":99" ) != std::string::npos );
    CHECK( t, manifest.find( "\"db_file\":\"episodic.db\"" ) != std::string::npos );

    // Re-running with same date & gen must fail closed with Busy and leave res unchanged.
    EmmcBackupResult sentinel {};
    sentinel.bion_generation_id = 777uLL;
    const Status dup_st = run_paired_emmc_backup( bcfg, store, sentinel );
    CHECK_EQ( t, static_cast<int>( dup_st.code() ), static_cast<int>( Errc::Busy ) );
    CHECK_EQ( t, sentinel.bion_generation_id, 777uLL );

    // Missing source .bion must fail without leaving .tmp behind or mutating sentinel.
    bcfg.bion_source_path = root + "/does_not_exist.bion";
    bcfg.bion_generation_id = 100uLL;
    const Status bad_st = run_paired_emmc_backup( bcfg, store, sentinel );
    CHECK( t, !bad_st.ok() );
    CHECK_EQ( t, sentinel.bion_generation_id, 777uLL );
    CHECK( t, !std::filesystem::exists( root + "/backup_20261221_g100.tmp" ) );

    // Capacity check with impossible required_bytes fails closed with ok == false.
    bool cap_ok = true;
    CHECK( t, check_emmc_capacity_75pct( root, UINT64_C( 1 ) << 60, cap_ok ).ok() );
    CHECK( t, !cap_ok );

    // Manual orphan cleanup on clean directory removes 0.
    uint32_t removed = 99u;
    CHECK( t, cleanup_orphan_backup_tmp_dirs( root, removed ).ok() );
    CHECK_EQ( t, removed, 0u );

    store.close();
    std::filesystem::remove_all( root );
}

}  // namespace

void test_consolidate_backup_cmd_dispatch( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_backup_cmd_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/bion" );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );
    EpisodicRecord rec {};
    rec.tier0_key = 99uLL;
    rec.tier1_attr_id = 11u;
    rec.ts_utc_ms = 1767225600000LL;
    rec.clip_id = "clip_cmd";
    rec.clip_path = root + "/clip_cmd.h265";
    rec.summary = "consolidate backup cmd test";
    rec.source_trust = SourceTrust::CuratorVerified;
    rec.context_modality = ContextModality::kVision;
    int64_t row_id = 0;
    CHECK( t, store.insert_episode( rec, row_id ).ok() );

    // Write valid BIONV15 headers into slot_A (gen 3) and slot_B (gen 4).
    const auto write_slot = [&]( const std::string& path, const uint64_t gen ) {
        bion::HeaderV15 hdr {};
        std::memcpy( hdr.magic, "BIONV15\0", 8u );
        hdr.generation_id = gen;
        std::ofstream f( path, std::ios::binary );
        f.write( reinterpret_cast<const char*>( &hdr ), static_cast<std::streamsize>( sizeof( hdr ) ) );
    };
    write_slot( root + "/bion/slot_A.bion", 3uLL );
    write_slot( root + "/bion/slot_B.bion", 4uLL );

    ipc::CmdConsolidateEpisodes cmd {};
    cmd.ts_mono_ns = 12345uLL;
    cmd.bion_generation_id = 4uLL;
    cmd.backup_pages_per_step = 64u;
    cmd.run_emmc_backup = 0u;
    EmmcBackupResult res {};
    const int64_t epoch_2026 = 1767225600LL;  // 20260101

    // Disabled flag fails closed with Invalid.
    CHECK_EQ( t, static_cast<int>( execute_consolidate_backup_cmd(
                     cmd, root + "/bion", root + "/emmc", epoch_2026, false, store, res ).code() ),
              static_cast<int>( Errc::Invalid ) );

    // Unsynced RTC fails closed with Busy.
    cmd.run_emmc_backup = 1u;
    CHECK_EQ( t, static_cast<int>( execute_consolidate_backup_cmd(
                     cmd, root + "/bion", root + "/emmc", 0LL, false, store, res ).code() ),
              static_cast<int>( Errc::Busy ) );

    // Unknown generation fails closed with Absent.
    cmd.bion_generation_id = 99uLL;
    CHECK_EQ( t, static_cast<int>( execute_consolidate_backup_cmd(
                     cmd, root + "/bion", root + "/emmc", epoch_2026, false, store, res ).code() ),
              static_cast<int>( Errc::Absent ) );

    // Matching generation 4 resolves slot_B.bion and completes atomic paired backup.
    cmd.bion_generation_id = 4uLL;
    CHECK( t, execute_consolidate_backup_cmd(
                  cmd, root + "/bion", root + "/emmc", epoch_2026, false, store, res ).ok() );
    CHECK_EQ( t, res.bion_generation_id, 4uLL );
    CHECK( t, res.final_dir.find( "backup_20260101_g4" ) != std::string::npos );
    CHECK( t, std::filesystem::exists( res.final_dir + "/state.bion" ) );
    CHECK( t, std::filesystem::exists( res.final_dir + "/episodic.db" ) );
    CHECK( t, std::filesystem::exists( res.manifest_path ) );

    store.close();
    std::filesystem::remove_all( root );
}

void test_backup( TestRun& t )
{
    test_paired_backup_and_orphan_recovery( t );
    test_consolidate_backup_cmd_dispatch( t );
}
