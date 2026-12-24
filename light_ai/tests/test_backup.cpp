// SPDX-License-Identifier: MIT
// tests/test_backup.cpp
// Unit tests for two-phase atomic paired eMMC backup (.bion + episodic.db, PR-W4-02).

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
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

namespace
{

struct SimCapLimit
{
    uint64_t max_allowed_bytes = 0uLL;
    uint64_t fixed_overhead_bytes = 0uLL;
};

uint64_t sum_dir_regular_bytes( const std::string& dir_path ) noexcept
{
    uint64_t total = 0uLL;
    std::error_code ec;
    for ( const auto& entry : std::filesystem::recursive_directory_iterator( dir_path, ec ) )
    {
        if ( ec )
        {
            break;
        }
        if ( entry.is_regular_file( ec ) && !ec )
        {
            const uint64_t sz = static_cast<uint64_t>( entry.file_size( ec ) );
            if ( !ec )
            {
                total += sz;
            }
        }
    }
    return total;
}

Status simulated_cap_check( const std::string& backup_root_dir,
                            const uint64_t required_bytes,
                            const uint64_t reclaimed_bytes,
                            const void* const user_ctx,
                            bool& out_ok ) noexcept
{
    if ( user_ctx == nullptr )
    {
        return make_status( Errc::Invalid, "sim_cap_null" );
    }
    const auto* const lim = static_cast<const SimCapLimit*>( user_ctx );
    const uint64_t raw_used = lim->fixed_overhead_bytes + sum_dir_regular_bytes( backup_root_dir );
    const uint64_t eff_used = ( raw_used > reclaimed_bytes ) ? ( raw_used - reclaimed_bytes ) : 0uLL;
    out_ok = ( eff_used <= lim->max_allowed_bytes ) && ( ( eff_used + required_bytes ) <= lim->max_allowed_bytes );
    return Status {};
}

std::vector<uint8_t> make_valid_bion_v15( const uint64_t gen_id, uint64_t& out_schema_hash )
{
    biocore::CpuNeonFp64Backend cpu {};
    const biocore::BioBackendInitConfig cfg { 16u, 48u, 64u, 10u, nullptr, 0u, 0u, 0u };
    if ( !cpu.init( cfg ).ok() )
    {
        return {};
    }
    const biocore::FastStepConfig step { 0.05, 10u, 0.0f, 1u, 0u, { 0u, 0u } };
    biocore::FastStepMetrics m {};
    if ( !cpu.step_fused( step, biocore::SensorySpikeBatch {}, -1, -1, m ).ok() )
    {
        return {};
    }
    std::vector<uint8_t> bytes;
    if ( !cpu.export_bion_v15( gen_id, 1767225600000000000uLL + gen_id, bytes ).ok() )
    {
        return {};
    }
    bion::HeaderV15 hdr {};
    std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );
    out_schema_hash = hdr.struct_schema_hash;
    return bytes;
}

void write_vec_file( const std::string& path, const std::vector<uint8_t>& bytes )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    ofs.write( reinterpret_cast<const char*>( bytes.data() ), static_cast<std::streamsize>( bytes.size() ) );
}

void test_e2e_backup_slot_loss_restore( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_e2e_restore_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/state" );
    std::filesystem::create_directories( root + "/emmc" );

    uint64_t schema_hash = 0uLL;
    const std::vector<uint8_t> gen5_bytes = make_valid_bion_v15( 5uLL, schema_hash );
    CHECK( t, !gen5_bytes.empty() );
    write_vec_file( root + "/state/slot_A.bion", gen5_bytes );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    ipc::CmdConsolidateEpisodes cmd {};
    cmd.ts_mono_ns = 555uLL;
    cmd.bion_generation_id = 5uLL;
    cmd.run_emmc_backup = 1u;
    EmmcBackupResult res {};
    CHECK( t, execute_consolidate_backup_cmd(
                  cmd, root + "/state", root + "/emmc", 1767225600LL, false, store, res ).ok() );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20260101_g5/state.bion" ) );

    // Simulate total NVMe A+B slot loss.
    std::filesystem::remove( root + "/state/slot_A.bion" );
    std::filesystem::remove( root + "/state/slot_B.bion" );

    biocore::BionAbConfig ab_cfg {};
    ab_cfg.state_dir = root + "/state";
    ab_cfg.emmc_backup_dir = root + "/emmc";
    ab_cfg.expected_schema_hash = schema_hash;
    biocore::BionAbWriter writer( ab_cfg );
    biocore::BionRecoveryResult rec {};
    CHECK( t, writer.recover_latest( rec ).ok() );
    CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::EmmcBackup ) );
    CHECK_EQ( t, rec.generation_id, 5uLL );
    CHECK( t, rec.bytes == gen5_bytes );
    CHECK( t, rec.loaded_path.find( "backup_20260101_g5/state.bion" ) != std::string::npos );
    CHECK( t, std::filesystem::exists( root + "/state/slot_A.bion" ) );

    store.close();
    std::filesystem::remove_all( root );
}

EmmcBackupConfig make_prune_cfg( const std::string& emmc_dir,
                                 const std::string& bion_src,
                                 const uint64_t gen,
                                 const bool enforce_cap,
                                 const uint32_t max_retained )
{
    EmmcBackupConfig bcfg {};
    bcfg.backup_root_dir = emmc_dir;
    bcfg.bion_source_path = bion_src;
    bcfg.backup_date_tag = "20261221";
    bcfg.bion_generation_id = gen;
    bcfg.enforce_used_limit_75pct = enforce_cap;
    bcfg.max_retained_backups = max_retained;
    return bcfg;
}

void test_retention_pruning_and_failure_safety( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_prune_a_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    // 1. Create 5 valid backups with max_retained_backups = 3 -> g1, g2 pruned; g3, g4, g5 kept.
    for ( uint64_t g = 1uLL; g <= 5uLL; ++g )
    {
        const EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, g, false, 3u );
        EmmcBackupResult res {};
        CHECK( t, run_paired_emmc_backup( bcfg, store, res ).ok() );
        if ( g >= 4uLL )
        {
            CHECK_EQ( t, res.pruned_count, 1u );
        }
    }
    CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g1" ) );
    CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g2" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g3" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g4" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g5" ) );

    // 2. Failed new backup must never prune existing valid backups.
    const EmmcBackupConfig bad_cfg = make_prune_cfg( root + "/emmc", root + "/missing.bion", 6uLL, false, 1u );
    EmmcBackupResult bad_res {};
    CHECK( t, !run_paired_emmc_backup( bad_cfg, store, bad_res ).ok() );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g3" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g4" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g5" ) );

    store.close();
    std::filesystem::remove_all( root );
}

void test_capacity_pre_prune_and_last_backup_guard( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_prune_b_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    for ( uint64_t g = 3uLL; g <= 5uLL; ++g )
    {
        EmmcBackupResult res {};
        CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, g, false, 3u ), store, res ).ok() );
    }

    // 1. Duplicate snapshot under >= 75% occupancy must fail Errc::Busy WITHOUT pre-pruning g3..g5.
    const uint64_t one_backup_bytes = sum_dir_regular_bytes( root + "/emmc/backup_20261221_g5" );
    const SimCapLimit pre_prune_lim { one_backup_bytes * 3uLL + 1024uLL, 0uLL };
    {
        EmmcBackupConfig dup_cfg = make_prune_cfg( root + "/emmc", bion_src, 5uLL, true, 3u );
        dup_cfg.capacity_check_fn = &simulated_cap_check;
        dup_cfg.capacity_check_ctx = &pre_prune_lim;
        EmmcBackupResult res {};
        CHECK_EQ( t, static_cast<int>( run_paired_emmc_backup( dup_cfg, store, res ).code() ),
                  static_cast<int>( Errc::Busy ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g3" ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g4" ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g5" ) );
    }

    // 2. >= 75% occupancy pre-prune reclaims oldest g3 before creating g6, preventing deadlock.
    {
        EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 6uLL, true, 3u );
        bcfg.capacity_check_fn = &simulated_cap_check;
        bcfg.capacity_check_ctx = &pre_prune_lim;
        EmmcBackupResult res {};
        CHECK( t, run_paired_emmc_backup( bcfg, store, res ).ok() );
        CHECK( t, res.pruned_count >= 1u );
        CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g3" ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g6" ) );
    }

    // 3. >= 75% occupancy with only 1 valid backup left + 1 corrupt dir: never delete last valid backup g6.
    std::filesystem::remove_all( root + "/emmc/backup_20261221_g4" );
    std::filesystem::remove_all( root + "/emmc/backup_20261221_g5" );
    std::filesystem::create_directories( root + "/emmc/backup_20261221_g2" );
    write_bytes_file( root + "/emmc/backup_20261221_g2/manifest.json", "{\"schema_version\":1}" );
    const SimCapLimit impossible_lim { 100uLL, 1000uLL };
    {
        EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 7uLL, true, 3u );
        bcfg.capacity_check_fn = &simulated_cap_check;
        bcfg.capacity_check_ctx = &impossible_lim;
        EmmcBackupResult res {};
        const Status st = run_paired_emmc_backup( bcfg, store, res );
        CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::NoMemory ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g6/state.bion" ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g6/manifest.json" ) );
        CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g7" ) );
    }

    store.close();
    std::filesystem::remove_all( root );
}

void test_unreachable_capacity_preserves_all_valid_backups( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_b1_unreach_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    for ( uint64_t g = 3uLL; g <= 5uLL; ++g )
    {
        EmmcBackupResult res {};
        CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, g, false, 3u ), store, res ).ok() );
    }

    // External overhead makes <= 75% unreachable even if g3 and g4 were deleted.
    const uint64_t one_backup_bytes = sum_dir_regular_bytes( root + "/emmc/backup_20261221_g5" );
    const SimCapLimit unreachable_lim { one_backup_bytes * 2uLL, one_backup_bytes * 2uLL };
    EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 6uLL, true, 3u );
    bcfg.capacity_check_fn = &simulated_cap_check;
    bcfg.capacity_check_ctx = &unreachable_lim;
    EmmcBackupResult res {};
    const Status st = run_paired_emmc_backup( bcfg, store, res );
    CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::NoMemory ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g3/state.bion" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g4/state.bion" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g5/state.bion" ) );
    CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g6" ) );

    store.close();
    std::filesystem::remove_all( root );
}

void test_unknown_io_and_single_usable_bion_guards( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_b2_guards_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    EmmcBackupResult res5 {};
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 5uLL, false, 3u ), store, res5 ).ok() );
    const uint64_t one_backup_bytes = sum_dir_regular_bytes( root + "/emmc/backup_20261221_g5" );

    // 1. Single backup with corrupt episodic.db but valid state.bion must NEVER be deleted.
    write_bytes_file( root + "/emmc/backup_20261221_g5/episodic.db", "CORRUPT_DB" );
    const SimCapLimit tight_lim { one_backup_bytes + 4096uLL, 0uLL };
    {
        EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 6uLL, true, 3u );
        bcfg.capacity_check_fn = &simulated_cap_check;
        bcfg.capacity_check_ctx = &tight_lim;
        EmmcBackupResult res {};
        const Status st = run_paired_emmc_backup( bcfg, store, res );
        CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::NoMemory ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g5/state.bion" ) );
        CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g6" ) );
    }

    // 2. Unreadable manifest (EACCES -> Unknown) must NEVER be deleted even when deleting it would fit.
    if ( ::geteuid() != 0u )
    {
        std::filesystem::remove_all( root + "/emmc/backup_20261221_g5" );
        EmmcBackupResult res7 {};
        EmmcBackupResult res8 {};
        CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 7uLL, false, 3u ), store, res7 ).ok() );
        CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 8uLL, false, 3u ), store, res8 ).ok() );
        const std::string unreadable_manifest = root + "/emmc/backup_20261221_g7/manifest.json";
        CHECK_EQ( t, ::chmod( unreadable_manifest.c_str(), 0000 ), 0 );
        // g7 + g8 + g9 ~= 3*B > 2*B + 4096, while g8 + g9 ~= 2*B <= 2*B + 4096:
        // if g7 were misclassified as Corrupt, Pass 1 would delete g7 and g9 would succeed.
        const SimCapLimit need_g7_lim { one_backup_bytes * 2uLL + 4096uLL, 0uLL };
        EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 9uLL, true, 3u );
        bcfg.capacity_check_fn = &simulated_cap_check;
        bcfg.capacity_check_ctx = &need_g7_lim;
        EmmcBackupResult res {};
        const Status st = run_paired_emmc_backup( bcfg, store, res );
        CHECK_EQ( t, ::chmod( unreadable_manifest.c_str(), 0640 ), 0 );
        CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::NoMemory ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g7/state.bion" ) );
        CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g8/state.bion" ) );
        CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g9" ) );
    }

    store.close();
    std::filesystem::remove_all( root );
}

void test_generation_reset_never_prunes_new_backup( TestRun& t )
{
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_n1_reset_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    for ( uint64_t g = 3uLL; g <= 5uLL; ++g )
    {
        EmmcBackupResult res {};
        CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, g, false, 3u ), store, res ).ok() );
    }

    // New backup with lower generation_id (counter reset) must NOT be pruned by retention.
    EmmcBackupResult res1 {};
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 1uLL, false, 3u ), store, res1 ).ok() );
    CHECK_EQ( t, res1.pruned_count, 1u );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g1/state.bion" ) );
    CHECK( t, !std::filesystem::exists( root + "/emmc/backup_20261221_g3" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g4/state.bion" ) );
    CHECK( t, std::filesystem::exists( root + "/emmc/backup_20261221_g5/state.bion" ) );

    store.close();
    std::filesystem::remove_all( root );
}

void plant_rmdir_blocker( TestRun& t, const std::string& backup_dir, const std::string& payload )
{
    std::filesystem::create_directories( backup_dir + "/nested" );
    write_bytes_file( backup_dir + "/nested/blocker.txt", payload );
    CHECK_EQ( t, ::chmod( ( backup_dir + "/nested" ).c_str(), 0555 ), 0 );
}

void clear_rmdir_blocker( const std::string& backup_dir )
{
    (void)::chmod( ( backup_dir + "/nested" ).c_str(), 0755 );
    (void)::chmod( ( backup_dir + ".removing.tmp/nested" ).c_str(), 0755 );
}

Status projected_ok_then_fail_check( const std::string&,
                                     const uint64_t,
                                     const uint64_t reclaimed_bytes,
                                     const void*,
                                     bool& out_ok ) noexcept
{
    out_ok = ( reclaimed_bytes > 0uLL );
    return Status {};
}

void test_partial_removal_capacity_preserves_last_valid_fit( TestRun& t )
{
    if ( ::geteuid() == 0u )
    {
        return;
    }
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_partial_fit_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    EmmcBackupResult res1 {};
    EmmcBackupResult res2 {};
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 1uLL, false, 3u ), store, res1 ).ok() );
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 2uLL, false, 3u ), store, res2 ).ok() );

    const std::string g1_dir = root + "/emmc/backup_20261221_g1";
    const std::string g2_dir = root + "/emmc/backup_20261221_g2";
    const std::string g3_dir = root + "/emmc/backup_20261221_g3";
    const uint64_t one_backup_bytes = sum_dir_regular_bytes( g2_dir );
    plant_rmdir_blocker( t, g1_dir, std::string( 64u, 'X' ) );

    const SimCapLimit lim { one_backup_bytes * 2uLL + 4096uLL, 0uLL };
    EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 3uLL, true, 3u );
    bcfg.capacity_check_fn = &simulated_cap_check;
    bcfg.capacity_check_ctx = &lim;
    EmmcBackupResult res3 {};
    const Status st = run_paired_emmc_backup( bcfg, store, res3 );

    CHECK( t, st.ok() );
    CHECK( t, !std::filesystem::exists( g1_dir ) );
    CHECK( t, !std::filesystem::exists( g1_dir + ".removing.tmp/state.bion" ) );
    CHECK( t, std::filesystem::exists( g1_dir + ".removing.tmp/nested/blocker.txt" ) );
    CHECK( t, std::filesystem::exists( g2_dir + "/state.bion" ) );
    CHECK( t, std::filesystem::exists( g2_dir + "/episodic.db" ) );
    CHECK( t, std::filesystem::exists( g3_dir + "/state.bion" ) );

    clear_rmdir_blocker( g1_dir );
    store.close();
    std::filesystem::remove_all( root );
}

void test_partial_removal_capacity_unmet_preserves_last_valid( TestRun& t )
{
    if ( ::geteuid() == 0u )
    {
        return;
    }
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_partial_unmet_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    EmmcBackupResult res1 {};
    EmmcBackupResult res2 {};
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 1uLL, false, 3u ), store, res1 ).ok() );
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 2uLL, false, 3u ), store, res2 ).ok() );

    const std::string g1_dir = root + "/emmc/backup_20261221_g1";
    const std::string g2_dir = root + "/emmc/backup_20261221_g2";
    const std::string g3_dir = root + "/emmc/backup_20261221_g3";
    plant_rmdir_blocker( t, g1_dir, std::string( 64u, 'Y' ) );

    EmmcBackupConfig bcfg = make_prune_cfg( root + "/emmc", bion_src, 3uLL, true, 3u );
    bcfg.capacity_check_fn = &projected_ok_then_fail_check;
    bcfg.capacity_check_ctx = nullptr;
    EmmcBackupResult res3 {};
    const Status st = run_paired_emmc_backup( bcfg, store, res3 );

    CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::NoMemory ) );
    CHECK( t, !std::filesystem::exists( g1_dir ) );
    CHECK( t, !std::filesystem::exists( g1_dir + ".removing.tmp/state.bion" ) );
    CHECK( t, std::filesystem::exists( g1_dir + ".removing.tmp/nested/blocker.txt" ) );
    CHECK( t, std::filesystem::exists( g2_dir + "/state.bion" ) );
    CHECK( t, std::filesystem::exists( g2_dir + "/episodic.db" ) );
    CHECK( t, !std::filesystem::exists( g3_dir ) );

    clear_rmdir_blocker( g1_dir );
    store.close();
    std::filesystem::remove_all( root );
}

void test_partial_removal_retention_no_overprune( TestRun& t )
{
    if ( ::geteuid() == 0u )
    {
        return;
    }
    const std::string root = ( std::filesystem::temp_directory_path() /
                               ( "light_ai_test_partial_ret_" +
                                 std::to_string( static_cast<unsigned long>( ::getpid() ) ) ) )
                                 .string();
    std::filesystem::remove_all( root );
    std::filesystem::create_directories( root + "/emmc" );

    const std::string bion_src = root + "/active.bion";
    write_bytes_file( bion_src, std::string( 4096u, 'B' ) );

    const std::string db_path = root + "/episodic.db";
    SqliteWalStore store;
    SqliteConfig scfg {};
    scfg.db_path = db_path.c_str();
    CHECK( t, store.open( scfg ).ok() );
    CHECK( t, store.exec_schema_file( sql_file_path( "episodic_schema.sql" ).c_str() ).ok() );

    EmmcBackupResult res1 {};
    EmmcBackupResult res2 {};
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 1uLL, false, 3u ), store, res1 ).ok() );
    CHECK( t, run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 2uLL, false, 3u ), store, res2 ).ok() );

    const std::string g1_dir = root + "/emmc/backup_20261221_g1";
    const std::string g2_dir = root + "/emmc/backup_20261221_g2";
    const std::string g3_dir = root + "/emmc/backup_20261221_g3";
    plant_rmdir_blocker( t, g1_dir, std::string( 64u, 'Z' ) );

    // With g1, g2, and new protected g3 (3 valid) and max_retained_backups = 2:
    // partial removal of g1 must still decrement valid_count (3 -> 2) so g2 is NOT over-pruned.
    EmmcBackupResult res3 {};
    const Status st = run_paired_emmc_backup( make_prune_cfg( root + "/emmc", bion_src, 3uLL, false, 2u ), store, res3 );

    CHECK( t, st.ok() );
    CHECK_EQ( t, res3.pruned_count, 1u );
    CHECK( t, !std::filesystem::exists( g1_dir ) );
    CHECK( t, !std::filesystem::exists( g1_dir + ".removing.tmp/state.bion" ) );
    CHECK( t, std::filesystem::exists( g1_dir + ".removing.tmp/nested/blocker.txt" ) );
    CHECK( t, std::filesystem::exists( g2_dir + "/state.bion" ) );
    CHECK( t, std::filesystem::exists( g2_dir + "/episodic.db" ) );
    CHECK( t, std::filesystem::exists( g3_dir + "/state.bion" ) );

    clear_rmdir_blocker( g1_dir );
    store.close();
    std::filesystem::remove_all( root );
}

}  // namespace

void test_backup( TestRun& t )
{
    test_paired_backup_and_orphan_recovery( t );
    test_consolidate_backup_cmd_dispatch( t );
    test_e2e_backup_slot_loss_restore( t );
    test_retention_pruning_and_failure_safety( t );
    test_capacity_pre_prune_and_last_backup_guard( t );
    test_unreachable_capacity_preserves_all_valid_backups( t );
    test_unknown_io_and_single_usable_bion_guards( t );
    test_generation_reset_never_prunes_new_backup( t );
    test_partial_removal_capacity_preserves_last_valid_fit( t );
    test_partial_removal_capacity_unmet_preserves_last_valid( t );
    test_partial_removal_retention_no_overprune( t );
}
