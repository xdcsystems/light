// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore/include/biocore/bion_ab_writer.hpp:
// Atomic A/B slot rotation, backup pin guard, statvfs preflight, Recovery Ladder steps 1..6, and the refusals that must
// leave every slot byte for byte as it was (disarmed writer, schema mismatch, I/O error, stale generation).

#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    std::vector<uint8_t> make_snapshot( const uint64_t gen_id, const uint64_t schema_override = 0uLL )
    {
        biocore::CpuNeonFp64Backend cpu{};
        const biocore::BioBackendInitConfig cfg{ 16u, 48u, 64u, 10u, nullptr, 0u, 0u, 0u };
        if ( !cpu.init( cfg ).ok() )
        {
            return {};
        }
        const biocore::FastStepConfig step{ 0.05, 10u, 0.0f, 1u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics m{};
        for ( uint64_t k = 0uLL; k < ( gen_id % 5uLL ) + 1uLL; ++k )
        {
            const Status st = cpu.step_fused( step, biocore::SensorySpikeBatch{}, -1, -1, m );
            if ( !st.ok() )
            {
                return {};
            }
        }
        std::vector<uint8_t> bytes;
        if ( !cpu.export_bion_v15( gen_id, 1700000000000000000uLL + gen_id, bytes ).ok() )
        {
            return {};
        }
        if ( schema_override != 0uLL )
        {
            bion::HeaderV15 hdr{};
            std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );
            hdr.struct_schema_hash = schema_override;
            const Status fin = bion::finalize_header_v15( hdr, bytes.data(), bytes.size() );
            if ( fin.ok() )
            {
                std::memcpy( bytes.data(), &hdr, sizeof( hdr ) );
            }
        }
        return bytes;
    }

    std::vector<uint8_t> read_raw_file( const std::filesystem::path& path )
    {
        std::ifstream ifs( path, std::ios::binary );
        return std::vector<uint8_t>( std::istreambuf_iterator<char>( ifs ), std::istreambuf_iterator<char>() );
    }

    // open() of a symlink to itself fails with ELOOP for every user, root too: a stand-in for EIO / EACCES.
    void make_unreadable( const std::filesystem::path& path )
    {
        std::filesystem::remove( path );
        std::filesystem::create_symlink( path.filename(), path );
    }

    struct Dirs
    {
        explicit Dirs( const std::filesystem::path& base )
          : state( base / "state" ), backup( base / "backup" ), seed( base / "seed_genome.bion" )
        {
            std::filesystem::create_directories( state );
            std::filesystem::create_directories( backup );
        }

        biocore::BionAbConfig config() const
        {
            return { state.string(), backup.string(), seed.string(), biocore::kBioCoreSchemaHashV15, 1024uLL };
        }
        std::filesystem::path slot_a() const { return state / "slot_A.bion"; }
        std::filesystem::path slot_b() const { return state / "slot_B.bion"; }

        std::filesystem::path state;
        std::filesystem::path backup;
        std::filesystem::path seed;
    };

    constexpr uint64_t kOtherSchema = 0x123456789ABCDEF0uLL;

    void write_raw_file( const std::filesystem::path& path, const std::vector<uint8_t>& bytes )
    {
        std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
        ofs.write( reinterpret_cast<const char*>( bytes.data() ), static_cast<std::streamsize>( bytes.size() ) );
    }

    void check_ab_rotation_pin_and_enospc( TestRun& t, const std::filesystem::path& root )
    {
        const std::filesystem::path state_dir = root / "state_rot";
        std::filesystem::create_directories( state_dir );

        const std::vector<uint8_t> s1 = make_snapshot( 1uLL );
        const std::vector<uint8_t> s2 = make_snapshot( 2uLL );
        const std::vector<uint8_t> s3 = make_snapshot( 3uLL );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        {
            const biocore::BionAbConfig cfg{ state_dir.string(), "", "", biocore::kBioCoreSchemaHashV15, 1024uLL };
            biocore::BionAbWriter writer( cfg );
            CHECK( t, writer.arm_fresh_state().ok() );

            CHECK( t, writer.write_next_slot( s1.data(), s1.size(), slot ).ok() );
            CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotA ) );
            CHECK( t, std::filesystem::exists( state_dir / "slot_A.bion" ) );
            CHECK( t, !std::filesystem::exists( state_dir / "slot_A.bion.tmp" ) );

            CHECK( t, writer.write_next_slot( s2.data(), s2.size(), slot ).ok() );
            CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotB ) );
            CHECK_EQ( t, writer.active_generation_id(), 2uLL );

            // Pin SlotA (which is the next write target while SlotB is active) -> must refuse with Errc::Busy
            writer.pin_backup_slot( biocore::BionSlotId::SlotA );
            CHECK_EQ( t, writer.write_next_slot( s3.data(), s3.size(), slot ).code(), Errc::Busy );
            writer.unpin_backup_slot();
            CHECK( t, writer.write_next_slot( s3.data(), s3.size(), slot ).ok() );
            CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotA ) );
        }

        // statvfs preflight: impossible free-space margin -> Errc::NoMemory without touching valid slots
        const biocore::BionAbConfig tight_cfg{
            state_dir.string(), "", "", biocore::kBioCoreSchemaHashV15, std::numeric_limits<uint64_t>::max() / 4uLL
        };
        biocore::BionAbWriter tight_writer( tight_cfg );
        biocore::BionRecoveryResult tight_rec{};
        CHECK( t, tight_writer.recover_latest( tight_rec ).ok() );
        const std::vector<uint8_t> s4 = make_snapshot( 4uLL );
        CHECK_EQ( t, tight_writer.write_next_slot( s4.data(), s4.size(), slot ).code(), Errc::NoMemory );
        CHECK( t, read_raw_file( state_dir / "slot_A.bion" ) == s3 );
        CHECK( t, read_raw_file( state_dir / "slot_B.bion" ) == s2 );
    }

    void check_recovery_ladder_steps( TestRun& t, const std::filesystem::path& root )
    {
        const std::filesystem::path state_dir = root / "state_rec";
        const std::filesystem::path backup_dir = root / "emmc_bk";
        const std::filesystem::path seed_path = root / "seed_genome.bion";
        std::filesystem::create_directories( state_dir );
        std::filesystem::create_directories( backup_dir );

        const std::vector<uint8_t> g5 = make_snapshot( 5uLL );
        const std::vector<uint8_t> g6 = make_snapshot( 6uLL );
        const std::vector<uint8_t> g0 = make_snapshot( 0uLL );
        write_raw_file( state_dir / "slot_A.bion", g5 );
        write_raw_file( state_dir / "slot_B.bion", g6 );
        write_raw_file( state_dir / "slot_A.bion.tmp", g5 );
        write_raw_file( backup_dir / "daily_gen4.bion", make_snapshot( 4uLL ) );
        write_raw_file( seed_path, g0 );

        const biocore::BionAbConfig cfg{
            state_dir.string(), backup_dir.string(), seed_path.string(), biocore::kBioCoreSchemaHashV15, 1024uLL
        };
        biocore::BionAbWriter writer( cfg );
        biocore::BionRecoveryResult rec{};

        // Step 1 + 4: removes dangling .tmp and picks highest generation_id (SlotB gen 6)
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK( t, !std::filesystem::exists( state_dir / "slot_A.bion.tmp" ) );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::SlotB ) );
        CHECK_EQ( t, rec.generation_id, 6uLL );

        // Corrupt SlotB -> falls back to intact SlotA (gen 5)
        std::vector<uint8_t> corrupt_b = g6;
        corrupt_b[300] ^= 0xFFu;
        write_raw_file( state_dir / "slot_B.bion", corrupt_b );
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::SlotA ) );
        CHECK_EQ( t, rec.generation_id, 5uLL );

        // Schema mismatch on SlotB -> fail-fast Errc::Unsupported without overwriting SlotA
        write_raw_file( state_dir / "slot_B.bion", make_snapshot( 9uLL, 0x123456789ABCDEF0uLL ) );
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Unsupported );
        CHECK( t, std::filesystem::exists( state_dir / "slot_A.bion" ) );

        // Corrupt BOTH NVMe slots -> Step 5 falls back to eMMC backup (gen 4) and restores slot_A.bion
        write_raw_file( state_dir / "slot_A.bion", corrupt_b );
        write_raw_file( state_dir / "slot_B.bion", corrupt_b );
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::EmmcBackup ) );
        CHECK_EQ( t, rec.generation_id, 4uLL );

        // Next recovery finds restored SlotA directly
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::SlotA ) );
        CHECK_EQ( t, rec.generation_id, 4uLL );

        // Corrupt slots AND remove eMMC backup -> Step 6 falls back to read-only seed_genome.bion (gen 0)
        write_raw_file( state_dir / "slot_A.bion", corrupt_b );
        std::filesystem::remove( backup_dir / "daily_gen4.bion" );
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::SeedGenome ) );
        CHECK_EQ( t, rec.generation_id, 0uLL );
    }

    void check_disarmed_writer_keeps_slots( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "disarmed" );
        const std::vector<uint8_t> g5 = make_snapshot( 5uLL );
        const std::vector<uint8_t> foreign = make_snapshot( 9uLL, kOtherSchema );
        const std::vector<uint8_t> g100 = make_snapshot( 100uLL );
        write_raw_file( d.slot_a(), g5 );
        write_raw_file( d.slot_b(), foreign );
        write_raw_file( d.backup / "daily.bion", make_snapshot( 4uLL ) );

        // A writer nobody armed: neither recover_latest() nor arm_fresh_state() was called.
        biocore::BionAbWriter writer( d.config() );
        biocore::BionSlotId slot = biocore::BionSlotId::SlotB;
        CHECK( t, !writer.ready_for_writes() );
        CHECK_EQ( t, writer.write_next_slot( g100.data(), g100.size(), slot ).code(), Errc::Failed );
        CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::None ) );

        // A failed recovery keeps it disarmed, and "fresh state" is refused while slots exist.
        biocore::BionRecoveryResult rec{};
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Unsupported );
        CHECK( t, rec.bytes.empty() );
        CHECK_EQ( t, writer.write_next_slot( g100.data(), g100.size(), slot ).code(), Errc::Failed );
        CHECK_EQ( t, writer.arm_fresh_state().code(), Errc::Busy );
        CHECK_EQ( t, writer.write_next_slot( g100.data(), g100.size(), slot ).code(), Errc::Failed );
        CHECK( t, read_raw_file( d.slot_a() ) == g5 );
        CHECK( t, read_raw_file( d.slot_b() ) == foreign );

        // An armed writer is disarmed again by a recovery that fails later.
        std::filesystem::remove( d.slot_b() );
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK( t, writer.ready_for_writes() );
        write_raw_file( d.slot_b(), foreign );
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Unsupported );
        CHECK_EQ( t, writer.write_next_slot( g100.data(), g100.size(), slot ).code(), Errc::Failed );
        CHECK( t, read_raw_file( d.slot_a() ) == g5 );
        CHECK( t, read_raw_file( d.slot_b() ) == foreign );

        // The default config checks the schema too.
        CHECK_EQ( t, biocore::BionAbConfig{}.expected_schema_hash, biocore::kBioCoreSchemaHashV15 );
    }

    void check_io_error_is_not_corruption( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "io_error" );
        const std::vector<uint8_t> g5 = make_snapshot( 5uLL );
        const std::vector<uint8_t> g7 = make_snapshot( 7uLL );
        write_raw_file( d.slot_a(), g5 );
        write_raw_file( d.backup / "daily.bion", make_snapshot( 4uLL ) );
        make_unreadable( d.slot_b() );

        // The newer slot cannot be read: no silent step back to the older one, nothing written.
        biocore::BionAbWriter writer( d.config() );
        biocore::BionRecoveryResult rec{};
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        const Status one_bad = writer.recover_latest( rec );
        CHECK_EQ( t, one_bad.code(), Errc::Failed );
        CHECK( t, one_bad.sys() != 0 );  // carries the errno
        CHECK_EQ( t, writer.write_next_slot( g7.data(), g7.size(), slot ).code(), Errc::Failed );
        CHECK( t, read_raw_file( d.slot_a() ) == g5 );
        CHECK( t, std::filesystem::is_symlink( d.slot_b() ) );

        // Both slots cannot be read: the older backup is not restored over slot_A.
        make_unreadable( d.slot_a() );
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Failed );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::None ) );
        CHECK( t, std::filesystem::is_symlink( d.slot_a() ) );
        CHECK( t, std::filesystem::is_symlink( d.slot_b() ) );

        // A directory in place of a slot is an error of the same kind.
        std::filesystem::remove( d.slot_a() );
        std::filesystem::create_directory( d.slot_a() );
        std::filesystem::remove( d.slot_b() );
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Failed );
        std::filesystem::remove( d.slot_a() );

        // The error is gone: the same writer recovers the newest slot and takes writes again.
        write_raw_file( d.slot_a(), g5 );
        write_raw_file( d.slot_b(), make_snapshot( 6uLL ) );
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, rec.generation_id, 6uLL );
        CHECK( t, writer.write_next_slot( g7.data(), g7.size(), slot ).ok() );
        CHECK( t, read_raw_file( d.slot_a() ) == g7 );
    }

    void check_generation_order( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "generation" );
        const std::vector<uint8_t> g0 = make_snapshot( 0uLL );
        const std::vector<uint8_t> g1 = make_snapshot( 1uLL );
        const std::vector<uint8_t> g2 = make_snapshot( 2uLL );
        const std::vector<uint8_t> g3 = make_snapshot( 3uLL );
        write_raw_file( d.seed, g0 );

        biocore::BionRecoveryResult rec{};
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        {
            // From the seed (generation 0) the first write must be above 0.
            biocore::BionAbWriter writer( d.config() );
            CHECK( t, writer.recover_latest( rec ).ok() );
            CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::SeedGenome ) );
            CHECK_EQ( t, writer.write_next_slot( g0.data(), g0.size(), slot ).code(), Errc::Invalid );
            CHECK( t, !std::filesystem::exists( d.slot_a() ) );
            CHECK( t, writer.write_next_slot( g1.data(), g1.size(), slot ).ok() );
            CHECK( t, writer.write_next_slot( g3.data(), g3.size(), slot ).ok() );

            // Stale and equal generations are refused; both slots keep their bytes.
            for ( const std::vector<uint8_t>* const stale : { &g0, &g1, &g2, &g3 } )
            {
                CHECK_EQ( t, writer.write_next_slot( stale->data(), stale->size(), slot ).code(), Errc::Invalid );
                CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::None ) );
            }
            CHECK( t, read_raw_file( d.slot_a() ) == g1 );
            CHECK( t, read_raw_file( d.slot_b() ) == g3 );
            CHECK_EQ( t, writer.active_generation_id(), 3uLL );
        }

        // The order survives a restart: the floor is the recovered generation.
        biocore::BionAbWriter restarted( d.config() );
        CHECK( t, restarted.recover_latest( rec ).ok() );
        CHECK_EQ( t, rec.generation_id, 3uLL );
        CHECK_EQ( t, restarted.write_next_slot( g3.data(), g3.size(), slot ).code(), Errc::Invalid );
        const std::vector<uint8_t> g4 = make_snapshot( 4uLL );
        CHECK( t, restarted.write_next_slot( g4.data(), g4.size(), slot ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotA ) );
        CHECK( t, restarted.recover_latest( rec ).ok() );
        CHECK_EQ( t, rec.generation_id, 4uLL );
    }

    void check_incompatible_backups( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "backups" );
        write_raw_file( d.seed, make_snapshot( 0uLL ) );
        write_raw_file( d.backup / "a_foreign.bion", make_snapshot( 8uLL, kOtherSchema ) );
        std::vector<uint8_t> corrupt = make_snapshot( 7uLL );
        corrupt[300] ^= 0xFFu;
        write_raw_file( d.backup / "b_corrupt.bion", corrupt );

        // Only foreign and corrupt backups: Unsupported, not the seed genome; no slot appears.
        biocore::BionAbWriter writer( d.config() );
        biocore::BionRecoveryResult rec{};
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Unsupported );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::None ) );
        CHECK( t, !writer.ready_for_writes() );
        CHECK( t, !std::filesystem::exists( d.slot_a() ) );

        // With an unreadable one next to it the answer stays Unsupported, whatever the directory order.
        make_unreadable( d.backup / "c_unreadable.bion" );
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Unsupported );

        // Only an unreadable one: the I/O error, not the seed genome.
        std::filesystem::remove( d.backup / "a_foreign.bion" );
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Failed );
        CHECK( t, !std::filesystem::exists( d.slot_a() ) );

        // A backup "directory" that cannot be opened at all: an I/O error as well.
        biocore::BionAbConfig no_dir = d.config();
        no_dir.emmc_backup_dir = d.seed.string();
        CHECK_EQ( t, biocore::BionAbWriter( no_dir ).recover_latest( rec ).code(), Errc::Failed );

        // A valid backup wins over all of them.
        const std::vector<uint8_t> g4 = make_snapshot( 4uLL );
        write_raw_file( d.backup / "d_valid.bion", g4 );
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::EmmcBackup ) );
        CHECK( t, read_raw_file( d.slot_a() ) == g4 );
    }

    void check_backup_survives_failed_restore( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "restore" );
        const std::vector<uint8_t> g4 = make_snapshot( 4uLL );
        write_raw_file( d.backup / "daily.bion", g4 );
        std::filesystem::create_directory( d.state / "slot_A.bion.tmp" );  // the restore cannot open its temporary file

        biocore::BionAbWriter writer( d.config() );
        biocore::BionRecoveryResult rec{};
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::EmmcBackup ) );
        CHECK_EQ( t, static_cast<uint8_t>( rec.active_slot ), static_cast<uint8_t>( biocore::BionSlotId::None ) );
        CHECK_EQ( t, rec.generation_id, 4uLL );
        CHECK( t, rec.bytes == g4 );
        CHECK( t, !std::filesystem::exists( d.slot_a() ) );

        // The generation floor is the backup's; the next checkpoint lands once the directory is writable again.
        std::filesystem::remove( d.state / "slot_A.bion.tmp" );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK_EQ( t, writer.write_next_slot( g4.data(), g4.size(), slot ).code(), Errc::Invalid );
        const std::vector<uint8_t> g5 = make_snapshot( 5uLL );
        CHECK( t, writer.write_next_slot( g5.data(), g5.size(), slot ).ok() );
        CHECK( t, read_raw_file( d.slot_a() ) == g5 );
    }

    void check_nofollow_and_space_overflow( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "nofollow" );
        const std::vector<uint8_t> g5 = make_snapshot( 5uLL );
        const std::filesystem::path real_target = root / "nofollow" / "real_target.bion";
        write_raw_file( real_target, g5 );
        std::filesystem::create_symlink( real_target, d.slot_a() );

        biocore::BionAbWriter writer( d.config() );
        biocore::BionRecoveryResult rec{};
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Failed );
        std::filesystem::remove( d.slot_a() );

        // Overflowing min_free_margin_bytes must not wrap uint64_t addition in check_free_space().
        write_raw_file( d.slot_a(), g5 );
        write_raw_file( d.state / "slot_B.bion.tmp", g5 );
        biocore::BionAbConfig ovf_cfg = d.config();
        ovf_cfg.min_free_margin_bytes = std::numeric_limits<uint64_t>::max() - 1uLL;
        biocore::BionAbWriter ovf_writer( ovf_cfg );
        CHECK( t, ovf_writer.recover_latest( rec ).ok() );
        CHECK( t, !std::filesystem::exists( d.state / "slot_B.bion.tmp" ) );
        const std::vector<uint8_t> g6 = make_snapshot( 6uLL );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK_EQ( t, ovf_writer.write_next_slot( g6.data(), g6.size(), slot ).code(), Errc::NoMemory );
        CHECK( t, read_raw_file( d.slot_a() ) == g5 );
    }
    // A state_dir whose slot paths do not fit the 1 KiB stack path buffers fails closed (Errc::Invalid), never truncates.
    void check_path_too_long_fails_closed( TestRun& t, const std::filesystem::path& root )
    {
        biocore::BionAbConfig cfg = Dirs( root / "pathlen" ).config();
        cfg.state_dir = ( root / "pathlen" / std::string( 1100u, 'd' ) ).string();
        biocore::BionAbWriter writer( cfg );
        CHECK_EQ( t, writer.arm_fresh_state().code(), Errc::Invalid );
        biocore::BionRecoveryResult rec{};
        CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Invalid );
        const std::vector<uint8_t> g1 = make_snapshot( 1uLL );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK_EQ( t, writer.write_next_slot( g1.data(), g1.size(), slot ).code(), Errc::Failed );  // never armed
        CHECK( t, slot == biocore::BionSlotId::None );
    }

    // base + "/" + 'd' runs split by '/' every 200 chars (each component < NAME_MAX), exactly total bytes, no trailing '/'.
    std::string padded_dir( const std::string& base, const size_t total )
    {
        std::string s = base + "/";
        size_t run = 0u;
        while ( s.size() < total )
        {
            const bool sep = ( run == 200u ) && ( s.size() + 1u < total );
            s.push_back( sep ? '/' : 'd' );
            run = sep ? 0u : run + 1u;
        }
        return s;
    }

    // Boundary of the 1 KiB path buffer: the longest staged name is "/slot_X.bion.tmp" (16 bytes + NUL), so a 1007-byte
    // state_dir arms while 1008 bytes fail closed, even though "/slot_X.bion" alone would still fit up to 1011 bytes.
    void check_path_len_boundary( TestRun& t, const std::filesystem::path& root )
    {
        const std::string base = ( root / "pathbound" ).string();
        biocore::BionAbConfig fits_cfg = Dirs( root / "pathbound" ).config();
        fits_cfg.state_dir = padded_dir( base, 1007u );
        CHECK_EQ( t, fits_cfg.state_dir.size(), size_t{ 1007u } );
        biocore::BionAbWriter fits( fits_cfg );
        CHECK( t, fits.arm_fresh_state().ok() );

        for ( const size_t len : { size_t{ 1008u }, size_t{ 1011u } } )
        {
            biocore::BionAbConfig cfg = fits_cfg;
            cfg.state_dir = padded_dir( base, len );
            biocore::BionAbWriter writer( cfg );
            CHECK_EQ( t, writer.arm_fresh_state().code(), Errc::Invalid );
            biocore::BionRecoveryResult rec{};
            CHECK_EQ( t, writer.recover_latest( rec ).code(), Errc::Invalid );
            const std::vector<uint8_t> g1 = make_snapshot( 1uLL );
            biocore::BionSlotId slot = biocore::BionSlotId::None;
            CHECK_EQ( t, writer.write_next_slot( g1.data(), g1.size(), slot ).code(), Errc::Failed );
        }
    }

    // H1: bion_ab_writer must discover canonical emmc_backup nested backup_*/state.bion snapshots,
    // skip corrupt/incomplete/orphan-.tmp/symlink backup dirs fail-closed, and restore highest valid gen.
    void check_nested_emmc_backup_dirs( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "nested_emmc" );
        const std::vector<uint8_t> g4 = make_snapshot( 4uLL );
        const std::vector<uint8_t> g6 = make_snapshot( 6uLL );
        std::vector<uint8_t> g8_corrupt = make_snapshot( 8uLL );
        g8_corrupt.back() ^= 0x5Au;
        const std::vector<uint8_t> g10 = make_snapshot( 10uLL );
        const std::vector<uint8_t> g11 = make_snapshot( 11uLL );

        // Valid gen 4 and gen 6 nested snapshots.
        std::filesystem::create_directories( d.backup / "backup_20261220_g4" );
        write_raw_file( d.backup / "backup_20261220_g4" / "state.bion", g4 );
        std::filesystem::create_directories( d.backup / "backup_20261221_g6" );
        write_raw_file( d.backup / "backup_20261221_g6" / "state.bion", g6 );

        // Corrupt higher gen 8 must be skipped in favor of valid gen 6.
        std::filesystem::create_directories( d.backup / "backup_20261222_g8" );
        write_raw_file( d.backup / "backup_20261222_g8" / "state.bion", g8_corrupt );

        // Incomplete dir without state.bion and orphan .tmp staging dir must be ignored.
        std::filesystem::create_directories( d.backup / "backup_20261223_g9" );
        std::filesystem::create_directories( d.backup / "backup_20261224_g10.tmp" );
        write_raw_file( d.backup / "backup_20261224_g10.tmp" / "state.bion", g10 );

        // Symlinked backup dir must be rejected fail-closed.
        const std::filesystem::path external_dir = root / "nested_emmc" / "external_g11";
        std::filesystem::create_directories( external_dir );
        write_raw_file( external_dir / "state.bion", g11 );
        std::filesystem::create_directory_symlink( external_dir, d.backup / "backup_20261225_g11" );

        // Corrupt both NVMe A and B slots to force eMMC backup recovery.
        std::vector<uint8_t> bad_slot = make_snapshot( 9uLL );
        bad_slot.back() ^= 0xFFu;
        write_raw_file( d.slot_a(), bad_slot );
        write_raw_file( d.slot_b(), bad_slot );

        biocore::BionAbWriter writer( d.config() );
        biocore::BionRecoveryResult rec{};
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, static_cast<uint8_t>( rec.source ), static_cast<uint8_t>( biocore::RecoverySource::EmmcBackup ) );
        CHECK_EQ( t, rec.generation_id, 6uLL );
        CHECK( t, rec.bytes == g6 );
        CHECK( t, rec.loaded_path.find( "backup_20261221_g6/state.bion" ) != std::string::npos );
        CHECK( t, read_raw_file( d.slot_a() ) == g6 );
    }

    void check_writer_flock_and_sigkill_recovery( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs d( root / "g7_flock" );
        biocore::BionAbWriter w1( d.config() );
        CHECK( t, w1.arm_fresh_state().ok() );
        CHECK( t, std::filesystem::exists( d.state / ".writer.lock" ) );

        biocore::BionAbWriter w2( d.config() );
        CHECK_EQ( t, w2.arm_fresh_state().code(), Errc::Busy );
        biocore::BionRecoveryResult rec {};
        CHECK_EQ( t, w2.recover_latest( rec ).code(), Errc::Busy );

        const Dirs d2( root / "g7_flock_kill9" );
        int pfd[2] = { -1, -1 };
        CHECK_EQ( t, ::pipe2( pfd, O_CLOEXEC ), 0 );
        const pid_t pid = ::fork();
        if ( pid == 0 )
        {
            ::close( pfd[0] );
            biocore::BionAbWriter child_w( d2.config() );
            const char byte = child_w.arm_fresh_state().ok() ? '1' : '0';
            static_cast<void>( ::write( pfd[1], &byte, 1u ) );
            ::close( pfd[1] );
            for ( int i = 0; i < 600; ++i )
            {
                ::usleep( 10000 );
            }
            ::_exit( 0 );
        }
        ::close( pfd[1] );
        char ready = '0';
        const ssize_t n = ::read( pfd[0], &ready, 1u );
        ::close( pfd[0] );
        CHECK_EQ( t, n, static_cast<ssize_t>( 1 ) );
        CHECK_EQ( t, ready, '1' );

        biocore::BionAbWriter parent_busy( d2.config() );
        CHECK_EQ( t, parent_busy.arm_fresh_state().code(), Errc::Busy );

        CHECK_EQ( t, ::kill( pid, SIGKILL ), 0 );
        int wstatus = 0;
        CHECK_EQ( t, ::waitpid( pid, &wstatus, 0 ), pid );

        biocore::BionAbWriter parent_after( d2.config() );
        CHECK( t, parent_after.arm_fresh_state().ok() );
    }

    void check_absent_state_dir_seed_and_ro_backup( TestRun& t, const std::filesystem::path& root )
    {
        const Dirs seed_src( root / "absent_seed_src" );
        const std::vector<uint8_t> seed_bytes = make_snapshot( 17uLL );
        write_raw_file( seed_src.seed, seed_bytes );

        const std::filesystem::path missing_state = root / "does_not_exist_yet" / "state";
        biocore::BionAbConfig cfg {};
        cfg.state_dir = missing_state.string();
        cfg.seed_genome_path = seed_src.seed.string();
        cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        biocore::BionAbWriter writer( cfg );
        biocore::BionRecoveryResult rec {};
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK_EQ( t, rec.source, biocore::RecoverySource::SeedGenome );
        CHECK_EQ( t, rec.generation_id, 17uLL );
        CHECK( t, !std::filesystem::exists( missing_state ) );

        // read_only_slots must not restore slot_A from eMMC backup either.
        const Dirs ro_dirs( root / "ro_backup_only" );
        write_raw_file( ro_dirs.backup / "bion_backup_0000000000000021.bion", make_snapshot( 21uLL ) );
        biocore::BionAbConfig ro_cfg = ro_dirs.config();
        ro_cfg.read_only_slots = true;
        biocore::BionAbWriter ro_writer( ro_cfg );
        biocore::BionRecoveryResult ro_rec {};
        CHECK( t, ro_writer.recover_latest( ro_rec ).ok() );
        CHECK_EQ( t, ro_rec.source, biocore::RecoverySource::EmmcBackup );
        CHECK_EQ( t, ro_rec.active_slot, biocore::BionSlotId::None );
        CHECK( t, !std::filesystem::exists( ro_dirs.state / "slot_A.bion" ) );
    }
}  // namespace

void test_biocore_ab( TestRun& t )
{
    const std::filesystem::path root = std::filesystem::path( "build" ) / "test_bion_ab_tmp";
    std::error_code ec;
    std::filesystem::remove_all( root, ec );
    std::filesystem::create_directories( root, ec );

    check_ab_rotation_pin_and_enospc( t, root );
    check_recovery_ladder_steps( t, root );
    check_disarmed_writer_keeps_slots( t, root );
    check_io_error_is_not_corruption( t, root );
    check_generation_order( t, root );
    check_incompatible_backups( t, root );
    check_backup_survives_failed_restore( t, root );
    check_nofollow_and_space_overflow( t, root );
    check_path_too_long_fails_closed( t, root );
    check_path_len_boundary( t, root );
    check_nested_emmc_backup_dirs( t, root );
    check_writer_flock_and_sigkill_recovery( t, root );
    check_absent_state_dir_seed_and_ro_backup( t, root );

    std::filesystem::remove_all( root, ec );
}
