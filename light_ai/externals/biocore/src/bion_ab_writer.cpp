// SPDX-License-Identifier: MIT
// externals/biocore/src/bion_ab_writer.cpp
// POSIX atomic A/B .bion v15 writer and Recovery Ladder implementation.

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/bion_ab_writer.hpp"

namespace
{
    constexpr uint32_t kMaxEintrRetries = 64u;
    constexpr uint64_t kMaxBionFileBytes = 64uLL * 1024uLL * 1024uLL;  // 64 MiB upper cap for .bion snapshots

    std::string join_path( const std::string& dir, const char* const name )
    {
        if ( dir.empty() )
        {
            return name;
        }
        if ( dir.back() == '/' )
        {
            return dir + name;
        }
        return dir + "/" + name;
    }

    const char* slot_filename( const biocore::BionSlotId slot ) noexcept
    {
        return ( slot == biocore::BionSlotId::SlotB ) ? "slot_B.bion" : "slot_A.bion";
    }

    const char* slot_tmp_filename( const biocore::BionSlotId slot ) noexcept
    {
        return ( slot == biocore::BionSlotId::SlotB ) ? "slot_B.bion.tmp" : "slot_A.bion.tmp";
    }

    int open_retry( const char* const path, const int flags, const mode_t mode ) noexcept
    {
        for ( uint32_t i = 0u; i < kMaxEintrRetries; ++i )
        {
            const int fd = ::open( path, flags, mode );
            if ( fd >= 0 || errno != EINTR )
            {
                return fd;
            }
        }
        errno = EINTR;
        return -1;
    }

    int fsync_retry( const int fd ) noexcept
    {
        for ( uint32_t i = 0u; i < kMaxEintrRetries; ++i )
        {
            const int rc = ::fsync( fd );
            if ( rc == 0 || errno != EINTR )
            {
                return rc;
            }
        }
        errno = EINTR;
        return -1;
    }

    int fdatasync_retry( const int fd ) noexcept
    {
        for ( uint32_t i = 0u; i < kMaxEintrRetries; ++i )
        {
            const int rc = ::fdatasync( fd );
            if ( rc == 0 || errno != EINTR )
            {
                return rc;
            }
        }
        errno = EINTR;
        return -1;
    }

    bool alloc_read_buf( const size_t file_len, std::vector<uint8_t>& out ) noexcept
    {
        try
        {
            out.resize( file_len );
            return true;
        }
        catch ( const std::bad_alloc& )
        {
            out.clear();
            return false;
        }
    }

    bool file_exists_non_enoent( const std::string& path ) noexcept
    {
        struct stat st{};
        return ( ::stat( path.c_str(), &st ) == 0 ) || ( errno != ENOENT );
    }

    Status write_all_fd( const int fd, const uint8_t* const data, const uint64_t len ) noexcept
    {
        uint64_t written = 0uLL;
        uint32_t eintr_retries = 0u;
        while ( written < len && eintr_retries < kMaxEintrRetries )
        {
            const ssize_t n = ::write( fd, data + written, static_cast<size_t>( len - written ) );
            if ( n < 0 )
            {
                if ( errno == EINTR )
                {
                    ++eintr_retries;
                    continue;
                }
                return errno_status( Errc::Failed, "bion_ab_writer write failed", errno );
            }
            if ( n == 0 )
            {
                return errno_status( Errc::Failed, "bion_ab_writer write returned 0 bytes", EIO );
            }
            written += static_cast<uint64_t>( n );
        }
        if ( written < len )
        {
            return errno_status( Errc::Failed, "bion_ab_writer write exceeded EINTR retries", EINTR );
        }
        return {};
    }

    Status read_exact_fd( const int fd, uint8_t* const dst, const size_t file_len ) noexcept
    {
        size_t pos = 0u;
        uint32_t eintr_retries = 0u;
        while ( pos < file_len && eintr_retries < kMaxEintrRetries )
        {
            const ssize_t n = ::read( fd, dst + pos, file_len - pos );
            if ( n < 0 )
            {
                if ( errno == EINTR )
                {
                    ++eintr_retries;
                    continue;
                }
                return errno_status( Errc::Failed, "bion_ab_writer read failed", errno );
            }
            if ( n == 0 )
            {
                break;
            }
            pos += static_cast<size_t>( n );
        }
        if ( pos != file_len )
        {
            const int err = ( eintr_retries >= kMaxEintrRetries ) ? EINTR : EIO;
            return errno_status( Errc::Failed, "bion_ab_writer short read or EINTR limit exceeded", err );
        }
        return {};
    }

    Status fsync_dir( const std::string& dir_path ) noexcept
    {
        const int dir_fd = open_retry( dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0 );
        if ( dir_fd < 0 )
        {
            return errno_status( Errc::Failed, "bion_ab_writer open dir for fsync failed", errno );
        }
        const int rc = fsync_retry( dir_fd );
        const int saved_err = errno;
        ::close( dir_fd );
        if ( rc != 0 )
        {
            return errno_status( Errc::Failed, "bion_ab_writer fsync(dir_fd) failed", saved_err );
        }
        return {};
    }

    Status read_whole_file( const std::string& path, std::vector<uint8_t>& out )
    {
        out.clear();
        const int fd = open_retry( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0 );
        if ( fd < 0 )
        {
            const Errc ec = ( errno == ENOENT ) ? Errc::Absent : Errc::Failed;
            return errno_status( ec, "bion_ab_writer open for read failed", errno );
        }

        struct stat st{};
        if ( ::fstat( fd, &st ) != 0 )
        {
            const int err = errno;
            ::close( fd );
            return errno_status( Errc::Failed, "bion_ab_writer fstat failed", err );
        }
        if ( !S_ISREG( st.st_mode ) || st.st_size < 0 )
        {
            ::close( fd );
            return make_status( Errc::Failed, "bion_ab_writer path is not a regular file" );
        }

        const auto file_bytes = static_cast<uint64_t>( st.st_size );
        if ( file_bytes > kMaxBionFileBytes )
        {
            ::close( fd );
            return make_status( Errc::Invalid, "bion_ab_writer file exceeds maximum .bion size" );
        }
        const auto file_len = static_cast<size_t>( file_bytes );
        if ( !alloc_read_buf( file_len, out ) )
        {
            ::close( fd );
            return make_status( Errc::NoMemory, "bion_ab_writer out of memory reading file" );
        }

        const Status rd = read_exact_fd( fd, out.data(), file_len );
        ::close( fd );
        if ( !rd.ok() )
        {
            out.clear();
            return rd;
        }
        return {};
    }

    void cleanup_dangling_tmp_files( const std::string& state_dir )
    {
        const std::string tmp_a = join_path( state_dir, "slot_A.bion.tmp" );
        const std::string tmp_b = join_path( state_dir, "slot_B.bion.tmp" );
        const bool unlinked_a = ( ::unlink( tmp_a.c_str() ) == 0 );
        const bool unlinked_b = ( ::unlink( tmp_b.c_str() ) == 0 );
        if ( unlinked_a || unlinked_b )
        {
            static_cast<void>( fsync_dir( state_dir ) );
        }
    }

    Status try_load_validated_file( const std::string& path,
                                    const uint64_t expected_schema_hash,
                                    std::vector<uint8_t>& out_bytes,
                                    bion::HeaderV15& out_hdr )
    {
        const Status rd = read_whole_file( path, out_bytes );
        if ( !rd.ok() )
        {
            return rd;
        }
        const Status vf = bion::validate_file_v15( out_bytes.data(), out_bytes.size() );
        if ( !vf.ok() )
        {
            out_bytes.clear();
            return vf;
        }
        std::memcpy( &out_hdr, out_bytes.data(), sizeof( out_hdr ) );
        if ( expected_schema_hash != 0uLL )
        {
            const Status sc = bion::validate_schema_compatibility( out_hdr, expected_schema_hash );
            if ( !sc.ok() )
            {
                out_bytes.clear();
                return sc;
            }
        }
        return {};
    }

    bool has_bion_suffix( const char* const name ) noexcept
    {
        constexpr std::string_view suffix = ".bion";
        const std::string_view n( name );
        return n.size() > suffix.size() && n.substr( n.size() - suffix.size() ) == suffix;
    }

    bool is_fatal_slot_error( const Status& st ) noexcept
    {
        return st.code() == Errc::Unsupported || st.code() == Errc::Failed;
    }

    // The error to report when no backup is valid: a schema mismatch outranks an I/O error (the order of readdir is random).
    Status worse_backup_error( const Status& seen, const Status& next ) noexcept
    {
        const bool replace = is_fatal_slot_error( next ) && ( seen.ok() || next.code() == Errc::Unsupported );
        return replace ? next : seen;
    }

    // Best valid backup; Absent only when there is none at all or every file is corrupt. Unsupported / Failed when no
    // file is valid but one has another schema or cannot be read: the seed genome must not replace it silently.
    Status scan_best_backup_file( const std::string& backup_dir,
                                  const uint64_t expected_schema_hash,
                                  std::string& best_path,
                                  uint64_t& best_gen,
                                  std::vector<uint8_t>& best_bytes )
    {
        best_path.clear();
        best_bytes.clear();
        best_gen = 0uLL;
        if ( backup_dir.empty() )
        {
            return make_status( Errc::Absent, "no emmc_backup_dir configured" );
        }

        DIR* const dir = ::opendir( backup_dir.c_str() );
        if ( dir == nullptr )
        {
            const Errc ec = ( errno == ENOENT ) ? Errc::Absent : Errc::Failed;
            return errno_status( ec, "cannot open emmc_backup_dir", errno );
        }

        bool found = false;
        Status fatal_seen{};
        errno = 0;  // readdir returns nullptr both at the end and on an error
        const dirent* ent = ::readdir( dir );
        while ( ent != nullptr )
        {
            if ( has_bion_suffix( ent->d_name ) )
            {
                const std::string candidate = join_path( backup_dir, ent->d_name );
                std::vector<uint8_t> buf;
                bion::HeaderV15 hdr{};
                const Status st = try_load_validated_file( candidate, expected_schema_hash, buf, hdr );
                if ( st.ok() && ( !found || hdr.generation_id > best_gen ) )
                {
                    found = true;
                    best_gen = hdr.generation_id;
                    best_path = candidate;
                    best_bytes = std::move( buf );
                }
                fatal_seen = worse_backup_error( fatal_seen, st );
            }
            errno = 0;
            ent = ::readdir( dir );
        }
        if ( errno != 0 )
        {
            fatal_seen = worse_backup_error( fatal_seen, errno_status( Errc::Failed, "cannot list emmc_backup_dir", errno ) );
        }
        ::closedir( dir );
        if ( found )
        {
            return {};
        }
        return fatal_seen.ok() ? make_status( Errc::Absent, "no valid .bion v15 backup found" ) : fatal_seen;
    }
}  // namespace

namespace biocore
{
    void bion_ab_writer_one_flavour_per_binary() noexcept {}

    BionAbWriter::BionAbWriter( BionAbConfig config ) noexcept
      : config_( std::move( config ) )
    {
    }

    Status BionAbWriter::arm_fresh_state()
    {
        const std::string path_a = join_path( config_.state_dir, "slot_A.bion" );
        const std::string path_b = join_path( config_.state_dir, "slot_B.bion" );
        if ( file_exists_non_enoent( path_a ) || file_exists_non_enoent( path_b ) )
        {
            ready_for_writes_ = false;
            return make_status( Errc::Busy, "bion_ab_writer existing slots require recover_latest before writes" );
        }
        active_slot_ = BionSlotId::None;
        active_generation_id_ = 0uLL;
        has_generation_ = false;
        ready_for_writes_ = true;
        return {};
    }

    BionSlotId BionAbWriter::choose_target_slot() const noexcept
    {
        const BionSlotId candidate = ( active_slot_ == BionSlotId::SlotA ) ? BionSlotId::SlotB : BionSlotId::SlotA;
        if ( candidate != pinned_backup_slot_ )
        {
            return candidate;
        }
        return BionSlotId::None;
    }

    Status BionAbWriter::check_free_space( const uint64_t file_len ) const noexcept
    {
        struct statvfs vfs{};
        if ( ::statvfs( config_.state_dir.c_str(), &vfs ) != 0 )
        {
            return errno_status( Errc::Failed, "bion_ab_writer statvfs failed", errno );
        }
        const uint64_t block_size =
            ( vfs.f_frsize != 0u ) ? static_cast<uint64_t>( vfs.f_frsize ) : static_cast<uint64_t>( vfs.f_bsize );
        const uint64_t avail_blocks = static_cast<uint64_t>( vfs.f_bavail );
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        const bool avail_overflow = ( block_size != 0uLL ) && ( avail_blocks > ( max_u64 / block_size ) );
        const uint64_t avail_bytes = avail_overflow ? max_u64 : ( avail_blocks * block_size );
        if ( file_len > ( max_u64 / 2uLL ) )
        {
            return errno_status( Errc::NoMemory, "bion_ab_writer file_len overflows space check", ENOSPC );
        }
        const uint64_t two_files = 2uLL * file_len;
        if ( config_.min_free_margin_bytes > ( max_u64 - two_files ) )
        {
            return errno_status( Errc::NoMemory, "bion_ab_writer required space overflows uint64", ENOSPC );
        }
        const uint64_t required = two_files + config_.min_free_margin_bytes;
        if ( avail_bytes < required )
        {
            return errno_status( Errc::NoMemory, "bion_ab_writer insufficient free space for atomic A/B", ENOSPC );
        }
        return {};
    }

    Status BionAbWriter::write_slot_atomic( const BionSlotId slot,
                                            const uint8_t* const file_bytes,
                                            const uint64_t file_len )
    {
        const std::string tmp_path = join_path( config_.state_dir, slot_tmp_filename( slot ) );
        const std::string dst_path = join_path( config_.state_dir, slot_filename( slot ) );

        const int fd = open_retry( tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0640 );
        if ( fd < 0 )
        {
            return errno_status( Errc::Failed, "bion_ab_writer open tmp failed", errno );
        }

        const Status wr = write_all_fd( fd, file_bytes, file_len );
        if ( !wr.ok() )
        {
            ::close( fd );
            ::unlink( tmp_path.c_str() );
            return wr;
        }

        if ( fdatasync_retry( fd ) != 0 )
        {
            const int err = errno;
            ::close( fd );
            ::unlink( tmp_path.c_str() );
            return errno_status( Errc::Failed, "bion_ab_writer fdatasync failed", err );
        }
        const int crc = ::close( fd );
        if ( crc != 0 && errno != EINTR )
        {
            const int err = errno;
            ::unlink( tmp_path.c_str() );
            return errno_status( Errc::Failed, "bion_ab_writer close tmp failed", err );
        }

        if ( ::rename( tmp_path.c_str(), dst_path.c_str() ) != 0 )
        {
            const int err = errno;
            ::unlink( tmp_path.c_str() );
            return errno_status( Errc::Failed, "bion_ab_writer rename failed", err );
        }

        const Status dir_st = fsync_dir( config_.state_dir );
        if ( !dir_st.ok() )
        {
            ready_for_writes_ = false;
            return dir_st;
        }
        return {};
    }

    Status BionAbWriter::write_next_slot( const uint8_t* const file_bytes,
                                          const uint64_t file_len,
                                          BionSlotId& out_written_slot )
    {
        out_written_slot = BionSlotId::None;
        if ( !ready_for_writes_ )
        {
            return make_status( Errc::Failed, "bion_ab_writer disarmed; run recover_latest or arm_fresh_state first" );
        }
        const Status vf = bion::validate_file_v15( file_bytes, file_len );
        if ( !vf.ok() )
        {
            return vf;
        }

        bion::HeaderV15 hdr{};
        std::memcpy( &hdr, file_bytes, sizeof( hdr ) );
        if ( config_.expected_schema_hash != 0uLL )
        {
            const Status sc = bion::validate_schema_compatibility( hdr, config_.expected_schema_hash );
            if ( !sc.ok() )
            {
                return sc;
            }
        }
        if ( has_generation_ && hdr.generation_id <= active_generation_id_ )
        {
            return make_status( Errc::Invalid, "bion_ab_writer generation_id must strictly increase" );
        }

        const BionSlotId target = choose_target_slot();
        if ( target == BionSlotId::None )
        {
            return make_status( Errc::Busy, "bion_ab_writer target slot pinned by active eMMC backup" );
        }

        const Status space = check_free_space( file_len );
        if ( !space.ok() )
        {
            return space;
        }

        const Status wr = write_slot_atomic( target, file_bytes, file_len );
        if ( !wr.ok() )
        {
            return wr;
        }

        active_slot_ = target;
        active_generation_id_ = hdr.generation_id;
        has_generation_ = true;
        out_written_slot = target;
        return {};
    }

    Status BionAbWriter::recover_latest( BionRecoveryResult& out )
    {
        out = BionRecoveryResult{};
        ready_for_writes_ = false;
        cleanup_dangling_tmp_files( config_.state_dir );

        const std::string path_a = join_path( config_.state_dir, "slot_A.bion" );
        const std::string path_b = join_path( config_.state_dir, "slot_B.bion" );
        std::vector<uint8_t> bytes_a;
        std::vector<uint8_t> bytes_b;
        bion::HeaderV15 hdr_a{};
        bion::HeaderV15 hdr_b{};

        const Status st_a = try_load_validated_file( path_a, config_.expected_schema_hash, bytes_a, hdr_a );
        const Status st_b = try_load_validated_file( path_b, config_.expected_schema_hash, bytes_b, hdr_b );

        // Fail-fast on I/O errors (EIO/EACCES) or schema/format mismatch without overwriting any existing slot.
        if ( is_fatal_slot_error( st_a ) || is_fatal_slot_error( st_b ) )
        {
            return is_fatal_slot_error( st_a ) ? st_a : st_b;
        }

        if ( st_a.ok() || st_b.ok() )
        {
            const bool pick_b = st_b.ok() && ( !st_a.ok() || hdr_b.generation_id > hdr_a.generation_id );
            out.source = pick_b ? RecoverySource::SlotB : RecoverySource::SlotA;
            out.active_slot = pick_b ? BionSlotId::SlotB : BionSlotId::SlotA;
            out.generation_id = pick_b ? hdr_b.generation_id : hdr_a.generation_id;
            out.loaded_path = pick_b ? path_b : path_a;
            out.bytes = std::move( pick_b ? bytes_b : bytes_a );
            active_slot_ = out.active_slot;
            active_generation_id_ = out.generation_id;
            has_generation_ = true;
            ready_for_writes_ = true;
            return {};
        }

        const Status bk_st = recover_from_emmc_backup( out );
        if ( bk_st.ok() || is_fatal_slot_error( bk_st ) )
        {
            return bk_st;
        }

        return recover_from_seed_genome( out );
    }

    Status BionAbWriter::recover_from_emmc_backup( BionRecoveryResult& out )
    {
        std::string bk_path;
        uint64_t bk_gen = 0uLL;
        std::vector<uint8_t> bk_bytes;
        const Status bk_st = scan_best_backup_file( config_.emmc_backup_dir, config_.expected_schema_hash, bk_path, bk_gen, bk_bytes );
        if ( !bk_st.ok() )
        {
            return bk_st;
        }

        // Restore slot_A.bion atomically when NVMe space permits; still return valid backup bytes if restore fails.
        // Arm before write_slot_atomic so a post-rename fsync_dir() failure keeps ready_for_writes_ == false, while
        // a non-NoMemory statvfs I/O failure also leaves ready_for_writes_ == false.
        BionSlotId restored_slot = BionSlotId::None;
        const Status space_st = check_free_space( bk_bytes.size() );
        if ( space_st.ok() || space_st.code() == Errc::NoMemory )
        {
            ready_for_writes_ = true;
        }
        if ( space_st.ok() )
        {
            const Status restored = write_slot_atomic( BionSlotId::SlotA, bk_bytes.data(), bk_bytes.size() );
            if ( restored.ok() )
            {
                restored_slot = BionSlotId::SlotA;
            }
        }
        out.source = RecoverySource::EmmcBackup;
        out.active_slot = restored_slot;
        out.generation_id = bk_gen;
        out.loaded_path = bk_path;
        out.bytes = std::move( bk_bytes );
        active_slot_ = restored_slot;
        active_generation_id_ = bk_gen;
        has_generation_ = true;
        return {};
    }

    Status BionAbWriter::recover_from_seed_genome( BionRecoveryResult& out )
    {
        if ( config_.seed_genome_path.empty() )
        {
            return make_status( Errc::Absent, "bion_ab_writer no valid slot, backup, or seed genome available" );
        }
        std::vector<uint8_t> seed_bytes;
        bion::HeaderV15 seed_hdr{};
        const Status seed_st =
            try_load_validated_file( config_.seed_genome_path, config_.expected_schema_hash, seed_bytes, seed_hdr );
        if ( !seed_st.ok() )
        {
            return seed_st;
        }
        out.source = RecoverySource::SeedGenome;
        out.active_slot = BionSlotId::None;
        out.generation_id = seed_hdr.generation_id;
        out.loaded_path = config_.seed_genome_path;
        out.bytes = std::move( seed_bytes );
        active_slot_ = BionSlotId::None;
        active_generation_id_ = seed_hdr.generation_id;
        has_generation_ = true;
        ready_for_writes_ = true;
        return {};
    }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
    Status BionAbWriter::stage_gpu_shadow_snapshot( const uint8_t* const mapped_bytes,
                                                    const uint64_t byte_len,
                                                    BionSlotId& out_slot )
    {
        return write_next_slot( mapped_bytes, byte_len, out_slot );
    }
#endif
}  // namespace biocore
