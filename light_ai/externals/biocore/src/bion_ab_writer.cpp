// SPDX-License-Identifier: MIT
// externals/biocore/src/bion_ab_writer.cpp
// POSIX atomic A/B .bion v15 writer and Recovery Ladder implementation.

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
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
#include "platform/unique_dir.hpp"
#include "platform/unique_fd.hpp"

namespace
{
    constexpr uint32_t kMaxEintrRetries = 64u;
    constexpr uint64_t kMaxBionFileBytes = 64uLL * 1024uLL * 1024uLL;  // 64 MiB upper cap for .bion snapshots

    // Stack path buffers: 1 KiB each keeps the deepest recovery chain (recover_latest -> scan_best_backup_file) near
    // 4 KiB of stack instead of 16-20 KiB with PATH_MAX; longer configured directories are rejected as Invalid.
    constexpr size_t kBionPathBufBytes = 1024u;
    using PathBuf = std::array<char, kBionPathBufBytes>;

    // dir + ['/'] + name + NUL into out without heap allocation. False (out = "") when dir or name is empty, either one
    // holds an embedded NUL, or the joined path with its terminator does not fit in N bytes.
    template <size_t N>
    bool join_path_buf( const std::string_view dir, const std::string_view name, std::array<char, N>& out ) noexcept
    {
        static_assert( N > 0u, "join_path_buf needs room for the terminator" );
        out[0] = '\0';
        if ( dir.empty() || name.empty() || dir.find( '\0' ) != std::string_view::npos ||
             name.find( '\0' ) != std::string_view::npos )
        {
            return false;
        }
        const size_t sep = ( dir.back() == '/' ) ? 0u : 1u;
        // Subtraction-based bounds: dir.size() + sep + name.size() + 1 <= N without any size_t overflow.
        if ( dir.size() >= N )
        {
            return false;
        }
        const size_t room_after_dir = N - dir.size();
        if ( sep >= room_after_dir )
        {
            return false;
        }
        const size_t room_for_name = room_after_dir - sep;
        if ( name.size() >= room_for_name )
        {
            return false;
        }
        std::memcpy( out.data(), dir.data(), dir.size() );
        if ( sep != 0u )
        {
            out[dir.size()] = '/';
        }
        const size_t name_pos = dir.size() + sep;
        std::memcpy( out.data() + name_pos, name.data(), name.size() );
        out[name_pos + name.size()] = '\0';
        return true;
    }

    const char* slot_filename( const biocore::BionSlotId slot ) noexcept
    {
        return ( slot == biocore::BionSlotId::SlotB ) ? "slot_B.bion" : "slot_A.bion";
    }

    const char* slot_tmp_filename( const biocore::BionSlotId slot ) noexcept
    {
        return ( slot == biocore::BionSlotId::SlotB ) ? "slot_B.bion.tmp" : "slot_A.bion.tmp";
    }

    // Joins both live slot paths and proves the longer *.tmp staging names fit as well, so a state_dir that arms or
    // recovers can always stage writes. False (callers fail closed with Errc::Invalid) for an empty, NUL-holding or
    // too-long state_dir.
    bool join_slot_paths( const std::string_view state_dir, PathBuf& path_a, PathBuf& path_b ) noexcept
    {
        PathBuf tmp_probe{};
        return join_path_buf( state_dir, slot_tmp_filename( biocore::BionSlotId::SlotA ), tmp_probe ) &&
               join_path_buf( state_dir, slot_tmp_filename( biocore::BionSlotId::SlotB ), tmp_probe ) &&
               join_path_buf( state_dir, slot_filename( biocore::BionSlotId::SlotA ), path_a ) &&
               join_path_buf( state_dir, slot_filename( biocore::BionSlotId::SlotB ), path_b );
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

    bool file_exists_non_enoent( const char* const path ) noexcept
    {
        struct stat st{};
        return ( ::stat( path, &st ) == 0 ) || ( errno != ENOENT );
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

    Status fsync_dir( const char* const dir_path ) noexcept
    {
        const light_ai::platform::UniqueFd dir_fd( open_retry( dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0 ) );
        if ( !dir_fd.valid() )
        {
            return errno_status( Errc::Failed, "bion_ab_writer open dir for fsync failed", errno );
        }
        if ( fsync_retry( dir_fd.get() ) != 0 )
        {
            return errno_status( Errc::Failed, "bion_ab_writer fsync(dir_fd) failed", errno );
        }
        return {};
    }

    Status read_whole_file( const char* const path, std::vector<uint8_t>& out ) noexcept
    {
        out.clear();
        const light_ai::platform::UniqueFd fd( open_retry( path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0 ) );
        if ( !fd.valid() )
        {
            const Errc ec = ( errno == ENOENT ) ? Errc::Absent : Errc::Failed;
            return errno_status( ec, "bion_ab_writer open for read failed", errno );
        }

        struct stat st{};
        if ( ::fstat( fd.get(), &st ) != 0 )
        {
            return errno_status( Errc::Failed, "bion_ab_writer fstat failed", errno );
        }
        if ( !S_ISREG( st.st_mode ) || st.st_size < 0 )
        {
            return make_status( Errc::Failed, "bion_ab_writer path is not a regular file" );
        }

        const auto file_bytes = static_cast<uint64_t>( st.st_size );
        if ( file_bytes > kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "bion_ab_writer file exceeds maximum .bion size" );
        }
        const auto file_len = static_cast<size_t>( file_bytes );
        if ( !alloc_read_buf( file_len, out ) )
        {
            return make_status( Errc::NoMemory, "bion_ab_writer out of memory reading file" );
        }

        const Status rd = read_exact_fd( fd.get(), out.data(), file_len );
        if ( !rd.ok() )
        {
            out.clear();
            return rd;
        }
        return {};
    }

    void cleanup_dangling_tmp_files( const char* const state_dir ) noexcept
    {
        PathBuf tmp_a{};
        PathBuf tmp_b{};
        const bool unlinked_a = join_path_buf( state_dir, "slot_A.bion.tmp", tmp_a ) && ( ::unlink( tmp_a.data() ) == 0 );
        const bool unlinked_b = join_path_buf( state_dir, "slot_B.bion.tmp", tmp_b ) && ( ::unlink( tmp_b.data() ) == 0 );
        if ( unlinked_a || unlinked_b )
        {
            static_cast<void>( fsync_dir( state_dir ) );
        }
    }

    Status try_load_validated_file( const char* const path,
                                    const uint64_t expected_schema_hash,
                                    std::vector<uint8_t>& out_bytes,
                                    bion::HeaderV15& out_hdr ) noexcept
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
        bool has_horizon = false;
        bion::BionHorizonContract horizon{};
        const Status hst = bion::extract_horizon_contract_v15( out_bytes.data(), out_bytes.size(), has_horizon, horizon );
        if ( !hst.ok() )
        {
            out_bytes.clear();
            return hst;
        }
        if ( has_horizon && horizon.snapshot_reason != bion::kSnapshotNormal )
        {
            out_bytes.clear();
            return make_status( Errc::Invalid, "bion_ab_writer refuses quarantined post-mortem snapshot" );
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

    // Heap copy of a NUL-terminated path for an output member; NoMemory instead of throwing.
    Status copy_path( const char* const path, std::string& out ) noexcept
    {
        try
        {
            out.assign( path );
            return {};
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion_ab_writer out of memory copying path" );
        }
    }

    // Commits a validated A/B slot into out. The path copy is the only fallible step and runs before out is touched.
    Status adopt_loaded_slot( const char* const path,
                              const biocore::BionSlotId slot,
                              const uint64_t generation_id,
                              std::vector<uint8_t>& bytes,
                              biocore::BionRecoveryResult& out ) noexcept
    {
        std::string picked_path;
        const Status cp = copy_path( path, picked_path );
        if ( !cp.ok() )
        {
            return cp;
        }
        out.source = ( slot == biocore::BionSlotId::SlotB ) ? biocore::RecoverySource::SlotB : biocore::RecoverySource::SlotA;
        out.active_slot = slot;
        out.generation_id = generation_id;
        out.loaded_path = std::move( picked_path );
        out.bytes = std::move( bytes );
        return {};
    }

    bool has_bion_suffix( const char* const name ) noexcept
    {
        constexpr std::string_view suffix = ".bion";
        const std::string_view n( name );
        return n.size() > suffix.size() && n.substr( n.size() - suffix.size() ) == suffix;
    }

    // NoMemory is fatal too: a transient OOM while reading a slot must never fall through to the gen-0 seed genome.
    bool is_fatal_slot_error( const Status& st ) noexcept
    {
        return st.code() == Errc::Unsupported || st.code() == Errc::Failed || st.code() == Errc::NoMemory;
    }

    // The error to report when no backup is valid: a schema mismatch outranks an I/O error (the order of readdir is random).
    Status worse_backup_error( const Status& seen, const Status& next ) noexcept
    {
        const bool replace = is_fatal_slot_error( next ) && ( seen.ok() || next.code() == Errc::Unsupported );
        return replace ? next : seen;
    }

    // Best valid backup; Absent only when there is none at all or every file is corrupt. Unsupported / Failed / NoMemory
    // when no file is valid but one has another schema or cannot be read: the seed genome must not replace it silently.
    // The outputs are written only on success.
    Status scan_best_backup_file( const std::string& backup_dir,
                                  const uint64_t expected_schema_hash,
                                  std::string& best_path,
                                  uint64_t& best_gen,
                                  std::vector<uint8_t>& best_bytes ) noexcept
    {
        if ( backup_dir.empty() )
        {
            return make_status( Errc::Absent, "no emmc_backup_dir configured" );
        }

        const light_ai::platform::UniqueDir dir( ::opendir( backup_dir.c_str() ) );
        if ( !dir.valid() )
        {
            const Errc ec = ( errno == ENOENT ) ? Errc::Absent : Errc::Failed;
            return errno_status( ec, "cannot open emmc_backup_dir", errno );
        }

        bool found = false;
        uint64_t found_gen = 0uLL;
        PathBuf found_path{};
        std::vector<uint8_t> found_bytes;
        Status fatal_seen{};
        errno = 0;  // readdir returns nullptr both at the end and on an error
        const dirent* ent = ::readdir( dir.get() );
        while ( ent != nullptr )
        {
            if ( has_bion_suffix( ent->d_name ) )
            {
                PathBuf candidate{};
                std::vector<uint8_t> buf;
                bion::HeaderV15 hdr{};
                const Status st = join_path_buf( backup_dir, ent->d_name, candidate )
                                      ? try_load_validated_file( candidate.data(), expected_schema_hash, buf, hdr )
                                      : make_status( Errc::Failed, "emmc_backup_dir entry path too long" );
                if ( st.ok() && ( !found || hdr.generation_id > found_gen ) )
                {
                    found = true;
                    found_gen = hdr.generation_id;
                    found_path = candidate;
                    found_bytes = std::move( buf );
                }
                fatal_seen = worse_backup_error( fatal_seen, st );
            }
            errno = 0;
            ent = ::readdir( dir.get() );
        }
        if ( errno != 0 )
        {
            fatal_seen = worse_backup_error( fatal_seen, errno_status( Errc::Failed, "cannot list emmc_backup_dir", errno ) );
        }
        if ( !found )
        {
            return fatal_seen.ok() ? make_status( Errc::Absent, "no valid .bion v15 backup found" ) : fatal_seen;
        }
        std::string path_copy;
        const Status cp = copy_path( found_path.data(), path_copy );
        if ( !cp.ok() )
        {
            return cp;
        }
        best_path = std::move( path_copy );
        best_gen = found_gen;
        best_bytes = std::move( found_bytes );
        return {};
    }

    Status write_file_atomic( const std::string& state_dir,
                              const char* const tmp_path,
                              const char* const dst_path,
                              const uint8_t* const file_bytes,
                              const uint64_t file_len,
                              bool& out_dir_sync_failed ) noexcept
    {
        out_dir_sync_failed = false;
        light_ai::platform::UniqueFd fd(
            open_retry( tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0640 ) );
        if ( !fd.valid() )
        {
            return errno_status( Errc::Failed, "bion_ab_writer open tmp failed", errno );
        }
        const Status wr = write_all_fd( fd.get(), file_bytes, file_len );
        if ( !wr.ok() )
        {
            fd.reset();
            static_cast<void>( ::unlink( tmp_path ) );
            return wr;
        }
        if ( fdatasync_retry( fd.get() ) != 0 )
        {
            const int err = errno;
            fd.reset();
            static_cast<void>( ::unlink( tmp_path ) );
            return errno_status( Errc::Failed, "bion_ab_writer fdatasync failed", err );
        }
        // Explicit close: its error is part of the durability contract.
        const int crc = fd.close_checked();
        if ( ( crc != 0 ) && ( errno != EINTR ) )
        {
            const int err = errno;
            static_cast<void>( ::unlink( tmp_path ) );
            return errno_status( Errc::Failed, "bion_ab_writer close tmp failed", err );
        }
        if ( ::rename( tmp_path, dst_path ) != 0 )
        {
            const int err = errno;
            static_cast<void>( ::unlink( tmp_path ) );
            return errno_status( Errc::Failed, "bion_ab_writer rename failed", err );
        }
        const Status dir_st = fsync_dir( state_dir.c_str() );
        if ( !dir_st.ok() )
        {
            out_dir_sync_failed = true;
            return dir_st;
        }
        return {};
    }

    constexpr uint32_t kMaxPostmortemSeq = 64u;

    bool format_postmortem_paths( const std::string& state_dir,
                                  const uint64_t step_idx,
                                  const uint32_t seq,
                                  PathBuf& out_final,
                                  PathBuf& out_tmp ) noexcept
    {
        std::array<char, 64> name_buf {};
        std::array<char, 64> tmp_buf {};
        constexpr std::string_view kPrefix = "postmortem_";
        constexpr std::string_view kBionExt = ".bion";
        constexpr std::string_view kTmpExt = ".tmp";
        std::copy_n( kPrefix.data(), kPrefix.size(), name_buf.data() );
        const auto res = std::to_chars( name_buf.data() + kPrefix.size(), name_buf.data() + name_buf.size() - 16u, step_idx );
        if ( res.ec != std::errc {} )
        {
            return false;
        }
        char* cur = res.ptr;
        if ( seq > 0u )
        {
            *cur = '_';
            ++cur;
            const auto sres = std::to_chars( cur, name_buf.data() + name_buf.size() - 10u, seq );
            if ( sres.ec != std::errc {} )
            {
                return false;
            }
            cur = sres.ptr;
        }
        std::copy_n( kBionExt.data(), kBionExt.size(), cur );
        const std::size_t final_len = static_cast<std::size_t>( cur - name_buf.data() ) + kBionExt.size();
        std::copy_n( name_buf.data(), final_len, tmp_buf.data() );
        std::copy_n( kTmpExt.data(), kTmpExt.size(), tmp_buf.data() + final_len );
        return join_path_buf( state_dir, std::string_view( name_buf.data(), final_len ), out_final ) &&
               join_path_buf( state_dir, std::string_view( tmp_buf.data(), final_len + 4u ), out_tmp );
    }

    Status write_file_exclusive( const std::string& state_dir,
                                 const char* const tmp_path,
                                 const char* const dst_path,
                                 const uint8_t* const file_bytes,
                                 const uint64_t file_len,
                                 bool& out_exists ) noexcept
    {
        out_exists = false;
        // Unlink any stale tmp entry before creating a fresh inode so a surviving hard-link to a
        // published post-mortem can never be truncated on retry.
        static_cast<void>( ::unlink( tmp_path ) );
        light_ai::platform::UniqueFd fd(
            open_retry( tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600 ) );
        if ( !fd.valid() )
        {
            return errno_status( Errc::Failed, "bion_ab_writer open postmortem tmp failed", errno );
        }
        const Status wr = write_all_fd( fd.get(), file_bytes, file_len );
        if ( !wr.ok() )
        {
            fd.reset();
            static_cast<void>( ::unlink( tmp_path ) );
            return wr;
        }
        if ( fdatasync_retry( fd.get() ) != 0 )
        {
            const int err = errno;
            fd.reset();
            static_cast<void>( ::unlink( tmp_path ) );
            return errno_status( Errc::Failed, "bion_ab_writer fdatasync postmortem failed", err );
        }
        const int crc = fd.close_checked();
        if ( ( crc != 0 ) && ( errno != EINTR ) )
        {
            const int err = errno;
            static_cast<void>( ::unlink( tmp_path ) );
            return errno_status( Errc::Failed, "bion_ab_writer close postmortem tmp failed", err );
        }
        if ( ::link( tmp_path, dst_path ) != 0 )
        {
            const int err = errno;
            static_cast<void>( ::unlink( tmp_path ) );
            if ( err == EEXIST )
            {
                out_exists = true;
                return make_status( Errc::Busy, "postmortem target already exists" );
            }
            return errno_status( Errc::Failed, "bion_ab_writer link postmortem failed", err );
        }
        static_cast<void>( ::unlink( tmp_path ) );
        return fsync_dir( state_dir.c_str() );
    }
}  // namespace

namespace biocore
{
    void bion_ab_writer_one_flavour_per_binary() noexcept {}

    BionAbWriter::BionAbWriter( BionAbConfig config ) noexcept
      : config_( std::move( config ) )
    {
    }

    Status BionAbWriter::arm_fresh_state() noexcept
    {
        PathBuf path_a{};
        PathBuf path_b{};
        if ( !join_slot_paths( config_.state_dir, path_a, path_b ) )
        {
            ready_for_writes_ = false;
            return make_status( Errc::Invalid, "bion_ab_writer state_dir empty, holds NUL or too long for slot paths" );
        }
        if ( file_exists_non_enoent( path_a.data() ) || file_exists_non_enoent( path_b.data() ) )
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
                                            const uint64_t file_len ) noexcept
    {
        PathBuf tmp_path{};
        PathBuf dst_path{};
        if ( !join_path_buf( config_.state_dir, slot_tmp_filename( slot ), tmp_path ) ||
             !join_path_buf( config_.state_dir, slot_filename( slot ), dst_path ) )
        {
            return make_status( Errc::Invalid, "bion_ab_writer state_dir empty or too long for slot paths" );
        }

        bool dir_sync_failed = false;
        const Status st =
            write_file_atomic( config_.state_dir, tmp_path.data(), dst_path.data(), file_bytes, file_len, dir_sync_failed );
        if ( dir_sync_failed )
        {
            ready_for_writes_ = false;
        }
        return st;
    }

    Status BionAbWriter::write_next_slot( const uint8_t* const file_bytes,
                                          const uint64_t file_len,
                                          BionSlotId& out_written_slot ) noexcept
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
        bion::BionHorizonContract contract {};
        bool has_horizon = false;
        const Status hst = bion::extract_horizon_contract_v15( file_bytes, file_len, has_horizon, contract );
        if ( !hst.ok() )
        {
            return hst;
        }
        if ( has_horizon && ( contract.snapshot_reason != bion::kSnapshotNormal ) )
        {
            return make_status( Errc::Invalid, "bion_ab_writer refuses quarantined snapshot for canonical A/B slot" );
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

        // Validate state_dir before any unlink: a NUL-truncated or oversized path must never reach the tmp cleanup.
        PathBuf path_a{};
        PathBuf path_b{};
        if ( !join_slot_paths( config_.state_dir, path_a, path_b ) )
        {
            return make_status( Errc::Invalid, "bion_ab_writer state_dir empty, holds NUL or too long for slot paths" );
        }
        cleanup_dangling_tmp_files( config_.state_dir.c_str() );
        std::vector<uint8_t> bytes_a;
        std::vector<uint8_t> bytes_b;
        bion::HeaderV15 hdr_a{};
        bion::HeaderV15 hdr_b{};

        const Status st_a = try_load_validated_file( path_a.data(), config_.expected_schema_hash, bytes_a, hdr_a );
        const Status st_b = try_load_validated_file( path_b.data(), config_.expected_schema_hash, bytes_b, hdr_b );

        // Fail-fast on I/O errors (EIO/EACCES) or schema/format mismatch without overwriting any existing slot.
        if ( is_fatal_slot_error( st_a ) || is_fatal_slot_error( st_b ) )
        {
            return is_fatal_slot_error( st_a ) ? st_a : st_b;
        }

        if ( st_a.ok() || st_b.ok() )
        {
            const bool pick_b = st_b.ok() && ( !st_a.ok() || hdr_b.generation_id > hdr_a.generation_id );
            const Status adopted = pick_b ? adopt_loaded_slot( path_b.data(), BionSlotId::SlotB, hdr_b.generation_id, bytes_b, out )
                                          : adopt_loaded_slot( path_a.data(), BionSlotId::SlotA, hdr_a.generation_id, bytes_a, out );
            if ( !adopted.ok() )
            {
                return adopted;
            }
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
        out.loaded_path = std::move( bk_path );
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
            try_load_validated_file( config_.seed_genome_path.c_str(), config_.expected_schema_hash, seed_bytes, seed_hdr );
        if ( !seed_st.ok() )
        {
            return seed_st;
        }
        std::string seed_path;
        const Status cp = copy_path( config_.seed_genome_path.c_str(), seed_path );
        if ( !cp.ok() )
        {
            return cp;
        }
        out.source = RecoverySource::SeedGenome;
        out.active_slot = BionSlotId::None;
        out.generation_id = seed_hdr.generation_id;
        out.loaded_path = std::move( seed_path );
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
                                                    BionSlotId& out_slot ) noexcept
    {
        return write_next_slot( mapped_bytes, byte_len, out_slot );
    }
#endif

    inline namespace BIOCORE_FLAVOUR_NS
    {
    Status write_quarantined_postmortem( const std::string& state_dir,
                                         const uint64_t step_idx,
                                         const uint8_t* const file_bytes,
                                         const uint64_t file_len,
                                         std::string& out_path ) noexcept
    {
        if ( file_bytes == nullptr || file_len < bion::kHeaderBytes || file_len > kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "quarantined postmortem buffer invalid or exceeds cap" );
        }
        const Status vf = bion::validate_file_v15( file_bytes, file_len );
        if ( !vf.ok() )
        {
            return vf;
        }
        bion::BionHorizonContract contract {};
        bool has_horizon = false;
        const Status hst = bion::extract_horizon_contract_v15( file_bytes, file_len, has_horizon, contract );
        if ( !hst.ok() || !has_horizon || contract.snapshot_reason == bion::kSnapshotNormal )
        {
            return make_status( Errc::Invalid, "quarantined postmortem requires non-Normal horizon contract" );
        }
        PathBuf final_path {};
        PathBuf tmp_path {};
        Status st = make_status( Errc::Busy, "quarantined postmortem sequence limit reached for step" );
        for ( uint32_t seq = 0u; seq < kMaxPostmortemSeq; ++seq )
        {
            if ( !format_postmortem_paths( state_dir, step_idx, seq, final_path, tmp_path ) )
            {
                return make_status( Errc::Invalid, "quarantined postmortem path formatting failed" );
            }
            bool already_exists = false;
            st = write_file_exclusive( state_dir, tmp_path.data(), final_path.data(), file_bytes, file_len, already_exists );
            if ( !already_exists )
            {
                break;
            }
        }
        if ( !st.ok() )
        {
            return st;
        }
        return copy_path( final_path.data(), out_path );
    }
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
