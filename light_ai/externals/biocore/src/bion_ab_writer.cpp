// SPDX-License-Identifier: MIT
// externals/biocore/src/bion_ab_writer.cpp
// POSIX atomic A/B .bion v15/v16 writer and Recovery Ladder implementation.

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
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

    using biocore::detail::BackupScanState;
    using biocore::detail::PathBuf;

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
        if ( file_bytes > bion::kMaxBionFileBytes )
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

    Status copy_bytes_buf( const std::vector<uint8_t>& src, std::vector<uint8_t>& dst ) noexcept
    {
        try
        {
            dst.assign( src.begin(), src.end() );
            return {};
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "bion_ab_writer out of memory copying snapshot buffer" );
        }
    }

    Status validate_header_metadata( const uint8_t* const data,
                                     const bion::BionFormatTag tag,
                                     const uint64_t expected_schema_hash,
                                     uint64_t& out_gen ) noexcept
    {
        if ( tag == bion::BionFormatTag::V16 )
        {
            bion::HeaderV16 hdr{};
            std::memcpy( &hdr, data, sizeof( hdr ) );
            if ( expected_schema_hash != 0uLL )
            {
                const Status sc = bion::validate_schema_compatibility_v16( hdr, expected_schema_hash );
                if ( !sc.ok() )
                {
                    return sc;
                }
            }
            out_gen = hdr.generation_id;
            return {};
        }
        bion::HeaderV15 hdr{};
        std::memcpy( &hdr, data, sizeof( hdr ) );
        if ( expected_schema_hash != 0uLL )
        {
            const Status sc = bion::validate_schema_compatibility( hdr, expected_schema_hash );
            if ( !sc.ok() )
            {
                return sc;
            }
        }
        out_gen = hdr.generation_id;
        return {};
    }

    Status validate_snapshot_buffer( const uint8_t* const data,
                                     const uint64_t len,
                                     const uint64_t expected_schema_hash,
                                     const bool require_quarantine,
                                     bion::BionFormatTag& out_tag,
                                     uint64_t& out_gen ) noexcept
    {
        bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
        const Status vf = bion::validate_file_any( data, len, tag );
        if ( !vf.ok() )
        {
            return vf;
        }
        bool has_horizon = false;
        bion::BionHorizonContract horizon{};
        const Status hst = ( tag == bion::BionFormatTag::V16 )
                               ? bion::extract_horizon_contract_v16( data, len, has_horizon, horizon )
                               : bion::extract_horizon_contract_v15( data, len, has_horizon, horizon );
        if ( !hst.ok() )
        {
            return hst;
        }
        if ( require_quarantine && ( !has_horizon || horizon.snapshot_reason == bion::kSnapshotNormal ) )
        {
            return make_status( Errc::Invalid, "quarantined postmortem requires non-Normal horizon contract" );
        }
        if ( !require_quarantine && has_horizon && horizon.snapshot_reason != bion::kSnapshotNormal )
        {
            return make_status( Errc::Invalid, "bion_ab_writer refuses quarantined post-mortem snapshot" );
        }
        uint64_t gen_id = 0uLL;
        const Status mh = validate_header_metadata( data, tag, expected_schema_hash, gen_id );
        if ( !mh.ok() )
        {
            return mh;
        }
        out_tag = tag;
        out_gen = gen_id;
        return {};
    }

    Status try_load_validated_file( const char* const path,
                                    const uint64_t expected_schema_hash,
                                    std::vector<uint8_t>& scratch_bytes,
                                    bion::BionFormatTag& out_tag,
                                    uint64_t& out_gen ) noexcept
    {
        const Status rd = read_whole_file( path, scratch_bytes );
        if ( !rd.ok() )
        {
            return rd;
        }
        const Status vs =
            validate_snapshot_buffer( scratch_bytes.data(), scratch_bytes.size(), expected_schema_hash, false, out_tag, out_gen );
        if ( !vs.ok() )
        {
            scratch_bytes.clear();
            return vs;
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
                              const bion::BionFormatTag tag,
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
        out.format_tag = tag;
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

    bool is_completed_backup_dir_name( const char* const name ) noexcept
    {
        constexpr std::string_view prefix = "backup_";
        constexpr std::string_view tmp_suffix = ".tmp";
        const std::string_view n( name );
        if ( n.size() <= prefix.size() || n.substr( 0u, prefix.size() ) != prefix )
        {
            return false;
        }
        const bool is_tmp = n.size() >= tmp_suffix.size() &&
                            n.substr( n.size() - tmp_suffix.size() ) == tmp_suffix;
        return !is_tmp;
    }

    // Resolves either a legacy flat *.bion file or a canonical emmc_backup directory (backup_*/state.bion).
    // Symlinks, non-directories, and orphan backup_*.tmp staging dirs are skipped fail-closed.
    Status resolve_backup_candidate_path( const std::string& backup_dir,
                                          const char* const name,
                                          PathBuf& out_candidate,
                                          bool& out_skip ) noexcept
    {
        out_skip = true;
        if ( has_bion_suffix( name ) )
        {
            out_skip = false;
            return join_path_buf( backup_dir, name, out_candidate )
                       ? Status{}
                       : make_status( Errc::Failed, "emmc_backup_dir entry path too long" );
        }
        if ( !is_completed_backup_dir_name( name ) )
        {
            return {};
        }
        PathBuf entry_dir{};
        if ( !join_path_buf( backup_dir, name, entry_dir ) )
        {
            out_skip = false;
            return make_status( Errc::Failed, "emmc_backup_dir entry path too long" );
        }
        struct stat st{};
        if ( ::lstat( entry_dir.data(), &st ) != 0 || !S_ISDIR( st.st_mode ) )
        {
            return {};
        }
        out_skip = false;
        return join_path_buf( std::string_view( entry_dir.data() ), "state.bion", out_candidate )
                   ? Status{}
                   : make_status( Errc::Failed, "emmc_backup_dir state.bion path too long" );
    }

    // NoMemory is fatal too: a transient OOM while reading a slot must never fall through to the gen-0 seed genome.
    bool is_fatal_slot_error( const Status& st ) noexcept
    {
        return st.code() == Errc::Unsupported || st.code() == Errc::Failed || st.code() == Errc::NoMemory;
    }

    // Fail closed if a v15 snapshot has generation >= a valid v16 snapshot (prevents silent v16 -> v15 downgrade).
    Status check_mixed_format_downgrade( const bion::BionFormatTag tag_a,
                                         const uint64_t gen_a,
                                         const bion::BionFormatTag tag_b,
                                         const uint64_t gen_b ) noexcept
    {
        if ( tag_a == bion::BionFormatTag::V16 && tag_b == bion::BionFormatTag::V15 && gen_b >= gen_a )
        {
            return make_status( Errc::Unsupported, "bion_ab_writer refuses mixed-format v16 to v15 downgrade" );
        }
        if ( tag_b == bion::BionFormatTag::V16 && tag_a == bion::BionFormatTag::V15 && gen_a >= gen_b )
        {
            return make_status( Errc::Unsupported, "bion_ab_writer refuses mixed-format v16 to v15 downgrade" );
        }
        return {};
    }

    void track_backup_format_max( const bion::BionFormatTag tag,
                                  const uint64_t gen_id,
                                  bool& has_v16,
                                  uint64_t& max_v16_gen,
                                  bool& has_v15,
                                  uint64_t& max_v15_gen ) noexcept
    {
        if ( tag == bion::BionFormatTag::V16 && ( !has_v16 || gen_id > max_v16_gen ) )
        {
            has_v16 = true;
            max_v16_gen = gen_id;
        }
        if ( tag == bion::BionFormatTag::V15 && ( !has_v15 || gen_id > max_v15_gen ) )
        {
            has_v15 = true;
            max_v15_gen = gen_id;
        }
    }

    // The error to report when no backup is valid: a schema mismatch outranks an I/O error (the order of readdir is random).
    Status worse_backup_error( const Status& seen, const Status& next ) noexcept
    {
        const bool replace = is_fatal_slot_error( next ) && ( seen.ok() || next.code() == Errc::Unsupported );
        return replace ? next : seen;
    }

    void consider_backup_entry( const std::string& backup_dir,
                                const char* const name,
                                const uint64_t expected_schema_hash,
                                bion::BionReadScratch& scratch,
                                BackupScanState& state ) noexcept
    {
        PathBuf candidate{};
        bool skip = true;
        Status st = resolve_backup_candidate_path( backup_dir, name, candidate, skip );
        if ( skip )
        {
            return;
        }
        bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
        uint64_t gen_id = 0uLL;
        if ( st.ok() )
        {
            st = try_load_validated_file( candidate.data(), expected_schema_hash, scratch.bytes, tag, gen_id );
        }
        if ( st.ok() )
        {
            track_backup_format_max( tag, gen_id, state.has_v16, state.max_v16_gen, state.has_v15, state.max_v15_gen );
            if ( !state.found || gen_id > state.found_gen )
            {
                st = copy_bytes_buf( scratch.bytes, state.found_bytes );
                if ( st.ok() )
                {
                    state.found = true;
                    state.found_tag = tag;
                    state.found_gen = gen_id;
                    state.found_path = candidate;
                }
            }
        }
        state.fatal_seen = worse_backup_error( state.fatal_seen, st );
    }

    // Best valid backup; Absent only when there is none at all or every file is corrupt. Unsupported / Failed / NoMemory
    // when no file is valid but one has another schema or cannot be read: the seed genome must not replace it silently.
    // The outputs are written only on success.
    Status scan_best_backup_file( const std::string& backup_dir,
                                  const uint64_t expected_schema_hash,
                                  bion::BionReadScratch& scratch,
                                  std::string& best_path,
                                  bion::BionFormatTag& best_tag,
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

        BackupScanState state;
        errno = 0;  // readdir returns nullptr both at the end and on an error
        for ( const dirent* ent = ::readdir( dir.get() ); ent != nullptr; ent = ::readdir( dir.get() ) )
        {
            consider_backup_entry( backup_dir, ent->d_name, expected_schema_hash, scratch, state );
            errno = 0;
        }
        if ( errno != 0 )
        {
            state.fatal_seen =
                worse_backup_error( state.fatal_seen, errno_status( Errc::Failed, "cannot list emmc_backup_dir", errno ) );
        }
        if ( state.has_v16 && state.has_v15 && state.max_v15_gen >= state.max_v16_gen )
        {
            return make_status( Errc::Unsupported, "emmc_backup_dir contains v15 backup at or above v16 generation" );
        }
        if ( !state.found )
        {
            return state.fatal_seen.ok() ? make_status( Errc::Absent, "no valid .bion backup found" ) : state.fatal_seen;
        }
        std::string path_copy;
        const Status cp = copy_path( state.found_path.data(), path_copy );
        if ( !cp.ok() )
        {
            return cp;
        }
        best_path = std::move( path_copy );
        best_tag = state.found_tag;
        best_gen = state.found_gen;
        best_bytes = std::move( state.found_bytes );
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
        constexpr std::string_view prefix = "postmortem_";
        constexpr std::string_view bion_ext = ".bion";
        constexpr std::string_view tmp_ext = ".tmp";
        std::copy_n( prefix.data(), prefix.size(), name_buf.data() );
        const auto res = std::to_chars( name_buf.data() + prefix.size(), name_buf.data() + name_buf.size() - 16u, step_idx );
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
        std::copy_n( bion_ext.data(), bion_ext.size(), cur );
        const std::size_t final_len = static_cast<std::size_t>( cur - name_buf.data() ) + bion_ext.size();
        std::copy_n( name_buf.data(), final_len, tmp_buf.data() );
        std::copy_n( tmp_ext.data(), tmp_ext.size(), tmp_buf.data() + final_len );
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

    Status BionAbWriter::acquire_writer_lock( bool& newly_acquired ) noexcept
    {
        newly_acquired = false;
        if ( lock_fd_.valid() )
        {
            return {};
        }
        PathBuf lock_path {};
        if ( !join_path_buf( config_.state_dir, ".writer.lock", lock_path ) )
        {
            return make_status( Errc::Invalid, "bion_ab_writer state_dir invalid for .writer.lock" );
        }
        const int raw_fd = open_retry( lock_path.data(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0640 );
        if ( raw_fd < 0 )
        {
            const int err = errno;
            if ( err == ENOENT )
            {
                return make_status( Errc::Absent, "bion_ab_writer state_dir absent for .writer.lock" );
            }
            return make_status( Errc::Failed, "bion_ab_writer failed to open .writer.lock" );
        }
        light_ai::platform::UniqueFd local_fd( raw_fd );
        struct stat st {};
        if ( ::fstat( local_fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) )
        {
            return make_status( Errc::Invalid, "bion_ab_writer .writer.lock is not a regular file" );
        }
        int lock_err = EINTR;
        for ( uint32_t attempt = 0u; attempt < kMaxEintrRetries; ++attempt )
        {
            if ( ::flock( local_fd.get(), LOCK_EX | LOCK_NB ) == 0 )
            {
                lock_err = 0;
                break;
            }
            lock_err = errno;
            if ( lock_err != EINTR )
            {
                break;
            }
        }
        if ( lock_err != 0 )
        {
            if ( lock_err == EWOULDBLOCK || lock_err == EAGAIN )
            {
                return make_status( Errc::Busy, "bion_ab_writer slot directory locked by another writer" );
            }
            return make_status( Errc::Failed, "bion_ab_writer flock on .writer.lock failed" );
        }
        lock_fd_ = std::move( local_fd );
        newly_acquired = true;
        return {};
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
        PathBuf dir_buf {};
        if ( config_.state_dir.size() >= dir_buf.size() )
        {
            ready_for_writes_ = false;
            return make_status( Errc::Invalid, "bion_ab_writer state_dir too long" );
        }
        std::size_t dir_len = config_.state_dir.size();
        while ( dir_len > 1u && config_.state_dir[dir_len - 1u] == '/' )
        {
            --dir_len;
        }
        std::memcpy( dir_buf.data(), config_.state_dir.data(), dir_len );
        dir_buf[dir_len] = '\0';
        for ( std::size_t i = 1u; i < dir_len; ++i )
        {
            if ( dir_buf[i] == '/' )
            {
                dir_buf[i] = '\0';
                if ( ::mkdir( dir_buf.data(), 0750 ) != 0 && errno != EEXIST )
                {
                    ready_for_writes_ = false;
                    return errno_status( Errc::Failed, "bion_ab_writer failed to create parent state_dir", errno );
                }
                dir_buf[i] = '/';
            }
        }
        if ( ::mkdir( dir_buf.data(), 0750 ) != 0 && errno != EEXIST )
        {
            ready_for_writes_ = false;
            return errno_status( Errc::Failed, "bion_ab_writer failed to create state_dir", errno );
        }
        bool newly_locked = false;
        const Status lock_st = acquire_writer_lock( newly_locked );
        if ( !lock_st.ok() )
        {
            ready_for_writes_ = false;
            return lock_st;
        }
        if ( file_exists_non_enoent( path_a.data() ) || file_exists_non_enoent( path_b.data() ) )
        {
            ready_for_writes_ = false;
            if ( newly_locked )
            {
                lock_fd_.reset();
            }
            return make_status( Errc::Busy, "bion_ab_writer existing slots require recover_latest before writes" );
        }
        active_slot_ = BionSlotId::None;
        active_format_ = bion::BionFormatTag::Unknown;
        active_generation_id_ = 0uLL;
        has_generation_ = false;
        ready_for_writes_ = true;
        return {};
    }

    namespace
    {
        Status ensure_dir_tree_exists( const std::string& dir_path ) noexcept
        {
            PathBuf dir_buf {};
            if ( dir_path.empty() || ( dir_path.find( '\0' ) != std::string::npos ) ||
                 ( dir_path.size() >= dir_buf.size() ) )
            {
                return make_status( Errc::Invalid, "bion_ab_writer quarantine_dir empty, holds NUL or too long" );
            }
            std::size_t dir_len = dir_path.size();
            while ( ( dir_len > 1u ) && ( dir_path[dir_len - 1u] == '/' ) )
            {
                --dir_len;
            }
            std::memcpy( dir_buf.data(), dir_path.data(), dir_len );
            dir_buf[dir_len] = '\0';
            for ( std::size_t i = 1u; i < dir_len; ++i )
            {
                if ( dir_buf[i] == '/' )
                {
                    dir_buf[i] = '\0';
                    if ( ( ::mkdir( dir_buf.data(), 0750 ) != 0 ) && ( errno != EEXIST ) )
                    {
                        return errno_status( Errc::Failed, "bion_ab_writer failed to create quarantine parent dir",
                                             errno );
                    }
                    dir_buf[i] = '/';
                }
            }
            if ( ( ::mkdir( dir_buf.data(), 0750 ) != 0 ) && ( errno != EEXIST ) )
            {
                return errno_status( Errc::Failed, "bion_ab_writer failed to create quarantine_dir", errno );
            }
            struct stat st {};
            if ( ( ::stat( dir_buf.data(), &st ) != 0 ) || !S_ISDIR( st.st_mode ) )
            {
                return make_status( Errc::Invalid, "bion_ab_writer quarantine_dir is not a directory" );
            }
            return {};
        }

        int call_rename( const biocore::BionRenameFn rename_fn,
                         const char* const src_path,
                         const char* const dst_path ) noexcept
        {
            return ( rename_fn != nullptr ) ? rename_fn( src_path, dst_path ) : ::rename( src_path, dst_path );
        }

        Status move_slot_if_present( const biocore::BionRenameFn rename_fn,
                                     const char* const src_path,
                                     const char* const dst_path,
                                     bool& out_moved ) noexcept
        {
            out_moved = false;
            if ( !file_exists_non_enoent( src_path ) )
            {
                return {};
            }
            if ( call_rename( rename_fn, src_path, dst_path ) != 0 )
            {
                return errno_status( Errc::Failed, "bion_ab_writer failed to move slot to quarantine_dir", errno );
            }
            out_moved = true;
            return {};
        }

        Status restore_slot_file( const biocore::BionRenameFn rename_fn,
                                  const char* const quarantine_path,
                                  const char* const slot_path ) noexcept
        {
            if ( call_rename( rename_fn, quarantine_path, slot_path ) != 0 )
            {
                return errno_status( Errc::Failed, "bion_ab_writer rollback rename failed", errno );
            }
            return {};
        }

        Status unlink_slot_for_rollback( const char* const path ) noexcept
        {
            if ( ( ::unlink( path ) != 0 ) && ( errno != ENOENT ) )
            {
                return errno_status( Errc::Failed, "bion_ab_writer rollback unlink failed", errno );
            }
            return {};
        }

        Status restore_moved_slots( const biocore::BionRenameFn rename_fn,
                                    const char* const state_dir,
                                    const char* const quarantine_dir,
                                    const PathBuf& path_a,
                                    const PathBuf& path_b,
                                    BionQuarantinedSlots& out_moved ) noexcept
        {
            Status first_err {};
            if ( out_moved.moved_slot_b )
            {
                const Status rb = restore_slot_file( rename_fn, out_moved.slot_b_quarantine_path.c_str(), path_b.data() );
                if ( rb.ok() )
                {
                    out_moved.moved_slot_b = false;
                    out_moved.slot_b_quarantine_path.clear();
                }
                if ( !rb.ok() && first_err.ok() )
                {
                    first_err = rb;
                }
            }
            if ( out_moved.moved_slot_a )
            {
                const Status ra = restore_slot_file( rename_fn, out_moved.slot_a_quarantine_path.c_str(), path_a.data() );
                if ( ra.ok() )
                {
                    out_moved.moved_slot_a = false;
                    out_moved.slot_a_quarantine_path.clear();
                }
                if ( !ra.ok() && first_err.ok() )
                {
                    first_err = ra;
                }
            }
            const Status sync_s = fsync_dir( state_dir );
            if ( !sync_s.ok() && first_err.ok() )
            {
                first_err = sync_s;
            }
            const Status sync_q = fsync_dir( quarantine_dir );
            if ( !sync_q.ok() && first_err.ok() )
            {
                first_err = sync_q;
            }
            if ( first_err.ok() )
            {
                out_moved = {};
            }
            return first_err;
        }

        Status move_slots_and_sync( const biocore::BionRenameFn rename_fn,
                                    const char* const state_dir,
                                    const char* const quarantine_dir,
                                    const PathBuf& path_a,
                                    const PathBuf& path_b,
                                    const PathBuf& q_path_a,
                                    const PathBuf& q_path_b,
                                    BionQuarantinedSlots& out_moved ) noexcept
        {
            const Status cp_dir = copy_path( quarantine_dir, out_moved.quarantine_dir );
            const Status cp_a = copy_path( q_path_a.data(), out_moved.slot_a_quarantine_path );
            const Status cp_b = copy_path( q_path_b.data(), out_moved.slot_b_quarantine_path );
            if ( !cp_dir.ok() || !cp_a.ok() || !cp_b.ok() )
            {
                out_moved = {};
                return make_status( Errc::Failed, "bion_ab_writer failed to record quarantine paths" );
            }
            bool moved_a = false;
            const Status ma_st = move_slot_if_present( rename_fn, path_a.data(), q_path_a.data(), moved_a );
            if ( !ma_st.ok() )
            {
                out_moved = {};
                return ma_st;
            }
            out_moved.moved_slot_a = moved_a;
            if ( !moved_a )
            {
                out_moved.slot_a_quarantine_path.clear();
            }
            bool moved_b = false;
            const Status mb_st = move_slot_if_present( rename_fn, path_b.data(), q_path_b.data(), moved_b );
            if ( !mb_st.ok() )
            {
                out_moved.slot_b_quarantine_path.clear();
                const Status rst = restore_moved_slots( rename_fn, state_dir, quarantine_dir, path_a, path_b, out_moved );
                return !rst.ok() ? rst : mb_st;
            }
            out_moved.moved_slot_b = moved_b;
            if ( !moved_b )
            {
                out_moved.slot_b_quarantine_path.clear();
            }
            const Status sync_q = fsync_dir( quarantine_dir );
            const Status sync_s = fsync_dir( state_dir );
            if ( !sync_q.ok() || !sync_s.ok() )
            {
                const Status rst = restore_moved_slots( rename_fn, state_dir, quarantine_dir, path_a, path_b, out_moved );
                if ( !rst.ok() )
                {
                    return rst;
                }
                return !sync_q.ok() ? sync_q : sync_s;
            }
            return {};
        }
    }  // namespace

    Status BionAbWriter::quarantine_existing_slots_and_arm_fresh( const std::string& quarantine_dir,
                                                                  BionQuarantinedSlots& out_moved ) noexcept
    {
        out_moved = {};
        PathBuf path_a {};
        PathBuf path_b {};
        PathBuf q_path_a {};
        PathBuf q_path_b {};
        if ( !join_slot_paths( config_.state_dir, path_a, path_b ) ||
             !join_slot_paths( quarantine_dir, q_path_a, q_path_b ) )
        {
            ready_for_writes_ = false;
            return make_status( Errc::Invalid, "bion_ab_writer state_dir or quarantine_dir path invalid" );
        }
        const Status mk_state_st = ensure_dir_tree_exists( config_.state_dir );
        const Status mk_q_st = mk_state_st.ok() ? ensure_dir_tree_exists( quarantine_dir ) : mk_state_st;
        if ( !mk_q_st.ok() )
        {
            ready_for_writes_ = false;
            return mk_q_st;
        }
        bool newly_locked = false;
        const Status lock_st = acquire_writer_lock( newly_locked );
        if ( !lock_st.ok() )
        {
            ready_for_writes_ = false;
            return lock_st;
        }
        if ( file_exists_non_enoent( q_path_a.data() ) || file_exists_non_enoent( q_path_b.data() ) )
        {
            ready_for_writes_ = false;
            if ( newly_locked )
            {
                lock_fd_.reset();
            }
            return make_status( Errc::Busy, "bion_ab_writer quarantine_dir already contains slot files" );
        }
        const Status mv_st = move_slots_and_sync( config_.rename_fn, config_.state_dir.c_str(), quarantine_dir.c_str(),
                                                  path_a, path_b, q_path_a, q_path_b, out_moved );
        if ( !mv_st.ok() )
        {
            ready_for_writes_ = false;
            if ( newly_locked )
            {
                lock_fd_.reset();
            }
            return mv_st;
        }
        active_slot_ = BionSlotId::None;
        active_format_ = bion::BionFormatTag::Unknown;
        active_generation_id_ = 0uLL;
        has_generation_ = false;
        ready_for_writes_ = true;
        return {};
    }

    Status BionAbWriter::rollback_quarantined_slots( const BionQuarantinedSlots& moved,
                                                     const BionSlotId remove_written_slot ) noexcept
    {
        ready_for_writes_ = false;
        PathBuf path_a {};
        PathBuf path_b {};
        if ( !join_slot_paths( config_.state_dir, path_a, path_b ) )
        {
            return make_status( Errc::Invalid, "bion_ab_writer state_dir invalid during rollback" );
        }
        Status first_err {};
        if ( remove_written_slot == BionSlotId::SlotA )
        {
            first_err = unlink_slot_for_rollback( path_a.data() );
        }
        if ( remove_written_slot == BionSlotId::SlotB )
        {
            first_err = unlink_slot_for_rollback( path_b.data() );
        }
        if ( moved.moved_slot_b )
        {
            const Status rb = restore_slot_file( config_.rename_fn, moved.slot_b_quarantine_path.c_str(), path_b.data() );
            if ( !rb.ok() && first_err.ok() )
            {
                first_err = rb;
            }
        }
        if ( moved.moved_slot_a )
        {
            const Status ra = restore_slot_file( config_.rename_fn, moved.slot_a_quarantine_path.c_str(), path_a.data() );
            if ( !ra.ok() && first_err.ok() )
            {
                first_err = ra;
            }
        }
        const Status sync_s = fsync_dir( config_.state_dir.c_str() );
        if ( !sync_s.ok() && first_err.ok() )
        {
            first_err = sync_s;
        }
        if ( !moved.quarantine_dir.empty() )
        {
            const Status sync_q = fsync_dir( moved.quarantine_dir.c_str() );
            if ( !sync_q.ok() && first_err.ok() )
            {
                first_err = sync_q;
            }
        }
        lock_fd_.reset();
        return first_err;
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
        const bool hard_io_fault = ( !st.ok() && st.kind() == Status::Sys::Errno &&
                                     ( st.sys() == EIO || st.sys() == EROFS || st.sys() == EACCES || st.sys() == EPERM ) );
        if ( dir_sync_failed || hard_io_fault )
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
        if ( config_.read_only_slots )
            return make_status( Errc::Failed, "bion_ab: slot writes disabled in guard_required mode" );
        if ( !ready_for_writes_ )
        {
            return make_status( Errc::Failed, "bion_ab_writer disarmed; run recover_latest or arm_fresh_state first" );
        }
        bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
        uint64_t gen_id = 0uLL;
        const Status vs = validate_snapshot_buffer( file_bytes, file_len, config_.expected_schema_hash, false, tag, gen_id );
        if ( !vs.ok() )
        {
            return vs;
        }
        if ( active_format_ == bion::BionFormatTag::V16 && tag == bion::BionFormatTag::V15 )
        {
            return make_status( Errc::Unsupported, "bion_ab_writer refuses v16 to v15 downgrade" );
        }
        if ( has_generation_ && gen_id <= active_generation_id_ )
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
        active_format_ = tag;
        active_generation_id_ = gen_id;
        has_generation_ = true;
        out_written_slot = target;
        return {};
    }

    namespace
    {
        using detail::LoadedSlot;

        LoadedSlot load_slot_candidate( const char* const path,
                                        const uint64_t expected_schema_hash,
                                        bion::BionReadScratch& scratch ) noexcept
        {
            LoadedSlot slot;
            slot.st = try_load_validated_file( path, expected_schema_hash, scratch.bytes, slot.tag, slot.gen );
            if ( slot.st.ok() )
            {
                slot.st = copy_bytes_buf( scratch.bytes, slot.bytes );
            }
            return slot;
        }
    }  // namespace

    Status BionAbWriter::recover_from_nvme_slots( const char* const path_a,
                                                  const char* const path_b,
                                                  BionRecoveryResult& out,
                                                  bool& out_finished )
    {
        out_finished = false;
        if ( !config_.read_only_slots )
        {
            cleanup_dangling_tmp_files( config_.state_dir.c_str() );
        }

        LoadedSlot slot_a = load_slot_candidate( path_a, config_.expected_schema_hash, read_scratch_ );
        LoadedSlot slot_b = load_slot_candidate( path_b, config_.expected_schema_hash, read_scratch_ );

        // Fail-fast on I/O errors (EIO/EACCES) or schema/format mismatch without overwriting any existing slot.
        if ( is_fatal_slot_error( slot_a.st ) )
        {
            out_finished = true;
            return slot_a.st;
        }
        if ( is_fatal_slot_error( slot_b.st ) )
        {
            out_finished = true;
            return slot_b.st;
        }

        if ( slot_a.st.ok() && slot_b.st.ok() )
        {
            const Status dg = check_mixed_format_downgrade( slot_a.tag, slot_a.gen, slot_b.tag, slot_b.gen );
            if ( !dg.ok() )
            {
                out_finished = true;
                return dg;
            }
        }

        if ( !slot_a.st.ok() && !slot_b.st.ok() )
        {
            return {};
        }

        out_finished = true;
        const bool pick_b = slot_b.st.ok() && ( !slot_a.st.ok() || slot_b.gen > slot_a.gen );
        const Status adopted =
            pick_b ? adopt_loaded_slot( path_b, BionSlotId::SlotB, slot_b.tag, slot_b.gen, slot_b.bytes, out )
                   : adopt_loaded_slot( path_a, BionSlotId::SlotA, slot_a.tag, slot_a.gen, slot_a.bytes, out );
        if ( !adopted.ok() )
        {
            return adopted;
        }
        active_slot_ = out.active_slot;
        active_format_ = out.format_tag;
        active_generation_id_ = out.generation_id;
        has_generation_ = true;
        ready_for_writes_ = !config_.read_only_slots;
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
        bool newly_locked = false;
        const Status lock_st = acquire_writer_lock( newly_locked );
        if ( !lock_st.ok() && lock_st.code() != Errc::Absent )
        {
            return lock_st;
        }
        const auto release_if_new = [this, newly_locked]( const Status& st ) noexcept -> Status
        {
            if ( !st.ok() && newly_locked )
            {
                lock_fd_.reset();
            }
            return st;
        };
        if ( lock_st.ok() )
        {
            bool nvme_finished = false;
            const Status nvme_st = recover_from_nvme_slots( path_a.data(), path_b.data(), out, nvme_finished );
            if ( nvme_finished )
            {
                return release_if_new( nvme_st );
            }
        }

        const Status bk_st = recover_from_emmc_backup( out );
        if ( bk_st.ok() || is_fatal_slot_error( bk_st ) )
        {
            return release_if_new( bk_st );
        }

        return release_if_new( recover_from_seed_genome( out ) );
    }

    Status BionAbWriter::recover_from_emmc_backup( BionRecoveryResult& out )
    {
        std::string bk_path;
        bion::BionFormatTag bk_tag = bion::BionFormatTag::Unknown;
        uint64_t bk_gen = 0uLL;
        std::vector<uint8_t> bk_bytes;
        const Status bk_st = scan_best_backup_file(
            config_.emmc_backup_dir, config_.expected_schema_hash, read_scratch_, bk_path, bk_tag, bk_gen, bk_bytes );
        if ( !bk_st.ok() )
        {
            return bk_st;
        }

        // Restore slot_A.bion atomically when NVMe space permits; still return valid backup bytes if restore fails.
        // Arm before write_slot_atomic so a post-rename fsync_dir() failure keeps ready_for_writes_ == false, while
        // a non-NoMemory statvfs I/O failure also leaves ready_for_writes_ == false.
        BionSlotId restored_slot = BionSlotId::None;
        if ( !config_.read_only_slots && lock_fd_.valid() )
        {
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
        }
        out.source = RecoverySource::EmmcBackup;
        out.active_slot = restored_slot;
        out.format_tag = bk_tag;
        out.generation_id = bk_gen;
        out.loaded_path = std::move( bk_path );
        out.bytes = std::move( bk_bytes );
        active_slot_ = restored_slot;
        active_format_ = bk_tag;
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
        bion::BionFormatTag seed_tag = bion::BionFormatTag::Unknown;
        uint64_t seed_gen = 0uLL;
        const Status seed_st = try_load_validated_file(
            config_.seed_genome_path.c_str(), config_.expected_schema_hash, read_scratch_.bytes, seed_tag, seed_gen );
        if ( !seed_st.ok() )
        {
            return seed_st;
        }
        std::vector<uint8_t> seed_bytes;
        const Status cb = copy_bytes_buf( read_scratch_.bytes, seed_bytes );
        if ( !cb.ok() )
        {
            return cb;
        }
        std::string seed_path;
        const Status cp = copy_path( config_.seed_genome_path.c_str(), seed_path );
        if ( !cp.ok() )
        {
            return cp;
        }
        out.source = RecoverySource::SeedGenome;
        out.active_slot = BionSlotId::None;
        out.format_tag = seed_tag;
        out.generation_id = seed_gen;
        out.loaded_path = std::move( seed_path );
        out.bytes = std::move( seed_bytes );
        active_slot_ = BionSlotId::None;
        active_format_ = seed_tag;
        active_generation_id_ = seed_gen;
        has_generation_ = true;
        ready_for_writes_ = !config_.read_only_slots && lock_fd_.valid();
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
        if ( file_bytes == nullptr || file_len < bion::kHeaderBytes || file_len > bion::kMaxBionFileBytes )
        {
            return make_status( Errc::Invalid, "quarantined postmortem buffer invalid or exceeds cap" );
        }
        bion::BionFormatTag tag = bion::BionFormatTag::Unknown;
        uint64_t gen_id = 0uLL;
        const Status vs = validate_snapshot_buffer( file_bytes, file_len, 0uLL, true, tag, gen_id );
        if ( !vs.ok() )
        {
            return vs;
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
