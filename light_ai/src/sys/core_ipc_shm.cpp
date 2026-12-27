// SPDX-License-Identifier: MIT
// src/sys/core_ipc_shm.cpp
// Cross-process POSIX SHM host/client wrapper for ipc::CoreIpcShm (40 KiB, ABI v3).

#include <array>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/log.hpp"
#include "sys/core_ipc_shm.hpp"

namespace light_ai::sys
{
    namespace
    {
        constexpr std::size_t kCoreIpcBytes = sizeof( ipc::CoreIpcShm );
        constexpr uint64_t kInodeCheckPeriodNs = 1000000000uLL;

        void init_core_ipc_layout( ipc::CoreIpcShm& shm ) noexcept
        {
            shm = ipc::CoreIpcShm {};
            ipc::ring_init( shm.voice_to_core );
            ipc::ring_init( shm.core_to_voice );
            ipc::atomic_store_relaxed( shm.ctrl.abi_version, ipc::kIpcAbiVersion );
            ipc::atomic_store_relaxed( shm.ctrl.shm_bytes, static_cast<uint32_t>( kCoreIpcBytes ) );
            // Release-store magic last so attaching clients observe initialized rings and header.
            ipc::atomic_store_release( shm.ctrl.abi_magic, ipc::kIpcMagic );
        }

        bool is_initialized_header( const ipc::CoreIpcShm& shm ) noexcept
        {
            const uint32_t magic = ipc::atomic_load_acquire( shm.ctrl.abi_magic );
            const uint32_t ver = ipc::atomic_load_relaxed( shm.ctrl.abi_version );
            const uint32_t bytes = ipc::atomic_load_relaxed( shm.ctrl.shm_bytes );
            return magic == ipc::kIpcMagic && ver == ipc::kIpcAbiVersion &&
                   bytes == static_cast<uint32_t>( kCoreIpcBytes );
        }

        void set_cloexec( const int fd ) noexcept
        {
            const int flags = ::fcntl( fd, F_GETFD );
            if ( flags >= 0 )
                static_cast<void>( ::fcntl( fd, F_SETFD, flags | FD_CLOEXEC ) );
        }

        Status ftruncate_exact( const int fd, const std::size_t bytes ) noexcept
        {
            for ( int attempt = 0; attempt < 16; ++attempt )
            {
                if ( ::ftruncate( fd, static_cast<off_t>( bytes ) ) == 0 )
                    return {};
                const int err = errno;
                if ( err != EINTR )
                    return errno_status( Errc::Failed, "core_ipc_shm: ftruncate failed", err );
            }
            return make_status( Errc::Failed, "core_ipc_shm: ftruncate interrupted repeatedly" );
        }

        Status validate_shm_stat( const struct stat& st,
                                  const std::size_t expected_bytes,
                                  const bool require_exact_size,
                                  const bool require_owner ) noexcept
        {
            if ( !S_ISREG( st.st_mode ) )
                return make_status( Errc::Invalid, "core_ipc_shm: SHM object is not a regular file" );
            if ( ( st.st_mode & 0002u ) != 0u )
                return make_status( Errc::Invalid, "core_ipc_shm: SHM object is world-writable" );
            if ( require_owner && ( st.st_uid != ::geteuid() ) )
                return make_status( Errc::Invalid, "core_ipc_shm: SHM owner UID mismatch" );
            if ( require_exact_size &&
                 ( st.st_size < 0 || static_cast<std::size_t>( st.st_size ) != expected_bytes ) )
            {
                return make_status( Errc::Invalid, "core_ipc_shm: SHM size mismatch" );
            }
            return {};
        }

        int try_flock_ex_nb( const int fd ) noexcept
        {
            for ( int attempt = 0; attempt < 16; ++attempt )
            {
                if ( ::flock( fd, LOCK_EX | LOCK_NB ) == 0 )
                    return 0;
                const int err = errno;
                if ( err != EINTR )
                    return err;
            }
            return EINTR;
        }

        void log_shm_replace_warning( const Log* const log,
                                      const std::string& shm_name,
                                      const std::size_t old_bytes,
                                      const std::size_t new_bytes ) noexcept
        {
            if ( log == nullptr )
                return;
            try
            {
                log->warn() << "core_ipc_shm: replacing stale SHM " << shm_name
                            << " (old_bytes=" << old_bytes
                            << ", new_bytes=" << new_bytes << ")\n";
            }
            catch ( const std::exception& )
            {
                return;
            }
        }

        Status stat_shm_path( const std::string& shm_name, struct stat& out_st, bool& out_enoent ) noexcept
        {
            out_enoent = false;
            constexpr const char shm_prefix[] = "/dev/shm";
            constexpr std::size_t prefix_len = sizeof( shm_prefix ) - 1u;
            std::array<char, prefix_len + 1u + static_cast<std::size_t>( NAME_MAX ) + 1u> path_buf {};
            if ( shm_name.size() > ( path_buf.size() - prefix_len - 1u ) )
                return make_status( Errc::Invalid, "core_ipc_shm: SHM path exceeds buffer" );
            std::memcpy( path_buf.data(), shm_prefix, prefix_len );
            std::memcpy( path_buf.data() + prefix_len, shm_name.data(), shm_name.size() );
            path_buf[prefix_len + shm_name.size()] = '\0';

            if ( ::lstat( path_buf.data(), &out_st ) != 0 )
            {
                const int err = errno;
                if ( err == ENOENT )
                {
                    out_enoent = true;
                    return {};
                }
                return errno_status( Errc::Failed, "core_ipc_shm: lstat SHM path failed", err );
            }
            return {};
        }

        Status verify_fd_matches_shm_path( const int fd,
                                           const std::string& shm_name,
                                           struct stat& out_fd_st,
                                           bool& out_matches ) noexcept
        {
            out_matches = false;
            if ( ::fstat( fd, &out_fd_st ) != 0 )
            {
                const int err = errno;
                return errno_status( Errc::Failed, "core_ipc_shm: fstat failed", err );
            }
            if ( out_fd_st.st_nlink == 0u )
                return {};
            struct stat path_st {};
            bool path_enoent = false;
            const Status lst = stat_shm_path( shm_name, path_st, path_enoent );
            if ( !lst.ok() )
                return lst;
            if ( path_enoent )
                return {};
            out_matches = S_ISREG( path_st.st_mode ) &&
                          ( path_st.st_dev == out_fd_st.st_dev ) &&
                          ( path_st.st_ino == out_fd_st.st_ino );
            return {};
        }

        void unlink_if_own_shm_inode( const int fd, const std::string& shm_name ) noexcept
        {
            struct stat fd_st {};
            bool matches = false;
            const Status chk = verify_fd_matches_shm_path( fd, shm_name, fd_st, matches );
            if ( chk.ok() && matches )
                static_cast<void>( ::shm_unlink( shm_name.c_str() ) );
        }

        Status create_new_shm_fd( const std::string& shm_name,
                                  const std::size_t expected_bytes,
                                  const uint32_t mode,
                                  platform::UniqueFd& out_fd,
                                  bool& out_eexist,
                                  bool& out_retry ) noexcept
        {
            out_eexist = false;
            out_retry = false;
            const int created_fd = ::shm_open( shm_name.c_str(),
                                               O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                                               static_cast<mode_t>( mode ) );
            if ( created_fd < 0 )
            {
                const int err = errno;
                if ( err == EEXIST )
                {
                    out_eexist = true;
                    return {};
                }
                return errno_status( Errc::Failed, "core_ipc_shm: shm_open create failed", err );
            }
            platform::UniqueFd fd( created_fd );
            set_cloexec( fd.get() );
            const int lock_err = try_flock_ex_nb( fd.get() );
            if ( lock_err == EWOULDBLOCK || lock_err == EAGAIN )
            {
                out_retry = true;
                return {};
            }
            if ( lock_err != 0 )
                return errno_status( Errc::Failed, "core_ipc_shm: flock new SHM failed", lock_err );
            struct stat st {};
            bool same_inode = false;
            const Status ino_st = verify_fd_matches_shm_path( fd.get(), shm_name, st, same_inode );
            if ( !ino_st.ok() )
            {
                unlink_if_own_shm_inode( fd.get(), shm_name );
                return ino_st;
            }
            if ( !same_inode )
            {
                out_retry = true;
                return {};
            }
            const Status st_chk = validate_shm_stat( st, expected_bytes, false, true );
            if ( !st_chk.ok() )
            {
                unlink_if_own_shm_inode( fd.get(), shm_name );
                return st_chk;
            }
            const Status tr_st = ftruncate_exact( fd.get(), expected_bytes );
            if ( !tr_st.ok() )
            {
                unlink_if_own_shm_inode( fd.get(), shm_name );
                return tr_st;
            }
            out_fd = std::move( fd );
            return {};
        }

        Status unlink_stale_shm_locked( const std::string& shm_name,
                                        const struct stat& fd_st,
                                        const std::size_t expected_bytes,
                                        const Log* const log,
                                        bool& warned,
                                        bool& out_retry ) noexcept
        {
            out_retry = false;
            if ( ::shm_unlink( shm_name.c_str() ) != 0 )
            {
                const int err = errno;
                if ( err != ENOENT )
                    return errno_status( Errc::Failed, "core_ipc_shm: shm_unlink stale SHM failed", err );
                out_retry = true;
                return {};
            }
            if ( !warned )
            {
                const std::size_t old_bytes =
                    ( fd_st.st_size > 0 ) ? static_cast<std::size_t>( fd_st.st_size ) : 0u;
                log_shm_replace_warning( log, shm_name, old_bytes, expected_bytes );
                warned = true;
            }
            out_retry = true;
            return {};
        }

        Status open_existing_shm_fd( const std::string& shm_name,
                                     const std::size_t expected_bytes,
                                     const Log* const log,
                                     bool& warned,
                                     platform::UniqueFd& out_fd,
                                     bool& out_retry ) noexcept
        {
            out_retry = false;
            const int exist_fd = ::shm_open( shm_name.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0 );
            if ( exist_fd < 0 )
            {
                const int err = errno;
                if ( err == ENOENT )
                {
                    out_retry = true;
                    return {};
                }
                return errno_status( Errc::Failed, "core_ipc_shm: shm_open existing failed", err );
            }
            platform::UniqueFd fd( exist_fd );
            set_cloexec( fd.get() );
            struct stat pre_st {};
            if ( ::fstat( fd.get(), &pre_st ) != 0 )
            {
                const int err = errno;
                return errno_status( Errc::Failed, "core_ipc_shm: fstat existing failed", err );
            }
            const Status pre_chk = validate_shm_stat( pre_st, expected_bytes, false, true );
            if ( !pre_chk.ok() )
                return pre_chk;
            const int lock_err = try_flock_ex_nb( fd.get() );
            if ( lock_err == EWOULDBLOCK || lock_err == EAGAIN )
                return make_status( Errc::Busy, "core_ipc_shm: SHM segment is in use by a live process" );
            if ( lock_err != 0 )
                return errno_status( Errc::Failed, "core_ipc_shm: flock existing SHM failed", lock_err );
            struct stat post_st {};
            bool same_inode = false;
            const Status ino_st = verify_fd_matches_shm_path( fd.get(), shm_name, post_st, same_inode );
            if ( !ino_st.ok() )
                return ino_st;
            if ( !same_inode )
            {
                out_retry = true;
                return {};
            }
            const Status post_chk = validate_shm_stat( post_st, expected_bytes, false, true );
            if ( !post_chk.ok() )
                return post_chk;
            if ( post_st.st_size >= 0 && static_cast<std::size_t>( post_st.st_size ) == expected_bytes )
            {
                out_fd = std::move( fd );
                return {};
            }
            return unlink_stale_shm_locked( shm_name, post_st, expected_bytes, log, warned, out_retry );
        }

        Status open_shm_fd_rw( const std::string& shm_name,
                               const std::size_t expected_bytes,
                               const uint32_t mode,
                               const Log* const log,
                               platform::UniqueFd& out_fd,
                               bool& out_created ) noexcept
        {
            bool warned = false;
            for ( int attempt = 0; attempt < 16; ++attempt )
            {
                bool eexist = false;
                bool retry = false;
                const Status cr_st = create_new_shm_fd( shm_name, expected_bytes, mode, out_fd, eexist, retry );
                if ( !cr_st.ok() )
                    return cr_st;
                if ( out_fd.valid() )
                {
                    out_created = true;
                    return {};
                }
                if ( retry )
                    continue;
                if ( !eexist )
                    return make_status( Errc::Failed, "core_ipc_shm: unexpected SHM open state" );
                const Status ex_st = open_existing_shm_fd( shm_name, expected_bytes, log, warned, out_fd, retry );
                if ( !ex_st.ok() )
                    return ex_st;
                if ( out_fd.valid() )
                {
                    out_created = false;
                    return {};
                }
                if ( !retry )
                    return make_status( Errc::Failed, "core_ipc_shm: unexpected SHM existing state" );
            }
            return make_status( Errc::Busy, "core_ipc_shm: SHM open retry limit exceeded" );
        }
    }  // namespace

    bool is_valid_posix_shm_name( const std::string_view name ) noexcept
    {
        if ( name.size() < 2u || name[0] != '/' )
            return false;
        if ( ( name.size() - 1u ) > static_cast<std::size_t>( NAME_MAX ) )
            return false;
        if ( name.find( '/', 1u ) != std::string_view::npos )
            return false;
        if ( name.find( '\0' ) != std::string_view::npos )
            return false;
        return name != "/." && name != "/..";
    }

    Status open_or_create_shm_rw( const std::string& shm_name,
                                  const std::size_t expected_bytes,
                                  const uint32_t mode,
                                  void*& out_ptr,
                                  platform::UniqueFd& out_fd,
                                  bool& out_created,
                                  const Log* const log ) noexcept
    {
        if ( !is_valid_posix_shm_name( shm_name ) || expected_bytes == 0u ||
             expected_bytes > static_cast<std::size_t>( std::numeric_limits<off_t>::max() ) )
            return make_status( Errc::Invalid, "core_ipc_shm: invalid POSIX SHM name or size" );

        platform::UniqueFd fd {};
        bool created = false;
        const Status fd_st = open_shm_fd_rw( shm_name, expected_bytes, mode, log, fd, created );
        if ( !fd_st.ok() )
            return fd_st;

        void* const ptr = ::mmap( nullptr, expected_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd.get(), 0 );
        const int mmap_err = errno;
        if ( ptr == reinterpret_cast<void*>( -1 ) || ptr == nullptr )
        {
            if ( created )
                unlink_if_own_shm_inode( fd.get(), shm_name );
            return errno_status( Errc::NoMemory, "core_ipc_shm: mmap failed", mmap_err );
        }
        out_ptr = ptr;
        out_fd = std::move( fd );
        out_created = created;
        return {};
    }

    void close_shm_mapping( void*& ptr,
                            std::size_t& bytes,
                            platform::UniqueFd& fd,
                            const std::string& shm_name,
                            const bool unlink_on_exit ) noexcept
    {
        const bool was_mapped = ( ptr != nullptr );
        if ( was_mapped )
        {
            static_cast<void>( ::munmap( ptr, bytes ) );
            ptr = nullptr;
            bytes = 0u;
        }
        if ( was_mapped && unlink_on_exit && is_valid_posix_shm_name( shm_name ) && fd.valid() )
            unlink_if_own_shm_inode( fd.get(), shm_name );
        fd.reset();
    }

    CoreIpcShmHost::~CoreIpcShmHost()
    {
        close();
    }

    Status CoreIpcShmHost::open( const std::string& shm_name,
                                 const bool unlink_on_exit,
                                 const Log* const log ) noexcept
    {
        if ( shm_ != nullptr )
            return make_status( Errc::Busy, "core_ipc_shm: host already open" );
        void* ptr = nullptr;
        platform::UniqueFd fd {};
        bool created = false;
        const Status st = open_or_create_shm_rw( shm_name, kCoreIpcBytes, 0660u, ptr, fd, created, log );
        if ( !st.ok() )
            return st;

        auto* const mapped = static_cast<ipc::CoreIpcShm*>( ptr );
        if ( created || !is_initialized_header( *mapped ) )
            init_core_ipc_layout( *mapped );

        ipc::atomic_store_relaxed( mapped->ctrl.core_pid, static_cast<uint32_t>( ::getpid() ) );
        static_cast<void>( ipc::atomic_fetch_add_acq_rel( mapped->ctrl.core_epoch, 1u ) );

        shm_name_ = shm_name;
        shm_ = mapped;
        shm_fd_ = std::move( fd );
        unlink_on_exit_ = unlink_on_exit;
        return {};
    }

    void CoreIpcShmHost::close() noexcept
    {
        void* ptr = shm_;
        std::size_t bytes = ( shm_ != nullptr ) ? kCoreIpcBytes : 0u;
        close_shm_mapping( ptr, bytes, shm_fd_, shm_name_, unlink_on_exit_ );
        shm_ = nullptr;
        unlink_on_exit_ = false;
    }

    void CoreIpcShmHost::publish_core_state( const uint64_t mono_ns,
                                             const uint32_t bio_phase,
                                             const uint32_t circadian_phase,
                                             const uint32_t thermal_level ) noexcept
    {
        if ( shm_ == nullptr )
            return;
        const uint32_t v_epoch = ipc::atomic_load_acquire( shm_->ctrl.voice_epoch );
        ipc::atomic_store_relaxed( shm_->ctrl.core_ring_reset_ack, v_epoch );
        ipc::atomic_store_relaxed( shm_->ctrl.bio_phase, bio_phase );
        ipc::atomic_store_relaxed( shm_->ctrl.circadian_phase, circadian_phase );
        ipc::atomic_store_relaxed( shm_->ctrl.thermal_level, thermal_level );
        ipc::atomic_store_release( shm_->ctrl.core_heartbeat_ns, mono_ns );
    }

    bool CoreIpcShmHost::push_thermal_policy( const ipc::ThermalPolicyUpdate& upd ) noexcept
    {
        if ( shm_ == nullptr )
            return false;
        return ipc::ring_try_push( shm_->core_to_voice,
                                   static_cast<uint16_t>( ipc::CoreToVoiceType::ThermalPolicyUpdate ), upd );
    }

    bool CoreIpcShmHost::push_consolidate_episodes( const ipc::CmdConsolidateEpisodes& cmd ) noexcept
    {
        if ( shm_ == nullptr )
            return false;
        return ipc::ring_try_push( shm_->core_to_voice,
                                   static_cast<uint16_t>( ipc::CoreToVoiceType::CmdConsolidateEpisodes ), cmd );
    }

    bool CoreIpcShmHost::push_curator_directive( const ipc::CuratorDirectivePayload& dir ) noexcept
    {
        if ( shm_ == nullptr )
            return false;
        return ipc::ring_try_push( shm_->core_to_voice,
                                   static_cast<uint16_t>( ipc::CoreToVoiceType::CuratorDirective ), dir );
    }

    Status CoreIpcShmHost::publish_remap_batch( const uint64_t mono_ns,
                                                const uint64_t bion_generation_id,
                                                const ipc::MemoryRemapEntry* const entries,
                                                const uint32_t count ) noexcept
    {
        if ( shm_ == nullptr )
            return make_status( Errc::Invalid, "core_ipc_shm: host not open" );
        if ( bion_generation_id == 0uLL || count > ipc::kMemoryRemapMaxEntries )
            return make_status( Errc::Invalid, "core_ipc_shm: invalid remap batch params" );
        if ( count > 0u && entries == nullptr )
            return make_status( Errc::Invalid, "core_ipc_shm: null remap entries" );

        const uint32_t c_epoch = ipc::atomic_load_acquire( shm_->ctrl.core_epoch );
        const uint64_t next_seq = ipc::atomic_load_relaxed( shm_->ctrl.core_remap_seq ) + 1uLL;

        ipc::MemoryRemapMailbox box {};
        box.seq = next_seq;
        box.core_epoch = static_cast<uint64_t>( c_epoch );
        box.bion_generation_id = bion_generation_id;
        box.entry_count = count;
        box.flags = 0u;
        box.reserved = 0u;
        if ( count > 0u )
        {
            std::memcpy( box.entries, entries, static_cast<std::size_t>( count ) * sizeof( ipc::MemoryRemapEntry ) );
        }
        box.payload_crc32c = ipc::memory_remap_crc32c( box );

        ipc::seqlock_write( shm_->memory_remap_box, box );
        ipc::atomic_store_release( shm_->ctrl.core_bion_generation_id, bion_generation_id );
        ipc::atomic_store_release( shm_->ctrl.core_remap_seq, next_seq );
        if ( mono_ns > 0uLL )
            ipc::atomic_store_release( shm_->ctrl.core_heartbeat_ns, mono_ns );

        const ipc::MemoryRemapReadyPayload ev {
            bion_generation_id,
            static_cast<uint64_t>( c_epoch ),
            count,
            0u
        };
        static_cast<void>( ipc::ring_try_push(
            shm_->core_to_voice,
            static_cast<uint16_t>( ipc::CoreToVoiceType::MemoryRemapReady ),
            ev ) );
        return {};
    }

    bool CoreIpcShmHost::is_voice_alive( const uint64_t mono_ns, const uint64_t max_stale_ns ) const noexcept
    {
        if ( shm_ == nullptr || max_stale_ns == 0uLL )
            return false;
        const uint64_t hb = ipc::atomic_load_acquire( shm_->ctrl.voice_heartbeat_ns );
        if ( hb == 0uLL )
            return false;
        if ( mono_ns <= hb )
            return true;
        return ( mono_ns - hb ) <= max_stale_ns;
    }

    void CoreIpcShmHost::read_voice_state( uint32_t& out_dialog_fsm,
                                           uint32_t& out_curiosity_enabled,
                                           uint32_t& out_curiosity_facts_today,
                                           uint32_t& out_barge_in_seq,
                                           uint32_t& out_kws_wake_seq ) const noexcept
    {
        out_dialog_fsm = 0u;
        out_curiosity_enabled = 0u;
        out_curiosity_facts_today = 0u;
        out_barge_in_seq = 0u;
        out_kws_wake_seq = 0u;
        if ( shm_ == nullptr )
            return;
        const uint64_t hb = ipc::atomic_load_acquire( shm_->ctrl.voice_heartbeat_ns );
        if ( hb == 0uLL )
            return;
        out_dialog_fsm = ipc::atomic_load_relaxed( shm_->ctrl.dialog_fsm_state );
        out_curiosity_enabled = ipc::atomic_load_relaxed( shm_->ctrl.curiosity_enabled );
        out_curiosity_facts_today = ipc::atomic_load_relaxed( shm_->ctrl.curiosity_facts_today );
        out_barge_in_seq = ipc::atomic_load_relaxed( shm_->ctrl.barge_in_seq );
        out_kws_wake_seq = ipc::atomic_load_relaxed( shm_->ctrl.kws_wake_seq );
    }

    void CoreIpcShmHost::read_remap_ack( uint64_t& out_acked_gen_id, uint64_t& out_ack_epoch ) const noexcept
    {
        out_acked_gen_id = 0uLL;
        out_ack_epoch = 0uLL;
        if ( shm_ == nullptr )
            return;
        for ( uint32_t attempt = 0u; attempt < 5u; ++attempt )
        {
            const uint32_t e1 = ipc::atomic_load_acquire( shm_->ctrl.voice_remap_ack_epoch );
            const uint64_t g1 = ipc::atomic_load_acquire( shm_->ctrl.voice_remap_acked_gen );
            const uint32_t e2 = ipc::atomic_load_acquire( shm_->ctrl.voice_remap_ack_epoch );
            const uint64_t g2 = ipc::atomic_load_acquire( shm_->ctrl.voice_remap_acked_gen );
            if ( e1 == e2 && g1 == g2 )
            {
                out_acked_gen_id = g1;
                out_ack_epoch = static_cast<uint64_t>( e1 );
                return;
            }
        }
    }

    bool CoreIpcShmHost::needs_remap_resync() const noexcept
    {
        if ( shm_ == nullptr )
            return false;
        const uint64_t core_gen = ipc::atomic_load_acquire( shm_->ctrl.core_bion_generation_id );
        if ( core_gen == 0uLL )
            return false;
        const uint64_t core_epoch = static_cast<uint64_t>( ipc::atomic_load_acquire( shm_->ctrl.core_epoch ) );
        uint64_t acked_gen = 0uLL;
        uint64_t ack_epoch = 0uLL;
        read_remap_ack( acked_gen, ack_epoch );
        return ( ack_epoch != core_epoch ) || ( acked_gen != core_gen );
    }

    CoreIpcShmClient::~CoreIpcShmClient()
    {
        detach();
    }

    bool CoreIpcShmClient::try_attach( const std::string& shm_name ) noexcept
    {
        if ( shm_ != nullptr )
            return true;
        if ( !is_valid_posix_shm_name( shm_name ) )
            return false;

        const int fd = ::shm_open( shm_name.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0 );
        if ( fd < 0 )
            return false;
        set_cloexec( fd );

        struct stat st {};
        if ( ::fstat( fd, &st ) != 0 || !validate_shm_stat( st, kCoreIpcBytes, true, false ).ok() )
        {
            ::close( fd );
            return false;
        }

        void* const ptr = ::mmap( nullptr, kCoreIpcBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
        ::close( fd );
        if ( ptr == reinterpret_cast<void*>( -1 ) || ptr == nullptr )
            return false;

        auto* const mapped = static_cast<ipc::CoreIpcShm*>( ptr );
        if ( !is_initialized_header( *mapped ) )
        {
            static_cast<void>( ::munmap( ptr, kCoreIpcBytes ) );
            return false;
        }

        ipc::atomic_store_relaxed( mapped->ctrl.voice_pid, static_cast<uint32_t>( ::getpid() ) );
        ipc::atomic_store_relaxed( mapped->ctrl.voice_remap_ack_epoch, 0u );
        ipc::atomic_store_release( mapped->ctrl.voice_remap_acked_gen, 0uLL );
        static_cast<void>( ipc::atomic_fetch_add_acq_rel( mapped->ctrl.voice_epoch, 1u ) );
        shm_name_ = shm_name;
        shm_ = mapped;
        shm_dev_ = static_cast<uint64_t>( st.st_dev );
        shm_ino_ = static_cast<uint64_t>( st.st_ino );
        last_core_epoch_ = ipc::atomic_load_acquire( mapped->ctrl.core_epoch );
        last_applied_bion_gen_id_ = 0uLL;
        last_seen_core_epoch_ = 0uLL;
        last_inode_check_ns_ = 0uLL;
        return true;
    }

    void CoreIpcShmClient::detach() noexcept
    {
        if ( shm_ != nullptr )
        {
            static_cast<void>( ::munmap( shm_, kCoreIpcBytes ) );
            shm_ = nullptr;
        }
        shm_dev_ = 0uLL;
        shm_ino_ = 0uLL;
        last_inode_check_ns_ = 0uLL;
        last_core_epoch_ = 0u;
        last_applied_bion_gen_id_ = 0uLL;
        last_seen_core_epoch_ = 0uLL;
        last_pause_curiosity_ = false;
        last_pause_voice_ = false;
        have_policy_update_ = false;
        pending_consolidate_ = ipc::CmdConsolidateEpisodes {};
        has_pending_consolidate_ = false;
        pending_curator_directive_ = ipc::CuratorDirectivePayload {};
        has_pending_curator_directive_ = false;
    }

    bool CoreIpcShmClient::verify_or_reattach( const uint64_t mono_ns ) noexcept
    {
        if ( shm_ == nullptr || !is_valid_posix_shm_name( shm_name_ ) )
            return false;
        if ( last_inode_check_ns_ != 0uLL && mono_ns >= last_inode_check_ns_ &&
             ( mono_ns - last_inode_check_ns_ ) < kInodeCheckPeriodNs )
        {
            return true;
        }
        last_inode_check_ns_ = mono_ns;

        const int fd = ::shm_open( shm_name_.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0 );
        if ( fd < 0 )
        {
            if ( errno == ENOENT )
            {
                detach();
                return false;
            }
            return true;
        }
        struct stat st {};
        const int fstat_rc = ::fstat( fd, &st );
        ::close( fd );
        if ( fstat_rc != 0 )
            return true;
        const bool same_inode = ( static_cast<uint64_t>( st.st_dev ) == shm_dev_ ) &&
                                ( static_cast<uint64_t>( st.st_ino ) == shm_ino_ );
        if ( same_inode )
            return true;

        const std::string saved_name = shm_name_;
        detach();
        return try_attach( saved_name );
    }

    void CoreIpcShmClient::publish_voice_state( const uint64_t mono_ns,
                                                const uint32_t dialog_fsm,
                                                const bool barge_in_event,
                                                const bool kws_wake_event ) noexcept
    {
        if ( shm_ == nullptr )
            return;
        const uint32_t c_epoch = ipc::atomic_load_acquire( shm_->ctrl.core_epoch );
        ipc::atomic_store_relaxed( shm_->ctrl.voice_ring_reset_ack, c_epoch );
        ipc::atomic_store_relaxed( shm_->ctrl.dialog_fsm_state, dialog_fsm );
        if ( barge_in_event )
            static_cast<void>( ipc::atomic_fetch_add_acq_rel( shm_->ctrl.barge_in_seq, 1u ) );
        if ( kws_wake_event )
            static_cast<void>( ipc::atomic_fetch_add_acq_rel( shm_->ctrl.kws_wake_seq, 1u ) );
        ipc::atomic_store_release( shm_->ctrl.voice_heartbeat_ns, mono_ns );
    }

    void CoreIpcShmClient::poll_core_state( uint32_t& out_bio_phase,
                                            uint32_t& out_thermal_level,
                                            bool& out_pause_curiosity,
                                            bool& out_pause_voice ) noexcept
    {
        out_bio_phase = 0u;
        out_thermal_level = 0u;
        out_pause_curiosity = false;
        out_pause_voice = false;
        if ( shm_ == nullptr )
            return;

        const uint32_t c_epoch = ipc::atomic_load_acquire( shm_->ctrl.core_epoch );
        if ( c_epoch != last_core_epoch_ )
        {
            last_core_epoch_ = c_epoch;
            last_pause_curiosity_ = false;
            last_pause_voice_ = false;
            have_policy_update_ = false;
            pending_consolidate_ = ipc::CmdConsolidateEpisodes {};
            has_pending_consolidate_ = false;
            pending_curator_directive_ = ipc::CuratorDirectivePayload {};
            has_pending_curator_directive_ = false;
        }

        static_cast<void>( ipc::atomic_load_acquire( shm_->ctrl.core_heartbeat_ns ) );
        out_bio_phase = ipc::atomic_load_relaxed( shm_->ctrl.bio_phase );
        out_thermal_level = ipc::atomic_load_relaxed( shm_->ctrl.thermal_level );

        uint16_t msg_type = 0u;
        uint16_t payload_len = 0u;
        uint8_t buf[ipc::kRingPayloadMaxBytes] {};
        for ( uint32_t drained = 0u; drained < 32u; ++drained )
        {
            if ( !ipc::ring_try_pop( shm_->core_to_voice, msg_type, payload_len, buf ) )
                break;
            if ( msg_type == static_cast<uint16_t>( ipc::CoreToVoiceType::ThermalPolicyUpdate ) &&
                 payload_len >= sizeof( ipc::ThermalPolicyUpdate ) )
            {
                ipc::ThermalPolicyUpdate upd {};
                std::memcpy( &upd, buf, sizeof( upd ) );
                last_pause_curiosity_ = ( upd.pause_curiosity != 0u );
                last_pause_voice_ = ( upd.pause_voice != 0u );
                have_policy_update_ = true;
            }
            if ( msg_type == static_cast<uint16_t>( ipc::CoreToVoiceType::CmdConsolidateEpisodes ) &&
                 payload_len >= sizeof( ipc::CmdConsolidateEpisodes ) )
            {
                std::memcpy( &pending_consolidate_, buf, sizeof( pending_consolidate_ ) );
                has_pending_consolidate_ = true;
            }
            if ( msg_type == static_cast<uint16_t>( ipc::CoreToVoiceType::CuratorDirective ) &&
                 payload_len >= sizeof( ipc::CuratorDirectivePayload ) )
            {
                std::memcpy( &pending_curator_directive_, buf, sizeof( pending_curator_directive_ ) );
                has_pending_curator_directive_ = true;
            }
        }

        // Fail-closed thermal fallback: thermal_level != 0 always pauses curiosity; L3 pauses voice.
        out_pause_curiosity = ( have_policy_update_ && last_pause_curiosity_ ) || ( out_thermal_level != 0u );
        out_pause_voice = ( have_policy_update_ && last_pause_voice_ ) || ( out_thermal_level >= 3u );
    }

    bool CoreIpcShmClient::take_consolidate_episodes( ipc::CmdConsolidateEpisodes& out ) noexcept
    {
        if ( !has_pending_consolidate_ )
            return false;
        out = pending_consolidate_;
        pending_consolidate_ = ipc::CmdConsolidateEpisodes {};
        has_pending_consolidate_ = false;
        return true;
    }

    bool CoreIpcShmClient::take_curator_directive( ipc::CuratorDirectivePayload& out ) noexcept
    {
        if ( !has_pending_curator_directive_ )
            return false;
        out = pending_curator_directive_;
        pending_curator_directive_ = ipc::CuratorDirectivePayload {};
        has_pending_curator_directive_ = false;
        return true;
    }

    bool CoreIpcShmClient::try_poll_remap_batch( ipc::MemoryRemapMailbox& out_batch,
                                                 bool& out_resync_needed ) noexcept
    {
        out_resync_needed = false;
        if ( shm_ == nullptr )
            return false;

        ipc::MemoryRemapMailbox tmp {};
        if ( !ipc::seqlock_read( shm_->memory_remap_box, tmp ) )
            return false;
        if ( tmp.entry_count > ipc::kMemoryRemapMaxEntries || tmp.bion_generation_id == 0uLL )
            return false;
        if ( ipc::memory_remap_crc32c( tmp ) != tmp.payload_crc32c )
            return false;

        if ( tmp.core_epoch != last_seen_core_epoch_ )
        {
            last_applied_bion_gen_id_ = 0uLL;
            out_resync_needed = true;
        }
        if ( tmp.bion_generation_id <= last_applied_bion_gen_id_ )
            return false;

        last_seen_core_epoch_ = tmp.core_epoch;
        last_applied_bion_gen_id_ = tmp.bion_generation_id;
        out_batch = tmp;
        return true;
    }

    Status CoreIpcShmClient::ack_remap_batch( const uint64_t mono_ns,
                                              const uint64_t acked_gen_id,
                                              const uint32_t status_code ) noexcept
    {
        if ( shm_ == nullptr )
            return make_status( Errc::Invalid, "core_ipc_shm: client not attached" );
        if ( acked_gen_id == 0uLL )
            return make_status( Errc::Invalid, "core_ipc_shm: invalid acked_gen_id" );
        if ( last_seen_core_epoch_ == 0uLL )
            return make_status( Errc::Invalid, "core_ipc_shm: no remap batch polled for ack" );

        const uint32_t c_epoch = static_cast<uint32_t>( last_seen_core_epoch_ );
        ipc::atomic_store_relaxed( shm_->ctrl.voice_remap_ack_epoch, c_epoch );
        ipc::atomic_store_release( shm_->ctrl.voice_remap_acked_gen, acked_gen_id );
        if ( mono_ns > 0uLL )
            ipc::atomic_store_release( shm_->ctrl.voice_heartbeat_ns, mono_ns );

        const ipc::RemapAckPayload ack {
            acked_gen_id,
            static_cast<uint64_t>( c_epoch ),
            status_code,
            0u
        };
        static_cast<void>( ipc::ring_try_push(
            shm_->voice_to_core,
            static_cast<uint16_t>( ipc::VoiceToCoreType::RemapAck ),
            ack ) );
        return {};
    }

    bool CoreIpcShmClient::push_social_reward( const ipc::EventSocialReward& ev ) noexcept
    {
        if ( shm_ == nullptr || ev.ts_mono_ns == 0uLL )
            return false;
        return ipc::ring_try_push(
            shm_->voice_to_core,
            static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ),
            ev );
    }
}  // namespace light_ai::sys
