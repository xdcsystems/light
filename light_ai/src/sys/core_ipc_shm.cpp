// SPDX-License-Identifier: MIT
// src/sys/core_ipc_shm.cpp
// Cross-process POSIX SHM host/client wrapper for ipc::CoreIpcShm (32 KiB, ABI v2).

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sys/core_ipc_shm.hpp"

namespace light_ai::sys
{
    namespace
    {
        constexpr std::size_t kCoreIpcBytes = sizeof( ipc::CoreIpcShm );
        constexpr uint64_t kInodeCheckPeriodNs = 1000000000uLL;

        void unlink_if_needed( const std::string& shm_name, const bool unlink_on_exit ) noexcept
        {
            if ( unlink_on_exit )
                static_cast<void>( ::shm_unlink( shm_name.c_str() ) );
        }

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
    }  // namespace

    bool is_valid_posix_shm_name( const std::string_view name ) noexcept
    {
        if ( name.size() < 2u || name[0] != '/' )
            return false;
        return name.find( '/', 1u ) == std::string_view::npos;
    }

    CoreIpcShmHost::~CoreIpcShmHost()
    {
        close();
    }

    Status CoreIpcShmHost::open( const std::string& shm_name, const bool unlink_on_exit ) noexcept
    {
        if ( shm_ != nullptr )
            return make_status( Errc::Busy, "core_ipc_shm: host already open" );
        if ( !is_valid_posix_shm_name( shm_name ) )
            return make_status( Errc::Invalid, "core_ipc_shm: invalid POSIX SHM name" );

        const int fd = ::shm_open( shm_name.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0660 );
        if ( fd < 0 )
            return errno_status( Errc::Failed, "core_ipc_shm: shm_open failed", errno );
        const int flags = ::fcntl( fd, F_GETFD );
        if ( flags >= 0 )
            static_cast<void>( ::fcntl( fd, F_SETFD, flags | FD_CLOEXEC ) );

        struct stat st {};
        const int fstat_rc = ::fstat( fd, &st );
        if ( fstat_rc != 0 || !S_ISREG( st.st_mode ) )
        {
            const int err = ( fstat_rc != 0 ) ? errno : EINVAL;
            ::close( fd );
            unlink_if_needed( shm_name, unlink_on_exit );
            return errno_status( Errc::Failed, "core_ipc_shm: fstat regular-file check failed", err );
        }

        if ( ::ftruncate( fd, static_cast<off_t>( kCoreIpcBytes ) ) != 0 )
        {
            const int err = errno;
            ::close( fd );
            unlink_if_needed( shm_name, unlink_on_exit );
            return errno_status( Errc::Failed, "core_ipc_shm: ftruncate failed", err );
        }

        void* const ptr = ::mmap( nullptr, kCoreIpcBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
        const int mmap_err = errno;
        ::close( fd );
        if ( ptr == reinterpret_cast<void*>( -1 ) || ptr == nullptr )
        {
            unlink_if_needed( shm_name, unlink_on_exit );
            return errno_status( Errc::NoMemory, "core_ipc_shm: mmap failed", mmap_err );
        }

        auto* const mapped = static_cast<ipc::CoreIpcShm*>( ptr );
        if ( !is_initialized_header( *mapped ) )
            init_core_ipc_layout( *mapped );

        ipc::atomic_store_relaxed( mapped->ctrl.core_pid, static_cast<uint32_t>( ::getpid() ) );
        static_cast<void>( ipc::atomic_fetch_add_acq_rel( mapped->ctrl.core_epoch, 1u ) );

        shm_name_ = shm_name;
        shm_ = mapped;
        unlink_on_exit_ = unlink_on_exit;
        return {};
    }

    void CoreIpcShmHost::close() noexcept
    {
        if ( shm_ != nullptr )
        {
            static_cast<void>( ::munmap( shm_, kCoreIpcBytes ) );
            shm_ = nullptr;
        }
        if ( unlink_on_exit_ && is_valid_posix_shm_name( shm_name_ ) )
            static_cast<void>( ::shm_unlink( shm_name_.c_str() ) );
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

        const int fd = ::shm_open( shm_name.c_str(), O_RDWR | O_CLOEXEC, 0 );
        if ( fd < 0 )
            return false;
        const int flags = ::fcntl( fd, F_GETFD );
        if ( flags >= 0 )
            static_cast<void>( ::fcntl( fd, F_SETFD, flags | FD_CLOEXEC ) );

        struct stat st {};
        const int fstat_rc = ::fstat( fd, &st );
        if ( fstat_rc != 0 || !S_ISREG( st.st_mode ) ||
             st.st_size < static_cast<off_t>( kCoreIpcBytes ) )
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
        static_cast<void>( ipc::atomic_fetch_add_acq_rel( mapped->ctrl.voice_epoch, 1u ) );
        shm_name_ = shm_name;
        shm_ = mapped;
        shm_dev_ = static_cast<uint64_t>( st.st_dev );
        shm_ino_ = static_cast<uint64_t>( st.st_ino );
        last_core_epoch_ = ipc::atomic_load_acquire( mapped->ctrl.core_epoch );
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
        last_pause_curiosity_ = false;
        last_pause_voice_ = false;
        have_policy_update_ = false;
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

        const int fd = ::shm_open( shm_name_.c_str(), O_RDONLY | O_CLOEXEC, 0 );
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
        }

        // Fail-closed thermal fallback: thermal_level != 0 always pauses curiosity; L3 pauses voice.
        out_pause_curiosity = ( have_policy_update_ && last_pause_curiosity_ ) || ( out_thermal_level != 0u );
        out_pause_voice = ( have_policy_update_ && last_pause_voice_ ) || ( out_thermal_level >= 3u );
    }
}  // namespace light_ai::sys
