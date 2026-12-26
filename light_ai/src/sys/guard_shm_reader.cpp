// SPDX-License-Identifier: MIT
// Read-only POSIX SHM reader and pure safety evaluator for GuardControlShm (PR-GUARD-01a G2).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "sys/guard_shm_reader.hpp"

namespace sys
{
    namespace
    {
        bool valid_shm_name( const char* const name ) noexcept
        {
            if ( name == nullptr || name[0] != '/' || name[1] == '\0' )
                return false;
            return std::strchr( name + 1, '/' ) == nullptr;
        }

        uint32_t sanitize_stop_reason( const uint32_t raw ) noexcept
        {
            const uint32_t min_r = static_cast<uint32_t>( ipc::GuardStopReason::NonFiniteOrInvariant );
            const uint32_t max_r = static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther );
            if ( raw >= min_r && raw <= max_r )
                return raw;
            return max_r;
        }

        uint64_t read_mono_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 )
                return 0uLL;
            return ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL ) + static_cast<uint64_t>( ts.tv_nsec );
        }
    }  // namespace

    GuardPollOutcome evaluate_guard_control( const ipc::GuardControlShm& snap, const bool read_ok,
                                             const bool segment_present, const uint64_t now_mono_ns ) noexcept
    {
        GuardPollOutcome out {};
        if ( !segment_present || !read_ok )
        {
            out.latch_safe_hold = true;
            out.reason = static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost );
            return out;
        }
        if ( snap.magic != ipc::kGuardMagic || snap.version != ipc::kGuardAbiVersion )
        {
            out.latch_safe_hold = true;
            out.reason = static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther );
            return out;
        }
        out.session_id = snap.session_id;
        if ( snap.latch != 0u || snap.state == static_cast<uint32_t>( ipc::GuardState::Stop ) )
        {
            out.latch_safe_hold = true;
            out.reason = sanitize_stop_reason( snap.reason );
            return out;
        }
        if ( snap.state != static_cast<uint32_t>( ipc::GuardState::Arming ) &&
             snap.state != static_cast<uint32_t>( ipc::GuardState::Run ) )
        {
            out.latch_safe_hold = true;
            out.reason = static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther );
            return out;
        }
        if ( snap.guard_beat_mono_ns == 0uLL || snap.guard_beat_mono_ns > now_mono_ns ||
             ( now_mono_ns - snap.guard_beat_mono_ns ) > kGuardHeartbeatTimeoutNs )
        {
            out.latch_safe_hold = true;
            out.reason = static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost );
            return out;
        }
        out.arming = ( snap.state == static_cast<uint32_t>( ipc::GuardState::Arming ) );
        return out;
    }

    GuardShmReader::~GuardShmReader() noexcept
    {
        close();
    }

    void GuardShmReader::close() noexcept
    {
        if ( map_ != nullptr )
        {
            static_cast<void>( ::munmap( map_, sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) ) );
            map_ = nullptr;
        }
        fd_.reset();
        last_valid_snap_ = {};
        has_last_valid_ = false;
    }

    Status GuardShmReader::open_ro( const char* const shm_name ) noexcept
    {
        if ( !valid_shm_name( shm_name ) )
            return make_status( Errc::Invalid, "guard_shm: invalid shm name" );

        const int raw_fd = ::shm_open( shm_name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0 );
        if ( raw_fd < 0 )
        {
            const int err = errno;
            return make_status( ( err == ENOENT ) ? Errc::Absent : Errc::Failed, "guard_shm: shm_open failed" );
        }
        light_ai::platform::UniqueFd local_fd( raw_fd );

        struct stat st {};
        if ( ::fstat( local_fd.get(), &st ) != 0 )
            return make_status( Errc::Failed, "guard_shm: fstat failed" );
        if ( !S_ISREG( st.st_mode ) || st.st_nlink == 0u || st.st_size < 0 ||
             static_cast<std::size_t>( st.st_size ) != sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) )
        {
            return make_status( Errc::Invalid, "guard_shm: invalid segment size or type" );
        }
        if ( ( st.st_mode & 0002u ) != 0u )
            return make_status( Errc::Invalid, "guard_shm: world-writable segment rejected" );

        void* const addr = ::mmap( nullptr, sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ), PROT_READ, MAP_SHARED,
                                   local_fd.get(), 0 );
        if ( addr == reinterpret_cast<void*>( -1 ) )
            return make_status( Errc::Failed, "guard_shm: mmap failed" );

        close();
        fd_ = std::move( local_fd );
        map_ = addr;
        return {};
    }

    GuardPollOutcome GuardShmReader::poll_impl( const bool use_live_clock,
                                                const uint64_t override_now_ns ) noexcept
    {
        ipc::GuardControlShm snap {};
        if ( map_ == nullptr || !fd_.valid() )
        {
            has_last_valid_ = false;
            return evaluate_guard_control( snap, false, false, override_now_ns );
        }

        struct stat st {};
        if ( ::fstat( fd_.get(), &st ) != 0 || st.st_nlink == 0u || st.st_size < 0 ||
             static_cast<std::size_t>( st.st_size ) != sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) )
        {
            close();
            return evaluate_guard_control( snap, false, false, override_now_ns );
        }

        const auto* const box = static_cast<const ipc::SeqlockBox<ipc::GuardControlShm>*>( map_ );
        const bool read_ok = ipc::seqlock_read( *box, snap );
        const uint64_t eval_now_ns = use_live_clock ? read_mono_ns() : override_now_ns;
        if ( read_ok )
        {
            const GuardPollOutcome out = evaluate_guard_control( snap, true, true, eval_now_ns );
            if ( !out.latch_safe_hold )
            {
                last_valid_snap_ = snap;
                has_last_valid_ = true;
                return out;
            }
            last_valid_snap_ = {};
            has_last_valid_ = false;
            return out;
        }
        if ( !has_last_valid_ )
            return evaluate_guard_control( snap, false, true, eval_now_ns );
        const GuardPollOutcome grace_out = evaluate_guard_control( last_valid_snap_, true, true, eval_now_ns );
        if ( grace_out.latch_safe_hold )
        {
            last_valid_snap_ = {};
            has_last_valid_ = false;
        }
        return grace_out;
    }

    GuardPollOutcome GuardShmReader::poll() noexcept
    {
        return poll_impl( true, 0uLL );
    }

    GuardPollOutcome GuardShmReader::poll( const uint64_t now_mono_ns ) noexcept
    {
        return poll_impl( false, now_mono_ns );
    }
}  // namespace sys
