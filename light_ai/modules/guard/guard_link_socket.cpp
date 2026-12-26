// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>

#include "guard_link_socket.hpp"

namespace light_ai::guard
{
    namespace
    {
        constexpr uint32_t kMaxAcceptsPerTick = 8u;
        constexpr std::size_t kMaxRecvBytesPerTick = 2048u;
        constexpr std::size_t kRecvChunkBytes = 256u;

        uint64_t mono_ns_now() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
            {
                return 0ULL;
            }
            return ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000ULL ) + static_cast<uint64_t>( ts.tv_nsec );
        }

        Status remove_stale_socket_if_sock( const char* const path ) noexcept
        {
            struct stat st {};
            if ( ::lstat( path, &st ) != 0 )
            {
                if ( errno == ENOENT )
                {
                    return {};
                }
                return errno_status( Errc::Failed, "guard_link_socket: lstat failed", errno );
            }
            if ( !S_ISSOCK( st.st_mode ) )
            {
                return make_status( Errc::Invalid, "guard_link_socket: existing path is not a socket" );
            }
            if ( ::unlink( path ) != 0 && errno != ENOENT )
            {
                return errno_status( Errc::Failed, "guard_link_socket: unlink stale socket failed", errno );
            }
            return {};
        }

        bool verify_peer_cred( const int client_fd, const uint32_t allowed_uid, const bool enforce_uid ) noexcept
        {
            struct ucred cred {};
            socklen_t len = sizeof( cred );
            if ( ::getsockopt( client_fd, SOL_SOCKET, SO_PEERCRED, &cred, &len ) != 0 || len != sizeof( cred ) )
            {
                return false;
            }
            return is_peer_uid_allowed( static_cast<uint32_t>( cred.uid ), allowed_uid, enforce_uid );
        }
    }  // namespace

    bool is_peer_uid_allowed( const uint32_t peer_uid, const uint32_t allowed_uid, const bool enforce_uid ) noexcept
    {
        if ( !enforce_uid )
        {
            return true;
        }
        return peer_uid == allowed_uid;
    }

    Status GuardLinkSocket::start( const GuardLinkConfig& cfg ) noexcept
    {
        stop();
        if ( cfg.socket_path.empty() || cfg.socket_path.size() >= sizeof( sockaddr_un::sun_path ) ||
             cfg.socket_path.size() >= socket_path_.size() ||
             cfg.socket_path.find( '\0' ) != std::string_view::npos )
        {
            return make_status( Errc::Invalid, "guard_link_socket: invalid socket path" );
        }
        socket_path_.fill( '\0' );
        std::memcpy( socket_path_.data(), cfg.socket_path.data(), cfg.socket_path.size() );

        const Status rm_st = remove_stale_socket_if_sock( socket_path_.data() );
        if ( !rm_st.ok() )
        {
            socket_path_.fill( '\0' );
            return rm_st;
        }

        platform::UniqueFd fd( ::socket( AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 ) );
        if ( !fd.valid() )
        {
            socket_path_.fill( '\0' );
            return errno_status( Errc::Failed, "guard_link_socket: socket creation failed", errno );
        }

        sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::memcpy( addr.sun_path, cfg.socket_path.data(), cfg.socket_path.size() );
        const mode_t prev_umask = ::umask( 0117 );
        const int bind_rc = ::bind( fd.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) );
        const int bind_err = errno;
        static_cast<void>( ::umask( prev_umask ) );
        if ( bind_rc != 0 )
        {
            socket_path_.fill( '\0' );
            return errno_status( Errc::Failed, "guard_link_socket: bind failed", bind_err );
        }
        if ( ::chmod( socket_path_.data(), static_cast<mode_t>( cfg.socket_mode ) ) != 0 )
        {
            const int err = errno;
            static_cast<void>( ::unlink( socket_path_.data() ) );
            socket_path_.fill( '\0' );
            return errno_status( Errc::Failed, "guard_link_socket: chmod failed", err );
        }
        if ( ::listen( fd.get(), 4 ) != 0 )
        {
            const int err = errno;
            static_cast<void>( ::unlink( socket_path_.data() ) );
            socket_path_.fill( '\0' );
            return errno_status( Errc::Failed, "guard_link_socket: listen failed", err );
        }

        listen_fd_ = std::move( fd );
        owns_socket_path_ = true;
        allowed_uid_ = cfg.allowed_uid;
        enforce_uid_ = cfg.enforce_uid;
        line_len_ = 0u;
        rejected_peer_count_ = 0ULL;
        malformed_line_count_ = 0ULL;
        return {};
    }

    void GuardLinkSocket::stop() noexcept
    {
        close_client();
        listen_fd_.reset();
        if ( owns_socket_path_ && socket_path_[0] != '\0' )
        {
            static_cast<void>( ::unlink( socket_path_.data() ) );
            owns_socket_path_ = false;
        }
        socket_path_.fill( '\0' );
    }

    void GuardLinkSocket::close_client() noexcept
    {
        client_fd_.reset();
        line_len_ = 0u;
    }

    bool GuardLinkSocket::accept_pending() noexcept
    {
        if ( !listen_fd_.valid() )
        {
            return false;
        }
        const int raw_fd = ::accept4( listen_fd_.get(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC );
        if ( raw_fd < 0 )
        {
            return errno == EINTR;
        }
        platform::UniqueFd candidate( raw_fd );
        if ( !verify_peer_cred( candidate.get(), allowed_uid_, enforce_uid_ ) )
        {
            ++rejected_peer_count_;
            return true;
        }
        // Single active authorized connection: the prior one was read out by poll_io() before this call.
        close_client();
        client_fd_ = std::move( candidate );
        return true;
    }

    void GuardLinkSocket::process_byte( const char ch,
                                        HostWireSession& session,
                                        const uint64_t rx_mono_ns_override,
                                        GuardLinkPollResult& out ) noexcept
    {
        if ( ch == '\n' )
        {
            // line_len_ < kWireLineMaxBytes: the cap below never lets the payload fill the last byte.
            line_buf_[line_len_] = '\n';
            ++line_len_;
            const std::string_view line( line_buf_.data(), line_len_ );
            const WireAcceptResult res = session.ingest_line( line );
            line_len_ = 0u;
            if ( res.outcome == WireAcceptOutcome::AcceptedHeartbeat )
            {
                out.hb_received = true;
                out.hb_rx_mono_ns = ( rx_mono_ns_override != 0ULL ) ? rx_mono_ns_override : mono_ns_now();
                return;
            }
            if ( res.outcome == WireAcceptOutcome::ProtocolViolationStop )
            {
                ++malformed_line_count_;
                close_client();
            }
            out.stop_requested = true;
            out.stop_reason = res.reason;
            return;
        }
        if ( line_len_ >= ( kWireLineMaxBytes - 1u ) )
        {
            ++malformed_line_count_;
            close_client();
            out.stop_requested = true;
            out.stop_reason = ipc::GuardStopReason::HostHeartbeatLost;
            return;
        }
        line_buf_[line_len_] = ch;
        ++line_len_;
    }

    bool GuardLinkSocket::drain_client( HostWireSession& session,
                                        const uint64_t rx_mono_ns_override,
                                        GuardLinkPollResult& out ) noexcept
    {
        std::size_t total_read = 0u;
        std::array<char, kRecvChunkBytes> chunk {};
        while ( client_fd_.valid() && total_read < kMaxRecvBytesPerTick && !out.stop_requested )
        {
            const std::size_t want = std::min( chunk.size(), kMaxRecvBytesPerTick - total_read );
            const ssize_t n = ::recv( client_fd_.get(), chunk.data(), want, MSG_DONTWAIT );
            if ( n < 0 )
            {
                if ( errno == EINTR )
                {
                    continue;
                }
                if ( errno == EAGAIN || errno == EWOULDBLOCK )
                {
                    return true;
                }
                close_client();
                return true;
            }
            if ( n == 0 )
            {
                close_client();
                return true;
            }
            total_read += static_cast<std::size_t>( n );
            for ( ssize_t i = 0; i < n && client_fd_.valid() && !out.stop_requested; ++i )
            {
                process_byte( chunk[static_cast<std::size_t>( i )], session, rx_mono_ns_override, out );
            }
        }
        return !client_fd_.valid() && !out.stop_requested;
    }

    void GuardLinkSocket::poll_io( HostWireSession& session,
                                   GuardLinkPollResult& out,
                                   const uint64_t rx_mono_ns_override ) noexcept
    {
        out = GuardLinkPollResult {};
        // A client is replaced only after it has been read out, so its pending STOP line is never dropped.
        // While it keeps the per-tick receive budget full, a new connection waits in the listen backlog.
        bool read_out = drain_client( session, rx_mono_ns_override, out );
        for ( uint32_t i = 0u; read_out && i < kMaxAcceptsPerTick && accept_pending(); ++i )
        {
            read_out = drain_client( session, rx_mono_ns_override, out );
        }
        out.client_connected = client_fd_.valid();
    }
}  // namespace light_ai::guard
