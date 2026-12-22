// SPDX-License-Identifier: MIT
// src/audio/curiosity_client.cpp
// Non-blocking AF_UNIX SOCK_SEQPACKET client for light-ai-voice -> light-ai-curiosity.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "audio/curiosity_client.hpp"

namespace light_ai::audio
{
    namespace
    {
        constexpr uint16_t kCurioProtoVersion = 1u;
        constexpr std::size_t kAbortFrameBytes = sizeof( ipc::CurioHeader ) + sizeof( ipc::CurioCmdAbortAll );
        constexpr std::size_t kPingFrameBytes = sizeof( ipc::CurioHeader ) + sizeof( ipc::CurioPingPong );
        constexpr uint32_t kConnectMaxAttempts = 3u;
        constexpr int kConnectPollMs = 2;
        constexpr uint32_t kSyscallEintrMaxRetries = 4u;

        int64_t now_mono_ms() noexcept
        {
            timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
                return 0;
            return static_cast<int64_t>( ts.tv_sec ) * 1000 + static_cast<int64_t>( ts.tv_nsec / 1000000L );
        }

        void encode_curio_frame( const ipc::CurioMsgType msg_type,
                                 const uint64_t req_id,
                                 const void* const payload,
                                 const uint32_t payload_len,
                                 uint8_t* const out_buf ) noexcept
        {
            ipc::CurioHeader hdr {};
            hdr.magic = ipc::kCurioMagic;
            hdr.version = kCurioProtoVersion;
            hdr.msg_type = static_cast<uint16_t>( msg_type );
            hdr.req_id = req_id;
            hdr.payload_len = payload_len;
            hdr.flags = 0u;
            hdr.reserved = 0u;
            hdr.crc32c = ipc::curio_header_crc32c( hdr, payload, payload_len );
            std::memcpy( out_buf, &hdr, sizeof( hdr ) );
            if ( payload_len > 0u && payload != nullptr )
                std::memcpy( out_buf + sizeof( hdr ), payload, payload_len );
        }

        int poll_eintr_deadline( const int fd, const short events, const int timeout_ms ) noexcept
        {
            pollfd pfd {};
            pfd.fd = fd;
            pfd.events = events;
            const int bounded_ms = std::max( 0, timeout_ms );
            const int64_t deadline_ms = now_mono_ms() + static_cast<int64_t>( bounded_ms );
            for ( uint32_t attempt = 0u; attempt < kSyscallEintrMaxRetries; ++attempt )
            {
                const int64_t rem = std::max<int64_t>( 0, deadline_ms - now_mono_ms() );
                const int wait_ms = static_cast<int>( std::min<int64_t>( rem, static_cast<int64_t>( bounded_ms ) ) );
                const int prc = ::poll( &pfd, 1u, wait_ms );
                if ( prc >= 0 )
                    return ( prc > 0 && ( pfd.revents & events ) != 0 ) ? 1 : 0;
                if ( errno != EINTR )
                    return -1;
                if ( now_mono_ms() >= deadline_ms )
                    return 0;
            }
            return -1;
        }

        bool finish_inprogress_connect( const int fd ) noexcept
        {
            if ( poll_eintr_deadline( fd, POLLOUT, kConnectPollMs ) <= 0 )
                return false;
            int so_err = 0;
            socklen_t so_len = sizeof( so_err );
            if ( ::getsockopt( fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len ) != 0 )
                return false;
            return so_err == 0;
        }

        ssize_t send_eintr_safe( const int fd, const uint8_t* const data, const std::size_t len ) noexcept
        {
            for ( uint32_t attempt = 0u; attempt < kSyscallEintrMaxRetries; ++attempt )
            {
                const ssize_t rc = ::send( fd, data, len, MSG_NOSIGNAL | MSG_DONTWAIT );
                if ( rc >= 0 || errno != EINTR )
                    return rc;
            }
            return -1;
        }

        ssize_t recv_eintr_safe( const int fd, uint8_t* const data, const std::size_t len ) noexcept
        {
            for ( uint32_t attempt = 0u; attempt < kSyscallEintrMaxRetries; ++attempt )
            {
                const ssize_t rc = ::recv( fd, data, len, MSG_DONTWAIT | MSG_TRUNC );
                if ( rc >= 0 || errno != EINTR )
                    return rc;
            }
            return -1;
        }
    }  // namespace

    bool CuriosityClient::configure( const std::string_view sock_path ) noexcept
    {
        if ( sock_path.empty() || sock_path.size() >= sizeof( sockaddr_un::sun_path ) ||
             sock_path.size() >= sock_path_.size() || sock_path.find( '\0' ) != std::string_view::npos )
        {
            return false;
        }
        std::copy_n( sock_path.data(), sock_path.size(), sock_path_.data() );
        sock_path_[sock_path.size()] = '\0';
        configured_ = true;
        return true;
    }

    int CuriosityClient::connect_nonblock() const noexcept
    {
        if ( !configured_ || sock_path_[0] == '\0' )
            return -1;

        sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        const std::size_t plen = std::min( std::strlen( sock_path_.data() ), sizeof( addr.sun_path ) - 1u );
        std::memcpy( addr.sun_path, sock_path_.data(), plen );
        addr.sun_path[plen] = '\0';

        for ( uint32_t attempt = 0u; attempt < kConnectMaxAttempts; ++attempt )
        {
            const int fd = ::socket( AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 );
            if ( fd < 0 )
                return -1;
            if ( ::connect( fd, reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) == 0 )
                return fd;
            const int err = errno;
            if ( err == EINPROGRESS || err == EINTR )
            {
                if ( finish_inprogress_connect( fd ) )
                    return fd;
                ::close( fd );
                return -1;
            }
            ::close( fd );
            if ( err != EAGAIN )
                return -1;
            static_cast<void>( ::poll( nullptr, 0u, 1 ) );
        }
        return -1;
    }

    bool CuriosityClient::send_abort_all( const uint64_t ts_mono_ns, const CurioAbortReason reason ) noexcept
    {
        const int fd = connect_nonblock();
        if ( fd < 0 )
            return false;

        ipc::CurioCmdAbortAll cmd {};
        cmd.ts_mono_ns = ts_mono_ns;
        cmd.reason_code = static_cast<uint32_t>( reason );
        cmd.pad = 0u;

        std::array<uint8_t, kAbortFrameBytes> frame {};
        encode_curio_frame( ipc::CurioMsgType::CmdAbortAll, next_req_id_++, &cmd, sizeof( cmd ), frame.data() );

        const ssize_t sent = send_eintr_safe( fd, frame.data(), frame.size() );
        ::close( fd );
        if ( sent != static_cast<ssize_t>( frame.size() ) )
            return false;
        ++aborts_sent_;
        return true;
    }

    bool CuriosityClient::ping( const uint64_t ts_mono_ns,
                                ipc::CurioPingPong& out_pong,
                                const int timeout_ms ) noexcept
    {
        const int fd = connect_nonblock();
        if ( fd < 0 )
            return false;

        ipc::CurioPingPong req {};
        req.ts_mono_ns = ts_mono_ns;
        req.worker_rss_kib = 0u;
        req.active_requests = 0u;

        const uint64_t req_id = next_req_id_++;
        std::array<uint8_t, kPingFrameBytes> frame {};
        encode_curio_frame( ipc::CurioMsgType::CmdPing, req_id, &req, sizeof( req ), frame.data() );

        const ssize_t sent = send_eintr_safe( fd, frame.data(), frame.size() );
        if ( sent != static_cast<ssize_t>( frame.size() ) )
        {
            ::close( fd );
            return false;
        }

        if ( poll_eintr_deadline( fd, POLLIN, timeout_ms ) <= 0 )
        {
            ::close( fd );
            return false;
        }

        std::array<uint8_t, kPingFrameBytes> resp {};
        const ssize_t recvd = recv_eintr_safe( fd, resp.data(), resp.size() );
        ::close( fd );
        if ( recvd != static_cast<ssize_t>( resp.size() ) )
            return false;

        ipc::CurioHeader hdr {};
        std::memcpy( &hdr, resp.data(), sizeof( hdr ) );
        const uint8_t* const payload_ptr = resp.data() + sizeof( hdr );
        if ( hdr.magic != ipc::kCurioMagic || hdr.version != kCurioProtoVersion ||
             hdr.msg_type != static_cast<uint16_t>( ipc::CurioMsgType::RespPong ) ||
             hdr.req_id != req_id || hdr.payload_len != sizeof( ipc::CurioPingPong ) ||
             hdr.crc32c != ipc::curio_header_crc32c( hdr, payload_ptr, hdr.payload_len ) )
        {
            return false;
        }

        std::memcpy( &out_pong, payload_ptr, sizeof( out_pong ) );
        return true;
    }
}  // namespace light_ai::audio
