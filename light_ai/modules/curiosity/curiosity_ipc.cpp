// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_ipc.cpp
// AF_UNIX SOCK_SEQPACKET framing (CurioHeader + CRC32C), SO_PEERCRED auth, and fetch pipeline.

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <utility>

#include "core/ssrf_ip_check.hpp"
#include "curiosity_ipc.hpp"
#include "html_sanitizer.hpp"

namespace light_ai::curiosity
{
    namespace
    {
        uint64_t monotonic_ns_now() noexcept
        {
            const auto now = std::chrono::steady_clock::now().time_since_epoch();
            return static_cast<uint64_t>( std::chrono::duration_cast<std::chrono::nanoseconds>( now ).count() );
        }

        bool is_redirect_status( const uint32_t status ) noexcept
        {
            return status == 301u || status == 302u || status == 303u || status == 307u || status == 308u;
        }

        Status encode_rejected_frame(
            const uint64_t req_id,
            const uint64_t topic_hash,
            const uint32_t reject_code,
            const uint32_t http_status,
            std::vector<uint8_t>& out_frame ) noexcept
        {
            ipc::CurioRespRejected body{};
            body.topic_hash = topic_hash;
            body.reject_code = reject_code;
            body.http_status = http_status;
            return encode_curio_frame( ipc::CurioMsgType::RespRejected, req_id, 0u, &body, sizeof( body ), out_frame );
        }

        Status encode_clean_text_frame(
            const uint64_t req_id,
            const uint64_t topic_hash,
            const uint32_t http_status,
            const uint32_t raw_bytes_read,
            const uint32_t redirect_hops,
            const std::string_view final_url,
            const SanitizedTextResult& sanitized,
            std::vector<uint8_t>& out_frame ) noexcept
        {
            const std::size_t body_len = sizeof( ipc::CurioRespCleanTextHeader ) + final_url.size() + sanitized.clean_text.size();
            if ( body_len > ipc::kCurioMaxPayloadBytes || final_url.size() > 65535u || sanitized.clean_text.size() > 65535u )
            {
                return encode_rejected_frame( req_id, topic_hash, kRejectSizeExceeded, http_status, out_frame );
            }
            ipc::CurioRespCleanTextHeader hdr{};
            hdr.topic_hash = topic_hash;
            hdr.http_status = http_status;
            hdr.raw_bytes_read = raw_bytes_read;
            hdr.final_url_bytes = static_cast<uint16_t>( final_url.size() );
            hdr.clean_text_bytes = static_cast<uint16_t>( sanitized.clean_text.size() );
            hdr.redirect_hops = redirect_hops;

            std::vector<uint8_t> payload( body_len );
            std::memcpy( payload.data(), &hdr, sizeof( hdr ) );
            std::memcpy( payload.data() + sizeof( hdr ), final_url.data(), final_url.size() );
            std::memcpy(
                payload.data() + sizeof( hdr ) + final_url.size(),
                sanitized.clean_text.data(),
                sanitized.clean_text.size() );

            const uint32_t flags = sanitized.truncated ? 4u : 0u;
            return encode_curio_frame(
                ipc::CurioMsgType::RespCleanText,
                req_id,
                flags,
                payload.data(),
                payload.size(),
                out_frame );
        }

        bool sockaddr_is_public_and_format( const sockaddr* const sa, std::string& out_ip ) noexcept
        {
            if ( sa == nullptr )
            {
                return false;
            }
            if ( sa->sa_family == AF_INET )
            {
                sockaddr_in sin{};
                std::memcpy( &sin, sa, sizeof( sin ) );
                if ( !core::is_public_ipv4_host_order( ntohl( sin.sin_addr.s_addr ) ) )
                {
                    return false;
                }
                std::array<char, INET_ADDRSTRLEN> buf{};
                if ( ::inet_ntop( AF_INET, &sin.sin_addr, buf.data(), buf.size() ) == nullptr )
                {
                    return false;
                }
                out_ip.assign( buf.data() );
                return true;
            }
            if ( sa->sa_family == AF_INET6 )
            {
                sockaddr_in6 sin6{};
                std::memcpy( &sin6, sa, sizeof( sin6 ) );
                uint8_t bytes[16]{};
                std::memcpy( bytes, sin6.sin6_addr.s6_addr, sizeof( bytes ) );
                if ( !core::is_public_ipv6_bytes( bytes ) )
                {
                    return false;
                }
                std::array<char, INET6_ADDRSTRLEN> buf{};
                if ( ::inet_ntop( AF_INET6, &sin6.sin6_addr, buf.data(), buf.size() ) == nullptr )
                {
                    return false;
                }
                out_ip.assign( buf.data() );
                return true;
            }
            return false;
        }

        Status resolve_and_validate_public_host(
            const std::string_view host,
            const uint16_t port,
            std::string& out_ip ) noexcept
        {
            if ( host.empty() || host.size() > core::kCuriosityMaxHostBytes || port == 0u )
            {
                return make_status( Errc::Invalid, "curiosity_resolve_invalid_arg" );
            }
            std::array<char, core::kCuriosityMaxHostBytes + 1u> host_buf{};
            std::copy( host.begin(), host.end(), host_buf.begin() );

            std::array<char, 8u> port_buf{};
            const auto [p_end, p_ec] = std::to_chars( port_buf.data(), port_buf.data() + port_buf.size() - 1u, port );
            if ( p_ec != std::errc{} )
            {
                return make_status( Errc::Invalid, "curiosity_resolve_port_format_failed" );
            }
            *p_end = '\0';

            addrinfo hints{};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo* res = nullptr;
            if ( ::getaddrinfo( host_buf.data(), port_buf.data(), &hints, &res ) != 0 || res == nullptr )
            {
                return make_status( Errc::Failed, "curiosity_dns_resolve_failed" );
            }
            std::string first_ip;
            bool all_public = true;
            for ( const addrinfo* cur = res; cur != nullptr; cur = cur->ai_next )
            {
                std::string candidate;
                if ( !sockaddr_is_public_and_format( cur->ai_addr, candidate ) )
                {
                    all_public = false;
                    break;
                }
                if ( first_ip.empty() )
                {
                    first_ip = std::move( candidate );
                }
            }
            ::freeaddrinfo( res );
            if ( !all_public || first_ip.empty() )
            {
                return make_status( Errc::Failed, "curiosity_ssrf_non_public_ip_blocked" );
            }
            out_ip = std::move( first_ip );
            return Status{};
        }

        Status validate_hop_url_and_pin(
            const CuriosityWorkerConfig& cfg,
            const std::string_view url,
            core::ParsedCuriosityUrl& out_parsed,
            std::string& out_pinned_ip,
            uint32_t& out_reject_code ) noexcept
        {
            const Status parse_st = core::parse_curiosity_https_url( url, out_parsed );
            if ( !parse_st.ok() )
            {
                out_reject_code = kRejectAllowlistDenied;
                return parse_st;
            }
            if ( !is_host_allowlisted( out_parsed.host, cfg.allowlist ) )
            {
                out_reject_code = kRejectAllowlistDenied;
                return make_status( Errc::Failed, "curiosity_host_not_allowlisted" );
            }
            if ( cfg.skip_dns_for_test )
            {
                out_pinned_ip = "93.184.216.34";
                return Status{};
            }
            const Status dns_st = resolve_and_validate_public_host( out_parsed.host, out_parsed.port, out_pinned_ip );
            if ( !dns_st.ok() )
            {
                out_reject_code = kRejectSsrfBlocked;
                return dns_st;
            }
            return Status{};
        }
    }  // namespace

    Status encode_curio_frame(
        const ipc::CurioMsgType msg_type,
        const uint64_t req_id,
        const uint32_t flags,
        const void* const payload,
        const std::size_t payload_len,
        std::vector<uint8_t>& out_frame ) noexcept
    {
        if ( payload_len > ipc::kCurioMaxPayloadBytes || ( payload_len > 0u && payload == nullptr ) )
        {
            return make_status( Errc::Invalid, "curiosity_frame_payload_invalid" );
        }
        ipc::CurioHeader hdr{};
        hdr.magic = ipc::kCurioMagic;
        hdr.version = kCurioProtocolVersion;
        hdr.msg_type = static_cast<uint16_t>( msg_type );
        hdr.req_id = req_id;
        hdr.payload_len = static_cast<uint32_t>( payload_len );
        hdr.flags = flags;
        hdr.crc32c = ipc::curio_header_crc32c( hdr, payload, payload_len );
        hdr.reserved = 0u;

        std::vector<uint8_t> frame( sizeof( hdr ) + payload_len );
        std::memcpy( frame.data(), &hdr, sizeof( hdr ) );
        if ( payload_len > 0u )
        {
            std::memcpy( frame.data() + sizeof( hdr ), payload, payload_len );
        }
        out_frame = std::move( frame );
        return Status{};
    }

    Status decode_curio_frame(
        const uint8_t* const frame_bytes,
        const std::size_t frame_len,
        ipc::CurioHeader& out_hdr,
        const uint8_t*& out_payload ) noexcept
    {
        if ( frame_bytes == nullptr || frame_len < sizeof( ipc::CurioHeader ) || frame_len > kCurioMaxFrameBytes )
        {
            return make_status( Errc::Invalid, "curiosity_frame_size_invalid" );
        }
        ipc::CurioHeader hdr{};
        std::memcpy( &hdr, frame_bytes, sizeof( hdr ) );
        if ( hdr.magic != ipc::kCurioMagic || hdr.version != kCurioProtocolVersion )
        {
            return make_status( Errc::Invalid, "curiosity_frame_magic_or_version_invalid" );
        }
        if ( hdr.payload_len > ipc::kCurioMaxPayloadBytes ||
             frame_len != sizeof( ipc::CurioHeader ) + static_cast<std::size_t>( hdr.payload_len ) )
        {
            return make_status( Errc::Invalid, "curiosity_frame_length_mismatch" );
        }
        const uint8_t* const payload_ptr = ( hdr.payload_len > 0u ) ? ( frame_bytes + sizeof( hdr ) ) : nullptr;
        const uint32_t computed_crc = ipc::curio_header_crc32c( hdr, payload_ptr, hdr.payload_len );
        if ( computed_crc != hdr.crc32c )
        {
            return make_status( Errc::Failed, "curiosity_frame_crc_mismatch" );
        }
        out_hdr = hdr;
        out_payload = payload_ptr;
        return Status{};
    }

    Status verify_peer_credentials( const int sock_fd, const PeerAuthPolicy& policy ) noexcept
    {
        if ( sock_fd < 0 )
        {
            return make_status( Errc::Invalid, "curiosity_peercred_bad_fd" );
        }
        ucred cred{};
        socklen_t cred_len = sizeof( cred );
        if ( ::getsockopt( sock_fd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len ) != 0 || cred_len != sizeof( cred ) )
        {
            return errno_status( Errc::Lost, "curiosity_peercred_getsockopt_failed", errno );
        }
        if ( policy.check_uid && cred.uid != policy.expected_uid )
        {
            return make_status( Errc::Failed, "curiosity_peercred_uid_denied" );
        }
        if ( policy.check_gid && cred.gid != policy.expected_gid )
        {
            return make_status( Errc::Failed, "curiosity_peercred_gid_denied" );
        }
        return Status{};
    }

    namespace
    {
        Status finalize_clean_response(
            const CuriosityWorkerConfig& cfg,
            const uint64_t req_id,
            const ipc::CurioCmdFetchQuery& cmd,
            const uint32_t hop,
            const std::string_view final_url,
            const HttpFetchReply& reply,
            std::vector<uint8_t>& out_resp_frame ) noexcept
        {
            const uint32_t capped =
                std::min( std::min( cmd.max_clean_chars, cfg.allowlist.max_clean_chars ), kCuriosityHardMaxCleanChars );
            const uint32_t max_chars = ( capped == 0u ) ? 1u : capped;
            SanitizedTextResult sanitized{};
            const Status san_st = sanitize_html_to_clean_text( reply.body, max_chars, sanitized );
            if ( !san_st.ok() )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, kRejectSizeExceeded, reply.http_status, out_resp_frame );
            }
            return encode_clean_text_frame(
                req_id,
                cmd.topic_hash,
                reply.http_status,
                static_cast<uint32_t>( reply.body.size() ),
                hop,
                final_url,
                sanitized,
                out_resp_frame );
        }

        Status execute_single_fetch_hop(
            const CuriosityWorkerConfig& cfg,
            const uint64_t req_id,
            const ipc::CurioCmdFetchQuery& cmd,
            const uint32_t hop,
            const uint32_t max_hops,
            std::string& current_url,
            const std::atomic<bool>& abort_flag,
            bool& out_redirected,
            std::vector<uint8_t>& out_resp_frame ) noexcept
        {
            out_redirected = false;
            core::ParsedCuriosityUrl parsed{};
            std::string pinned_ip;
            uint32_t reject_code = kRejectAllowlistDenied;
            if ( !validate_hop_url_and_pin( cfg, current_url, parsed, pinned_ip, reject_code ).ok() )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, reject_code, 0u, out_resp_frame );
            }
            if ( cfg.fetch_fn == nullptr )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, kRejectTimeout, 0u, out_resp_frame );
            }
            HttpFetchReply reply{};
            const Status fetch_st = cfg.fetch_fn(
                cfg.fetch_ctx,
                parsed.host,
                pinned_ip,
                parsed.port,
                parsed.path_query,
                cfg.allowlist.max_raw_bytes,
                cfg.allowlist.request_timeout_ms,
                abort_flag,
                reply );
            if ( reply.aborted || abort_flag.load( std::memory_order_acquire ) )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, kRejectAborted, reply.http_status, out_resp_frame );
            }
            if ( reply.size_exceeded || reply.body.size() > cfg.allowlist.max_raw_bytes )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, kRejectSizeExceeded, reply.http_status, out_resp_frame );
            }
            if ( reply.timed_out || !fetch_st.ok() )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, kRejectTimeout, reply.http_status, out_resp_frame );
            }
            if ( is_redirect_status( reply.http_status ) )
            {
                core::ParsedCuriosityUrl next_url{};
                if ( hop == max_hops || reply.location_header.empty() ||
                     !core::resolve_curiosity_redirect_url( parsed, reply.location_header, next_url ).ok() )
                {
                    return encode_rejected_frame(
                        req_id,
                        cmd.topic_hash,
                        kRejectAllowlistDenied,
                        reply.http_status,
                        out_resp_frame );
                }
                current_url = "https://" + next_url.host + next_url.path_query;
                out_redirected = true;
                return Status{};
            }
            const std::string canonical_final_url = "https://" + parsed.host + parsed.path_query;
            return finalize_clean_response( cfg, req_id, cmd, hop, canonical_final_url, reply, out_resp_frame );
        }

        enum class RecvOutcome : uint8_t
        {
            Frame,
            Retry,
            Truncated,
            Closed
        };

        RecvOutcome recv_seqpacket_frame(
            const int client_fd,
            std::vector<uint8_t>& recv_buf,
            std::size_t& out_len ) noexcept
        {
            out_len = 0u;
            iovec iov{};
            iov.iov_base = recv_buf.data();
            iov.iov_len = recv_buf.size();
            msghdr msg{};
            msg.msg_iov = &iov;
            msg.msg_iovlen = 1u;
            const ssize_t nread = ::recvmsg( client_fd, &msg, MSG_DONTWAIT );
            if ( nread <= 0 )
            {
                if ( nread < 0 && ( errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ) )
                {
                    return RecvOutcome::Retry;
                }
                return RecvOutcome::Closed;
            }
            if ( ( msg.msg_flags & ( MSG_TRUNC | MSG_CTRUNC ) ) != 0 )
            {
                return RecvOutcome::Truncated;
            }
            out_len = static_cast<std::size_t>( nread );
            return RecvOutcome::Frame;
        }
    }  // namespace

    Status handle_fetch_query_request(
        const CuriosityWorkerConfig& cfg,
        const uint64_t req_id,
        const ipc::CurioCmdFetchQuery& cmd,
        const std::string_view url,
        const std::atomic<bool>& abort_flag,
        std::vector<uint8_t>& out_resp_frame ) noexcept
    {
        if ( abort_flag.load( std::memory_order_acquire ) )
        {
            return encode_rejected_frame( req_id, cmd.topic_hash, kRejectAborted, 0u, out_resp_frame );
        }
        std::string current_url( url );
        const uint32_t max_hops = std::min( cfg.allowlist.max_redirect_hops, kCuriosityHardMaxRedirects );
        for ( uint32_t hop = 0u; hop <= max_hops; ++hop )
        {
            if ( abort_flag.load( std::memory_order_acquire ) )
            {
                return encode_rejected_frame( req_id, cmd.topic_hash, kRejectAborted, 0u, out_resp_frame );
            }
            bool redirected = false;
            const Status hop_st = execute_single_fetch_hop(
                cfg,
                req_id,
                cmd,
                hop,
                max_hops,
                current_url,
                abort_flag,
                redirected,
                out_resp_frame );
            if ( !hop_st.ok() || !redirected )
            {
                return hop_st;
            }
        }
        return encode_rejected_frame( req_id, cmd.topic_hash, kRejectAllowlistDenied, 0u, out_resp_frame );
    }

    CuriosityServer::CuriosityServer( CuriosityWorkerConfig cfg, const Log& log ) noexcept
        : cfg_( std::move( cfg ) ), log_( log )
    {
    }

    CuriosityServer::~CuriosityServer() noexcept
    {
        stop_worker();
        close_socket();
    }

    void CuriosityServer::start_worker() noexcept
    {
        if ( worker_started_ )
        {
            return;
        }
        worker_shutdown_ = false;
        fetch_busy_ = false;
        fetch_worker_ = std::thread( &CuriosityServer::worker_loop, this );
        worker_started_ = true;
    }

    void CuriosityServer::stop_worker() noexcept
    {
        if ( !worker_started_ )
        {
            return;
        }
        {
            const std::lock_guard<std::mutex> lock( fetch_mu_ );
            worker_shutdown_ = true;
            abort_flag_.store( true, std::memory_order_release );
        }
        fetch_cv_.notify_one();
        if ( fetch_worker_.joinable() )
        {
            fetch_worker_.join();
        }
        worker_started_ = false;
    }

    void CuriosityServer::abort_and_wait_idle() noexcept
    {
        std::unique_lock<std::mutex> lock( fetch_mu_ );
        abort_epoch_.fetch_add( 1u, std::memory_order_acq_rel );
        abort_flag_.store( true, std::memory_order_release );
        idle_cv_.wait( lock, [this]() noexcept { return !fetch_busy_; } );
    }

    void CuriosityServer::worker_loop() noexcept
    {
        for ( bool running = true; running; )
        {
            int client_fd = -1;
            uint64_t req_id = 0u;
            ipc::CurioCmdFetchQuery cmd{};
            std::string url;
            {
                std::unique_lock<std::mutex> lock( fetch_mu_ );
                fetch_cv_.wait( lock, [this]() noexcept { return worker_shutdown_ || fetch_busy_; } );
                if ( worker_shutdown_ && !fetch_busy_ )
                {
                    running = false;
                    continue;
                }
                client_fd = pending_client_fd_;
                req_id = pending_req_id_;
                cmd = pending_cmd_;
                url = std::move( pending_url_ );
            }

            std::vector<uint8_t> resp;
            if ( handle_fetch_query_request( cfg_, req_id, cmd, url, abort_flag_, resp ).ok() )
            {
                send_frame( client_fd, resp );
            }
            active_requests_.fetch_sub( 1u, std::memory_order_acq_rel );
            {
                const std::lock_guard<std::mutex> lock( fetch_mu_ );
                fetch_busy_ = false;
                pending_client_fd_ = -1;
            }
            idle_cv_.notify_all();
        }
    }

    void CuriosityServer::close_socket() noexcept
    {
        listen_fd_.reset();
        if ( owns_socket_path_ && !cfg_.socket_path.empty() )
        {
            (void)::unlink( cfg_.socket_path.c_str() );
            owns_socket_path_ = false;
        }
    }

    Status CuriosityServer::start( const int inherited_listen_fd ) noexcept
    {
        close_socket();
        if ( inherited_listen_fd >= 0 )
        {
            listen_fd_.reset( inherited_listen_fd );
            return Status{};
        }
        if ( cfg_.socket_path.empty() || cfg_.socket_path.size() >= sizeof( sockaddr_un::sun_path ) )
        {
            return make_status( Errc::Invalid, "curiosity_socket_path_invalid" );
        }
        platform::UniqueFd fd( ::socket( AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 ) );
        if ( !fd.valid() )
        {
            return errno_status( Errc::Lost, "curiosity_socket_create_failed", errno );
        }
        (void)::unlink( cfg_.socket_path.c_str() );
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy( addr.sun_path, cfg_.socket_path.data(), cfg_.socket_path.size() );
        const mode_t prev_umask = ::umask( 0117 );
        const int bind_rc = ::bind( fd.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) );
        const int bind_err = errno;
        (void)::umask( prev_umask );
        if ( bind_rc != 0 )
        {
            return errno_status( Errc::Lost, "curiosity_socket_bind_failed", bind_err );
        }
        if ( ::chmod( cfg_.socket_path.c_str(), S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP ) != 0 )
        {
            (void)::unlink( cfg_.socket_path.c_str() );
            return errno_status( Errc::Lost, "curiosity_socket_chmod_failed", errno );
        }
        if ( ::listen( fd.get(), 4 ) != 0 )
        {
            (void)::unlink( cfg_.socket_path.c_str() );
            return errno_status( Errc::Lost, "curiosity_socket_listen_failed", errno );
        }
        listen_fd_ = std::move( fd );
        owns_socket_path_ = true;
        return Status{};
    }

    void CuriosityServer::send_frame( const int client_fd, const std::vector<uint8_t>& frame ) noexcept
    {
        if ( client_fd < 0 || frame.empty() )
        {
            return;
        }
        const std::lock_guard<std::mutex> lock( send_mu_ );
        const ssize_t nsent = ::send( client_fd, frame.data(), frame.size(), MSG_NOSIGNAL | MSG_DONTWAIT );
        if ( nsent < 0 && errno != EAGAIN && errno != EWOULDBLOCK )
        {
            log_.warn() << "curiosity: send_frame failed: " << ErrnoText{ errno };
        }
    }

    void CuriosityServer::enqueue_fetch(
        const int client_fd,
        const uint64_t req_id,
        const ipc::CurioCmdFetchQuery& cmd,
        const std::string_view url ) noexcept
    {
        {
            const std::lock_guard<std::mutex> lock( fetch_mu_ );
            if ( fetch_busy_ )
            {
                std::vector<uint8_t> busy_resp;
                if ( encode_rejected_frame( req_id, cmd.topic_hash, kRejectAborted, 0u, busy_resp ).ok() )
                {
                    send_frame( client_fd, busy_resp );
                }
                return;
            }
            abort_flag_.store( false, std::memory_order_release );
            fetch_busy_ = true;
            pending_client_fd_ = client_fd;
            pending_req_id_ = req_id;
            pending_cmd_ = cmd;
            pending_url_.assign( url );
            active_requests_.fetch_add( 1u, std::memory_order_acq_rel );
        }
        fetch_cv_.notify_one();
    }

    void CuriosityServer::dispatch_frame( const int client_fd, const uint8_t* const frame, const std::size_t len ) noexcept
    {
        ipc::CurioHeader hdr{};
        const uint8_t* payload = nullptr;
        if ( !decode_curio_frame( frame, len, hdr, payload ).ok() )
        {
            log_.warn() << "curiosity: dropped malformed or CRC-invalid frame";
            return;
        }
        const auto msg_type = static_cast<ipc::CurioMsgType>( hdr.msg_type );
        if ( msg_type == ipc::CurioMsgType::CmdPing )
        {
            if ( hdr.payload_len != 0u && hdr.payload_len != sizeof( ipc::CurioPingPong ) )
            {
                return;
            }
            ipc::CurioPingPong pong{};
            pong.ts_mono_ns = monotonic_ns_now();
            pong.worker_rss_kib = 0u;
            pong.active_requests = active_requests_.load( std::memory_order_acquire );
            std::vector<uint8_t> resp;
            if ( encode_curio_frame( ipc::CurioMsgType::RespPong, hdr.req_id, 0u, &pong, sizeof( pong ), resp ).ok() )
            {
                send_frame( client_fd, resp );
            }
            return;
        }
        if ( msg_type == ipc::CurioMsgType::CmdAbortAll )
        {
            if ( hdr.payload_len != 0u && hdr.payload_len != sizeof( ipc::CurioCmdAbortAll ) )
            {
                return;
            }
            const std::lock_guard<std::mutex> lock( fetch_mu_ );
            abort_epoch_.fetch_add( 1u, std::memory_order_acq_rel );
            abort_flag_.store( true, std::memory_order_release );
            return;
        }
        if ( msg_type == ipc::CurioMsgType::CmdFetchQuery && hdr.payload_len >= sizeof( ipc::CurioCmdFetchQuery ) )
        {
            ipc::CurioCmdFetchQuery cmd{};
            std::memcpy( &cmd, payload, sizeof( cmd ) );
            const std::size_t expected_len =
                sizeof( cmd ) + static_cast<std::size_t>( cmd.url_bytes ) + static_cast<std::size_t>( cmd.query_bytes );
            if ( expected_len != hdr.payload_len )
            {
                return;
            }
            const std::string_view url( reinterpret_cast<const char*>( payload + sizeof( cmd ) ), cmd.url_bytes );
            enqueue_fetch( client_fd, hdr.req_id, cmd, url );
        }
    }

    void CuriosityServer::handle_client_connection( const int client_fd, const StopFlag& stop ) noexcept
    {
        if ( !verify_peer_credentials( client_fd, cfg_.peer_auth ).ok() )
        {
            log_.warn() << "curiosity: rejected peer with unauthorized SO_PEERCRED";
            return;
        }
        std::vector<uint8_t> recv_buf( kCurioMaxFrameBytes );
        while ( !stop.requested() )
        {
            pollfd pfd{};
            pfd.fd = client_fd;
            pfd.events = POLLIN;
            const int prc = ::poll( &pfd, 1u, 50 );
            if ( prc == 0 || ( prc < 0 && errno == EINTR ) )
            {
                continue;
            }
            if ( prc < 0 )
            {
                break;
            }
            std::size_t frame_len = 0u;
            const RecvOutcome outcome = recv_seqpacket_frame( client_fd, recv_buf, frame_len );
            if ( outcome == RecvOutcome::Closed )
            {
                break;
            }
            if ( outcome == RecvOutcome::Truncated )
            {
                log_.warn() << "curiosity: dropped truncated SEQPACKET frame";
                continue;
            }
            if ( outcome == RecvOutcome::Frame )
            {
                dispatch_frame( client_fd, recv_buf.data(), frame_len );
            }
        }
        abort_and_wait_idle();
    }

    Status CuriosityServer::run( const StopFlag& stop ) noexcept
    {
        if ( !listen_fd_.valid() )
        {
            return make_status( Errc::Invalid, "curiosity_server_not_started" );
        }
        start_worker();
        while ( !stop.requested() )
        {
            pollfd pfd{};
            pfd.fd = listen_fd_.get();
            pfd.events = POLLIN;
            const int prc = ::poll( &pfd, 1u, 50 );
            if ( prc == 0 || ( prc < 0 && errno == EINTR ) )
            {
                continue;
            }
            if ( prc < 0 )
            {
                stop_worker();
                return errno_status( Errc::Lost, "curiosity_server_poll_failed", errno );
            }
            const platform::UniqueFd client_fd( ::accept4( listen_fd_.get(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC ) );
            if ( !client_fd.valid() )
            {
                continue;
            }
            handle_client_connection( client_fd.get(), stop );
        }
        stop_worker();
        return Status{};
    }
}  // namespace light_ai::curiosity
