// SPDX-License-Identifier: MIT
// modules/telemetry/http_server.cpp

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <strings.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "http_server.hpp"
#include "telemetry_json.hpp"

namespace telemetry
{
    namespace
    {
        constexpr uint64_t kNsPerMs = 1000000ULL;

        uint64_t steady_now_ms() noexcept
        {
            const auto now = std::chrono::steady_clock::now().time_since_epoch();
            return static_cast<uint64_t>( std::chrono::duration_cast<std::chrono::milliseconds>( now ).count() );
        }

        bool is_tchar( const unsigned char c ) noexcept
        {
            if ( ( c >= '0' && c <= '9' ) || ( c >= 'A' && c <= 'Z' ) || ( c >= 'a' && c <= 'z' ) )
            {
                return true;
            }
            constexpr std::string_view extra_tchars = "!#$%&'*+-.^_`|~";
            return extra_tchars.find( static_cast<char>( c ) ) != std::string_view::npos;
        }

        constexpr unsigned char ascii_lower( const unsigned char c ) noexcept
        {
            return ( c >= 'A' && c <= 'Z' ) ? static_cast<unsigned char>( c - 'A' + 'a' ) : c;
        }

        bool iequals_ascii_sv( const std::string_view a, const std::string_view b ) noexcept
        {
            return std::equal( a.begin(), a.end(), b.begin(), b.end(), []( const char ca, const char cb ) noexcept {
                return ascii_lower( static_cast<unsigned char>( ca ) ) == ascii_lower( static_cast<unsigned char>( cb ) );
            } );
        }

        std::string_view trim_ows_sv( const std::string_view s ) noexcept
        {
            constexpr std::string_view ows = " \t";
            const size_t b = s.find_first_not_of( ows );
            if ( b == std::string_view::npos )
            {
                return {};
            }
            const size_t e = s.find_last_not_of( ows );
            return s.substr( b, e - b + 1u );
        }

        bool validate_request_line( const std::string_view line, std::string_view& out_method, std::string_view& out_path ) noexcept
        {
            for ( const char ch : line )
            {
                const unsigned char uc = static_cast<unsigned char>( ch );
                if ( uc < 0x20u || uc == 0x7fu )
                {
                    return false;
                }
            }
            const size_t sp1 = line.find( ' ' );
            if ( sp1 == std::string_view::npos || sp1 == 0u )
            {
                return false;
            }
            const size_t sp2 = line.find( ' ', sp1 + 1u );
            if ( sp2 == std::string_view::npos || line.find( ' ', sp2 + 1u ) != std::string_view::npos )
            {
                return false;
            }
            const std::string_view method = line.substr( 0u, sp1 );
            for ( const char ch : method )
            {
                if ( !is_tchar( static_cast<unsigned char>( ch ) ) )
                {
                    return false;
                }
            }
            const std::string_view target = line.substr( sp1 + 1u, sp2 - ( sp1 + 1u ) );
            if ( target.empty() || target[0] != '/' )
            {
                return false;
            }
            const std::string_view version = line.substr( sp2 + 1u );
            if ( version != "HTTP/1.1" && version != "HTTP/1.0" )
            {
                return false;
            }
            const size_t q = target.find( '?' );
            const std::string_view path = ( q == std::string_view::npos ) ? target : target.substr( 0u, q );
            out_method = method;
            out_path = path;
            return true;
        }

        bool validate_header_chars( const std::string_view name, const std::string_view val ) noexcept
        {
            for ( const char ch : name )
            {
                if ( !is_tchar( static_cast<unsigned char>( ch ) ) )
                {
                    return false;
                }
            }
            for ( const char ch : val )
            {
                const unsigned char uc = static_cast<unsigned char>( ch );
                if ( ( uc < 0x20u && uc != '\t' ) || uc == 0x7fu )
                {
                    return false;
                }
            }
            return true;
        }

        bool validate_single_header( const std::string_view line, bool& saw_content_length, bool& saw_authorization ) noexcept
        {
            if ( line.empty() || line[0] == ' ' || line[0] == '\t' )
            {
                return false;
            }
            if ( line.find( '\r' ) != std::string_view::npos || line.find( '\n' ) != std::string_view::npos ||
                    line.find( '\0' ) != std::string_view::npos )
            {
                return false;
            }
            const size_t colon = line.find( ':' );
            if ( colon == std::string_view::npos || colon == 0u )
            {
                return false;
            }
            const std::string_view name = line.substr( 0u, colon );
            const std::string_view val = line.substr( colon + 1u );
            if ( !validate_header_chars( name, val ) )
            {
                return false;
            }
            if ( iequals_ascii_sv( name, "transfer-encoding" ) )
            {
                return false;
            }
            if ( iequals_ascii_sv( name, "content-length" ) )
            {
                if ( saw_content_length || trim_ows_sv( val ) != "0" )
                {
                    return false;
                }
                saw_content_length = true;
            }
            if ( iequals_ascii_sv( name, "authorization" ) )
            {
                if ( saw_authorization )
                {
                    return false;
                }
                saw_authorization = true;
            }
            return true;
        }

        bool validate_headers( const std::string_view headers ) noexcept
        {
            bool saw_content_length = false;
            bool saw_authorization = false;
            size_t pos = 0u;
            while ( pos < headers.size() )
            {
                const size_t crlf = headers.find( "\r\n", pos );
                const size_t end = ( crlf == std::string_view::npos ) ? headers.size() : crlf;
                const std::string_view line = headers.substr( pos, end - pos );
                pos = ( crlf == std::string_view::npos ) ? headers.size() : ( crlf + 2u );
                if ( !validate_single_header( line, saw_content_length, saw_authorization ) )
                {
                    return false;
                }
            }
            return true;
        }

        // Returns a view into `headers` (zero-copy); empty when absent or not a Bearer credential.
        std::string_view extract_bearer_token( const std::string_view headers ) noexcept
        {
            size_t pos = 0u;
            while ( pos < headers.size() )
            {
                const size_t crlf = headers.find( "\r\n", pos );
                const size_t end = ( crlf == std::string_view::npos ) ? headers.size() : crlf;
                const std::string_view line = headers.substr( pos, end - pos );
                pos = ( crlf == std::string_view::npos ) ? headers.size() : ( crlf + 2u );

                const size_t colon = line.find( ':' );
                if ( colon == std::string_view::npos )
                {
                    continue;
                }
                if ( !iequals_ascii_sv( line.substr( 0u, colon ), "authorization" ) )
                {
                    continue;
                }
                const std::string_view val = trim_ows_sv( line.substr( colon + 1u ) );
                if ( val.size() > 7u && iequals_ascii_sv( val.substr( 0u, 7u ), "bearer " ) )
                {
                    return trim_ows_sv( val.substr( 7u ) );
                }
                return {};
            }
            return {};
        }

        bool set_nonblocking_and_nodelay( const int fd ) noexcept
        {
            const int flags = ::fcntl( fd, F_GETFL, 0 );
            if ( flags < 0 || ::fcntl( fd, F_SETFL, flags | O_NONBLOCK ) != 0 )
            {
                return false;
            }
            const int on = 1;
            static_cast<void>( ::setsockopt( fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof( on ) ) );
            return true;
        }

        int create_and_bind_v4( const in_addr& addr, const uint16_t port, uint16_t& out_port, Status& out_err ) noexcept
        {
            const int fd = ::socket( AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 );
            if ( fd < 0 )
            {
                out_err = Status( Errc::Failed, "socket(AF_INET) failed", Status::Sys::Errno, errno );
                return -1;
            }
            const int on = 1;
            static_cast<void>( ::setsockopt( fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof( on ) ) );

            sockaddr_in sa {};
            sa.sin_family = AF_INET;
            sa.sin_addr = addr;
            sa.sin_port = htons( port );
            if ( ::bind( fd, reinterpret_cast<const sockaddr*>( &sa ), sizeof( sa ) ) != 0 )
            {
                const int err = errno;
                ::close( fd );
                out_err = Status( ( err == EADDRINUSE ) ? Errc::Busy : Errc::Failed, "bind(AF_INET) failed", Status::Sys::Errno, err );
                return -1;
            }
            sockaddr_in bound {};
            socklen_t blen = sizeof( bound );
            if ( ::getsockname( fd, reinterpret_cast<sockaddr*>( &bound ), &blen ) == 0 )
            {
                out_port = ntohs( bound.sin_port );
            }
            return fd;
        }

        int create_and_bind_v6( const in6_addr& addr, const uint16_t port, uint16_t& out_port, Status& out_err ) noexcept
        {
            const int fd = ::socket( AF_INET6, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 );
            if ( fd < 0 )
            {
                out_err = Status( Errc::Failed, "socket(AF_INET6) failed", Status::Sys::Errno, errno );
                return -1;
            }
            const int on = 1;
            static_cast<void>( ::setsockopt( fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof( on ) ) );

            sockaddr_in6 sa {};
            sa.sin6_family = AF_INET6;
            sa.sin6_addr = addr;
            sa.sin6_port = htons( port );
            if ( ::bind( fd, reinterpret_cast<const sockaddr*>( &sa ), sizeof( sa ) ) != 0 )
            {
                const int err = errno;
                ::close( fd );
                out_err = Status( ( err == EADDRINUSE ) ? Errc::Busy : Errc::Failed, "bind(AF_INET6) failed", Status::Sys::Errno, err );
                return -1;
            }
            sockaddr_in6 bound {};
            socklen_t blen = sizeof( bound );
            if ( ::getsockname( fd, reinterpret_cast<sockaddr*>( &bound ), &blen ) == 0 )
            {
                out_port = ntohs( bound.sin6_port );
            }
            return fd;
        }

        constexpr std::string_view kBusyResp =
                "HTTP/1.1 503 Service Unavailable\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
                "Content-Length: 0\r\nConnection: close\r\n\r\n";

        int bind_telemetry_socket( const char* const resolved_host, const uint16_t port, uint16_t& out_port, Status& out_err ) noexcept
        {
            in_addr a4 {};
            if ( ::inet_pton( AF_INET, resolved_host, &a4 ) == 1 )
            {
                return create_and_bind_v4( a4, port, out_port, out_err );
            }
            in6_addr a6 {};
            if ( ::inet_pton( AF_INET6, resolved_host, &a6 ) == 1 )
            {
                return create_and_bind_v6( a6, port, out_port, out_err );
            }
            out_err = Status( Errc::Invalid, "bind_host must be numeric IPv4/IPv6 or localhost" );
            return -1;
        }
    }  // namespace
    TelemetryHttpServer::TelemetryHttpServer(
            TelemetryConfig cfg, std::string expected_token, TelemetryShmReader& shm_reader, const Log& log ) noexcept
      : cfg_( std::move( cfg ) ), shm_reader_( shm_reader ), log_( log )
    {
        // Oversized tokens are not truncated: start() fails closed on expected_token_overflow_.
        expected_token_overflow_ = !expected_token_buf_.assign( expected_token );
        scrub_string( expected_token );
    }

    TelemetryHttpServer::~TelemetryHttpServer()
    {
        close_all();
        ::explicit_bzero( expected_token_buf_.data.data(), expected_token_buf_.data.size() );
        expected_token_buf_.len = 0u;
    }

    Status TelemetryHttpServer::start() noexcept
    {
        close_all();
        const Status cfg_st = validate_telemetry_config_fields( cfg_ );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( expected_token_overflow_ )
        {
            return Status( Errc::Invalid, "expected Bearer token exceeds 4096 bytes" );
        }

        if ( !is_loopback_address( cfg_.bind_host ) && expected_token_buf_.empty() )
        {
            return Status( Errc::Invalid, "non-loopback bind_host requires non-empty Bearer token" );
        }

        const char* const resolved_host = ( cfg_.bind_host == "localhost" ) ? "127.0.0.1" : cfg_.bind_host.c_str();
        Status bind_err;
        const int raw_fd = bind_telemetry_socket( resolved_host, cfg_.port, bound_port_, bind_err );
        if ( raw_fd < 0 )
        {
            return bind_err;
        }
        if ( ::listen( raw_fd, 16 ) != 0 )
        {
            const int err = errno;
            ::close( raw_fd );
            return Status( Errc::Failed, "listen failed", Status::Sys::Errno, err );
        }
        listen_fd_.reset( raw_fd );
        next_sse_ms_ = steady_now_ms() + cfg_.sse_interval_ms;
        return Status();
    }

    uint16_t TelemetryHttpServer::bound_port() const noexcept { return bound_port_; }

    uint32_t TelemetryHttpServer::active_sse_count() const noexcept
    {
        const auto cnt = std::count_if(
                conns_.begin(), conns_.end(), []( const ClientConn& c ) noexcept { return c.fd.valid() && c.is_sse; } );
        return static_cast<uint32_t>( cnt );
    }

    void TelemetryHttpServer::close_conn( ClientConn& conn ) noexcept
    {
        conn.fd.reset();
        conn.rx_buf.scrub_and_clear();
        conn.tx_buf.clear();
        conn.accepted_ms = 0u;
        conn.last_progress_ms = 0u;
        conn.is_sse = false;
        conn.close_after_tx = false;
    }

    void TelemetryHttpServer::close_all() noexcept
    {
        listen_fd_.reset();
        bound_port_ = 0u;
        for ( ClientConn& c : conns_ )
        {
            close_conn( c );
        }
    }

    void TelemetryHttpServer::queue_response( ClientConn& conn, const int code, const std::string_view reason,
            const std::string_view content_type, const std::string_view extra_headers, const std::string_view body, const bool keep_open,
            const uint64_t now_ms ) noexcept
    {
        // Upper bound of the fixed header text (status line, Content-Type, Cache-Control, nosniff, Content-Length, Connection).
        constexpr size_t fixed_overhead = 160u;
        const size_t total = fixed_overhead + reason.size() + content_type.size() + extra_headers.size() + body.size();
        conn.tx_buf.clear();
        if ( conn.tx_buf.remaining() < total )
        {
            close_conn( conn );
            return;
        }
        FixedBuf<kTxBufBytes>& out = conn.tx_buf;
        out.append( "HTTP/1.1 " );
        out.append_int( code );
        out.append_char( ' ' );
        out.append( reason );
        out.append( "\r\nContent-Type: " );
        out.append( content_type );
        out.append( "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n" );
        out.append( extra_headers );
        if ( keep_open )
        {
            out.append( "Connection: keep-alive\r\n\r\n" );
        }
        else
        {
            out.append( "Content-Length: " );
            out.append_uint( body.size() );
            out.append( "\r\nConnection: close\r\n\r\n" );
            out.append( body );
        }
        if ( out.overflow )
        {
            close_conn( conn );
            return;
        }
        conn.close_after_tx = !keep_open;
        conn.last_progress_ms = now_ms;
        static_cast<void>( drain_tx( conn, now_ms ) );
    }

    bool TelemetryHttpServer::drain_tx( ClientConn& conn, const uint64_t now_ms ) noexcept
    {
        while ( !conn.tx_buf.empty() )
        {
            const std::string_view pending = conn.tx_buf.view();
            const ssize_t sent = ::send( conn.fd.get(), pending.data(), pending.size(), MSG_NOSIGNAL );
            if ( sent > 0 )
            {
                conn.tx_buf.consume_prefix( static_cast<size_t>( sent ) );
                conn.last_progress_ms = now_ms;
                continue;
            }
            if ( sent < 0 && errno == EINTR )
            {
                continue;
            }
            if ( sent < 0 && ( errno == EAGAIN || errno == EWOULDBLOCK ) )
            {
                return true;
            }
            close_conn( conn );
            return false;
        }
        conn.tx_buf.clear();
        if ( conn.close_after_tx )
        {
            close_conn( conn );
            return false;
        }
        return true;
    }

    void TelemetryHttpServer::accept_pending( const uint64_t now_ms ) noexcept
    {
        for ( size_t iter = 0u; iter < kMaxConns; ++iter )
        {
            const int cfd = ::accept4( listen_fd_.get(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC );
            if ( cfd < 0 )
            {
                if ( errno == EINTR )
                {
                    continue;
                }
                break;
            }
            if ( !set_nonblocking_and_nodelay( cfd ) )
            {
                ::close( cfd );
                continue;
            }
            auto* const free_slot
                    = std::find_if( conns_.begin(), conns_.end(), []( const ClientConn& c ) noexcept { return !c.fd.valid(); } );
            if ( free_slot != conns_.end() )
            {
                ClientConn& slot = *free_slot;
                slot.fd.reset( cfd );
                slot.rx_buf.scrub_and_clear();
                slot.tx_buf.clear();
                slot.accepted_ms = now_ms;
                slot.last_progress_ms = now_ms;
                slot.is_sse = false;
                slot.close_after_tx = false;
            }
            else
            {
                static_cast<void>( ::send( cfd, kBusyResp.data(), kBusyResp.size(), MSG_NOSIGNAL ) );
                ::close( cfd );
            }
        }
    }

    void TelemetryHttpServer::handle_health_get( ClientConn& conn, const uint64_t now_ms ) noexcept
    {
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        const uint64_t now_mono_ns = now_ms * kNsPerMs;
        const Status st = shm_reader_.read_snapshot( now_mono_ns, snap, attached );
        JsonBuf body;
        if ( !st.ok() )
        {
            const bool unreadable = ( st.code() != Errc::Absent );
            const bool fit = append_health_json_buf( attached, unreadable, 0uLL, false, body );
            if ( unreadable )
            {
                queue_response( conn,
                        503,
                        "Service Unavailable",
                        "application/json",
                        "Retry-After: 1\r\n",
                        fit ? body.view() : std::string_view( "{\"status\":\"stale\",\"reason\":\"stale\"}\n" ),
                        false,
                        now_ms );
                return;
            }
            queue_response( conn,
                    200,
                    "OK",
                    "application/json",
                    {},
                    fit ? body.view() : format_health_json_sv( attached ),
                    false,
                    now_ms );
            return;
        }
        bool stale = false;
        const uint64_t age_ms = compute_snapshot_age_ms( now_mono_ns, snap.ts_mono_ns, stale );
        const bool age_known = ( snap.ts_mono_ns != 0uLL );
        const bool fit = append_health_json_buf( attached, stale, age_ms, age_known, body );
        if ( stale )
        {
            queue_response( conn,
                    503,
                    "Service Unavailable",
                    "application/json",
                    "Retry-After: 1\r\n",
                    fit ? body.view() : std::string_view( "{\"status\":\"stale\",\"reason\":\"stale\"}\n" ),
                    false,
                    now_ms );
            return;
        }
        queue_response( conn, 200, "OK", "application/json", {}, fit ? body.view() : format_health_json_sv( attached ), false, now_ms );
    }

    void TelemetryHttpServer::handle_snapshot_get( ClientConn& conn, const uint64_t now_ms ) noexcept
    {
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        const uint64_t now_mono_ns = now_ms * kNsPerMs;
        const Status st = shm_reader_.read_snapshot( now_mono_ns, snap, attached );
        if ( !st.ok() )
        {
            const bool unreadable = ( st.code() != Errc::Absent );
            const std::string_view err_body = unreadable
                                                  ? std::string_view( "{\"error\":\"stale\",\"reason\":\"stale\"}\n" )
                                                  : std::string_view( "{\"error\":\"shm_unavailable\"}\n" );
            queue_response( conn,
                    503,
                    "Service Unavailable",
                    "application/json",
                    "Retry-After: 1\r\n",
                    err_body,
                    false,
                    now_ms );
            return;
        }
        bool stale = false;
        const uint64_t age_ms = compute_snapshot_age_ms( now_mono_ns, snap.ts_mono_ns, stale );
        const bool age_known = ( snap.ts_mono_ns != 0uLL );
        JsonBuf body;
        if ( stale )
        {
            const bool fit = append_stale_error_json_buf( age_ms, age_known, body );
            queue_response( conn,
                    503,
                    "Service Unavailable",
                    "application/json",
                    "Retry-After: 1\r\n",
                    fit ? body.view() : std::string_view( "{\"error\":\"stale\",\"reason\":\"stale\"}\n" ),
                    false,
                    now_ms );
            return;
        }
        if ( !append_telemetry_json_buf( snap, age_ms, body ) )
        {
            queue_response( conn,
                    503,
                    "Service Unavailable",
                    "application/json",
                    "Retry-After: 1\r\n",
                    "{\"error\":\"shm_unavailable\"}\n",
                    false,
                    now_ms );
            return;
        }
        queue_response( conn, 200, "OK", "application/json", {}, body.view(), false, now_ms );
    }

    void TelemetryHttpServer::dispatch_get( ClientConn& conn, const std::string_view path, const uint64_t now_ms ) noexcept
    {
        if ( path == "/health" )
        {
            handle_health_get( conn, now_ms );
            return;
        }
        if ( path == "/api/v1/snapshot" )
        {
            handle_snapshot_get( conn, now_ms );
            return;
        }
        if ( path == "/api/v1/stream" )
        {
            if ( active_sse_count() >= cfg_.max_sse_clients )
            {
                queue_response( conn,
                        503,
                        "Service Unavailable",
                        "application/json",
                        "Retry-After: 1\r\n",
                        "{\"error\":\"max_sse_clients_reached\"}\n",
                        false,
                        now_ms );
                return;
            }
            conn.is_sse = true;
            queue_response( conn, 200, "OK", "text/event-stream", {}, {}, true, now_ms );
            return;
        }
        queue_response( conn, 404, "Not Found", "application/json", {}, "{\"error\":\"not_found\"}\n", false, now_ms );
    }

    void TelemetryHttpServer::route_request( ClientConn& conn, const std::string_view request, const uint64_t now_ms ) noexcept
    {
        // `request` is the header block without the terminating CRLFCRLF; every view below points into conn.rx_buf.
        const size_t line_end = request.find( "\r\n" );
        const std::string_view req_line = request.substr( 0u, line_end );
        const std::string_view headers = ( line_end == std::string_view::npos ) ? std::string_view {} : request.substr( line_end + 2u );

        std::string_view method;
        std::string_view path;
        if ( !validate_request_line( req_line, method, path ) || !validate_headers( headers ) )
        {
            queue_response( conn, 400, "Bad Request", "application/json", {}, "{\"error\":\"bad_request\"}\n", false, now_ms );
            return;
        }
        if ( method != "GET" )
        {
            queue_response( conn,
                    405,
                    "Method Not Allowed",
                    "application/json",
                    "Allow: GET\r\n",
                    "{\"error\":\"method_not_allowed\"}\n",
                    false,
                    now_ms );
            return;
        }
        if ( !expected_token_buf_.empty() && !constant_time_equals( expected_token_buf_.view(), extract_bearer_token( headers ) ) )
        {
            queue_response( conn,
                    401,
                    "Unauthorized",
                    "application/json",
                    "WWW-Authenticate: Bearer\r\n",
                    "{\"error\":\"unauthorized\"}\n",
                    false,
                    now_ms );
            return;
        }
        dispatch_get( conn, path, now_ms );
    }

    void TelemetryHttpServer::process_request( ClientConn& conn, const uint64_t now_ms ) noexcept
    {
        const std::string_view rx = conn.rx_buf.view();
        const size_t eoh = rx.find( "\r\n\r\n" );
        if ( eoh == std::string_view::npos )
        {
            // Incomplete header block: nothing was consumed, keep accumulating in rx_buf.
            return;
        }
        // Views into rx_buf are not used after route_request(); scrub the request (incl. any Bearer token) afterwards.
        route_request( conn, rx.substr( 0u, eoh ), now_ms );
        conn.rx_buf.scrub_and_clear();
    }

    void TelemetryHttpServer::handle_readable( ClientConn& conn, const uint64_t now_ms ) noexcept
    {
        if ( conn.close_after_tx )
        {
            return;
        }
        std::array<char, 1024> buf {};
        for ( size_t iter = 0u; iter < 8u; ++iter )
        {
            const ssize_t n = ::recv( conn.fd.get(), buf.data(), buf.size(), 0 );
            if ( n > 0 )
            {
                if ( conn.is_sse )
                {
                    continue;
                }
                if ( !conn.rx_buf.append( std::string_view( buf.data(), static_cast<size_t>( n ) ) ) )
                {
                    conn.rx_buf.scrub_and_clear();
                    queue_response( conn,
                            431,
                            "Request Header Fields Too Large",
                            "application/json",
                            {},
                            "{\"error\":\"headers_too_large\"}\n",
                            false,
                            now_ms );
                    break;
                }
                conn.last_progress_ms = now_ms;
                if ( conn.rx_buf.view().find( "\r\n\r\n" ) != std::string_view::npos )
                {
                    process_request( conn, now_ms );
                    break;
                }
                continue;
            }
            if ( n < 0 && errno == EINTR )
            {
                continue;
            }
            if ( n < 0 && ( errno == EAGAIN || errno == EWOULDBLOCK ) )
            {
                break;
            }
            close_conn( conn );
            break;
        }
        // Single exit after the first recv(): the stack chunk may hold request bytes (incl. a Bearer token).
        ::explicit_bzero( buf.data(), buf.size() );
    }

    void TelemetryHttpServer::emit_sse_tick( const uint64_t now_ms ) noexcept
    {
        if ( active_sse_count() == 0u )
        {
            return;
        }
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        const Status st = shm_reader_.read_snapshot( now_ms * kNsPerMs, snap, attached );
        FixedBuf<kTxBufBytes> frame;
        if ( st.ok() )
        {
            // append_telemetry_json_buf() ends with "]}\n"; one more '\n' terminates the SSE event ("]}\n\n").
            bool stale = false;
            const uint64_t age_ms = compute_snapshot_age_ms( now_ms * kNsPerMs, snap.ts_mono_ns, stale );
            const bool age_known = ( snap.ts_mono_ns != 0uLL );
            frame.append( "event: telemetry\ndata: " );
            static_cast<void>( age_known ? append_telemetry_json_buf( snap, age_ms, frame )
                                         : append_telemetry_json_buf( snap, frame ) );
            frame.append_char( '\n' );
        }
        else
        {
            frame.append( ": waiting_shm\n\n" );
        }
        if ( frame.overflow )
        {
            return;
        }

        for ( ClientConn& c : conns_ )
        {
            if ( !c.fd.valid() || !c.is_sse || !c.tx_buf.empty() || c.tx_buf.remaining() < frame.size() )
            {
                continue;
            }
            static_cast<void>( c.tx_buf.append( frame.view() ) );
            c.last_progress_ms = now_ms;
            static_cast<void>( drain_tx( c, now_ms ) );
        }
    }

    void TelemetryHttpServer::handle_client_event( ClientConn& conn, const short rev, const uint64_t now_ms ) noexcept
    {
        if ( ( rev & ( POLLERR | POLLHUP | POLLNVAL ) ) != 0 )
        {
            close_conn( conn );
            return;
        }
        if ( ( rev & POLLOUT ) != 0 && !conn.tx_buf.empty() && !drain_tx( conn, now_ms ) )
        {
            return;
        }
        if ( ( rev & POLLIN ) != 0 )
        {
            handle_readable( conn, now_ms );
        }
    }

    void TelemetryHttpServer::handle_poll_events( const std::array<pollfd, kMaxConns + 2u>& pfds,
            const std::array<size_t, kMaxConns + 2u>& slot_map, const nfds_t nfds, const uint64_t now_ms ) noexcept
    {
        for ( nfds_t p = 1u; p < nfds; ++p )
        {
            const size_t idx = slot_map[p];
            if ( idx >= kMaxConns )
            {
                continue;
            }
            ClientConn& conn = conns_[idx];
            if ( !conn.fd.valid() )
            {
                continue;
            }
            handle_client_event( conn, pfds[p].revents, now_ms );
        }
    }

    void TelemetryHttpServer::evict_timed_out( const uint64_t now_ms ) noexcept
    {
        for ( ClientConn& c : conns_ )
        {
            if ( !c.fd.valid() )
            {
                continue;
            }
            const bool waiting_tx = !c.tx_buf.empty();
            const bool waiting_hdr = ( !c.is_sse && c.tx_buf.empty() && !c.close_after_tx );
            const bool idle_expired = ( waiting_tx || waiting_hdr ) && now_ms >= c.last_progress_ms &&
                    ( now_ms - c.last_progress_ms ) >= cfg_.write_timeout_ms;
            const bool slowloris_expired =
                    waiting_hdr && now_ms >= c.accepted_ms && ( now_ms - c.accepted_ms ) >= cfg_.write_timeout_ms;
            if ( idle_expired || slowloris_expired )
            {
                // No logging on the noexcept step() path: run() reports the eviction delta.
                ++evicted_timeout_count_;
                close_conn( c );
            }
        }
    }

    Status TelemetryHttpServer::step( const uint64_t now_ms, const int poll_timeout_ms, const int wake_fd ) noexcept
    {
        if ( !listen_fd_.valid() )
        {
            return Status( Errc::Invalid, "telemetry server not started" );
        }

        std::array<pollfd, kMaxConns + 2u> pfds {};
        std::array<size_t, kMaxConns + 2u> slot_map {};
        nfds_t nfds = 0u;

        pfds[nfds] = pollfd { listen_fd_.get(), POLLIN, 0 };
        slot_map[nfds] = kMaxConns;
        ++nfds;

        if ( wake_fd >= 0 )
        {
            pfds[nfds] = pollfd { wake_fd, POLLIN, 0 };
            slot_map[nfds] = kMaxConns + 1u;
            ++nfds;
        }

        for ( size_t i = 0u; i < kMaxConns; ++i )
        {
            const ClientConn& c = conns_[i];
            if ( !c.fd.valid() )
            {
                continue;
            }
            short events = !c.tx_buf.empty() ? static_cast<short>( POLLIN | POLLOUT ) : POLLIN;
            if ( c.close_after_tx )
            {
                events = POLLOUT;
            }
            pfds[nfds] = pollfd { c.fd.get(), events, 0 };
            slot_map[nfds] = i;
            ++nfds;
        }

        const int pr = ::poll( pfds.data(), nfds, poll_timeout_ms );
        if ( pr < 0 && errno != EINTR )
        {
            return Status( Errc::Failed, "poll failed", Status::Sys::Errno, errno );
        }

        const uint64_t post_ms = steady_now_ms();
        const uint64_t effective_ms = std::max( post_ms, now_ms );
        if ( pr > 0 && ( pfds[0].revents & POLLIN ) != 0 )
        {
            accept_pending( effective_ms );
        }
        if ( pr > 0 )
        {
            handle_poll_events( pfds, slot_map, nfds, effective_ms );
        }
        if ( effective_ms >= next_sse_ms_ )
        {
            next_sse_ms_ = effective_ms + cfg_.sse_interval_ms;
            emit_sse_tick( effective_ms );
        }
        evict_timed_out( effective_ms );
        return Status();
    }

    void TelemetryHttpServer::run( const StopFlag& stop )
    {
        uint64_t logged_evictions = evicted_timeout_count_;
        while ( !stop.requested() )
        {
            const uint64_t now_ms = steady_now_ms();
            int timeout_ms = 0;
            if ( next_sse_ms_ > now_ms )
            {
                timeout_ms = static_cast<int>( std::min<uint64_t>( next_sse_ms_ - now_ms, 50u ) );
            }
            const Status st = step( now_ms, timeout_ms, stop.wake_fd() );
            if ( evicted_timeout_count_ != logged_evictions )
            {
                log_.warn() << "Telemetry evicted " << ( evicted_timeout_count_ - logged_evictions ) << " timed-out client(s) (timeout "
                            << cfg_.write_timeout_ms << " ms)\n";
                logged_evictions = evicted_timeout_count_;
            }
            if ( !st.ok() )
            {
                log_.error() << "Telemetry loop error: " << st << "\n";
                break;
            }
        }
    }
}  // namespace telemetry
