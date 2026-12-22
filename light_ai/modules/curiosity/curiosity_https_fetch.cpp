// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_https_fetch.cpp
// Pinned-IP HTTPS (TLS 1.2/1.3 via dynamically loaded OpenSSL 3.x) transport and strict HTTP/1.1 framing.

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>

#include "core/ssrf_ip_check.hpp"
#include "curiosity_https_fetch.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::curiosity
{
    namespace
    {
        // Verified OpenSSL 3.x ABI constants (NEVER link or dlopen EOL libssl1.1).
        constexpr long kTls12Version = 0x0303L;
        constexpr int kSslCtrlSetMinProtoVersion = 123;
        constexpr int kSslCtrlSetTlsextHostname = 55;
        constexpr long kTlsextNametypeHostName = 0L;
        constexpr int kSslVerifyPeer = 1;
        constexpr uint64_t kSslOpNoCompression = 0x00020000ULL;
        constexpr unsigned int kX509CheckFlagNoPartialWildcards = 0x4u;
        constexpr long kX509VOk = 0L;
        constexpr int kSslErrorNone = 0;
        constexpr int kSslErrorWantRead = 2;
        constexpr int kSslErrorWantWrite = 3;
        constexpr int kSslErrorZeroReturn = 6;
        constexpr std::size_t kReadChunkBytes = 4096u;
        constexpr uint32_t kDefaultTimeoutMs = 5000u;

        using SteadyClock = std::chrono::steady_clock;

        bool has_forbidden_request_char( const std::string_view text ) noexcept
        {
            return std::any_of( text.begin(), text.end(), []( const char ch ) noexcept {
                const auto uc = static_cast<unsigned char>( ch );
                return uc <= 0x20u || uc >= 0x7fu;
            } );
        }

        bool has_control_char( const std::string_view text ) noexcept
        {
            return std::any_of( text.begin(), text.end(), []( const char ch ) noexcept {
                const auto uc = static_cast<unsigned char>( ch );
                return uc < 0x20u || uc == 0x7fu;
            } );
        }

        bool is_http_tchar( const char ch ) noexcept
        {
            const bool is_alnum = ( ch >= '0' && ch <= '9' ) || ( ch >= 'A' && ch <= 'Z' ) || ( ch >= 'a' && ch <= 'z' );
            if ( is_alnum )
            {
                return true;
            }
            constexpr std::string_view extra_tchars = "!#$%&'*+-.^_`|~";
            return extra_tchars.find( ch ) != std::string_view::npos;
        }

        bool is_http_token( const std::string_view text ) noexcept
        {
            return !text.empty() && std::all_of( text.begin(), text.end(), is_http_tchar );
        }

        char ascii_lower( const char ch ) noexcept
        {
            if ( ch >= 'A' && ch <= 'Z' )
            {
                return static_cast<char>( ch + ( 'a' - 'A' ) );
            }
            return ch;
        }

        bool ascii_iequals( const std::string_view lhs, const std::string_view rhs ) noexcept
        {
            return std::equal( lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), []( const char a, const char b ) noexcept {
                return ascii_lower( a ) == ascii_lower( b );
            } );
        }

        std::string_view trim_ows( const std::string_view sv ) noexcept
        {
            const std::size_t first = sv.find_first_not_of( " \t" );
            if ( first == std::string_view::npos )
            {
                return {};
            }
            const std::size_t last = sv.find_last_not_of( " \t" );
            return sv.substr( first, last - first + 1u );
        }

        bool is_redirect_status( const uint32_t code ) noexcept
        {
            return code == 301u || code == 302u || code == 303u || code == 307u || code == 308u;
        }

        bool is_bodyless_status( const uint32_t code ) noexcept { return code == 204u || code == 304u; }

        Status parse_status_line( const std::string_view line, uint32_t& out_code ) noexcept
        {
            const bool is_http11 = line.size() >= 12u && line.substr( 0u, 9u ) == "HTTP/1.1 ";
            const bool is_http10 = line.size() >= 12u && line.substr( 0u, 9u ) == "HTTP/1.0 ";
            if ( !is_http11 && !is_http10 )
            {
                return make_status( Errc::Failed, "curiosity_http_bad_version" );
            }
            if ( line.size() > 12u && line[12u] != ' ' )
            {
                return make_status( Errc::Failed, "curiosity_http_bad_status_delim" );
            }
            uint32_t code = 0u;
            const char* const begin = line.data() + 9u;
            const char* const end = begin + 3u;
            const auto [ptr, ec] = std::from_chars( begin, end, code );
            if ( ec != std::errc{} || ptr != end || code < 200u || code > 599u )
            {
                return make_status( Errc::Failed, "curiosity_http_bad_status_code" );
            }
            out_code = code;
            return Status{};
        }

        Status apply_content_length_header( const std::string_view val, ParsedHttpHead& head ) noexcept
        {
            uint64_t parsed_len = 0u;
            const auto [ptr, ec] = std::from_chars( val.data(), val.data() + val.size(), parsed_len );
            if ( val.empty() || ec != std::errc{} || ptr != val.data() + val.size() )
            {
                return make_status( Errc::Failed, "curiosity_http_bad_content_length" );
            }
            if ( head.has_content_length && head.content_length != parsed_len )
            {
                return make_status( Errc::Failed, "curiosity_http_conflicting_content_length" );
            }
            head.has_content_length = true;
            head.content_length = parsed_len;
            return Status{};
        }

        Status apply_location_header( const std::string_view val, ParsedHttpHead& head ) noexcept
        {
            if ( val.size() > core::kCuriosityMaxUrlBytes || has_control_char( val ) )
            {
                return make_status( Errc::Failed, "curiosity_http_bad_location" );
            }
            if ( !head.location.empty() && head.location != val )
            {
                return make_status( Errc::Failed, "curiosity_http_conflicting_location" );
            }
            head.location.assign( val );
            return Status{};
        }

        Status apply_header_field(
            const std::string_view name,
            const std::string_view raw_val,
            ParsedHttpHead& head ) noexcept
        {
            const std::string_view val = trim_ows( raw_val );
            if ( ascii_iequals( name, "content-length" ) )
            {
                return apply_content_length_header( val, head );
            }
            if ( ascii_iequals( name, "transfer-encoding" ) )
            {
                if ( !ascii_iequals( val, "chunked" ) || head.is_chunked )
                {
                    return make_status( Errc::Failed, "curiosity_http_unsupported_transfer_encoding" );
                }
                head.is_chunked = true;
                return Status{};
            }
            if ( ascii_iequals( name, "content-encoding" ) )
            {
                if ( !val.empty() && !ascii_iequals( val, "identity" ) )
                {
                    return make_status( Errc::Failed, "curiosity_http_unsupported_content_encoding" );
                }
                return Status{};
            }
            if ( ascii_iequals( name, "location" ) )
            {
                return apply_location_header( val, head );
            }
            return Status{};
        }

        Status parse_single_header_line( const std::string_view line, ParsedHttpHead& parsed ) noexcept
        {
            if ( line.empty() || line.front() == ' ' || line.front() == '\t' )
            {
                return make_status( Errc::Failed, "curiosity_http_obs_fold_or_empty_header" );
            }
            if ( line.find( '\r' ) != std::string_view::npos || line.find( '\n' ) != std::string_view::npos )
            {
                return make_status( Errc::Failed, "curiosity_http_bare_crlf_in_header" );
            }
            const std::size_t colon = line.find( ':' );
            if ( colon == std::string_view::npos || !is_http_token( line.substr( 0u, colon ) ) )
            {
                return make_status( Errc::Failed, "curiosity_http_malformed_header" );
            }
            return apply_header_field( line.substr( 0u, colon ), line.substr( colon + 1u ), parsed );
        }

        template <typename FnPtr>
        bool load_symbol( void* const lib, const char* const name, FnPtr& out ) noexcept
        {
            const void* const sym = ::dlsym( lib, name );
            if ( sym == nullptr )
            {
                return false;
            }
            std::memcpy( &out, &sym, sizeof( out ) );
            return true;
        }

        bool load_openssl3_symbols( void* const lib, detail::OpenSsl3Api& api ) noexcept
        {
            return load_symbol( lib, "TLS_client_method", api.tls_client_method ) &&
                   load_symbol( lib, "SSL_CTX_new", api.ssl_ctx_new ) &&
                   load_symbol( lib, "SSL_CTX_free", api.ssl_ctx_free ) &&
                   load_symbol( lib, "SSL_CTX_ctrl", api.ssl_ctx_ctrl ) &&
                   load_symbol( lib, "SSL_CTX_set_options", api.ssl_ctx_set_options ) &&
                   load_symbol( lib, "SSL_CTX_set_verify", api.ssl_ctx_set_verify ) &&
                   load_symbol( lib, "SSL_CTX_set_default_verify_paths", api.ssl_ctx_set_default_verify_paths ) &&
                   load_symbol( lib, "SSL_CTX_load_verify_locations", api.ssl_ctx_load_verify_locations ) &&
                   load_symbol( lib, "SSL_new", api.ssl_new ) &&
                   load_symbol( lib, "SSL_free", api.ssl_free ) &&
                   load_symbol( lib, "SSL_set_fd", api.ssl_set_fd ) &&
                   load_symbol( lib, "SSL_ctrl", api.ssl_ctrl ) &&
                   load_symbol( lib, "SSL_set_hostflags", api.ssl_set_hostflags ) &&
                   load_symbol( lib, "SSL_set1_host", api.ssl_set1_host ) &&
                   load_symbol( lib, "SSL_connect", api.ssl_connect ) &&
                   load_symbol( lib, "SSL_read", api.ssl_read ) &&
                   load_symbol( lib, "SSL_write", api.ssl_write ) &&
                   load_symbol( lib, "SSL_shutdown", api.ssl_shutdown ) &&
                   load_symbol( lib, "SSL_get_error", api.ssl_get_error ) &&
                   load_symbol( lib, "SSL_get_verify_result", api.ssl_get_verify_result );
        }

        class SslSessionGuard final : private NonMovable<SslSessionGuard>
        {
           public:
            SslSessionGuard( const detail::OpenSsl3Api& api, detail::OsslSsl* const ssl ) noexcept
                : api_( api ), ssl_( ssl )
            {
            }
            ~SslSessionGuard() noexcept
            {
                if ( ssl_ != nullptr && api_.ssl_free != nullptr )
                {
                    api_.ssl_free( ssl_ );
                }
            }
            [[nodiscard]] detail::OsslSsl* get() const noexcept { return ssl_; }

           private:
            const detail::OpenSsl3Api& api_;
            detail::OsslSsl* ssl_ = nullptr;
        };

        Status wait_fd_event(
            const int fd,
            const short events,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            HttpFetchReply& out_reply ) noexcept
        {
            while ( !abort_flag.load( std::memory_order_acquire ) )
            {
                const auto now = SteadyClock::now();
                if ( now >= deadline )
                {
                    out_reply.timed_out = true;
                    return make_status( Errc::Timeout, "curiosity_https_timeout" );
                }
                const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>( deadline - now ).count();
                const int slice_ms = static_cast<int>( std::min<int64_t>( rem_ms, kHttpsPollSliceMs ) );
                pollfd pfd{};
                pfd.fd = fd;
                pfd.events = events;
                const int prc = ::poll( &pfd, 1u, ( slice_ms <= 0 ) ? 1 : slice_ms );
                if ( prc > 0 )
                {
                    if ( ( pfd.revents & POLLNVAL ) != 0 )
                    {
                        return make_status( Errc::Failed, "curiosity_https_poll_nval" );
                    }
                    return Status{};
                }
                if ( prc < 0 && errno != EINTR )
                {
                    return errno_status( Errc::Failed, "curiosity_https_poll_failed", errno );
                }
            }
            out_reply.aborted = true;
            return make_status( Errc::Failed, "curiosity_https_aborted" );
        }

        Status connect_pinned_tcp(
            const std::string_view pinned_ip,
            const uint16_t port,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            platform::UniqueFd& out_fd,
            HttpFetchReply& out_reply ) noexcept
        {
            sockaddr_storage ss{};
            socklen_t ss_len = 0u;
            int family = AF_UNSPEC;
            std::array<char, INET6_ADDRSTRLEN + 1u> ip_buf{};
            if ( pinned_ip.empty() || pinned_ip.size() >= ip_buf.size() )
            {
                return make_status( Errc::Invalid, "curiosity_https_bad_ip" );
            }
            std::copy( pinned_ip.begin(), pinned_ip.end(), ip_buf.begin() );

            sockaddr_in sin4{};
            if ( ::inet_pton( AF_INET, ip_buf.data(), &sin4.sin_addr ) == 1 )
            {
                sin4.sin_family = AF_INET;
                sin4.sin_port = htons( port );
                std::memcpy( &ss, &sin4, sizeof( sin4 ) );
                ss_len = sizeof( sin4 );
                family = AF_INET;
            }
            if ( family == AF_UNSPEC )
            {
                sockaddr_in6 sin6{};
                if ( ::inet_pton( AF_INET6, ip_buf.data(), &sin6.sin6_addr ) != 1 )
                {
                    return make_status( Errc::Invalid, "curiosity_https_ip_parse_failed" );
                }
                sin6.sin6_family = AF_INET6;
                sin6.sin6_port = htons( port );
                std::memcpy( &ss, &sin6, sizeof( sin6 ) );
                ss_len = sizeof( sin6 );
                family = AF_INET6;
            }

            platform::UniqueFd fd( ::socket( family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 ) );
            if ( !fd.valid() )
            {
                return errno_status( Errc::Failed, "curiosity_https_socket_failed", errno );
            }
            const int rc = ::connect( fd.get(), reinterpret_cast<const sockaddr*>( &ss ), ss_len );
            if ( rc != 0 && errno != EINPROGRESS )
            {
                return errno_status( Errc::Failed, "curiosity_https_connect_failed", errno );
            }
            if ( rc != 0 )
            {
                const Status wst = wait_fd_event( fd.get(), POLLOUT, deadline, abort_flag, out_reply );
                if ( !wst.ok() )
                {
                    return wst;
                }
                int so_err = 0;
                socklen_t len = sizeof( so_err );
                const int gso = ::getsockopt( fd.get(), SOL_SOCKET, SO_ERROR, &so_err, &len );
                if ( gso != 0 || so_err != 0 )
                {
                    const int err = ( gso != 0 ) ? errno : so_err;
                    return errno_status( Errc::Failed, "curiosity_https_connect_so_error", err );
                }
            }
            out_fd = std::move( fd );
            return Status{};
        }

        Status wait_ssl_want(
            const int fd,
            const int ssl_err,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            HttpFetchReply& out_reply ) noexcept
        {
            if ( ssl_err == kSslErrorWantRead )
            {
                return wait_fd_event( fd, POLLIN, deadline, abort_flag, out_reply );
            }
            if ( ssl_err == kSslErrorWantWrite )
            {
                return wait_fd_event( fd, POLLOUT, deadline, abort_flag, out_reply );
            }
            return make_status( Errc::Failed, "curiosity_tls_io_failed" );
        }

        Status perform_tls_handshake(
            const detail::OpenSsl3Api& api,
            detail::OsslSsl* const ssl,
            const int fd,
            const std::string_view host,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            HttpFetchReply& out_reply ) noexcept
        {
            std::array<char, core::kCuriosityMaxHostBytes + 1u> host_buf{};
            if ( host.empty() || host.size() > core::kCuriosityMaxHostBytes )
            {
                return make_status( Errc::Invalid, "curiosity_tls_bad_host" );
            }
            std::copy( host.begin(), host.end(), host_buf.begin() );

            if ( api.ssl_set_fd( ssl, fd ) != 1 )
            {
                return make_status( Errc::Failed, "curiosity_tls_set_fd_failed" );
            }
            if ( api.ssl_ctrl( ssl, kSslCtrlSetTlsextHostname, kTlsextNametypeHostName, host_buf.data() ) != 1 )
            {
                return make_status( Errc::Failed, "curiosity_tls_sni_failed" );
            }
            api.ssl_set_hostflags( ssl, kX509CheckFlagNoPartialWildcards );
            if ( api.ssl_set1_host( ssl, host_buf.data() ) != 1 )
            {
                return make_status( Errc::Failed, "curiosity_tls_set1_host_failed" );
            }
            while ( !abort_flag.load( std::memory_order_acquire ) )
            {
                if ( SteadyClock::now() >= deadline )
                {
                    out_reply.timed_out = true;
                    return make_status( Errc::Timeout, "curiosity_https_timeout" );
                }
                const int rc = api.ssl_connect( ssl );
                if ( rc == 1 )
                {
                    if ( api.ssl_get_verify_result( ssl ) != kX509VOk )
                    {
                        return make_status( Errc::Failed, "curiosity_tls_verify_failed" );
                    }
                    return Status{};
                }
                const int err = api.ssl_get_error( ssl, rc );
                const Status wst = wait_ssl_want( fd, err, deadline, abort_flag, out_reply );
                if ( !wst.ok() )
                {
                    return wst;
                }
            }
            out_reply.aborted = true;
            return make_status( Errc::Failed, "curiosity_https_aborted" );
        }

        Status tls_write_all(
            const detail::OpenSsl3Api& api,
            detail::OsslSsl* const ssl,
            const int fd,
            const std::string_view payload,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            HttpFetchReply& out_reply ) noexcept
        {
            std::size_t sent = 0u;
            while ( sent < payload.size() )
            {
                if ( abort_flag.load( std::memory_order_acquire ) )
                {
                    out_reply.aborted = true;
                    return make_status( Errc::Failed, "curiosity_https_aborted" );
                }
                if ( SteadyClock::now() >= deadline )
                {
                    out_reply.timed_out = true;
                    return make_status( Errc::Timeout, "curiosity_https_timeout" );
                }
                const int to_send = static_cast<int>( std::min<std::size_t>( payload.size() - sent, kReadChunkBytes ) );
                const int rc = api.ssl_write( ssl, payload.data() + sent, to_send );
                if ( rc > 0 )
                {
                    sent += static_cast<std::size_t>( rc );
                    continue;
                }
                const int err = api.ssl_get_error( ssl, rc );
                const Status wst = wait_ssl_want( fd, err, deadline, abort_flag, out_reply );
                if ( !wst.ok() )
                {
                    return wst;
                }
            }
            return Status{};
        }

        enum class ReadResult : uint8_t
        {
            Bytes,
            Eof,
            Error
        };

        ReadResult tls_read_some(
            const detail::OpenSsl3Api& api,
            detail::OsslSsl* const ssl,
            const int fd,
            char* const buf,
            const std::size_t cap,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            std::size_t& out_n,
            HttpFetchReply& out_reply,
            Status& out_status ) noexcept
        {
            out_n = 0u;
            while ( !abort_flag.load( std::memory_order_acquire ) )
            {
                if ( SteadyClock::now() >= deadline )
                {
                    out_reply.timed_out = true;
                    out_status = make_status( Errc::Timeout, "curiosity_https_timeout" );
                    return ReadResult::Error;
                }
                const int rc = api.ssl_read( ssl, buf, static_cast<int>( cap ) );
                if ( rc > 0 )
                {
                    out_n = static_cast<std::size_t>( rc );
                    return ReadResult::Bytes;
                }
                const int err = api.ssl_get_error( ssl, rc );
                if ( err == kSslErrorZeroReturn || ( rc == 0 && err == kSslErrorNone ) )
                {
                    return ReadResult::Eof;
                }
                const Status wst = wait_ssl_want( fd, err, deadline, abort_flag, out_reply );
                if ( !wst.ok() )
                {
                    out_status = wst;
                    return ReadResult::Error;
                }
            }
            out_reply.aborted = true;
            out_status = make_status( Errc::Failed, "curiosity_https_aborted" );
            return ReadResult::Error;
        }

        Status read_response_head(
            const detail::OpenSsl3Api& api,
            detail::OsslSsl* const ssl,
            const int fd,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            ParsedHttpHead& out_head,
            std::string& out_leftover,
            HttpFetchReply& out_reply ) noexcept
        {
            std::string raw;
            std::array<char, kReadChunkBytes> buf{};
            std::size_t header_end = std::string::npos;
            while ( header_end == std::string::npos )
            {
                std::size_t n = 0u;
                Status st{};
                const ReadResult rr =
                    tls_read_some( api, ssl, fd, buf.data(), buf.size(), deadline, abort_flag, n, out_reply, st );
                if ( rr == ReadResult::Error )
                {
                    return st;
                }
                if ( rr == ReadResult::Eof )
                {
                    return make_status( Errc::Failed, "curiosity_http_eof_in_headers" );
                }
                const std::size_t search_from = ( raw.size() >= 3u ) ? ( raw.size() - 3u ) : 0u;
                raw.append( buf.data(), n );
                header_end = raw.find( "\r\n\r\n", search_from );
                if ( header_end == std::string::npos && raw.size() > kHttpsMaxHeaderBytes )
                {
                    out_reply.size_exceeded = true;
                    return make_status( Errc::Failed, "curiosity_http_headers_too_large" );
                }
            }
            if ( header_end > kHttpsMaxHeaderBytes )
            {
                out_reply.size_exceeded = true;
                return make_status( Errc::Failed, "curiosity_http_headers_too_large" );
            }
            const Status parse_st = parse_http11_response_head( std::string_view( raw.data(), header_end ), out_head );
            if ( !parse_st.ok() )
            {
                return parse_st;
            }
            out_leftover.assign( raw.data() + header_end + 4u, raw.size() - ( header_end + 4u ) );
            return Status{};
        }

        Status read_chunked_body(
            const detail::OpenSsl3Api& api,
            detail::OsslSsl* const ssl,
            const int fd,
            const std::string_view initial,
            const uint32_t max_raw_bytes,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            std::string& out_body,
            HttpFetchReply& out_reply ) noexcept
        {
            ChunkedBodyDecoder decoder( max_raw_bytes );
            bool size_exceeded = false;
            const Status init_st = decoder.feed( initial, out_body, size_exceeded );
            if ( !init_st.ok() )
            {
                out_reply.size_exceeded = size_exceeded;
                return init_st;
            }
            std::array<char, kReadChunkBytes> buf{};
            while ( !decoder.done() )
            {
                std::size_t n = 0u;
                Status st{};
                const ReadResult rr =
                    tls_read_some( api, ssl, fd, buf.data(), buf.size(), deadline, abort_flag, n, out_reply, st );
                if ( rr == ReadResult::Error )
                {
                    return st;
                }
                if ( rr == ReadResult::Eof )
                {
                    return make_status( Errc::Failed, "curiosity_http_truncated_chunked_body" );
                }
                const Status feed_st = decoder.feed( std::string_view( buf.data(), n ), out_body, size_exceeded );
                if ( !feed_st.ok() )
                {
                    out_reply.size_exceeded = size_exceeded;
                    return feed_st;
                }
            }
            return Status{};
        }

        Status append_body_chunk(
            const bool has_content_length,
            const std::size_t target,
            const std::string_view chunk,
            std::string& out_body,
            HttpFetchReply& out_reply ) noexcept
        {
            if ( has_content_length )
            {
                const std::size_t rem = ( out_body.size() < target ) ? ( target - out_body.size() ) : 0u;
                out_body.append( chunk.data(), std::min( chunk.size(), rem ) );
                return Status{};
            }
            if ( out_body.size() > target || chunk.size() > target - out_body.size() )
            {
                out_reply.size_exceeded = true;
                return make_status( Errc::Failed, "curiosity_http_body_exceeds_limit" );
            }
            out_body.append( chunk.data(), chunk.size() );
            return Status{};
        }

        Status read_fixed_or_close_body(
            const detail::OpenSsl3Api& api,
            detail::OsslSsl* const ssl,
            const int fd,
            const ParsedHttpHead& head,
            const std::string_view initial,
            const uint32_t max_raw_bytes,
            const SteadyClock::time_point deadline,
            const std::atomic<bool>& abort_flag,
            std::string& out_body,
            HttpFetchReply& out_reply ) noexcept
        {
            if ( head.has_content_length && head.content_length > static_cast<uint64_t>( max_raw_bytes ) )
            {
                out_reply.size_exceeded = true;
                return make_status( Errc::Failed, "curiosity_http_content_length_exceeds_limit" );
            }
            const std::size_t target = head.has_content_length ? static_cast<std::size_t>( head.content_length )
                                                               : static_cast<std::size_t>( max_raw_bytes );
            const Status init_st = append_body_chunk( head.has_content_length, target, initial, out_body, out_reply );
            if ( !init_st.ok() )
            {
                return init_st;
            }
            std::array<char, kReadChunkBytes> buf{};
            while ( !head.has_content_length || out_body.size() < target )
            {
                std::size_t n = 0u;
                Status st{};
                const ReadResult rr =
                    tls_read_some( api, ssl, fd, buf.data(), buf.size(), deadline, abort_flag, n, out_reply, st );
                if ( rr == ReadResult::Error )
                {
                    return st;
                }
                if ( rr == ReadResult::Eof )
                {
                    if ( head.has_content_length && out_body.size() < target )
                    {
                        return make_status( Errc::Failed, "curiosity_http_truncated_body" );
                    }
                    return Status{};
                }
                const Status app_st =
                    append_body_chunk( head.has_content_length, target, std::string_view( buf.data(), n ), out_body, out_reply );
                if ( !app_st.ok() )
                {
                    return app_st;
                }
            }
            return Status{};
        }
    }  // namespace

    Status build_http11_get_request(
        const std::string_view host,
        const uint16_t port,
        const std::string_view path_query,
        std::string& out_request ) noexcept
    {
        if ( host.empty() || host.size() > core::kCuriosityMaxHostBytes || port == 0u ||
             path_query.empty() || path_query.front() != '/' ||
             has_forbidden_request_char( host ) || has_forbidden_request_char( path_query ) )
        {
            return make_status( Errc::Invalid, "curiosity_http_request_invalid_arg" );
        }
        std::string req;
        req.reserve( 192u + host.size() + path_query.size() );
        req.append( "GET " );
        req.append( path_query );
        req.append( " HTTP/1.1\r\nHost: " );
        req.append( host );
        if ( port != core::kCuriosityHttpsPort )
        {
            std::array<char, 8u> pbuf{};
            const auto [pend, pec] = std::to_chars( pbuf.data(), pbuf.data() + pbuf.size(), port );
            if ( pec != std::errc{} )
            {
                return make_status( Errc::Invalid, "curiosity_http_port_format_failed" );
            }
            req.push_back( ':' );
            req.append( pbuf.data(), static_cast<std::size_t>( pend - pbuf.data() ) );
        }
        req.append(
            "\r\nUser-Agent: LightAI-Curiosity/1.0\r\n"
            "Accept: text/html, text/plain;q=0.9\r\n"
            "Accept-Encoding: identity\r\n"
            "Connection: close\r\n\r\n" );
        out_request = std::move( req );
        return Status{};
    }

    Status parse_http11_response_head( const std::string_view head_bytes, ParsedHttpHead& out_head ) noexcept
    {
        if ( head_bytes.empty() || head_bytes.size() > kHttpsMaxHeaderBytes )
        {
            return make_status( Errc::Invalid, "curiosity_http_head_size_invalid" );
        }
        ParsedHttpHead parsed{};
        const std::size_t first_crlf = head_bytes.find( "\r\n" );
        const std::string_view status_line =
            ( first_crlf == std::string_view::npos ) ? head_bytes : head_bytes.substr( 0u, first_crlf );
        const Status st_line = parse_status_line( status_line, parsed.status_code );
        if ( !st_line.ok() )
        {
            return st_line;
        }
        std::size_t pos = ( first_crlf == std::string_view::npos ) ? head_bytes.size() : ( first_crlf + 2u );
        while ( pos < head_bytes.size() )
        {
            const std::size_t next_crlf = head_bytes.find( "\r\n", pos );
            const std::string_view line = ( next_crlf == std::string_view::npos )
                                              ? head_bytes.substr( pos )
                                              : head_bytes.substr( pos, next_crlf - pos );
            pos = ( next_crlf == std::string_view::npos ) ? head_bytes.size() : ( next_crlf + 2u );
            const Status hst = parse_single_header_line( line, parsed );
            if ( !hst.ok() )
            {
                return hst;
            }
        }
        if ( parsed.has_content_length && parsed.is_chunked )
        {
            return make_status( Errc::Failed, "curiosity_http_smuggling_cl_and_te" );
        }
        out_head = std::move( parsed );
        return Status{};
    }

    ChunkedBodyDecoder::ChunkedBodyDecoder( const uint32_t max_raw_bytes ) noexcept : max_raw_bytes_( max_raw_bytes ) {}

    Status ChunkedBodyDecoder::process_size_line(
        const std::string_view data,
        std::size_t& pos,
        const std::string& out_body,
        bool& out_size_exceeded ) noexcept
    {
        const char ch = data[pos];
        ++pos;
        line_buf_.push_back( ch );
        if ( line_buf_.size() > kHttpsMaxChunkSizeLineBytes )
        {
            return make_status( Errc::Failed, "curiosity_chunk_size_line_too_long" );
        }
        if ( line_buf_.size() < 2u || line_buf_[line_buf_.size() - 2u] != '\r' || line_buf_.back() != '\n' )
        {
            return Status{};
        }
        std::string_view hex_sv( line_buf_.data(), line_buf_.size() - 2u );
        const std::size_t semi = hex_sv.find( ';' );
        if ( semi != std::string_view::npos )
        {
            hex_sv = hex_sv.substr( 0u, semi );
        }
        hex_sv = trim_ows( hex_sv );
        uint64_t chunk_sz = 0u;
        const auto [ptr, ec] = std::from_chars( hex_sv.data(), hex_sv.data() + hex_sv.size(), chunk_sz, 16 );
        if ( hex_sv.empty() || ec != std::errc{} || ptr != hex_sv.data() + hex_sv.size() )
        {
            return make_status( Errc::Failed, "curiosity_chunk_bad_hex_size" );
        }
        line_buf_.clear();
        if ( chunk_sz == 0u )
        {
            state_ = State::Trailers;
            return Status{};
        }
        const uint64_t cap = static_cast<uint64_t>( max_raw_bytes_ );
        const uint64_t cur = static_cast<uint64_t>( out_body.size() );
        if ( cur > cap || chunk_sz > cap - cur )
        {
            out_size_exceeded = true;
            return make_status( Errc::Failed, "curiosity_chunk_body_exceeds_limit" );
        }
        chunk_remaining_ = chunk_sz;
        state_ = State::ChunkData;
        return Status{};
    }

    Status ChunkedBodyDecoder::process_chunk_data(
        const std::string_view data,
        std::size_t& pos,
        std::string& out_body,
        bool& out_size_exceeded ) noexcept
    {
        const std::size_t avail = data.size() - pos;
        const std::size_t take = static_cast<std::size_t>( std::min<uint64_t>( avail, chunk_remaining_ ) );
        const std::size_t cap = static_cast<std::size_t>( max_raw_bytes_ );
        if ( out_body.size() > cap || take > cap - out_body.size() )
        {
            out_size_exceeded = true;
            return make_status( Errc::Failed, "curiosity_chunk_body_exceeds_limit" );
        }
        out_body.append( data.data() + pos, take );
        pos += take;
        chunk_remaining_ -= take;
        if ( chunk_remaining_ == 0u )
        {
            state_ = State::ChunkDataCr;
        }
        return Status{};
    }

    Status ChunkedBodyDecoder::process_trailers( const std::string_view data, std::size_t& pos ) noexcept
    {
        const char ch = data[pos];
        ++pos;
        line_buf_.push_back( ch );
        ++trailer_bytes_;
        if ( trailer_bytes_ > kHttpsMaxTrailerBytes )
        {
            return make_status( Errc::Failed, "curiosity_chunk_trailers_too_large" );
        }
        if ( line_buf_.size() >= 2u && line_buf_[line_buf_.size() - 2u] == '\r' && line_buf_.back() == '\n' )
        {
            const bool empty_line = ( line_buf_.size() == 2u );
            line_buf_.clear();
            if ( empty_line )
            {
                state_ = State::Done;
            }
        }
        return Status{};
    }

    Status ChunkedBodyDecoder::step_state(
        const std::string_view data,
        std::size_t& pos,
        std::string& out_body,
        bool& out_size_exceeded ) noexcept
    {
        switch ( state_ )
        {
            case State::SizeLine:
                return process_size_line( data, pos, out_body, out_size_exceeded );
            case State::ChunkData:
                return process_chunk_data( data, pos, out_body, out_size_exceeded );
            case State::ChunkDataCr:
                if ( data[pos] != '\r' )
                {
                    return make_status( Errc::Failed, "curiosity_chunk_missing_cr" );
                }
                ++pos;
                state_ = State::ChunkDataLf;
                return Status{};
            case State::ChunkDataLf:
                if ( data[pos] != '\n' )
                {
                    return make_status( Errc::Failed, "curiosity_chunk_missing_lf" );
                }
                ++pos;
                state_ = State::SizeLine;
                return Status{};
            case State::Trailers:
                return process_trailers( data, pos );
            case State::Done:
            default:
                return Status{};
        }
    }

    Status ChunkedBodyDecoder::feed(
        const std::string_view data,
        std::string& out_body,
        bool& out_size_exceeded ) noexcept
    {
        std::size_t pos = 0u;
        while ( pos < data.size() && state_ != State::Done )
        {
            const Status st = step_state( data, pos, out_body, out_size_exceeded );
            if ( !st.ok() )
            {
                return st;
            }
        }
        return Status{};
    }

    PinnedHttpsFetcher::~PinnedHttpsFetcher() noexcept { shutdown(); }

    void PinnedHttpsFetcher::shutdown() noexcept
    {
        if ( ssl_ctx_ != nullptr && api_.ssl_ctx_free != nullptr )
        {
            api_.ssl_ctx_free( ssl_ctx_ );
        }
        ssl_ctx_ = nullptr;
        api_ = detail::OpenSsl3Api{};
        if ( ssl_lib_ != nullptr )
        {
            (void)::dlclose( ssl_lib_ );
            ssl_lib_ = nullptr;
        }
        allow_loopback_for_test_ = false;
    }

    Status PinnedHttpsFetcher::init( const PinnedHttpsConfig& cfg ) noexcept
    {
        shutdown();
        void* lib = ::dlopen( "/opt/light_ai/deps/lib/libssl.so.3", RTLD_NOW | RTLD_LOCAL );
        if ( lib == nullptr )
        {
            lib = ::dlopen( "libssl.so.3", RTLD_NOW | RTLD_LOCAL );
        }
        if ( lib == nullptr )
        {
            return make_status( Errc::Failed, "curiosity_openssl3_not_found" );
        }
        detail::OpenSsl3Api api{};
        if ( !load_openssl3_symbols( lib, api ) )
        {
            (void)::dlclose( lib );
            return make_status( Errc::Failed, "curiosity_openssl3_symbols_missing" );
        }
        const detail::OsslMethod* const method = api.tls_client_method();
        detail::OsslCtx* const ctx = ( method != nullptr ) ? api.ssl_ctx_new( method ) : nullptr;
        if ( ctx == nullptr )
        {
            (void)::dlclose( lib );
            return make_status( Errc::Failed, "curiosity_openssl3_ctx_new_failed" );
        }
        const bool min_ok = api.ssl_ctx_ctrl( ctx, kSslCtrlSetMinProtoVersion, kTls12Version, nullptr ) == 1L;
        (void)api.ssl_ctx_set_options( ctx, kSslOpNoCompression );
        api.ssl_ctx_set_verify( ctx, kSslVerifyPeer, nullptr );
        const bool ca_ok = cfg.ca_bundle_path.empty()
                               ? ( api.ssl_ctx_set_default_verify_paths( ctx ) == 1 )
                               : ( api.ssl_ctx_load_verify_locations( ctx, cfg.ca_bundle_path.c_str(), nullptr ) == 1 );
        if ( !min_ok || !ca_ok )
        {
            api.ssl_ctx_free( ctx );
            (void)::dlclose( lib );
            return make_status( Errc::Failed, "curiosity_openssl3_ctx_config_failed" );
        }
        ssl_lib_ = lib;
        ssl_ctx_ = ctx;
        api_ = api;
        allow_loopback_for_test_ = cfg.allow_loopback_for_test;
        return Status{};
    }

    bool PinnedHttpsFetcher::is_allowed_target_ip( const std::string_view pinned_ip ) const noexcept
    {
        if ( allow_loopback_for_test_ && ( pinned_ip == "127.0.0.1" || pinned_ip == "::1" ) )
        {
            return true;
        }
        return core::is_public_ip_string( pinned_ip );
    }

    Status PinnedHttpsFetcher::fetch(
        const std::string_view host,
        const std::string_view pinned_ip,
        const uint16_t port,
        const std::string_view path_query,
        const uint32_t max_raw_bytes,
        const uint32_t timeout_ms,
        const std::atomic<bool>& abort_flag,
        HttpFetchReply& out_reply ) noexcept
    {
        out_reply = HttpFetchReply{};
        if ( ssl_ctx_ == nullptr || max_raw_bytes == 0u )
        {
            return make_status( Errc::Invalid, "curiosity_https_not_initialized_or_zero_cap" );
        }
        if ( !is_allowed_target_ip( pinned_ip ) )
        {
            return make_status( Errc::Failed, "curiosity_https_ssrf_non_public_ip" );
        }
        std::string request;
        const Status req_st = build_http11_get_request( host, port, path_query, request );
        if ( !req_st.ok() )
        {
            return req_st;
        }
        const uint32_t eff_timeout = ( timeout_ms == 0u ) ? kDefaultTimeoutMs : timeout_ms;
        const SteadyClock::time_point deadline = SteadyClock::now() + std::chrono::milliseconds( eff_timeout );

        platform::UniqueFd fd;
        const Status conn_st = connect_pinned_tcp( pinned_ip, port, deadline, abort_flag, fd, out_reply );
        if ( !conn_st.ok() )
        {
            return conn_st;
        }
        const SslSessionGuard ssl( api_, api_.ssl_new( ssl_ctx_ ) );
        if ( ssl.get() == nullptr )
        {
            return make_status( Errc::Failed, "curiosity_tls_ssl_new_failed" );
        }
        const Status hs_st = perform_tls_handshake( api_, ssl.get(), fd.get(), host, deadline, abort_flag, out_reply );
        if ( !hs_st.ok() )
        {
            return hs_st;
        }
        const Status wr_st = tls_write_all( api_, ssl.get(), fd.get(), request, deadline, abort_flag, out_reply );
        if ( !wr_st.ok() )
        {
            return wr_st;
        }

        ParsedHttpHead head{};
        std::string leftover;
        const Status head_st =
            read_response_head( api_, ssl.get(), fd.get(), deadline, abort_flag, head, leftover, out_reply );
        if ( !head_st.ok() )
        {
            return head_st;
        }
        out_reply.http_status = head.status_code;
        if ( is_redirect_status( head.status_code ) || is_bodyless_status( head.status_code ) )
        {
            out_reply.location_header = is_redirect_status( head.status_code ) ? std::move( head.location ) : std::string{};
            (void)api_.ssl_shutdown( ssl.get() );
            return Status{};
        }

        std::string body;
        const Status body_st =
            head.is_chunked
                ? read_chunked_body( api_, ssl.get(), fd.get(), leftover, max_raw_bytes, deadline, abort_flag, body, out_reply )
                : read_fixed_or_close_body(
                      api_, ssl.get(), fd.get(), head, leftover, max_raw_bytes, deadline, abort_flag, body, out_reply );
        (void)api_.ssl_shutdown( ssl.get() );
        if ( !body_st.ok() )
        {
            return body_st;
        }
        out_reply.body = std::move( body );
        return Status{};
    }

    Status pinned_https_fetch_callback(
        void* const ctx,
        const std::string_view host,
        const std::string_view pinned_ip,
        const uint16_t port,
        const std::string_view path_query,
        const uint32_t max_raw_bytes,
        const uint32_t timeout_ms,
        const std::atomic<bool>& abort_flag,
        HttpFetchReply& out_reply ) noexcept
    {
        if ( ctx == nullptr )
        {
            out_reply = HttpFetchReply{};
            return make_status( Errc::Invalid, "curiosity_https_null_ctx" );
        }
        auto* const fetcher = static_cast<PinnedHttpsFetcher*>( ctx );
        return fetcher->fetch( host, pinned_ip, port, path_query, max_raw_bytes, timeout_ms, abort_flag, out_reply );
    }
}  // namespace light_ai::curiosity
