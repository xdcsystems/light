// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_config.cpp

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "ini.h"
#include "platform/unique_fd.hpp"
#include "telemetry_config.hpp"

namespace telemetry
{
    namespace
    {
        constexpr uint32_t kMaxEintrRetries = 64u;
        constexpr size_t kMaxTokenBytes = 4096u;
        constexpr size_t kMaxConfigBytes = 65536u;

        bool is_space_char( const char ch ) noexcept { return std::isspace( static_cast<unsigned char>( ch ) ) != 0; }

        std::string_view trim_whitespace_sv( const std::string_view s ) noexcept
        {
            const auto* const first = std::find_if_not( s.begin(), s.end(), is_space_char );
            const auto* const last = std::find_if_not( s.rbegin(), std::make_reverse_iterator( first ), is_space_char ).base();
            return s.substr( static_cast<size_t>( first - s.begin() ), static_cast<size_t>( last - first ) );
        }

        std::string trim_whitespace( const std::string_view s )
        {
            const std::string_view trimmed = trim_whitespace_sv( s );
            return std::string( trimmed.data(), trimmed.size() );
        }

        bool read_fd_bounded( const int fd, char* const dst, const size_t cap, size_t& out_read, int& out_err ) noexcept
        {
            out_read = 0u;
            out_err = 0;
            uint32_t eintr_retries = 0u;
            while ( out_read < cap && eintr_retries < kMaxEintrRetries )
            {
                const ssize_t n = ::read( fd, dst + out_read, cap - out_read );
                if ( n > 0 )
                {
                    out_read += static_cast<size_t>( n );
                    continue;
                }
                if ( n == 0 )
                {
                    return true;
                }
                if ( errno == EINTR )
                {
                    ++eintr_retries;
                    continue;
                }
                out_err = errno;
                return false;
            }
            if ( eintr_retries >= kMaxEintrRetries )
            {
                out_err = EINTR;
                return false;
            }
            return true;
        }

        Status parse_bearer_token_bytes( const std::string_view raw, std::string& out_token ) noexcept
        {
            if ( raw.find( '\0' ) != std::string_view::npos )
            {
                return Status( Errc::Invalid, "token_file contains NUL byte" );
            }
            const std::string_view trimmed = trim_whitespace_sv( raw );
            if ( trimmed.empty() )
            {
                return Status( Errc::Invalid, "token_file is empty after trimming whitespace" );
            }
            if ( trimmed.find( '\r' ) != std::string_view::npos || trimmed.find( '\n' ) != std::string_view::npos )
            {
                return Status( Errc::Invalid, "token_file contains embedded newline" );
            }
            try
            {
                out_token.assign( trimmed.data(), trimmed.size() );
            }
            catch ( const std::exception& )
            {
                scrub_string( out_token );
                return Status( Errc::NoMemory, "out of memory storing token" );
            }
            return Status();
        }

        bool parse_u32_range( const char* const text, const uint32_t min_val, const uint32_t max_val, uint32_t& out_val ) noexcept
        {
            if ( text == nullptr || text[0] == '\0' )
            {
                return false;
            }
            const std::string_view trimmed = trim_whitespace_sv( text );
            if ( trimmed.empty() )
            {
                return false;
            }
            uint32_t val = 0u;
            const char* const first = trimmed.data();
            const char* const last = first + trimmed.size();
            const std::from_chars_result res = std::from_chars( first, last, val, 10 );
            if ( res.ec != std::errc() || res.ptr != last || val < min_val || val > max_val )
            {
                return false;
            }
            out_val = val;
            return true;
        }

        bool apply_string_field( TelemetryConfig& cfg, const std::string_view key, const char* const value )
        {
            if ( key == "bind_host" )
            {
                cfg.bind_host = trim_whitespace( value );
                return true;
            }
            if ( key == "shm_name" )
            {
                cfg.shm_name = trim_whitespace( value );
                return true;
            }
            if ( key == "token_file" )
            {
                cfg.token_file = trim_whitespace( value );
                return true;
            }
            return false;
        }

        int apply_numeric_field( TelemetryConfig& cfg, const std::string_view key, const char* const value ) noexcept
        {
            if ( key == "port" )
            {
                uint32_t tmp = 0u;
                const bool ok = parse_u32_range( value, 1u, 65535u, tmp );
                cfg.port = ok ? static_cast<uint16_t>( tmp ) : 0u;
                return ok ? 1 : 0;
            }
            if ( key == "sse_interval_ms" )
            {
                return parse_u32_range( value, 50u, 10000u, cfg.sse_interval_ms ) ? 1 : 0;
            }
            if ( key == "write_timeout_ms" )
            {
                return parse_u32_range( value, 100u, 60000u, cfg.write_timeout_ms ) ? 1 : 0;
            }
            if ( key == "max_sse_clients" )
            {
                return parse_u32_range( value, 1u, kMaxSseClientsLimit, cfg.max_sse_clients ) ? 1 : 0;
            }
            return 0;
        }

        int ini_entry_handler( void* const user, const char* const section, const char* const name, const char* const value ) noexcept
        {
            try
            {
                if ( user == nullptr )
                {
                    return 0;
                }
                if ( name == nullptr || value == nullptr )
                {
                    return 1;
                }
                if ( section != nullptr && section[0] != '\0' && std::string_view( section ) != "telemetry" )
                {
                    return 0;
                }
                TelemetryConfig* const cfg = static_cast<TelemetryConfig*>( user );
                const std::string_view key( name );
                if ( apply_string_field( *cfg, key, value ) )
                {
                    return 1;
                }
                return apply_numeric_field( *cfg, key, value );
            }
            catch ( const std::exception& )
            {
                return 0;
            }
        }
    }  // namespace

    void scrub_string( std::string& s ) noexcept
    {
        s.resize( s.capacity() );
        if ( !s.empty() )
        {
            ::explicit_bzero( s.data(), s.size() );
        }
        s.clear();
    }

    bool is_loopback_address( const std::string_view host ) noexcept
    {
        if ( host == "localhost" )
        {
            return true;
        }
        if ( host.empty() || host.size() >= INET6_ADDRSTRLEN || host.find( '\0' ) != std::string_view::npos )
        {
            return false;
        }
        std::array<char, INET6_ADDRSTRLEN> buf {};
        std::memcpy( buf.data(), host.data(), host.size() );
        buf[host.size()] = '\0';
        in_addr a4 {};
        if ( ::inet_pton( AF_INET, buf.data(), &a4 ) == 1 )
        {
            const uint32_t h_addr = ntohl( a4.s_addr );
            return ( h_addr & 0xFF000000u ) == 0x7F000000u;
        }
        in6_addr a6 {};
        if ( ::inet_pton( AF_INET6, buf.data(), &a6 ) == 1 )
        {
            return IN6_IS_ADDR_LOOPBACK( &a6 ) != 0;
        }
        return false;
    }

    bool constant_time_equals( const std::string_view expected, const std::string_view candidate ) noexcept
    {
        if ( expected.empty() )
        {
            return false;
        }
        const size_t max_len = std::max( expected.size(), candidate.size() );
        uint8_t diff = ( expected.size() == candidate.size() ) ? 0u : 1u;
        for ( size_t i = 0u; i < max_len; ++i )
        {
            const uint8_t eb = ( i < expected.size() ) ? static_cast<uint8_t>( expected[i] ) : 0u;
            const uint8_t cb = ( i < candidate.size() ) ? static_cast<uint8_t>( candidate[i] ) : 0u;
            diff = static_cast<uint8_t>( diff | static_cast<uint8_t>( eb ^ cb ) );
            std::atomic_signal_fence( std::memory_order_acq_rel );
        }
        return diff == 0u;
    }

    Status load_bearer_token( const std::string& path, std::string& out_token ) noexcept
    {
        if ( path.empty() )
        {
            return Status( Errc::Invalid, "token_file path is empty" );
        }
        const int fd = ::open( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC );
        if ( fd < 0 )
        {
            return Status( Errc::Absent, "cannot open token_file", Status::Sys::Errno, errno );
        }
        struct stat st
        {};
        if ( ::fstat( fd, &st ) != 0 )
        {
            const int saved_err = errno;
            ::close( fd );
            return Status( Errc::Failed, "fstat token_file failed", Status::Sys::Errno, saved_err );
        }
        if ( !S_ISREG( st.st_mode ) || st.st_uid != ::geteuid() || ( static_cast<unsigned>( st.st_mode ) & 0177u ) != 0u )
        {
            ::close( fd );
            return Status( Errc::Invalid, "token_file must be a regular file owned by service user with mode <= 0600" );
        }
        if ( st.st_size < 0 || st.st_size > static_cast<off_t>( kMaxTokenBytes ) )
        {
            ::close( fd );
            return Status( Errc::Invalid, "token_file size out of range (0..4096)" );
        }

        std::array<char, kMaxTokenBytes + 1u> buf {};
        size_t nread = 0u;
        int read_err = 0;
        const bool read_ok = read_fd_bounded( fd, buf.data(), buf.size(), nread, read_err );
        ::close( fd );
        if ( !read_ok )
        {
            ::explicit_bzero( buf.data(), buf.size() );
            return Status( Errc::Failed, "read token_file failed", Status::Sys::Errno, read_err );
        }
        if ( nread > kMaxTokenBytes )
        {
            ::explicit_bzero( buf.data(), buf.size() );
            return Status( Errc::Invalid, "token_file exceeds 4096 bytes" );
        }
        const Status parse_st = parse_bearer_token_bytes( std::string_view( buf.data(), nread ), out_token );
        ::explicit_bzero( buf.data(), buf.size() );
        return parse_st;
    }

    Status validate_telemetry_config_fields( const TelemetryConfig& cfg ) noexcept
    {
        if ( cfg.bind_host.empty() )
        {
            return Status( Errc::Invalid, "bind_host must not be empty" );
        }
        if ( !cfg.allow_ephemeral_port && cfg.port == 0u )
        {
            return Status( Errc::Invalid, "port must be in 1..65535" );
        }
        if ( cfg.shm_name.empty() || cfg.shm_name[0] != '/' )
        {
            return Status( Errc::Invalid, "shm_name must start with '/'" );
        }
        if ( cfg.max_sse_clients == 0u || cfg.max_sse_clients > kMaxSseClientsLimit )
        {
            return Status( Errc::Invalid, "max_sse_clients must be in 1..4" );
        }
        if ( cfg.write_timeout_ms < 100u || cfg.write_timeout_ms > 60000u )
        {
            return Status( Errc::Invalid, "write_timeout_ms out of range" );
        }
        if ( cfg.sse_interval_ms < 50u || cfg.sse_interval_ms > 10000u )
        {
            return Status( Errc::Invalid, "sse_interval_ms out of range" );
        }
        return Status();
    }

    Status validate_telemetry_config( const TelemetryConfig& cfg, std::string& out_token ) noexcept
    {
        const Status field_st = validate_telemetry_config_fields( cfg );
        if ( !field_st.ok() )
        {
            return field_st;
        }
        const bool loopback = is_loopback_address( cfg.bind_host );
        if ( !loopback && cfg.token_file.empty() )
        {
            return Status( Errc::Invalid, "non-loopback bind_host requires a 0600 token_file for Bearer authentication" );
        }
        if ( !cfg.token_file.empty() )
        {
            return load_bearer_token( cfg.token_file, out_token );
        }
        scrub_string( out_token );
        return Status();
    }

    Status load_telemetry_config( const std::string& path, TelemetryConfig& out_cfg, std::string& out_token )
    {
        if ( path.empty() )
        {
            return Status( Errc::Invalid, "config path is empty" );
        }
        // RAII: the fd is closed on every return, including when the std::string allocation below throws.
        const light_ai::platform::UniqueFd fd_guard( ::open( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC ) );
        const int fd = fd_guard.get();
        if ( fd < 0 )
        {
            return Status( Errc::Absent, "cannot open telemetry config file", Status::Sys::Errno, errno );
        }
        struct stat st
        {};
        if ( ::fstat( fd, &st ) != 0 )
        {
            const int saved_err = errno;
            return Status( Errc::Failed, "fstat telemetry config failed", Status::Sys::Errno, saved_err );
        }
        if ( !S_ISREG( st.st_mode ) || st.st_size < 0 || st.st_size > static_cast<off_t>( kMaxConfigBytes ) )
        {
            return Status( Errc::Invalid, "telemetry config must be a regular file <= 65536 bytes" );
        }

        std::string raw( kMaxConfigBytes + 1u, '\0' );
        size_t nread = 0u;
        int read_err = 0;
        const bool read_ok = read_fd_bounded( fd, raw.data(), raw.size(), nread, read_err );
        if ( !read_ok )
        {
            return Status( Errc::Failed, "read telemetry config failed", Status::Sys::Errno, read_err );
        }
        if ( nread > kMaxConfigBytes )
        {
            return Status( Errc::Invalid, "telemetry config exceeds 65536 bytes" );
        }

        TelemetryConfig tmp_cfg {};
        const int rc = ::ini_parse_string_length( raw.data(), nread, &ini_entry_handler, &tmp_cfg );
        if ( rc != 0 )
        {
            return Status( Errc::Invalid, "invalid telemetry config key or value" );
        }
        std::string tmp_token;
        const Status val_st = validate_telemetry_config( tmp_cfg, tmp_token );
        if ( !val_st.ok() )
        {
            scrub_string( tmp_token );
            return val_st;
        }
        out_cfg = std::move( tmp_cfg );
        out_token.swap( tmp_token );
        scrub_string( tmp_token );
        return Status();
    }
}  // namespace telemetry
