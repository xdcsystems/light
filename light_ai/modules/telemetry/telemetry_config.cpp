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
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>

#include "ini.h"
#include "telemetry_config.hpp"

namespace telemetry
{
    namespace
    {
        std::string trim_whitespace( const std::string& s )
        {
            size_t begin = 0u;
            while ( begin < s.size() && std::isspace( static_cast<unsigned char>( s[begin] ) ) != 0 )
            {
                ++begin;
            }
            size_t end = s.size();
            while ( end > begin && std::isspace( static_cast<unsigned char>( s[end - 1u] ) ) != 0 )
            {
                --end;
            }
            return s.substr( begin, end - begin );
        }

        bool parse_u32_range( const char* const text, const uint32_t min_val, const uint32_t max_val, uint32_t& out_val ) noexcept
        {
            if ( text == nullptr || text[0] == '\0' )
            {
                return false;
            }
            const std::string trimmed = trim_whitespace( text );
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

        bool apply_string_field( TelemetryConfig& cfg, const std::string& key, const char* const value )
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

        int apply_numeric_field( TelemetryConfig& cfg, const std::string& key, const char* const value )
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

        int ini_entry_handler( void* const user, const char* const section, const char* const name, const char* const value )
        {
            if ( user == nullptr )
            {
                return 0;
            }
            if ( name == nullptr || value == nullptr )
            {
                return 1;
            }
            if ( section != nullptr && section[0] != '\0' && std::string( section ) != "telemetry" )
            {
                return 0;
            }
            TelemetryConfig* const cfg = static_cast<TelemetryConfig*>( user );
            const std::string key( name );
            if ( apply_string_field( *cfg, key, value ) )
            {
                return 1;
            }
            return apply_numeric_field( *cfg, key, value );
        }
    }  // namespace

    bool is_loopback_address( const std::string& host ) noexcept
    {
        if ( host == "localhost" )
        {
            return true;
        }
        in_addr a4 {};
        if ( ::inet_pton( AF_INET, host.c_str(), &a4 ) == 1 )
        {
            const uint32_t h_addr = ntohl( a4.s_addr );
            return ( h_addr & 0xFF000000u ) == 0x7F000000u;
        }
        in6_addr a6 {};
        if ( ::inet_pton( AF_INET6, host.c_str(), &a6 ) == 1 )
        {
            return IN6_IS_ADDR_LOOPBACK( &a6 ) != 0;
        }
        return false;
    }

    bool constant_time_equals( const std::string& expected, const std::string& candidate ) noexcept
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
        out_token.clear();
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
        if ( st.st_size <= 0 || st.st_size > 4096 )
        {
            ::close( fd );
            return Status( Errc::Invalid, "token_file size out of range (1..4096)" );
        }

        std::array<char, 4096> buf {};
        const ssize_t nread = ::read( fd, buf.data(), static_cast<size_t>( st.st_size ) );
        const int read_err = errno;
        ::close( fd );
        if ( nread <= 0 )
        {
            return Status( Errc::Failed, "read token_file failed", Status::Sys::Errno, read_err );
        }
        out_token = trim_whitespace( std::string( buf.data(), static_cast<size_t>( nread ) ) );
        if ( out_token.empty() )
        {
            return Status( Errc::Invalid, "token_file is empty after trimming whitespace" );
        }
        return Status();
    }

    Status validate_telemetry_config( const TelemetryConfig& cfg, std::string& out_token ) noexcept
    {
        out_token.clear();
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

        const bool loopback = is_loopback_address( cfg.bind_host );
        if ( !loopback && cfg.token_file.empty() )
        {
            return Status( Errc::Invalid, "non-loopback bind_host requires a 0600 token_file for Bearer authentication" );
        }
        if ( !cfg.token_file.empty() )
        {
            return load_bearer_token( cfg.token_file, out_token );
        }
        return Status();
    }

    Status load_telemetry_config( const std::string& path, TelemetryConfig& out_cfg, std::string& out_token )
    {
        out_cfg = TelemetryConfig {};
        out_token.clear();
        if ( path.empty() )
        {
            return Status( Errc::Invalid, "config path is empty" );
        }
        const int rc = ::ini_parse( path.c_str(), &ini_entry_handler, &out_cfg );
        if ( rc < 0 )
        {
            return Status( Errc::Absent, "cannot open telemetry config file" );
        }
        if ( rc > 0 )
        {
            return Status( Errc::Invalid, "invalid telemetry config key or value" );
        }
        return validate_telemetry_config( out_cfg, out_token );
    }
}  // namespace telemetry
