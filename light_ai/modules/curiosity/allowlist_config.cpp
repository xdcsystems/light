// SPDX-License-Identifier: MIT
// modules/curiosity/allowlist_config.cpp
// Fail-closed JSON allowlist loader for light-ai-curiosity (zero exceptions, std::from_chars).

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <charconv>

#include "allowlist_config.hpp"
#include "core/ssrf_ip_check.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::curiosity
{
    namespace
    {
        constexpr std::size_t kMaxAllowlistFileBytes = 65536u;
        constexpr std::size_t kMaxAllowedDomains = 128u;

        constexpr bool is_ws( const char c ) noexcept { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

        void skip_ws( const std::string_view s, std::size_t& pos ) noexcept
        {
            while ( pos < s.size() && is_ws( s[pos] ) )
            {
                ++pos;
            }
        }

        bool parse_json_string( const std::string_view s, std::size_t& pos, std::string& out ) noexcept
        {
            skip_ws( s, pos );
            if ( pos >= s.size() || s[pos] != '"' )
            {
                return false;
            }
            ++pos;
            std::string acc;
            while ( pos < s.size() && s[pos] != '"' )
            {
                const char ch = s[pos];
                if ( static_cast<unsigned char>( ch ) < 0x20u || ch == '\\' )
                {
                    return false;
                }
                acc.push_back( ch );
                ++pos;
            }
            if ( pos >= s.size() || s[pos] != '"' )
            {
                return false;
            }
            ++pos;
            out = std::move( acc );
            return true;
        }

        bool parse_json_u32( const std::string_view s, std::size_t& pos, uint32_t& out ) noexcept
        {
            skip_ws( s, pos );
            const std::size_t start = pos;
            while ( pos < s.size() && s[pos] >= '0' && s[pos] <= '9' )
            {
                ++pos;
            }
            if ( pos == start )
            {
                return false;
            }
            uint32_t val = 0u;
            const auto [ptr, ec] = std::from_chars( s.data() + start, s.data() + pos, val );
            if ( ec != std::errc{} || ptr != s.data() + pos )
            {
                return false;
            }
            out = val;
            return true;
        }

        bool is_valid_allowlist_domain( const std::string_view d ) noexcept
        {
            if ( d.size() < 3u || d.size() > core::kCuriosityMaxHostBytes )
            {
                return false;
            }
            if ( d.back() == '.' || d.find( ".." ) != std::string_view::npos )
            {
                return false;
            }
            const bool has_dot = ( d.find( '.' ) != std::string_view::npos );
            const bool chars_ok = std::all_of( d.begin(), d.end(), []( const char c ) noexcept {
                return ( c >= 'a' && c <= 'z' ) || ( c >= '0' && c <= '9' ) || c == '-' || c == '.';
            } );
            return has_dot && chars_ok;
        }

        bool parse_domains_array( const std::string_view s, std::size_t& pos, std::vector<std::string>& out_domains ) noexcept
        {
            skip_ws( s, pos );
            if ( pos >= s.size() || s[pos] != '[' )
            {
                return false;
            }
            ++pos;
            std::vector<std::string> domains;
            skip_ws( s, pos );
            if ( pos < s.size() && s[pos] == ']' )
            {
                ++pos;
                return false;
            }
            while ( pos < s.size() )
            {
                std::string entry;
                if ( !parse_json_string( s, pos, entry ) || !is_valid_allowlist_domain( entry ) )
                {
                    return false;
                }
                if ( domains.size() >= kMaxAllowedDomains )
                {
                    return false;
                }
                domains.push_back( std::move( entry ) );
                skip_ws( s, pos );
                if ( pos < s.size() && s[pos] == ',' )
                {
                    ++pos;
                    continue;
                }
                if ( pos < s.size() && s[pos] == ']' )
                {
                    ++pos;
                    out_domains = std::move( domains );
                    return true;
                }
                return false;
            }
            return false;
        }

        bool apply_numeric_field(
            const std::string_view key,
            const uint32_t val,
            CuriosityAllowlistConfig& cfg ) noexcept
        {
            constexpr std::array<std::string_view, 5u> keys = {
                "max_redirect_hops",
                "max_raw_bytes",
                "max_clean_chars",
                "request_timeout_ms",
                "max_facts_per_day"
            };
            constexpr std::array<uint32_t, 5u> mins = { 0u, 1u, 1u, 500u, 1u };
            constexpr std::array<uint32_t, 5u> maxs = {
                kCuriosityHardMaxRedirects,
                kCuriosityHardMaxRawBytes,
                kCuriosityHardMaxCleanChars,
                30000u,
                256u
            };
            constexpr std::array<uint32_t CuriosityAllowlistConfig::*, 5u> fields = {
                &CuriosityAllowlistConfig::max_redirect_hops,
                &CuriosityAllowlistConfig::max_raw_bytes,
                &CuriosityAllowlistConfig::max_clean_chars,
                &CuriosityAllowlistConfig::request_timeout_ms,
                &CuriosityAllowlistConfig::max_facts_per_day
            };
            for ( std::size_t idx = 0u; idx < keys.size(); ++idx )
            {
                if ( key == keys[idx] )
                {
                    if ( val < mins[idx] || val > maxs[idx] )
                    {
                        return false;
                    }
                    cfg.*( fields[idx] ) = val;
                    return true;
                }
            }
            return false;
        }

        Status parse_allowlist_field(
            const std::string_view json_text,
            std::size_t& pos,
            CuriosityAllowlistConfig& parsed,
            bool& seen_domains ) noexcept
        {
            std::string key;
            if ( !parse_json_string( json_text, pos, key ) )
            {
                return make_status( Errc::Invalid, "curiosity_allowlist_bad_key" );
            }
            skip_ws( json_text, pos );
            if ( pos >= json_text.size() || json_text[pos] != ':' )
            {
                return make_status( Errc::Invalid, "curiosity_allowlist_expected_colon" );
            }
            ++pos;
            if ( key == "allowed_domains" )
            {
                if ( !parse_domains_array( json_text, pos, parsed.allowed_domains ) )
                {
                    return make_status( Errc::Invalid, "curiosity_allowlist_bad_domains" );
                }
                seen_domains = true;
                return Status{};
            }
            uint32_t num_val = 0u;
            if ( !parse_json_u32( json_text, pos, num_val ) || !apply_numeric_field( key, num_val, parsed ) )
            {
                return make_status( Errc::Invalid, "curiosity_allowlist_bad_field" );
            }
            return Status{};
        }

        bool consume_object_delim( const std::string_view json_text, std::size_t& pos, bool& out_done ) noexcept
        {
            skip_ws( json_text, pos );
            if ( pos >= json_text.size() )
            {
                return false;
            }
            if ( json_text[pos] == ',' )
            {
                ++pos;
                out_done = false;
                return true;
            }
            if ( json_text[pos] == '}' )
            {
                ++pos;
                out_done = true;
                return true;
            }
            return false;
        }
    }  // namespace

    Status parse_allowlist_json( const std::string_view json_text, CuriosityAllowlistConfig& out_cfg ) noexcept
    {
        std::size_t pos = 0u;
        skip_ws( json_text, pos );
        if ( pos >= json_text.size() || json_text[pos] != '{' )
        {
            return make_status( Errc::Invalid, "curiosity_allowlist_expected_object" );
        }
        ++pos;

        CuriosityAllowlistConfig parsed{};
        bool seen_domains = false;
        bool done = false;
        while ( !done && pos < json_text.size() )
        {
            skip_ws( json_text, pos );
            if ( pos < json_text.size() && json_text[pos] == '}' )
            {
                ++pos;
                break;
            }
            const Status field_st = parse_allowlist_field( json_text, pos, parsed, seen_domains );
            if ( !field_st.ok() )
            {
                return field_st;
            }
            if ( !consume_object_delim( json_text, pos, done ) )
            {
                return make_status( Errc::Invalid, "curiosity_allowlist_expected_delim" );
            }
        }

        skip_ws( json_text, pos );
        if ( pos != json_text.size() || !seen_domains || parsed.allowed_domains.empty() )
        {
            return make_status( Errc::Invalid, "curiosity_allowlist_incomplete" );
        }
        out_cfg = std::move( parsed );
        return Status{};
    }

    Status load_allowlist_file( const std::string& path, CuriosityAllowlistConfig& out_cfg ) noexcept
    {
        if ( path.empty() )
        {
            return make_status( Errc::Invalid, "curiosity_allowlist_empty_path" );
        }
        const platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
        if ( !fd.valid() )
        {
            return errno_status( Errc::Lost, "curiosity_allowlist_open_failed", errno );
        }
        struct stat st{};
        if ( ::fstat( fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) || st.st_size <= 0 ||
             static_cast<std::size_t>( st.st_size ) > kMaxAllowlistFileBytes )
        {
            return make_status( Errc::Invalid, "curiosity_allowlist_stat_invalid" );
        }
        std::string content;
        content.reserve( static_cast<std::size_t>( st.st_size ) );
        std::array<char, 4096u> buf{};
        bool eof = false;
        while ( !eof )
        {
            const ssize_t nread = ::read( fd.get(), buf.data(), buf.size() );
            if ( nread < 0 )
            {
                if ( errno == EINTR )
                {
                    continue;
                }
                return errno_status( Errc::Lost, "curiosity_allowlist_read_failed", errno );
            }
            if ( nread == 0 )
            {
                eof = true;
                continue;
            }
            if ( content.size() + static_cast<std::size_t>( nread ) > kMaxAllowlistFileBytes )
            {
                return make_status( Errc::Invalid, "curiosity_allowlist_too_large" );
            }
            content.append( buf.data(), static_cast<std::size_t>( nread ) );
        }
        return parse_allowlist_json( content, out_cfg );
    }

    bool is_host_allowlisted( const std::string_view host, const CuriosityAllowlistConfig& cfg ) noexcept
    {
        return std::any_of(
            cfg.allowed_domains.begin(),
            cfg.allowed_domains.end(),
            [host]( const std::string& entry ) noexcept { return core::host_matches_allowlist_entry( host, entry ); } );
    }
}  // namespace light_ai::curiosity
