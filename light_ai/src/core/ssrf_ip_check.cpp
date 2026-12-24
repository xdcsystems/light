// SPDX-License-Identifier: MIT
// src/core/ssrf_ip_check.cpp
// Pure C++17 fail-closed SSRF IPv4/IPv6 CIDR validator and strict HTTPS URL parser.

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/ssrf_ip_check.hpp"

namespace light_ai::core
{
    namespace
    {
        constexpr uint32_t make_ipv4(
            const uint8_t a,
            const uint8_t b,
            const uint8_t c,
            const uint8_t d ) noexcept
        {
            return ( static_cast<uint32_t>( a ) << 24u ) | ( static_cast<uint32_t>( b ) << 16u ) |
                   ( static_cast<uint32_t>( c ) << 8u ) | static_cast<uint32_t>( d );
        }

        constexpr bool match_ipv4_cidr(
            const uint32_t ip,
            const uint32_t net,
            const uint32_t prefix_len ) noexcept
        {
            const uint32_t mask = ( prefix_len == 0u ) ? 0u : ( ~0u << ( 32u - prefix_len ) );
            return ( ip & mask ) == ( net & mask );
        }

        constexpr bool is_ascii_alpha( const char c ) noexcept
        {
            return ( c >= 'a' && c <= 'z' ) || ( c >= 'A' && c <= 'Z' );
        }

        constexpr bool is_ascii_digit( const char c ) noexcept { return c >= '0' && c <= '9'; }

        constexpr bool is_ascii_upper( const char c ) noexcept { return c >= 'A' && c <= 'Z'; }

        constexpr char to_ascii_lower( const char c ) noexcept
        {
            return is_ascii_upper( c ) ? static_cast<char>( c + ( 'a' - 'A' ) ) : c;
        }

        constexpr bool is_valid_host_char( const char c ) noexcept
        {
            return is_ascii_alpha( c ) || is_ascii_digit( c ) || c == '-' || c == '.';
        }

        bool has_forbidden_url_char( const std::string_view raw_url ) noexcept
        {
            return std::any_of( raw_url.begin(), raw_url.end(), []( const char ch ) noexcept {
                const auto u = static_cast<unsigned char>( ch );
                return u <= 0x20u || u == 0x7Fu || ch == '\\';
            } );
        }

        bool has_scheme_prefix( const std::string_view ref ) noexcept
        {
            if ( ref.empty() || !is_ascii_alpha( ref.front() ) )
            {
                return false;
            }
            for ( std::size_t i = 1u; i < ref.size(); ++i )
            {
                const char c = ref[i];
                if ( c == ':' )
                {
                    return true;
                }
                if ( !is_ascii_alpha( c ) && !is_ascii_digit( c ) && c != '+' && c != '-' && c != '.' )
                {
                    return false;
                }
            }
            return false;
        }

        void apply_dot_segment(
            const std::string_view seg,
            const bool has_slash,
            std::vector<std::string_view>& segments,
            bool& trailing_slash ) noexcept
        {
            if ( seg == "." )
            {
                trailing_slash = !has_slash;
                return;
            }
            if ( seg == ".." )
            {
                if ( !segments.empty() )
                {
                    segments.pop_back();
                }
                trailing_slash = !has_slash;
                return;
            }
            segments.push_back( seg );
            trailing_slash = false;
        }

        std::string join_path_segments(
            const std::vector<std::string_view>& segments,
            const bool trailing_slash,
            const std::size_t reserve_hint ) noexcept
        {
            std::string out = "/";
            out.reserve( reserve_hint + 1u );
            for ( std::size_t i = 0u; i < segments.size(); ++i )
            {
                if ( i > 0u )
                {
                    out.push_back( '/' );
                }
                out.append( segments[i] );
            }
            if ( trailing_slash && !segments.empty() )
            {
                out.push_back( '/' );
            }
            return out;
        }

        std::string remove_dot_segments( const std::string_view raw_path ) noexcept
        {
            std::vector<std::string_view> segments;
            bool trailing_slash = false;
            std::size_t pos = ( !raw_path.empty() && raw_path.front() == '/' ) ? 1u : 0u;
            while ( pos <= raw_path.size() )
            {
                if ( pos == raw_path.size() )
                {
                    trailing_slash = true;
                    break;
                }
                const std::size_t slash = raw_path.find( '/', pos );
                const bool has_slash = ( slash != std::string_view::npos );
                const std::string_view seg = has_slash ? raw_path.substr( pos, slash - pos ) : raw_path.substr( pos );
                apply_dot_segment( seg, has_slash, segments, trailing_slash );
                if ( !has_slash )
                {
                    break;
                }
                pos = slash + 1u;
            }
            return join_path_segments( segments, trailing_slash, raw_path.size() );
        }

        std::string normalize_path_query( const std::string_view raw_pq ) noexcept
        {
            const std::size_t q_pos = raw_pq.find( '?' );
            const std::string_view raw_path = ( q_pos == std::string_view::npos ) ? raw_pq : raw_pq.substr( 0u, q_pos );
            const std::string_view raw_query = ( q_pos == std::string_view::npos ) ? std::string_view{} : raw_pq.substr( q_pos );
            std::string normalized = remove_dot_segments( raw_path );
            normalized.append( raw_query );
            return normalized;
        }

        std::string_view extract_path_only( const std::string_view path_query ) noexcept
        {
            const std::size_t q_pos = path_query.find( '?' );
            return ( q_pos == std::string_view::npos ) ? path_query : path_query.substr( 0u, q_pos );
        }

        std::string resolve_relative_path_query(
            const std::string_view base_path_query,
            const std::string_view ref_no_frag ) noexcept
        {
            if ( ref_no_frag.empty() )
            {
                return normalize_path_query( base_path_query );
            }
            if ( ref_no_frag.front() == '?' )
            {
                std::string merged( extract_path_only( base_path_query ) );
                merged.append( ref_no_frag );
                return normalize_path_query( merged );
            }
            if ( ref_no_frag.front() == '/' )
            {
                return normalize_path_query( ref_no_frag );
            }
            const std::string_view base_path = extract_path_only( base_path_query );
            const std::size_t last_slash = base_path.rfind( '/' );
            const std::string_view base_dir =
                ( last_slash == std::string_view::npos ) ? std::string_view( "/" ) : base_path.substr( 0u, last_slash + 1u );
            std::string merged( base_dir );
            merged.append( ref_no_frag );
            return normalize_path_query( merged );
        }

        bool parse_strict_ipv4( const std::string_view s, uint32_t& out_host_order ) noexcept
        {
            uint32_t octets[4]{};
            std::size_t pos = 0u;
            for ( std::size_t i = 0u; i < 4u; ++i )
            {
                const std::size_t dot = ( i < 3u ) ? s.find( '.', pos ) : s.size();
                if ( dot == std::string_view::npos || dot <= pos || dot - pos > 3u )
                {
                    return false;
                }
                const std::string_view part = s.substr( pos, dot - pos );
                if ( part.size() > 1u && part[0] == '0' )
                {
                    return false;  // Reject octal/leading-zero ambiguity
                }
                uint32_t val = 0u;
                const auto [ptr, ec] = std::from_chars( part.data(), part.data() + part.size(), val );
                if ( ec != std::errc{} || ptr != part.data() + part.size() || val > 255u )
                {
                    return false;
                }
                octets[i] = val;
                pos = ( i < 3u ) ? ( dot + 1u ) : s.size();
            }
            if ( pos != s.size() )
            {
                return false;
            }
            out_host_order = make_ipv4(
                static_cast<uint8_t>( octets[0] ),
                static_cast<uint8_t>( octets[1] ),
                static_cast<uint8_t>( octets[2] ),
                static_cast<uint8_t>( octets[3] ) );
            return true;
        }

        bool parse_ipv6_hextet( const std::string_view tok, uint16_t& out_val ) noexcept
        {
            if ( tok.empty() || tok.size() > 4u )
            {
                return false;
            }
            uint32_t val = 0u;
            const auto [ptr, ec] = std::from_chars( tok.data(), tok.data() + tok.size(), val, 16 );
            if ( ec != std::errc{} || ptr != tok.data() + tok.size() || val > 0xFFFFu )
            {
                return false;
            }
            out_val = static_cast<uint16_t>( val );
            return true;
        }

        bool append_ipv4_tail(
            const std::string_view tok,
            std::array<uint16_t, 8u>& out_groups,
            std::size_t& out_count ) noexcept
        {
            uint32_t v4 = 0u;
            if ( out_count + 2u > 8u || !parse_strict_ipv4( tok, v4 ) )
            {
                return false;
            }
            out_groups[out_count++] = static_cast<uint16_t>( v4 >> 16u );
            out_groups[out_count++] = static_cast<uint16_t>( v4 & 0xFFFFu );
            return true;
        }

        bool parse_ipv6_half(
            const std::string_view half,
            std::array<uint16_t, 8u>& out_groups,
            std::size_t& out_count ) noexcept
        {
            out_count = 0u;
            std::size_t pos = 0u;
            while ( pos < half.size() )
            {
                const std::size_t colon = half.find( ':', pos );
                const bool is_last = ( colon == std::string_view::npos );
                const std::string_view tok = is_last ? half.substr( pos ) : half.substr( pos, colon - pos );
                if ( is_last && tok.find( '.' ) != std::string_view::npos )
                {
                    return append_ipv4_tail( tok, out_groups, out_count );
                }
                uint16_t hextet = 0u;
                if ( out_count >= 8u || !parse_ipv6_hextet( tok, hextet ) )
                {
                    return false;
                }
                out_groups[out_count++] = hextet;
                if ( is_last )
                {
                    return true;
                }
                pos = colon + 1u;
                if ( pos == half.size() )
                {
                    return false;
                }
            }
            return true;
        }

        bool parse_strict_ipv6( const std::string_view s, uint8_t ( &out_bytes )[16] ) noexcept
        {
            if ( s.empty() || s.find( ':' ) == std::string_view::npos || s.find( '%' ) != std::string_view::npos )
            {
                return false;
            }
            const std::size_t dcolon = s.find( "::" );
            std::array<uint16_t, 8u> left{};
            std::array<uint16_t, 8u> right{};
            std::size_t left_n = 0u;
            std::size_t right_n = 0u;

            if ( dcolon == std::string_view::npos )
            {
                if ( !parse_ipv6_half( s, left, left_n ) || left_n != 8u )
                {
                    return false;
                }
            }
            if ( dcolon != std::string_view::npos )
            {
                if ( s.find( "::", dcolon + 2u ) != std::string_view::npos )
                {
                    return false;
                }
                if ( !parse_ipv6_half( s.substr( 0u, dcolon ), left, left_n ) ||
                     !parse_ipv6_half( s.substr( dcolon + 2u ), right, right_n ) || left_n + right_n >= 8u )
                {
                    return false;
                }
            }

            std::array<uint16_t, 8u> full{};
            for ( std::size_t i = 0u; i < left_n; ++i )
            {
                full[i] = left[i];
            }
            for ( std::size_t i = 0u; i < right_n; ++i )
            {
                full[8u - right_n + i] = right[i];
            }
            for ( std::size_t i = 0u; i < 8u; ++i )
            {
                out_bytes[i * 2u] = static_cast<uint8_t>( full[i] >> 8u );
                out_bytes[i * 2u + 1u] = static_cast<uint8_t>( full[i] & 0xFFu );
            }
            return true;
        }

        bool is_numeric_or_hex_label( const std::string_view label ) noexcept
        {
            if ( label.empty() )
            {
                return true;
            }
            if ( label.size() >= 2u && label[0] == '0' && ( label[1] == 'x' || label[1] == 'X' ) )
            {
                return true;
            }
            return std::all_of( label.begin(), label.end(), []( const char ch ) noexcept {
                return ch >= '0' && ch <= '9';
            } );
        }

        bool is_ip_literal_host( const std::string_view host ) noexcept
        {
            if ( host.empty() || host.find( ':' ) != std::string_view::npos )
            {
                return true;
            }
            uint32_t v4 = 0u;
            if ( parse_strict_ipv4( host, v4 ) )
            {
                return true;
            }
            const std::size_t last_dot = host.rfind( '.' );
            const std::string_view last_label =
                ( last_dot == std::string_view::npos ) ? host : host.substr( last_dot + 1u );
            return is_numeric_or_hex_label( last_label );
        }

        bool parse_and_validate_host( const std::string_view authority, std::string& out_host, uint16_t& out_port ) noexcept
        {
            if ( authority.empty() || authority.find( '@' ) != std::string_view::npos )
            {
                return false;
            }
            if ( authority.find( '[' ) != std::string_view::npos || authority.find( ']' ) != std::string_view::npos )
            {
                return false;
            }
            std::string_view host_part = authority;
            uint16_t port = kCuriosityHttpsPort;
            const std::size_t colon = authority.find( ':' );
            if ( colon != std::string_view::npos )
            {
                host_part = authority.substr( 0u, colon );
                const std::string_view port_part = authority.substr( colon + 1u );
                if ( port_part != "443" )
                {
                    return false;
                }
                port = kCuriosityHttpsPort;
            }
            if ( host_part.empty() || host_part.size() > kCuriosityMaxHostBytes || host_part.front() == '.' ||
                 host_part.back() == '.' || host_part.find( ".." ) != std::string_view::npos )
            {
                return false;
            }
            if ( !std::all_of( host_part.begin(), host_part.end(), is_valid_host_char ) )
            {
                return false;
            }
            std::string lower_host;
            lower_host.reserve( host_part.size() );
            for ( const char ch : host_part )
            {
                lower_host.push_back( to_ascii_lower( ch ) );
            }
            if ( is_ip_literal_host( lower_host ) )
            {
                return false;
            }
            out_host = std::move( lower_host );
            out_port = port;
            return true;
        }
    }  // namespace

    bool is_public_ipv4_host_order( const uint32_t ipv4_host ) noexcept
    {
        const bool blocked_low =
            match_ipv4_cidr( ipv4_host, make_ipv4( 0u, 0u, 0u, 0u ), 8u ) ||       // 0.0.0.0/8 unspecified
            match_ipv4_cidr( ipv4_host, make_ipv4( 10u, 0u, 0u, 0u ), 8u ) ||      // 10.0.0.0/8 RFC1918
            match_ipv4_cidr( ipv4_host, make_ipv4( 100u, 64u, 0u, 0u ), 10u ) ||   // 100.64.0.0/10 CGNAT
            match_ipv4_cidr( ipv4_host, make_ipv4( 127u, 0u, 0u, 0u ), 8u ) ||     // 127.0.0.0/8 loopback
            match_ipv4_cidr( ipv4_host, make_ipv4( 169u, 254u, 0u, 0u ), 16u ) ||  // 169.254.0.0/16 link-local/IMDS
            match_ipv4_cidr( ipv4_host, make_ipv4( 172u, 16u, 0u, 0u ), 12u );     // 172.16.0.0/12 RFC1918
        if ( blocked_low )
        {
            return false;
        }
        const bool blocked_high =
            match_ipv4_cidr( ipv4_host, make_ipv4( 192u, 0u, 0u, 0u ), 24u ) ||     // 192.0.0.0/24 IETF protocol
            match_ipv4_cidr( ipv4_host, make_ipv4( 192u, 0u, 2u, 0u ), 24u ) ||     // 192.0.2.0/24 TEST-NET-1
            match_ipv4_cidr( ipv4_host, make_ipv4( 192u, 88u, 99u, 0u ), 24u ) ||   // 192.88.99.0/24 6to4 relay
            match_ipv4_cidr( ipv4_host, make_ipv4( 192u, 168u, 0u, 0u ), 16u ) ||   // 192.168.0.0/16 RFC1918
            match_ipv4_cidr( ipv4_host, make_ipv4( 198u, 18u, 0u, 0u ), 15u ) ||    // 198.18.0.0/15 benchmarking
            match_ipv4_cidr( ipv4_host, make_ipv4( 198u, 51u, 100u, 0u ), 24u ) ||  // 198.51.100.0/24 TEST-NET-2
            match_ipv4_cidr( ipv4_host, make_ipv4( 203u, 0u, 113u, 0u ), 24u ) ||   // 203.0.113.0/24 TEST-NET-3
            match_ipv4_cidr( ipv4_host, make_ipv4( 224u, 0u, 0u, 0u ), 4u ) ||      // 224.0.0.0/4 multicast
            match_ipv4_cidr( ipv4_host, make_ipv4( 240u, 0u, 0u, 0u ), 4u );        // 240.0.0.0/4 reserved/broadcast
        return !blocked_high;
    }

    bool is_public_ipv6_bytes( const uint8_t ( &addr )[16] ) noexcept
    {
        if ( ( addr[0] & 0xE0u ) != 0x20u )
        {
            return false;
        }
        if ( addr[0] == 0x20u && addr[1] == 0x01u && ( addr[2] & 0xFEu ) == 0x00u )
        {
            return false;
        }
        if ( addr[0] == 0x20u && addr[1] == 0x01u && addr[2] == 0x0Du && addr[3] == 0xB8u )
        {
            return false;
        }
        if ( addr[0] == 0x20u && addr[1] == 0x02u )
        {
            return false;
        }
        if ( addr[0] == 0x3Fu && addr[1] == 0xFFu && ( addr[2] & 0xF0u ) == 0x00u )
        {
            return false;
        }
        return true;
    }

    bool is_public_ip_string( const std::string_view ip_str ) noexcept
    {
        if ( ip_str.empty() || ip_str.size() >= 64u || ip_str.find( '%' ) != std::string_view::npos )
        {
            return false;
        }
        uint32_t v4 = 0u;
        if ( parse_strict_ipv4( ip_str, v4 ) )
        {
            return is_public_ipv4_host_order( v4 );
        }
        uint8_t v6[16]{};
        if ( parse_strict_ipv6( ip_str, v6 ) )
        {
            return is_public_ipv6_bytes( v6 );
        }
        return false;
    }

    Status parse_curiosity_https_url( const std::string_view raw_url, ParsedCuriosityUrl& out_url ) noexcept
    {
        constexpr std::string_view https_prefix = "https://";
        if ( raw_url.size() <= https_prefix.size() || raw_url.size() > kCuriosityMaxUrlBytes )
        {
            return make_status( Errc::Invalid, "curiosity_url_length_invalid" );
        }
        if ( raw_url.substr( 0u, https_prefix.size() ) != https_prefix || has_forbidden_url_char( raw_url ) )
        {
            return make_status( Errc::Invalid, "curiosity_url_scheme_or_chars_invalid" );
        }
        const std::string_view no_scheme = raw_url.substr( https_prefix.size() );
        const std::size_t hash_pos = no_scheme.find( '#' );
        const std::string_view without_frag = ( hash_pos == std::string_view::npos ) ? no_scheme : no_scheme.substr( 0u, hash_pos );
        const std::size_t delim_pos = without_frag.find_first_of( "/?" );
        const std::string_view authority =
            ( delim_pos == std::string_view::npos ) ? without_frag : without_frag.substr( 0u, delim_pos );

        std::string parsed_host;
        uint16_t parsed_port = kCuriosityHttpsPort;
        if ( !parse_and_validate_host( authority, parsed_host, parsed_port ) )
        {
            return make_status( Errc::Invalid, "curiosity_url_authority_invalid" );
        }

        std::string raw_pq = "/";
        if ( delim_pos != std::string_view::npos )
        {
            if ( without_frag[delim_pos] == '/' )
            {
                raw_pq.assign( without_frag.substr( delim_pos ) );
            }
            if ( without_frag[delim_pos] == '?' )
            {
                raw_pq.append( without_frag.substr( delim_pos ) );
            }
        }
        out_url.host = std::move( parsed_host );
        out_url.path_query = normalize_path_query( raw_pq );
        out_url.port = parsed_port;
        return Status{};
    }

    Status resolve_curiosity_redirect_url(
        const ParsedCuriosityUrl& base_url,
        const std::string_view location,
        ParsedCuriosityUrl& out_url ) noexcept
    {
        constexpr std::string_view https_prefix = "https://";
        if ( base_url.host.empty() || base_url.port != kCuriosityHttpsPort || base_url.path_query.empty() ||
             base_url.path_query.front() != '/' || has_forbidden_url_char( base_url.host ) ||
             has_forbidden_url_char( base_url.path_query ) )
        {
            return make_status( Errc::Invalid, "curiosity_redirect_base_invalid" );
        }
        if ( location.empty() || location.size() > kCuriosityMaxUrlBytes || has_forbidden_url_char( location ) )
        {
            return make_status( Errc::Invalid, "curiosity_redirect_location_invalid" );
        }
        if ( location.size() >= https_prefix.size() && location.substr( 0u, https_prefix.size() ) == https_prefix )
        {
            return parse_curiosity_https_url( location, out_url );
        }
        if ( location.size() >= 2u && location[0] == '/' && location[1] == '/' )
        {
            if ( location.size() == 2u || location[2] == '/' )
            {
                return make_status( Errc::Invalid, "curiosity_redirect_empty_authority" );
            }
            constexpr std::string_view https_scheme = "https:";
            if ( https_scheme.size() + location.size() > kCuriosityMaxUrlBytes )
            {
                return make_status( Errc::Invalid, "curiosity_redirect_url_too_long" );
            }
            std::string candidate( https_scheme );
            candidate.append( location );
            return parse_curiosity_https_url( candidate, out_url );
        }
        if ( has_scheme_prefix( location ) )
        {
            return make_status( Errc::Invalid, "curiosity_redirect_non_https_scheme" );
        }

        const std::size_t hash_pos = location.find( '#' );
        const std::string_view ref = ( hash_pos == std::string_view::npos ) ? location : location.substr( 0u, hash_pos );
        std::string resolved_pq = resolve_relative_path_query( base_url.path_query, ref );
        if ( https_prefix.size() + base_url.host.size() + resolved_pq.size() > kCuriosityMaxUrlBytes )
        {
            return make_status( Errc::Invalid, "curiosity_redirect_url_too_long" );
        }

        out_url.host = base_url.host;
        out_url.path_query = std::move( resolved_pq );
        out_url.port = kCuriosityHttpsPort;
        return Status{};
    }

    bool host_matches_allowlist_entry( const std::string_view host, const std::string_view entry ) noexcept
    {
        if ( host.empty() || entry.empty() )
        {
            return false;
        }
        if ( entry.front() == '.' )
        {
            const std::size_t suffix_len = entry.size();
            if ( host.size() <= suffix_len )
            {
                return false;
            }
            return host.substr( host.size() - suffix_len ) == entry;
        }
        return host == entry;
    }
}  // namespace light_ai::core
