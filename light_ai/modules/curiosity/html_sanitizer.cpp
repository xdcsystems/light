// SPDX-License-Identifier: MIT
// modules/curiosity/html_sanitizer.cpp
// Deterministic single-pass HTML-to-clean-text sanitizer for untrusted_web content.

#include <algorithm>
#include <array>
#include <charconv>

#include "html_sanitizer.hpp"

namespace light_ai::curiosity
{
    namespace
    {
        constexpr char to_lower_ascii( const char c ) noexcept
        {
            return ( c >= 'A' && c <= 'Z' ) ? static_cast<char>( c + ( 'a' - 'A' ) ) : c;
        }

        constexpr bool is_ascii_ws( const uint32_t cp ) noexcept
        {
            return cp == 0x20u || cp == 0x09u || cp == 0x0Au || cp == 0x0Du || cp == 0x0Cu || cp == 0xA0u;
        }

        constexpr bool is_blocked_codepoint( const uint32_t cp ) noexcept
        {
            if ( cp <= 0x1Fu || ( cp >= 0x7Fu && cp <= 0x9Fu ) )
            {
                return !is_ascii_ws( cp );
            }
            if ( ( cp >= 0x200Bu && cp <= 0x200Fu ) || ( cp >= 0x202Au && cp <= 0x202Eu ) ||
                 ( cp >= 0x2066u && cp <= 0x2069u ) || cp == 0x2060u || cp == 0xFEFFu )
            {
                return true;
            }
            return cp > 0x10FFFFu || ( cp >= 0xD800u && cp <= 0xDFFFu );
        }

        bool is_suppressed_tag( const std::string_view tag_lower ) noexcept
        {
            constexpr std::array<std::string_view, 7u> suppressed = {
                "script", "style", "noscript", "svg", "iframe", "object", "template"
            };
            return std::find( suppressed.begin(), suppressed.end(), tag_lower ) != suppressed.end();
        }

        void append_utf8_codepoint( const uint32_t cp, std::string& out ) noexcept
        {
            if ( cp <= 0x7Fu )
            {
                out.push_back( static_cast<char>( cp ) );
                return;
            }
            if ( cp <= 0x7FFu )
            {
                out.push_back( static_cast<char>( 0xC0u | ( cp >> 6u ) ) );
                out.push_back( static_cast<char>( 0x80u | ( cp & 0x3Fu ) ) );
                return;
            }
            if ( cp <= 0xFFFFu )
            {
                out.push_back( static_cast<char>( 0xE0u | ( cp >> 12u ) ) );
                out.push_back( static_cast<char>( 0x80u | ( ( cp >> 6u ) & 0x3Fu ) ) );
                out.push_back( static_cast<char>( 0x80u | ( cp & 0x3Fu ) ) );
                return;
            }
            out.push_back( static_cast<char>( 0xF0u | ( cp >> 18u ) ) );
            out.push_back( static_cast<char>( 0x80u | ( ( cp >> 12u ) & 0x3Fu ) ) );
            out.push_back( static_cast<char>( 0x80u | ( ( cp >> 6u ) & 0x3Fu ) ) );
            out.push_back( static_cast<char>( 0x80u | ( cp & 0x3Fu ) ) );
        }

        bool decode_utf8_next( const std::string_view s, std::size_t& pos, uint32_t& out_cp ) noexcept
        {
            const auto b0 = static_cast<uint8_t>( s[pos] );
            if ( b0 <= 0x7Fu )
            {
                ++pos;
                out_cp = b0;
                return true;
            }
            if ( ( b0 & 0xE0u ) == 0xC0u && pos + 1u < s.size() )
            {
                const auto b1 = static_cast<uint8_t>( s[pos + 1u] );
                if ( ( b1 & 0xC0u ) == 0x80u )
                {
                    const uint32_t cp = ( static_cast<uint32_t>( b0 & 0x1Fu ) << 6u ) | static_cast<uint32_t>( b1 & 0x3Fu );
                    pos += 2u;
                    out_cp = cp;
                    return cp >= 0x80u;
                }
            }
            if ( ( b0 & 0xF0u ) == 0xE0u && pos + 2u < s.size() )
            {
                const auto b1 = static_cast<uint8_t>( s[pos + 1u] );
                const auto b2 = static_cast<uint8_t>( s[pos + 2u] );
                if ( ( b1 & 0xC0u ) == 0x80u && ( b2 & 0xC0u ) == 0x80u )
                {
                    const uint32_t cp = ( static_cast<uint32_t>( b0 & 0x0Fu ) << 12u ) |
                                        ( static_cast<uint32_t>( b1 & 0x3Fu ) << 6u ) | static_cast<uint32_t>( b2 & 0x3Fu );
                    pos += 3u;
                    out_cp = cp;
                    return cp >= 0x800u && !( cp >= 0xD800u && cp <= 0xDFFFu );
                }
            }
            if ( ( b0 & 0xF8u ) == 0xF0u && pos + 3u < s.size() )
            {
                const auto b1 = static_cast<uint8_t>( s[pos + 1u] );
                const auto b2 = static_cast<uint8_t>( s[pos + 2u] );
                const auto b3 = static_cast<uint8_t>( s[pos + 3u] );
                if ( ( b1 & 0xC0u ) == 0x80u && ( b2 & 0xC0u ) == 0x80u && ( b3 & 0xC0u ) == 0x80u )
                {
                    const uint32_t cp = ( static_cast<uint32_t>( b0 & 0x07u ) << 18u ) |
                                        ( static_cast<uint32_t>( b1 & 0x3Fu ) << 12u ) |
                                        ( static_cast<uint32_t>( b2 & 0x3Fu ) << 6u ) | static_cast<uint32_t>( b3 & 0x3Fu );
                    pos += 4u;
                    out_cp = cp;
                    return cp >= 0x10000u && cp <= 0x10FFFFu;
                }
            }
            ++pos;
            return false;
        }

        bool decode_entity_once( const std::string_view s, std::size_t& pos, uint32_t& out_cp ) noexcept
        {
            const std::size_t semi = s.find( ';', pos + 1u );
            if ( semi == std::string_view::npos || semi - pos > 12u )
            {
                return false;
            }
            const std::string_view ent = s.substr( pos + 1u, semi - pos - 1u );
            constexpr std::array<std::string_view, 7u> named = { "amp", "lt", "gt", "quot", "apos", "#39", "nbsp" };
            constexpr std::array<uint32_t, 7u> named_cp = { '&', '<', '>', '"', '\'', '\'', ' ' };
            for ( std::size_t idx = 0u; idx < named.size(); ++idx )
            {
                if ( ent == named[idx] )
                {
                    pos = semi + 1u;
                    out_cp = named_cp[idx];
                    return true;
                }
            }
            if ( ent.size() >= 2u && ent[0] == '#' )
            {
                const bool is_hex = ( ent[1] == 'x' || ent[1] == 'X' );
                const std::string_view digits = is_hex ? ent.substr( 2u ) : ent.substr( 1u );
                uint32_t cp = 0u;
                const auto [ptr, ec] = std::from_chars( digits.data(), digits.data() + digits.size(), cp, is_hex ? 16 : 10 );
                if ( ec == std::errc{} && ptr == digits.data() + digits.size() && cp != 0u && !is_blocked_codepoint( cp ) )
                {
                    pos = semi + 1u;
                    out_cp = cp;
                    return true;
                }
            }
            return false;
        }

        std::size_t find_tag_end( const std::string_view html, const std::size_t start ) noexcept
        {
            char quote = '\0';
            for ( std::size_t idx = start; idx < html.size(); ++idx )
            {
                const char ch = html[idx];
                if ( quote != '\0' )
                {
                    if ( ch == quote )
                    {
                        quote = '\0';
                    }
                    continue;
                }
                if ( ch == '"' || ch == '\'' )
                {
                    quote = ch;
                    continue;
                }
                if ( ch == '>' )
                {
                    return idx;
                }
            }
            return std::string_view::npos;
        }

        void skip_tag_or_comment(
            const std::string_view html,
            std::size_t& pos,
            std::string& suppressed_tag ) noexcept
        {
            if ( html.substr( pos, 4u ) == "<!--" )
            {
                const std::size_t end_comment = html.find( "-->", pos + 4u );
                pos = ( end_comment == std::string_view::npos ) ? html.size() : ( end_comment + 3u );
                return;
            }
            if ( html.substr( pos, 9u ) == "<![CDATA[" )
            {
                const std::size_t end_cdata = html.find( "]]>", pos + 9u );
                pos = ( end_cdata == std::string_view::npos ) ? html.size() : ( end_cdata + 3u );
                return;
            }
            const std::size_t gt = find_tag_end( html, pos + 1u );
            if ( gt == std::string_view::npos )
            {
                pos = html.size();
                return;
            }
            std::size_t p = pos + 1u;
            const bool is_close = ( p < gt && html[p] == '/' );
            if ( is_close )
            {
                ++p;
            }
            std::string tag_lower;
            while ( p < gt && tag_lower.size() < 16u &&
                    ( ( html[p] >= 'a' && html[p] <= 'z' ) || ( html[p] >= 'A' && html[p] <= 'Z' ) ||
                      ( html[p] >= '0' && html[p] <= '9' ) ) )
            {
                tag_lower.push_back( to_lower_ascii( html[p] ) );
                ++p;
            }
            pos = gt + 1u;
            if ( suppressed_tag.empty() && !is_close && is_suppressed_tag( tag_lower ) )
            {
                suppressed_tag = std::move( tag_lower );
                return;
            }
            if ( !suppressed_tag.empty() && is_close && tag_lower == suppressed_tag )
            {
                suppressed_tag.clear();
            }
        }

        void emit_codepoint(
            const uint32_t cp,
            const uint32_t limit,
            std::string& out,
            uint32_t& count,
            bool& pending_space,
            bool& truncated ) noexcept
        {
            if ( is_blocked_codepoint( cp ) )
            {
                return;
            }
            if ( is_ascii_ws( cp ) )
            {
                if ( count > 0u )
                {
                    pending_space = true;
                }
                return;
            }
            if ( pending_space )
            {
                if ( count >= limit )
                {
                    truncated = true;
                    return;
                }
                out.push_back( ' ' );
                ++count;
                pending_space = false;
            }
            if ( count >= limit )
            {
                truncated = true;
                return;
            }
            append_utf8_codepoint( cp, out );
            ++count;
        }
    }  // namespace

    Status sanitize_html_to_clean_text(
        const std::string_view raw_html,
        const uint32_t max_clean_chars,
        SanitizedTextResult& out_result ) noexcept
    {
        if ( max_clean_chars == 0u )
        {
            return make_status( Errc::Invalid, "curiosity_sanitizer_zero_limit" );
        }
        const uint32_t limit = std::min( max_clean_chars, kCuriositySanitizerHardMaxChars );
        std::string cleaned;
        cleaned.reserve( std::min<std::size_t>( raw_html.size(), static_cast<std::size_t>( limit ) * 2u ) );

        uint32_t cp_count = 0u;
        bool pending_space = false;
        bool truncated = false;
        std::string suppressed_tag;
        std::size_t pos = 0u;

        while ( pos < raw_html.size() && !truncated )
        {
            if ( raw_html[pos] == '<' )
            {
                skip_tag_or_comment( raw_html, pos, suppressed_tag );
                if ( suppressed_tag.empty() && cp_count > 0u )
                {
                    pending_space = true;
                }
                continue;
            }
            if ( !suppressed_tag.empty() )
            {
                ++pos;
                continue;
            }
            uint32_t cp = 0u;
            if ( raw_html[pos] == '&' && decode_entity_once( raw_html, pos, cp ) )
            {
                emit_codepoint( cp, limit, cleaned, cp_count, pending_space, truncated );
                continue;
            }
            if ( decode_utf8_next( raw_html, pos, cp ) )
            {
                emit_codepoint( cp, limit, cleaned, cp_count, pending_space, truncated );
            }
        }

        out_result.clean_text = std::move( cleaned );
        out_result.codepoint_count = cp_count;
        out_result.truncated = truncated;
        return Status{};
    }
}  // namespace light_ai::curiosity
