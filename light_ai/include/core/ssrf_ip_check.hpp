// SPDX-License-Identifier: MIT
// include/core/ssrf_ip_check.hpp
// Pure C++17 fail-closed SSRF IPv4/IPv6 CIDR validator and strict HTTPS URL parser.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/status.hpp"

namespace light_ai::core
{
    inline constexpr uint16_t kCuriosityHttpsPort = 443u;
    inline constexpr std::size_t kCuriosityMaxUrlBytes = 2048u;
    inline constexpr std::size_t kCuriosityMaxHostBytes = 253u;

    struct ParsedCuriosityUrl
    {
        std::string host;       // ASCII-lowercased hostname (no brackets, no port, no userinfo)
        std::string path_query; // Normalized "/path?query" without "#fragment"
        uint16_t port = kCuriosityHttpsPort;
    };

    // Fail-closed RFC 6890 / RFC 8190 IPv4 check (host-byte-order uint32_t).
    // Returns true ONLY for globally routable public unicast IPv4 addresses.
    [[nodiscard]] bool is_public_ipv4_host_order( uint32_t ipv4_host ) noexcept;

    // Fail-closed RFC 6890 / RFC 8190 / RFC 9637 IPv6 check (16 bytes in network byte order).
    // Enforces Global Unicast 2000::/3 default-deny plus explicit protocol/doc/transition blocks.
    [[nodiscard]] bool is_public_ipv6_bytes( const uint8_t ( &addr )[16] ) noexcept;

    // Parses canonical IPv4 or IPv6 string (rejects zone IDs '%', leading zeros/octal, whitespace).
    // Returns true ONLY if valid and globally routable public unicast.
    [[nodiscard]] bool is_public_ip_string( std::string_view ip_str ) noexcept;

    // Strict HTTPS-only URL parser for curiosity web fetching.
    // Rejects non-https schemes, userinfo ('@'), backslashes, control chars, whitespace,
    // non-443 ports, IP-literal hosts, and URLs > kCuriosityMaxUrlBytes.
    // Normalizes RFC 3986 dot segments and strips '#fragment'. Never mutates out_url on error.
    [[nodiscard]] Status parse_curiosity_https_url( std::string_view raw_url, ParsedCuriosityUrl& out_url ) noexcept;

    // Resolves an HTTP Location redirect reference against an already-validated HTTPS base_url
    // per RFC 3986 Section 5.2 (absolute https://, protocol-relative //host/path, root-relative /path,
    // path-relative sub/page, ./x, ../y, query-only ?q, fragment-only #frag) with Section 5.2.4
    // dot-segment normalization. Enforces strict HTTPS-only (port 443, no IP literals, no userinfo,
    // no backslashes/control chars/whitespace, <= kCuriosityMaxUrlBytes). Never mutates out_url on error.
    [[nodiscard]] Status resolve_curiosity_redirect_url(
        const ParsedCuriosityUrl& base_url,
        std::string_view location,
        ParsedCuriosityUrl& out_url ) noexcept;

    // Matches ASCII-lowercased host against an allowlist domain entry.
    // Exact match ("en.wikipedia.org") or strict subdomain boundary (".wikipedia.org").
    // Prevents raw suffix bypass ("evilwikipedia.org" never matches "wikipedia.org").
    [[nodiscard]] bool host_matches_allowlist_entry( std::string_view host, std::string_view entry ) noexcept;
}  // namespace light_ai::core
