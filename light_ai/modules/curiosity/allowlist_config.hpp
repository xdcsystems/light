// SPDX-License-Identifier: MIT
// modules/curiosity/allowlist_config.hpp
// Fail-closed JSON allowlist loader for light-ai-curiosity (zero exceptions, std::from_chars).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace light_ai::curiosity
{
    inline constexpr uint32_t kCuriosityHardMaxRedirects = 3u;
    inline constexpr uint32_t kCuriosityHardMaxCleanChars = 1536u;
    inline constexpr uint32_t kCuriosityHardMaxRawBytes = 524288u;

    struct CuriosityAllowlistConfig
    {
        std::vector<std::string> allowed_domains;
        uint32_t max_redirect_hops = kCuriosityHardMaxRedirects;
        uint32_t max_raw_bytes = 262144u;
        uint32_t max_clean_chars = kCuriosityHardMaxCleanChars;
        uint32_t request_timeout_ms = 8000u;
        uint32_t max_facts_per_day = 24u;
    };

    // Parses JSON allowlist text into out_cfg. Fail-closed: rejects empty domain list,
    // invalid domain syntax, or out-of-range limits. Never mutates out_cfg on error.
    [[nodiscard]] Status parse_allowlist_json( std::string_view json_text, CuriosityAllowlistConfig& out_cfg ) noexcept;

    // Reads allowlist file (<= 64 KiB) from path and parses it via parse_allowlist_json.
    [[nodiscard]] Status load_allowlist_file( const std::string& path, CuriosityAllowlistConfig& out_cfg ) noexcept;

    // Returns true iff ASCII-lowercased host matches at least one allowlist entry.
    [[nodiscard]] bool is_host_allowlisted( std::string_view host, const CuriosityAllowlistConfig& cfg ) noexcept;
}  // namespace light_ai::curiosity
