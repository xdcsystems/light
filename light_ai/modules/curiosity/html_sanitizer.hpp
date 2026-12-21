// SPDX-License-Identifier: MIT
// modules/curiosity/html_sanitizer.hpp
// Deterministic single-pass HTML-to-clean-text sanitizer for untrusted_web content.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/status.hpp"

namespace light_ai::curiosity
{
    inline constexpr uint32_t kCuriositySanitizerHardMaxChars = 1536u;

    struct SanitizedTextResult
    {
        std::string clean_text;
        uint32_t codepoint_count = 0u;
        bool truncated = false;
    };

    // Strips <script>/<style>/<noscript>/<svg>/<iframe>/<object>/<embed>/<template> subtrees
    // and HTML comments, decodes standard named & numeric entities exactly ONCE (no double
    // unescaping), removes C0/C1 control and zero-width/bidi spoofing characters, collapses
    // whitespace, and clamps to <= min(max_clean_chars, 1536) valid UTF-8 codepoints without
    // splitting multi-byte sequences. Never mutates out_result on error.
    [[nodiscard]] Status sanitize_html_to_clean_text(
        std::string_view raw_html,
        uint32_t max_clean_chars,
        SanitizedTextResult& out_result ) noexcept;
}  // namespace light_ai::curiosity
