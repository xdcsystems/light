// SPDX-License-Identifier: MIT
// rpath_verify: startup runtime check via dl_iterate_phdr ensuring every loaded
// libavformat/libavcodec/libavutil/libswresample shared object comes strictly from the isolated
// LGPLv3 prefix (/opt/light_ai/deps/lib/), never from /usr/local/lib/.

#pragma once

#include <string_view>

#include "core/log.hpp"
#include "core/status.hpp"

namespace light_ai::sys
{
    inline constexpr std::string_view kDefaultDepsLibPrefix = "/opt/light_ai/deps/lib/";

    struct RpathScanState
    {
        std::string_view expected_prefix {};
        const Log* log = nullptr;
        int checked_count = 0;
        int mismatch_count = 0;
    };

    // Pure predicate for unit testing: returns true if path is not a libav{format,codec,util}/libswresample
    // shared object, or if it resides directly under expected_prefix.
    bool is_allowed_libav_path( std::string_view path, std::string_view expected_prefix ) noexcept;

    // Walks loaded ELF shared objects via dl_iterate_phdr and fails if any libav*
    // library was loaded outside expected_prefix.
    Status verify_ffmpeg_rpath( std::string_view expected_prefix, const Log& log ) noexcept;
}  // namespace light_ai::sys
