// SPDX-License-Identifier: MIT
// rpath_verify: startup runtime check via dl_iterate_phdr ensuring every loaded
// libavformat/libavcodec/libavutil/libswresample shared object comes strictly from the isolated
// LGPLv3 prefix (/opt/light_ai/deps/lib/), never from /usr/local/lib/.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/log.hpp"
#include "core/status.hpp"

namespace light_ai::sys
{
    inline constexpr std::string_view kDefaultDepsLibPrefix = "/opt/light_ai/deps/lib/";
    inline constexpr std::size_t kRpathMaxRecordedMismatches = 8u;
    inline constexpr std::size_t kRpathMaxPathBytes = 256u;

    struct RpathScanState
    {
        std::string_view expected_prefix {};
        int checked_count = 0;
        std::array<std::array<char, kRpathMaxPathBytes>, kRpathMaxRecordedMismatches> mismatches {};
        std::size_t recorded_mismatches = 0u;
        uint32_t total_mismatches = 0u;
    };

    // Pure predicate for unit testing: returns true if path is not a libav{format,codec,util}/libswresample
    // shared object, or if it resides directly under expected_prefix.
    bool is_allowed_libav_path( std::string_view path, std::string_view expected_prefix ) noexcept;

    // Walks loaded ELF shared objects via dl_iterate_phdr and fails if any libav*
    // library was loaded outside expected_prefix. Startup-only and not noexcept: the Log streaming after the scan may
    // throw (e.g. std::bad_alloc); callers (main.cpp, telemetry_main.cpp) run it inside their startup try block.
    Status verify_ffmpeg_rpath( std::string_view expected_prefix, const Log& log );
}  // namespace light_ai::sys
