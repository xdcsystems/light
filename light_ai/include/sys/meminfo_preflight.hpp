// SPDX-License-Identifier: MIT
// include/sys/meminfo_preflight.hpp
// Startup /proc/meminfo preflight check for MemAvailable and CmaFree (fail-closed, zero heap).
#pragma once

#include <cstdint>
#include <string_view>

#include "core/log.hpp"
#include "core/status.hpp"

namespace light_ai::sys
{
    inline constexpr uint64_t kDefaultMinMemAvailableKiB = 600uLL * 1024uLL;  // 600 MiB
    inline constexpr uint64_t kDefaultMinCmaFreeKiB = 150uLL * 1024uLL;       // 150 MiB
    inline constexpr std::string_view kDefaultMeminfoPath = "/proc/meminfo";

    struct MeminfoSnapshot
    {
        uint64_t mem_available_kib = 0uLL;
        uint64_t cma_free_kib = 0uLL;
        bool has_mem_available = false;
        bool has_cma_free = false;
    };

    struct MeminfoThresholds
    {
        uint64_t min_mem_available_kib = kDefaultMinMemAvailableKiB;
        uint64_t min_cma_free_kib = kDefaultMinCmaFreeKiB;
        bool require_cma = true;  // Fail-closed in production; false only under --allow-unlocked-mem
    };

    // Pure parser (zero heap, std::from_chars): parses MemAvailable and optional CmaFree (in kB) from /proc/meminfo.
    // Clears out at entry and returns Errc::Absent if MemAvailable is missing or Errc::Invalid if either line is malformed.
    Status parse_meminfo( std::string_view text, MeminfoSnapshot& out ) noexcept;

    // Pure threshold validator: returns Errc::Absent if required fields are absent, Errc::NoMemory if below floor.
    Status check_meminfo_thresholds( const MeminfoSnapshot& snap,
                                     const MeminfoThresholds& thresholds = MeminfoThresholds{} ) noexcept;

    // Reads meminfo_path, parses MemAvailable and CmaFree, and enforces thresholds (fail-closed).
    // Writes *out_snap only on success (zero error-path mutation). Startup-only (Log streaming may throw).
    Status preflight_meminfo( const Log& log,
                              std::string_view meminfo_path = kDefaultMeminfoPath,
                              const MeminfoThresholds& thresholds = MeminfoThresholds{},
                              MeminfoSnapshot* out_snap = nullptr );
}  // namespace light_ai::sys
