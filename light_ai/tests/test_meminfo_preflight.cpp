// SPDX-License-Identifier: MIT
// Unit tests for sys/meminfo_preflight.hpp (/proc/meminfo parsing, thresholds, fail-closed error paths).

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "check.hpp"
#include "core/log.hpp"
#include "suites.hpp"
#include "sys/meminfo_preflight.hpp"

namespace
{
    namespace fs = std::filesystem;

    void check_parse_and_thresholds( TestRun& t )
    {
        const std::string valid_text =
            "MemTotal:        8000000 kB\r\n"
            "MemFree:         2000000 kB\r\n"
            "MemAvailable:    1024000 kB\r\n"
            "CmaTotal:         524288 kB\n"
            "CmaFree:          262144 kB\n";

        light_ai::sys::MeminfoSnapshot snap {};
        const Status st_ok = light_ai::sys::parse_meminfo( valid_text, snap );
        CHECK( t, st_ok.ok() );
        CHECK( t, snap.has_mem_available );
        CHECK( t, snap.has_cma_free );
        CHECK_EQ( t, snap.mem_available_kib, 1024000uLL );
        CHECK_EQ( t, snap.cma_free_kib, 262144uLL );
        CHECK( t, light_ai::sys::check_meminfo_thresholds( snap ).ok() );

        // Empty input -> Errc::Absent
        const Status st_empty = light_ai::sys::parse_meminfo( "", snap );
        CHECK_EQ( t, static_cast<int>( st_empty.code() ), static_cast<int>( Errc::Absent ) );
        CHECK( t, !snap.has_mem_available );
        CHECK( t, !snap.has_cma_free );

        // Missing CmaFree -> parse succeeds with has_cma_free == false;
        // default check (require_cma=true) fails closed with Errc::Absent,
        // while require_cma=false (dev/CI non-CMA host) succeeds.
        const Status st_missing_cma = light_ai::sys::parse_meminfo( "MemAvailable: 1024000 kB\n", snap );
        CHECK( t, st_missing_cma.ok() );
        CHECK( t, snap.has_mem_available );
        CHECK( t, !snap.has_cma_free );
        CHECK_EQ( t, static_cast<int>( light_ai::sys::check_meminfo_thresholds( snap ).code() ),
                  static_cast<int>( Errc::Absent ) );
        light_ai::sys::MeminfoThresholds non_cma_thr {};
        non_cma_thr.require_cma = false;
        CHECK( t, light_ai::sys::check_meminfo_thresholds( snap, non_cma_thr ).ok() );

        // Missing MemAvailable -> Errc::Absent
        const Status st_missing_mem = light_ai::sys::parse_meminfo( "CmaFree: 262144 kB\n", snap );
        CHECK_EQ( t, static_cast<int>( st_missing_mem.code() ), static_cast<int>( Errc::Absent ) );

        // CmaFree: 0 kB -> parses validly, fails threshold with Errc::NoMemory
        const Status st_zero_cma =
            light_ai::sys::parse_meminfo( "MemAvailable: 1024000 kB\nCmaFree: 0 kB\n", snap );
        CHECK( t, st_zero_cma.ok() );
        CHECK( t, snap.has_cma_free );
        CHECK_EQ( t, snap.cma_free_kib, 0uLL );
        CHECK_EQ( t, static_cast<int>( light_ai::sys::check_meminfo_thresholds( snap ).code() ),
                  static_cast<int>( Errc::NoMemory ) );

        // Malformed unit -> Errc::Invalid
        const Status st_bad_unit =
            light_ai::sys::parse_meminfo( "MemAvailable: 1024 MB\nCmaFree: 262144 kB\n", snap );
        CHECK_EQ( t, static_cast<int>( st_bad_unit.code() ), static_cast<int>( Errc::Invalid ) );

        // Malformed integer -> Errc::Invalid
        const Status st_bad_num =
            light_ai::sys::parse_meminfo( "MemAvailable: 1024000 kB\nCmaFree: abc kB\n", snap );
        CHECK_EQ( t, static_cast<int>( st_bad_num.code() ), static_cast<int>( Errc::Invalid ) );

        // Overflow (> UINT64_MAX) -> Errc::Invalid
        const Status st_overflow =
            light_ai::sys::parse_meminfo( "MemAvailable: 18446744073709551616 kB\nCmaFree: 262144 kB\n", snap );
        CHECK_EQ( t, static_cast<int>( st_overflow.code() ), static_cast<int>( Errc::Invalid ) );

        // Exact boundary checks
        light_ai::sys::MeminfoSnapshot edge {};
        edge.has_mem_available = true;
        edge.has_cma_free = true;
        edge.mem_available_kib = light_ai::sys::kDefaultMinMemAvailableKiB;
        edge.cma_free_kib = light_ai::sys::kDefaultMinCmaFreeKiB;
        CHECK( t, light_ai::sys::check_meminfo_thresholds( edge ).ok() );

        edge.mem_available_kib = light_ai::sys::kDefaultMinMemAvailableKiB - 1uLL;
        CHECK_EQ( t, static_cast<int>( light_ai::sys::check_meminfo_thresholds( edge ).code() ),
                  static_cast<int>( Errc::NoMemory ) );

        edge.mem_available_kib = light_ai::sys::kDefaultMinMemAvailableKiB;
        edge.cma_free_kib = light_ai::sys::kDefaultMinCmaFreeKiB - 1uLL;
        CHECK_EQ( t, static_cast<int>( light_ai::sys::check_meminfo_thresholds( edge ).code() ),
                  static_cast<int>( Errc::NoMemory ) );
    }

    void check_file_preflight( TestRun& t )
    {
        const fs::path tmp =
            fs::temp_directory_path() / ( "light_ai_meminfo_test_" + std::to_string( ::getpid() ) + ".txt" );
        std::error_code ec;
        fs::remove( tmp, ec );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );

        // Missing file -> Errc::Failed (or Absent via errno_status; non-ok) and zero error-path mutation
        light_ai::sys::MeminfoSnapshot sentinel {};
        sentinel.mem_available_kib = 42uLL;
        const Status st_missing = light_ai::sys::preflight_meminfo( log, tmp.string(), {}, &sentinel );
        CHECK( t, !st_missing.ok() );
        CHECK_EQ( t, sentinel.mem_available_kib, 42uLL );  // zero error-path mutation

        // Low CMA file -> Errc::NoMemory and zero error-path mutation
        {
            std::ofstream ofs( tmp, std::ios::out | std::ios::trunc );
            ofs << "MemAvailable: 900000 kB\nCmaFree: 100000 kB\n";
        }
        const Status st_low = light_ai::sys::preflight_meminfo( log, tmp.string(), {}, &sentinel );
        CHECK_EQ( t, static_cast<int>( st_low.code() ), static_cast<int>( Errc::NoMemory ) );
        CHECK_EQ( t, sentinel.mem_available_kib, 42uLL );

        // Non-CMA host file: fails when require_cma=true, succeeds when require_cma=false
        {
            std::ofstream ofs( tmp, std::ios::out | std::ios::trunc );
            ofs << "MemAvailable: 900000 kB\n";
        }
        const Status st_no_cma_strict = light_ai::sys::preflight_meminfo( log, tmp.string(), {}, &sentinel );
        CHECK_EQ( t, static_cast<int>( st_no_cma_strict.code() ), static_cast<int>( Errc::Absent ) );
        CHECK_EQ( t, sentinel.mem_available_kib, 42uLL );

        light_ai::sys::MeminfoThresholds dev_thr {};
        dev_thr.require_cma = false;
        const Status st_no_cma_dev = light_ai::sys::preflight_meminfo( log, tmp.string(), dev_thr, &sentinel );
        CHECK( t, st_no_cma_dev.ok() );
        CHECK_EQ( t, sentinel.mem_available_kib, 900000uLL );
        CHECK( t, !sentinel.has_cma_free );

        // Healthy file -> Ok and populates snapshot
        {
            std::ofstream ofs( tmp, std::ios::out | std::ios::trunc );
            ofs << "MemAvailable: 900000 kB\nCmaFree: 200000 kB\n";
        }
        const Status st_ok = light_ai::sys::preflight_meminfo( log, tmp.string(), {}, &sentinel );
        CHECK( t, st_ok.ok() );
        CHECK_EQ( t, sentinel.mem_available_kib, 900000uLL );
        CHECK_EQ( t, sentinel.cma_free_kib, 200000uLL );

        fs::remove( tmp, ec );
    }
}  // namespace

void test_meminfo_preflight( TestRun& t )
{
    check_parse_and_thresholds( t );
    check_file_preflight( t );
}
