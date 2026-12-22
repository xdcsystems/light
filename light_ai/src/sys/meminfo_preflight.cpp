// SPDX-License-Identifier: MIT
// src/sys/meminfo_preflight.cpp
// Startup /proc/meminfo preflight check for MemAvailable and CmaFree (fail-closed, zero heap).

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "platform/unique_fd.hpp"
#include "sys/meminfo_preflight.hpp"

namespace
{
    constexpr std::size_t kMeminfoBufBytes = 16384u;
    constexpr std::size_t kPathBufBytes = 256u;

    std::string_view ltrim_spaces( std::string_view sv ) noexcept
    {
        while ( !sv.empty() && ( sv.front() == ' ' || sv.front() == '\t' ) )
            sv.remove_prefix( 1u );
        return sv;
    }

    std::string_view rtrim_spaces( std::string_view sv ) noexcept
    {
        while ( !sv.empty() && ( sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ) )
            sv.remove_suffix( 1u );
        return sv;
    }

    bool parse_kib_value( const std::string_view raw_value, uint64_t& out_kib ) noexcept
    {
        const std::string_view trimmed = rtrim_spaces( ltrim_spaces( raw_value ) );
        if ( trimmed.empty() )
            return false;
        uint64_t val = 0uLL;
        const auto res = std::from_chars( trimmed.data(), trimmed.data() + trimmed.size(), val, 10 );
        if ( res.ec != std::errc {} )
            return false;
        const std::string_view rest = ltrim_spaces(
            std::string_view( res.ptr, static_cast<std::size_t>( ( trimmed.data() + trimmed.size() ) - res.ptr ) ) );
        if ( rest != "kB" )
            return false;
        out_kib = val;
        return true;
    }

    Status read_file_into_stack( const std::string_view path,
                                 std::array<char, kMeminfoBufBytes>& buf,
                                 std::size_t& out_len ) noexcept
    {
        out_len = 0u;
        if ( path.empty() || path.size() >= kPathBufBytes )
            return make_status( Errc::Invalid, "meminfo_preflight: invalid path" );
        std::array<char, kPathBufBytes> path_z {};
        std::memcpy( path_z.data(), path.data(), path.size() );
        path_z[path.size()] = '\0';

        const light_ai::platform::UniqueFd fd( ::open( path_z.data(), O_RDONLY | O_CLOEXEC | O_NONBLOCK ) );
        if ( !fd.valid() )
            return errno_status( Errc::Failed, "meminfo_preflight: unable to open meminfo file", errno );

        std::size_t total = 0u;
        while ( total < buf.size() )
        {
            const ssize_t n = ::read( fd.get(), buf.data() + total, buf.size() - total );
            if ( n > 0 )
            {
                total += static_cast<std::size_t>( n );
                continue;
            }
            if ( n == 0 )
                break;
            if ( errno == EINTR )
                continue;
            return errno_status( Errc::Failed, "meminfo_preflight: read failed", errno );
        }
        if ( total == 0u )
            return make_status( Errc::Failed, "meminfo_preflight: empty meminfo file" );
        if ( total == buf.size() )
            return make_status( Errc::Failed, "meminfo_preflight: meminfo file exceeds 16 KiB stack buffer" );
        out_len = total;
        return {};
    }
}  // namespace

namespace light_ai::sys
{
    Status parse_meminfo( const std::string_view text, MeminfoSnapshot& out ) noexcept
    {
        out = MeminfoSnapshot {};
        std::size_t pos = 0u;
        while ( pos < text.size() )
        {
            const std::size_t nl = text.find( '\n', pos );
            const std::size_t end = ( nl == std::string_view::npos ) ? text.size() : nl;
            const std::string_view line = text.substr( pos, end - pos );
            pos = ( nl == std::string_view::npos ) ? text.size() : ( nl + 1u );

            const std::size_t colon = line.find( ':' );
            if ( colon == std::string_view::npos )
                continue;
            const std::string_view key = line.substr( 0u, colon );
            const std::string_view val_sv = line.substr( colon + 1u );

            if ( key == "MemAvailable" )
            {
                uint64_t kib = 0uLL;
                if ( !parse_kib_value( val_sv, kib ) )
                {
                    out = MeminfoSnapshot {};
                    return make_status( Errc::Invalid, "meminfo_preflight: malformed MemAvailable line" );
                }
                out.mem_available_kib = kib;
                out.has_mem_available = true;
            }
            if ( key == "CmaFree" )
            {
                uint64_t kib = 0uLL;
                if ( !parse_kib_value( val_sv, kib ) )
                {
                    out = MeminfoSnapshot {};
                    return make_status( Errc::Invalid, "meminfo_preflight: malformed CmaFree line" );
                }
                out.cma_free_kib = kib;
                out.has_cma_free = true;
            }
        }

        if ( !out.has_mem_available )
        {
            out = MeminfoSnapshot {};
            return make_status( Errc::Absent, "meminfo_preflight: MemAvailable missing" );
        }
        return {};
    }

    Status check_meminfo_thresholds( const MeminfoSnapshot& snap, const MeminfoThresholds& thresholds ) noexcept
    {
        if ( !snap.has_mem_available )
            return make_status( Errc::Absent, "meminfo_preflight: MemAvailable missing" );
        if ( snap.mem_available_kib < thresholds.min_mem_available_kib )
            return make_status( Errc::NoMemory, "meminfo_preflight: MemAvailable below minimum threshold" );
        if ( thresholds.require_cma )
        {
            if ( !snap.has_cma_free )
                return make_status( Errc::Absent, "meminfo_preflight: CmaFree missing" );
            if ( snap.cma_free_kib < thresholds.min_cma_free_kib )
                return make_status( Errc::NoMemory, "meminfo_preflight: CmaFree below minimum threshold" );
        }
        return {};
    }

    Status preflight_meminfo( const Log& log,
                              const std::string_view meminfo_path,
                              const MeminfoThresholds& thresholds,
                              MeminfoSnapshot* const out_snap )
    {
        std::array<char, kMeminfoBufBytes> buf {};
        std::size_t len = 0u;
        const Status rd_st = read_file_into_stack( meminfo_path, buf, len );
        if ( !rd_st.ok() )
        {
            log.error() << "meminfo_preflight: " << rd_st.what() << " (" << meminfo_path << ")\n";
            return rd_st;
        }
        MeminfoSnapshot snap {};
        const Status parse_st = parse_meminfo( std::string_view( buf.data(), len ), snap );
        if ( !parse_st.ok() )
        {
            log.error() << "meminfo_preflight: " << parse_st.what() << " (" << meminfo_path << ")\n";
            return parse_st;
        }
        const Status chk_st = check_meminfo_thresholds( snap, thresholds );
        if ( !chk_st.ok() )
        {
            log.error() << "meminfo_preflight: " << chk_st.what() << " (MemAvailable=" << snap.mem_available_kib
                        << " kB, min=" << thresholds.min_mem_available_kib << " kB; CmaFree=" << snap.cma_free_kib
                        << " kB, min=" << thresholds.min_cma_free_kib << " kB)\n";
            return chk_st;
        }
        if ( out_snap != nullptr )
            *out_snap = snap;
        log.info() << "meminfo_preflight: OK (MemAvailable=" << snap.mem_available_kib << " kB, CmaFree=" << snap.cma_free_kib
                   << " kB, require_cma=" << ( thresholds.require_cma ? "1" : "0" ) << ")\n";
        return {};
    }
}  // namespace light_ai::sys
