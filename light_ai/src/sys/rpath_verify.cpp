// SPDX-License-Identifier: MIT

#include <link.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "sys/rpath_verify.hpp"

namespace
{
    constexpr std::array<std::string_view, 4> kGuardedLibavPrefixes = { {
            "libavformat.so",
            "libavcodec.so",
            "libavutil.so",
            "libswresample.so",
    } };

    bool starts_with( const std::string_view s, const std::string_view prefix ) noexcept
    {
        return s.size() >= prefix.size() && s.substr( 0, prefix.size() ) == prefix;
    }

    std::string_view basename_view( const std::string_view path ) noexcept
    {
        const std::size_t slash = path.rfind( '/' );
        if ( slash == std::string_view::npos )
            return path;
        return path.substr( slash + 1 );
    }

    bool is_guarded_libav_name( const std::string_view base ) noexcept
    {
        return std::any_of( kGuardedLibavPrefixes.begin(), kGuardedLibavPrefixes.end(),
                            [base]( const std::string_view prefix ) noexcept { return starts_with( base, prefix ); } );
    }

    void record_mismatch_path( light_ai::sys::RpathScanState& state, const char* const dlpi_name ) noexcept
    {
        ++state.total_mismatches;
        if ( state.recorded_mismatches >= light_ai::sys::kRpathMaxRecordedMismatches )
            return;
        auto& dst = state.mismatches[state.recorded_mismatches];
        const std::size_t copy_len = ::strnlen( dlpi_name, dst.size() - 1u );
        if ( copy_len > 0u )
            std::memcpy( dst.data(), dlpi_name, copy_len );
        dst[copy_len] = '\0';
        ++state.recorded_mismatches;
    }

    // NOLINTNEXTLINE(misc-const-correctness): pointee non-const is fixed by glibc dl_iterate_phdr C callback
    extern "C" int rpath_phdr_callback( struct dl_phdr_info* info, std::size_t /*size*/, void* data ) noexcept
    {
        if ( info == nullptr || info->dlpi_name == nullptr || data == nullptr )
            return 0;
        const std::string_view path( info->dlpi_name );
        if ( path.empty() )
            return 0;
        const std::string_view base = basename_view( path );
        if ( !is_guarded_libav_name( base ) )
            return 0;
        auto* const state = static_cast<light_ai::sys::RpathScanState*>( data );
        ++state->checked_count;
        if ( !light_ai::sys::is_allowed_libav_path( path, state->expected_prefix ) )
            record_mismatch_path( *state, info->dlpi_name );
        return 0;
    }
}  // namespace

namespace light_ai::sys
{
    bool is_allowed_libav_path( const std::string_view path, const std::string_view expected_prefix ) noexcept
    {
        if ( path.empty() )
            return true;
        const std::string_view base = basename_view( path );
        if ( !is_guarded_libav_name( base ) )
            return true;
        if ( expected_prefix.empty() || expected_prefix.back() != '/' )
            return false;
        return path.size() == expected_prefix.size() + base.size() && starts_with( path, expected_prefix );
    }

    Status verify_ffmpeg_rpath( const std::string_view expected_prefix, const Log& log, const bool require_loaded )
    {
        RpathScanState state {};
        state.expected_prefix = expected_prefix;
        dl_iterate_phdr( &rpath_phdr_callback, &state );
        if ( state.total_mismatches > 0u )
        {
            for ( std::size_t i = 0u; i < state.recorded_mismatches; ++i )
            {
                log.error() << "rpath_verify: forbidden libav shared object loaded: " << state.mismatches[i].data()
                            << " (expected prefix " << expected_prefix << ")\n";
            }
            if ( state.total_mismatches > state.recorded_mismatches )
            {
                const uint32_t omitted = state.total_mismatches - static_cast<uint32_t>( state.recorded_mismatches );
                log.error() << "rpath_verify: " << omitted << " additional forbidden libav shared object(s) omitted\n";
            }
            return make_status( Errc::Failed, "forbidden libav* loaded outside isolated deps prefix" );
        }
        if ( require_loaded && state.checked_count == 0 )
        {
            log.error() << "rpath_verify: zero libav* shared objects loaded under " << expected_prefix
                        << " (require_loaded=true)\n";
            return make_status( Errc::Failed, "no libav* objects loaded to verify" );
        }
        log.info() << "rpath_verify: verified " << state.checked_count << " libav* objects under " << expected_prefix << '\n';
        return {};
    }
}  // namespace light_ai::sys
