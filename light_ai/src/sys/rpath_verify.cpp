// SPDX-License-Identifier: MIT

#include <link.h>

#include <cstddef>
#include <string_view>

#include "sys/rpath_verify.hpp"

namespace
{
    bool starts_with( std::string_view s, std::string_view prefix ) noexcept
    {
        return s.size() >= prefix.size() && s.substr( 0, prefix.size() ) == prefix;
    }

    std::string_view basename_view( std::string_view path ) noexcept
    {
        const std::size_t slash = path.rfind( '/' );
        if ( slash == std::string_view::npos )
            return path;
        return path.substr( slash + 1 );
    }

    bool is_guarded_libav_name( std::string_view base ) noexcept
    {
        return starts_with( base, "libavformat.so" ) || starts_with( base, "libavcodec.so" ) ||
               starts_with( base, "libavutil.so" ) || starts_with( base, "libswresample.so" );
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
        {
            ++state->mismatch_count;
            if ( state->log != nullptr )
                state->log->error() << "rpath_verify: forbidden libav shared object loaded: " << path << " (expected prefix "
                                    << state->expected_prefix << ")\n";
        }
        return 0;
    }
}  // namespace

namespace light_ai::sys
{
    bool is_allowed_libav_path( std::string_view path, std::string_view expected_prefix ) noexcept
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

    Status verify_ffmpeg_rpath( std::string_view expected_prefix, const Log& log ) noexcept
    {
        RpathScanState state { expected_prefix, &log, 0, 0 };
        dl_iterate_phdr( &rpath_phdr_callback, &state );
        if ( state.mismatch_count > 0 )
            return make_status( Errc::Failed, "forbidden libav* loaded outside isolated deps prefix" );
        log.info() << "rpath_verify: verified " << state.checked_count << " libav* objects under " << expected_prefix << '\n';
        return {};
    }
}  // namespace light_ai::sys
