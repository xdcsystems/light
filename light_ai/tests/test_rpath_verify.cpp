// SPDX-License-Identifier: MIT
// Unit tests for sys/rpath_verify path prefix enforcement (pure predicate + live dl_iterate_phdr).

#include <sstream>

#include "check.hpp"
#include "core/log.hpp"
#include "suites.hpp"
#include "sys/rpath_verify.hpp"

void test_rpath_verify( TestRun& t )
{
    const std::string_view prefix = light_ai::sys::kDefaultDepsLibPrefix;

    // Allowed isolated LGPLv3 libav* objects
    CHECK( t, light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/libavformat.so.62", prefix ) );
    CHECK( t, light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/libavcodec.so.62", prefix ) );
    CHECK( t, light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/libavutil.so.60", prefix ) );
    CHECK( t, light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/libswresample.so.6", prefix ) );

    // Forbidden GPL or distro libav* objects
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/usr/local/lib/libavformat.so.62", prefix ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/usr/local/lib/libavcodec.so.62", prefix ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/lib/aarch64-linux-gnu/libavutil.so.56", prefix ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "libavcodec.so.62", prefix ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/libavcodec.so.62", "" ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/usr/local/lib/libswresample.so.6", prefix ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/sub/libavcodec.so.62", prefix ) );
    CHECK( t, !light_ai::sys::is_allowed_libav_path( "/opt/light_ai/deps/lib/libavcodec.so.62", "/opt/light_ai/deps/lib" ) );

    // Unrelated libraries and empty paths are ignored
    CHECK( t, light_ai::sys::is_allowed_libav_path( "", prefix ) );
    CHECK( t, light_ai::sys::is_allowed_libav_path( "/usr/lib/librknnrt.so", prefix ) );
    CHECK( t, light_ai::sys::is_allowed_libav_path( "/usr/local/lib/librockchip_mpp.so.1", prefix ) );

    // Live dl_iterate_phdr scan in the SDK-free unit test binary loads zero libav* objects -> OK when require_loaded=false
    std::ostringstream out;
    std::ostringstream err;
    const Log log( out, err );
    const Status st = light_ai::sys::verify_ffmpeg_rpath( prefix, log );
    CHECK( t, st.ok() );
    CHECK( t, err.str().empty() );

    // Fail-closed when require_loaded=true and 0 libav* objects are loaded
    std::ostringstream out2;
    std::ostringstream err2;
    const Log log2( out2, err2 );
    const Status st_req = light_ai::sys::verify_ffmpeg_rpath( prefix, log2, true );
    CHECK( t, !st_req.ok() );
    CHECK_EQ( t, static_cast<int>( st_req.code() ), static_cast<int>( Errc::Failed ) );
    CHECK( t, !err2.str().empty() );
}
