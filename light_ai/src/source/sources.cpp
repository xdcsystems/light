#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <linux/videodev2.h>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "source/source_types.hpp"
#include "source/sources.hpp"

template class BasicUsbNodeLocator<UsbHost>;
template class BasicSourceChannel<MediaSource, MppDecoder>;

namespace
{
    // A node that only supports read()/write() I/O passes the CAPTURE check
    // but dies at QUERYBUF with a confusing error: rejected here, where the
    // diagnosis is clear.
    bool usb_capture_node( const std::string& path )
    {
        static_assert( V4L2_CAP_VIDEO_CAPTURE == 0x00000001u, "V4L2_CAP_VIDEO_CAPTURE drift" );
        static_assert( V4L2_CAP_STREAMING == 0x04000000u, "V4L2_CAP_STREAMING drift" );
        static_assert( V4L2_CAP_DEVICE_CAPS == 0x80000000u, "V4L2_CAP_DEVICE_CAPS drift" );
        // V4L2 open() wants O_RDWR; O_NONBLOCK keeps the probe from waiting on a busy or wedged driver.
        const int fd = ::open( path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC );
        if ( fd < 0 )
            return false;
        v4l2_capability cap {};
        const int qrc = xioctl_retry( fd, VIDIOC_QUERYCAP, &cap );
        bool ok = false;
        if ( qrc == 0 && usb_cap_capture_streaming( cap.capabilities, cap.device_caps ) )
        {
            const char* bus = reinterpret_cast<const char*>( cap.bus_info );
            ok = std::strstr( bus, "usb" ) != nullptr;
        }
        ::close( fd );
        return ok;
    }

    // "videoN" with N all decimal digits fitting in non-negative int; fills n.
    bool numeric_video_name( std::string_view sv, int& n )
    {
        if ( sv.size() <= 5 || sv.substr( 0, 5 ) != "video" )
            return false;
        const std::string_view digits = sv.substr( 5 );
        unsigned val = 0;
        const auto [ptr, ec] = std::from_chars( digits.data(), digits.data() + digits.size(), val );
        const unsigned max_int = static_cast<unsigned>( std::numeric_limits<int>::max() );
        if ( ec != std::errc {} || ptr != digits.data() + digits.size() || val > max_int )
            return false;
        n = static_cast<int>( val );
        return true;
    }
}  // namespace

bool UsbHost::exists( const std::string& path ) const
{
    struct stat st {};
    return stat( path.c_str(), &st ) == 0;
}

int UsbHost::usb_capture_nodes( std::array<int, kMaxCandidates>& out ) const
{
    int nc = 0;
    DIR* d = opendir( "/dev" );
    if ( d == nullptr )
        return 0;
    const dirent* e = nullptr;
    while ( ( e = readdir( d ) ) != nullptr && nc < static_cast<int>( out.size() ) )
    {
        int n = 0;
        if ( !numeric_video_name( e->d_name, n ) )
            continue;
        const std::string p = std::string( "/dev/" ) + e->d_name;
        if ( exists( p ) && usb_capture_node( p ) )
            out[static_cast<size_t>( nc++ )] = n;
    }
    closedir( d );
    return nc;
}

long long UsbHost::now_ms() const
{
    return std::chrono::duration_cast<std::chrono::milliseconds>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}
