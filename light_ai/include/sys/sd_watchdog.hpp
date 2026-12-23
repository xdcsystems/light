// SPDX-License-Identifier: MIT
// SdWatchdog: dependency-free systemd NOTIFY_SOCKET client for WatchdogSec.
// Opens a non-blocking AF_UNIX SOCK_DGRAM socket at startup and sends
// "WATCHDOG=1" from the pipeline loop without heap allocations or blocking
// (only when WATCHDOG_USEC / WATCHDOG_PID ask this process for keep-alives).

#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "core/non_copyable.hpp"
#include "core/perf_clock.hpp"
#include "platform/unique_fd.hpp"

namespace sd_watchdog_detail
{
// text as a whole positive decimal number; 0 = absent, empty, malformed, out of range or <= 0.
inline long long parse_positive( const char* const text ) noexcept
{
    if ( text == nullptr || text[0] == '\0' )
        return 0;
    const std::size_t len = std::strlen( text );
    long long value = 0;
    const auto res = std::from_chars( text, text + len, value, 10 );
    if ( res.ec != std::errc {} || res.ptr != text + len || value <= 0 )
        return 0;
    return value;
}

inline double parse_ping_interval_ms( const char* const watchdog_usec,
                                      const double fallback_ms,
                                      const double max_ms ) noexcept
{
    const long long usec = parse_positive( watchdog_usec );
    if ( usec == 0 )
        return fallback_ms;
    const double half_ms = static_cast<double>( usec ) / 2000.0;
    return std::clamp<double>( half_ms, 1.0, max_ms );
}

// sd_watchdog_enabled(3): keep-alives are expected when WATCHDOG_USEC is positive
// and WATCHDOG_PID, if set (and not empty), names this process.
inline bool watchdog_requested( const char* const watchdog_usec, const char* const watchdog_pid ) noexcept
{
    if ( parse_positive( watchdog_usec ) == 0 )
        return false;
    if ( watchdog_pid == nullptr || watchdog_pid[0] == '\0' )
        return true;
    return parse_positive( watchdog_pid ) == static_cast<long long>( ::getpid() );
}
}  // namespace sd_watchdog_detail

class SdWatchdog : private NonMovable<SdWatchdog>
{
public:
    enum
    {
        kPingIntervalMs = 1000,
        kMaxPingIntervalMs = 60000
    };

public:
    explicit SdWatchdog( const char* const socket_path = std::getenv( "NOTIFY_SOCKET" ),
                         const char* const watchdog_usec = std::getenv( "WATCHDOG_USEC" ),
                         const char* const watchdog_pid = std::getenv( "WATCHDOG_PID" ) ) noexcept
      : ping_interval_ms_( sd_watchdog_detail::parse_ping_interval_ms(
            watchdog_usec, static_cast<double>( kPingIntervalMs ), static_cast<double>( kMaxPingIntervalMs ) ) )
      , watchdog_enabled_( sd_watchdog_detail::watchdog_requested( watchdog_usec, watchdog_pid ) )
    {
        if ( socket_path == nullptr || ( socket_path[0] != '/' && socket_path[0] != '@' ) || socket_path[1] == '\0' )
            return;
        const std::size_t len = std::strlen( socket_path );
        if ( len >= sizeof( addr_.sun_path ) )
            return;

        fd_.reset( ::socket( AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0 ) );
        if ( !fd_.valid() )
            return;

        addr_.sun_family = AF_UNIX;
        std::memcpy( addr_.sun_path, socket_path, len );
        if ( addr_.sun_path[0] == '@' )
            addr_.sun_path[0] = '\0';
        addr_len_ = static_cast<socklen_t>( offsetof( sockaddr_un, sun_path ) + len );
    }

    ~SdWatchdog() = default;

    // The notify socket is open: READY=1 / STOPPING=1 are sent.
    bool active() const noexcept { return notify_active(); }
    // WATCHDOG=1 keep-alives are sent too (the socket is open and systemd asked this process for them).
    bool pinging() const noexcept { return notify_active() && watchdog_enabled_; }
    double ping_interval_ms() const noexcept { return ping_interval_ms_; }

    void notify_ready() noexcept { send_msg( "READY=1", 7 ); }

    void notify_stopping() noexcept { send_msg( "STOPPING=1", 10 ); }

    void ping_now( const PerfClock::time_point now ) noexcept
    {
        if ( !pinging() )
            return;
        send_msg( "WATCHDOG=1", 10 );
        last_ping_ = now;
        pinged_ = true;
    }

    void ping_if_due( const PerfClock::time_point now ) noexcept
    {
        if ( !pinging() )
            return;
        if ( !pinged_ || ms_between( last_ping_, now ) >= ping_interval_ms_ )
            ping_now( now );
    }

    void ping_if_healthy( const bool healthy, const PerfClock::time_point now ) noexcept
    {
        if ( healthy )
            ping_if_due( now );
    }

private:
    bool notify_active() const noexcept { return fd_.valid(); }

    void send_msg( const char* const msg, const std::size_t len ) noexcept
    {
        if ( !notify_active() )
            return;
        ::sendto( fd_.get(), msg, len, MSG_NOSIGNAL | MSG_DONTWAIT,
                  reinterpret_cast<const sockaddr*>( &addr_ ), addr_len_ );
    }

    light_ai::platform::UniqueFd fd_;
    double ping_interval_ms_ = static_cast<double>( kPingIntervalMs );
    bool watchdog_enabled_ = false;
    sockaddr_un addr_ {};
    socklen_t addr_len_ = 0;
    PerfClock::time_point last_ping_ {};
    bool pinged_ = false;
};
