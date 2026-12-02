// Non-movable RAII wrapper for a non-blocking, close-on-exec Linux eventfd.

#pragma once

#include <sys/eventfd.h>
#include <unistd.h>
#include <cstdint>

#include "core/non_copyable.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::platform
{
class EventFd : private NonMovable<EventFd>
{
public:
    EventFd() noexcept = default;

    bool open() noexcept
    {
        const int raw = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );
        if ( raw < 0 )
            return false;
        fd_.reset( raw );
        return true;
    }

    void close() noexcept { fd_.reset(); }
    int fd() const noexcept { return fd_.get(); }
    bool valid() const noexcept { return fd_.valid(); }

    void signal() const noexcept
    {
        if ( !valid() )
            return;
        constexpr uint64_t one = 1;
        // EAGAIN on EFD_NONBLOCK means the counter is saturated (fd is already readable).
        [[maybe_unused]] const ssize_t n = ::write( fd_.get(), &one, sizeof( one ) );
    }

    void drain() const noexcept
    {
        if ( !valid() )
            return;
        uint64_t val = 0;
        [[maybe_unused]] const ssize_t n = ::read( fd_.get(), &val, sizeof( val ) );
    }

private:
    UniqueFd fd_;
};
}  // namespace light_ai::platform
