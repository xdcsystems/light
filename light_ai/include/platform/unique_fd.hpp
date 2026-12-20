// Non-template move-only RAII wrapper for a POSIX file descriptor.

#pragma once

#include <unistd.h>
#include <utility>

namespace light_ai::platform
{
class UniqueFd
{
public:
    UniqueFd() noexcept = default;
    explicit UniqueFd( int fd ) noexcept : fd_( fd ) {}
    ~UniqueFd() { reset(); }

    UniqueFd( const UniqueFd& ) = delete;
    UniqueFd& operator=( const UniqueFd& ) = delete;

    UniqueFd( UniqueFd&& other ) noexcept : fd_( std::exchange( other.fd_, -1 ) ) {}

    UniqueFd& operator=( UniqueFd&& other ) noexcept
    {
        if ( this != &other )
            reset( std::exchange( other.fd_, -1 ) );
        return *this;
    }

    int get() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }
    explicit operator bool() const noexcept { return fd_ >= 0; }
    [[nodiscard]] int release() noexcept { return std::exchange( fd_, -1 ); }

    // Closes the owned fd and returns the ::close() result (0 on success or if already closed).
    [[nodiscard]] int close_checked() noexcept
    {
        const int raw = std::exchange( fd_, -1 );
        return ( raw >= 0 ) ? ::close( raw ) : 0;
    }

    void reset( int fd = -1 ) noexcept
    {
        if ( fd_ == fd )
            return;
        if ( fd_ >= 0 )
            ::close( fd_ );
        fd_ = fd;
    }

private:
    int fd_ = -1;
};
}  // namespace light_ai::platform
