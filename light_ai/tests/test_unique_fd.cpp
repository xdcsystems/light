#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <cerrno>
#include <type_traits>
#include <utility>

#include "check.hpp"
#include "platform/event_fd.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{
    using light_ai::platform::EventFd;
    using light_ai::platform::UniqueFd;

    bool fd_is_open( int fd ) noexcept
    {
        return ::fcntl( fd, F_GETFD ) != -1;
    }

    bool fd_is_closed( int fd ) noexcept
    {
        errno = 0;
        return ::fcntl( fd, F_GETFD ) == -1 && errno == EBADF;
    }

    int poll_readable( int fd ) noexcept
    {
        pollfd p { fd, POLLIN, 0 };
        return ::poll( &p, 1, 0 );
    }

    void test_unique_fd_basics( TestRun& t )
    {
        static_assert( !std::is_copy_constructible_v<UniqueFd> );
        static_assert( !std::is_copy_assignable_v<UniqueFd> );
        static_assert( std::is_move_constructible_v<UniqueFd> );
        static_assert( std::is_move_assignable_v<UniqueFd> );

        UniqueFd empty;
        CHECK( t, !empty.valid() );
        CHECK( t, !static_cast<bool>( empty ) );
        CHECK_EQ( t, empty.get(), -1 );
        CHECK_EQ( t, empty.release(), -1 );

        int fds[2] = { -1, -1 };
        CHECK_EQ( t, ::pipe2( fds, O_CLOEXEC ), 0 );
        const int rfd = fds[0];
        const int wfd = fds[1];
        {
            const UniqueFd r( rfd );
            const UniqueFd w( wfd );
            CHECK( t, r.valid() );
            CHECK( t, static_cast<bool>( r ) );
            CHECK_EQ( t, r.get(), rfd );
            CHECK( t, fd_is_open( rfd ) );
            CHECK( t, fd_is_open( wfd ) );
        }
        CHECK( t, fd_is_closed( rfd ) );
        CHECK( t, fd_is_closed( wfd ) );
    }

    void test_unique_fd_moves( TestRun& t )
    {
        int fds[2] = { -1, -1 };
        CHECK_EQ( t, ::pipe2( fds, O_CLOEXEC ), 0 );
        const int rfd = fds[0];
        const int wfd = fds[1];

        // Move constructor transfers ownership and invalidates source.
        UniqueFd a( rfd );
        UniqueFd b( std::move( a ) );
        CHECK( t, !a.valid() );  // NOLINT(clang-analyzer-cplusplus.Move): testing moved-from invariant
        CHECK_EQ( t, a.get(), -1 );  // NOLINT(clang-analyzer-cplusplus.Move): testing moved-from invariant
        CHECK( t, b.valid() );
        CHECK_EQ( t, b.get(), rfd );
        CHECK( t, fd_is_open( rfd ) );

        // Move assignment closes destination's previous fd and transfers source.
        UniqueFd c( wfd );
        c = std::move( b );
        CHECK( t, fd_is_closed( wfd ) );
        CHECK( t, !b.valid() );  // NOLINT(clang-analyzer-cplusplus.Move): testing moved-from invariant
        CHECK_EQ( t, b.get(), -1 );  // NOLINT(clang-analyzer-cplusplus.Move): testing moved-from invariant
        CHECK( t, c.valid() );
        CHECK_EQ( t, c.get(), rfd );
        CHECK( t, fd_is_open( rfd ) );

        // Self-move via pointer alias (avoids -Wself-move) leaves fd intact.
        UniqueFd* const self = &c;
        *self = std::move( c );
        CHECK( t, c.valid() );
        CHECK_EQ( t, c.get(), rfd );
        CHECK( t, fd_is_open( rfd ) );

        c.reset();
        CHECK( t, !c.valid() );
        CHECK_EQ( t, c.get(), -1 );
        CHECK( t, fd_is_closed( rfd ) );
    }

    void test_unique_fd_reset_release( TestRun& t )
    {
        int fds[2] = { -1, -1 };
        CHECK_EQ( t, ::pipe2( fds, O_CLOEXEC ), 0 );
        const int rfd = fds[0];
        const int wfd = fds[1];

        // Self-reset must keep the descriptor open.
        UniqueFd a( rfd );
        a.reset( a.get() );
        CHECK( t, a.valid() );
        CHECK_EQ( t, a.get(), rfd );
        CHECK( t, fd_is_open( rfd ) );

        // reset(new_fd) closes the previous descriptor and takes ownership of new_fd.
        a.reset( wfd );
        CHECK( t, fd_is_closed( rfd ) );
        CHECK( t, a.valid() );
        CHECK_EQ( t, a.get(), wfd );
        CHECK( t, fd_is_open( wfd ) );

        // release() detaches without closing.
        const int detached = a.release();
        CHECK_EQ( t, detached, wfd );
        CHECK( t, !a.valid() );
        CHECK_EQ( t, a.get(), -1 );
        CHECK( t, fd_is_open( detached ) );
        CHECK_EQ( t, ::close( detached ), 0 );
        CHECK( t, fd_is_closed( detached ) );
    }

    void test_event_fd_lifecycle( TestRun& t )
    {
        static_assert( !std::is_copy_constructible_v<EventFd> );
        static_assert( !std::is_copy_assignable_v<EventFd> );
        static_assert( !std::is_move_constructible_v<EventFd> );
        static_assert( !std::is_move_assignable_v<EventFd> );

        EventFd ev;
        CHECK( t, !ev.valid() );
        CHECK_EQ( t, ev.fd(), -1 );
        ev.signal();  // safe no-op when closed
        ev.drain();

        CHECK( t, ev.open() );
        CHECK( t, ev.valid() );
        const int raw = ev.fd();
        CHECK( t, raw >= 0 );
        CHECK( t, fd_is_open( raw ) );
        CHECK_EQ( t, poll_readable( raw ), 0 );

        ev.signal();
        CHECK_EQ( t, poll_readable( raw ), 1 );

        ev.drain();
        CHECK_EQ( t, poll_readable( raw ), 0 );

        ev.close();
        CHECK( t, !ev.valid() );
        CHECK_EQ( t, ev.fd(), -1 );
        CHECK( t, fd_is_closed( raw ) );
    }
}  // namespace

void test_unique_fd( TestRun& t )
{
    test_unique_fd_basics( t );
    test_unique_fd_moves( t );
    test_unique_fd_reset_release( t );
    test_event_fd_lifecycle( t );
}
