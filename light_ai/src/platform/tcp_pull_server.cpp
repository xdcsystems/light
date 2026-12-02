#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include "platform/tcp_pull_server.hpp"

namespace
{
    enum
    {
        kPollMs = 200
    };

    void configure_client_socket( int cfd, int sndbuf_bytes ) noexcept
    {
        int one = 1;
        ::setsockopt( cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof( one ) );
        if ( sndbuf_bytes > 0 )
            ::setsockopt( cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf_bytes, sizeof( sndbuf_bytes ) );
#ifdef TCP_NOTSENT_LOWAT
        int lowat = 16384;
        ::setsockopt( cfd, IPPROTO_TCP, TCP_NOTSENT_LOWAT, &lowat, sizeof( lowat ) );
#endif
    }

    // Returns 1 if lfd is ready for accept(), 0 on poll timeout/EINTR, -1 on error (err set).
    int poll_listener_ready( int lfd, Status& err )
    {
        pollfd pf {};
        pf.fd = lfd;
        pf.events = POLLIN;
        const int pr = ::poll( &pf, 1, kPollMs );
        if ( pr < 0 )
        {
            if ( errno == EINTR )
                return 0;
            err = errno_status( Errc::Failed, "poll", errno );
            return -1;
        }
        if ( pr == 0 )
            return 0;
        if ( ( pf.revents & ( POLLERR | POLLHUP | POLLNVAL ) ) != 0 )
        {
            err = make_status( Errc::Failed, "listener error (poll revents)" );
            return -1;
        }
        return 1;
    }
}  // namespace

TcpPullServer::TcpPullServer( int port, int sndbuf_bytes, int sndtimeo_sec )
  : port_( port ), sndbuf_bytes_( sndbuf_bytes ), write_ctx_( sndtimeo_sec )
{}

TcpPullServer::~TcpPullServer()
{
    close_all();
}

Status TcpPullServer::listen()
{
    close_all();
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( cfd_mx_ );
        aborted_ = false;  // an abort_client() of an earlier listener must not reject the new one's viewers
    }
    const int fd = ::socket( AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 );
    if ( fd < 0 )
        return errno_status( Errc::Failed, "socket", errno );
    int one = 1;
    ::setsockopt( fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof( one ) );
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl( INADDR_ANY );
    addr.sin_port = htons( static_cast<uint16_t>( port_ ) );
    if ( ::bind( fd, reinterpret_cast<sockaddr*>( &addr ), sizeof( addr ) ) < 0 )
    {
        const int e = errno;
        ::close( fd );
        return errno_status( e == EADDRINUSE ? Errc::Busy : Errc::Failed, "bind", e );
    }
    if ( ::listen( fd, 1 ) < 0 )
    {
        const int e = errno;
        ::close( fd );
        return errno_status( Errc::Failed, "listen", e );
    }
    lfd_.reset( fd );
    return {};
}

Status TcpPullServer::accept_client( const std::atomic<bool>& quit )
{
    close_client();
    if ( !lfd_.valid() )
        return make_status( Errc::Invalid, "no listener" );

    while ( !quit.load() )
    {
        Status err;
        const int ready = poll_listener_ready( lfd_.get(), err );
        if ( ready < 0 )
            return err;
        if ( ready == 0 )
            continue;
        const int cfd = ::accept4( lfd_.get(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC );
        if ( cfd >= 0 )
        {
            // Before adopt_client(): once published, abort_client() may shut the socket down from another thread.
            configure_client_socket( cfd, sndbuf_bytes_ );
            if ( !adopt_client( cfd ) )
                return make_status( Errc::Timeout, "no viewer" );
            break;
        }
        // ECONNABORTED / EPROTO: that connection died in the backlog; the listener is fine (accept(2)).
        if ( errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR && errno != ECONNABORTED && errno != EPROTO )
            return errno_status( Errc::Failed, "accept", errno );
    }
    const int cfd = write_ctx_.cfd.load( std::memory_order_acquire );
    if ( quit.load() || cfd < 0 )
    {
        close_client();
        return make_status( Errc::Timeout, "no viewer" );
    }
    return {};
}

bool TcpPullServer::adopt_client( int cfd ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( cfd_mx_ );
    if ( aborted_ )
    {
        ::close( cfd );
        return false;
    }
    write_ctx_.cfd.store( cfd, std::memory_order_release );
    return true;
}

void TcpPullServer::close_client() noexcept
{
    int fd = -1;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( cfd_mx_ );
        fd = write_ctx_.cfd.exchange( -1, std::memory_order_acq_rel );
    }
    if ( fd >= 0 )
        ::close( fd );
}

void TcpPullServer::abort_client() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( cfd_mx_ );
    aborted_ = true;
    const int fd = write_ctx_.cfd.load( std::memory_order_acquire );
    if ( fd >= 0 )
        ::shutdown( fd, SHUT_RDWR );
}

void TcpPullServer::close_all() noexcept
{
    close_client();
    lfd_.reset();
}
