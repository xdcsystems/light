// StackThread: a joining thread with a chosen stack size. std::thread always takes
// the default (8 MiB on this board), and mlockall(MCL_FUTURE) locks the whole of
// it into RAM. The entry is a member function fixed at compile time and the only
// argument is the object: no closure, no allocation of its own.
// Joins on destruction and before a new start. POSIX, no virtuals, no heap.

#pragma once

#include <algorithm>
#include <climits>  // PTHREAD_STACK_MIN
#include <cstddef>
#include <pthread.h>

#include "core/non_copyable.hpp"
#include "core/status.hpp"

class StackThread : private NonCopyable<StackThread>
{
public:
    StackThread() noexcept = default;
    ~StackThread() { join(); }

    // Joins a running thread, then runs (obj.*Method)() on a new one with a stack
    // of stack_bytes, raised to PTHREAD_STACK_MIN. obj must live until the join.
    // Not ok: no thread runs.
    template <class T, void ( T::*Method )() noexcept>
    Status start( T& obj, size_t stack_bytes ) noexcept
    {
        join();
        pthread_attr_t attr;
        if ( const int rc = ::pthread_attr_init( &attr ); rc != 0 )
            return errno_status( Errc::Failed, "pthread_attr_init failed", rc );
        // A sysconf() call since glibc 2.34, which may fail with -1.
        const long floor = static_cast<long>( PTHREAD_STACK_MIN );
        const size_t min_stack = floor > 0 ? static_cast<size_t>( floor ) : 0U;
        int rc = ::pthread_attr_setstacksize( &attr, std::max<size_t>( stack_bytes, min_stack ) );
        if ( rc == 0 )
        {
            rc = ::pthread_create(
                    &th_, &attr,
                    +[]( void* arg ) -> void* {
                        ( static_cast<T*>( arg )->*Method )();
                        return nullptr;
                    },
                    &obj );
        }
        ::pthread_attr_destroy( &attr );
        if ( rc != 0 )
            return errno_status( Errc::Failed, "thread start failed", rc );
        running_ = true;
        return {};
    }

    // Idempotent. Not from the thread itself.
    void join() noexcept
    {
        if ( running_ && ::pthread_join( th_, nullptr ) == 0 )
            running_ = false;
    }

    bool joinable() const noexcept { return running_; }

private:
    pthread_t th_ {};
    bool running_ = false;
};
