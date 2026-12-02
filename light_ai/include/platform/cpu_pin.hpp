// Shared thread CPU-affinity helper (POSIX sched_setaffinity).

#pragma once

#include <sched.h>
#include <cerrno>

namespace light_ai::platform
{
inline bool pin_current_thread_cores( int first, int last ) noexcept
{
    if ( first < 0 || last >= CPU_SETSIZE || first > last )
    {
        errno = EINVAL;
        return false;
    }
    cpu_set_t set {};
    CPU_ZERO( &set );
    for ( int c = first; c <= last; ++c )
        CPU_SET( c, &set );
    return ::sched_setaffinity( 0, sizeof( set ), &set ) == 0;
}
}  // namespace light_ai::platform
