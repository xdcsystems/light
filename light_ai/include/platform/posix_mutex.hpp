// SPDX-License-Identifier: MIT
// PosixMutex & PosixLockGuard: zero-throw RAII over pthread_mutex_t for noexcept paths (BioEngine).
// std::mutex::lock() reports failure by throwing std::system_error, which std::terminate()s inside a noexcept
// function; here every failure is a return code the caller turns into a Status or a safe default.
//
// PosixMutex prefers PTHREAD_PRIO_INHERIT and falls back to PTHREAD_PRIO_NONE when the kernel / container refuses it
// (ENOTSUP / EPERM). A failed init never terminates: the mutex stays unusable and lock() fails closed with the init
// error. Unlike PiMutex (which std::terminate()s on a pthread error) nothing here aborts the process.
// Precondition for destruction: no thread holds or waits on the mutex (all workers joined).

#pragma once

#include <cerrno>
#include <pthread.h>

#include "core/non_copyable.hpp"

namespace light_ai::platform
{
class PosixMutex : private NonMovable<PosixMutex>
{
public:
    PosixMutex() noexcept
    {
        pthread_mutexattr_t attr {};
        const int attr_rc = ::pthread_mutexattr_init( &attr );
        if ( attr_rc != 0 )
        {
            init_err_ = attr_rc;
            return;
        }
        const int pi_rc = init_with_protocol( attr, PTHREAD_PRIO_INHERIT );
        int rc = pi_rc;
        if ( pi_rc == ENOTSUP || pi_rc == EPERM )
        {
            rc = init_with_protocol( attr, PTHREAD_PRIO_NONE );
        }
        static_cast<void>( ::pthread_mutexattr_destroy( &attr ) );
        init_ok_ = ( rc == 0 );
        init_err_ = rc;
        prio_inherit_ = ( pi_rc == 0 );
    }

    ~PosixMutex() noexcept
    {
        if ( init_ok_ )
        {
            static_cast<void>( ::pthread_mutex_destroy( &mu_ ) );
        }
    }

    // const + mutable mu_: lets const accessors (BioEngine metric getters) lock. 0 on success, else an errno value.
    [[nodiscard]] int lock() const noexcept
    {
        if ( !init_ok_ )
        {
            return init_err_ != 0 ? init_err_ : EINVAL;
        }
        return ::pthread_mutex_lock( &mu_ );
    }

    // Non-blocking lock attempt for RT paths. 0 on success, EBUSY if already held, else init/pthread errno.
    [[nodiscard]] int try_lock() const noexcept
    {
        if ( !init_ok_ )
        {
            return init_err_ != 0 ? init_err_ : EINVAL;
        }
        return ::pthread_mutex_trylock( &mu_ );
    }

    // Only after a lock() that returned 0 (PosixLockGuard enforces it).
    void unlock() const noexcept { static_cast<void>( ::pthread_mutex_unlock( &mu_ ) ); }

    bool init_ok() const noexcept { return init_ok_; }
    int init_error() const noexcept { return init_err_; }
    bool prio_inherit_enabled() const noexcept { return prio_inherit_; }

private:
    int init_with_protocol( pthread_mutexattr_t& attr, const int protocol ) noexcept
    {
        const int set_rc = ::pthread_mutexattr_setprotocol( &attr, protocol );
        return set_rc != 0 ? set_rc : ::pthread_mutex_init( &mu_, &attr );
    }

    mutable pthread_mutex_t mu_ {};
    int init_err_ = 0;
    bool init_ok_ = false;
    bool prio_inherit_ = false;
};

// Scoped lock that never throws: check locked() (or rc()) before touching the guarded state.
class PosixLockGuard : private NonMovable<PosixLockGuard>
{
public:
    explicit PosixLockGuard( const PosixMutex& m ) noexcept : m_( m ), rc_( m.lock() ) {}

    ~PosixLockGuard() noexcept
    {
        if ( rc_ == 0 )
        {
            m_.unlock();
        }
    }

    int rc() const noexcept { return rc_; }
    bool locked() const noexcept { return rc_ == 0; }

private:
    const PosixMutex& m_;
    int rc_;
};

// Non-blocking scoped lock that never throws: check locked() before touching guarded state.
class PosixTryLockGuard : private NonMovable<PosixTryLockGuard>
{
public:
    explicit PosixTryLockGuard( const PosixMutex& m ) noexcept : m_( m ), rc_( m.try_lock() ) {}

    ~PosixTryLockGuard() noexcept
    {
        if ( rc_ == 0 )
        {
            m_.unlock();
        }
    }

    int rc() const noexcept { return rc_; }
    bool locked() const noexcept { return rc_ == 0; }

private:
    const PosixMutex& m_;
    int rc_;
};
}  // namespace light_ai::platform
