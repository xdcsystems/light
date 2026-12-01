// RAII guard registering the active TcpPullServer pointer under a mutex so
// stop() / the destructor can call abort_client() on an in-flight viewer session.

#pragma once

#include <mutex>

#include "core/non_copyable.hpp"

class TcpPullServer;

template <typename Mutex>
class TcpReg : private NonMovable<TcpReg<Mutex>>
{
public:
    TcpReg( Mutex& m, TcpPullServer*& s, TcpPullServer& t ) : mx_( m ), slot_( s )
    {
        const std::lock_guard<Mutex> lk( mx_ );
        slot_ = &t;
    }
    ~TcpReg()
    {
        const std::lock_guard<Mutex> lk( mx_ );
        slot_ = nullptr;
    }

private:
    Mutex& mx_;
    TcpPullServer*& slot_;
};
