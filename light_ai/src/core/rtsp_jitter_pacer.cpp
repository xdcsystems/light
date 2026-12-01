#include <new>

#include "core/rtsp_jitter_pacer.hpp"

Status RtspJitterPacer::init( int jitter_ms ) noexcept
{
    clear();
    target_us_ = int64_t { jitter_ms } * 1000;
    if ( jitter_ms <= 0 )
        return {};
    try
    {
        for ( Slot& s : slots_ )
        {
            // Written once, so that the pages are committed here and not by the first units.
            if ( s.data.capacity() < kDefaultSlotReserve )
                s.data.resize( kDefaultSlotReserve );
            s.data.clear();
        }
    }
    catch ( const std::bad_alloc& )
    {
        return make_status( Errc::NoMemory, "rtsp jitter buffer alloc failed" );
    }
    return {};
}

void RtspJitterPacer::clear() noexcept
{
    drop_head( count_ );
    head_ = 0;
    need_resync_ = false;
    fast_forwards_ = 0;
    idr_skips_ = 0;
    underruns_ = 0;
    overflow_resyncs_ = 0;
    max_depth_ = 0;
}

RtspJitterPacer::Push RtspJitterPacer::push( const uint8_t* data, size_t size, int64_t cap_us, bool is_key ) noexcept
{
    if ( data == nullptr || size == 0 )
        return Push::Ignored;
    if ( size > kMaxAuBytes )
    {
        on_corrupt();
        return Push::Rejected;
    }
    if ( count_ == kMaxSlots && !make_room( is_key ) )
        return Push::Overflow;
    Slot& s = at( count_ );
    try
    {
        // Straight to the ceiling: the buffer grows only once.
        if ( size > s.data.capacity() )
            s.data.reserve( kMaxAuBytes );
        s.data.assign( data, data + size );
    }
    catch ( const std::bad_alloc& )
    {
        on_corrupt();
        return Push::Rejected;
    }
    s.cap_us = cap_us;
    s.due_us = cap_us + target_us_;
    s.is_key = is_key;
    ++count_;
    if ( count_ > max_depth_ )
        max_depth_ = count_;
    if ( span_over() && skip_to_newest_key() )
        ++idr_skips_;
    return Push::Queued;
}

void RtspJitterPacer::on_corrupt() noexcept
{
    drop_head( count_ );
    need_resync_ = true;
}

RtspJitterPacer::Poll RtspJitterPacer::poll_action( int64_t now_us ) noexcept
{
    if ( need_resync_ )
    {
        need_resync_ = false;
        return { Action::Resync, 0 };
    }
    if ( count_ == 0 )
        return { Action::Empty, 0 };
    if ( lagging( now_us ) )
        return { Action::FastForwardDecode, 0 };
    if ( now_us >= at( 0 ).due_us )
        return { Action::DecodeAndPublish, 0 };
    waited_seq_ = head_seq_;
    return { Action::Wait, at( 0 ).due_us - now_us };
}

RtspJitterPacer::Unit RtspJitterPacer::pop( int64_t now_us, std::vector<uint8_t>& au ) noexcept
{
    if ( count_ == 0 )
    {
        au.clear();
        return {};
    }
    if ( lagging( now_us ) )
        ++fast_forwards_;
    Slot& s = at( 0 );
    const Unit unit { s.cap_us, s.due_us, s.is_key };
    // Late against its own schedule; a ring that merely ran empty between two units in time is no underrun.
    if ( now_us > unit.due_us + kUnderrunSlackUs )
        ++underruns_;
    au.swap( s.data );
    drop_head( 1 );
    return unit;
}

size_t RtspJitterPacer::reserved_bytes() const noexcept
{
    size_t bytes = 0;
    for ( const Slot& s : slots_ )
        bytes += s.data.capacity();
    return bytes;
}

void RtspJitterPacer::drop_head( int n ) noexcept
{
    if ( n <= 0 )
        return;
    head_ = ( head_ + n ) % kMaxSlots;
    count_ -= n;
    ++head_seq_;
}

bool RtspJitterPacer::skip_to_newest_key() noexcept
{
    int key = count_ - 1;
    while ( key > 0 && !at( key ).is_key )
        --key;
    if ( key <= 0 )
        return false;
    drop_head( key );
    return true;
}

bool RtspJitterPacer::make_room( bool incoming_is_key ) noexcept
{
    // The incoming key unit is the newest one: everything queued is before it.
    if ( incoming_is_key )
    {
        drop_head( count_ );
        ++idr_skips_;
        return true;
    }
    if ( skip_to_newest_key() )
    {
        ++idr_skips_;
        return true;
    }
    on_corrupt();
    ++overflow_resyncs_;
    return false;
}
