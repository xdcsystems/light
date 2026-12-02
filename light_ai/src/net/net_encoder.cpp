#include <chrono>
#include <cstdint>

#include "core/encode_pacer.hpp"
#include "core/encoder_config.hpp"
#include "core/log.hpp"
#include "core/perf_clock.hpp"
#include "core/session_warmup.hpp"
#include "net/net_encoder.hpp"

// Members in declaration order (net_encoder.hpp): the network layer, the
// frame ring, the composer (logs the stream layout), the codec (opens and
// logs), the queue, the gate, the serve session. The body starts the serve
// thread last, once everything it reaches is built; a throw anywhere
// before unwinds the members that exist, in reverse order.
NetEncoder::NetEncoder( const NetworkInit& net, const EncoderConfig& cfg, const Log& log )
  : cfg_( cfg )
  , ring_( cfg.layout )
  , composer_( cfg, log )
  , codec_( cfg, log )
  , pacer_( cfg.layout.nsrc, cfg.fps )
  , warmup_( cfg.layout.nsrc )
  , session_( cfg, queue_, gate_, log )
{
    static_cast<void>( net );
    tile_cap_us_.fill( -1 );  // no cell holds a live picture yet
    session_.start();
}

// Batch C: the pipeline gates GPU box drawing on this (one call site:
// pipeline.cpp).
bool NetEncoder::viewer_active() const
{
    return gate_.active();
}

uint32_t NetEncoder::session_epoch() const noexcept
{
    return gate_.epoch();
}

// The first publish of a new session (any of the three publishers): the
// canvas starts gray, and a deferred multi-view frame of the previous
// session is dropped. True when this call started the session.
bool NetEncoder::enter_session( uint32_t epoch, int64_t now_us ) noexcept
{
    if ( !warmup_.enter( epoch, now_us ) )
        return false;
    composer_.reset_canvas();
    drop_dirty();
    tile_cap_us_.fill( -1 );
    return true;
}

// The deferred canvas is gone: encoded, dropped with its session, or never to be.
void NetEncoder::drop_dirty() noexcept
{
    canvas_dirty_ = false;
    dirty_dq_us_ = -1;
    dirty_cap_us_ = -1;
}

void NetEncoder::mark_dirty( int64_t ts_us, int64_t dq_us, int64_t cap_us ) noexcept
{
    canvas_dirty_ = true;
    dirty_ts_us_ = ts_us;
    dirty_dq_us_ = dq_us;
    dirty_cap_us_ = cap_us;
}

// [perf] aoi: the age of the encoded frame; skew (multi-view): the capture spread of the canvas cells.
void NetEncoder::record_image_age( int64_t now_us, int64_t cap_us ) noexcept
{
    perf_.add_aoi( now_us, cap_us );
    double skew_ms = 0.0;
    if ( cfg_.layout.nsrc > 1 && tile_skew_ms( tile_cap_us_, now_us, skew_ms ) )
        perf_.skew.add( skew_ms );
}

// compose() is one composer pass; its time (plus any prior RGA pass of the
// same frame, excluding GPU overlay draw) goes into the cmp_max window.
void NetEncoder::record_compose_ms( double cmp_ms ) noexcept
{
    if ( cmp_ms > perf_.compose_ms_max )
        perf_.compose_ms_max = cmp_ms;
}

template <typename Compose>
Status NetEncoder::timed_compose( Compose&& compose, double base_ms ) noexcept
{
    const auto t0 = PerfClock::now();
    const Status st = compose();
    record_compose_ms( base_ms + ms_since( t0 ) );
    return st;
}

// The encoded tail of every publisher, in this order: the canvas is no
// longer dirty, the codec timestamp (the publish time, or -1 for the 30 fps
// grid), the next ring slot, the timed compose( slot, out ) into it, then a
// failed compose ends THIS session only (serve() reopens the stream path),
// and a good one is encoded.
int NetEncoder::acquire_slot_or_drain( uint32_t epoch, bool& drain_failed ) noexcept
{
    drain_failed = false;
    const int slot = ring_.acquire_writable();
    if ( slot >= 0 )
        return slot;
    gate_.run( epoch, [this, &drain_failed]( const NetSessionGate::Session& s ) {
        if ( !codec_.drain_ready( s, queue_ ).ok() )
        {
            queue_.fail( s.epoch );
            drain_failed = true;
        }
    } );
    sync_flush_backpressure( epoch );
    return drain_failed ? -1 : ring_.acquire_writable();
}

template <typename Compose>
void NetEncoder::compose_and_encode( int slot, uint32_t epoch, int64_t now_us, int64_t ts_flag, const PerfStamps stamps,
                                     Compose&& compose, EncodeLatKind lat_kind, double prior_cmp_ms ) noexcept
{
    drop_dirty();
    // [perf] lat, or dlat for flush_dirty() (EncodeLatKind::Dirty): dequeue -> encode entry (now_us, read on entry of the
    // publisher). Counted before the compose: also when the compose or the encode then fails (the session ends)
    // or the session is gone (frame dropped).
    if ( stamps.dq_us >= 0 && now_us >= stamps.dq_us )
        ( lat_kind == EncodeLatKind::Dirty ? perf_.dirty_lat : perf_.lat )
            .add( static_cast<double>( now_us - stamps.dq_us ) / 1000.0 );
    ts_us_ = ( ts_flag >= 0 ) ? now_us : -1;
    if ( !timed_compose( [&] { return compose( slot, ring_.buf( slot ) ); }, prior_cmp_ms ).ok() )
    {
        queue_.fail( epoch );
        return;
    }
    if ( lat_kind != EncodeLatKind::Idle )
    {
        record_image_age( now_us, stamps.cap_us );
        perf_.add_pacer_step( pacer_.last_step_us() );
    }
    run_encoded( epoch, PerfClock::now() );
}

// The publish clock (steady_us): one read per publish, used by the session
// warmup, the pacer and as the VFR pts of a timestamped frame. The frame's
// ts_us (its capture stamp, else its dequeue time; may be -1) is only checked for >= 0.
void NetEncoder::publish( int tensor_fd, const LbGeom& band, int64_t ts_us, int src_idx, bool defer_encode,
                          OverlayDrawHook overlay, int64_t dq_us, int64_t cap_us, bool tensor_dma32 ) noexcept
{
    if ( !gate_.active() )
    {
        drop_dirty();
        return;
    }
    // The session this publish belongs to: loaded after active(), so a
    // session seen live is seen with its own epoch (NetSessionGate::open
    // stores the epoch first). The pacer and a fail() use it.
    const uint32_t epoch = gate_.epoch();
    const int64_t now_us = steady_us( PerfClock::now() );
    // A new session starts on a gray canvas and holds its first encode
    // until every source cell has a picture of this session, or 200 ms
    // (core/session_warmup.hpp). The cell is the one place_tile writes.
    enter_session( epoch, now_us );
    const TilePlacement tp = place_tile( cfg_.layout, band, src_idx );
    pacer_.observe_source( tp.cell, now_us );
    warmup_.refreshed( tp.cell );
    // Multi-view: frames closer than the pacing step (or deferred because the
    // next completed NPU slot is already waiting in the FIFO) update their
    // tile in the canvas and arm canvas_dirty_ for flush_dirty().
    const bool multi = cfg_.layout.nsrc > 1;
    const bool warm_ready = warmup_.ready( now_us );
    const bool hold_for_peer = defer_encode && multi;
    bool do_enc = false;
    int enc_slot = -1;
    if ( warm_ready && !hold_for_peer )
    {
        bool drain_failed = false;
        enc_slot = acquire_slot_or_drain( epoch, drain_failed );
        if ( drain_failed )
            return;
        if ( enc_slot >= 0 )
        {
            const PacketQueue::Backlog bl = queue_.backlog( now_us );
            do_enc = pacer_.admit( now_us, bl.depth, epoch, bl.head_age_us );
        }
    }
    if ( warm_ready )
        do_enc ? ++perf_.enc_admit : ++perf_.enc_skip;
    // Single view skipped by the pacer: no persistent multi-view canvas to
    // keep fresh, so skip both RGA passes and the GPU overlay draw.
    if ( !do_enc && !multi )
        return;

    // Step 1: RGA crops/scales the clean NPU tensor into the RGB888 output
    // canvas tile. Step 2: overlay draws 1:1 onto the canvas tile (GPU +
    // sync_cpu or CPU fallback). Step 3 (when do_enc): RGA converts canvas
    // RGB888 -> NV12 ring slot and h264_rkmpp encodes under the session gate.
    const auto t_tile = PerfClock::now();
    const Status tile_st = composer_.compose_tile( tensor_fd, tp, tensor_dma32 );
    const double tile_ms = ms_since( t_tile );
    if ( !tile_st.ok() )
    {
        record_compose_ms( tile_ms );
        drop_dirty();
        queue_.fail( epoch );
        return;
    }
    if ( multi )
        tile_cap_us_[static_cast<size_t>( tp.cell )] = cap_us;
    if ( overlay.fn != nullptr && !overlay.fn( overlay.ctx, tp.dst ) )
    {
        record_compose_ms( tile_ms );
        drop_dirty();
        return;
    }

    if ( do_enc )
    {
        compose_and_encode(
            enc_slot, epoch, now_us, ts_us, PerfStamps { dq_us, cap_us },
            [this]( int /*slot*/, MppBuffer out ) { return composer_.flush_canvas( out ); }, EncodeLatKind::Direct, tile_ms );
        return;
    }
    record_compose_ms( tile_ms );
    if ( warm_ready )
        mark_dirty( ts_us, dq_us, cap_us );
}

int64_t NetEncoder::next_flush_us() const noexcept
{
    if ( !canvas_dirty_ || cfg_.layout.nsrc <= 1 || !gate_.active() )
        return -1;
    const int64_t now_us = steady_us( PerfClock::now() );
    const PacketQueue::Backlog bl = queue_.backlog( now_us );
    return pacer_.next_tick_us( now_us, bl.depth, bl.head_age_us );
}

void NetEncoder::flush_dirty() noexcept
{
    if ( !canvas_dirty_ || cfg_.layout.nsrc <= 1 )
        return;
    if ( !gate_.active() )
    {
        drop_dirty();
        return;
    }
    const uint32_t epoch = gate_.epoch();
    const int64_t now_us = steady_us( PerfClock::now() );
    if ( enter_session( epoch, now_us ) )
        return;
    if ( !warmup_.ready( now_us ) )
        return;
    bool drain_failed = false;
    const int enc_slot = acquire_slot_or_drain( epoch, drain_failed );
    if ( drain_failed || enc_slot < 0 )
        return;
    const PacketQueue::Backlog bl = queue_.backlog( now_us );
    if ( !pacer_.admit( now_us, bl.depth, epoch, bl.head_age_us ) )
        return;
    ++perf_.enc_admit;
    compose_and_encode(
        enc_slot, epoch, now_us, dirty_ts_us_, PerfStamps { dirty_dq_us_, dirty_cap_us_ },
        [this]( int /*slot*/, MppBuffer out ) { return composer_.flush_canvas( out ); }, EncodeLatKind::Dirty );
}

// NO SIGNAL publish (idle): mirrors publish() -- encode under the gate,
// RGA outside it, error path wakes serve(). The caller paces idle
// encodes at a fixed fps; the pacer stamps them in the same budget as
// live ones: a live frame right after an idle one sees a fresh stamp and
// skips the duplicate encode (multi-view window).
// Session warmup as in publish(): the plate refreshes the absent cells;
// while the session is held (or the queue is busy) the tick updates the
// canvas only (multi-view), and the pacer is consulted only once the
// session is released. An idle tick can release the session.
// The frame counter and the timing stats never see idle frames.
// Unlike publish() and flush_dirty(), no session leaves canvas_dirty_ as
// it is: harmless, a new session clears it in enter_session() first.
void NetEncoder::publish_idle( int64_t ts_us, const bool* absent, int nabs ) noexcept
{
    const StreamLayout& lay = cfg_.layout;
    if ( !gate_.active() )
        return;
    const uint32_t epoch = gate_.epoch();  // see publish()
    const int64_t now_us = steady_us( PerfClock::now() );
    enter_session( epoch, now_us );
    bool any = false;
    for ( int s = 0; s < lay.nsrc; ++s )
    {
        if ( !tile_absent( absent, nabs, s ) )
            continue;
        any = true;
        warmup_.refreshed( s );  // the cell compose_idle() plates below
        tile_cap_us_[static_cast<size_t>( s )] = -1;
    }
    if ( !any )
        return;  // every tile went live since the tick was scheduled
    const bool warm_ready = warmup_.ready( now_us );
    bool do_enc = false;
    int enc_slot = -1;
    if ( warm_ready )
    {
        bool drain_failed = false;
        enc_slot = acquire_slot_or_drain( epoch, drain_failed );
        if ( drain_failed )
            return;
        if ( enc_slot >= 0 )
        {
            const PacketQueue::Backlog bl = queue_.backlog( now_us );
            do_enc = pacer_.admit_idle( now_us, bl.depth, epoch, bl.head_age_us );
        }
    }
    if ( warm_ready )
        do_enc ? ++perf_.idle_admit : ++perf_.idle_skip;
    if ( !do_enc )
    {
        // Held, queue busy, or all VPU slots busy: multi-view still plates absent cells.
        if ( lay.nsrc > 1 && !composer_.compose_idle( absent, nabs, nullptr ).ok() )
            queue_.fail( epoch );
        return;
    }
    compose_and_encode(
        enc_slot, epoch, now_us, ts_us, PerfStamps {},
        [&]( int /*slot*/, MppBuffer out ) { return composer_.compose_idle( absent, nabs, out ); }, EncodeLatKind::Idle );
}

void NetEncoder::run_encoded( uint32_t epoch, std::chrono::steady_clock::time_point now ) noexcept
{
    if ( epoch != perf_epoch_ )
        enc_lap_.reset();  // no interval across sessions
    perf_epoch_ = epoch;
    double dt_ms = 0.0;
    if ( enc_lap_.lap( now, dt_ms ) )
        perf_.add_dt_enc( dt_ms );

    const auto enc_t0 = PerfClock::now();
    // No session or epoch changed while cropping: drop the stale frame.
    gate_.run( epoch, [this]( const NetSessionGate::Session& s ) {
        if ( const Status est = codec_.encode( ring_.frame( ring_.current() ), ts_us_, s, queue_ ); !est.ok() )
            queue_.fail( s.epoch );
    } );
    const double h264_ms = ms_since( enc_t0 );
    if ( h264_ms > perf_.h264_ms_max )
        perf_.h264_ms_max = h264_ms;
    sync_flush_backpressure( epoch );
}

void NetEncoder::sync_flush_backpressure( uint32_t epoch ) noexcept
{
    const uint64_t cur_qf = codec_.q_flush_cnt();
    if ( cur_qf > last_q_flush_ )
    {
        last_q_flush_ = cur_qf;
        pacer_.observe_flush( steady_us( PerfClock::now() ), epoch );
    }
}

EncPerfWindow NetEncoder::take_perf() noexcept
{
    perf_.eagain_cnt = eagain_.take( codec_.eagain_cnt() );
    perf_.pts_clamp_cnt = pts_clamp_.take( codec_.pts_clamp_cnt() );
    perf_.q_flush_cnt = q_flush_.take( codec_.q_flush_cnt() );
    const EncPerfWindow out = perf_;
    perf_.reset();
    return out;
}
