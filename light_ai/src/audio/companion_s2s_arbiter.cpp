// SPDX-License-Identifier: MIT
// src/audio/companion_s2s_arbiter.cpp
// Voice Producer A/B priority arbiter, thermal/sleep suppression, self-voice masking,
// and non-blocking UDP S2S receiver (PR-W6-01).

#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "audio/companion_s2s_arbiter.hpp"

namespace light_ai::audio
{

namespace
{

constexpr int64_t kOneSecondNs = 1000000000LL;
constexpr uint32_t kIpv4LoopbackMask = 0xFF000000u;
constexpr uint32_t kIpv4LoopbackNet = 0x7F000000u;

bool is_ipv4_loopback( const struct in_addr& addr ) noexcept
{
    const uint32_t host_ip = ntohl( addr.s_addr );
    return ( host_ip & kIpv4LoopbackMask ) == kIpv4LoopbackNet;
}

}  // namespace

bool is_companion_suppressed( const VoiceSuppressionPolicy& policy ) noexcept
{
    if ( policy.thermal_level >= 3u || policy.pause_voice != 0u )
    {
        return true;
    }
    switch ( policy.bio_phase )
    {
        case ipc::BioPhase::SleepConsolidation:
        case ipc::BioPhase::DegradedFreeze:
            return true;
        case ipc::BioPhase::Awake:
        case ipc::BioPhase::QuietWatch:
        case ipc::BioPhase::WakeOnDemand:
        case ipc::BioPhase::DegradedSlowTime:
            return false;
    }
    return true;
}

void VoiceProducerArbiter::set_state_locked( const ArbiterState next ) noexcept
{
    state_ = next;
    atomic_state_.store( static_cast<uint8_t>( next ), std::memory_order_release );
}

void VoiceProducerArbiter::restore_idle_if_locked( const ArbiterState expected ) noexcept
{
    if ( state_ == expected )
    {
        set_state_locked( suppressed_ ? ArbiterState::Suppressed : ArbiterState::Idle );
    }
}

Status VoiceProducerArbiter::attach_sink( AlsaPlaybackSink* const sink ) noexcept
{
    if ( sink == nullptr )
    {
        return make_status( Errc::Invalid, "voice_arbiter: null sink" );
    }
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    sink_ = sink;
    return {};
}

void VoiceProducerArbiter::detach_sink() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    b_epoch_.fetch_add( 1uLL, std::memory_order_acq_rel );
    sink_ = nullptr;
    set_state_locked( suppressed_ ? ArbiterState::Suppressed : ArbiterState::Idle );
}

void VoiceProducerArbiter::record_voice_activity( const int64_t now_ns ) noexcept
{
    if ( now_ns <= 0LL )
    {
        return;
    }
    int64_t prev = last_voice_ns_.load( std::memory_order_acquire );
    while ( now_ns > prev )
    {
        if ( last_voice_ns_.compare_exchange_weak(
                 prev, now_ns, std::memory_order_acq_rel, std::memory_order_acquire ) )
        {
            break;
        }
    }
}

Status VoiceProducerArbiter::abort_and_rearm_sink_locked_io( AlsaPlaybackSink* const sink,
                                                             const uint64_t expected_gen ) noexcept
{
    const Status abort_st = sink->barge_in_abort();
    bool allow_clear = false;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        allow_clear = ( barge_in_gen_ == expected_gen && state_ != ArbiterState::BargeInCooldown && sink_ == sink );
    }
    if ( !allow_clear )
    {
        return make_status( Errc::Busy, "voice_arbiter: barge-in superseded preemption" );
    }
    sink->clear_barge_in();
    return abort_st;
}

Status VoiceProducerArbiter::write_one_chunk_a( const float* const pcm_24k,
                                                const std::size_t chunk,
                                                const int64_t now_ns ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink = nullptr;
    bool need_preempt_b = false;
    uint64_t gen = 0uLL;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( sink_ == nullptr )
        {
            return make_status( Errc::Absent, "voice_arbiter: no sink attached" );
        }
        if ( state_ == ArbiterState::BargeInCooldown )
        {
            return make_status( Errc::Busy, "voice_arbiter: barge-in cooldown active" );
        }
        if ( state_ == ArbiterState::PlayingB )
        {
            b_epoch_.fetch_add( 1uLL, std::memory_order_acq_rel );
            ++stats_.b_preempted_by_a;
            need_preempt_b = true;
        }
        set_state_locked( ArbiterState::PlayingA );
        sink = sink_;
        gen = barge_in_gen_;
    }

    if ( need_preempt_b )
    {
        const Status abort_st = abort_and_rearm_sink_locked_io( sink, gen );
        if ( !abort_st.ok() )
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            restore_idle_if_locked( ArbiterState::PlayingA );
            return abort_st;
        }
    }

    const Status st = sink->write_24k_float( pcm_24k, chunk );
    if ( !st.ok() )
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        restore_idle_if_locked( ArbiterState::PlayingA );
        return st;
    }
    record_voice_activity( now_ns );
    return {};
}

Status VoiceProducerArbiter::write_producer_a( const float* const pcm_24k,
                                               const std::size_t count,
                                               const int64_t now_ns ) noexcept
{
    if ( pcm_24k == nullptr || count == 0u )
    {
        return make_status( Errc::Invalid, "voice_arbiter: invalid producer A buffer" );
    }

    std::size_t offset = 0u;
    while ( offset < count )
    {
        const std::size_t chunk = std::min<std::size_t>( count - offset, kPlaybackMaxChunk24k );
        const Status st = write_one_chunk_a( pcm_24k + offset, chunk, now_ns );
        if ( !st.ok() )
        {
            return st;
        }
        offset += chunk;
    }
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    ++stats_.a_chunks_written;
    return {};
}

Status VoiceProducerArbiter::finish_producer_a( const int64_t now_ns ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink = nullptr;
    bool reset_only = false;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( sink_ == nullptr )
        {
            return make_status( Errc::Absent, "voice_arbiter: no sink attached" );
        }
        if ( state_ != ArbiterState::PlayingA )
        {
            if ( state_ != ArbiterState::Idle )
            {
                return {};
            }
            reset_only = true;
        }
        sink = sink_;
    }
    if ( reset_only )
    {
        sink->reset_reopen_budget();
        return {};
    }

    const Status st = sink->drain();
    record_voice_activity( now_ns );

    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    restore_idle_if_locked( ArbiterState::PlayingA );
    return st;
}

Status VoiceProducerArbiter::write_one_chunk_b( const float* const pcm_24k,
                                                const std::size_t chunk,
                                                const uint64_t epoch,
                                                const int64_t now_ns ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink = nullptr;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( sink_ == nullptr )
        {
            return make_status( Errc::Absent, "voice_arbiter: no sink attached" );
        }
        if ( suppressed_ || state_ != ArbiterState::PlayingB || b_epoch_.load( std::memory_order_acquire ) != epoch )
        {
            return make_status( Errc::Busy, "voice_arbiter: producer B preempted" );
        }
        sink = sink_;
    }

    const Status st = sink->write_24k_float( pcm_24k, chunk );
    if ( !st.ok() )
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( b_epoch_.load( std::memory_order_acquire ) == epoch )
        {
            restore_idle_if_locked( ArbiterState::PlayingB );
        }
        return st;
    }
    record_voice_activity( now_ns );
    return {};
}

Status VoiceProducerArbiter::write_producer_b( const float* const pcm_24k,
                                               const std::size_t count,
                                               const int64_t now_ns ) noexcept
{
    if ( pcm_24k == nullptr || count == 0u )
    {
        return make_status( Errc::Invalid, "voice_arbiter: invalid producer B buffer" );
    }

    uint64_t epoch = 0uLL;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( sink_ == nullptr )
        {
            return make_status( Errc::Absent, "voice_arbiter: no sink attached" );
        }
        if ( suppressed_ || state_ == ArbiterState::Suppressed )
        {
            ++stats_.b_rejected_suppressed;
            return make_status( Errc::Busy, "voice_arbiter: producer B suppressed" );
        }
        if ( state_ == ArbiterState::PlayingA || state_ == ArbiterState::BargeInCooldown )
        {
            ++stats_.b_rejected_busy;
            return make_status( Errc::Busy, "voice_arbiter: producer B blocked by priority" );
        }
        set_state_locked( ArbiterState::PlayingB );
        epoch = b_epoch_.load( std::memory_order_acquire );
    }

    std::size_t offset = 0u;
    while ( offset < count )
    {
        const std::size_t chunk = std::min<std::size_t>( count - offset, kPlaybackMaxChunk24k );
        const Status st = write_one_chunk_b( pcm_24k + offset, chunk, epoch, now_ns );
        if ( !st.ok() )
        {
            return st;
        }
        offset += chunk;
    }
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    ++stats_.b_chunks_written;
    return {};
}

Status VoiceProducerArbiter::finish_producer_b( const int64_t now_ns ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink = nullptr;
    uint64_t epoch = 0uLL;
    bool reset_only = false;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( sink_ == nullptr )
        {
            return make_status( Errc::Absent, "voice_arbiter: no sink attached" );
        }
        if ( state_ != ArbiterState::PlayingB )
        {
            if ( state_ != ArbiterState::Idle )
            {
                return {};
            }
            reset_only = true;
        }
        epoch = b_epoch_.load( std::memory_order_acquire );
        sink = sink_;
    }
    if ( reset_only )
    {
        sink->reset_reopen_budget();
        return {};
    }

    const Status st = sink->drain();
    record_voice_activity( now_ns );

    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    if ( b_epoch_.load( std::memory_order_acquire ) == epoch )
    {
        restore_idle_if_locked( ArbiterState::PlayingB );
    }
    return st;
}

Status VoiceProducerArbiter::trigger_barge_in( const int64_t now_ns ) noexcept
{
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        b_epoch_.fetch_add( 1uLL, std::memory_order_acq_rel );
        ++barge_in_gen_;
        set_state_locked( ArbiterState::BargeInCooldown );
        ++stats_.barge_in_aborts;
    }
    record_voice_activity( now_ns );

    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink = nullptr;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( state_ == ArbiterState::BargeInCooldown )
        {
            sink = sink_;
        }
    }
    if ( sink == nullptr )
    {
        return {};
    }
    return sink->barge_in_abort();
}

void VoiceProducerArbiter::clear_barge_in() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink = nullptr;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        if ( state_ == ArbiterState::BargeInCooldown )
        {
            set_state_locked( suppressed_ ? ArbiterState::Suppressed : ArbiterState::Idle );
            sink = sink_;
        }
    }
    if ( sink != nullptr )
    {
        sink->clear_barge_in();
    }
}

Status VoiceProducerArbiter::update_suppression( const VoiceSuppressionPolicy& policy,
                                                 const int64_t now_ns ) noexcept
{
    const bool suppress = is_companion_suppressed( policy );
    const std::lock_guard<light_ai::platform::PiMutex> io_lk( sink_io_mu_ );
    AlsaPlaybackSink* sink_to_abort = nullptr;
    uint64_t gen = 0uLL;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        suppressed_ = suppress;
        if ( suppress && state_ == ArbiterState::PlayingB )
        {
            b_epoch_.fetch_add( 1uLL, std::memory_order_acq_rel );
            set_state_locked( ArbiterState::Suppressed );
            sink_to_abort = sink_;
            gen = barge_in_gen_;
        }
        if ( suppress && state_ == ArbiterState::Idle )
        {
            set_state_locked( ArbiterState::Suppressed );
        }
        if ( !suppress && state_ == ArbiterState::Suppressed )
        {
            set_state_locked( ArbiterState::Idle );
        }
    }

    if ( sink_to_abort != nullptr )
    {
        record_voice_activity( now_ns );
        return abort_and_rearm_sink_locked_io( sink_to_abort, gen );
    }
    return {};
}

bool VoiceProducerArbiter::is_self_voice_active( const int64_t now_ns ) const noexcept
{
    const auto st = static_cast<ArbiterState>( atomic_state_.load( std::memory_order_acquire ) );
    if ( st == ArbiterState::PlayingA || st == ArbiterState::PlayingB )
    {
        return true;
    }
    const int64_t last_ns = last_voice_ns_.load( std::memory_order_acquire );
    if ( last_ns <= 0LL || now_ns < last_ns )
    {
        return false;
    }
    return ( static_cast<uint64_t>( now_ns ) - static_cast<uint64_t>( last_ns ) ) <=
           static_cast<uint64_t>( kSelfVoiceTailNs );
}

void VoiceProducerArbiter::tag_capture_frame( AudioFrame& frame, const int64_t now_ns ) const noexcept
{
    if ( is_self_voice_active( now_ns ) )
    {
        frame.flags = static_cast<uint8_t>( frame.flags | kAudioFlagSelfVoice );
    }
}

ArbiterState VoiceProducerArbiter::state() const noexcept
{
    return static_cast<ArbiterState>( atomic_state_.load( std::memory_order_acquire ) );
}

VoiceArbiterStats VoiceProducerArbiter::stats() const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    return stats_;
}

Status CompanionS2sReceiver::open( const CompanionS2sReceiverConfig& cfg ) noexcept
{
    if ( cfg.bind_ip.empty() || cfg.max_packets_per_sec == 0u )
    {
        return make_status( Errc::Invalid, "companion_rx: invalid bind_ip or rate limit" );
    }

    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons( cfg.port );
    if ( ::inet_pton( AF_INET, cfg.bind_ip.c_str(), &addr.sin_addr ) != 1 )
    {
        return make_status( Errc::Invalid, "companion_rx: invalid IPv4 address" );
    }

    const bool loopback = is_ipv4_loopback( addr.sin_addr );
    if ( !loopback && !cfg.auth_key.configured )
    {
        return make_status( Errc::Invalid, "companion_rx: non-loopback bind requires auth key" );
    }
    const bool effective_require_auth = cfg.require_auth || !loopback;
    if ( effective_require_auth && !cfg.auth_key.configured )
    {
        return make_status( Errc::Invalid, "companion_rx: auth required without key" );
    }

    light_ai::platform::UniqueFd fd( ::socket( AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 ) );
    if ( !fd.valid() )
    {
        return errno_status( Errc::Failed, "companion_rx: socket failed", errno );
    }

    const int rcvbuf = kCompanionRecvBufBytes;
    (void)::setsockopt( fd.get(), SOL_SOCKET, SO_RCVBUF, &rcvbuf, static_cast<socklen_t>( sizeof( rcvbuf ) ) );

    if ( ::bind( fd.get(), reinterpret_cast<const struct sockaddr*>( &addr ), sizeof( addr ) ) != 0 )
    {
        return errno_status( Errc::Busy, "companion_rx: bind failed", errno );
    }

    struct sockaddr_in bound {};
    socklen_t bound_len = sizeof( bound );
    if ( ::getsockname( fd.get(), reinterpret_cast<struct sockaddr*>( &bound ), &bound_len ) != 0 )
    {
        return errno_status( Errc::Failed, "companion_rx: getsockname failed", errno );
    }

    close();
    sock_fd_ = std::move( fd );
    bound_port_ = ntohs( bound.sin_port );
    auth_key_ = cfg.auth_key;
    require_auth_ = effective_require_auth;
    max_packets_per_sec_ = cfg.max_packets_per_sec;
    rate_window_init_ = false;
    rate_window_start_ns_ = 0LL;
    rate_window_count_ = 0u;
    replay_.reset();
    seen_stream_count_ = 0u;
    seen_stream_pos_ = 0u;
    stats_ = {};
    return {};
}

void CompanionS2sReceiver::close() noexcept
{
    sock_fd_.reset();
    bound_port_ = 0u;
    require_auth_ = false;
    rate_window_init_ = false;
    rate_window_start_ns_ = 0LL;
    rate_window_count_ = 0u;
    replay_.reset();
    seen_stream_count_ = 0u;
    seen_stream_pos_ = 0u;
    std::fill( auth_key_.bytes.begin(), auth_key_.bytes.end(), static_cast<uint8_t>( 0u ) );
    std::atomic_signal_fence( std::memory_order_seq_cst );
    auth_key_.configured = false;
}

bool CompanionS2sReceiver::allow_rate( const int64_t now_ns ) noexcept
{
    if ( !rate_window_init_ || now_ns < rate_window_start_ns_ ||
         ( static_cast<uint64_t>( now_ns ) - static_cast<uint64_t>( rate_window_start_ns_ ) ) >=
             static_cast<uint64_t>( kOneSecondNs ) )
    {
        rate_window_init_ = true;
        rate_window_start_ns_ = now_ns;
        rate_window_count_ = 1u;
        return true;
    }
    if ( rate_window_count_ >= max_packets_per_sec_ )
    {
        return false;
    }
    ++rate_window_count_;
    return true;
}

bool CompanionS2sReceiver::was_stream_seen( const uint32_t stream_id ) const noexcept
{
    for ( std::size_t i = 0u; i < seen_stream_count_; ++i )
    {
        if ( seen_streams_[i] == stream_id )
        {
            return true;
        }
    }
    return false;
}

void CompanionS2sReceiver::remember_stream( const uint32_t stream_id ) noexcept
{
    seen_streams_[seen_stream_pos_] = stream_id;
    seen_stream_pos_ = ( seen_stream_pos_ + 1u ) % seen_streams_.size();
    if ( seen_stream_count_ < seen_streams_.size() )
    {
        ++seen_stream_count_;
    }
}

void CompanionS2sReceiver::handle_stream_start( const CompanionS2sPacketView& pkt,
                                                CompanionS2sJitterBuffer& jitter,
                                                const int64_t now_ns ) noexcept
{
    if ( replay_.initialized() && pkt.header.stream_id == replay_.stream_id() )
    {
        if ( !replay_.check_and_accept( pkt.header.stream_id, pkt.header.seq_num ) )
        {
            ++stats_.rx_replay_dropped;
            return;
        }
        ++stats_.rx_control;
        return;
    }
    if ( was_stream_seen( pkt.header.stream_id ) )
    {
        ++stats_.rx_replay_dropped;
        return;
    }
    remember_stream( pkt.header.stream_id );
    replay_.reset_stream( pkt.header.stream_id );
    (void)replay_.check_and_accept( pkt.header.stream_id, pkt.header.seq_num );
    jitter.begin_stream( pkt.header.stream_id, now_ns );
    ++stats_.rx_control;
}

void CompanionS2sReceiver::handle_valid_packet( const CompanionS2sPacketView& pkt,
                                                CompanionS2sJitterBuffer& jitter,
                                                const int64_t now_ns ) noexcept
{
    const auto msg = static_cast<CompanionS2sMsgType>( pkt.header.msg_type );
    if ( msg == CompanionS2sMsgType::StreamStart )
    {
        handle_stream_start( pkt, jitter, now_ns );
        return;
    }

    if ( !replay_.check_and_accept( pkt.header.stream_id, pkt.header.seq_num ) )
    {
        ++stats_.rx_replay_dropped;
        return;
    }

    switch ( msg )
    {
        case CompanionS2sMsgType::AudioPcm16:
        {
            const Status push_st = jitter.push_pcm16_bytes(
                pkt.header.stream_id, pkt.header.seq_num, pkt.pcm_bytes, pkt.sample_count, pkt.header.flags, now_ns );
            if ( push_st.ok() )
            {
                ++stats_.rx_valid_audio;
            }
            if ( !push_st.ok() )
            {
                ++stats_.rx_invalid;
            }
            break;
        }
        case CompanionS2sMsgType::StreamEnd:
            jitter.mark_stream_end( pkt.header.stream_id, now_ns );
            ++stats_.rx_control;
            break;
        case CompanionS2sMsgType::Heartbeat:
            jitter.touch_activity( pkt.header.stream_id, now_ns );
            ++stats_.rx_control;
            break;
        case CompanionS2sMsgType::StreamStart:
            break;
    }
}

Status CompanionS2sReceiver::poll_receive( CompanionS2sJitterBuffer& jitter,
                                           const int64_t now_ns,
                                           const std::size_t max_packets ) noexcept
{
    if ( !sock_fd_.valid() )
    {
        return make_status( Errc::Absent, "companion_rx: socket not open" );
    }

    int eintr_retries = 0;
    std::size_t processed = 0u;
    while ( processed < max_packets )
    {
        const ssize_t n = ::recvfrom(
            sock_fd_.get(), rx_buf_.data(), rx_buf_.size(), MSG_DONTWAIT | MSG_TRUNC, nullptr, nullptr );
        if ( n < 0 )
        {
            const int err = errno;
            if ( err == EAGAIN || err == EWOULDBLOCK )
            {
                return {};
            }
            if ( err == EINTR && eintr_retries < kCompanionMaxEintrRetries )
            {
                ++eintr_retries;
                continue;
            }
            return errno_status( Errc::Failed, "companion_rx: recvfrom failed", err );
        }

        ++processed;
        ++stats_.rx_packets;
        if ( !allow_rate( now_ns ) )
        {
            ++stats_.rx_rate_limited;
            continue;
        }
        if ( static_cast<std::size_t>( n ) > rx_buf_.size() )
        {
            ++stats_.rx_truncated;
            continue;
        }

        CompanionS2sPacketView pkt {};
        const Status dec = companion_s2s_decode_packet(
            rx_buf_.data(), static_cast<std::size_t>( n ), auth_key_, require_auth_, pkt );
        if ( !dec.ok() )
        {
            ++stats_.rx_invalid;
            continue;
        }
        handle_valid_packet( pkt, jitter, now_ns );
    }
    return {};
}

}  // namespace light_ai::audio
