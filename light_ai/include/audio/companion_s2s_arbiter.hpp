// SPDX-License-Identifier: MIT
// include/audio/companion_s2s_arbiter.hpp
// Voice Producer A/B priority arbiter (strictly favoring Aurora internal voice over Companion S2S),
// thermal/sleep suppression, self-voice masking, and non-blocking UDP S2S receiver (PR-W6-01).

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "audio/alsa_playback.hpp"
#include "audio/companion_s2s_jitter.hpp"
#include "audio/companion_s2s_wire.hpp"
#include "core/audio_ring.hpp"
#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::audio
{

constexpr int64_t kSelfVoiceTailNs = 80000000LL;  // 80 ms residual acoustic/DAC tail
constexpr uint16_t kCompanionDefaultPort = 18424u;
constexpr uint32_t kCompanionMaxPacketsPerSec = 100u;
constexpr int kCompanionRecvBufBytes = 65536;
constexpr int kCompanionMaxEintrRetries = 4;
constexpr std::size_t kCompanionSeenStreamHistory = 16u;

enum class ArbiterState : uint8_t
{
    Idle = 0u,
    PlayingA = 1u,
    PlayingB = 2u,
    BargeInCooldown = 3u,
    Suppressed = 4u,
};

struct VoiceSuppressionPolicy
{
    uint8_t thermal_level = 0u;
    uint8_t pause_voice = 0u;
    ipc::BioPhase bio_phase = ipc::BioPhase::Awake;
};

bool is_companion_suppressed( const VoiceSuppressionPolicy& policy ) noexcept;

struct VoiceArbiterStats
{
    uint64_t a_chunks_written = 0uLL;
    uint64_t b_chunks_written = 0uLL;
    uint64_t b_preempted_by_a = 0uLL;
    uint64_t b_rejected_busy = 0uLL;
    uint64_t b_rejected_suppressed = 0uLL;
    uint64_t barge_in_aborts = 0uLL;
};

// Priority arbiter over a shared AlsaPlaybackSink:
// - Lock ordering: sink_io_mu_ is ALWAYS acquired before mx_ (never inverted).
// - Producer A (Aurora internal Vocos FP16 / CuratorVoice) always preempts Producer B.
// - Producer B (External Companion S2S) plays only when Idle and unsuppressed, yielding
//   within one <= 256-sample chunk when Producer A arrives, barge-in fires, or thermal/sleep engages.
// - detach_sink() drains all in-flight sink calls under sink_io_mu_ before returning (zero UAF).
// - is_self_voice_active() covers BOTH A and B plus kSelfVoiceTailNs for downstream VAD/ASR masking.
class VoiceProducerArbiter : private NonMovable<VoiceProducerArbiter>
{
public:
    VoiceProducerArbiter() noexcept = default;
    ~VoiceProducerArbiter() = default;

    Status attach_sink( AlsaPlaybackSink* sink ) noexcept;
    void detach_sink() noexcept;

    Status write_producer_a( const float* pcm_24k, std::size_t count, int64_t now_ns ) noexcept;
    Status finish_producer_a( int64_t now_ns ) noexcept;

    Status write_producer_b( const float* pcm_24k, std::size_t count, int64_t now_ns ) noexcept;
    Status finish_producer_b( int64_t now_ns ) noexcept;

    Status trigger_barge_in( int64_t now_ns ) noexcept;
    void clear_barge_in() noexcept;

    Status update_suppression( const VoiceSuppressionPolicy& policy, int64_t now_ns ) noexcept;

    bool is_self_voice_active( int64_t now_ns ) const noexcept;
    void tag_capture_frame( AudioFrame& frame, int64_t now_ns ) const noexcept;

    ArbiterState state() const noexcept;
    uint64_t b_epoch() const noexcept { return b_epoch_.load( std::memory_order_acquire ); }
    VoiceArbiterStats stats() const noexcept;

private:
    void set_state_locked( ArbiterState next ) noexcept;
    void restore_idle_if_locked( ArbiterState expected ) noexcept;
    void record_voice_activity( int64_t now_ns ) noexcept;
    Status abort_and_rearm_sink_locked_io( AlsaPlaybackSink* sink, uint64_t expected_gen ) noexcept;
    Status write_one_chunk_a( const float* pcm_24k, std::size_t chunk, int64_t now_ns ) noexcept;
    Status write_one_chunk_b( const float* pcm_24k, std::size_t chunk, uint64_t epoch, int64_t now_ns ) noexcept;

private:
    mutable light_ai::platform::PiMutex sink_io_mu_ {};
    mutable light_ai::platform::PiMutex mx_ {};
    AlsaPlaybackSink* sink_ = nullptr;
    ArbiterState state_ = ArbiterState::Idle;
    bool suppressed_ = false;
    uint64_t barge_in_gen_ = 0uLL;
    std::atomic<uint8_t> atomic_state_ { static_cast<uint8_t>( ArbiterState::Idle ) };
    std::atomic<uint64_t> b_epoch_ { 1uLL };
    std::atomic<int64_t> last_voice_ns_ { 0LL };
    VoiceArbiterStats stats_ {};
};

struct CompanionS2sReceiverConfig
{
    std::string bind_ip = "127.0.0.1";
    uint16_t port = kCompanionDefaultPort;
    CompanionS2sAuthKey auth_key {};
    bool require_auth = false;
    uint32_t max_packets_per_sec = kCompanionMaxPacketsPerSec;
};

struct CompanionS2sReceiverStats
{
    uint64_t rx_packets = 0uLL;
    uint64_t rx_valid_audio = 0uLL;
    uint64_t rx_control = 0uLL;
    uint64_t rx_truncated = 0uLL;
    uint64_t rx_invalid = 0uLL;
    uint64_t rx_replay_dropped = 0uLL;
    uint64_t rx_rate_limited = 0uLL;
};

// Non-blocking IPv4 UDP receiver for Companion S2S datagrams.
// Enforces loopback-by-default; non-loopback bind fails closed unless auth_key is configured.
// Tracks recently seen stream_ids to reject replayed StreamStart frames.
class CompanionS2sReceiver : private NonMovable<CompanionS2sReceiver>
{
public:
    CompanionS2sReceiver() noexcept = default;
    ~CompanionS2sReceiver() { close(); }

    Status open( const CompanionS2sReceiverConfig& cfg ) noexcept;
    void close() noexcept;

    Status poll_receive( CompanionS2sJitterBuffer& jitter,
                         int64_t now_ns,
                         std::size_t max_packets = 16u ) noexcept;

    bool is_open() const noexcept { return sock_fd_.valid(); }
    int fd() const noexcept { return sock_fd_.get(); }
    uint16_t bound_port() const noexcept { return bound_port_; }
    bool auth_required() const noexcept { return require_auth_; }
    CompanionS2sReceiverStats stats() const noexcept { return stats_; }

private:
    bool allow_rate( int64_t now_ns ) noexcept;
    bool was_stream_seen( uint32_t stream_id ) const noexcept;
    void remember_stream( uint32_t stream_id ) noexcept;
    void handle_stream_start( const CompanionS2sPacketView& pkt,
                              CompanionS2sJitterBuffer& jitter,
                              int64_t now_ns ) noexcept;
    void handle_valid_packet( const CompanionS2sPacketView& pkt,
                              CompanionS2sJitterBuffer& jitter,
                              int64_t now_ns ) noexcept;

private:
    light_ai::platform::UniqueFd sock_fd_ {};
    uint16_t bound_port_ = 0u;
    CompanionS2sAuthKey auth_key_ {};
    bool require_auth_ = false;
    uint32_t max_packets_per_sec_ = kCompanionMaxPacketsPerSec;
    bool rate_window_init_ = false;
    int64_t rate_window_start_ns_ = 0LL;
    uint32_t rate_window_count_ = 0u;
    CompanionS2sReplayWindow replay_ {};
    std::array<uint32_t, kCompanionSeenStreamHistory> seen_streams_ {};
    std::size_t seen_stream_count_ = 0u;
    std::size_t seen_stream_pos_ = 0u;
    std::array<uint8_t, kCompanionS2sMaxPacketBytes> rx_buf_ {};
    CompanionS2sReceiverStats stats_ {};
};

}  // namespace light_ai::audio
