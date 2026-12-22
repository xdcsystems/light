// SPDX-License-Identifier: MIT
// include/audio/companion_s2s_jitter.hpp
// Fixed-capacity, zero-heap jitter buffer for Companion S2S 24 kHz mono PCM frames (PR-W6-01).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "audio/companion_s2s_wire.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

constexpr std::size_t kCompanionJitterSlots = 16u;  // 320 ms max at 20 ms frames
constexpr uint32_t kCompanionJitterMinDepth = 1u;
constexpr uint32_t kCompanionJitterMaxDepth = 8u;
constexpr uint32_t kCompanionJitterDefaultDepth = 3u;  // 60 ms target playout depth
constexpr int64_t kCompanionIdleTimeoutNs = 200000000LL;  // 200 ms

struct CompanionJitterSlot
{
    std::array<int16_t, kCompanionS2sMaxSamples> pcm {};
    uint32_t seq_num = 0u;
    uint16_t sample_count = 0u;
    uint16_t flags = 0u;
    bool occupied = false;
};

struct CompanionJitterStats
{
    uint64_t pushed = 0uLL;
    uint64_t popped = 0uLL;
    uint64_t late_dropped = 0uLL;
    uint64_t duplicate_dropped = 0uLL;
    uint64_t overrun_dropped = 0uLL;
    uint64_t underruns = 0uLL;
};

enum class CompanionPopResult : uint8_t
{
    AudioFrame = 0u,
    Buffering = 1u,
    UnderrunFade = 2u,
    EndOfStream = 3u,
    IdleTimeout = 4u,
};

// Zero-heap jitter buffer supporting in-window reordering, drop-oldest overrun,
// underrun linear fade-out to silence, and idle stream timeout.
class CompanionS2sJitterBuffer : private NonMovable<CompanionS2sJitterBuffer>
{
public:
    CompanionS2sJitterBuffer() noexcept = default;
    ~CompanionS2sJitterBuffer() = default;

    Status configure( uint32_t target_depth_frames,
                      int64_t idle_timeout_ns = kCompanionIdleTimeoutNs ) noexcept;
    void reset() noexcept;
    void begin_stream( uint32_t stream_id, int64_t now_ns ) noexcept;
    void mark_stream_end( uint32_t stream_id, int64_t now_ns ) noexcept;
    void touch_activity( uint32_t stream_id, int64_t now_ns ) noexcept;

    Status push_pcm16_bytes( uint32_t stream_id,
                             uint32_t seq_num,
                             const uint8_t* pcm_bytes,
                             std::size_t sample_count,
                             uint16_t flags,
                             int64_t now_ns ) noexcept;

    Status push_pcm16( uint32_t stream_id,
                       uint32_t seq_num,
                       const int16_t* pcm_s16,
                       std::size_t sample_count,
                       uint16_t flags,
                       int64_t now_ns ) noexcept;

    CompanionPopResult pop_24k_float( float* out_pcm,
                                      std::size_t out_cap,
                                      std::size_t& out_count,
                                      int64_t now_ns ) noexcept;

    std::size_t queued_frames() const noexcept { return queued_frames_; }
    bool active() const noexcept { return active_; }
    bool playing() const noexcept { return playing_; }
    uint32_t active_stream_id() const noexcept { return stream_id_; }
    CompanionJitterStats stats() const noexcept { return stats_; }

private:
    void clear_slots() noexcept;
    void advance_to_oldest_occupied() noexcept;
    std::size_t emit_underrun_fade( float* out_pcm, std::size_t out_cap ) noexcept;
    int find_slot_index( uint32_t seq_num ) const noexcept;
    int find_free_slot_index() const noexcept;
    int find_oldest_slot_index() const noexcept;

private:
    std::array<CompanionJitterSlot, kCompanionJitterSlots> slots_ {};
    uint32_t target_depth_ = kCompanionJitterDefaultDepth;
    int64_t idle_timeout_ns_ = kCompanionIdleTimeoutNs;
    bool active_ = false;
    bool playing_ = false;
    bool eos_seen_ = false;
    bool seq_initialized_ = false;
    uint32_t stream_id_ = 0u;
    uint32_t next_play_seq_ = 0u;
    std::size_t queued_frames_ = 0u;
    int64_t last_rx_ns_ = 0LL;
    float last_sample_ = 0.0f;
    CompanionJitterStats stats_ {};
};

}  // namespace light_ai::audio
