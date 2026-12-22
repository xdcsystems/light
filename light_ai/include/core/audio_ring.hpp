// SPDX-License-Identifier: MIT
// include/core/audio_ring.hpp
// Fixed-capacity, zero-heap audio PCM ring buffer (16 kHz mono S16_LE, 10 ms frames).
// SDK-free: includes only C++17 standard library and core/* headers.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/non_copyable.hpp"
#include "core/pod_ring.hpp"

namespace light_ai::audio
{

constexpr uint32_t kAudioSampleRateHz = 16000u;
constexpr uint32_t kAudioFrameSamples = 160u;
constexpr uint32_t kAudioFrameDurationNs = 10000000u;
constexpr int kAudioRingCapacity = 128;
constexpr std::size_t kAudioRingMaxBytes = 65536u;

constexpr uint8_t kAudioFlagClipped = 1u << 0u;
constexpr uint8_t kAudioFlagRecoveredXrun = 1u << 1u;
constexpr uint8_t kAudioFlagDownmixed = 1u << 2u;
constexpr uint8_t kAudioFlagSelfVoice = 1u << 3u;

struct AudioFrame
{
    int64_t timestamp_ns = 0;
    uint64_t seq = 0;
    uint16_t sample_count = 0;
    uint8_t vad_active = 0;
    uint8_t flags = 0;
    uint32_t energy_mean_sq = 0;
    std::array<int16_t, kAudioFrameSamples> pcm {};
};

static_assert( sizeof( AudioFrame ) == 344u, "AudioFrame layout must stay compact (344 bytes)" );
static_assert( std::is_trivially_copyable_v<AudioFrame>, "AudioFrame must be trivially copyable" );
static_assert( sizeof( PodRing<AudioFrame, kAudioRingCapacity> ) <= kAudioRingMaxBytes,
               "AudioRing backing storage must fit within 64 KiB budget" );

// Fixed-capacity ring of 10 ms mono PCM frames (1.28 s history at 128 slots).
// Externally synchronized (e.g. via PiMutex in AlsaCapture) to avoid hidden locking overhead.
class AudioRing : private NonMovable<AudioRing>
{
public:
    AudioRing() noexcept = default;
    ~AudioRing() = default;

    void clear() noexcept
    {
        ring_.clear();
        pushed_ = 0;
        dropped_ = 0;
    }

    // Overwrite-oldest push for real-time audio capture: returns true when pushed without drop,
    // false when the oldest unread frame had to be evicted.
    bool push_overwrite( const AudioFrame& frame ) noexcept
    {
        bool no_drop = true;
        if ( ring_.full() )
        {
            ring_.pop();
            ++dropped_;
            no_drop = false;
        }
        ring_.push( frame );
        ++pushed_;
        return no_drop;
    }

    // Drop-newest push: returns false and leaves ring unchanged when full.
    bool push_drop_new( const AudioFrame& frame ) noexcept
    {
        if ( ring_.full() )
        {
            ++dropped_;
            return false;
        }
        ring_.push( frame );
        ++pushed_;
        return true;
    }

    // Pops oldest frame into out. Fail-closed: leaves out untouched when empty.
    bool pop( AudioFrame& out ) noexcept
    {
        if ( ring_.empty() )
            return false;
        out = ring_.front();
        ring_.pop();
        return true;
    }

    int size() const noexcept { return ring_.size(); }
    constexpr int capacity() const noexcept { return kAudioRingCapacity; }
    bool empty() const noexcept { return ring_.empty(); }
    bool full() const noexcept { return ring_.full(); }
    uint64_t pushed_count() const noexcept { return pushed_; }
    uint64_t dropped_count() const noexcept { return dropped_; }

private:
    PodRing<AudioFrame, kAudioRingCapacity> ring_ {};
    uint64_t pushed_ = 0;
    uint64_t dropped_ = 0;
};

static_assert( sizeof( AudioRing ) <= kAudioRingMaxBytes, "AudioRing object must fit within 64 KiB budget" );

}  // namespace light_ai::audio
