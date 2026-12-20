// SPDX-License-Identifier: MIT
// include/audio/vad_trigger.hpp
// Zero-heap integer software VAD (DC-removed energy + ZCR + bounded adaptive noise floor + onset/hangover).

#pragma once

#include <cstddef>
#include <cstdint>

#include "core/audio_ring.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kVadMaxNoiseFloorCeiling = 16777216u;

struct VadConfig
{
    uint32_t energy_threshold = 250000u;
    uint32_t max_noise_floor = 4000000u;
    uint32_t adaptive_margin_ratio = 4u;
    uint32_t min_zcr_permille = 15u;
    uint32_t max_zcr_permille = 550u;
    uint16_t onset_frames = 3u;
    uint16_t hangover_frames = 30u;
    uint16_t noise_adapt_shift = 5u;
    uint32_t frame_duration_ns = kAudioFrameDurationNs;
};

struct VadDecision
{
    bool speech_active = false;
    bool wake_edge = false;
    bool clipped = false;
    uint32_t energy_mean_sq = 0;
    uint32_t zcr_permille = 0;
    uint32_t noise_floor = 0;
    uint64_t silence_ns = 0;
};

Status validate_vad_config( const VadConfig& cfg ) noexcept;

class VadTrigger
{
public:
    VadTrigger() noexcept = default;
    ~VadTrigger() = default;

    // Validates cfg fail-closed; leaves configuration and state untouched on error.
    Status configure( const VadConfig& cfg ) noexcept;

    void reset() noexcept;

    // Evaluates one mono S16_LE PCM frame (1..kAudioFrameSamples).
    // Fail-closed: leaves out and internal state untouched on invalid arguments.
    Status process_frame( const int16_t* samples, std::size_t count, VadDecision& out ) noexcept;

    bool speech_active() const noexcept { return speech_active_; }
    uint64_t silence_ns() const noexcept { return silence_ns_; }
    uint32_t noise_floor() const noexcept { return noise_floor_; }
    const VadConfig& config() const noexcept { return cfg_; }

private:
    void update_noise_floor( uint32_t mean_sq ) noexcept;
    bool on_speech_candidate() noexcept;
    void on_silence( uint32_t mean_sq, bool clipped ) noexcept;

private:
    VadConfig cfg_ {};
    uint32_t noise_floor_ = 0;
    uint16_t onset_count_ = 0;
    uint16_t hangover_left_ = 0;
    uint64_t silence_ns_ = 0;
    bool noise_seeded_ = false;
    bool speech_active_ = false;
};

}  // namespace light_ai::audio
