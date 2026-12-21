// SPDX-License-Identifier: MIT
// include/audio/resampler_24k.hpp
// Zero-allocation deterministic rational resamplers for light-ai-voice:
//   - Upsampler24To48: 24 kHz float -> 48 kHz S16_LE (2x linear polyphase, 1-sample carry)
//   - Downsampler24To16: 24 kHz float -> 16 kHz S16_LE (exact 3:2 ratio for 160-sample AEC reference frames)

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kVoiceRate24kHz = 24000u;
constexpr uint32_t kVoiceRate48kHz = 48000u;
constexpr uint32_t kVoiceRate16kHz = 16000u;

class Upsampler24To48
{
public:
    Upsampler24To48() noexcept = default;

    void reset() noexcept;

    // Converts `in_count` float samples in [-1, 1] at 24 kHz to `2 * in_count` S16_LE samples at 48 kHz.
    // Fail-closed with zero mutation of out_48k, out_written, or internal carry on any invalid/non-finite input.
    Status process_float_to_s16( const float* in_24k,
                                 std::size_t in_count,
                                 int16_t* out_48k,
                                 std::size_t out_cap,
                                 std::size_t& out_written ) noexcept;

private:
    float prev_sample_ = 0.0f;
    bool has_prev_ = false;
};

class Downsampler24To16
{
public:
    Downsampler24To16() noexcept = default;

    void reset() noexcept;

    // Converts 24 kHz float samples in [-1, 1] to 16 kHz S16_LE samples (exact 3:2 ratio, e.g. 240 -> 160).
    // Holds up to 2 residual samples across calls; fail-closed with zero state mutation on invalid/non-finite input.
    Status process_float_to_s16( const float* in_24k,
                                 std::size_t in_count,
                                 int16_t* out_16k,
                                 std::size_t out_cap,
                                 std::size_t& out_written ) noexcept;

    std::size_t buffered_samples() const noexcept { return rem_count_; }

private:
    float prev_sample_ = 0.0f;
    std::array<float, 2u> rem_ {};
    std::size_t rem_count_ = 0u;
};

}  // namespace light_ai::audio
