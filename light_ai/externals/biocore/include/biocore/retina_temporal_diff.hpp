// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/retina_temporal_diff.hpp
// Optional retina Y8 temporal-difference pre-filter (outside .bion v15 ABI).
// Uses an exact 3-frame moving average notch to cancel 50 Hz EU mains flicker at 30 FPS
// (phase steps 0, 120, 240 deg -> 1 + e^{i*2pi/3} + e^{i*4pi/3} = 0), followed by a
// slow background EMA subtraction and deadband to suppress dark-frame noise (<= 0.1 nA).
// Zero heap allocation after init; BG motor slice [208, 256) is unconditionally 0.0f.
#pragma once

#include <array>
#include <cstdint>

#include "biocore/retina_y8.hpp"
#include "core/status.hpp"

namespace biocore
{
    constexpr uint32_t kRetinaTemporalMaxNeurons = 512u;
    constexpr uint32_t kRetinaNotchWindowFrames = 3u;
    constexpr float kRetinaMaxCurrentNa = 3.984375f;  // 4080 * 2^-10 nA

    struct RetinaTemporalDiffConfig
    {
        float bg_alpha = 0.05f;
        float noise_floor_na = 0.05f;
        float diff_gain = 1.0f;
    };

    class RetinaTemporalDiff
    {
    public:
        RetinaTemporalDiff() noexcept = default;

        // Validates active_neurons and config parameters; zero state mutation on error.
        Status init( uint32_t active_neurons, const RetinaTemporalDiffConfig& cfg ) noexcept;

        // Resets temporal history while keeping initialized configuration.
        void reset_history() noexcept;

        // Computes flicker-suppressed temporal contrast currents into out_na[0..active_neurons-1].
        // Fail-closed: on any error returns Errc::Invalid with zero mutation to out_na or internal state.
        Status process_frame( const uint8_t* y8,
                              const RetinaGeometry& geo,
                              uint32_t active_neurons,
                              float* out_na ) noexcept;

        bool initialized() const noexcept { return initialized_; }
        uint32_t active_neurons() const noexcept { return active_neurons_; }
        uint64_t frames_processed() const noexcept { return frame_count_; }
        bool settled() const noexcept { return frame_count_ >= kRetinaNotchWindowFrames; }

    private:
        std::array<std::array<float, kRetinaTemporalMaxNeurons>, kRetinaNotchWindowFrames> ring_ {};
        std::array<float, kRetinaTemporalMaxNeurons> bg_ {};
        RetinaTemporalDiffConfig cfg_ {};
        uint32_t active_neurons_ = 0u;
        uint32_t ring_idx_ = 0u;
        uint64_t frame_count_ = 0u;
        bool initialized_ = false;
    };
}  // namespace biocore
