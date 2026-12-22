// SPDX-License-Identifier: MIT
// include/core/vision_telemetry_tracker.hpp
// Zero-heap, noexcept sliding tracker for Pipeline -> BioRuntimeStage vision telemetry:
// p99 vision-to-brain latency (128-sample ring via std::nth_element), 1 s FPS window,
// monotonic dropped_frames, and age/duplicate stale_frames (non-monotonic regression is
// tracked exclusively by BioRuntimeStage::local_stale_frames_ to prevent double-counting).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace core
{
    inline constexpr std::size_t kVisionLatencyWindow = 128u;
    inline constexpr int64_t kVisionStaleAgeUs = 90000;      // 90 ms stale-frame threshold
    inline constexpr int64_t kVisionFpsWindowUs = 1000000;   // 1 s tumbling FPS window

    struct VisionTelemetrySummary
    {
        uint32_t dropped_frames = 0u;
        uint32_t stale_frames = 0u;
        float vision_to_brain_p99_ms = 0.0f;
        float vision_fps = 0.0f;
    };

    class VisionTelemetryTracker
    {
    public:
        void reset() noexcept
        {
            lat_ring_.fill( 0.0f );
            lat_count_ = 0u;
            lat_head_ = 0u;
            dropped_frames_ = 0u;
            stale_frames_ = 0u;
            last_cap_us_ = 0;
            win_start_us_ = 0;
            win_frames_ = 0u;
            last_fps_ = 0.0f;
        }

        void note_drop( const uint32_t count = 1u ) noexcept { dropped_frames_ += count; }

        VisionTelemetrySummary record_frame( const int64_t cap_us, const int64_t pub_now_us ) noexcept
        {
            bool is_stale = false;
            if ( cap_us > 0 && pub_now_us >= cap_us )
            {
                const int64_t age_us = pub_now_us - cap_us;
                const float age_ms = static_cast<float>( age_us ) / 1000.0f;
                lat_ring_[lat_head_] = age_ms;
                lat_head_ = ( lat_head_ + 1u ) % kVisionLatencyWindow;
                if ( lat_count_ < kVisionLatencyWindow )
                    ++lat_count_;
                if ( age_us > kVisionStaleAgeUs )
                    is_stale = true;
            }

            if ( cap_us > 0 && last_cap_us_ > 0 && cap_us == last_cap_us_ )
            {
                // Duplicate capture timestamp -> stale. Strictly cap_us < last_cap_us_ is left to
                // BioRuntimeStage::local_stale_frames_ so out-of-order frames are counted once.
                is_stale = true;
            }
            if ( is_stale )
                ++stale_frames_;
            if ( cap_us > last_cap_us_ )
                last_cap_us_ = cap_us;

            update_fps( pub_now_us );

            VisionTelemetrySummary out {};
            out.dropped_frames = dropped_frames_;
            out.stale_frames = stale_frames_;
            out.vision_to_brain_p99_ms = compute_p99_ms();
            out.vision_fps = last_fps_;
            return out;
        }

        uint32_t dropped_frames() const noexcept { return dropped_frames_; }
        uint32_t stale_frames() const noexcept { return stale_frames_; }
        float vision_fps() const noexcept { return last_fps_; }

    private:
        void update_fps( const int64_t now_us ) noexcept
        {
            if ( now_us <= 0 )
                return;
            if ( win_start_us_ <= 0 || now_us < win_start_us_ )
            {
                win_start_us_ = now_us;
                win_frames_ = 0u;
                last_fps_ = 0.0f;
                return;
            }
            ++win_frames_;
            const int64_t elapsed_us = now_us - win_start_us_;
            if ( elapsed_us >= kVisionFpsWindowUs )
            {
                const float rate = static_cast<float>( win_frames_ ) * 1000000.0f / static_cast<float>( elapsed_us );
                last_fps_ = std::isfinite( rate ) ? rate : 0.0f;
                win_start_us_ = now_us;
                win_frames_ = 0u;
                return;
            }
            if ( last_fps_ <= 0.0f && win_frames_ >= 1u && elapsed_us > 0 )
            {
                const float rate = static_cast<float>( win_frames_ ) * 1000000.0f / static_cast<float>( elapsed_us );
                last_fps_ = std::isfinite( rate ) ? rate : 0.0f;
            }
        }

        float compute_p99_ms() const noexcept
        {
            if ( lat_count_ == 0u )
                return 0.0f;
            std::array<float, kVisionLatencyWindow> tmp = lat_ring_;
            const std::size_t rank = ( ( lat_count_ * 99u ) + 99u ) / 100u;
            const std::size_t idx = std::min( ( rank > 0u ) ? ( rank - 1u ) : 0u, lat_count_ - 1u );
            std::nth_element( tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>( idx ),
                              tmp.begin() + static_cast<std::ptrdiff_t>( lat_count_ ) );
            const float val = tmp[idx];
            return std::isfinite( val ) ? val : 0.0f;
        }

        std::array<float, kVisionLatencyWindow> lat_ring_ {};
        std::size_t lat_count_ = 0u;
        std::size_t lat_head_ = 0u;
        uint32_t dropped_frames_ = 0u;
        uint32_t stale_frames_ = 0u;
        int64_t last_cap_us_ = 0;
        int64_t win_start_us_ = 0;
        uint32_t win_frames_ = 0u;
        float last_fps_ = 0.0f;
    };

    static_assert( sizeof( VisionTelemetryTracker ) <= 1024u, "VisionTelemetryTracker must stay compact" );
}  // namespace core
