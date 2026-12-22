// SPDX-License-Identifier: MIT
// Unit tests for core/vision_telemetry_tracker.hpp (p99 latency, FPS window, drops, stale non-double-counting).

#include <cstdint>

#include "check.hpp"
#include "core/vision_telemetry_tracker.hpp"
#include "suites.hpp"

void test_vision_telemetry_tracker( TestRun& t )
{
    core::VisionTelemetryTracker tr {};
    CHECK_EQ( t, tr.dropped_frames(), 0u );
    CHECK_EQ( t, tr.stale_frames(), 0u );

    // Single-frame edge case (no division by zero, p99 equals single latency)
    const core::VisionTelemetrySummary first = tr.record_frame( 500000, 512000 );
    CHECK_NEAR( t, first.vision_to_brain_p99_ms, 12.0f, 0.01f );
    CHECK_NEAR( t, first.vision_fps, 0.0f, 1e-6f );
    CHECK_EQ( t, first.stale_frames, 0u );
    tr.reset();

    // 98 frames at 10 ms latency + 2 spikes at 50 ms -> nearest-rank p99 (rank 99 of 100) must be 50 ms
    int64_t cap_us = 1000000;
    core::VisionTelemetrySummary last {};
    for ( int i = 0; i < 98; ++i )
    {
        last = tr.record_frame( cap_us, cap_us + 10000 );
        cap_us += 33333;  // ~30 FPS
    }
    last = tr.record_frame( cap_us, cap_us + 50000 );
    cap_us += 33333;
    last = tr.record_frame( cap_us, cap_us + 50000 );
    CHECK_NEAR( t, last.vision_to_brain_p99_ms, 50.0f, 0.01f );
    // First-window FPS bias fix: 30 FPS should be tightly near 30.0 (not inflated by +3.3%)
    CHECK( t, last.vision_fps > 28.5f && last.vision_fps < 31.5f );
    CHECK_EQ( t, last.stale_frames, 0u );

    // Exact 90000 us boundary is NOT stale; 90001 us IS stale
    cap_us += 33333;
    last = tr.record_frame( cap_us, cap_us + 90000 );
    CHECK_EQ( t, last.stale_frames, 0u );

    cap_us += 33333;
    last = tr.record_frame( cap_us, cap_us + 90001 );
    CHECK_EQ( t, last.stale_frames, 1u );

    // Duplicate capture timestamp increments stale_frames
    last = tr.record_frame( cap_us, cap_us + 10000 );
    CHECK_EQ( t, last.stale_frames, 2u );

    // Simultaneous stale-age (>90 ms) AND duplicate capture timestamp -> counts ONCE (not twice!)
    last = tr.record_frame( cap_us, cap_us + 95000 );
    CHECK_EQ( t, last.stale_frames, 3u );

    // Strictly decreasing capture timestamp does NOT increment tracker stale_frames
    // (delegated to BioRuntimeStage::local_stale_frames_ to prevent double-counting)
    last = tr.record_frame( cap_us - 10000, cap_us + 10000 );
    CHECK_EQ( t, last.stale_frames, 3u );

    // Ring buffer wraparound (>128 frames at 10 ms evicts earlier 50 ms & 95 ms spikes)
    for ( int i = 0; i < 130; ++i )
    {
        cap_us += 33333;
        last = tr.record_frame( cap_us, cap_us + 10000 );
    }
    CHECK_NEAR( t, last.vision_to_brain_p99_ms, 10.0f, 0.01f );

    // Backward monotonic clock jump clears FPS window cleanly
    const core::VisionTelemetrySummary bw = tr.record_frame( cap_us + 33333, cap_us - 500000 );
    CHECK_NEAR( t, bw.vision_fps, 0.0f, 1e-6f );

    // Drops accumulate monotonically
    tr.note_drop();
    tr.note_drop( 3u );
    last = tr.record_frame( cap_us + 66666, cap_us + 76666 );
    CHECK_EQ( t, last.dropped_frames, 4u );

    tr.reset();
    CHECK_EQ( t, tr.dropped_frames(), 0u );
    CHECK_EQ( t, tr.stale_frames(), 0u );
    CHECK_NEAR( t, tr.vision_fps(), 0.0f, 1e-6f );
}
