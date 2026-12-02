// Track vocabulary: the data contract between the Tracker and its consumers
// (box mapper, console reporter, overlay). No behavior, no SDK dependencies
// (moved out of tracker.hpp; the Tracker class itself stays there).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/pod_list.hpp"

// Track lifecycle states (TrackState.state; consumers filter by it).
enum TrackLife
{
    TRACK_FREE = 0,  // slot unused (internal)
    TRACK_TENT = 1,  // tentative: seen < kConfirmHits times
    TRACK_CONF = 2,  // confirmed
    TRACK_DEAD = 3   // dead: not predicted / associated / aged, but its trail
                     // keeps rendering until the points age out (kTrailMaxAgeMs),
                     // then the slot returns to FREE. Without the ghost state a
                     // track that leaves the frame kills its trail instantly --
                     // all its points vanish in one frame instead of fading out.
};

// One trajectory point (POD, safe to expose).
struct TrajPoint
{
    int64_t ts_us = 0;
    float x = 0.0f, y = 0.0f;
};

// Snapshot of one track, filled by Tracker::update() into TrajList.
struct TrackState
{
    int id = 0;                 // stable track id, monotonically growing
    TrackLife state = TRACK_FREE;  // TRACK_TENT / TRACK_CONF
    float cx = 0.0f, cy = 0.0f; // filtered center (predicted position when unmatched)
    float vx = 0.0f, vy = 0.0f; // filtered velocity, px/s
    float bw = 0.0f, bh = 0.0f; // last matched box size (EMA)
    int n_pts = 0;              // trajectory points collected so far
                                // state may also be TRACK_DEAD: no box, only
                                // the trail keeps drawing (fading, path history)
    int global_id = 0;          // cross-camera Re-ID id (Stage 6); 0 = use local id
    uint32_t gen = 0;           // monotonic track slot generation for async Re-ID safety
    float hp = 0.0f;            // height prior snapshot for Re-ID clipping filter

    int display_id() const noexcept { return global_id > 0 ? global_id : id; }
};

using TrajList = PodList<TrackState, 16>;

// Shared 8-color RGB palette for per-track accent bars and trails.
constexpr std::array<uint8_t, 3> track_accent_rgb( int id ) noexcept
{
    constexpr std::array<std::array<uint8_t, 3>, 8> pal { {
        { 255, 255, 0 },
        { 0, 255, 255 },
        { 255, 0, 255 },
        { 255, 128, 0 },
        { 0, 255, 0 },
        { 200, 0, 0 },
        { 128, 128, 255 },
        { 255, 64, 64 },
    } };
    return pal[static_cast<std::size_t>( id & 7 )];
}
