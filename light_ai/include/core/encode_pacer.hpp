// EncodePacer: which publishes become an encoded H.264 frame.
//   single view: paced to 1/fps in CFR mode (fps > 0), or every live frame in VFR (fps <= 0)
//     while backpressure is level 0;
//   multi-view: frames of different sources finish at their own native rates;
//     a frame before the next phase-locked grid tick only updates its tile in
//     the composite canvas. The grid step is 1/fps in CFR, or in follow-source
//     mode (fps <= 0) the period of the fastest active source, each taken as the
//     lower quartile (p25) of its last kCadenceWindow intervals, so Wi-Fi
//     stalls and late frames do not stretch it while enough of those intervals
//     are not longer than the real period: more than a quarter of them from 4
//     on, two of 3 (clamped to [33.3 ms, 200 ms], so at most ~30 fps; at least
//     40 ms while the packet queue holds kHeavyDepth packets or head age
//     reaches kHeavyAgeUs);
//   transport backpressure (Stage 10): tracks PacketQueue depth and oldest
//     packet age (aligned with PacketQueue::kDefaultMaxAgeUs = 300 ms) plus
//     overflow flushes across levels 0..3 with hysteresis (fast step-down on
//     congestion, 8 s clean-channel hold-down before stepping back up, and
//     admission pause before the 300 ms qflush threshold until drained);
//   idle (NO SIGNAL) frames: encoded unless the queue is busy, and they
//     share the budget: a live frame right after an idle one is paced
//     against the idle stamp.
// A frame without a timestamp (ts_us < 0) is always encoded unless paused
// by critical queue backpressure.
//
// Session epochs: a new viewer session starts the budget and backpressure
// state from scratch, so the first frame it admits is always encoded.
//
// Thread:
// pipeline thread only.

#pragma once

#include <array>
#include <cstdint>

class EncodePacer
{
public:
    enum
    {
        kBusyDepth = 4,       // queued packets at which the mux side counts as lagging
        kHeavyDepth = 6,      // deeper backlog (~200 ms @ 30 fps): throttle VFR and resume threshold
        kPauseDepth = 8,      // critical backlog (~267 ms @ 30 fps): pause before 300 ms qflush
        kLowDepth = 2,        // clean-channel depth threshold for backpressure recovery
        kLowAgeUs = 85000,    // 85 ms: clean-channel age threshold for recovery (tolerates Wi-Fi jitter)
        kBusyAgeUs = 100000,  // 100 ms: mild congestion (level 1, 1/3 of 300 ms flush limit)
        kHeavyAgeUs = 180000, // 180 ms: heavy congestion (level 2) and pause-resume ceiling
        kPauseAgeUs = 240000, // 240 ms: critical congestion (level 3 + pause before 300 ms qflush)
        kMaxSources = 4,      // matches StreamLayout::kMaxTiles
        kCadenceWindow = 21   // accepted intervals per source (~0.7-1.0 s at 30 fps)
    };

public:
    EncodePacer( int nsrc, int fps ) noexcept : nsrc_( nsrc ), fps_( fps ) {}

    // Record a source publish time so multi-view VFR paces to the fastest active source.
    void observe_source( int src_idx, int64_t ts_us ) noexcept;

    // Record a PacketQueue overflow flush to escalate backpressure immediately.
    void observe_flush( int64_t ts_us, uint32_t epoch ) noexcept;

    // Estimated step (us) of the fastest active source in multi-view VFR.
    int64_t fastest_period_us( int64_t now_us ) const noexcept;

    int backpressure_level() const noexcept { return bp_level_; }
    bool backpressure_paused() const noexcept { return bp_paused_; }

    // The pacing step (us) of the last admitted paced live frame of this session: the VFR / CFR step with
    // the backlog floors. 0: none yet, or the last admitted live frame was unpaced.
    int64_t last_step_us() const noexcept { return last_step_us_; }

    // Multi-view: the grid tick at which admit() next accepts a live frame at this backlog (the deferred
    // canvas flush is due then; it may lie in the past). -1: single view, no grid stamp yet, or paused.
    // now_us: a tick already past is judged by the sources still active now, as admit( now_us ) would.
    int64_t next_tick_us( int64_t now_us, int queue_depth, int64_t head_age_us ) const noexcept;

    // Live frame: true = encode it (the stamp is taken), false = canvas only.
    bool admit( int64_t ts_us, int queue_depth, uint32_t epoch, int64_t head_age_us = 0 ) noexcept;

    // Idle frame: false = skip this tick (queue busy); true = encode it (stamped).
    bool admit_idle( int64_t ts_us, int queue_depth, uint32_t epoch, int64_t head_age_us = 0 ) noexcept;

private:
    struct SourceCadence
    {
        int64_t last_us = -1;
        std::array<int64_t, kCadenceWindow> dts {};
        int count = 0;
        int cursor = 0;
    };

    void enter( uint32_t epoch ) noexcept;
    void advance_grid( int64_t ts_us, int64_t step_us ) noexcept;
    void update_backpressure( int64_t ts_us, int queue_depth, int64_t head_age_us ) noexcept;
    int64_t base_step_us( int64_t now_us ) const noexcept;
    int64_t effective_step_us( int64_t base_step_us, int queue_depth, int64_t head_age_us ) const noexcept;

private:
    int nsrc_;
    int fps_;
    int64_t last_ts_us_ = -1;  // phase-locked grid stamp of this session; -1 = none yet
    int64_t last_step_us_ = 0;  // see last_step_us()
    uint32_t epoch_ = 0;
    int bp_level_ = 0;              // 0 = normal, 1 = mild, 2 = heavy, 3 = critical
    bool bp_paused_ = false;        // true when backlog >= pause threshold until drained <= heavy
    int64_t bp_high_since_us_ = -1; // continuous congestion start for step-down hold
    int64_t bp_low_since_us_ = -1;  // continuous clean-channel start for recovery hold-down
    int64_t bp_last_down_us_ = -1;  // last congestion step-down timestamp
    std::array<SourceCadence, kMaxSources> cadence_ {};
};
