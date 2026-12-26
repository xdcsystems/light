// SPDX-License-Identifier: MIT
// include/sys/bio_rate_monitor.hpp
// Zero-alloc biological-time firing-rate monitor (PR-GUARD-01a G5/G6) and
// preallocated 1 Hz synapse weight statistics helper (PR-GUARD-01a G10).
#pragma once

#include <cstddef>
#include <cstdint>

namespace sys
{
    inline constexpr double kBioRateWindowMs = 100.0;
    inline constexpr uint32_t kBioRateAbortWindows = 5u;
    inline constexpr double kBioRateHighHzLimit = 80.0;

    inline constexpr float kBioWeightMinF = 0.01f;
    inline constexpr float kBioWeightMaxF = 4.0f;
    inline constexpr float kBioWeightSatEpsF = 1.0e-3f;

    struct BioRateMonitorConfig
    {
        double window_bio_ms = kBioRateWindowMs;
        uint32_t abort_windows = kBioRateAbortWindows;
        double high_hz_limit = kBioRateHighHzLimit;
        uint32_t recover_windows = kBioRateAbortWindows;
        bool latch_on_trigger = true;
    };

    struct BioRateSample
    {
        double bio_dt_ms = 0.0;
        uint32_t spike_count = 0u;
        uint32_t active_neurons = 0u;
        bool had_stimulus = false;
    };

    struct BioRateOutcome
    {
        bool window_closed = false;
        bool triggered = false;
        uint32_t reason = 0u;
        float rate_hz_win = 0.0f;
        float silence_bio_sec = 0.0f;
        float high_hz_bio_sec = 0.0f;
    };

    class BioRateMonitor
    {
    public:
        explicit BioRateMonitor( const BioRateMonitorConfig& cfg = {} ) noexcept;

        void reset() noexcept;
        BioRateOutcome observe( const BioRateSample& sample ) noexcept;
        BioRateOutcome snapshot() const noexcept;
        bool triggered() const noexcept { return triggered_; }
        uint32_t trigger_reason() const noexcept { return trigger_reason_; }

    private:
        void close_window() noexcept;
        void update_recovery_state( bool is_high ) noexcept;
        void evaluate_triggers() noexcept;

        BioRateMonitorConfig cfg_ {};
        double win_bio_ms_ = 0.0;
        double win_neuron_ms_ = 0.0;
        uint64_t win_spikes_ = 0uLL;
        bool win_had_stimulus_ = false;
        uint32_t consec_silence_windows_ = 0u;
        uint32_t consec_high_windows_ = 0u;
        uint32_t consec_clean_windows_ = 0u;
        double last_rate_hz_ = 0.0;
        bool triggered_ = false;
        uint32_t trigger_reason_ = 0u;
    };

    struct BioWeightStats
    {
        uint64_t w_curr_fnv1a = 0uLL;
        float w_min = 0.0f;
        float w_p50 = 0.0f;
        float w_max = 0.0f;
        float w_sat_frac = 0.0f;
        float dw_mean_rel = 0.0f;
        float dw_max_abs = 0.0f;
        uint32_t nonfinite_mask = 0u;
    };

    // Pure zero-alloc weight statistics evaluator (G10).
    // Requires `scratch` to have at least `count` floats when `count > 0`.
    BioWeightStats compute_bio_weight_stats( const double* current_w,
                                             const float* baseline_w,
                                             std::size_t count,
                                             float* scratch ) noexcept;
}  // namespace sys
