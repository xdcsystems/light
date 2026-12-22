// SPDX-License-Identifier: MIT
// include/vision/vision_microbench.hpp
// PR-W4-11 (PR-VISION-MICROBENCH):
//   Deterministic closed-loop vision microbenchmark suite (MT-1..MT-5 + MT-2c):
//   - Canonical FOA Gain(n) = (n+1)*T_full / (T_full + n*(T_crop + T_RGA))
//   - Wilson 95% CI upper/lower bounds for binary gates
//   - MT-1: 50 Hz flicker notch + post-settle dark-frame suppression (RetinaY8 + RetinaTemporalDiff)
//   - MT-2: 2-scene separability + mandatory retina_y8-only vs retina_y8+ventral ablation
//   - MT-2c: n=10^4 concurrent PR-W4-07 voice + PR-W4-09 vision cross-modal SDR interference
//   - MT-3: FOA saccade latency (IoU >= 0.50 in <= 150 ms p95, >= 95% on 50 trials)
//   - MT-4: FOA hold & anti-oscillation (RMS <= 8 px on 640x480, 0 bursts > 80 Hz, kQuietWatch <= 1 s)
//   - MT-5: 30-min cross-modal SoC budget gate evaluator

#pragma once

#include <cstdint>

#include "core/status.hpp"
#include "vision/vision_foa_loop.hpp"

namespace light_ai::vision
{

inline constexpr double kMicrobenchFoaDefaultFullMs = 23.6;
inline constexpr double kMicrobenchFoaDefaultCropMs = 5.9;
inline constexpr double kMicrobenchFoaDefaultRgaMs = 1.5;
inline constexpr double kMicrobenchWilsonZ95 = 1.959963984540054;

inline constexpr double kMicrobenchMt1MaxDarkNa = 0.10;
inline constexpr double kMicrobenchMt1MaxFlickerRmsNa = 0.10;
inline constexpr double kMicrobenchMt1MaxBgHz = 2.0;
inline constexpr double kMicrobenchMt1MaxIonDrift = 1e-9;

inline constexpr double kMicrobenchMt2MinIntraCos = 0.90;
inline constexpr double kMicrobenchMt2MaxInterCos = 0.50;
inline constexpr double kMicrobenchMt2MinGap = 0.40;
inline constexpr double kMicrobenchMt2MinSparsity = 0.02;
inline constexpr double kMicrobenchMt2MaxSparsity = 0.15;

inline constexpr uint32_t kMicrobenchMt2cMinTrials = 10000u;
inline constexpr double kMicrobenchMt2cMaxFaRate = 0.01;
inline constexpr double kMicrobenchMt2cNoGoFaRate = 0.03;
inline constexpr double kMicrobenchMt2cMaxDeltaJaccard = 0.05;
inline constexpr double kMicrobenchMt2cNoGoDeltaJaccard = 0.10;

inline constexpr uint32_t kMicrobenchMt3MinTrials = 50u;
inline constexpr double kMicrobenchMt3MinIou = 0.50;
inline constexpr double kMicrobenchMt3MaxP95Ms = 150.0;
inline constexpr double kMicrobenchMt3MinSuccessRate = 0.95;
inline constexpr double kMicrobenchMt3MaxDropRate = 0.01;

inline constexpr double kMicrobenchMt4MaxRmsPx = 8.0;
inline constexpr double kMicrobenchMt4MaxBurstHz = 80.0;
inline constexpr double kMicrobenchMt4MaxOscHz = 2.0;
inline constexpr double kMicrobenchMt4MaxQuietReturnSec = 1.0;
inline constexpr uint64_t kMicrobenchMt4StepUs = 5000u;           // 200 Hz (100 Hz Nyquist > 80 Hz burst gate)
inline constexpr uint64_t kMicrobenchMt4BurstMinIntervalUs = 12500u;  // > 80 Hz (< 12.5 ms between onsets)

inline constexpr double kMicrobenchMt5MaxBiocoreP99Ms = 2.0;
inline constexpr double kMicrobenchMt5MaxIonDrift = 1e-9;
inline constexpr uint64_t kMicrobenchMt5MaxWHotBytes = 786432u;
inline constexpr double kMicrobenchMt5MinMemAvailMib = 1000.0;
inline constexpr double kMicrobenchMt5MaxBargeInMs = 200.0;
inline constexpr double kMicrobenchMt5MaxRssGrowthPct = 1.0;
inline constexpr double kMicrobenchMt5MaxSocTempC = 80.0;

enum Mt5FailBit : uint32_t
{
    kMt5FailBiocoreP99 = 1u << 0u,
    kMt5FailMajorPf = 1u << 1u,
    kMt5FailIonDrift = 1u << 2u,
    kMt5FailWHot = 1u << 3u,
    kMt5FailMemAvail = 1u << 4u,
    kMt5FailVoiceBargeIn = 1u << 5u,
    kMt5FailRknpuDma = 1u << 6u,
    kMt5FailRssGrowth = 1u << 7u,
    kMt5FailSocTemp = 1u << 8u,
};

struct WilsonInterval
{
    double point = 0.0;
    double lower = 0.0;
    double upper = 0.0;
};

// Host-level RetinaTemporalDiff metrics (BioCore bg_rate_hz / ion_drift_max are evaluated on-board via MT-5).
struct Mt1FlickerDarkReport
{
    double dark_frame_max_na = 0.0;
    double flicker_rms_na = 0.0;
    uint32_t dark_settled_frames = 0u;
    uint32_t flicker_settled_frames = 0u;
    uint32_t bg_slice_nonzero = 0u;
    uint32_t non_finite_count = 0u;
    bool pass = false;
};

struct Mt2ArmMetrics
{
    double intra_cos = 0.0;
    double inter_cos = 0.0;
    double gap = 0.0;
    double min_sparsity = 0.0;
    double max_sparsity = 0.0;
    uint32_t bg_slice_nonzero = 0u;
    uint32_t non_finite_count = 0u;
    bool pass = false;
};

struct Mt2SeparabilityReport
{
    Mt2ArmMetrics retina_only {};
    Mt2ArmMetrics retina_plus_ventral {};
    bool ablation_improved_or_preserved = false;
    bool pass = false;
};

struct Mt2cInterferenceReport
{
    uint32_t trials = 0u;
    uint32_t fa_count = 0u;
    WilsonInterval fa_ci {};
    double mean_delta_jaccard = 0.0;
    double max_delta_jaccard = 0.0;
    uint32_t min_voice_active_bits = 0u;
    uint32_t min_vision_active_bits = 0u;
    uint32_t unmasked_overlap_trials = 0u;
    uint32_t bg_slice_nonzero = 0u;
    bool no_go = false;
    bool pass = false;
};

struct Mt3SaccadeReport
{
    uint32_t trials = 0u;
    uint32_t successes = 0u;
    double success_rate = 0.0;
    WilsonInterval success_ci {};
    double latency_p95_ms = 0.0;
    double min_success_iou = 0.0;
    uint32_t total_steps = 0u;
    uint32_t dropped_steps = 0u;
    double drop_rate = 0.0;
    uint64_t corollary_discharges = 0u;
    bool pass = false;
};

struct Mt4HoldReport
{
    double rms_jitter_px = 0.0;
    uint32_t burst_over_80hz = 0u;
    uint32_t osc_over_2hz = 0u;
    double quiet_watch_return_sec = 0.0;
    bool pass = false;
};

struct Mt5SocSnapshot
{
    double biocore_p99_ms = 0.0;
    uint64_t major_page_faults = 0u;
    double ion_drift_max = 0.0;
    uint64_t w_hot_bytes = 0u;
    double mem_available_mib = 0.0;
    double voice_barge_in_ms = 0.0;
    uint64_t rknpu_dma_errors = 0u;
    double rss_growth_pct = 0.0;
    double soc_temp_c = 0.0;
};

struct Mt5SocBudgetReport
{
    bool pass = false;
    uint32_t failed_mask = 0u;
};

double foa_compute_gain( uint32_t n_crops, double t_full_ms, double t_crop_ms, double t_rga_ms ) noexcept;
Status wilson_ci_95( uint32_t k, uint32_t n, WilsonInterval& out ) noexcept;
double foa_rect_iou( const FoaPose& a, const FoaPose& b ) noexcept;

Status run_mt1_flicker_and_dark( uint32_t frames, Mt1FlickerDarkReport& out ) noexcept;
Status run_mt2_two_scene_ablation( uint32_t samples_per_scene, Mt2SeparabilityReport& out ) noexcept;
Status run_mt2c_cross_modal_interference( uint32_t trials, Mt2cInterferenceReport& out ) noexcept;
Status run_mt3_foa_saccade_latency( uint32_t trials, Mt3SaccadeReport& out ) noexcept;
[[nodiscard]] bool is_mt4_burst_over_80hz( uint64_t prev_saccade_us, uint64_t curr_saccade_us ) noexcept;

Status run_mt4_foa_hold_anti_oscillation( uint32_t hold_steps, Mt4HoldReport& out ) noexcept;
Status evaluate_mt5_soc_budget( const Mt5SocSnapshot& snap, Mt5SocBudgetReport& out ) noexcept;

}  // namespace light_ai::vision
