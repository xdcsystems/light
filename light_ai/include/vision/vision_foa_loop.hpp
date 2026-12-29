// SPDX-License-Identifier: MIT
// include/vision/vision_foa_loop.hpp
// PR-W4-10 (PR-VISION-FOA-LOOP): Virtual (digital) RK3588 RGA3/RGA2 FOA crop controller
// with anti-oscillation damping and post-hoc corollary discharge.
//   - Zero physical actuators: outputs validated RgaResizer::crop_resize() geometry (LbGeom)
//     honoring CoolPi RGA limits (RGA3 >= 68x68, <= 8x/pass, align16; RGA2 dma32=true for < 68 px or Y8).
//   - AC-10-N1: Critical gain gate K_used <= 0.5 * K_c(tau_d_p95) for first-order plant + pure delay.
//   - AC-10-N2: 8-15 Hz Goertzel PSD oscillation detector (PSD <= bg + 6 dB) + exact relay limit-cycle
//     threshold K* = 1 + h and period verifier.
//   - AC-10-N3: Corollary discharge callback invoking RetinaTemporalDiff::reset_history() on every
//     virtual FOA saccade / crop geometry change (documented upper-bound post-hoc CD simplification).
//   - AC-10-N4: Slew-rate / cooldown / min-dwell / hysteresis, automatic full-frame fallback on timeout,
//     occlusion, dark-frame, NPU overload, or oscillation, and p99 cycle latency <= 90 ms gate.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/geometry.hpp"
#include "core/non_copyable.hpp"
#include "core/rga_limits.hpp"
#include "core/status.hpp"

namespace light_ai::vision
{

inline constexpr double kFoaDefaultPlantTauMs = 10.0;
inline constexpr double kFoaGainSafetyFactor = 0.5;
inline constexpr double kFoaMaxCycleLatencyMs = 90.0;
inline constexpr std::size_t kFoaLumaGridAxis = 8u;
inline constexpr double kFoaOscSampleRateHz = 100.0;
inline constexpr double kFoaOscDefaultThresholdDb = 6.0;
inline constexpr double kFoaOscDefaultAmpFloor = 0.05;
inline constexpr uint32_t kFoaOscWindowSamples = 100u;
inline constexpr uint32_t kFoaOscBandMinHz = 8u;
inline constexpr uint32_t kFoaOscBandMaxHz = 15u;
inline constexpr uint32_t kFoaOscBgLowMinHz = 2u;
inline constexpr uint32_t kFoaOscBgLowMaxHz = 7u;
inline constexpr uint32_t kFoaOscBgHighMinHz = 16u;
inline constexpr uint32_t kFoaOscBgHighMaxHz = 40u;
inline constexpr uint32_t kFoaLatencyHistoryCapacity = 128u;
inline constexpr uint64_t kFoaMinOverrideIntervalUs = 100000u;
inline constexpr uint64_t kFoaHardInterSaccadeFloorUs = 130000u;    // >= 130 ms (<= 7.69 Hz < 8 Hz)
inline constexpr uint64_t kFoaStrictOverrideIntervalUs = 500000u;   // max 1 override per 500 ms

enum class FoaRgaCore : uint8_t
{
    Rga3 = 0u,
    Rga2Dma32 = 1u
};

enum class FoaState : uint8_t
{
    Fixate = 0u,
    Saccade = 1u,
    Cooldown = 2u,
    FallbackFull = 3u
};

enum class FoaFallbackReason : uint8_t
{
    None = 0u,
    Timeout = 1u,
    Occlusion = 2u,
    DarkFrame = 3u,
    NpuOverload = 4u,
    Oscillation = 5u
};

// Zero-alloc, exception-free corollary discharge hook (typically invokes RetinaTemporalDiff::reset_history()).
// Upper-bound post-hoc CD simplification: clears temporal diff history whenever FOA crop geometry changes.
using FoaCorollaryDischargeFn = void ( * )( void* ctx ) noexcept;

struct FoaPose
{
    float cx = 0.5f;
    float cy = 0.5f;
    float scale = 1.0f;
};

struct FoaRgaCropPlan
{
    LbGeom crop_roi {};
    int dst_w = 0;
    int dst_h = 0;
    int dst_w_stride = 0;
    int aux_w = 0;
    int aux_h = 0;
    FoaRgaCore core = FoaRgaCore::Rga3;
    bool requires_dma32 = false;
    bool two_pass = false;
    bool full_frame = false;
};

struct FoaRelayLimitCycle
{
    bool sustains_oscillation = false;
    double threshold_k_star = 0.0;
    double period_ms = 0.0;
    double frequency_hz = 0.0;
};

struct FoaOscillationMetrics
{
    double band_power = 0.0;
    double bg_power = 0.0;
    double snr_db = 0.0;
    double rms = 0.0;
    bool oscillation_detected = false;
};

struct FoaConfig
{
    int src_w = 640;
    int src_h = 480;
    int dst_w = 224;
    int dst_h = 224;
    bool dst_is_y8 = false;
    double plant_tau_ms = kFoaDefaultPlantTauMs;
    double initial_tau_d_p95_ms = 40.0;
    double requested_gain = 1.0;
    float min_scale = 0.25f;
    float max_scale = 1.0f;
    float max_slew_per_sec = 2.0f;
    float max_scale_slew_per_sec = 1.5f;
    float hysteresis_enter = 0.06f;
    float hysteresis_exit = 0.02f;
    uint64_t min_dwell_us = 120000u;
    uint64_t cooldown_us = 80000u;
    uint64_t target_timeout_us = 500000u;
    float dark_frame_luma_min = 0.05f;
    float occlusion_conf_min = 0.20f;
    double osc_threshold_db = kFoaOscDefaultThresholdDb;
    double osc_amp_floor = kFoaOscDefaultAmpFloor;
    double max_cycle_latency_ms = kFoaMaxCycleLatencyMs;
    float override_soft_salience = 0.75f;
    float override_hard_salience = 0.92f;
    uint64_t override_min_interval_us = kFoaMinOverrideIntervalUs;
    uint64_t min_inter_saccade_us = 0u;
};

struct FoaStepInput
{
    uint64_t now_us = 0u;
    FoaPose target_pose {};
    bool target_valid = false;
    float target_confidence = 0.0f;
    float frame_luma = 0.5f;
    bool npu_overloaded = false;
    bool has_cycle_latency = false;
    double cycle_latency_ms = 0.0;
    float target_salience = 0.0f;
};

struct FoaStepOutput
{
    FoaState state = FoaState::Fixate;
    FoaFallbackReason fallback_reason = FoaFallbackReason::None;
    FoaPose active_pose {};
    FoaRgaCropPlan crop_plan {};
    double effective_gain = 0.0;
    double tau_d_p95_ms = 0.0;
    double cycle_latency_p99_ms = 0.0;
    bool saccade_triggered = false;
    bool corollary_discharge_fired = false;
    bool latency_budget_ok = true;
    bool override_triggered = false;
};

// Candidate state snapshot used inside FoaController::step() to guarantee transactional commit.
struct FoaStepCandidate
{
    FoaPose pose {};
    FoaState state = FoaState::Fixate;
    FoaFallbackReason fallback = FoaFallbackReason::None;
    uint64_t state_enter_us = 0u;
    uint64_t last_valid_target_us = 0u;
    uint64_t saccade_count = 0u;
    uint64_t fallback_count = 0u;
    uint64_t last_override_us = 0u;
    bool has_override = false;
    bool override_triggered = false;
    bool reset_osc = false;
    uint64_t last_saccade_us = 0u;
    bool has_saccade = false;
};

// AC-10-N1: Critical gain K_c(tau_d, tau_p) where phase lag reaches pi for G(s) = K * e^{-s*tau_d} / (1 + s*tau_p).
// Returns 0.0 on invalid (non-positive, non-finite, or overflowing) inputs.
double foa_critical_gain( double tau_d_ms, double tau_p_ms = kFoaDefaultPlantTauMs ) noexcept;

// AC-10-N1: Gain gate K_used <= 0.5 * K_c(tau_d_p95, tau_p). Returns 0.0 on invalid inputs.
double foa_clamp_gain( double requested_gain, double tau_d_p95_ms, double tau_p_ms = kFoaDefaultPlantTauMs ) noexcept;

// AC-10-N2: Exact analytical unipolar relay limit-cycle threshold K* = 1 + h and period for first-order plant + delay.
// Out is untouched on error.
Status foa_relay_limit_cycle( double gain_k,
                              double hysteresis_h,
                              double tau_d_ms,
                              double tau_p_ms,
                              FoaRelayLimitCycle& out ) noexcept;

// Plans an RK3588 RGA3/RGA2 virtual FOA crop honoring rga_limits (RGA3 >= 68x68, <= 8x/pass, align16,
// RGA2 dma32=true for < 68 px or Y8). Out is untouched on error.
Status foa_plan_rga_crop( const FoaPose& pose,
                          int src_w,
                          int src_h,
                          int dst_w,
                          int dst_h,
                          bool dst_is_y8,
                          FoaRgaCropPlan& out ) noexcept;

// AC-10-N2: Zero-alloc 8-15 Hz Goertzel PSD oscillation detector over a 100-sample (100 Hz) sliding window.
class FoaOscillationDetector
{
public:
    FoaOscillationDetector() noexcept = default;

    void reset() noexcept;
    Status configure( double threshold_db, double amp_floor ) noexcept;
    bool push_sample( float sample ) noexcept;
    Status evaluate( FoaOscillationMetrics& out ) const noexcept;

    bool ready() const noexcept { return sample_count_ >= kFoaOscWindowSamples; }
    uint32_t sample_count() const noexcept { return sample_count_; }

private:
    std::array<float, kFoaOscWindowSamples> ring_ {};
    uint32_t write_idx_ = 0u;
    uint32_t sample_count_ = 0u;
    double threshold_db_ = kFoaOscDefaultThresholdDb;
    double amp_floor_ = kFoaOscDefaultAmpFloor;
};

// Virtual (digital) FOA controller: anti-oscillation damping, slew-rate/dwell/cooldown/hysteresis,
// corollary discharge on crop geometry change, automatic full-frame fallback, and p99 <= 90 ms gate.
class FoaController : private NonCopyable<FoaController>
{
public:
    FoaController() noexcept = default;

    // Validates configuration and full-frame/min-scale RGA plans. Zero state mutation on error.
    // Caller owns cd_ctx; when cd_fn != nullptr, cd_ctx must remain valid for the lifetime of this controller.
    Status init( const FoaConfig& cfg,
                 FoaCorollaryDischargeFn cd_fn = nullptr,
                 void* cd_ctx = nullptr ) noexcept;

    // Resets dynamic controller state while preserving validated config and CD callback.
    void reset() noexcept;

    // Advances the FOA loop by one step. Fail-closed & transactional: zero mutation to out or internal state on error.
    Status step( const FoaStepInput& in, FoaStepOutput& out ) noexcept;

    bool initialized() const noexcept { return initialized_; }
    FoaState state() const noexcept { return state_; }
    uint64_t saccade_count() const noexcept { return saccade_count_; }
    uint64_t corollary_discharge_count() const noexcept { return cd_reset_count_; }
    uint64_t fallback_count() const noexcept { return fallback_count_; }
    const FoaConfig& config() const noexcept { return cfg_; }

private:
    Status validate_step_input( const FoaStepInput& in ) const noexcept;
    double compute_latency_percentile_with( double q, bool has_extra, double extra_ms ) const noexcept;
    FoaFallbackReason check_fallback_triggers( const FoaStepInput& in, bool osc_detected ) const noexcept;
    bool is_hard_override_eligible( const FoaStepInput& in, bool override_ready ) const noexcept;
    bool try_enter_fixate_saccade( uint64_t now_us,
                                   float dist,
                                   bool can_soft,
                                   bool can_hard,
                                   FoaStepCandidate& cand ) const noexcept;
    bool advance_state_to_saccade( const FoaStepInput& in,
                                   float dist,
                                   bool soft_override,
                                   bool hard_override,
                                   FoaStepCandidate& cand ) const noexcept;
    void compute_active_motion( const FoaStepInput& in,
                                double dt_sec,
                                double eff_gain,
                                bool soft_override,
                                bool hard_override,
                                FoaStepCandidate& cand ) const noexcept;
    void evaluate_step_candidate( const FoaStepInput& in,
                                  double dt_sec,
                                  double eff_gain,
                                  bool osc_detected,
                                  FoaStepCandidate& cand ) const noexcept;
    bool advance_osc_detector( const FoaStepInput& in,
                               double dt_sec,
                               FoaOscillationDetector& det,
                               double& accum_sec ) const noexcept;
    void record_latency( double latency_ms ) noexcept;
    void fire_corollary_discharge() noexcept;

private:
    FoaConfig cfg_ {};
    FoaCorollaryDischargeFn cd_fn_ = nullptr;
    void* cd_ctx_ = nullptr;
    FoaOscillationDetector osc_detector_ {};
    double osc_accum_sec_ = 0.0;
    std::array<double, kFoaLatencyHistoryCapacity> latency_ring_ {};
    uint32_t latency_write_idx_ = 0u;
    uint32_t latency_count_ = 0u;
    FoaPose active_pose_ {};
    FoaRgaCropPlan active_crop_ {};
    FoaState state_ = FoaState::Fixate;
    FoaFallbackReason last_fallback_ = FoaFallbackReason::None;
    uint64_t last_step_us_ = 0u;
    uint64_t last_valid_target_us_ = 0u;
    uint64_t state_enter_us_ = 0u;
    uint64_t saccade_count_ = 0u;
    uint64_t cd_reset_count_ = 0u;
    uint64_t fallback_count_ = 0u;
    uint64_t last_override_us_ = 0u;
    bool has_override_ = false;
    uint64_t last_saccade_us_ = 0u;
    bool has_saccade_ = false;
    bool has_stepped_ = false;
    bool initialized_ = false;
};

// Deterministic centered sample coordinate along one ROI axis for sparse luma estimation.
// Requires origin >= 0, extent > 0, idx < kFoaLumaGridAxis.
int foa_luma_sample_coord( int origin, int extent, std::size_t idx ) noexcept;

// Estimates normalized full-range BT.601 luma in [0.0f, 1.0f] from an RGB888 buffer by
// sampling a deterministic kFoaLumaGridAxis x kFoaLumaGridAxis grid strictly inside
// [roi_left, roi_left + roi_w) x [roi_top, roi_top + roi_h) (excluding letterbox bars).
// Zero heap allocations, zero pixel copies. Returns clamped fallback_luma on null, empty,
// or out-of-bounds buffer/ROI geometry.
float estimate_rgb888_luma_sparse( const uint8_t* data,
                                   std::size_t size_bytes,
                                   std::size_t stride_bytes,
                                   int roi_left,
                                   int roi_top,
                                   int roi_w,
                                   int roi_h,
                                   float fallback_luma = 0.5f ) noexcept;

}  // namespace light_ai::vision
