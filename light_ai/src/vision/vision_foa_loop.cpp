// SPDX-License-Identifier: MIT
// src/vision/vision_foa_loop.cpp
// PR-W4-10 (PR-VISION-FOA-LOOP): Virtual RK3588 RGA3/RGA2 FOA crop controller implementation.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "vision/vision_foa_loop.hpp"

namespace light_ai::vision
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kPowerEps = 1e-18;
constexpr int kBisectIterations = 64;
constexpr double kOscMaxGapSec = 0.25;
constexpr uint32_t kOscMaxSubsteps = 25u;

bool is_valid_pose( const FoaPose& pose ) noexcept
{
    if ( !std::isfinite( pose.cx ) || !std::isfinite( pose.cy ) || !std::isfinite( pose.scale ) )
        return false;
    return pose.cx >= 0.0f && pose.cx <= 1.0f && pose.cy >= 0.0f && pose.cy <= 1.0f &&
           pose.scale > 0.0f && pose.scale <= 1.0f;
}

bool validate_config_geometry( const FoaConfig& cfg ) noexcept
{
    if ( cfg.src_w < 2 || cfg.src_h < 2 || cfg.dst_w < 2 || cfg.dst_h < 2 )
        return false;
    if ( !std::isfinite( cfg.min_scale ) || !std::isfinite( cfg.max_scale ) )
        return false;
    if ( cfg.min_scale <= 0.0f || cfg.min_scale > cfg.max_scale || cfg.max_scale > 1.0f )
        return false;
    FoaRgaCropPlan full_plan {};
    const FoaPose full_pose { 0.5f, 0.5f, 1.0f };
    if ( !foa_plan_rga_crop( full_pose, cfg.src_w, cfg.src_h, cfg.dst_w, cfg.dst_h, cfg.dst_is_y8, full_plan ).ok() )
        return false;
    FoaRgaCropPlan min_plan {};
    const FoaPose min_pose { 0.5f, 0.5f, cfg.min_scale };
    return foa_plan_rga_crop( min_pose, cfg.src_w, cfg.src_h, cfg.dst_w, cfg.dst_h, cfg.dst_is_y8, min_plan ).ok();
}

bool validate_config_override( const FoaConfig& cfg ) noexcept
{
    const bool soft_ok = std::isfinite( cfg.override_soft_salience ) && cfg.override_soft_salience > 0.0f &&
                         cfg.override_soft_salience < 1.0f;
    const bool hard_ok = std::isfinite( cfg.override_hard_salience ) &&
                         cfg.override_hard_salience > cfg.override_soft_salience &&
                         cfg.override_hard_salience <= 1.0f;
    const bool interval_ok = cfg.override_min_interval_us >= kFoaMinOverrideIntervalUs;
    return soft_ok && hard_ok && interval_ok;
}

bool validate_config_control( const FoaConfig& cfg ) noexcept
{
    const bool timing_ok = std::isfinite( cfg.plant_tau_ms ) && cfg.plant_tau_ms > 0.0 &&
                           std::isfinite( cfg.initial_tau_d_p95_ms ) && cfg.initial_tau_d_p95_ms > 0.0 &&
                           std::isfinite( cfg.max_cycle_latency_ms ) && cfg.max_cycle_latency_ms > 0.0 &&
                           cfg.target_timeout_us > 0u;
    const bool gain_slew_ok = std::isfinite( cfg.requested_gain ) && cfg.requested_gain > 0.0 &&
                              std::isfinite( cfg.max_slew_per_sec ) && cfg.max_slew_per_sec > 0.0f &&
                              std::isfinite( cfg.max_scale_slew_per_sec ) && cfg.max_scale_slew_per_sec > 0.0f;
    const bool hyst_ok = std::isfinite( cfg.hysteresis_enter ) && std::isfinite( cfg.hysteresis_exit ) &&
                         cfg.hysteresis_exit >= 0.0f && cfg.hysteresis_enter > cfg.hysteresis_exit;
    const bool guard_ok = std::isfinite( cfg.dark_frame_luma_min ) && cfg.dark_frame_luma_min >= 0.0f &&
                          cfg.dark_frame_luma_min <= 1.0f && std::isfinite( cfg.occlusion_conf_min ) &&
                          cfg.occlusion_conf_min >= 0.0f && cfg.occlusion_conf_min <= 1.0f &&
                          std::isfinite( cfg.osc_threshold_db ) && cfg.osc_threshold_db > 0.0 &&
                          std::isfinite( cfg.osc_amp_floor ) && cfg.osc_amp_floor >= 0.0;
    return timing_ok && gain_slew_ok && hyst_ok && guard_ok && validate_config_override( cfg );
}

void enter_override_saccade( uint64_t now_us, bool is_hard, FoaStepCandidate& cand ) noexcept
{
    cand.state = FoaState::Saccade;
    cand.state_enter_us = now_us;
    ++cand.saccade_count;
    cand.last_saccade_us = now_us;
    cand.has_saccade = true;
    cand.last_override_us = now_us;
    cand.has_override = true;
    cand.override_triggered = true;
    if ( is_hard )
        cand.reset_osc = true;
}

double goertzel_power( const std::array<double, kFoaOscWindowSamples>& samples, uint32_t bin_k ) noexcept
{
    const double n_dbl = static_cast<double>( kFoaOscWindowSamples );
    const double omega = kTwoPi * static_cast<double>( bin_k ) / n_dbl;
    const double coeff = 2.0 * std::cos( omega );
    double s_prev = 0.0;
    double s_prev2 = 0.0;
    for ( uint32_t i = 0u; i < kFoaOscWindowSamples; ++i )
    {
        const double s_cur = samples[ i ] + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s_cur;
    }
    const double power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
    return power > 0.0 ? power : 0.0;
}

float clamp_step_float( float current, float target, float max_delta ) noexcept
{
    const float diff = target - current;
    if ( diff > max_delta )
        return current + max_delta;
    if ( diff < -max_delta )
        return current - max_delta;
    return target;
}

float pose_distance( const FoaPose& a, const FoaPose& b ) noexcept
{
    const float dx = a.cx - b.cx;
    const float dy = a.cy - b.cy;
    const float ds = a.scale - b.scale;
    return std::sqrt( dx * dx + dy * dy + ds * ds );
}

float dominant_signed_error( const FoaPose& target, const FoaPose& active ) noexcept
{
    const float ex = target.cx - active.cx;
    const float ey = target.cy - active.cy;
    const float es = target.scale - active.scale;
    float dom = ex;
    if ( std::abs( ey ) > std::abs( dom ) )
        dom = ey;
    if ( std::abs( es ) > std::abs( dom ) )
        dom = es;
    return dom;
}

FoaPose clamp_target_pose( const FoaPose& pose, float min_scale, float max_scale ) noexcept
{
    const float cx = std::clamp( pose.cx, 0.0f, 1.0f );
    const float cy = std::clamp( pose.cy, 0.0f, 1.0f );
    const float scale = std::clamp( pose.scale, min_scale, max_scale );
    return FoaPose { cx, cy, scale };
}

double sum_goertzel_range( const std::array<double, kFoaOscWindowSamples>& samples, uint32_t bin_min, uint32_t bin_max ) noexcept
{
    double sum = 0.0;
    for ( uint32_t k = bin_min; k <= bin_max; ++k )
        sum += goertzel_power( samples, k );
    return sum;
}

}  // namespace

double foa_critical_gain( double tau_d_ms, double tau_p_ms ) noexcept
{
    if ( !std::isfinite( tau_d_ms ) || !std::isfinite( tau_p_ms ) || tau_d_ms <= 0.0 || tau_p_ms <= 0.0 )
        return 0.0;
    double lo = kPi / ( tau_d_ms + tau_p_ms );
    double hi = kPi / tau_d_ms;
    if ( !std::isfinite( lo ) || !std::isfinite( hi ) )
        return 0.0;
    for ( int iter = 0; iter < kBisectIterations; ++iter )
    {
        const double mid = 0.5 * ( lo + hi );
        const double phase = mid * tau_d_ms + std::atan( mid * tau_p_ms ) - kPi;
        if ( phase < 0.0 )
            lo = mid;
        else
            hi = mid;
    }
    const double omega_c = 0.5 * ( lo + hi );
    const double wp = omega_c * tau_p_ms;
    const double kc = std::sqrt( 1.0 + wp * wp );
    return std::isfinite( kc ) ? kc : 0.0;
}

double foa_clamp_gain( double requested_gain, double tau_d_p95_ms, double tau_p_ms ) noexcept
{
    if ( !std::isfinite( requested_gain ) || requested_gain <= 0.0 )
        return 0.0;
    const double kc = foa_critical_gain( tau_d_p95_ms, tau_p_ms );
    if ( kc <= 0.0 )
        return 0.0;
    return std::min( requested_gain, kFoaGainSafetyFactor * kc );
}

Status foa_relay_limit_cycle( double gain_k,
                              double hysteresis_h,
                              double tau_d_ms,
                              double tau_p_ms,
                              FoaRelayLimitCycle& out ) noexcept
{
    if ( !std::isfinite( gain_k ) || !std::isfinite( hysteresis_h ) || !std::isfinite( tau_d_ms ) || !std::isfinite( tau_p_ms ) )
        return make_status( Errc::Invalid, "foa_relay_limit_cycle: non-finite parameter" );
    if ( gain_k <= 0.0 || hysteresis_h <= 0.0 || hysteresis_h >= 1.0 || tau_d_ms <= 0.0 || tau_p_ms <= 0.0 )
        return make_status( Errc::Invalid, "foa_relay_limit_cycle: parameter out of range" );

    const double k_star = 1.0 + hysteresis_h;
    if ( gain_k <= k_star )
    {
        out = FoaRelayLimitCycle { false, k_star, 0.0, 0.0 };
        return Status {};
    }

    const double ed = std::exp( -tau_d_ms / tau_p_ms );
    const double y_lo = ( 1.0 - hysteresis_h ) * ed;
    const double y_hi = gain_k - ( gain_k - k_star ) * ed;
    if ( y_hi <= ( 1.0 - hysteresis_h ) || gain_k <= y_lo )
        return make_status( Errc::Invalid, "foa_relay_limit_cycle: degenerate relay state" );

    const double t1 = tau_p_ms * std::log( ( gain_k - y_lo ) / ( gain_k - k_star ) );
    const double t2 = tau_p_ms * std::log( y_hi / ( 1.0 - hysteresis_h ) );
    const double period_ms = 2.0 * tau_d_ms + t1 + t2;
    const double freq_hz = 1000.0 / period_ms;
    if ( !std::isfinite( period_ms ) || period_ms <= 0.0 || !std::isfinite( freq_hz ) )
        return make_status( Errc::Invalid, "foa_relay_limit_cycle: non-finite period or frequency" );

    out = FoaRelayLimitCycle { true, k_star, period_ms, freq_hz };
    return Status {};
}

Status foa_plan_rga_crop( const FoaPose& pose,
                          int src_w,
                          int src_h,
                          int dst_w,
                          int dst_h,
                          bool dst_is_y8,
                          FoaRgaCropPlan& out ) noexcept
{
    if ( src_w < 2 || src_h < 2 || dst_w < 2 || dst_h < 2 || !is_valid_pose( pose ) )
        return make_status( Errc::Invalid, "foa_plan_rga_crop: invalid geometry or pose" );

    const int raw_w = std::clamp( static_cast<int>( std::lround( static_cast<double>( src_w ) * pose.scale ) ), 2, src_w );
    const int raw_h = std::clamp( static_cast<int>( std::lround( static_cast<double>( src_h ) * pose.scale ) ), 2, src_h );
    const int crop_w = std::max( 2, rga_limits::even_down( raw_w ) );
    const int crop_h = std::max( 2, rga_limits::even_down( raw_h ) );

    const int ideal_left = static_cast<int>( std::lround( static_cast<double>( src_w ) * pose.cx ) ) - crop_w / 2;
    const int ideal_top = static_cast<int>( std::lround( static_cast<double>( src_h ) * pose.cy ) ) - crop_h / 2;
    const int left = rga_limits::even_down( std::clamp( ideal_left, 0, src_w - crop_w ) );
    const int top = rga_limits::even_down( std::clamp( ideal_top, 0, src_h - crop_h ) );

    if ( !rga_limits::reid_crop_fits_two_pass( crop_w, crop_h, dst_w, dst_h ) )
        return make_status( Errc::Invalid, "foa_plan_rga_crop: downscale exceeds 64x RGA two-pass limit" );
    const int64_t max_up_w = static_cast<int64_t>( rga_limits::kMaxRatio ) * crop_w;
    const int64_t max_up_h = static_cast<int64_t>( rga_limits::kMaxRatio ) * crop_h;
    if ( dst_w > max_up_w || dst_h > max_up_h )
        return make_status( Errc::Invalid, "foa_plan_rga_crop: upscale exceeds 8x RGA limit" );

    constexpr int max_align16 = std::numeric_limits<int>::max() - ( rga_limits::kStrideAlign - 1 );
    if ( !dst_is_y8 && dst_w > max_align16 )
        return make_status( Errc::Invalid, "foa_plan_rga_crop: destination stride overflow" );
    const int dst_stride = dst_is_y8 ? rga_limits::align_y8_stride( dst_w ) : rga_limits::align16( dst_w );
    if ( dst_stride <= 0 )
        return make_status( Errc::Invalid, "foa_plan_rga_crop: destination stride overflow" );

    const bool two_pass = rga_limits::needs_two_pass( crop_w, crop_h, dst_w, dst_h, false );
    const int aux_w = two_pass ? rga_limits::reid_aux_side( crop_w, dst_w ) : 0;
    const int aux_h = two_pass ? rga_limits::reid_aux_side( crop_h, dst_h ) : 0;
    const bool rga3_ok = !dst_is_y8 && rga_limits::rga3_size_ok( crop_w, crop_h ) && rga_limits::rga3_size_ok( dst_w, dst_h );
    const FoaRgaCore core = rga3_ok ? FoaRgaCore::Rga3 : FoaRgaCore::Rga2Dma32;
    const bool is_full = ( left == 0 && top == 0 && crop_w == rga_limits::even_down( src_w ) &&
                           crop_h == rga_limits::even_down( src_h ) );

    out = FoaRgaCropPlan { LbGeom { left, crop_w, top, crop_h },
                           dst_w,
                           dst_h,
                           dst_stride,
                           aux_w,
                           aux_h,
                           core,
                           !rga3_ok,
                           two_pass,
                           is_full };
    return Status {};
}

void FoaOscillationDetector::reset() noexcept
{
    ring_.fill( 0.0f );
    write_idx_ = 0u;
    sample_count_ = 0u;
}

Status FoaOscillationDetector::configure( double threshold_db, double amp_floor ) noexcept
{
    if ( !std::isfinite( threshold_db ) || threshold_db <= 0.0 || !std::isfinite( amp_floor ) || amp_floor < 0.0 )
        return make_status( Errc::Invalid, "FoaOscillationDetector::configure: invalid thresholds" );
    threshold_db_ = threshold_db;
    amp_floor_ = amp_floor;
    return Status {};
}

bool FoaOscillationDetector::push_sample( float sample ) noexcept
{
    if ( !std::isfinite( sample ) )
        return false;
    ring_[ write_idx_ ] = sample;
    write_idx_ = ( write_idx_ + 1u ) % kFoaOscWindowSamples;
    if ( sample_count_ < kFoaOscWindowSamples )
        ++sample_count_;
    return true;
}

Status FoaOscillationDetector::evaluate( FoaOscillationMetrics& out ) const noexcept
{
    if ( !ready() )
        return make_status( Errc::Invalid, "FoaOscillationDetector::evaluate: insufficient samples" );

    std::array<double, kFoaOscWindowSamples> ordered {};
    double sum = 0.0;
    for ( uint32_t i = 0u; i < kFoaOscWindowSamples; ++i )
    {
        const uint32_t idx = ( write_idx_ + i ) % kFoaOscWindowSamples;
        const double val = static_cast<double>( ring_[ idx ] );
        ordered[ i ] = val;
        sum += val;
    }
    const double mean = sum / static_cast<double>( kFoaOscWindowSamples );

    double sq_sum = 0.0;
    const double denom = static_cast<double>( kFoaOscWindowSamples - 1u );
    for ( uint32_t i = 0u; i < kFoaOscWindowSamples; ++i )
    {
        const double centered = ordered[ i ] - mean;
        sq_sum += centered * centered;
        const double hann = 0.5 * ( 1.0 - std::cos( kTwoPi * static_cast<double>( i ) / denom ) );
        ordered[ i ] = centered * hann;
    }
    const double rms = std::sqrt( sq_sum / static_cast<double>( kFoaOscWindowSamples ) );

    const double band_bins = static_cast<double>( kFoaOscBandMaxHz - kFoaOscBandMinHz + 1u );
    const double bg_bins = static_cast<double>(
        ( kFoaOscBgLowMaxHz - kFoaOscBgLowMinHz + 1u ) + ( kFoaOscBgHighMaxHz - kFoaOscBgHighMinHz + 1u ) );
    const double mean_band = sum_goertzel_range( ordered, kFoaOscBandMinHz, kFoaOscBandMaxHz ) / band_bins;
    const double mean_bg = ( sum_goertzel_range( ordered, kFoaOscBgLowMinHz, kFoaOscBgLowMaxHz )
                             + sum_goertzel_range( ordered, kFoaOscBgHighMinHz, kFoaOscBgHighMaxHz ) )
                           / bg_bins;
    const double snr_db = 10.0 * std::log10( ( mean_band + kPowerEps ) / ( mean_bg + kPowerEps ) );
    const bool detected = ( rms > amp_floor_ ) && ( snr_db > threshold_db_ );

    out = FoaOscillationMetrics { mean_band, mean_bg, snr_db, rms, detected };
    return Status {};
}

Status FoaController::init( const FoaConfig& cfg, FoaCorollaryDischargeFn cd_fn, void* cd_ctx ) noexcept
{
    if ( !validate_config_geometry( cfg ) || !validate_config_control( cfg ) )
        return make_status( Errc::Invalid, "FoaController::init: invalid configuration" );
    if ( !osc_detector_.configure( cfg.osc_threshold_db, cfg.osc_amp_floor ).ok() )
        return make_status( Errc::Invalid, "FoaController::init: invalid oscillation detector config" );

    cfg_ = cfg;
    cd_fn_ = cd_fn;
    cd_ctx_ = cd_ctx;
    initialized_ = true;
    reset();
    return Status {};
}

void FoaController::reset() noexcept
{
    osc_detector_.reset();
    osc_accum_sec_ = 0.0;
    latency_ring_.fill( 0.0 );
    latency_write_idx_ = 0u;
    latency_count_ = 0u;
    active_pose_ = FoaPose { 0.5f, 0.5f, 1.0f };
    if ( initialized_ )
        (void)foa_plan_rga_crop( active_pose_, cfg_.src_w, cfg_.src_h, cfg_.dst_w, cfg_.dst_h, cfg_.dst_is_y8, active_crop_ );
    else
        active_crop_ = FoaRgaCropPlan {};
    state_ = FoaState::Fixate;
    last_fallback_ = FoaFallbackReason::None;
    last_step_us_ = 0u;
    last_valid_target_us_ = 0u;
    state_enter_us_ = 0u;
    saccade_count_ = 0u;
    cd_reset_count_ = 0u;
    fallback_count_ = 0u;
    last_override_us_ = 0u;
    has_override_ = false;
    last_saccade_us_ = 0u;
    has_saccade_ = false;
    has_stepped_ = false;
}

Status FoaController::validate_step_input( const FoaStepInput& in ) const noexcept
{
    if ( !initialized_ )
        return make_status( Errc::Invalid, "FoaController::step: controller not initialized" );
    if ( has_stepped_ && in.now_us < last_step_us_ )
        return make_status( Errc::Invalid, "FoaController::step: non-monotonic timestamp" );
    if ( !std::isfinite( in.frame_luma ) || !std::isfinite( in.target_confidence ) )
        return make_status( Errc::Invalid, "FoaController::step: non-finite telemetry" );
    if ( !std::isfinite( in.target_salience ) || in.target_salience < 0.0f || in.target_salience > 1.0f )
        return make_status( Errc::Invalid, "FoaController::step: invalid target salience" );
    if ( in.target_valid && !is_valid_pose( in.target_pose ) )
        return make_status( Errc::Invalid, "FoaController::step: invalid target pose" );
    if ( in.has_cycle_latency && ( !std::isfinite( in.cycle_latency_ms ) || in.cycle_latency_ms <= 0.0 ) )
        return make_status( Errc::Invalid, "FoaController::step: invalid cycle latency" );
    return Status {};
}

void FoaController::record_latency( double latency_ms ) noexcept
{
    latency_ring_[ latency_write_idx_ ] = latency_ms;
    latency_write_idx_ = ( latency_write_idx_ + 1u ) % kFoaLatencyHistoryCapacity;
    if ( latency_count_ < kFoaLatencyHistoryCapacity )
        ++latency_count_;
}

double FoaController::compute_latency_percentile_with( double q, bool has_extra, double extra_ms ) const noexcept
{
    std::array<double, kFoaLatencyHistoryCapacity> sorted {};
    uint32_t count = latency_count_;
    for ( uint32_t i = 0u; i < latency_count_; ++i )
        sorted[ i ] = latency_ring_[ i ];
    if ( has_extra )
    {
        sorted[ latency_write_idx_ ] = extra_ms;
        if ( count < kFoaLatencyHistoryCapacity )
            ++count;
    }
    if ( count == 0u )
        return cfg_.initial_tau_d_p95_ms;
    std::sort( sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>( count ) );
    const double raw_idx = std::ceil( q * static_cast<double>( count ) ) - 1.0;
    const uint32_t idx = static_cast<uint32_t>( std::clamp( raw_idx, 0.0, static_cast<double>( count - 1u ) ) );
    return sorted[ idx ];
}

FoaFallbackReason FoaController::check_fallback_triggers( const FoaStepInput& in, bool osc_detected ) const noexcept
{
    if ( in.npu_overloaded )
        return FoaFallbackReason::NpuOverload;
    if ( in.frame_luma < cfg_.dark_frame_luma_min )
        return FoaFallbackReason::DarkFrame;
    if ( osc_detected )
        return FoaFallbackReason::Oscillation;
    if ( in.target_valid && in.target_confidence < cfg_.occlusion_conf_min )
        return FoaFallbackReason::Occlusion;
    if ( !in.target_valid && has_stepped_ && ( in.now_us - last_valid_target_us_ ) >= cfg_.target_timeout_us )
        return FoaFallbackReason::Timeout;
    return FoaFallbackReason::None;
}

bool FoaController::advance_osc_detector( const FoaStepInput& in,
                                          double dt_sec,
                                          FoaOscillationDetector& det,
                                          double& accum_sec ) const noexcept
{
    if ( !in.target_valid || dt_sec > kOscMaxGapSec )
    {
        det.reset();
        accum_sec = 0.0;
        return false;
    }
    const double sample_period = 1.0 / kFoaOscSampleRateHz;
    accum_sec += dt_sec;
    const float err = dominant_signed_error( in.target_pose, active_pose_ );
    uint32_t pushed = 0u;
    while ( accum_sec + 1e-9 >= sample_period && pushed < kOscMaxSubsteps )
    {
        (void)det.push_sample( err );
        accum_sec = std::max( 0.0, accum_sec - sample_period );
        ++pushed;
    }
    FoaOscillationMetrics metrics {};
    return det.evaluate( metrics ).ok() && metrics.oscillation_detected;
}

bool FoaController::is_hard_override_eligible( const FoaStepInput& in, bool override_ready ) const noexcept
{
    return in.target_valid && override_ready && ( in.target_salience >= cfg_.override_hard_salience ) &&
           !in.npu_overloaded && ( in.frame_luma >= cfg_.dark_frame_luma_min ) &&
           ( in.target_confidence >= cfg_.occlusion_conf_min );
}

bool FoaController::try_enter_fixate_saccade( uint64_t now_us,
                                              float dist,
                                              bool can_soft,
                                              bool can_hard,
                                              FoaStepCandidate& cand ) const noexcept
{
    const bool inter_saccade_ok =
        !cand.has_saccade || ( now_us - cand.last_saccade_us ) >= cfg_.min_inter_saccade_us;
    if ( !inter_saccade_ok )
        return false;
    const bool dwell_ok = !has_stepped_ || ( now_us - cand.state_enter_us ) >= cfg_.min_dwell_us;
    if ( dwell_ok && dist >= cfg_.hysteresis_enter )
    {
        cand.state = FoaState::Saccade;
        cand.state_enter_us = now_us;
        ++cand.saccade_count;
        cand.last_saccade_us = now_us;
        cand.has_saccade = true;
        return true;
    }
    if ( can_soft || can_hard )
    {
        enter_override_saccade( now_us, can_hard, cand );
        return true;
    }
    return false;
}

bool FoaController::advance_state_to_saccade( const FoaStepInput& in,
                                              float dist,
                                              bool soft_override,
                                              bool hard_override,
                                              FoaStepCandidate& cand ) const noexcept
{
    const bool inter_saccade_ok =
        !cand.has_saccade || ( in.now_us - cand.last_saccade_us ) >= cfg_.min_inter_saccade_us;
    const bool dist_ok = dist >= cfg_.hysteresis_exit;
    const bool can_soft = soft_override && dist_ok && inter_saccade_ok;
    const bool can_hard = hard_override && dist_ok && inter_saccade_ok;

    switch ( cand.state )
    {
        case FoaState::Saccade:
            return true;
        case FoaState::Cooldown:
            if ( can_soft || can_hard )
            {
                enter_override_saccade( in.now_us, can_hard, cand );
                return true;
            }
            if ( ( in.now_us - cand.state_enter_us ) < cfg_.cooldown_us )
                return false;
            cand.state = FoaState::Fixate;
            cand.state_enter_us = in.now_us;
            return try_enter_fixate_saccade( in.now_us, dist, can_soft, can_hard, cand );
        case FoaState::FallbackFull:
            if ( can_hard )
            {
                enter_override_saccade( in.now_us, true, cand );
                return true;
            }
            cand.state = FoaState::Fixate;
            cand.state_enter_us = in.now_us;
            return try_enter_fixate_saccade( in.now_us, dist, false, false, cand );
        case FoaState::Fixate:
            return try_enter_fixate_saccade( in.now_us, dist, can_soft, can_hard, cand );
    }
    return false;
}

void FoaController::compute_active_motion( const FoaStepInput& in,
                                           double dt_sec,
                                           double eff_gain,
                                           bool soft_override,
                                           bool hard_override,
                                           FoaStepCandidate& cand ) const noexcept
{
    const FoaPose clamped_target = clamp_target_pose( in.target_pose, cfg_.min_scale, cfg_.max_scale );
    const float dist = pose_distance( cand.pose, clamped_target );
    if ( !advance_state_to_saccade( in, dist, soft_override, hard_override, cand ) )
        return;

    const float max_pos_step = static_cast<float>( static_cast<double>( cfg_.max_slew_per_sec ) * dt_sec * eff_gain );
    const float max_scale_step =
        static_cast<float>( static_cast<double>( cfg_.max_scale_slew_per_sec ) * dt_sec * eff_gain );
    cand.pose.cx = clamp_step_float( cand.pose.cx, clamped_target.cx, max_pos_step );
    cand.pose.cy = clamp_step_float( cand.pose.cy, clamped_target.cy, max_pos_step );
    cand.pose.scale = clamp_step_float( cand.pose.scale, clamped_target.scale, max_scale_step );

    if ( pose_distance( cand.pose, clamped_target ) <= cfg_.hysteresis_exit )
    {
        cand.state = FoaState::Cooldown;
        cand.state_enter_us = in.now_us;
    }
}

void FoaController::evaluate_step_candidate( const FoaStepInput& in,
                                             double dt_sec,
                                             double eff_gain,
                                             bool osc_detected,
                                             FoaStepCandidate& cand ) const noexcept
{
    FoaFallbackReason fb_reason = check_fallback_triggers( in, osc_detected );
    const bool inter_saccade_ready =
        !has_saccade_ || ( ( in.now_us - last_saccade_us_ ) >= cfg_.min_inter_saccade_us );
    const bool override_ready =
        inter_saccade_ready &&
        ( !has_override_ || ( ( in.now_us - last_override_us_ ) >= cfg_.override_min_interval_us ) );
    const bool hard_override = is_hard_override_eligible( in, override_ready );
    const bool soft_override = in.target_valid && override_ready &&
                               ( in.target_salience >= cfg_.override_soft_salience ) &&
                               ( fb_reason == FoaFallbackReason::None );
    const bool overridable_fb =
        ( fb_reason == FoaFallbackReason::Oscillation ) || ( fb_reason == FoaFallbackReason::Timeout );
    if ( hard_override && overridable_fb )
    {
        fb_reason = FoaFallbackReason::None;
        cand.reset_osc = true;
        cand.last_override_us = in.now_us;
        cand.has_override = true;
        cand.override_triggered = true;
    }
    if ( fb_reason != FoaFallbackReason::None )
    {
        if ( cand.state != FoaState::FallbackFull )
            ++cand.fallback_count;
        cand.state = FoaState::FallbackFull;
        cand.fallback = fb_reason;
        cand.state_enter_us = in.now_us;
        cand.pose = FoaPose { 0.5f, 0.5f, 1.0f };
        cand.reset_osc = true;
        return;
    }
    if ( in.target_valid )
    {
        cand.fallback = FoaFallbackReason::None;
        cand.last_valid_target_us = in.now_us;
        compute_active_motion( in, dt_sec, eff_gain, soft_override, hard_override, cand );
    }
}

void FoaController::fire_corollary_discharge() noexcept
{
    ++cd_reset_count_;
    if ( cd_fn_ != nullptr )
        cd_fn_( cd_ctx_ );
}

Status FoaController::step( const FoaStepInput& in, FoaStepOutput& out ) noexcept
{
    if ( const Status valid_st = validate_step_input( in ); !valid_st.ok() )
        return valid_st;

    const double tau_d_p95 = compute_latency_percentile_with( 0.95, in.has_cycle_latency, in.cycle_latency_ms );
    const bool has_any_latency = ( latency_count_ > 0u ) || in.has_cycle_latency;
    const double p99_ms =
        has_any_latency ? compute_latency_percentile_with( 0.99, in.has_cycle_latency, in.cycle_latency_ms ) : 0.0;
    const double eff_gain = foa_clamp_gain( cfg_.requested_gain, tau_d_p95, cfg_.plant_tau_ms );
    const double dt_sec =
        has_stepped_ ? static_cast<double>( in.now_us - last_step_us_ ) * 1e-6 : ( 1.0 / kFoaOscSampleRateHz );

    FoaOscillationDetector next_osc = osc_detector_;
    double next_osc_accum = osc_accum_sec_;
    const bool osc_detected = advance_osc_detector( in, dt_sec, next_osc, next_osc_accum );

    FoaStepCandidate cand { active_pose_,
                            state_,
                            last_fallback_,
                            state_enter_us_,
                            has_stepped_ ? last_valid_target_us_ : in.now_us,
                            saccade_count_,
                            fallback_count_,
                            last_override_us_,
                            has_override_,
                            false,
                            false,
                            last_saccade_us_,
                            has_saccade_ };
    evaluate_step_candidate( in, dt_sec, eff_gain, osc_detected, cand );

    FoaRgaCropPlan next_plan {};
    if ( const Status plan_st = foa_plan_rga_crop(
             cand.pose, cfg_.src_w, cfg_.src_h, cfg_.dst_w, cfg_.dst_h, cfg_.dst_is_y8, next_plan );
         !plan_st.ok() )
        return plan_st;

    if ( in.has_cycle_latency )
        record_latency( in.cycle_latency_ms );
    osc_detector_ = next_osc;
    osc_accum_sec_ = next_osc_accum;
    if ( cand.reset_osc )
    {
        osc_detector_.reset();
        osc_accum_sec_ = 0.0;
    }

    const bool roi_changed = ( next_plan.crop_roi != active_crop_.crop_roi );
    const bool saccade_fired = ( cand.saccade_count > saccade_count_ );
    active_pose_ = cand.pose;
    active_crop_ = next_plan;
    state_ = cand.state;
    last_fallback_ = cand.fallback;
    state_enter_us_ = cand.state_enter_us;
    last_valid_target_us_ = cand.last_valid_target_us;
    saccade_count_ = cand.saccade_count;
    fallback_count_ = cand.fallback_count;
    last_override_us_ = cand.last_override_us;
    has_override_ = cand.has_override;
    last_saccade_us_ = cand.last_saccade_us;
    has_saccade_ = cand.has_saccade;
    last_step_us_ = in.now_us;
    has_stepped_ = true;

    const bool cd_fired = roi_changed || saccade_fired;
    if ( cd_fired )
        fire_corollary_discharge();

    out = FoaStepOutput { state_,
                          last_fallback_,
                          active_pose_,
                          active_crop_,
                          eff_gain,
                          tau_d_p95,
                          p99_ms,
                          saccade_fired,
                          cd_fired,
                          p99_ms <= cfg_.max_cycle_latency_ms,
                          cand.override_triggered };
    return Status {};
}

int foa_luma_sample_coord( int origin, int extent, std::size_t idx ) noexcept
{
    if ( origin < 0 || extent <= 0 )
        return 0;
    const std::size_t clamped_idx = std::min( idx, kFoaLumaGridAxis - 1u );
    const std::size_t span = static_cast<std::size_t>( extent );
    const std::size_t offset = ( ( 2u * clamped_idx + 1u ) * span ) / ( 2u * kFoaLumaGridAxis );
    const int max_off = std::numeric_limits<int>::max() - origin;
    const int safe_off = ( offset > static_cast<std::size_t>( max_off ) ) ? max_off : static_cast<int>( offset );
    return origin + safe_off;
}

float estimate_rgb888_luma_sparse( const uint8_t* data,
                                   std::size_t size_bytes,
                                   std::size_t stride_bytes,
                                   int roi_left,
                                   int roi_top,
                                   int roi_w,
                                   int roi_h,
                                   float fallback_luma ) noexcept
{
    const float safe_fallback =
        std::isfinite( fallback_luma ) ? std::clamp( fallback_luma, 0.0f, 1.0f ) : 0.5f;
    if ( data == nullptr || size_bytes < 3u || stride_bytes < 3u )
        return safe_fallback;
    if ( roi_left < 0 || roi_top < 0 || roi_w <= 0 || roi_h <= 0 )
        return safe_fallback;

    const std::size_t roi_right = static_cast<std::size_t>( roi_left ) + static_cast<std::size_t>( roi_w );
    const std::size_t roi_bottom = static_cast<std::size_t>( roi_top ) + static_cast<std::size_t>( roi_h );
    if ( roi_right > stride_bytes / 3u || ( roi_bottom - 1u ) > ( size_bytes - 3u ) / stride_bytes )
        return safe_fallback;
    if ( roi_right * 3u > size_bytes - ( roi_bottom - 1u ) * stride_bytes )
        return safe_fallback;

    uint64_t luma_acc = 0u;
    for ( std::size_t ry = 0u; ry < kFoaLumaGridAxis; ++ry )
    {
        const std::size_t y = static_cast<std::size_t>( foa_luma_sample_coord( roi_top, roi_h, ry ) );
        const uint8_t* row = data + y * stride_bytes;
        for ( std::size_t rx = 0u; rx < kFoaLumaGridAxis; ++rx )
        {
            const std::size_t x = static_cast<std::size_t>( foa_luma_sample_coord( roi_left, roi_w, rx ) );
            const uint8_t* px = row + x * 3u;
            luma_acc += 77uLL * static_cast<uint64_t>( px[0] ) +
                        150uLL * static_cast<uint64_t>( px[1] ) +
                        29uLL * static_cast<uint64_t>( px[2] );
        }
    }
    const double denom = static_cast<double>( kFoaLumaGridAxis * kFoaLumaGridAxis ) * 256.0 * 255.0;
    const double norm = static_cast<double>( luma_acc ) / denom;
    return std::clamp( static_cast<float>( norm ), 0.0f, 1.0f );
}

}  // namespace light_ai::vision
