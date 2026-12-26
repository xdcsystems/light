// SPDX-License-Identifier: MIT
// src/sys/bio_rate_monitor.cpp
// Zero-alloc biological-time firing-rate monitor (PR-GUARD-01a G5/G6) and
// preallocated 1 Hz synapse weight statistics helper (PR-GUARD-01a G10).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/bit_cast.hpp"
#include "core/ipc_contracts.hpp"
#include "sys/bio_rate_monitor.hpp"

namespace sys
{
    namespace
    {
        constexpr uint64_t kFnv1aOffsetBasis64 = 14695981039346656037uLL;
        constexpr uint64_t kFnv1aPrime64 = 1099511628211uLL;

        uint64_t hash_f32_fnv1a_le( uint64_t fnv, const float val ) noexcept
        {
            const uint32_t bits = core::bit_cast<uint32_t>( val );
            for ( uint32_t byte_idx = 0u; byte_idx < 4u; ++byte_idx )
            {
                fnv ^= static_cast<uint64_t>( ( bits >> ( byte_idx * 8u ) ) & 0xFFu );
                fnv *= kFnv1aPrime64;
            }
            return fnv;
        }

        uint32_t sat_inc_u32( const uint32_t v ) noexcept
        {
            const uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
            return ( v < max_u32 ) ? ( v + 1u ) : max_u32;
        }

        void store_drift_stats( BioWeightStats& out, const double sum_rel, const std::size_t n_drift, const float max_abs ) noexcept
        {
            const float dw_rel =
                ( n_drift > 0u ) ? static_cast<float>( sum_rel / static_cast<double>( n_drift ) ) : 0.0f;
            if ( std::isfinite( dw_rel ) )
                out.dw_mean_rel = dw_rel;
            if ( !std::isfinite( dw_rel ) )
                out.nonfinite_mask |= ipc::kNonFiniteDwMeanRel;
            if ( std::isfinite( max_abs ) )
                out.dw_max_abs = max_abs;
            if ( !std::isfinite( max_abs ) )
                out.nonfinite_mask |= ipc::kNonFiniteDwMaxAbs;
        }
    }  // namespace

    BioRateMonitor::BioRateMonitor( const BioRateMonitorConfig& cfg ) noexcept
      : cfg_( cfg )
    {
        if ( !std::isfinite( cfg_.window_bio_ms ) || cfg_.window_bio_ms <= 0.0 )
            cfg_.window_bio_ms = kBioRateWindowMs;
        if ( cfg_.abort_windows == 0u )
            cfg_.abort_windows = kBioRateAbortWindows;
        if ( !std::isfinite( cfg_.high_hz_limit ) || cfg_.high_hz_limit <= 0.0 )
            cfg_.high_hz_limit = kBioRateHighHzLimit;
        if ( cfg_.recover_windows == 0u )
            cfg_.recover_windows = kBioRateAbortWindows;
    }

    void BioRateMonitor::reset() noexcept
    {
        win_bio_ms_ = 0.0;
        win_neuron_ms_ = 0.0;
        win_spikes_ = 0uLL;
        win_had_stimulus_ = false;
        consec_silence_windows_ = 0u;
        consec_high_windows_ = 0u;
        consec_clean_windows_ = 0u;
        last_rate_hz_ = 0.0;
        triggered_ = false;
        trigger_reason_ = 0u;
    }

    BioRateOutcome BioRateMonitor::snapshot() const noexcept
    {
        const double win_sec = cfg_.window_bio_ms * 0.001;
        BioRateOutcome out {};
        out.window_closed = false;
        out.triggered = triggered_;
        out.reason = trigger_reason_;
        out.rate_hz_win = static_cast<float>( last_rate_hz_ );
        out.silence_bio_sec = static_cast<float>( static_cast<double>( consec_silence_windows_ ) * win_sec );
        out.high_hz_bio_sec = static_cast<float>( static_cast<double>( consec_high_windows_ ) * win_sec );
        return out;
    }

    void BioRateMonitor::update_recovery_state( const bool is_high ) noexcept
    {
        if ( !triggered_ || cfg_.latch_on_trigger )
            return;
        const bool is_clean_with_spikes = !is_high && ( win_spikes_ > 0uLL );
        consec_clean_windows_ = is_clean_with_spikes ? sat_inc_u32( consec_clean_windows_ ) : 0u;
        if ( consec_clean_windows_ >= cfg_.recover_windows )
        {
            triggered_ = false;
            trigger_reason_ = 0u;
            consec_clean_windows_ = 0u;
        }
    }

    void BioRateMonitor::evaluate_triggers() noexcept
    {
        if ( triggered_ )
            return;
        consec_clean_windows_ = 0u;
        if ( consec_high_windows_ >= cfg_.abort_windows )
        {
            triggered_ = true;
            trigger_reason_ = static_cast<uint32_t>( ipc::GuardStopReason::OverExcitation );
            return;
        }
        if ( consec_silence_windows_ >= cfg_.abort_windows )
        {
            triggered_ = true;
            trigger_reason_ = static_cast<uint32_t>( ipc::GuardStopReason::Silence );
        }
    }

    void BioRateMonitor::close_window() noexcept
    {
        const double rate_hz =
            ( win_neuron_ms_ > 0.0 ) ? ( static_cast<double>( win_spikes_ ) * 1000.0 ) / win_neuron_ms_ : 0.0;
        last_rate_hz_ = std::isfinite( rate_hz ) ? rate_hz : 0.0;

        const bool is_high = ( last_rate_hz_ > cfg_.high_hz_limit );
        consec_high_windows_ = is_high ? sat_inc_u32( consec_high_windows_ ) : 0u;

        if ( win_spikes_ > 0uLL )
            consec_silence_windows_ = 0u;
        if ( win_spikes_ == 0uLL && win_had_stimulus_ )
            consec_silence_windows_ = sat_inc_u32( consec_silence_windows_ );

        update_recovery_state( is_high );
        evaluate_triggers();

        win_bio_ms_ = 0.0;
        win_neuron_ms_ = 0.0;
        win_spikes_ = 0uLL;
        win_had_stimulus_ = false;
    }

    BioRateOutcome BioRateMonitor::observe( const BioRateSample& sample ) noexcept
    {
        if ( !std::isfinite( sample.bio_dt_ms ) || sample.bio_dt_ms <= 0.0 || sample.active_neurons == 0u )
            return snapshot();

        win_bio_ms_ += sample.bio_dt_ms;
        win_spikes_ += static_cast<uint64_t>( sample.spike_count );
        win_neuron_ms_ += static_cast<double>( sample.active_neurons ) * sample.bio_dt_ms;
        win_had_stimulus_ = win_had_stimulus_ || sample.had_stimulus;

        bool closed = false;
        if ( win_bio_ms_ + 1.0e-9 >= cfg_.window_bio_ms )
        {
            close_window();
            closed = true;
        }
        BioRateOutcome out = snapshot();
        out.window_closed = closed;
        return out;
    }

    BioWeightStats compute_bio_weight_stats( const double* const current_w,
                                             const float* const baseline_w,
                                             const std::size_t count,
                                             float* const scratch ) noexcept
    {
        BioWeightStats out {};
        if ( current_w == nullptr || scratch == nullptr || count == 0u )
            return out;

        uint64_t fnv = kFnv1aOffsetBasis64;
        std::size_t n_finite = 0u;
        std::size_t sat_count = 0u;
        std::size_t n_drift = 0u;
        float w_min = std::numeric_limits<float>::infinity();
        float w_max = -std::numeric_limits<float>::infinity();
        double sum_rel = 0.0;
        float max_abs = 0.0f;

        for ( std::size_t i = 0u; i < count; ++i )
        {
            const double w_d = current_w[i];
            const float w = static_cast<float>( w_d );
            fnv = hash_f32_fnv1a_le( fnv, w );
            if ( !std::isfinite( w_d ) || !std::isfinite( w ) )
            {
                out.nonfinite_mask |= ipc::kNonFiniteWMin | ipc::kNonFiniteWP50 | ipc::kNonFiniteWMax |
                                      ipc::kNonFiniteWSatFrac | ipc::kNonFiniteDwMeanRel | ipc::kNonFiniteDwMaxAbs;
                continue;
            }
            scratch[n_finite] = w;
            ++n_finite;
            w_min = std::min( w_min, w );
            w_max = std::max( w_max, w );
            if ( w <= ( kBioWeightMinF + kBioWeightSatEpsF ) || w >= ( kBioWeightMaxF - kBioWeightSatEpsF ) )
                ++sat_count;
            if ( baseline_w != nullptr && std::isfinite( baseline_w[i] ) )
            {
                const double abs_dw = std::fabs( w_d - static_cast<double>( baseline_w[i] ) );
                const double denom = std::max( std::fabs( static_cast<double>( baseline_w[i] ) ),
                                               static_cast<double>( kBioWeightMinF ) );
                sum_rel += abs_dw / denom;
                max_abs = std::max( max_abs, static_cast<float>( abs_dw ) );
                ++n_drift;
            }
        }

        out.w_curr_fnv1a = fnv;
        if ( n_finite == 0u )
            return out;

        const std::size_t mid = n_finite / 2u;
        std::nth_element( scratch, scratch + mid, scratch + n_finite );
        out.w_min = w_min;
        out.w_p50 = scratch[mid];
        out.w_max = w_max;
        out.w_sat_frac = static_cast<float>( sat_count ) / static_cast<float>( n_finite );
        store_drift_stats( out, sum_rel, n_drift, max_abs );
        return out;
    }
}  // namespace sys
