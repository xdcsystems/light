// SPDX-License-Identifier: MIT
// externals/biocore/src/retina_temporal_diff.cpp
// 3-frame moving average (50 Hz EU flicker notch at 30 FPS) + slow background EMA temporal-diff filter.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "biocore/retina_temporal_diff.hpp"

#include "biocore/basal_ganglia.hpp"
#include "biocore/retina_y8.hpp"

namespace biocore
{
    namespace
    {
        constexpr bool is_motor_slice_neuron( const uint32_t idx ) noexcept
        {
            return ( idx >= kBgMotorSliceBegin ) && ( idx < kBgMotorSliceEnd );
        }

        constexpr bool is_valid_geometry( const RetinaGeometry& geo, const uint32_t active_neurons ) noexcept
        {
            if ( !geo.enabled || ( active_neurons == 0u ) )
            {
                return false;
            }
            if ( ( geo.cell_w < kRetinaPatch ) || ( geo.cell_h < kRetinaPatch ) || ( geo.stride_bytes < geo.width ) )
            {
                return false;
            }
            if ( ( ( static_cast<uint64_t>( geo.off_x ) + kRetinaPatch ) > geo.cell_w ) ||
                 ( ( static_cast<uint64_t>( geo.off_y ) + kRetinaPatch ) > geo.cell_h ) )
            {
                return false;
            }
            const uint32_t max_col = std::min( active_neurons - 1u, kRetinaGridX - 1u );
            const uint32_t max_row = ( active_neurons - 1u ) / kRetinaGridX;
            const uint64_t req_w = ( static_cast<uint64_t>( max_col ) * geo.cell_w ) + geo.off_x + kRetinaPatch;
            const uint64_t req_h = ( static_cast<uint64_t>( max_row ) * geo.cell_h ) + geo.off_y + kRetinaPatch;
            const uint64_t req_bytes = static_cast<uint64_t>( geo.stride_bytes ) * geo.height;
            return ( req_w <= geo.width ) && ( req_h <= geo.height ) && ( geo.min_bytes >= req_bytes );
        }
    }  // namespace

    Status RetinaTemporalDiff::init( const uint32_t active_neurons, const RetinaTemporalDiffConfig& cfg ) noexcept
    {
        if ( ( active_neurons == 0u ) || ( active_neurons > kRetinaTemporalMaxNeurons ) )
        {
            return make_status( Errc::Invalid, "RetinaTemporalDiff::init: active_neurons out of range" );
        }
        const bool alpha_ok = std::isfinite( cfg.bg_alpha ) && ( cfg.bg_alpha > 0.0f ) && ( cfg.bg_alpha <= 1.0f );
        const bool floor_ok = std::isfinite( cfg.noise_floor_na ) && ( cfg.noise_floor_na >= 0.0f );
        const bool gain_ok = std::isfinite( cfg.diff_gain ) && ( cfg.diff_gain > 0.0f );
        if ( !alpha_ok || !floor_ok || !gain_ok )
        {
            return make_status( Errc::Invalid, "RetinaTemporalDiff::init: non-finite or out-of-range config" );
        }

        cfg_ = cfg;
        active_neurons_ = active_neurons;
        reset_history();
        initialized_ = true;
        return {};
    }

    void RetinaTemporalDiff::reset_history() noexcept
    {
        for ( auto& slot : ring_ )
        {
            slot.fill( 0.0f );
        }
        bg_.fill( 0.0f );
        ring_idx_ = 0u;
        frame_count_ = 0uLL;
    }

    Status RetinaTemporalDiff::process_frame( const uint8_t* const y8,
                                              const RetinaGeometry& geo,
                                              const uint32_t active_neurons,
                                              float* const out_na ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "RetinaTemporalDiff::process_frame: not initialized" );
        }
        if ( ( y8 == nullptr ) || ( out_na == nullptr ) || ( active_neurons != active_neurons_ ) )
        {
            return make_status( Errc::Invalid, "RetinaTemporalDiff::process_frame: invalid arguments" );
        }
        if ( !is_valid_geometry( geo, active_neurons_ ) )
        {
            return make_status( Errc::Invalid, "RetinaTemporalDiff::process_frame: invalid retina geometry" );
        }

        std::array<float, kRetinaTemporalMaxNeurons> raw_cur {};
        compute_retina_currents( y8, geo, active_neurons_, raw_cur.data() );

        const uint32_t slot = ring_idx_;
        std::copy_n( raw_cur.data(), active_neurons_, ring_[slot].data() );
        ring_idx_ = ( slot + 1u ) % kRetinaNotchWindowFrames;
        ++frame_count_;

        if ( frame_count_ < kRetinaNotchWindowFrames )
        {
            std::fill_n( out_na, active_neurons_, 0.0f );
            return {};
        }

        constexpr float inv_three = 1.0f / 3.0f;
        const bool is_settle_frame = ( frame_count_ == kRetinaNotchWindowFrames );
        const float alpha = cfg_.bg_alpha;
        const float one_minus_alpha = 1.0f - alpha;

        for ( uint32_t i = 0u; i < active_neurons_; ++i )
        {
            if ( is_motor_slice_neuron( i ) )
            {
                bg_[i] = 0.0f;
                out_na[i] = 0.0f;
                continue;
            }
            const float clean = ( ring_[0][i] + ring_[1][i] + ring_[2][i] ) * inv_three;
            if ( is_settle_frame )
            {
                bg_[i] = clean;
                out_na[i] = 0.0f;
                continue;
            }
            const float delta = std::fabs( clean - bg_[i] );
            const float above = std::max( 0.0f, delta - cfg_.noise_floor_na );
            out_na[i] = std::clamp( above * cfg_.diff_gain, 0.0f, kRetinaMaxCurrentNa );
            bg_[i] = ( one_minus_alpha * bg_[i] ) + ( alpha * clean );
        }
        return {};
    }
}  // namespace biocore
