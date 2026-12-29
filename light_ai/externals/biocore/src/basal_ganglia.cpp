// SPDX-License-Identifier: MIT
// externals/biocore/src/basal_ganglia.cpp

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#include "biocore/basal_ganglia.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        namespace
        {
            constexpr double kSbfTwoPi = 6.28318530717958647692;
            constexpr std::array<double, kSbfOscillatorCount> kSbfFreqHz = {
                4.0, 5.1, 6.3, 7.7, 9.2, 11.0, 13.1, 15.7
            };

            void recompute_bg_outputs( BgState& st ) noexcept
            {
                std::copy_n( st.no_go.begin(), kBgChannelCount, st.stn_gpe.begin() );
                const double sum_go = std::accumulate( st.go.begin(), st.go.end(), 0.0 );
                const double sum_no_go = std::accumulate( st.no_go.begin(), st.no_go.end(), 0.0 );
                const double n = static_cast<double>( kBgChannelCount );
                st.stn_gpe[kBgStnGlobalSlot] = kBgStnGain * ( sum_no_go / n );
                st.stn_gpe[kBgMeanGoSlot] = sum_go / n;
                const double stn_global = st.stn_gpe[kBgStnGlobalSlot];
                std::transform( st.go.begin(), st.go.end(), st.stn_gpe.begin(), st.gpi.begin(),
                                [stn_global]( const double go, const double gpe ) noexcept {
                                    return go - gpe - stn_global;
                                } );
            }

            bool has_valid_eligibility_inputs( const BgState& st,
                                               const std::array<double, kBgChannelCount>& eligibility,
                                               const double rpe ) noexcept
            {
                if ( !std::isfinite( rpe ) )
                {
                    return false;
                }
                const auto is_finite_double = []( const double v ) noexcept { return std::isfinite( v ); };
                const auto is_valid_elig = []( const double e ) noexcept { return std::isfinite( e ) && e >= 0.0; };
                return std::all_of( eligibility.begin(), eligibility.end(), is_valid_elig ) &&
                       std::all_of( st.go.begin(), st.go.end(), is_finite_double ) &&
                       std::all_of( st.no_go.begin(), st.no_go.end(), is_finite_double );
            }

            double compute_sbf_coincidence( const std::array<double, kSbfOscillatorCount>& phase,
                                            const std::array<double, kSbfOscillatorCount>& target_phase ) noexcept
            {
                double sum = 0.0;
                for ( std::size_t k = 0u; k < kSbfOscillatorCount; ++k )
                {
                    sum += std::cos( kSbfTwoPi * ( phase[k] - target_phase[k] ) );
                }
                const double norm = 0.5 * ( 1.0 + ( sum / static_cast<double>( kSbfOscillatorCount ) ) );
                return std::clamp( norm, 0.0, 1.0 );
            }

            bool is_sbf_state_finite( const SbfTimingState& sbf ) noexcept
            {
                const auto is_fin = []( const double v ) noexcept { return std::isfinite( v ); };
                return std::all_of( sbf.phase.begin(), sbf.phase.end(), is_fin ) &&
                       std::all_of( sbf.target_phase.begin(), sbf.target_phase.end(), is_fin ) &&
                       std::isfinite( sbf.elapsed_ms ) && ( sbf.elapsed_ms >= 0.0 ) &&
                       std::isfinite( sbf.target_ms ) && ( sbf.target_ms >= kSbfMinTargetMs ) &&
                       std::isfinite( sbf.coincidence_threshold ) && ( sbf.coincidence_threshold > 0.0 ) &&
                       ( sbf.coincidence_threshold <= 1.0 );
            }

            bool validate_arbiter_inputs( const BgArbiterConfig& cfg,
                                          const BgArbiterInput& in,
                                          const BgState& st,
                                          const SbfTimingState& sbf ) noexcept
            {
                const bool cfg_ok =
                    std::isfinite( cfg.acc_stn_brake_threshold ) && ( cfg.acc_stn_brake_threshold > 0.0 ) &&
                    ( cfg.acc_stn_brake_threshold <= 1.0 ) && std::isfinite( cfg.pace_rpe_cap ) &&
                    ( cfg.pace_rpe_cap >= 0.0 ) && ( cfg.pace_rpe_cap <= 1.0 ) &&
                    std::isfinite( cfg.pace_max_elig_when_other_active ) &&
                    ( cfg.pace_max_elig_when_other_active >= 0.0 ) && ( cfg.pace_max_elig_when_other_active <= 1.0 ) &&
                    std::isfinite( cfg.pace_gpi_boost_gain ) && ( cfg.pace_gpi_boost_gain >= 0.0 ) &&
                    ( cfg.pace_gpi_boost_gain <= 0.5 ) && std::isfinite( cfg.pbwm_clear_nogo_threshold ) &&
                    ( cfg.pbwm_clear_nogo_threshold > 0.0 ) && ( cfg.pbwm_clear_nogo_threshold <= 1.0 );
                const bool in_ok =
                    has_valid_eligibility_inputs( st, in.eligibility, in.rpe ) && std::isfinite( st.theta_go ) &&
                    std::isfinite( st.conflict_threshold ) && std::isfinite( in.acc_conflict ) &&
                    ( in.acc_conflict >= 0.0 ) && ( in.acc_conflict <= 1.0 ) &&
                    std::isfinite( in.pace_curiosity_drive ) && ( in.pace_curiosity_drive >= 0.0 ) &&
                    ( in.pace_curiosity_drive <= 1.0 ) && std::isfinite( in.dt_ms ) && ( in.dt_ms > 0.0 ) &&
                    ( in.dt_ms <= kSbfMaxStepDtMs );
                const bool sbf_ok = !sbf.armed || is_sbf_state_finite( sbf );
                return cfg_ok && in_ok && sbf_ok;
            }

            bool has_non_pace_eligibility( const std::array<double, kBgChannelCount>& eligibility ) noexcept
            {
                for ( std::size_t i = 0u; i < kBgChPaceCuriosity; ++i )
                {
                    if ( eligibility[i] > 0.0 )
                    {
                        return true;
                    }
                }
                return false;
            }

            bool has_multi_channel_conflict( const BgState& st ) noexcept
            {
                if ( !std::isfinite( st.conflict_threshold ) )
                {
                    return true;
                }
                const double threshold = st.conflict_threshold;
                const auto over = std::count_if( st.go.begin(), st.go.end(), [threshold]( const double go ) noexcept {
                    return std::isfinite( go ) && ( go > threshold );
                } );
                return over >= 2;
            }

            BgPbwmGateMode resolve_pbwm_mode( const BgState& st,
                                              const bool stn_brake_fired,
                                              const double clear_nogo_threshold ) noexcept
            {
                if ( !stn_brake_fired && ( st.gpi[kBgChPbwmWm] > 0.0 ) && ( st.go[kBgChPbwmWm] > st.theta_go ) )
                {
                    return BgPbwmGateMode::kUpdate;
                }
                if ( st.no_go[kBgChPbwmWm] >= clear_nogo_threshold )
                {
                    return BgPbwmGateMode::kClear;
                }
                return BgPbwmGateMode::kMaintain;
            }

            bool apply_pace_isolation( const BgArbiterConfig& cfg,
                                       const bool other_active,
                                       std::array<double, kBgChannelCount>& eff_elig,
                                       double& eff_rpe ) noexcept
            {
                if ( !( eff_elig[kBgChPaceCuriosity] > 0.0 ) )
                {
                    return false;
                }
                bool clamped = false;
                if ( other_active && ( eff_elig[kBgChPaceCuriosity] > cfg.pace_max_elig_when_other_active ) )
                {
                    eff_elig[kBgChPaceCuriosity] = cfg.pace_max_elig_when_other_active;
                    clamped = true;
                }
                if ( !other_active )
                {
                    const double capped = std::clamp( eff_rpe, -cfg.pace_rpe_cap, cfg.pace_rpe_cap );
                    if ( capped != eff_rpe )
                    {
                        eff_rpe = capped;
                        clamped = true;
                    }
                }
                return clamped;
            }
        }  // namespace

        double compute_rpe( const double expected, const double received ) noexcept
        {
            if ( !std::isfinite( expected ) || !std::isfinite( received ) )
            {
                return 0.0;
            }
            const double raw = received - expected;
            return std::clamp( raw, -1.0, 1.0 );
        }

        void bg_update( BgState& st, const double rpe ) noexcept
        {
            st.rpe = std::isfinite( rpe ) ? std::clamp( rpe, -1.0, 1.0 ) : 0.0;
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double go = std::isfinite( st.go[i] ) ? st.go[i] : 0.0;
                const double no_go = std::isfinite( st.no_go[i] ) ? st.no_go[i] : 0.0;
                st.go[i] = std::clamp( go + ( kBgRpeLearnRate * st.rpe ), 0.0, 1.0 );
                st.no_go[i] = std::clamp( no_go - ( kBgRpeLearnRate * st.rpe ), 0.0, 1.0 );
            }
            recompute_bg_outputs( st );
        }

        void bg_update_eligible( BgState& st,
                                 const std::array<double, kBgChannelCount>& eligibility,
                                 const double rpe ) noexcept
        {
            if ( !has_valid_eligibility_inputs( st, eligibility, rpe ) )
            {
                return;
            }
            const double sanitized_rpe = std::clamp( rpe, -1.0, 1.0 );
            st.rpe = sanitized_rpe;
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double e_i = std::clamp( eligibility[i], 0.0, 1.0 );
                const double delta = kBgRpeLearnRate * sanitized_rpe * e_i;
                st.go[i] = std::clamp( st.go[i] + delta, 0.0, 1.0 );
                st.no_go[i] = std::clamp( st.no_go[i] - delta, 0.0, 1.0 );
            }
            recompute_bg_outputs( st );
        }

        void bg_update_channel( BgState& st, const std::size_t channel, const double rpe ) noexcept
        {
            if ( channel >= kBgChannelCount )
            {
                return;
            }
            std::array<double, kBgChannelCount> eligibility {};
            eligibility[channel] = 1.0;
            bg_update_eligible( st, eligibility, rpe );
        }

        core::BgActionDirective select_action( const BgState& st ) noexcept
        {
            // Non-finite control input: fail-safe to kQuietWatch (no action without a valid threshold / RPE).
            if ( !std::isfinite( st.theta_go ) || !std::isfinite( st.rpe ) )
            {
                return core::BgActionDirective::kQuietWatch;
            }
            double best = -std::numeric_limits<double>::infinity();
            std::size_t best_idx = kBgChannelCount;
            // Every channel is evaluated: an inhibited channel (gpi <= 0) is skipped, never a reason to stop.
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                const double v = st.go[i];
                const double g = st.gpi[i];
                const bool eligible = std::isfinite( v ) && v > st.theta_go && std::isfinite( g ) && g > 0.0;
                if ( eligible && v > best )
                {
                    best = v;
                    best_idx = i;
                }
            }
            if ( best_idx == kBgChannelCount )
            {
                return core::BgActionDirective::kQuietWatch;
            }
            // Channel i -> enumerator (kChannel0 + i) by construction of the enum.
            return static_cast<core::BgActionDirective>(
                static_cast<uint8_t>( core::BgActionDirective::kChannel0 ) + static_cast<uint8_t>( best_idx ) );
        }

        void apply_stn_gpe_conflict_brake( BgState& st ) noexcept
        {
            if ( !has_multi_channel_conflict( st ) )
            {
                return;
            }
            // Deterministic in-place brake: zero every GPi disinhibition slot.
            st.gpi.fill( 0.0 );
        }

        void mark_structural_lock( std::array<uint64_t, 256>& syn_structural_lock,
                                   const uint16_t* const bg_synapse_indices,
                                   const std::size_t n ) noexcept
        {
            if ( bg_synapse_indices == nullptr )
            {
                return;
            }
            constexpr std::size_t k_total_bits = 256u * 64u;
            for ( std::size_t i = 0u; i < n; ++i )
            {
                const std::size_t bit = static_cast<std::size_t>( bg_synapse_indices[i] );
                if ( bit >= k_total_bits )
                {
                    continue;
                }
                const std::size_t word = bit >> 6u;
                const std::size_t slot = bit & 63u;
                syn_structural_lock[word] |= ( static_cast<uint64_t>( 1u ) << slot );
            }
        }

        void sbf_reset( SbfTimingState& sbf ) noexcept
        {
            sbf = SbfTimingState {};
        }

        Status sbf_arm( SbfTimingState& sbf, const double target_ms, const double coincidence_threshold ) noexcept
        {
            const bool valid = std::isfinite( target_ms ) && ( target_ms >= kSbfMinTargetMs ) &&
                               ( target_ms <= kSbfMaxTargetMs ) && std::isfinite( coincidence_threshold ) &&
                               ( coincidence_threshold > 0.0 ) && ( coincidence_threshold <= 1.0 );
            if ( !valid )
            {
                return make_status( Errc::Invalid, "sbf_arm: invalid target_ms or coincidence_threshold" );
            }
            SbfTimingState next {};
            next.target_ms = target_ms;
            next.coincidence_threshold = coincidence_threshold;
            next.armed = true;
            const double target_sec = target_ms * 1.0e-3;
            for ( std::size_t k = 0u; k < kSbfOscillatorCount; ++k )
            {
                const double cycles = kSbfFreqHz[k] * target_sec;
                next.target_phase[k] = cycles - std::floor( cycles );
            }
            next.coincidence = compute_sbf_coincidence( next.phase, next.target_phase );
            sbf = next;
            return Status {};
        }

        Status sbf_step( SbfTimingState& sbf, const double dt_ms ) noexcept
        {
            if ( !std::isfinite( dt_ms ) || ( dt_ms <= 0.0 ) || ( dt_ms > kSbfMaxStepDtMs ) )
            {
                return make_status( Errc::Invalid, "sbf_step: dt_ms must be finite and in (0, 1000]" );
            }
            if ( !sbf.armed )
            {
                return Status {};
            }
            if ( !is_sbf_state_finite( sbf ) )
            {
                return make_status( Errc::Invalid, "sbf_step: non-finite SBF state" );
            }
            const double dt_sec = dt_ms * 1.0e-3;
            for ( std::size_t k = 0u; k < kSbfOscillatorCount; ++k )
            {
                const double next_phase = sbf.phase[k] + ( kSbfFreqHz[k] * dt_sec );
                sbf.phase[k] = next_phase - std::floor( next_phase );
            }
            sbf.elapsed_ms += dt_ms;
            sbf.coincidence = compute_sbf_coincidence( sbf.phase, sbf.target_phase );
            // 0.75 * target_ms floor prevents early firing for short intervals near kSbfMinTargetMs (max freq 15.7 Hz).
            sbf.interval_ready =
                ( sbf.coincidence >= sbf.coincidence_threshold ) && ( sbf.elapsed_ms >= ( 0.75 * sbf.target_ms ) );
            return Status {};
        }

        void bg_starvation_telemetry_reset( BgStarvationTelemetry& telemetry ) noexcept
        {
            telemetry.starvation_ticks.fill( 0u );
            telemetry.max_starvation_ticks.fill( 0u );
        }

        void bg_starvation_telemetry_update( const BgArbiterStepResult& result,
                                             BgStarvationTelemetry& telemetry ) noexcept
        {
            const uint8_t raw = static_cast<uint8_t>( result.directive );
            const uint8_t ch0 = static_cast<uint8_t>( core::BgActionDirective::kChannel0 );
            const bool has_winner = ( raw >= ch0 ) && ( static_cast<std::size_t>( raw - ch0 ) < kBgChannelCount );
            const std::size_t winner = has_winner ? static_cast<std::size_t>( raw - ch0 ) : kBgChannelCount;
            constexpr uint32_t max_ticks = std::numeric_limits<uint32_t>::max();
            for ( std::size_t i = 0u; i < kBgChannelCount; ++i )
            {
                if ( has_winner && ( i == winner ) )
                {
                    telemetry.starvation_ticks[i] = 0u;
                    continue;
                }
                if ( telemetry.starvation_ticks[i] < max_ticks )
                {
                    ++telemetry.starvation_ticks[i];
                }
                if ( telemetry.starvation_ticks[i] > telemetry.max_starvation_ticks[i] )
                {
                    telemetry.max_starvation_ticks[i] = telemetry.starvation_ticks[i];
                }
            }
        }

        Status bg_cognitive_arbiter_step( const BgArbiterConfig& cfg,
                                          const BgArbiterInput& in,
                                          BgState& st,
                                          SbfTimingState& sbf,
                                          BgArbiterStepResult& out,
                                          BgStarvationTelemetry* const out_starvation ) noexcept
        {
            if ( !validate_arbiter_inputs( cfg, in, st, sbf ) )
            {
                return make_status( Errc::Invalid, "bg_cognitive_arbiter_step: invalid or non-finite input/state" );
            }

            BgState next_st = st;
            SbfTimingState next_sbf = sbf;

            // Stage 1: bg_update_eligible with PACE Ch 4 dopamine-hijack isolation.
            const bool other_active = has_non_pace_eligibility( in.eligibility );
            std::array<double, kBgChannelCount> eff_elig = in.eligibility;
            double eff_rpe = std::clamp( in.rpe, -1.0, 1.0 );
            const bool pace_isolated = apply_pace_isolation( cfg, other_active, eff_elig, eff_rpe );
            bg_update_eligible( next_st, eff_elig, eff_rpe );

            // Stage 2: hyperdirect STN brake (multi-channel conflict + ACC_CON conflict).
            const bool multi_brake = has_multi_channel_conflict( next_st );
            apply_stn_gpe_conflict_brake( next_st );
            const bool acc_brake = ( in.acc_conflict >= cfg.acc_stn_brake_threshold );
            if ( acc_brake )
            {
                next_st.gpi.fill( 0.0 );
            }
            const bool stn_brake_fired = multi_brake || acc_brake;

            // Stage 3: BgCognitiveArbiter channel arbitration (strictly subordinate to STN brake).
            if ( !stn_brake_fired )
            {
                if ( in.speech_inhibit )
                {
                    next_st.gpi[kBgChSpeechGate] = 0.0;
                }
                if ( !in.task_switch_requested && ( in.acc_conflict > 0.0 ) )
                {
                    next_st.gpi[kBgChTaskSwitch] = std::fmin( next_st.gpi[kBgChTaskSwitch], 0.0 );
                }
                if ( ( in.pace_curiosity_drive > 0.0 ) && !other_active )
                {
                    const double boost = cfg.pace_gpi_boost_gain * in.pace_curiosity_drive;
                    next_st.gpi[kBgChPaceCuriosity] = std::fmin( 1.0, next_st.gpi[kBgChPaceCuriosity] + boost );
                }
            }
            const BgPbwmGateMode pbwm_mode = resolve_pbwm_mode( next_st, stn_brake_fired, cfg.pbwm_clear_nogo_threshold );

            // Stage 4: select_action.
            const core::BgActionDirective directive = select_action( next_st );

            // Stage 5: Striatal Beat Frequency (SBF) timing advance.
            const Status sbf_st = sbf_step( next_sbf, in.dt_ms );
            if ( !sbf_st.ok() )
            {
                return sbf_st;
            }

            BgArbiterStepResult next_out {};
            next_out.directive = directive;
            next_out.pbwm_mode = pbwm_mode;
            next_out.stn_brake_fired = stn_brake_fired;
            next_out.acc_conflict_brake_fired = acc_brake;
            next_out.pace_isolated = pace_isolated;
            next_out.speech_disinhibited = !stn_brake_fired && ( next_st.go[kBgChSpeechGate] > next_st.theta_go ) &&
                                           ( next_st.gpi[kBgChSpeechGate] > 0.0 );
            next_out.sbf_coincidence = next_sbf.coincidence;
            next_out.sbf_elapsed_ms = next_sbf.elapsed_ms;
            next_out.sbf_interval_ready = next_sbf.interval_ready;
            st = next_st;
            sbf = next_sbf;
            out = next_out;
            if ( out_starvation != nullptr )
            {
                bg_starvation_telemetry_update( next_out, *out_starvation );
            }
            return Status {};
        }

        void intent_readout_reset( IntentReadoutHotState& state ) noexcept
        {
            state.activity.fill( 0.0f );
            state.trace.fill( 0.0f );
            state.flags.fill( 0u );
            for ( uint16_t i = 0u; i < static_cast<uint16_t>( kIntentReadoutNodes ); ++i )
            {
                state.intent_class[i] = i;
            }
        }

        Status intent_readout_step( IntentReadoutHotState& state,
                                    const uint32_t* const vlpfc_spikes,
                                    const std::size_t vlpfc_spike_count,
                                    const uint32_t vlpfc_neurons,
                                    const std::array<float, kIntentReadoutT0SliceLen>& t0_vlpfc_slice_activity,
                                    const bool bg_speech_disinhibited,
                                    const bool stn_brake_fired,
                                    const float decay,
                                    IntentReadoutOutput& out ) noexcept
        {
            const auto is_fin_f = []( const float v ) noexcept { return std::isfinite( v ); };
            const auto is_non_neg_fin_f = []( const float v ) noexcept { return std::isfinite( v ) && ( v >= 0.0f ); };
            const bool args_ok = ( vlpfc_neurons > 0u ) && ( ( vlpfc_spike_count == 0u ) || ( vlpfc_spikes != nullptr ) ) &&
                                 std::isfinite( decay ) && ( decay > 0.0f ) && ( decay < 1.0f ) &&
                                 std::all_of( t0_vlpfc_slice_activity.begin(), t0_vlpfc_slice_activity.end(), is_fin_f ) &&
                                 std::all_of( state.activity.begin(), state.activity.end(), is_non_neg_fin_f ) &&
                                 std::all_of( state.trace.begin(), state.trace.end(), is_fin_f );
            if ( !args_ok )
            {
                return make_status( Errc::Invalid, "intent_readout_step: invalid or non-finite inputs" );
            }

            std::array<float, kIntentReadoutNodes> next_act {};
            for ( std::size_t i = 0u; i < kIntentReadoutNodes; ++i )
            {
                const float slice_drive = std::fmax( 0.0f, t0_vlpfc_slice_activity[i & 3u] );
                next_act[i] = ( state.activity[i] * decay ) + ( 0.25f * slice_drive );
            }
            for ( std::size_t s = 0u; s < vlpfc_spike_count; ++s )
            {
                const uint32_t id = vlpfc_spikes[s];
                if ( id < vlpfc_neurons )
                {
                    next_act[id % kIntentReadoutNodes] += 1.0f;
                }
            }

            float sum_act = 0.0f;
            float best_act = -1.0f;
            uint16_t best_node = 0u;
            for ( std::size_t i = 0u; i < kIntentReadoutNodes; ++i )
            {
                if ( !std::isfinite( next_act[i] ) )
                {
                    return make_status( Errc::Invalid, "intent_readout_step: activity overflow" );
                }
                sum_act += next_act[i];
                if ( !std::isfinite( sum_act ) )
                {
                    return make_status( Errc::Invalid, "intent_readout_step: sum overflow" );
                }
                if ( next_act[i] > best_act )
                {
                    best_act = next_act[i];
                    best_node = static_cast<uint16_t>( i );
                }
            }

            state.activity = next_act;
            for ( std::size_t i = 0u; i < kIntentReadoutNodes; ++i )
            {
                state.trace[i] = ( state.trace[i] * decay ) + ( ( 1.0f - decay ) * state.activity[i] );
            }
            const float conf = ( sum_act > 0.0f ) ? std::clamp( best_act / sum_act, 0.0f, 1.0f ) : 0.0f;
            out.top_node = best_node;
            out.top_intent_class = state.intent_class[best_node];
            out.confidence = conf;
            out.speech_ready = bg_speech_disinhibited && !stn_brake_fired && ( conf > 0.0f );
            return Status {};
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    void basal_ganglia_one_flavour_per_binary() noexcept {}
}  // namespace biocore
