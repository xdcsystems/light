// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>

#include "guard_rules.hpp"

namespace light_ai::guard
{
    namespace
    {
        constexpr uint64_t kNsPerMs = 1000000ULL;

        enum class TelemetryTickStatus : uint8_t
        {
            ReadyToEvaluate = 0u,
            HoldWithoutSnapEval = 1u,
            LatchedStop = 2u,
        };

        uint64_t safe_elapsed_ns( const uint64_t now_ns, const uint64_t then_ns ) noexcept
        {
            if ( now_ns >= then_ns )
            {
                return now_ns - then_ns;
            }
            return 0ULL;
        }

        GuardDecision make_decision( const GuardEvalState& state ) noexcept
        {
            GuardDecision dec {};
            dec.state = state.state;
            dec.latched = state.latched;
            dec.reason = state.reason;
            dec.observed_value = state.observed_value;
            dec.limit_value = state.limit_value;
            dec.stop_mono_ns = state.stop_mono_ns;
            return dec;
        }

        void latch_stop( GuardEvalState& state,
                         const ipc::GuardStopReason reason,
                         const double observed,
                         const double limit,
                         const uint64_t now_mono_ns ) noexcept
        {
            state.state = ipc::GuardState::Stop;
            state.latched = true;
            state.reason = reason;
            state.observed_value = observed;
            state.limit_value = limit;
            state.stop_mono_ns = now_mono_ns;
        }

        bool bump_confirm( GuardEvalState& state,
                           const ipc::GuardStopReason reason,
                           const uint32_t required,
                           const uint64_t sample_id ) noexcept
        {
            const uint32_t idx = static_cast<uint32_t>( reason );
            if ( idx >= kGuardReasonCount )
            {
                return true;
            }
            const uint32_t req = ( required == 0u ) ? 1u : required;
            if ( !state.confirm_sample_seen[idx] || state.last_confirm_sample_id[idx] != sample_id )
            {
                state.confirm_sample_seen[idx] = true;
                state.last_confirm_sample_id[idx] = sample_id;
                if ( state.confirm_counts[idx] < req )
                {
                    ++state.confirm_counts[idx];
                }
            }
            return state.confirm_counts[idx] >= req;
        }

        void clear_confirm( GuardEvalState& state, const ipc::GuardStopReason reason ) noexcept
        {
            const uint32_t idx = static_cast<uint32_t>( reason );
            if ( idx < kGuardReasonCount )
            {
                state.confirm_counts[idx] = 0u;
                state.last_confirm_sample_id[idx] = 0ULL;
                state.confirm_sample_seen[idx] = false;
            }
        }

        bool snapshot_header_valid( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            if ( snap.abi_magic != ipc::kTelemetryMagic || snap.abi_version != ipc::kTelemetryAbiVersion )
            {
                return false;
            }
            return ( snap.seq & 1u ) == 0u;
        }

        bool has_required_ext_flags( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            const uint32_t req = ipc::kTelemExtTraining | ipc::kTelemExtInvariants;
            return ( snap.ext_flags & req ) == req;
        }

        bool weights_published( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            return ( snap.w_curr_fnv1a != 0ULL ) && ( snap.w_max != 0.0f );
        }

        // No reason given: operator command. Outside the frozen 1..17 range: corridor code, never an unknown value.
        ipc::GuardStopReason sanitize_external_reason( const ipc::GuardStopReason reason ) noexcept
        {
            if ( reason == ipc::GuardStopReason::None )
            {
                return ipc::GuardStopReason::OperatorCommand;
            }
            const bool in_range = static_cast<uint32_t>( reason ) < kGuardReasonCount;
            return in_range ? reason : ipc::GuardStopReason::CorridorOther;
        }

        bool check_external_and_lifecycle( const GuardTickInput& input, GuardEvalState& state ) noexcept
        {
            if ( input.external_stop )
            {
                latch_stop( state,
                            sanitize_external_reason( input.external_reason ),
                            input.external_observed,
                            input.external_limit,
                            input.now_mono_ns );
                return true;
            }
            if ( !input.core_alive )
            {
                latch_stop( state, ipc::GuardStopReason::ProcessExited, 0.0, 1.0, input.now_mono_ns );
                return true;
            }
            if ( input.sensors.slot_tampered )
            {
                latch_stop( state, ipc::GuardStopReason::DiskWriteOrHash, 1.0, 0.0, input.now_mono_ns );
                return true;
            }
            return false;
        }

        // Caller-reported one-shot faults do not depend on snapshot freshness: evaluated before the telemetry
        // checks so a pulse during Arming or a missed telemetry read is never lost.
        bool check_reported_faults( const GuardTickInput& input, GuardEvalState& state ) noexcept
        {
            if ( input.dose_mismatch )
            {
                latch_stop( state,
                            ipc::GuardStopReason::DoseMismatch,
                            input.dose_observed,
                            input.dose_limit,
                            input.now_mono_ns );
                return true;
            }
            if ( input.corridor_other_fault )
            {
                latch_stop( state,
                            ipc::GuardStopReason::CorridorOther,
                            input.corridor_observed,
                            input.corridor_limit,
                            input.now_mono_ns );
                return true;
            }
            return false;
        }

        bool check_sensors_availability_and_temp( const GuardLimits& limits,
                                                  const GuardTickInput& input,
                                                  GuardEvalState& state ) noexcept
        {
            const GuardSensorSample& s = input.sensors;
            if ( !s.thermal_ok || !s.meminfo_ok || !s.cgroup_ok || !s.slot_check_ok || !std::isfinite( s.max_temp_c ) )
            {
                latch_stop( state, ipc::GuardStopReason::SensorUnavailable, 0.0, 1.0, input.now_mono_ns );
                return true;
            }
            if ( s.max_temp_c >= limits.temp_max_c )
            {
                if ( bump_confirm( state, ipc::GuardStopReason::Temperature, limits.temp_confirm_samples, s.sample_seq ) )
                {
                    latch_stop( state,
                                ipc::GuardStopReason::Temperature,
                                static_cast<double>( s.max_temp_c ),
                                static_cast<double>( limits.temp_max_c ),
                                input.now_mono_ns );
                    return true;
                }
                return false;
            }
            clear_confirm( state, ipc::GuardStopReason::Temperature );
            return false;
        }

        bool check_memory_and_oom( const GuardLimits& limits,
                                   const GuardTickInput& input,
                                   GuardEvalState& state ) noexcept
        {
            const GuardSensorSample& s = input.sensors;
            if ( s.cgroup_oom_delta > 0ULL || s.cgroup_oom_kill_delta > 0ULL )
            {
                const uint64_t oom_events = s.cgroup_oom_delta + s.cgroup_oom_kill_delta;
                latch_stop( state,
                            ipc::GuardStopReason::MemoryOrOom,
                            static_cast<double>( oom_events ),
                            0.0,
                            input.now_mono_ns );
                return true;
            }
            const uint32_t cgroup_cap =
                input.post_300k_profile ? limits.cgroup_mem_max_300k_kib : limits.cgroup_mem_max_kib;
            const bool low_avail = s.mem_available_kib < limits.mem_available_min_kib;
            const bool low_cma = s.cma_free_kib < limits.cma_free_min_kib;
            const bool high_cg = s.cgroup_mem_kib > cgroup_cap;
            if ( !low_avail && !low_cma && !high_cg )
            {
                clear_confirm( state, ipc::GuardStopReason::MemoryOrOom );
                return false;
            }
            if ( !bump_confirm( state, ipc::GuardStopReason::MemoryOrOom, limits.mem_confirm_samples, s.sample_seq ) )
            {
                return false;
            }
            double obs = static_cast<double>( s.cgroup_mem_kib );
            double lim = static_cast<double>( cgroup_cap );
            if ( low_cma )
            {
                obs = static_cast<double>( s.cma_free_kib );
                lim = static_cast<double>( limits.cma_free_min_kib );
            }
            if ( low_avail )
            {
                obs = static_cast<double>( s.mem_available_kib );
                lim = static_cast<double>( limits.mem_available_min_kib );
            }
            latch_stop( state, ipc::GuardStopReason::MemoryOrOom, obs, lim, input.now_mono_ns );
            return true;
        }

        bool check_host_heartbeat( const GuardLimits& limits,
                                   const GuardTickInput& input,
                                   GuardEvalState& state ) noexcept
        {
            if ( !input.host_hb_required )
            {
                return false;
            }
            if ( !input.host_hb_seen )
            {
                if ( state.state == ipc::GuardState::Arming )
                {
                    return false;
                }
                latch_stop( state,
                            ipc::GuardStopReason::HostHeartbeatLost,
                            0.0,
                            static_cast<double>( limits.host_heartbeat_timeout_ms ),
                            input.now_mono_ns );
                return true;
            }
            if ( input.last_host_rx_mono_ns > input.now_mono_ns )
            {
                latch_stop( state,
                            ipc::GuardStopReason::HostHeartbeatLost,
                            static_cast<double>( input.last_host_rx_mono_ns - input.now_mono_ns ) /
                                static_cast<double>( kNsPerMs ),
                            static_cast<double>( limits.host_heartbeat_timeout_ms ),
                            input.now_mono_ns );
                return true;
            }
            const uint64_t timeout_ns = limits.host_heartbeat_timeout_ms * kNsPerMs;
            const uint64_t elapsed_ns = safe_elapsed_ns( input.now_mono_ns, input.last_host_rx_mono_ns );
            if ( elapsed_ns > timeout_ns )
            {
                latch_stop( state,
                            ipc::GuardStopReason::HostHeartbeatLost,
                            static_cast<double>( elapsed_ns ) / static_cast<double>( kNsPerMs ),
                            static_cast<double>( limits.host_heartbeat_timeout_ms ),
                            input.now_mono_ns );
                return true;
            }
            return false;
        }

        bool check_ext_flags_and_core_hold( const ipc::TelemetrySnapshotShm& snap,
                                            const uint64_t now_mono_ns,
                                            GuardEvalState& state ) noexcept
        {
            if ( !has_required_ext_flags( snap ) )
            {
                const uint32_t req = ipc::kTelemExtTraining | ipc::kTelemExtInvariants;
                latch_stop( state,
                            ipc::GuardStopReason::CorridorOther,
                            static_cast<double>( snap.ext_flags ),
                            static_cast<double>( req ),
                            now_mono_ns );
                return true;
            }
            if ( snap.safe_hold_reason != 0u || snap.train_state == 2u )
            {
                const bool valid_reason = ( snap.safe_hold_reason >= 1u ) && ( snap.safe_hold_reason <= 17u );
                const ipc::GuardStopReason reason =
                    valid_reason ? static_cast<ipc::GuardStopReason>( snap.safe_hold_reason )
                                 : ipc::GuardStopReason::CorridorOther;
                latch_stop( state,
                            reason,
                            static_cast<double>( snap.safe_hold_reason ),
                            static_cast<double>( snap.train_state ),
                            now_mono_ns );
                return true;
            }
            return false;
        }

        bool check_telemetry_nonfinite_and_invariants( const ipc::TelemetrySnapshotShm& snap,
                                                       const uint64_t now_mono_ns,
                                                       GuardEvalState& state ) noexcept
        {
            if ( snap.nonfinite_mask != 0u )
            {
                latch_stop( state,
                            ipc::GuardStopReason::NonFiniteOrInvariant,
                            static_cast<double>( snap.nonfinite_mask ),
                            0.0,
                            now_mono_ns );
                return true;
            }
            if ( ( snap.ext_flags & ipc::kTelemExtInvariants ) != 0u && snap.inv_flags != 0u )
            {
                latch_stop( state,
                            ipc::GuardStopReason::NonFiniteOrInvariant,
                            static_cast<double>( snap.inv_flags ),
                            0.0,
                            now_mono_ns );
                return true;
            }
            const bool floats_ok =
                std::isfinite( snap.rt_p99_jitter_ms ) && std::isfinite( snap.ion_drift_max ) &&
                std::isfinite( snap.w_min ) && std::isfinite( snap.w_p50 ) && std::isfinite( snap.w_max ) &&
                std::isfinite( snap.w_sat_frac ) && std::isfinite( snap.dw_mean_rel ) &&
                std::isfinite( snap.dw_max_abs ) && std::isfinite( snap.rate_hz_win ) &&
                std::isfinite( snap.silence_bio_sec ) && std::isfinite( snap.high_hz_bio_sec ) &&
                std::isfinite( snap.last_da_applied ) && std::isfinite( snap.biocore_time_scale );
            if ( !floats_ok )
            {
                latch_stop( state, ipc::GuardStopReason::NonFiniteOrInvariant, 1.0, 0.0, now_mono_ns );
                return true;
            }
            // These quantities are non-negative by definition: a negative value is corrupted data, and it would
            // otherwise slip under every upper bound.
            const std::array<float, 8u> non_negative = {
                snap.biocore_time_scale, snap.ion_drift_max, snap.rt_p99_jitter_ms, snap.w_sat_frac,
                snap.dw_max_abs,         snap.rate_hz_win,   snap.silence_bio_sec,  snap.high_hz_bio_sec,
            };
            const float lowest = *std::min_element( non_negative.begin(), non_negative.end() );
            if ( lowest < 0.0f )
            {
                latch_stop( state,
                            ipc::GuardStopReason::NonFiniteOrInvariant,
                            static_cast<double>( lowest ),
                            0.0,
                            now_mono_ns );
                return true;
            }
            return false;
        }

        bool check_ion_and_rates( const GuardLimits& limits,
                                  const ipc::TelemetrySnapshotShm& snap,
                                  const uint64_t now_mono_ns,
                                  GuardEvalState& state ) noexcept
        {
            if ( static_cast<double>( snap.ion_drift_max ) > limits.ion_drift_max )
            {
                latch_stop( state,
                            ipc::GuardStopReason::IonDrift,
                            static_cast<double>( snap.ion_drift_max ),
                            limits.ion_drift_max,
                            now_mono_ns );
                return true;
            }
            if ( snap.silence_bio_sec > limits.silence_bio_sec_max )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Silence,
                            static_cast<double>( snap.silence_bio_sec ),
                            static_cast<double>( limits.silence_bio_sec_max ),
                            now_mono_ns );
                return true;
            }
            if ( snap.high_hz_bio_sec > limits.high_hz_bio_sec_max )
            {
                latch_stop( state,
                            ipc::GuardStopReason::OverExcitation,
                            static_cast<double>( snap.high_hz_bio_sec ),
                            static_cast<double>( limits.high_hz_bio_sec_max ),
                            now_mono_ns );
                return true;
            }
            if ( snap.rate_hz_win > limits.rate_hz_max )
            {
                const bool was_active = state.rate_high_active;
                if ( !was_active )
                {
                    state.rate_high_active = true;
                    state.rate_high_last_ts_mono_ns = snap.ts_mono_ns;
                    state.rate_high_bio_sec = 0.0;
                }
                if ( was_active && snap.ts_mono_ns > state.rate_high_last_ts_mono_ns )
                {
                    const uint64_t dt_ns = snap.ts_mono_ns - state.rate_high_last_ts_mono_ns;
                    // Scale 0 (core fault or thermal freeze): biological time stands still, so nothing accrues.
                    // Negative and non-finite scales were already latched as an invariant violation.
                    state.rate_high_bio_sec +=
                        ( static_cast<double>( dt_ns ) * 1.0e-9 ) * static_cast<double>( snap.biocore_time_scale );
                    state.rate_high_last_ts_mono_ns = snap.ts_mono_ns;
                }
                if ( state.rate_high_bio_sec > static_cast<double>( limits.high_hz_bio_sec_max ) )
                {
                    latch_stop( state,
                                ipc::GuardStopReason::OverExcitation,
                                state.rate_high_bio_sec,
                                static_cast<double>( limits.high_hz_bio_sec_max ),
                                now_mono_ns );
                    return true;
                }
                return false;
            }
            state.rate_high_active = false;
            state.rate_high_last_ts_mono_ns = 0ULL;
            state.rate_high_bio_sec = 0.0;
            return false;
        }

        bool check_weights( const GuardLimits& limits,
                            const ipc::TelemetrySnapshotShm& snap,
                            const uint64_t now_mono_ns,
                            GuardEvalState& state ) noexcept
        {
            if ( snap.w_hot_bytes > limits.w_hot_max_bytes )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Weights,
                            static_cast<double>( snap.w_hot_bytes ),
                            static_cast<double>( limits.w_hot_max_bytes ),
                            now_mono_ns );
                return true;
            }
            // Run is entered only with published weights, so a vanished hash means the producer lost them.
            if ( !weights_published( snap ) )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Weights,
                            0.0,
                            static_cast<double>( limits.w_min_floor ),
                            now_mono_ns );
                return true;
            }
            if ( snap.w_min < limits.w_min_floor )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Weights,
                            static_cast<double>( snap.w_min ),
                            static_cast<double>( limits.w_min_floor ),
                            now_mono_ns );
                return true;
            }
            if ( snap.w_max > limits.w_max_ceil )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Weights,
                            static_cast<double>( snap.w_max ),
                            static_cast<double>( limits.w_max_ceil ),
                            now_mono_ns );
                return true;
            }
            if ( snap.w_sat_frac > limits.w_sat_frac_max )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Weights,
                            static_cast<double>( snap.w_sat_frac ),
                            static_cast<double>( limits.w_sat_frac_max ),
                            now_mono_ns );
                return true;
            }
            if ( snap.dw_max_abs > limits.dw_max_abs_max )
            {
                latch_stop( state,
                            ipc::GuardStopReason::Weights,
                            static_cast<double>( snap.dw_max_abs ),
                            static_cast<double>( limits.dw_max_abs_max ),
                            now_mono_ns );
                return true;
            }
            return false;
        }

        bool check_applied_dose_and_jitter( const GuardLimits& limits,
                                            const GuardTickInput& input,
                                            GuardEvalState& state ) noexcept
        {
            const float abs_da = std::fabs( input.snap.last_da_applied );
            if ( abs_da > limits.da_delta_abs_max )
            {
                latch_stop( state,
                            ipc::GuardStopReason::DoseMismatch,
                            static_cast<double>( abs_da ),
                            static_cast<double>( limits.da_delta_abs_max ),
                            input.now_mono_ns );
                return true;
            }
            if ( input.snap.rt_p99_jitter_ms > limits.rt_p99_jitter_max_ms )
            {
                if ( bump_confirm( state,
                                   ipc::GuardStopReason::Jitter,
                                   limits.jitter_confirm_samples,
                                   static_cast<uint64_t>( input.snap.seq ) ) )
                {
                    latch_stop( state,
                                ipc::GuardStopReason::Jitter,
                                static_cast<double>( input.snap.rt_p99_jitter_ms ),
                                static_cast<double>( limits.rt_p99_jitter_max_ms ),
                                input.now_mono_ns );
                    return true;
                }
            }
            else
            {
                clear_confirm( state, ipc::GuardStopReason::Jitter );
            }
            return false;
        }

        TelemetryTickStatus advance_arming( const GuardLimits& limits,
                                            const GuardTickInput& input,
                                            GuardEvalState& state ) noexcept
        {
            const uint64_t stale_ns = limits.telemetry_stale_ms * kNsPerMs;
            const bool snap_fresh = input.telem_attached && input.telem_read_ok &&
                                    snapshot_header_valid( input.snap ) && ( input.snap.ts_mono_ns > 0ULL ) &&
                                    ( input.snap.ts_mono_ns <= input.now_mono_ns ) &&
                                    ( safe_elapsed_ns( input.now_mono_ns, input.snap.ts_mono_ns ) <= stale_ns );
            const bool ext_ok = snap_fresh && has_required_ext_flags( input.snap );
            if ( ext_ok && ( check_ext_flags_and_core_hold( input.snap, input.now_mono_ns, state ) ||
                             check_telemetry_nonfinite_and_invariants( input.snap, input.now_mono_ns, state ) ) )
            {
                return TelemetryTickStatus::LatchedStop;
            }
            const bool w_ok = ext_ok && weights_published( input.snap );
            const bool hb_ok = !input.host_hb_required || input.host_hb_seen;
            // The deadline is checked first: a snapshot that becomes ready too late must not enter Run.
            const uint64_t arm_elapsed_ns = safe_elapsed_ns( input.now_mono_ns, state.arm_start_mono_ns );
            const uint64_t arm_limit_ns = limits.arming_timeout_ms * kNsPerMs;
            if ( arm_elapsed_ns >= arm_limit_ns )
            {
                const ipc::GuardStopReason arm_reason =
                    ( w_ok && !hb_ok ) ? ipc::GuardStopReason::HostHeartbeatLost : ipc::GuardStopReason::TelemetryStale;
                latch_stop( state,
                            arm_reason,
                            static_cast<double>( arm_elapsed_ns ) / static_cast<double>( kNsPerMs ),
                            static_cast<double>( limits.arming_timeout_ms ),
                            input.now_mono_ns );
                return TelemetryTickStatus::LatchedStop;
            }
            if ( w_ok && hb_ok )
            {
                state.state = ipc::GuardState::Run;
                state.last_telem_seq = input.snap.seq;
                state.last_telem_ts_mono_ns = input.snap.ts_mono_ns;
                state.last_telem_advance_mono_ns = input.now_mono_ns;
                return TelemetryTickStatus::ReadyToEvaluate;
            }
            return TelemetryTickStatus::HoldWithoutSnapEval;
        }

        TelemetryTickStatus check_run_freshness( const GuardLimits& limits,
                                                 const GuardTickInput& input,
                                                 GuardEvalState& state ) noexcept
        {
            const uint64_t stale_ns = limits.telemetry_stale_ms * kNsPerMs;
            if ( !input.telem_attached || !input.telem_read_ok || !snapshot_header_valid( input.snap ) )
            {
                const uint64_t frozen_ns = safe_elapsed_ns( input.now_mono_ns, state.last_telem_advance_mono_ns );
                if ( frozen_ns > stale_ns )
                {
                    latch_stop( state,
                                ipc::GuardStopReason::TelemetryStale,
                                static_cast<double>( frozen_ns ) / static_cast<double>( kNsPerMs ),
                                static_cast<double>( limits.telemetry_stale_ms ),
                                input.now_mono_ns );
                    return TelemetryTickStatus::LatchedStop;
                }
                return TelemetryTickStatus::HoldWithoutSnapEval;
            }
            // B5: BOTH seq and ts_mono_ns must advance.
            if ( input.snap.seq != state.last_telem_seq && input.snap.ts_mono_ns > state.last_telem_ts_mono_ns )
            {
                state.last_telem_seq = input.snap.seq;
                state.last_telem_ts_mono_ns = input.snap.ts_mono_ns;
                state.last_telem_advance_mono_ns = input.now_mono_ns;
            }
            const uint64_t age_ns = safe_elapsed_ns( input.now_mono_ns, input.snap.ts_mono_ns );
            const uint64_t frozen_ns = safe_elapsed_ns( input.now_mono_ns, state.last_telem_advance_mono_ns );
            if ( input.snap.ts_mono_ns > input.now_mono_ns || age_ns > stale_ns || frozen_ns > stale_ns )
            {
                const uint64_t worst_ns = ( age_ns >= frozen_ns ) ? age_ns : frozen_ns;
                latch_stop( state,
                            ipc::GuardStopReason::TelemetryStale,
                            static_cast<double>( worst_ns ) / static_cast<double>( kNsPerMs ),
                            static_cast<double>( limits.telemetry_stale_ms ),
                            input.now_mono_ns );
                return TelemetryTickStatus::LatchedStop;
            }
            return TelemetryTickStatus::ReadyToEvaluate;
        }
    }  // namespace

    GuardDecision evaluate_guard_tick( const GuardLimits& limits,
                                       const GuardTickInput& input,
                                       GuardEvalState& state ) noexcept
    {
        if ( state.latched || state.state == ipc::GuardState::Stop )
        {
            return make_decision( state );
        }
        if ( !state.arm_started )
        {
            state.arm_started = true;
            state.arm_start_mono_ns = input.now_mono_ns;
        }
        if ( check_external_and_lifecycle( input, state ) )
        {
            return make_decision( state );
        }
        if ( check_sensors_availability_and_temp( limits, input, state ) )
        {
            return make_decision( state );
        }
        if ( check_memory_and_oom( limits, input, state ) )
        {
            return make_decision( state );
        }
        if ( check_host_heartbeat( limits, input, state ) )
        {
            return make_decision( state );
        }
        if ( check_reported_faults( input, state ) )
        {
            return make_decision( state );
        }
        const TelemetryTickStatus telem_st = ( state.state == ipc::GuardState::Arming )
                                                 ? advance_arming( limits, input, state )
                                                 : check_run_freshness( limits, input, state );
        if ( telem_st != TelemetryTickStatus::ReadyToEvaluate )
        {
            return make_decision( state );
        }
        if ( check_ext_flags_and_core_hold( input.snap, input.now_mono_ns, state ) )
        {
            return make_decision( state );
        }
        if ( check_telemetry_nonfinite_and_invariants( input.snap, input.now_mono_ns, state ) )
        {
            return make_decision( state );
        }
        if ( check_ion_and_rates( limits, input.snap, input.now_mono_ns, state ) )
        {
            return make_decision( state );
        }
        if ( check_weights( limits, input.snap, input.now_mono_ns, state ) )
        {
            return make_decision( state );
        }
        if ( check_applied_dose_and_jitter( limits, input, state ) )
        {
            return make_decision( state );
        }
        return make_decision( state );
    }
}  // namespace light_ai::guard
