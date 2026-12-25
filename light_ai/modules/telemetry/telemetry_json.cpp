// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.cpp

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>

#include "telemetry_json.hpp"

namespace telemetry
{
    namespace
    {
        constexpr uint64_t kNsPerMs = 1000000ULL;

        // Overflow is sticky in FixedBuf: once one append fails every later one is a no-op, so the callers below check
        // the flag once at the end instead of after every field.
        void append_kv_u64( JsonBuf& out, const std::string_view prefix, const uint64_t v ) noexcept
        {
            static_cast<void>( out.append( prefix ) );
            static_cast<void>( out.append_uint( v ) );
        }

        void append_kv_fixed4( JsonBuf& out, const std::string_view prefix, const float v ) noexcept
        {
            static_cast<void>( out.append( prefix ) );
            static_cast<void>( out.append_fixed4( v ) );
        }

        void append_kv_sci4( JsonBuf& out, const std::string_view prefix, const float v ) noexcept
        {
            static_cast<void>( out.append( prefix ) );
            static_cast<void>( out.append_sci4( v ) );
        }

        void append_kv_hex16_str( JsonBuf& out, const std::string_view prefix, const uint64_t v ) noexcept
        {
            static_cast<void>( out.append( prefix ) );
            static_cast<void>( out.append_hex16_str( v ) );
        }

        uint32_t bit_if_nf( const float v, const uint32_t bit ) noexcept
        {
            return std::isfinite( v ) ? 0u : bit;
        }

        uint32_t nonfinite_base_mask( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            uint32_t mask = 0u;
            mask |= bit_if_nf( snap.da_level, ipc::kNonFiniteNeuromod );
            mask |= bit_if_nf( snap.sht_level, ipc::kNonFiniteNeuromod );
            mask |= bit_if_nf( snap.ne_level, ipc::kNonFiniteNeuromod );
            mask |= bit_if_nf( snap.ach_level, ipc::kNonFiniteNeuromod );
            mask |= bit_if_nf( snap.adenosine_level, ipc::kNonFiniteNeuromod );
            mask |= bit_if_nf( snap.melatonin_level, ipc::kNonFiniteNeuromod );
            mask |= bit_if_nf( snap.vision_fps, ipc::kNonFinitePerf );
            mask |= bit_if_nf( snap.gpu_wall_ms, ipc::kNonFinitePerf );
            mask |= bit_if_nf( snap.rt_p99_jitter_ms, ipc::kNonFinitePerf );
            mask |= bit_if_nf( snap.biocore_time_scale, ipc::kNonFinitePerf );
            mask |= bit_if_nf( snap.temp_soc_c, ipc::kNonFiniteTemps );
            mask |= bit_if_nf( snap.temp_gpu_c, ipc::kNonFiniteTemps );
            mask |= bit_if_nf( snap.temp_nvme_c, ipc::kNonFiniteTemps );
            for ( const float hz : snap.cluster_spike_hz )
            {
                mask |= bit_if_nf( hz, ipc::kNonFiniteClusterHz );
            }
            return mask;
        }

        uint32_t nonfinite_ext_mask( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            uint32_t mask = 0u;
            mask |= bit_if_nf( snap.inv_max_abs_vm, ipc::kNonFiniteInvariants );
            mask |= bit_if_nf( snap.inv_max_abs_dv_dt, ipc::kNonFiniteInvariants );
            mask |= bit_if_nf( snap.inv_min_ion_conc, ipc::kNonFiniteInvariants );
            mask |= bit_if_nf( snap.t1_firing_rate_pct, ipc::kNonFiniteTier1 );
            mask |= bit_if_nf( snap.bg_rpe, ipc::kNonFiniteBg );
            mask |= bit_if_nf( snap.bg_theta_go, ipc::kNonFiniteBg );
            mask |= bit_if_nf( snap.bg_stn_global, ipc::kNonFiniteBg );
            mask |= bit_if_nf( snap.bg_mean_go, ipc::kNonFiniteBg );
            mask |= bit_if_nf( snap.curator_voice_energy, ipc::kNonFiniteCurator );
            mask |= bit_if_nf( snap.vision_to_brain_p99_ms, ipc::kNonFiniteVision );
            return mask;
        }

        uint32_t nonfinite_training_mask( const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            uint32_t mask = 0u;
            mask |= bit_if_nf( snap.ion_drift_max, ipc::kNonFiniteIonDriftMax );
            mask |= bit_if_nf( snap.w_min, ipc::kNonFiniteWMin );
            mask |= bit_if_nf( snap.w_p50, ipc::kNonFiniteWP50 );
            mask |= bit_if_nf( snap.w_max, ipc::kNonFiniteWMax );
            mask |= bit_if_nf( snap.w_sat_frac, ipc::kNonFiniteWSatFrac );
            mask |= bit_if_nf( snap.dw_mean_rel, ipc::kNonFiniteDwMeanRel );
            mask |= bit_if_nf( snap.dw_max_abs, ipc::kNonFiniteDwMaxAbs );
            mask |= bit_if_nf( snap.rate_hz_win, ipc::kNonFiniteRateHzWin );
            mask |= bit_if_nf( snap.silence_bio_sec, ipc::kNonFiniteSilenceBioSec );
            mask |= bit_if_nf( snap.high_hz_bio_sec, ipc::kNonFiniteHighHzBioSec );
            mask |= bit_if_nf( snap.last_da_applied, ipc::kNonFiniteLastDaApplied );
            return mask;
        }

        void append_invariants_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"invariants":{"flags":)", snap.inv_flags );
            append_kv_u64( out, R"(,"fault_count":)", snap.inv_fault_count );
            append_kv_u64( out, R"(,"first_fault_comp":)", snap.inv_first_fault_comp );
            append_kv_fixed4( out, R"(,"max_abs_vm":)", snap.inv_max_abs_vm );
            append_kv_fixed4( out, R"(,"max_abs_dv_dt":)", snap.inv_max_abs_dv_dt );
            append_kv_fixed4( out, R"(,"min_ion_conc":)", snap.inv_min_ion_conc );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_tier1_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"tier1":{"active_neurons":)", snap.t1_active_neurons );
            append_kv_u64( out, R"(,"spike_count":)", snap.t1_spike_count );
            append_kv_u64( out, R"(,"sat_flag":)", snap.t1_sat_flag );
            append_kv_u64( out, R"(,"ticks_bridged":)", snap.t1_ticks_bridged );
            append_kv_fixed4( out, R"(,"firing_rate_pct":)", snap.t1_firing_rate_pct );
            append_kv_u64( out, R"(,"mode":)", snap.t1_mode );
            append_kv_u64( out, R"(,"stepped":)", snap.t1_stepped );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_bg_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"bg":{"action":)", snap.bg_action );
            append_kv_u64( out, R"(,"conflict_brake":)", snap.bg_conflict_brake );
            append_kv_fixed4( out, R"(,"rpe":)", snap.bg_rpe );
            append_kv_fixed4( out, R"(,"theta_go":)", snap.bg_theta_go );
            append_kv_fixed4( out, R"(,"stn_global":)", snap.bg_stn_global );
            append_kv_fixed4( out, R"(,"mean_go":)", snap.bg_mean_go );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_curator_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"curator":{"directive":)", snap.curator_directive );
            append_kv_u64( out, R"(,"tone_tag":)", snap.curator_tone_tag );
            append_kv_u64( out, R"(,"backoff_stage":)", snap.curator_backoff_stage );
            append_kv_u64( out, R"(,"proactive_allowed":)", snap.curator_proactive_allowed );
            append_kv_u64( out, R"(,"hourly_count":)", snap.curator_hourly_count );
            append_kv_u64( out, R"(,"daily_curiosity_count":)", snap.curator_daily_curiosity_count );
            append_kv_fixed4( out, R"(,"voice_energy":)", snap.curator_voice_energy );
            append_kv_u64( out, R"(,"cooldown_rem_ms":)", snap.curator_cooldown_rem_ms );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_social_reward_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"social_reward":{"popped":)", snap.sr_popped );
            append_kv_u64( out, R"(,"accepted":)", snap.sr_accepted );
            append_kv_u64( out, R"(,"clamped":)", snap.sr_clamped );
            append_kv_u64( out, R"(,"rejected":)", snap.sr_rejected );
            append_kv_u64( out, R"(,"da_stdp_gate":)", snap.da_stdp_gate_active );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_voice_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"voice":{"state":)", snap.voice_state );
            append_kv_u64( out, R"(,"models_loaded":)", snap.voice_models_loaded );
            append_kv_u64( out, R"(,"speech_active":)", snap.voice_speech_active );
            append_kv_u64( out, R"(,"running":)", snap.voice_running );
            append_kv_u64( out, R"(,"mem_avail_kib":)", snap.voice_mem_avail_kib );
            append_kv_u64( out, R"(,"kws_runs":)", snap.voice_kws_runs );
            append_kv_u64( out, R"(,"asr_runs":)", snap.voice_asr_runs );
            append_kv_u64( out, R"(,"tts_chunks":)", snap.voice_tts_chunks );
            append_kv_u64( out, R"(,"barge_in_aborts":)", snap.voice_barge_in_aborts );
            append_kv_u64( out, R"(,"lazy_load_denials":)", snap.voice_lazy_load_denials );
            append_kv_u64( out, R"(,"barge_in_last_us":)", snap.voice_barge_in_last_us );
            append_kv_u64( out, R"(,"barge_in_max_us":)", snap.voice_barge_in_max_us );
            append_kv_u64( out, R"(,"alsa_frames_dropped":)", snap.voice_alsa_frames_dropped );
            append_kv_u64( out, R"(,"alsa_xruns":)", snap.voice_alsa_xruns );
            append_kv_u64( out, R"(,"vad_wake_triggers":)", snap.voice_vad_wake_triggers );
            append_kv_u64( out, R"(,"vad_silence_ms":)", snap.voice_vad_silence_ms );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_bion_slot_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"bion_slot":{"active_slot":)", snap.bion_active_slot );
            append_kv_u64( out, R"(,"horizon_reason":)", snap.bion_horizon_reason );
            append_kv_u64( out, R"(,"gov_state":)", snap.gov_state );
            append_kv_u64( out, R"(,"ext_flags":)", snap.ext_flags );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_vision_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            append_kv_u64( out, R"(,"vision":{"dropped_frames":)", snap.vision_dropped_frames );
            append_kv_u64( out, R"(,"stale_frames":)", snap.vision_stale_frames );
            append_kv_fixed4( out, R"(,"vision_to_brain_p99_ms":)", snap.vision_to_brain_p99_ms );
            append_kv_u64( out, R"(,"foa_clamp_events":)", snap.foa_clamp_events );
            append_kv_u64( out, R"(,"t_capture_ns":)", snap.vision_capture_mono_ns );
            append_kv_u64( out, R"(,"t_brain_inject_ns":)", snap.vision_brain_inject_mono_ns );
            static_cast<void>( out.append_char( '}' ) );
        }

        void append_training_json( JsonBuf& out, const ipc::TelemetrySnapshotShm& snap, const uint32_t nf_mask ) noexcept
        {
            append_kv_u64( out, R"(,"training":{"session_id":)", snap.train_session_id );
            append_kv_u64( out, R"(,"lesson_seq":)", snap.train_lesson_seq );
            append_kv_hex16_str( out, R"(,"w_curr_fnv1a":)", snap.w_curr_fnv1a );
            append_kv_u64( out, R"(,"state":)", snap.train_state );
            append_kv_u64( out, R"(,"trial_idx":)", snap.train_trial_idx );
            append_kv_u64( out, R"(,"slow_stdp_passes":)", snap.slow_stdp_passes );
            append_kv_u64( out, R"(,"rewards_applied":)", snap.rewards_applied );
            append_kv_u64( out, R"(,"rewards_rejected":)", snap.rewards_rejected );
            append_kv_u64( out, R"(,"nonfinite_mask":)", nf_mask );
            append_kv_sci4( out, R"(,"ion_drift_max":)", snap.ion_drift_max );
            append_kv_fixed4( out, R"(,"w_min":)", snap.w_min );
            append_kv_fixed4( out, R"(,"w_p50":)", snap.w_p50 );
            append_kv_fixed4( out, R"(,"w_max":)", snap.w_max );
            append_kv_fixed4( out, R"(,"w_sat_frac":)", snap.w_sat_frac );
            append_kv_sci4( out, R"(,"dw_mean_rel":)", snap.dw_mean_rel );
            append_kv_sci4( out, R"(,"dw_max_abs":)", snap.dw_max_abs );
            append_kv_fixed4( out, R"(,"rate_hz_win":)", snap.rate_hz_win );
            append_kv_fixed4( out, R"(,"silence_bio_sec":)", snap.silence_bio_sec );
            append_kv_fixed4( out, R"(,"high_hz_bio_sec":)", snap.high_hz_bio_sec );
            append_kv_fixed4( out, R"(,"last_da_applied":)", snap.last_da_applied );
            append_kv_u64( out, R"(,"cma_free_kib":)", snap.cma_free_kib );
            append_kv_u64( out, R"(,"mem_available_kib":)", snap.mem_available_kib );
            append_kv_u64( out, R"(,"cgroup_mem_kib":)", snap.cgroup_mem_kib );
            append_kv_u64( out, R"(,"safe_hold_reason":)", snap.safe_hold_reason );
            static_cast<void>( out.append_char( '}' ) );
        }

        bool append_telemetry_json_impl( const ipc::TelemetrySnapshotShm& snap, const bool include_age_ms,
                                         const uint64_t age_ms, JsonBuf& out ) noexcept
        {
            const uint32_t nf_mask = compute_nonfinite_mask( snap );
            append_kv_u64( out, R"({"ts_mono_ns":)", snap.ts_mono_ns );
            append_kv_u64( out, R"(,"seq":)", snap.seq );
            append_kv_u64( out, R"(,"abi_version":)", snap.abi_version );
            if ( include_age_ms )
            {
                append_kv_u64( out, R"(,"age_ms":)", age_ms );
            }
            append_kv_fixed4( out, R"(,"neuromodulators":{"da":)", snap.da_level );
            append_kv_fixed4( out, R"(,"sht":)", snap.sht_level );
            append_kv_fixed4( out, R"(,"ne":)", snap.ne_level );
            append_kv_fixed4( out, R"(,"ach":)", snap.ach_level );
            append_kv_fixed4( out, R"(,"adenosine":)", snap.adenosine_level );
            append_kv_fixed4( out, R"(,"melatonin":)", snap.melatonin_level );
            append_kv_u64( out, R"(},"phases":{"bio_phase":)", snap.bio_phase );
            append_kv_u64( out, R"(,"circadian_phase":)", snap.circadian_phase );
            append_kv_u64( out, R"(,"dialog_fsm":)", snap.dialog_fsm );
            append_kv_u64( out, R"(,"thermal_level":)", snap.thermal_level );
            append_kv_u64( out, R"(},"topology":{"active_neurons":)", snap.active_neurons );
            append_kv_u64( out, R"(,"active_compartments":)", snap.active_compartments );
            append_kv_u64( out, R"(,"active_synapses":)", snap.active_synapses );
            append_kv_u64( out, R"(,"w_hot_bytes":)", snap.w_hot_bytes );
            append_kv_fixed4( out, R"(},"perf":{"vision_fps":)", snap.vision_fps );
            append_kv_fixed4( out, R"(,"gpu_wall_ms":)", snap.gpu_wall_ms );
            append_kv_fixed4( out, R"(,"rt_p99_jitter_ms":)", snap.rt_p99_jitter_ms );
            append_kv_fixed4( out, R"(,"biocore_time_scale":)", snap.biocore_time_scale );
            append_kv_fixed4( out, R"(},"temps_c":{"soc":)", snap.temp_soc_c );
            append_kv_fixed4( out, R"(,"gpu":)", snap.temp_gpu_c );
            append_kv_fixed4( out, R"(,"nvme":)", snap.temp_nvme_c );
            append_kv_u64( out, R"(},"rss_kib":{"core":)", snap.rss_core_kib );
            append_kv_u64( out, R"(,"voice":)", snap.rss_voice_kib );
            append_kv_u64( out, R"(,"telemetry":)", snap.rss_telemetry_kib );
            append_kv_u64( out, R"(,"curiosity":)", snap.rss_curiosity_kib );
            append_kv_u64( out, R"(},"bion_generation_id":)", snap.bion_generation_id );
            append_kv_u64( out, R"(,"curiosity":{"enabled":)", snap.curiosity_enabled );
            append_kv_u64( out, R"(,"facts_today":)", snap.curiosity_facts_today );
            static_cast<void>( out.append_char( '}' ) );
            append_invariants_json( out, snap );
            append_tier1_json( out, snap );
            append_bg_json( out, snap );
            append_curator_json( out, snap );
            append_social_reward_json( out, snap );
            append_voice_json( out, snap );
            append_bion_slot_json( out, snap );
            append_vision_json( out, snap );
            append_training_json( out, snap, nf_mask );
            static_cast<void>( out.append( R"(,"cluster_spike_hz":[)" ) );
            for ( size_t i = 0u; i < std::size( snap.cluster_spike_hz ); ++i )
            {
                append_kv_fixed4( out, i > 0u ? std::string_view( "," ) : std::string_view(), snap.cluster_spike_hz[i] );
            }
            static_cast<void>( out.append( "]}\n" ) );
            return !out.overflow;
        }
    }  // namespace

    uint64_t compute_snapshot_age_ms( const uint64_t now_mono_ns, const uint64_t ts_mono_ns, bool& out_stale ) noexcept
    {
        if ( ts_mono_ns == 0uLL )
        {
            out_stale = true;
            return now_mono_ns / kNsPerMs;
        }
        if ( now_mono_ns <= ts_mono_ns )
        {
            out_stale = false;
            return 0uLL;
        }
        const uint64_t age_ms = ( now_mono_ns - ts_mono_ns ) / kNsPerMs;
        out_stale = ( age_ms > kStaleThresholdMs );
        return age_ms;
    }

    uint32_t compute_nonfinite_mask( const ipc::TelemetrySnapshotShm& snap ) noexcept
    {
        return snap.nonfinite_mask | nonfinite_base_mask( snap ) | nonfinite_ext_mask( snap ) | nonfinite_training_mask( snap );
    }

    std::string_view format_health_json_sv( const bool shm_attached ) noexcept
    {
        return shm_attached ? std::string_view( "{\"status\":\"ok\",\"shm_attached\":true}\n" )
                            : std::string_view( "{\"status\":\"ok\",\"shm_attached\":false}\n" );
    }

    bool append_health_json_buf( const bool shm_attached,
                                 const bool stale,
                                 const uint64_t age_ms,
                                 const bool age_known,
                                 JsonBuf& out ) noexcept
    {
        const std::string_view head = stale
                                          ? std::string_view( R"({"status":"stale","reason":"stale","shm_attached":)" )
                                          : std::string_view( R"({"status":"ok","shm_attached":)" );
        static_cast<void>( out.append( head ) );
        static_cast<void>( out.append( shm_attached ? std::string_view( "true" ) : std::string_view( "false" ) ) );
        if ( age_known )
        {
            append_kv_u64( out, R"(,"age_ms":)", age_ms );
        }
        static_cast<void>( out.append( "}\n" ) );
        return !out.overflow;
    }

    bool append_stale_error_json_buf( const uint64_t age_ms, const bool age_known, JsonBuf& out ) noexcept
    {
        static_cast<void>( out.append( R"({"error":"stale","reason":"stale")" ) );
        if ( age_known )
        {
            append_kv_u64( out, R"(,"age_ms":)", age_ms );
        }
        static_cast<void>( out.append( "}\n" ) );
        return !out.overflow;
    }

    bool append_telemetry_json_buf( const ipc::TelemetrySnapshotShm& snap, JsonBuf& out ) noexcept
    {
        return append_telemetry_json_impl( snap, false, 0uLL, out );
    }

    bool append_telemetry_json_buf( const ipc::TelemetrySnapshotShm& snap, const uint64_t age_ms, JsonBuf& out ) noexcept
    {
        return append_telemetry_json_impl( snap, true, age_ms, out );
    }

    void format_health_json( const bool shm_attached, std::string& out )
    {
        out.assign( format_health_json_sv( shm_attached ) );
    }

    void format_telemetry_json( const ipc::TelemetrySnapshotShm& snap, std::string& out )
    {
        out.clear();
        JsonBuf buf;
        if ( append_telemetry_json_buf( snap, buf ) )
        {
            out.assign( buf.view() );
        }
    }
}  // namespace telemetry
