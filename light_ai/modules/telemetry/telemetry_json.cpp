// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.cpp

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
    }  // namespace

    std::string_view format_health_json_sv( const bool shm_attached ) noexcept
    {
        return shm_attached ? std::string_view( "{\"status\":\"ok\",\"shm_attached\":true}\n" )
                            : std::string_view( "{\"status\":\"ok\",\"shm_attached\":false}\n" );
    }

    bool append_telemetry_json_buf( const ipc::TelemetrySnapshotShm& snap, JsonBuf& out ) noexcept
    {
        append_kv_u64( out, R"({"ts_mono_ns":)", snap.ts_mono_ns );
        append_kv_u64( out, R"(,"seq":)", snap.seq );
        append_kv_u64( out, R"(,"abi_version":)", snap.abi_version );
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
        static_cast<void>( out.append( R"(,"cluster_spike_hz":[)" ) );
        for ( size_t i = 0u; i < std::size( snap.cluster_spike_hz ); ++i )
        {
            append_kv_fixed4( out, i > 0u ? std::string_view( "," ) : std::string_view(), snap.cluster_spike_hz[i] );
        }
        static_cast<void>( out.append( "]}\n" ) );
        return !out.overflow;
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
