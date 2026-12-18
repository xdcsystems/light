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
        static_cast<void>( out.append( R"(},"cluster_spike_hz":[)" ) );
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
