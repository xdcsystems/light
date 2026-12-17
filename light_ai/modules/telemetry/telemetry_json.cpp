// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.cpp

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

#include "telemetry_json.hpp"

namespace telemetry
{
    namespace
    {
        float finite_or_zero( const float v ) noexcept { return std::isfinite( v ) ? v : 0.0f; }
    }  // namespace

    void format_health_json( const bool shm_attached, std::string& out )
    {
        out.assign( shm_attached ? "{\"status\":\"ok\",\"shm_attached\":true}\n" : "{\"status\":\"ok\",\"shm_attached\":false}\n" );
    }

    void format_telemetry_json( const ipc::TelemetrySnapshotShm& snap, std::string& out )
    {
        std::ostringstream oss;
        oss.imbue( std::locale::classic() );
        oss << std::fixed << std::setprecision( 4 );
        oss << R"({"ts_mono_ns":)" << snap.ts_mono_ns << R"(,"seq":)" << snap.seq << R"(,"abi_version":)" << snap.abi_version
            << R"(,"neuromodulators":{"da":)" << finite_or_zero( snap.da_level ) << R"(,"sht":)" << finite_or_zero( snap.sht_level )
            << R"(,"ne":)" << finite_or_zero( snap.ne_level ) << R"(,"ach":)" << finite_or_zero( snap.ach_level ) << R"(,"adenosine":)"
            << finite_or_zero( snap.adenosine_level ) << R"(,"melatonin":)" << finite_or_zero( snap.melatonin_level ) << "}"
            << R"(,"phases":{"bio_phase":)" << static_cast<unsigned>( snap.bio_phase ) << R"(,"circadian_phase":)"
            << static_cast<unsigned>( snap.circadian_phase ) << R"(,"dialog_fsm":)" << static_cast<unsigned>( snap.dialog_fsm )
            << R"(,"thermal_level":)" << static_cast<unsigned>( snap.thermal_level ) << "}"
            << R"(,"topology":{"active_neurons":)" << snap.active_neurons << R"(,"active_compartments":)" << snap.active_compartments
            << R"(,"active_synapses":)" << snap.active_synapses << R"(,"w_hot_bytes":)" << snap.w_hot_bytes << "}"
            << R"(,"perf":{"vision_fps":)" << finite_or_zero( snap.vision_fps ) << R"(,"gpu_wall_ms":)"
            << finite_or_zero( snap.gpu_wall_ms ) << R"(,"rt_p99_jitter_ms":)" << finite_or_zero( snap.rt_p99_jitter_ms )
            << R"(,"biocore_time_scale":)" << finite_or_zero( snap.biocore_time_scale ) << "}"
            << R"(,"temps_c":{"soc":)" << finite_or_zero( snap.temp_soc_c ) << R"(,"gpu":)" << finite_or_zero( snap.temp_gpu_c )
            << R"(,"nvme":)" << finite_or_zero( snap.temp_nvme_c ) << "}"
            << R"(,"rss_kib":{"core":)" << snap.rss_core_kib << R"(,"voice":)" << snap.rss_voice_kib << R"(,"telemetry":)"
            << snap.rss_telemetry_kib << R"(,"curiosity":)" << snap.rss_curiosity_kib << "}"
            << R"(,"bion_generation_id":)" << snap.bion_generation_id << R"(,"curiosity":{"enabled":)" << snap.curiosity_enabled
            << R"(,"facts_today":)" << snap.curiosity_facts_today << "}"
            << R"(,"cluster_spike_hz":[)";
        for ( size_t i = 0u; i < 16u; ++i )
        {
            if ( i > 0u )
            {
                oss << ",";
            }
            oss << finite_or_zero( snap.cluster_spike_hz[i] );
        }
        oss << "]}\n";
        out = oss.str();
    }
}  // namespace telemetry
