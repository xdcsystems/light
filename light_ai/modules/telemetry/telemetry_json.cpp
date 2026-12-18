// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_json.cpp

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>

#include "telemetry_json.hpp"

namespace telemetry
{
    namespace
    {
        constexpr uint64_t kFixed4Scale = 10000u;
        constexpr double kFixed4ScaleF64 = 10000.0;
        constexpr float kFixed4Limit = 1.0e12f;

        void append_u64( std::string& out, const uint64_t v )
        {
            std::array<char, 32> buf{};
            const std::to_chars_result res = std::to_chars( buf.data(), buf.data() + buf.size(), v );
            if ( res.ec == std::errc{} )
            {
                out.append( buf.data(), static_cast<size_t>( res.ptr - buf.data() ) );
            }
        }

        // Locale-free "%.4f" for one float. A float has a 24-bit significand and 10000 needs 14 bits, so the FP64 product
        // below is exact; std::llrint then rounds it with the current (FE_TONEAREST) mode, i.e. round-half-to-even on the
        // exact binary value -- the same digits glibc printf produces. Non-finite and |v| >= 1e12 print as 0.0000; a value
        // that rounds to zero never prints a '-' sign.
        void append_fixed4( std::string& out, const float v )
        {
            if ( !std::isfinite( v ) || std::fabs( v ) >= kFixed4Limit )
            {
                out.append( "0.0000" );
                return;
            }
            const double scaled_d = std::fabs( static_cast<double>( v ) ) * kFixed4ScaleF64;
            const auto scaled = static_cast<uint64_t>( std::llrint( scaled_d ) );
            if ( v < 0.0f && scaled > 0u )
            {
                out.push_back( '-' );
            }
            append_u64( out, scaled / kFixed4Scale );
            out.push_back( '.' );
            uint64_t frac = scaled % kFixed4Scale;
            std::array<char, 4> digits{};
            for ( auto it = digits.rbegin(); it != digits.rend(); ++it )
            {
                *it = static_cast<char>( '0' + static_cast<char>( frac % 10u ) );
                frac /= 10u;
            }
            out.append( digits.data(), digits.size() );
        }

        void append_kv_u64( std::string& out, const std::string_view prefix, const uint64_t v )
        {
            out.append( prefix.data(), prefix.size() );
            append_u64( out, v );
        }

        void append_kv_fixed4( std::string& out, const std::string_view prefix, const float v )
        {
            out.append( prefix.data(), prefix.size() );
            append_fixed4( out, v );
        }
    }  // namespace

    void format_health_json( const bool shm_attached, std::string& out )
    {
        out.assign( shm_attached ? "{\"status\":\"ok\",\"shm_attached\":true}\n" : "{\"status\":\"ok\",\"shm_attached\":false}\n" );
    }

    void format_telemetry_json( const ipc::TelemetrySnapshotShm& snap, std::string& out )
    {
        out.clear();
        out.reserve( 1024u );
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
        out.append( R"(},"cluster_spike_hz":[)" );
        for ( size_t i = 0u; i < std::size( snap.cluster_spike_hz ); ++i )
        {
            if ( i > 0u )
            {
                out.push_back( ',' );
            }
            append_fixed4( out, snap.cluster_spike_hz[i] );
        }
        out.append( "]}\n" );
    }
}  // namespace telemetry
