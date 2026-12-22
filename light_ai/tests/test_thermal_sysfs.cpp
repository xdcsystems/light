// SPDX-License-Identifier: MIT
// Unit tests for sys/thermal_sysfs.hpp (parsers, fake RK3588 sysfs 5-zone discovery, OPP cap/restore, fail-closed NaN).

#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include "check.hpp"
#include "suites.hpp"
#include "sys/thermal_sysfs.hpp"

namespace
{
    namespace fs = std::filesystem;

    void write_text_file( const fs::path& path, const std::string& content )
    {
        fs::create_directories( path.parent_path() );
        std::ofstream ofs( path, std::ios::out | std::ios::trunc );
        ofs << content;
    }

    std::string read_text_file( const fs::path& path )
    {
        std::ifstream ifs( path );
        std::string line;
        std::getline( ifs, line );
        return line;
    }

    void check_parsers( TestRun& t )
    {
        float temp_c = 0.0f;
        CHECK( t, light_ai::sys::parse_millidegrees_c( "52345\n", temp_c ) );
        CHECK_NEAR( t, temp_c, 52.345f, 1e-4f );
        CHECK( t, light_ai::sys::parse_millidegrees_c( "-12500\r\n", temp_c ) );
        CHECK_NEAR( t, temp_c, -12.5f, 1e-4f );
        CHECK( t, !light_ai::sys::parse_millidegrees_c( "", temp_c ) );
        CHECK( t, !light_ai::sys::parse_millidegrees_c( "52C\n", temp_c ) );
        CHECK( t, !light_ai::sys::parse_millidegrees_c( "-61000\n", temp_c ) );
        CHECK( t, !light_ai::sys::parse_millidegrees_c( "201000\n", temp_c ) );

        uint32_t khz = 0u;
        CHECK( t, light_ai::sys::parse_khz_value( "1800000\n", khz ) );
        CHECK_EQ( t, khz, 1800000u );
        CHECK( t, !light_ai::sys::parse_khz_value( "0\n", khz ) );
        CHECK( t, !light_ai::sys::parse_khz_value( "-100\n", khz ) );
        CHECK( t, !light_ai::sys::parse_khz_value( "1800kHz\n", khz ) );
    }

    void setup_fake_rk3588_sysfs( const fs::path& root )
    {
        write_text_file( root / "class/thermal/thermal_zone0/type", "soc-thermal\n" );
        write_text_file( root / "class/thermal/thermal_zone0/temp", "55000\n" );
        write_text_file( root / "class/thermal/thermal_zone1/type", "bigcore0-thermal\n" );
        write_text_file( root / "class/thermal/thermal_zone1/temp", "56000\n" );
        write_text_file( root / "class/thermal/thermal_zone2/type", "bigcore1-thermal\n" );
        write_text_file( root / "class/thermal/thermal_zone2/temp", "57000\n" );
        write_text_file( root / "class/thermal/thermal_zone3/type", "gpu-thermal\n" );
        write_text_file( root / "class/thermal/thermal_zone3/temp", "58000\n" );
        write_text_file( root / "class/thermal/thermal_zone4/type", "npu-thermal\n" );
        write_text_file( root / "class/thermal/thermal_zone4/temp", "59000\n" );

        write_text_file( root / "devices/system/cpu/cpufreq/policy4/cpuinfo_max_freq", "2400000\n" );
        write_text_file( root / "devices/system/cpu/cpufreq/policy4/scaling_max_freq", "2400000\n" );
        write_text_file( root / "devices/system/cpu/cpufreq/policy6/cpuinfo_max_freq", "2400000\n" );
        write_text_file( root / "devices/system/cpu/cpufreq/policy6/scaling_max_freq", "2400000\n" );
    }

    void check_fake_sysfs_lifecycle( TestRun& t )
    {
        const fs::path root = fs::temp_directory_path() / ( "light_ai_thermal_sysfs_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        fs::remove_all( root, ec );
        setup_fake_rk3588_sysfs( root );

        light_ai::sys::ThermalSysfs gov {};
        const Status init_st = gov.init( root.string() );
        CHECK( t, init_st.ok() );
        CHECK( t, gov.initialized() );
        CHECK( t, gov.zone_discovered( light_ai::sys::ThermalZoneSlot::Soc ) );
        CHECK( t, gov.zone_discovered( light_ai::sys::ThermalZoneSlot::BigCore0 ) );
        CHECK( t, gov.zone_discovered( light_ai::sys::ThermalZoneSlot::BigCore1 ) );
        CHECK( t, gov.zone_discovered( light_ai::sys::ThermalZoneSlot::Gpu ) );
        CHECK( t, gov.zone_discovered( light_ai::sys::ThermalZoneSlot::Npu ) );
        CHECK_EQ( t, gov.cached_policy_max_khz( 0u ), 2400000u );
        CHECK_EQ( t, gov.cached_policy_max_khz( 1u ), 2400000u );

        const fs::path p4 = root / "devices/system/cpu/cpufreq/policy4/scaling_max_freq";
        const fs::path p6 = root / "devices/system/cpu/cpufreq/policy6/scaling_max_freq";

        // Normal (59 C) with read-only scaling_max_freq -> zero spurious O_WRONLY writes, succeeds!
        CHECK_EQ( t, ::chmod( p4.c_str(), 0444 ), 0 );
        CHECK_EQ( t, ::chmod( p6.c_str(), 0444 ), 0 );
        Status apply_st {};
        const core::ThermalAction a0 = gov.poll_once( 100u, &apply_st );
        CHECK( t, apply_st.ok() );
        CHECK_EQ( t, static_cast<uint8_t>( a0.level ), 0u );
        CHECK_STR_EQ( t, read_text_file( p4 ), "2400000" );
        CHECK_STR_EQ( t, read_text_file( p6 ), "2400000" );

        // Throttle1 (71 C on bigcore0) while read-only -> reports write error (non-root), does not silently succeed
        write_text_file( root / "class/thermal/thermal_zone1/temp", "71000\n" );
        if ( ::geteuid() != 0 )
        {
            const core::ThermalAction a1_ro = gov.poll_once( 150u, &apply_st );
            CHECK_EQ( t, static_cast<uint8_t>( a1_ro.level ), 1u );
            CHECK( t, !apply_st.ok() );
        }

        // Restore write permission -> caps policy4 & policy6 to 1800000 kHz
        CHECK_EQ( t, ::chmod( p4.c_str(), 0644 ), 0 );
        CHECK_EQ( t, ::chmod( p6.c_str(), 0644 ), 0 );
        const core::ThermalAction a1 = gov.poll_once( 200u, &apply_st );
        CHECK( t, apply_st.ok() );
        CHECK_EQ( t, static_cast<uint8_t>( a1.level ), 1u );
        CHECK_STR_EQ( t, read_text_file( p4 ), "1800000" );
        CHECK_STR_EQ( t, read_text_file( p6 ), "1800000" );
        CHECK( t, gov.last_sample().bigcore0_c > 70.0f && gov.last_sample().bigcore0_c < 72.0f );

        // Emergency via corrupted sensor -> fail-closed NaN + latched checkpoint
        write_text_file( root / "class/thermal/thermal_zone4/temp", "BAD\n" );
        const core::ThermalAction a_fault = gov.poll_once( 300u, &apply_st );
        CHECK( t, a_fault.sensor_fault );
        CHECK_EQ( t, static_cast<uint8_t>( a_fault.level ), 3u );
        CHECK( t, a_fault.request_bion_checkpoint );
        CHECK( t, gov.pending_emergency_checkpoint() );
        gov.ack_emergency_checkpoint();
        CHECK( t, !gov.pending_emergency_checkpoint() );

        // Recovery to 60 C -> L3 -> L1 (71 -> <72) -> L0 (<65) restores 2400000 kHz
        write_text_file( root / "class/thermal/thermal_zone1/temp", "60000\n" );
        write_text_file( root / "class/thermal/thermal_zone4/temp", "60000\n" );
        const core::ThermalAction a_rec1 = gov.poll_once( 400u, &apply_st );
        CHECK_EQ( t, static_cast<uint8_t>( a_rec1.level ), 1u );
        const core::ThermalAction a_rec0 = gov.poll_once( 500u, &apply_st );
        CHECK( t, apply_st.ok() );
        CHECK_EQ( t, static_cast<uint8_t>( a_rec0.level ), 0u );
        CHECK_STR_EQ( t, read_text_file( p4 ), "2400000" );
        CHECK_STR_EQ( t, read_text_file( p6 ), "2400000" );

        fs::remove_all( root, ec );
    }

    void check_missing_zones_fail_closed( TestRun& t )
    {
        const fs::path empty_root =
            fs::temp_directory_path() / ( "light_ai_thermal_empty_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        fs::remove_all( empty_root, ec );
        fs::create_directories( empty_root / "class/thermal", ec );

        light_ai::sys::ThermalSysfs gov {};
        const Status init_st = gov.init( empty_root.string() );
        CHECK( t, init_st.ok() );
        CHECK( t, !gov.zone_discovered( light_ai::sys::ThermalZoneSlot::Soc ) );
        Status apply_st {};
        const core::ThermalAction a = gov.poll_once( 100u, &apply_st );
        CHECK( t, a.sensor_fault );
        CHECK_EQ( t, static_cast<uint8_t>( a.level ), 3u );
        CHECK( t, gov.pending_emergency_checkpoint() );

        fs::remove_all( empty_root, ec );
    }
}  // namespace

void test_thermal_sysfs( TestRun& t )
{
    check_parsers( t );
    check_fake_sysfs_lifecycle( t );
    check_missing_zones_fail_closed( t );
}
