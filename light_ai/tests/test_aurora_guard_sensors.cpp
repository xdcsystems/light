// SPDX-License-Identifier: MIT
#include <array>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

#include "check.hpp"
#include "guard_limits.hpp"
#include "guard_rules.hpp"
#include "guard_sensors.hpp"
#include "suites.hpp"

namespace
{
    namespace fs = std::filesystem;
    using ipc::GuardState;
    using ipc::GuardStopReason;
    using light_ai::guard::GuardDecision;
    using light_ai::guard::GuardEvalState;
    using light_ai::guard::GuardLimits;
    using light_ai::guard::GuardSensors;
    using light_ai::guard::GuardSensorsConfig;
    using light_ai::guard::GuardSensorSample;
    using light_ai::guard::GuardTickInput;

    struct TempSensorTree
    {
        explicit TempSensorTree( const char* const suffix )
            : root( fs::temp_directory_path() /
                    ( std::string( "light_ai_test_guard_sensors_" ) + std::to_string( ::getpid() ) + "_" + suffix ) )
        {
            std::error_code ec {};
            fs::remove_all( root, ec );
            fs::create_directories( root / "sys/class/thermal", ec );
            fs::create_directories( root / "proc/1234", ec );
            fs::create_directories( root / "cgroup/core", ec );
            fs::create_directories( root / "cgroup/voice", ec );
            fs::create_directories( root / "cgroup/curiosity", ec );
            fs::create_directories( root / "state", ec );
        }

        ~TempSensorTree()
        {
            std::error_code ec {};
            fs::remove_all( root, ec );
        }

        void write_file( const std::string& rel, const std::string_view content ) const
        {
            const fs::path full = root / rel;
            std::error_code ec {};
            fs::create_directories( full.parent_path(), ec );
            std::ofstream ofs( full, std::ios::binary | std::ios::trunc );
            ofs.write( content.data(), static_cast<std::streamsize>( content.size() ) );
        }

        void seed_healthy_tree() const
        {
            const std::array<const char*, 5u> types = {
                "soc-thermal\n", "bigcore0-thermal\n", "bigcore1-thermal\n", "gpu-thermal\n", "npu-thermal\n",
            };
            const std::array<const char*, 5u> temps = {
                "51000\n", "52500\n", "53000\n", "49000\n", "48000\n",
            };
            for ( std::size_t i = 0u; i < types.size(); ++i )
            {
                const std::string zdir = "sys/class/thermal/thermal_zone" + std::to_string( i );
                write_file( zdir + "/type", types[i] );
                write_file( zdir + "/temp", temps[i] );
            }
            write_file( "proc/meminfo",
                        "MemTotal:       3900000 kB\n"
                        "MemAvailable:   1200000 kB\n"
                        "CmaTotal:        524288 kB\n"
                        "CmaFree:         300000 kB\n" );
            write_file( "cgroup/core/memory.current", "209715200\n" );
            write_file( "cgroup/core/memory.events", "low 0\nhigh 0\nmax 0\noom 1\noom_kill 0\n" );
            write_file( "cgroup/voice/memory.current", "52428800\n" );
            write_file( "cgroup/voice/memory.events", "low 0\nhigh 0\nmax 0\noom 2\noom_kill 0\n" );
            write_file( "cgroup/curiosity/memory.current", "31457280\n" );
            write_file( "cgroup/curiosity/memory.events", "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n" );
            write_file( "state/slot_A.bion", "SLOT_A_BYTES_V1" );
            write_file( "state/slot_B.bion", "SLOT_B_BYTES_V1" );
            write_file( "proc/1234/stat", "1234 (light_ai (rt)) S 1 1234 1234 0 -1 4194304 0 0\n" );
        }

    public:
        fs::path root {};
    };

    struct OwnedPaths
    {
        std::string sysfs {};
        std::string proc {};
        std::string meminfo {};
        std::string cg_core {};
        std::string cg_voice {};
        std::string cg_curiosity {};
        std::string state {};
    };

    OwnedPaths make_paths( const TempSensorTree& tree )
    {
        OwnedPaths p {};
        p.sysfs = ( tree.root / "sys" ).string();
        p.proc = ( tree.root / "proc" ).string();
        p.meminfo = ( tree.root / "proc/meminfo" ).string();
        p.cg_core = ( tree.root / "cgroup/core" ).string();
        p.cg_voice = ( tree.root / "cgroup/voice" ).string();
        p.cg_curiosity = ( tree.root / "cgroup/curiosity" ).string();
        p.state = ( tree.root / "state" ).string();
        return p;
    }

    GuardSensorsConfig make_cfg( const OwnedPaths& p ) noexcept
    {
        GuardSensorsConfig cfg {};
        cfg.sysfs_root = p.sysfs;
        cfg.proc_root = p.proc;
        cfg.meminfo_path = p.meminfo;
        cfg.cgroup_dir = p.cg_core;
        cfg.add_extra_cgroup_dir( p.cg_voice );
        cfg.add_extra_cgroup_dir( p.cg_curiosity );
        cfg.state_dir = p.state;
        cfg.require_cma_free = true;
        return cfg;
    }

    GuardTickInput make_rule_tick( const uint64_t now_ns, const uint32_t seq, const GuardSensorSample& sample ) noexcept
    {
        GuardTickInput tick {};
        tick.now_mono_ns = now_ns;
        tick.core_alive = true;
        tick.telem_attached = true;
        tick.telem_read_ok = true;
        tick.snap.seq = seq;
        tick.snap.abi_magic = ipc::kTelemetryMagic;
        tick.snap.abi_version = ipc::kTelemetryAbiVersion;
        tick.snap.ts_mono_ns = now_ns;
        tick.snap.ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtTraining;
        tick.snap.w_curr_fnv1a = 0x123456789ABCDEF0ULL;
        tick.snap.w_min = 0.25f;
        tick.snap.w_p50 = 0.80f;
        tick.snap.w_max = 1.50f;
        tick.snap.w_hot_bytes = 262144u;
        tick.sensors = sample;
        return tick;
    }

    GuardDecision run_warm_then_sample( const GuardSensorSample& warm_sample,
                                        const GuardSensorSample& fault_sample ) noexcept
    {
        const GuardLimits lim {};
        GuardEvalState st {};
        const GuardTickInput t0 = make_rule_tick( 1000000000ULL, 2u, warm_sample );
        const GuardDecision warm_dec = light_ai::guard::evaluate_guard_tick( lim, t0, st );
        if ( warm_dec.latched )
        {
            return warm_dec;
        }
        const GuardTickInput t1 = make_rule_tick( 1100000000ULL, 4u, fault_sample );
        return light_ai::guard::evaluate_guard_tick( lim, t1, st );
    }

    void test_pure_sensor_parsers( TestRun& t )
    {
        uint32_t kib = 77u;
        CHECK( t, light_ai::guard::parse_cgroup_memory_current_kib( "0\n", kib ) );
        CHECK_EQ( t, kib, 0u );
        CHECK( t, light_ai::guard::parse_cgroup_memory_current_kib( "1025\n", kib ) );
        CHECK_EQ( t, kib, 2u );
        CHECK( t, !light_ai::guard::parse_cgroup_memory_current_kib( "max\n", kib ) );
        CHECK_EQ( t, kib, 2u );
        CHECK( t, !light_ai::guard::parse_cgroup_memory_current_kib( "-10\n", kib ) );
        CHECK( t, !light_ai::guard::parse_cgroup_memory_current_kib( "99999999999999999999999\n", kib ) );

        uint64_t oom = 99ULL;
        uint64_t oom_kill = 99ULL;
        CHECK( t, light_ai::guard::parse_cgroup_memory_events( "low 0\noom 3\noom_kill 2\noom_group_kill 0\n", oom,
                                                               oom_kill ) );
        CHECK_EQ( t, oom, 3ULL );
        CHECK_EQ( t, oom_kill, 2ULL );
        CHECK( t, !light_ai::guard::parse_cgroup_memory_events( "oom 1\noom 2\noom_kill 0\n", oom, oom_kill ) );
        CHECK_EQ( t, oom, 3ULL );
        CHECK( t, !light_ai::guard::parse_cgroup_memory_events( "oom 1\n", oom, oom_kill ) );
        CHECK( t, !light_ai::guard::parse_cgroup_memory_events( "oom bad\noom_kill 0\n", oom, oom_kill ) );

        CHECK( t, light_ai::guard::parse_proc_stat_alive( "42 (light_ai (1)) R 1 2 3\n" ) );
        CHECK( t, !light_ai::guard::parse_proc_stat_alive( "42 (light_ai) Z 1 2 3\n" ) );
        CHECK( t, !light_ai::guard::parse_proc_stat_alive( "42 (light_ai) X 1 2 3\n" ) );
        CHECK( t, !light_ai::guard::parse_proc_stat_alive( "42 (broken" ) );
    }

    void test_missing_and_malformed_sensors_one_by_one( TestRun& t )
    {
        const TempSensorTree tree( "missing" );
        tree.seed_healthy_tree();
        const OwnedPaths paths = make_paths( tree );
        GuardSensors sensors {};
        CHECK( t, sensors.init( make_cfg( paths ) ).ok() );
        CHECK( t, sensors.capture_slot_baseline().ok() );
        const GuardSensorSample healthy = sensors.poll( 1000000ULL, true );
        CHECK( t, healthy.thermal_ok && healthy.meminfo_ok && healthy.cgroup_ok );
        CHECK( t, healthy.slot_check_ok && !healthy.slot_tampered );

        // 1. Missing thermal zone temp -> thermal_ok = false -> code 14.
        std::error_code ec {};
        fs::remove( tree.root / "sys/class/thermal/thermal_zone2/temp", ec );
        const GuardSensorSample s_no_th = sensors.poll( 2000000ULL, true );
        CHECK( t, !s_no_th.thermal_ok );
        CHECK( t, run_warm_then_sample( healthy, s_no_th ).reason == GuardStopReason::SensorUnavailable );
        tree.write_file( "sys/class/thermal/thermal_zone2/temp", "not_a_number\n" );
        CHECK( t, !sensors.poll( 2500000ULL, true ).thermal_ok );
        tree.write_file( "sys/class/thermal/thermal_zone2/temp", "53000\n" );

        // 2. Symlinked thermal temp -> rejected by O_NOFOLLOW -> thermal_ok = false.
        fs::remove( tree.root / "sys/class/thermal/thermal_zone0/temp", ec );
        tree.write_file( "sys/temp_target", "51000\n" );
        fs::create_symlink( tree.root / "sys/temp_target", tree.root / "sys/class/thermal/thermal_zone0/temp", ec );
        CHECK( t, !sensors.poll( 2700000ULL, true ).thermal_ok );
        fs::remove( tree.root / "sys/class/thermal/thermal_zone0/temp", ec );
        tree.write_file( "sys/class/thermal/thermal_zone0/temp", "51000\n" );

        // 3. Missing MemAvailable, missing CmaFree, symlinked meminfo -> meminfo_ok = false -> code 14.
        tree.write_file( "proc/meminfo", "CmaFree: 300000 kB\n" );
        const GuardSensorSample s_no_avail = sensors.poll( 3000000ULL, true );
        CHECK( t, !s_no_avail.meminfo_ok );
        CHECK( t, run_warm_then_sample( healthy, s_no_avail ).reason == GuardStopReason::SensorUnavailable );

        tree.write_file( "proc/meminfo", "MemAvailable: 1200000 kB\n" );
        const GuardSensorSample s_no_cma = sensors.poll( 3500000ULL, true );
        CHECK( t, !s_no_cma.meminfo_ok );
        CHECK( t, run_warm_then_sample( healthy, s_no_cma ).reason == GuardStopReason::SensorUnavailable );

        fs::remove( tree.root / "proc/meminfo", ec );
        tree.write_file( "proc/meminfo_real", "MemAvailable: 1200000 kB\nCmaFree: 300000 kB\n" );
        fs::create_symlink( tree.root / "proc/meminfo_real", tree.root / "proc/meminfo", ec );
        CHECK( t, !sensors.poll( 4000000ULL, true ).meminfo_ok );
        fs::remove( tree.root / "proc/meminfo", ec );
        tree.write_file( "proc/meminfo", "MemAvailable: 1200000 kB\nCmaFree: 300000 kB\n" );

        // 4. Core memory.current missing/unparseable & non-core memory.events missing -> cgroup_ok = false -> code 14.
        fs::remove( tree.root / "cgroup/core/memory.current", ec );
        const GuardSensorSample s_no_cg_cur = sensors.poll( 4500000ULL, true );
        CHECK( t, !s_no_cg_cur.cgroup_ok );
        CHECK( t, run_warm_then_sample( healthy, s_no_cg_cur ).reason == GuardStopReason::SensorUnavailable );
        tree.write_file( "cgroup/core/memory.current", "bad_bytes\n" );
        CHECK( t, !sensors.poll( 4600000ULL, true ).cgroup_ok );
        tree.write_file( "cgroup/core/memory.current", "209715200\n" );

        fs::remove( tree.root / "cgroup/voice/memory.events", ec );
        const GuardSensorSample s_no_voice_ev = sensors.poll( 5000000ULL, true );
        CHECK( t, !s_no_voice_ev.cgroup_ok );
        CHECK( t, run_warm_then_sample( healthy, s_no_voice_ev ).reason == GuardStopReason::SensorUnavailable );
        tree.write_file( "cgroup/voice/memory.events", "low 0\nhigh 0\nmax 0\noom 2\noom_kill 0\n" );

        fs::remove( tree.root / "cgroup/curiosity/memory.current", ec );
        CHECK( t, !sensors.poll( 5200000ULL, true ).cgroup_ok );
        tree.write_file( "cgroup/curiosity/memory.current", "31457280\n" );

        fs::remove( tree.root / "cgroup/core/memory.events", ec );
        CHECK( t, !sensors.poll( 5400000ULL, true ).cgroup_ok );

        // 5. Missing one of the 5 RK3588 thermal zones at init -> poll fails closed (thermal_ok = false).
        const TempSensorTree tree_4z( "four_zones" );
        tree_4z.seed_healthy_tree();
        fs::remove_all( tree_4z.root / "sys/class/thermal/thermal_zone4", ec );
        const OwnedPaths paths_4z = make_paths( tree_4z );
        GuardSensors sensors_4z {};
        CHECK( t, sensors_4z.init( make_cfg( paths_4z ) ).ok() );
        CHECK( t, !sensors_4z.poll( 1000000ULL, false ).thermal_ok );
    }

    void test_multi_service_oom_growth_and_decrease_or_recreate( TestRun& t )
    {
        const TempSensorTree tree( "multi_cg" );
        tree.seed_healthy_tree();
        const OwnedPaths paths = make_paths( tree );
        GuardSensors sensors {};
        CHECK( t, sensors.init( make_cfg( paths ) ).ok() );
        CHECK( t, sensors.capture_slot_baseline().ok() );
        CHECK_EQ( t, sensors.cgroup_service_count(), 3u );
        CHECK( t, sensors.cgroup_baseline_valid() );

        const GuardSensorSample s0 = sensors.poll( 1000000ULL, true );
        CHECK( t, s0.cgroup_ok );
        CHECK_EQ( t, s0.cgroup_mem_kib, 204800u );
        CHECK_EQ( t, sensors.last_service_mem_kib( 0u ), 204800u );
        CHECK_EQ( t, sensors.last_service_mem_kib( 1u ), 51200u );
        CHECK_EQ( t, sensors.last_service_mem_kib( 2u ), 30720u );
        CHECK_EQ( t, s0.cgroup_oom_delta, 0ULL );
        CHECK_EQ( t, s0.cgroup_oom_kill_delta, 0ULL );

        // Growth of oom and oom_kill on a NON-core service (voice + curiosity) -> summed -> code 11!
        tree.write_file( "cgroup/voice/memory.events", "low 0\nhigh 0\nmax 0\noom 4\noom_kill 1\n" );
        tree.write_file( "cgroup/curiosity/memory.events", "low 0\nhigh 0\nmax 0\noom 1\noom_kill 0\n" );
        const GuardSensorSample s_grow = sensors.poll( 2000000ULL, true );
        CHECK( t, s_grow.cgroup_ok );
        CHECK_EQ( t, s_grow.cgroup_mem_kib, 204800u );
        CHECK_EQ( t, s_grow.cgroup_oom_delta, 3ULL );
        CHECK_EQ( t, s_grow.cgroup_oom_kill_delta, 1ULL );
        const GuardDecision dec_oom = run_warm_then_sample( s0, s_grow );
        CHECK( t, dec_oom.state == GuardState::Stop && dec_oom.reason == GuardStopReason::MemoryOrOom );

        // Item 6: OOM counter decrease (even to 0!) -> sensor fault (cgroup_ok = false -> code 14), NOT normal!
        tree.write_file( "cgroup/voice/memory.events", "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n" );
        const GuardSensorSample s_dec = sensors.poll( 3000000ULL, true );
        CHECK( t, !s_dec.cgroup_ok );
        CHECK_EQ( t, s_dec.cgroup_oom_delta, 0ULL );
        CHECK_EQ( t, s_dec.cgroup_oom_kill_delta, 0ULL );
        const GuardDecision dec_drop = run_warm_then_sample( s0, s_dec );
        CHECK( t, dec_drop.state == GuardState::Stop && dec_drop.reason == GuardStopReason::SensorUnavailable );

        // Item 6: Recreated memory.events file (distinct inode via rename, even with same counters) -> code 14!
        const TempSensorTree tree_ino( "cg_ino" );
        tree_ino.seed_healthy_tree();
        const OwnedPaths paths_ino = make_paths( tree_ino );
        GuardSensors sensors_ino {};
        CHECK( t, sensors_ino.init( make_cfg( paths_ino ) ).ok() );
        CHECK( t, sensors_ino.capture_slot_baseline().ok() );
        const GuardSensorSample ok_ino = sensors_ino.poll( 1000000ULL, true );
        CHECK( t, ok_ino.cgroup_ok );

        tree_ino.write_file( "cgroup/curiosity/memory.events.new", "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n" );
        std::error_code ec {};
        fs::rename( tree_ino.root / "cgroup/curiosity/memory.events.new",
                    tree_ino.root / "cgroup/curiosity/memory.events", ec );
        CHECK( t, !ec );
        const GuardSensorSample s_recreate = sensors_ino.poll( 2000000ULL, true );
        CHECK( t, !s_recreate.cgroup_ok );
        const GuardDecision dec_ino = run_warm_then_sample( ok_ino, s_recreate );
        CHECK( t, dec_ino.state == GuardState::Stop && dec_ino.reason == GuardStopReason::SensorUnavailable );
    }

    void test_slot_integrity_and_liveness( TestRun& t )
    {
        const TempSensorTree tree( "slot_pid" );
        tree.seed_healthy_tree();
        const OwnedPaths paths = make_paths( tree );
        GuardSensors sensors {};
        CHECK( t, sensors.init( make_cfg( paths ) ).ok() );

        // Polling before baseline fails closed (slot_check_ok=false) regardless of do_check_slots.
        CHECK( t, !GuardSensors {}.poll( 1000000ULL, false ).slot_check_ok );
        CHECK( t, !sensors.poll( 1000000ULL, false ).slot_check_ok );
        CHECK( t, !sensors.poll( 1000000ULL, true ).slot_check_ok );
        CHECK( t, sensors.capture_slot_baseline().ok() );
        CHECK( t, sensors.poll( 1500000ULL, false ).slot_check_ok );
        const GuardSensorSample clean = sensors.poll( 2000000ULL, true );
        CHECK( t, clean.slot_check_ok && !clean.slot_tampered );

        // 1. Modified size -> slot_tampered -> code 12.
        tree.write_file( "state/slot_A.bion", "SLOT_A_MODIFIED_LONGER" );
        const GuardSensorSample mod_sz = sensors.poll( 3000000ULL, true );
        CHECK( t, mod_sz.slot_tampered );
        CHECK( t, run_warm_then_sample( clean, mod_sz ).reason == GuardStopReason::DiskWriteOrHash );

        // 2. Modified mtime only (same size & inode) -> slot_tampered -> code 12.
        CHECK( t, sensors.capture_slot_baseline().ok() );
        const std::array<struct timespec, 2> times = { { { 1700000000, 111 }, { 1700000123, 222 } } };
        CHECK_EQ( t, ::utimensat( AT_FDCWD, ( tree.root / "state/slot_A.bion" ).c_str(), times.data(), AT_SYMLINK_NOFOLLOW ),
                  0 );
        const GuardSensorSample mod_mt = sensors.poll( 3500000ULL, true );
        CHECK( t, mod_mt.slot_tampered );
        CHECK( t, run_warm_then_sample( clean, mod_mt ).reason == GuardStopReason::DiskWriteOrHash );

        // 3. Replaced with new inode (same bytes via rename) -> slot_tampered -> code 12.
        CHECK( t, sensors.capture_slot_baseline().ok() );
        tree.write_file( "state/slot_A.new", "SLOT_A_MODIFIED_LONGER" );
        std::error_code ec {};
        fs::rename( tree.root / "state/slot_A.new", tree.root / "state/slot_A.bion", ec );
        const GuardSensorSample rep_ino = sensors.poll( 4000000ULL, true );
        CHECK( t, rep_ino.slot_tampered );
        CHECK( t, run_warm_then_sample( clean, rep_ino ).reason == GuardStopReason::DiskWriteOrHash );

        // 4. Replaced with symlink -> slot_tampered -> code 12, AND rejected at capture_slot_baseline!
        CHECK( t, sensors.capture_slot_baseline().ok() );
        tree.write_file( "state/slot_A_copy", "SLOT_A_MODIFIED_LONGER" );
        fs::remove( tree.root / "state/slot_A.bion", ec );
        fs::create_symlink( tree.root / "state/slot_A_copy", tree.root / "state/slot_A.bion", ec );
        const GuardSensorSample sym = sensors.poll( 4500000ULL, true );
        CHECK( t, sym.slot_tampered );
        CHECK( t, run_warm_then_sample( clean, sym ).reason == GuardStopReason::DiskWriteOrHash );
        CHECK( t, !sensors.capture_slot_baseline().ok() );

        // 5. Deleted slot -> slot_tampered -> code 12; both deleted -> baseline capture rejected.
        fs::remove( tree.root / "state/slot_A.bion", ec );
        tree.write_file( "state/slot_A.bion", "SLOT_A_RESTORED" );
        CHECK( t, sensors.capture_slot_baseline().ok() );
        fs::remove( tree.root / "state/slot_B.bion", ec );
        const GuardSensorSample del = sensors.poll( 5000000ULL, true );
        CHECK( t, del.slot_tampered );
        CHECK( t, run_warm_then_sample( clean, del ).reason == GuardStopReason::DiskWriteOrHash );
        fs::remove( tree.root / "state/slot_A.bion", ec );
        CHECK( t, !sensors.capture_slot_baseline().ok() );

        // 6. Process liveness: running vs zombie vs missing vs pid <= 0.
        CHECK( t, sensors.is_core_alive( 1234 ) );
        CHECK( t, !sensors.is_core_alive( 0 ) );
        CHECK( t, !sensors.is_core_alive( -5 ) );
        CHECK( t, !sensors.is_core_alive( 9999 ) );
        tree.write_file( "proc/1234/stat", "1234 (light_ai) Z 1 1234 1234\n" );
        CHECK( t, !sensors.is_core_alive( 1234 ) );
    }

    void test_thermal_81c_and_explicit_paths_e2e( TestRun& t )
    {
        const TempSensorTree tree( "e2e" );
        tree.seed_healthy_tree();
        const OwnedPaths paths = make_paths( tree );
        GuardSensors sensors {};
        CHECK( t, sensors.init( make_cfg( paths ) ).ok() );
        CHECK( t, sensors.capture_slot_baseline().ok() );

        const GuardLimits lim {};
        GuardEvalState st {};
        const GuardSensorSample s0 = sensors.poll( 1000000000ULL, true );
        CHECK_EQ( t, s0.sample_seq, 1ULL );
        const GuardTickInput tick0 = make_rule_tick( 1000000000ULL, 2u, s0 );
        const GuardDecision d0 = light_ai::guard::evaluate_guard_tick( lim, tick0, st );
        CHECK( t, d0.state == GuardState::Run );
        CHECK( t, !d0.latched );

        // 81.0 C on fake SoC zone -> latches Temperature (code 10).
        tree.write_file( "sys/class/thermal/thermal_zone0/temp", "81000\n" );
        const GuardSensorSample s1 = sensors.poll( 1100000000ULL, true );
        CHECK_EQ( t, s1.sample_seq, 2ULL );
        CHECK( t, s1.thermal_ok );
        CHECK_NEAR( t, s1.max_temp_c, 81.0f, 0.1f );
        const GuardTickInput tick1 = make_rule_tick( 1100000000ULL, 4u, s1 );
        const GuardDecision d1 = light_ai::guard::evaluate_guard_tick( lim, tick1, st );
        CHECK( t, d1.state == GuardState::Stop );
        CHECK( t, d1.latched );
        CHECK( t, d1.reason == GuardStopReason::Temperature );

        // Explicit thermal_temp_paths + explicit slot_files mode.
        GuardSensors exp_sensors {};
        GuardSensorsConfig exp_cfg {};
        const std::string th0 = ( tree.root / "sys/class/thermal/thermal_zone0/temp" ).string();
        const std::string sl0 = ( tree.root / "state/slot_A.bion" ).string();
        CHECK( t, exp_cfg.add_thermal_temp_path( th0 ) );
        exp_cfg.proc_root = paths.proc;
        exp_cfg.meminfo_path = paths.meminfo;
        exp_cfg.cgroup_dir = paths.cg_core;
        CHECK( t, exp_cfg.add_slot_file( sl0 ) );
        CHECK( t, exp_sensors.init( exp_cfg ).ok() );
        CHECK( t, exp_sensors.capture_slot_baseline().ok() );
        const GuardSensorSample s_exp = exp_sensors.poll( 1200000000ULL, true );
        CHECK_EQ( t, s_exp.sample_seq, 1ULL );
        CHECK( t, s_exp.thermal_ok );
        CHECK( t, s_exp.meminfo_ok );
        CHECK( t, s_exp.cgroup_ok );
        CHECK( t, s_exp.slot_check_ok );
        CHECK( t, !s_exp.slot_tampered );
        CHECK_NEAR( t, s_exp.max_temp_c, 81.0f, 0.1f );

        // Default empty config must be rejected (no silent /sys or /proc fallback).
        const GuardSensorsConfig empty_cfg {};
        CHECK( t, !exp_sensors.init( empty_cfg ).ok() );
    }
}  // namespace

void test_aurora_guard_sensors( TestRun& t )
{
    test_pure_sensor_parsers( t );
    test_missing_and_malformed_sensors_one_by_one( t );
    test_multi_service_oom_growth_and_decrease_or_recreate( t );
    test_slot_integrity_and_liveness( t );
    test_thermal_81c_and_explicit_paths_e2e( t );
}
