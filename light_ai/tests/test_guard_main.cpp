// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <signal.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "guard_daemon.hpp"
#include "guard_incident.hpp"
#include "guard_link_socket.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"
#include "sys/core_ipc_shm.hpp"
#include "sys/sd_watchdog.hpp"

namespace
{
    namespace fs = std::filesystem;
    using ipc::GuardControlShm;
    using ipc::GuardState;
    using ipc::GuardStopReason;
    using ipc::SeqlockBox;
    using ipc::TelemetrySnapshotShm;
    using light_ai::guard::GuardDaemon;
    using light_ai::guard::GuardDaemonConfig;
    using light_ai::guard::GuardDecision;
    using light_ai::guard::GuardIncidentMeta;
    using light_ai::guard::GuardLinkConfig;
    using light_ai::guard::GuardLinkPollResult;
    using light_ai::guard::GuardLinkSocket;
    using light_ai::guard::GuardSensorSample;
    using light_ai::guard::GuardSnapshotRing;
    using light_ai::guard::HostWireSession;
    using light_ai::platform::UniqueFd;

    struct GuardTestFixture
    {
        explicit GuardTestFixture( const char* const suffix )
            : root( fs::temp_directory_path() /
                    ( std::string( "light_ai_test_guard_main_" ) + std::to_string( ::getpid() ) + "_" + suffix ) )
            , telem_shm_name( "/light_ai_tg_telem_" + std::to_string( ::getpid() ) + "_" + suffix )
            , guard_shm_name( "/light_ai_tg_ctrl_" + std::to_string( ::getpid() ) + "_" + suffix )
        {
            std::error_code ec {};
            fs::remove_all( root, ec );
            fs::create_directories( root / "sys/class/thermal", ec );
            fs::create_directories( root / "proc/1234", ec );
            fs::create_directories( root / "cgroup/core", ec );
            fs::create_directories( root / "cgroup/voice", ec );
            fs::create_directories( root / "state", ec );
            fs::create_directories( root / "incidents", ec );
            fs::create_directories( root / "run", ec );
            static_cast<void>( ::shm_unlink( telem_shm_name.c_str() ) );
            static_cast<void>( ::shm_unlink( guard_shm_name.c_str() ) );
        }

        ~GuardTestFixture()
        {
            if ( telem_box != nullptr )
            {
                static_cast<void>( ::munmap( telem_box, sizeof( SeqlockBox<TelemetrySnapshotShm> ) ) );
                telem_box = nullptr;
            }
            telem_fd.reset();
            static_cast<void>( ::shm_unlink( telem_shm_name.c_str() ) );
            static_cast<void>( ::shm_unlink( guard_shm_name.c_str() ) );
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

        void seed_healthy_env() const
        {
            const std::array<const char*, 5u> types = {
                "soc-thermal\n", "bigcore0-thermal\n", "bigcore1-thermal\n", "gpu-thermal\n", "npu-thermal\n",
            };
            const std::array<const char*, 5u> temps = {
                "50000\n", "51000\n", "52000\n", "49000\n", "48000\n",
            };
            for ( std::size_t i = 0u; i < types.size(); ++i )
            {
                const std::string zdir = "sys/class/thermal/thermal_zone" + std::to_string( i );
                write_file( zdir + "/type", types[i] );
                write_file( zdir + "/temp", temps[i] );
            }
            write_file( "proc/meminfo", "MemAvailable: 1500000 kB\nCmaFree: 300000 kB\n" );
            write_file( "cgroup/core/memory.current", "209715200\n" );
            write_file( "cgroup/core/memory.events", "low 0\noom 0\noom_kill 0\n" );
            write_file( "cgroup/voice/memory.current", "52428800\n" );
            write_file( "cgroup/voice/memory.events", "low 0\noom 0\noom_kill 0\n" );
            write_file( "state/slot_A.bion", "APPROVED_SLOT_A_DATA" );
            write_file( "state/slot_B.bion", "APPROVED_SLOT_B_DATA" );
            write_file( "proc/1234/stat", "1234 (light_ai) S 1 1234 1234 0\n" );
            write_file( "cgroup/core/cgroup.procs", "1234\n" );
            write_file( "limits.ini",
                        "[timers]\narming_timeout_ms = 60000\ntelemetry_stale_ms = 1000\n"
                        "host_heartbeat_timeout_ms = 5000\n"
                        "[system]\ntemp_max_c = 80.0\n" );
        }

        bool create_telem_shm() noexcept
        {
            void* ptr = nullptr;
            bool created = false;
            const Status st = light_ai::sys::open_or_create_shm_rw(
                telem_shm_name, sizeof( SeqlockBox<TelemetrySnapshotShm> ), 0640u, ptr, telem_fd, created, nullptr );
            if ( !st.ok() )
            {
                return false;
            }
            telem_box = static_cast<SeqlockBox<TelemetrySnapshotShm>*>( ptr );
            return true;
        }

        void publish_healthy_telem( const uint64_t ts_mono_ns, const uint64_t session_id, const uint64_t lesson_seq,
                                    const uint32_t trial_idx, const uint32_t train_state = 1u ) const noexcept
        {
            if ( telem_box == nullptr )
            {
                return;
            }
            TelemetrySnapshotShm snap {};
            snap.abi_magic = ipc::kTelemetryMagic;
            snap.abi_version = ipc::kTelemetryAbiVersion;
            snap.ts_mono_ns = ts_mono_ns;
            snap.ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtTraining;
            snap.train_session_id = session_id;
            snap.train_lesson_seq = lesson_seq;
            snap.train_trial_idx = trial_idx;
            snap.train_state = train_state;
            snap.w_curr_fnv1a = 0xCAFEBABE12345678ULL;
            snap.w_min = 0.30f;
            snap.w_p50 = 0.85f;
            snap.w_max = 1.60f;
            snap.w_sat_frac = 0.01f;
            snap.dw_max_abs = 0.002f;
            snap.w_hot_bytes = 262144u;
            snap.ion_drift_max = 1.0e-11f;
            snap.rate_hz_win = 15.0f;
            snap.rt_p99_jitter_ms = 0.3f;
            ipc::seqlock_write( *telem_box, snap );
        }

        GuardDaemonConfig make_config( const bool host_hb_req ) const
        {
            GuardDaemonConfig cfg {};
            cfg.config_path = ( root / "limits.ini" ).string();
            cfg.telem_shm_name = telem_shm_name;
            cfg.guard_shm_name = guard_shm_name;
            cfg.socket_path = ( root / "run/link.sock" ).string();
            cfg.incident_dir = ( root / "incidents" ).string();
            cfg.sysfs_root = ( root / "sys" ).string();
            cfg.proc_root = ( root / "proc" ).string();
            cfg.meminfo_path = ( root / "proc/meminfo" ).string();
            cfg.cgroup_dir = ( root / "cgroup/core" ).string();
            cfg.extra_cgroup_dirs.push_back( ( root / "cgroup/voice" ).string() );
            cfg.state_dir = ( root / "state" ).string();
            cfg.host_hb_required = host_hb_req;
            cfg.enforce_peer_uid = true;
            cfg.allowed_peer_uid = static_cast<uint32_t>( ::geteuid() );
            cfg.has_allowed_peer_uid = true;
            cfg.unlink_guard_shm_on_close = false;
            return cfg;
        }

    public:
        fs::path root {};
        std::string telem_shm_name {};
        std::string guard_shm_name {};
        UniqueFd telem_fd {};
        SeqlockBox<TelemetrySnapshotShm>* telem_box = nullptr;
    };

    bool read_guard_ctrl_shm( const std::string& shm_name, GuardControlShm& out ) noexcept
    {
        const UniqueFd fd( ::shm_open( shm_name.c_str(), O_RDONLY | O_CLOEXEC, 0 ) );
        if ( !fd.valid() )
        {
            return false;
        }
        void* const ptr = ::mmap( nullptr, sizeof( SeqlockBox<GuardControlShm> ), PROT_READ, MAP_SHARED, fd.get(), 0 );
        if ( ptr == reinterpret_cast<void*>( -1 ) || ptr == nullptr )
        {
            return false;
        }
        const auto* const box = static_cast<const SeqlockBox<GuardControlShm>*>( ptr );
        const bool ok = ipc::seqlock_read( *box, out, 5u );
        static_cast<void>( ::munmap( ptr, sizeof( SeqlockBox<GuardControlShm> ) ) );
        return ok;
    }

    UniqueFd connect_unix_client( const std::string& socket_path ) noexcept
    {
        UniqueFd fd( ::socket( AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0 ) );
        if ( !fd.valid() || socket_path.size() >= sizeof( sockaddr_un::sun_path ) )
        {
            return UniqueFd {};
        }
        sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::memcpy( addr.sun_path, socket_path.data(), socket_path.size() );
        if ( ::connect( fd.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) != 0 )
        {
            return UniqueFd {};
        }
        return fd;
    }

    bool send_all_str( const int fd, const std::string_view msg ) noexcept
    {
        const ssize_t n = ::send( fd, msg.data(), msg.size(), MSG_NOSIGNAL );
        return n == static_cast<ssize_t>( msg.size() );
    }

    std::string read_file_text( const std::string& path )
    {
        const std::ifstream ifs( path );
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    }

    bool seed_stale_run_shm( const std::string& shm_name ) noexcept
    {
        void* ptr = nullptr;
        UniqueFd fd {};
        bool created = false;
        const Status st = light_ai::sys::open_or_create_shm_rw(
            shm_name, sizeof( SeqlockBox<GuardControlShm> ), 0640u, ptr, fd, created, nullptr );
        if ( !st.ok() )
        {
            return false;
        }
        GuardControlShm stale {};
        stale.magic = ipc::kGuardMagic;
        stale.version = ipc::kGuardAbiVersion;
        stale.state = static_cast<uint32_t>( GuardState::Run );
        stale.guard_beat_mono_ns = 999999ULL;
        ipc::seqlock_write( *static_cast<SeqlockBox<GuardControlShm>*>( ptr ), stale );
        std::size_t bytes = sizeof( SeqlockBox<GuardControlShm> );
        light_ai::sys::close_shm_mapping( ptr, bytes, fd, shm_name, false );
        return true;
    }

    pid_t spawn_paused_child() noexcept
    {
        const pid_t child = ::fork();
        if ( child == 0 )
        {
            static_cast<void>( ::pause() );
            ::_exit( 0 );
        }
        return child;
    }

    bool kill_and_reap( const pid_t child ) noexcept
    {
        int wstatus = 0;
        return ::kill( child, SIGKILL ) == 0 && ::waitpid( child, &wstatus, 0 ) == child;
    }

    UniqueFd bind_notify_socket( const std::string& path ) noexcept
    {
        UniqueFd fd( ::socket( AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0 ) );
        if ( !fd.valid() || path.size() >= sizeof( sockaddr_un::sun_path ) )
        {
            return UniqueFd {};
        }
        sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::memcpy( addr.sun_path, path.data(), path.size() );
        if ( ::bind( fd.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) != 0 )
        {
            return UniqueFd {};
        }
        return fd;
    }

    std::vector<std::string> drain_datagrams( const int fd )
    {
        std::vector<std::string> out {};
        std::array<char, 64u> buf {};
        for ( ssize_t n = ::recv( fd, buf.data(), buf.size(), MSG_DONTWAIT ); n > 0;
              n = ::recv( fd, buf.data(), buf.size(), MSG_DONTWAIT ) )
        {
            out.emplace_back( buf.data(), static_cast<std::size_t>( n ) );
        }
        return out;
    }

    void test_cli_parser_and_stale_shm_arming( TestRun& t )
    {
        GuardDaemonConfig parsed {};
        bool help = false;
        const std::vector<std::string_view> argv_ok = {
            "aurora-guard", "--config", "/tmp/a.ini", "--shm-name", "/t1", "--guard-shm-name", "/g1",
            "--extra-cgroup-dir", "/cg/v", "--slot-file", "/s/a.bion", "--core-pid", "42",
            "--allowed-uid", "1000", "--post-300k", "--no-host-hb",
        };
        CHECK( t, light_ai::guard::parse_guard_cli( argv_ok, parsed, help ).ok() );
        CHECK( t, !help );
        CHECK_STR_EQ( t, parsed.config_path, "/tmp/a.ini" );
        CHECK_STR_EQ( t, parsed.telem_shm_name, "/t1" );
        CHECK_STR_EQ( t, parsed.guard_shm_name, "/g1" );
        CHECK_EQ( t, parsed.core_pid, 42 );
        CHECK_EQ( t, parsed.allowed_peer_uid, 1000u );
        CHECK( t, parsed.post_300k_profile );
        CHECK( t, !parsed.host_hb_required );
        CHECK_EQ( t, parsed.extra_cgroup_dirs.size(), 1u );
        CHECK_EQ( t, parsed.slot_files.size(), 1u );

        const std::vector<std::string_view> argv_bad = { "aurora-guard", "--unknown-flag", "1" };
        CHECK( t, !light_ai::guard::parse_guard_cli( argv_bad, parsed, help ).ok() );

        // B.7: Pre-populate GuardControlShm with stale GuardState::Run -> init MUST overwrite to Arming!
        const GuardTestFixture fx( "stale_arm" );
        fx.seed_healthy_env();
        CHECK( t, seed_stale_run_shm( fx.guard_shm_name ) );

        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );
        GuardDaemon daemon {};
        CHECK( t, daemon.init( fx.make_config( true ), log ).ok() );

        GuardControlShm after {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, after ) );
        CHECK_EQ( t, after.magic, ipc::kGuardMagic );
        CHECK_EQ( t, after.version, ipc::kGuardAbiVersion );
        CHECK_EQ( t, after.state, static_cast<uint32_t>( GuardState::Arming ) );
        CHECK_EQ( t, after.latch, 0u );
        CHECK_EQ( t, after.limits_crc32c, daemon.limits_crc32c() );
    }

    void test_arming_before_hb_mid_tick_hb_and_timeout( TestRun& t )
    {
        GuardTestFixture fx( "hb_flow" );
        fx.seed_healthy_env();
        CHECK( t, fx.create_telem_shm() );
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );

        GuardDaemon daemon {};
        const GuardDaemonConfig cfg = fx.make_config( true );
        CHECK( t, daemon.init( cfg, log ).ok() );

        // Pravka 1 #4: Before first HB (even at +8 s > 5 s HB timeout with fresh telem), stay in Arming.
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 77ULL, 5ULL, 12u );
        const GuardDecision d_arm1 = daemon.step_once();
        CHECK( t, d_arm1.state == GuardState::Arming );
        CHECK( t, !d_arm1.latched );
        const uint64_t offset_8s = 8000ULL * 1000000ULL;
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns() + offset_8s, 77ULL, 5ULL, 12u );
        const GuardDecision d_arm2 = daemon.step_once( nullptr, offset_8s );
        CHECK( t, d_arm2.state == GuardState::Arming );
        CHECK( t, !d_arm2.latched );

        // Pravka 1 #3: Heartbeat arrives right before/during tick -> now_mono_ns >= last_host_rx_mono_ns -> Run!
        const UniqueFd cli = connect_unix_client( cfg.socket_path );
        CHECK( t, cli.valid() );
        CHECK( t, send_all_str( cli.get(), "HB,1,sess_mid_tick,1,1000\n" ) );
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 77ULL, 5ULL, 13u );
        uint64_t tick_now = 0ULL;
        const GuardDecision d_run = daemon.step_once( &tick_now, 0ULL );
        CHECK( t, daemon.host_hb_seen() );
        CHECK( t, daemon.last_host_rx_mono_ns() <= tick_now );
        CHECK( t, d_run.state == GuardState::Run );
        CHECK( t, !d_run.latched );

        // B.3: Stalled tick (no step_once called) MUST NOT advance guard_beat_mono_ns!
        GuardControlShm b1 {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, b1 ) );
        std::this_thread::sleep_for( std::chrono::milliseconds( 25 ) );
        GuardControlShm b2 {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, b2 ) );
        CHECK_EQ( t, b1.guard_beat_mono_ns, b2.guard_beat_mono_ns );

        // Host heartbeat gap > 5 s after first HB -> Stop code 8 (HostHeartbeatLost).
        const uint64_t offset_6s = 6000ULL * 1000000ULL;
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns() + offset_6s, 77ULL, 5ULL, 14u );
        const GuardDecision d_lost = daemon.step_once( nullptr, offset_6s );
        CHECK( t, d_lost.state == GuardState::Stop );
        CHECK( t, d_lost.latched );
        CHECK( t, d_lost.reason == GuardStopReason::HostHeartbeatLost );
    }

    void test_socket_peercred_malformed_and_oversized( TestRun& t )
    {
        const GuardTestFixture fx( "sock_sec" );
        const std::string sock_path = ( fx.root / "run/sec.sock" ).string();

        // 1. Foreign UID rejected via live kernel SO_PEERCRED (allowed_uid != geteuid()).
        GuardLinkSocket sock_uid {};
        GuardLinkConfig lcfg_uid {};
        lcfg_uid.socket_path = sock_path;
        lcfg_uid.allowed_uid = static_cast<uint32_t>( ::geteuid() ) + 1u;
        lcfg_uid.enforce_uid = true;
        CHECK( t, sock_uid.start( lcfg_uid ).ok() );

        const UniqueFd foreign_cli = connect_unix_client( sock_path );
        CHECK( t, foreign_cli.valid() );
        HostWireSession sess_uid {};
        GuardLinkPollResult res_uid {};
        sock_uid.poll_io( sess_uid, res_uid );
        CHECK( t, !sock_uid.has_client() );
        CHECK( t, sock_uid.rejected_peer_count() >= 1ULL );
        CHECK( t, !res_uid.hb_received );
        sock_uid.stop();

        // 2. Malformed line & oversized line (> kWireLineMaxBytes) rejected without blocking.
        GuardLinkSocket sock_ok {};
        GuardLinkConfig lcfg_ok {};
        lcfg_ok.socket_path = sock_path;
        lcfg_ok.allowed_uid = static_cast<uint32_t>( ::geteuid() );
        lcfg_ok.enforce_uid = true;
        CHECK( t, sock_ok.start( lcfg_ok ).ok() );

        const UniqueFd bad_cli = connect_unix_client( sock_path );
        CHECK( t, bad_cli.valid() );
        CHECK( t, send_all_str( bad_cli.get(), "NOT_A_VALID_CMD,99\n" ) );
        HostWireSession sess_bad {};
        GuardLinkPollResult res_bad {};
        sock_ok.poll_io( sess_bad, res_bad );
        CHECK( t, res_bad.stop_requested );
        CHECK( t, res_bad.stop_reason == GuardStopReason::HostHeartbeatLost );
        CHECK( t, sock_ok.malformed_line_count() >= 1ULL );

        const UniqueFd big_cli = connect_unix_client( sock_path );
        CHECK( t, big_cli.valid() );
        const std::string overlong( light_ai::guard::kWireLineMaxBytes + 20u, 'A' );
        CHECK( t, send_all_str( big_cli.get(), overlong ) );
        HostWireSession sess_big {};
        GuardLinkPollResult res_big {};
        sock_ok.poll_io( sess_big, res_big );
        CHECK( t, res_big.stop_requested );
        CHECK( t, res_big.stop_reason == GuardStopReason::HostHeartbeatLost );
        CHECK( t, !sock_ok.has_client() );
        sock_ok.stop();
    }

    void test_kill9_core_and_incident_failure_still_exits( TestRun& t )
    {
        GuardTestFixture fx( "kill9" );
        fx.seed_healthy_env();
        CHECK( t, fx.create_telem_shm() );

        const pid_t child = ::fork();
        if ( child == 0 )
        {
            static_cast<void>( ::pause() );
            ::_exit( 0 );
        }
        CHECK( t, child > 0 );

        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );

        GuardDaemonConfig cfg = fx.make_config( false );
        cfg.proc_root = "/proc";
        cfg.core_pid = static_cast<int32_t>( child );
        GuardDaemon daemon {};
        CHECK( t, daemon.init( cfg, log ).ok() );

        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 88ULL, 9ULL, 3u );
        const GuardDecision d_alive = daemon.step_once();
        CHECK( t, d_alive.state == GuardState::Run );
        CHECK( t, !d_alive.latched );

        // kill -9 child process and reap -> next tick MUST latch ProcessExited (code 7)!
        CHECK_EQ( t, ::kill( child, SIGKILL ), 0 );
        int wstatus = 0;
        CHECK_EQ( t, ::waitpid( child, &wstatus, 0 ), child );

        const GuardDecision d_dead = daemon.step_once();
        CHECK( t, d_dead.state == GuardState::Stop );
        CHECK( t, d_dead.latched );
        CHECK( t, d_dead.reason == GuardStopReason::ProcessExited );

        const int rc = daemon.finalize_stop( d_dead, log, nullptr );
        CHECK_EQ( t, rc, 17 );
        CHECK( t, !daemon.last_incident_path().empty() );
        const std::string json = read_file_text( daemon.last_incident_path() );
        CHECK( t, json.find( "\"reason_code\":7" ) != std::string::npos );
        CHECK( t, json.find( "\"reason_name\":\"process_exited\"" ) != std::string::npos );
        CHECK( t, json.find( "\"session_id\":88" ) != std::string::npos );
        CHECK( t, json.find( "\"lesson_seq\":9" ) != std::string::npos );
        CHECK( t, json.find( "\"trial_idx\":3" ) != std::string::npos );
        CHECK( t, json.find( "\"snapshots\":[{" ) != std::string::npos );

        // Incident on missing/unwritable directory MUST still publish Stop SHM and return non-zero!
        GuardDaemonConfig cfg_bad_dir = fx.make_config( false );
        cfg_bad_dir.incident_dir = ( fx.root / "nonexistent_dir" ).string();
        cfg_bad_dir.core_pid = static_cast<int32_t>( child );
        cfg_bad_dir.proc_root = "/proc";
        daemon.shutdown();
        CHECK( t, daemon.init( cfg_bad_dir, log ).ok() );
        const GuardDecision d_fail_inc = daemon.step_once();
        CHECK( t, d_fail_inc.reason == GuardStopReason::ProcessExited );
        const int rc_bad = daemon.finalize_stop( d_fail_inc, log, nullptr );
        CHECK_EQ( t, rc_bad, 17 );
        CHECK( t, daemon.last_incident_path().empty() );
        GuardControlShm ctrl {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Stop ) );
        CHECK_EQ( t, ctrl.latch, 1u );
        CHECK_EQ( t, ctrl.reason, static_cast<uint32_t>( GuardStopReason::ProcessExited ) );
    }

    void test_run_loop_sd_notify_and_81c_overheat( TestRun& t )
    {
        GuardTestFixture fx( "run_81c" );
        fx.seed_healthy_env();
        CHECK( t, fx.create_telem_shm() );
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 101ULL, 2ULL, 7u );
        // Overheat SoC zone to 81.0 C so run() latches Temperature (code 10) and exits non-zero immediately.
        fx.write_file( "sys/class/thermal/thermal_zone0/temp", "81000\n" );

        // Bind a temp AF_UNIX SOCK_DGRAM socket to verify READY=1, WATCHDOG=1, STOPPING=1.
        const std::string notify_path = ( fx.root / "run/notify.sock" ).string();
        const UniqueFd notify_fd = bind_notify_socket( notify_path );
        CHECK( t, notify_fd.valid() );

        SdWatchdog watchdog( notify_path.c_str(), "2000000", "" );
        CHECK( t, watchdog.active() );
        CHECK( t, watchdog.pinging() );

        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );
        GuardDaemon daemon {};
        CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );

        StopFlag stop {};
        const int rc = daemon.run( stop, watchdog, log );
        CHECK_EQ( t, rc, 20 );

        const std::vector<std::string> msgs = drain_datagrams( notify_fd.get() );
        CHECK( t, std::count( msgs.begin(), msgs.end(), "READY=1" ) == 1 );
        CHECK( t, std::count( msgs.begin(), msgs.end(), "WATCHDOG=1" ) >= 1 );
        CHECK( t, std::count( msgs.begin(), msgs.end(), "STOPPING=1" ) == 1 );

        GuardControlShm ctrl {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Stop ) );
        CHECK_EQ( t, ctrl.latch, 1u );
        CHECK_EQ( t, ctrl.reason, static_cast<uint32_t>( GuardStopReason::Temperature ) );
        CHECK( t, !daemon.last_incident_path().empty() );

        // Verify 10 s window filtering in GuardSnapshotRing -> write_guard_incident_json.
        GuardSnapshotRing ring {};
        CHECK( t, ring.init( 16u ).ok() );
        TelemetrySnapshotShm s_old {};
        s_old.seq = 2u;
        TelemetrySnapshotShm s_new {};
        s_new.seq = 4u;
        const GuardSensorSample ss {};
        ring.push( light_ai::guard::make_incident_snapshot( 1000000000ULL, s_old, ss ) );
        ring.push( light_ai::guard::make_incident_snapshot( 20000000000ULL, s_new, ss ) );
        GuardIncidentMeta meta {};
        meta.reason = GuardStopReason::Temperature;
        meta.stop_mono_ns = 25000000000ULL;
        std::string win_path {};
        CHECK( t, light_ai::guard::write_guard_incident_json( ( fx.root / "incidents" ).string(), meta, ring, &win_path )
                      .ok() );
        const std::string win_json = read_file_text( win_path );
        CHECK( t, win_json.find( "\"snapshot_count\":1" ) != std::string::npos );
        CHECK( t, win_json.find( "\"seq\":4" ) != std::string::npos );
        CHECK( t, win_json.find( "\"seq\":2" ) == std::string::npos );
        // Unreadable sensors serialize as null + *_ok=false, never as 0 C.
        CHECK( t, win_json.find( "\"max_temp_c\":null" ) != std::string::npos );
        CHECK( t, win_json.find( "\"thermal_ok\":false,\"meminfo_ok\":false,\"cgroup_ok\":false}" ) != std::string::npos );
    }

    void test_early_init_failure_never_leaves_stale_run( TestRun& t )
    {
        const GuardTestFixture fx( "early_fail" );
        fx.seed_healthy_env();
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );
        GuardDaemon daemon {};

        // No core PID source at all: code 7 can never be silently disabled.
        GuardDaemonConfig cfg_no_pid = fx.make_config( false );
        cfg_no_pid.cgroup_dir.clear();
        CHECK( t, seed_stale_run_shm( fx.guard_shm_name ) );
        const Status no_pid_st = daemon.init( cfg_no_pid, log );
        CHECK( t, no_pid_st.code() == Errc::Invalid );
        GuardControlShm ctrl {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Arming ) );

        GuardDaemonConfig cfg_no_limits = fx.make_config( false );
        cfg_no_limits.config_path = ( fx.root / "missing.ini" ).string();
        CHECK( t, seed_stale_run_shm( fx.guard_shm_name ) );
        CHECK( t, daemon.init( cfg_no_limits, log ).code() == Errc::Absent );
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Arming ) );
        CHECK_EQ( t, ctrl.latch, 0u );

        // Symlink config -> Errc::Failed (O_NOFOLLOW); softer-than-code INI -> Errc::Invalid.
        const std::string link_path = ( fx.root / "limits_link.ini" ).string();
        CHECK_EQ( t, ::symlink( ( fx.root / "limits.ini" ).c_str(), link_path.c_str() ), 0 );
        GuardDaemonConfig cfg_sym = fx.make_config( false );
        cfg_sym.config_path = link_path;
        CHECK( t, seed_stale_run_shm( fx.guard_shm_name ) );
        CHECK( t, daemon.init( cfg_sym, log ).code() == Errc::Failed );
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Arming ) );

        fx.write_file( "bad_limits.ini", "[system]\ntemp_max_c = 95.0\n" );
        GuardDaemonConfig cfg_bad = fx.make_config( false );
        cfg_bad.config_path = ( fx.root / "bad_limits.ini" ).string();
        CHECK( t, seed_stale_run_shm( fx.guard_shm_name ) );
        CHECK( t, daemon.init( cfg_bad, log ).code() == Errc::Invalid );
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Arming ) );
    }

    void test_missing_or_corrupt_pid_file_never_runs( TestRun& t )
    {
        GuardTestFixture fx( "pid_file" );
        fx.seed_healthy_env();
        CHECK( t, fx.create_telem_shm() );
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );

        // The pid file takes precedence: the live PID in cgroup.procs must not stand in for it.
        GuardDaemonConfig cfg = fx.make_config( false );
        cfg.core_pid_file = ( fx.root / "run/core.pid" ).string();
        GuardDaemon daemon {};
        CHECK( t, daemon.init( cfg, log ).ok() );

        // Missing, corrupt, then stale (dead process): healthy telemetry alone must not reach Run.
        const std::array<const char*, 3u> contents = { nullptr, "not_a_pid\n", "4321\n" };
        for ( const char* const text : contents )
        {
            if ( text != nullptr )
            {
                fx.write_file( "run/core.pid", text );
            }
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 55ULL, 1ULL, 1u );
            const GuardDecision d = daemon.step_once();
            CHECK( t, d.state == GuardState::Arming );
            CHECK( t, !d.latched );
        }

        const uint64_t offset_61s = 61000ULL * 1000000ULL;
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns() + offset_61s, 55ULL, 1ULL, 2u );
        const GuardDecision d_timeout = daemon.step_once( nullptr, offset_61s );
        CHECK( t, d_timeout.state == GuardState::Stop );
        CHECK( t, d_timeout.latched );
        CHECK( t, d_timeout.reason == GuardStopReason::TelemetryStale );
    }

    void test_pid_file_core_stays_tracked_in_run( TestRun& t )
    {
        GuardTestFixture fx( "pid_run" );
        fx.seed_healthy_env();
        CHECK( t, fx.create_telem_shm() );
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );

        const pid_t child = spawn_paused_child();
        CHECK( t, child > 0 );
        fx.write_file( "run/core.pid", std::to_string( child ) + "\n" );
        GuardDaemonConfig cfg = fx.make_config( false );
        cfg.proc_root = "/proc";
        cfg.core_pid_file = ( fx.root / "run/core.pid" ).string();
        GuardDaemon daemon {};
        CHECK( t, daemon.init( cfg, log ).ok() );
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 77ULL, 1ULL, 1u );
        CHECK( t, daemon.step_once().state == GuardState::Run );

        // A corrupt pid file in Run does not drop the tracked PID: its death is still seen.
        fx.write_file( "run/core.pid", "garbage\n" );
        CHECK( t, daemon.step_once().state == GuardState::Run );
        CHECK( t, kill_and_reap( child ) );
        const GuardDecision d = daemon.step_once();
        CHECK( t, d.state == GuardState::Stop );
        CHECK( t, d.reason == GuardStopReason::ProcessExited );
        CHECK_EQ( t, daemon.finalize_stop( d, log, nullptr ), 17 );
    }

    void test_arming_timeout_without_telemetry_stops( TestRun& t )
    {
        const GuardTestFixture fx( "arm_timeout" );
        fx.seed_healthy_env();
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );
        GuardDaemon daemon {};
        CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );

        // The 60 s arming window opens at the first tick.
        CHECK( t, daemon.step_once().state == GuardState::Arming );
        const uint64_t offset_59s = 59000ULL * 1000000ULL;
        CHECK( t, daemon.step_once( nullptr, offset_59s ).state == GuardState::Arming );
        const uint64_t offset_61s = 61000ULL * 1000000ULL;
        const GuardDecision d = daemon.step_once( nullptr, offset_61s );
        CHECK( t, d.state == GuardState::Stop );
        CHECK( t, d.latched );
        CHECK( t, d.reason == GuardStopReason::TelemetryStale );
        CHECK_EQ( t, daemon.finalize_stop( d, log, nullptr ), 10 + static_cast<int>( GuardStopReason::TelemetryStale ) );
    }

    void test_cgroup_procs_discovery_and_kill9( TestRun& t )
    {
        GuardTestFixture fx( "cg_procs" );
        fx.seed_healthy_env();
        fx.write_file( "cgroup/core/cgroup.procs", "" );
        CHECK( t, fx.create_telem_shm() );
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );

        GuardDaemonConfig cfg = fx.make_config( false );
        cfg.proc_root = "/proc";
        GuardDaemon daemon {};
        CHECK( t, daemon.init( cfg, log ).ok() );

        // Core not started yet: cgroup.procs is empty, so the guard waits in Arming.
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 66ULL, 1ULL, 1u );
        CHECK( t, daemon.step_once().state == GuardState::Arming );

        const pid_t child = spawn_paused_child();
        CHECK( t, child > 0 );
        fx.write_file( "cgroup/core/cgroup.procs", "0\n" + std::to_string( child ) + "\n" );
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 66ULL, 1ULL, 2u );
        CHECK( t, daemon.step_once().state == GuardState::Run );

        // The PID stays tracked after the listing changes; only the process itself matters.
        fx.write_file( "cgroup/core/cgroup.procs", "1234\n" );
        CHECK( t, daemon.step_once().state == GuardState::Run );
        CHECK( t, kill_and_reap( child ) );
        const GuardDecision d_dead = daemon.step_once();
        CHECK( t, d_dead.state == GuardState::Stop );
        CHECK( t, d_dead.reason == GuardStopReason::ProcessExited );
        CHECK_EQ( t, daemon.finalize_stop( d_dead, log, nullptr ), 17 );
    }

    void test_core_exit_during_arming_stops( TestRun& t )
    {
        const GuardTestFixture fx( "arm_exit" );
        fx.seed_healthy_env();
        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );
        // Explicit --core-pid preserves strict Arming stop on death (unchanged by cgroup.procs helper re-scan).
        GuardDaemonConfig cfg = fx.make_config( false );
        cfg.core_pid = 1234;
        GuardDaemon daemon {};
        CHECK( t, daemon.init( cfg, log ).ok() );
        CHECK( t, daemon.step_once().state == GuardState::Arming );

        fx.write_file( "proc/1234/stat", "1234 (light_ai) Z 1 1234 1234 0\n" );
        const GuardDecision d = daemon.step_once();
        CHECK( t, d.state == GuardState::Stop );
        CHECK( t, d.reason == GuardStopReason::ProcessExited );
    }

    void test_stop_flag_exit_26_and_periodic_watchdog( TestRun& t )
    {
        GuardTestFixture fx( "sigterm" );
        fx.seed_healthy_env();
        CHECK( t, fx.create_telem_shm() );
        const std::string notify_path = ( fx.root / "run/notify.sock" ).string();
        const UniqueFd notify_fd = bind_notify_socket( notify_path );
        CHECK( t, notify_fd.valid() );
        // WatchdogSec = 200 ms -> ping every 100 ms.
        SdWatchdog watchdog( notify_path.c_str(), "200000", "" );
        CHECK( t, watchdog.pinging() );

        std::ostringstream sink_out {};
        std::ostringstream sink_err {};
        const Log log( sink_out, sink_err, Log::Level::Error );
        GuardDaemon daemon {};
        CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );
        fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 111ULL, 1ULL, 1u );

        StopFlag stop {};
        int rc = 0;
        std::thread runner( [&daemon, &stop, &watchdog, &log, &rc]() { rc = daemon.run( stop, watchdog, log ); } );
        std::this_thread::sleep_for( std::chrono::milliseconds( 350 ) );
        stop.request();
        runner.join();
        CHECK_EQ( t, rc, 26 );

        const std::vector<std::string> msgs = drain_datagrams( notify_fd.get() );
        CHECK( t, !msgs.empty() && msgs.front() == "READY=1" );
        CHECK( t, std::count( msgs.begin(), msgs.end(), "WATCHDOG=1" ) >= 2 );
        GuardControlShm ctrl {};
        CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
        CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Stop ) );
        CHECK_EQ( t, ctrl.latch, 1u );
        CHECK_EQ( t, ctrl.reason, static_cast<uint32_t>( GuardStopReason::OperatorCommand ) );
    }

    void test_unread_stop_survives_new_connection( TestRun& t )
    {
        const GuardTestFixture fx( "sock_stop" );
        GuardLinkSocket sock {};
        GuardLinkConfig lcfg {};
        const std::string sock_path = ( fx.root / "run/stop.sock" ).string();
        lcfg.socket_path = sock_path;
        lcfg.allowed_uid = static_cast<uint32_t>( ::geteuid() );
        lcfg.enforce_uid = true;
        CHECK( t, sock.start( lcfg ).ok() );

        const UniqueFd first = connect_unix_client( sock_path );
        CHECK( t, first.valid() );
        HostWireSession session {};
        GuardLinkPollResult res {};
        sock.poll_io( session, res );
        CHECK( t, res.client_connected );

        // STOP is still unread when the second connection arrives.
        CHECK( t, send_all_str( first.get(), "STOP,1,sess_n3,16\n" ) );
        const UniqueFd second = connect_unix_client( sock_path );
        CHECK( t, second.valid() );
        sock.poll_io( session, res );
        CHECK( t, res.stop_requested );
        CHECK( t, res.stop_reason == GuardStopReason::OperatorCommand );
        sock.stop();
    }

    void test_train_state_done_and_aborted( TestRun& t )
    {
        // train_state=3 (done): clean exit 0, Arming published (no stale Run), no incident written.
        {
            GuardTestFixture fx( "ts_done" );
            fx.seed_healthy_env();
            CHECK( t, fx.create_telem_shm() );
            const std::string notify_path = ( fx.root / "run/notify.sock" ).string();
            const UniqueFd notify_fd = bind_notify_socket( notify_path );
            CHECK( t, notify_fd.valid() );
            SdWatchdog watchdog( notify_path.c_str(), "2000000", "" );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 303ULL, 2ULL, 5u, 3u );

            StopFlag stop {};
            CHECK_EQ( t, daemon.run( stop, watchdog, log ), 0 );
            CHECK( t, daemon.session_done() && !daemon.session_aborted() );
            CHECK( t, daemon.last_incident_path().empty() );
            GuardControlShm ctrl {};
            CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
            CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Arming ) );
            CHECK_EQ( t, ctrl.latch, 0u );
            const std::vector<std::string> msgs = drain_datagrams( notify_fd.get() );
            CHECK( t, std::count( msgs.begin(), msgs.end(), "READY=1" ) == 1 );
            CHECK( t, std::count( msgs.begin(), msgs.end(), "STOPPING=1" ) == 1 );
        }

        // train_state=4 (aborted): fail-closed Stop (CorridorOther -> exit 27) + incident JSON.
        {
            GuardTestFixture fx( "ts_abort" );
            fx.seed_healthy_env();
            CHECK( t, fx.create_telem_shm() );
            SdWatchdog watchdog( "", "", "" );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 404ULL, 3ULL, 6u, 4u );

            StopFlag stop {};
            CHECK_EQ( t, daemon.run( stop, watchdog, log ), 27 );
            CHECK( t, daemon.session_aborted() && !daemon.session_done() );
            CHECK( t, !daemon.last_incident_path().empty() );
            GuardControlShm ctrl {};
            CHECK( t, read_guard_ctrl_shm( fx.guard_shm_name, ctrl ) );
            CHECK_EQ( t, ctrl.state, static_cast<uint32_t>( GuardState::Stop ) );
            CHECK_EQ( t, ctrl.latch, 1u );
            CHECK_EQ( t, ctrl.reason, static_cast<uint32_t>( GuardStopReason::CorridorOther ) );
        }
    }

    void test_cgroup_late_appear_and_timeout( TestRun& t )
    {
        // Test 1: cgroup dir absent (ENOENT) at startup -> Arming, then appears with core -> Run.
        {
            GuardTestFixture fx( "cg_late" );
            fx.seed_healthy_env();
            std::filesystem::remove_all( fx.root / "cgroup/core" );
            CHECK( t, fx.create_telem_shm() );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );

            // Even with telemetry present, missing cgroup dir must keep guard in Arming (not Stop 14 and not Run).
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 501ULL, 1ULL, 1u );
            const GuardDecision d0 = daemon.step_once();
            CHECK( t, d0.state == GuardState::Arming );
            CHECK( t, !d0.latched );

            // Now light_ai.service creates its cgroup dir and starts.
            fx.write_file( "cgroup/core/memory.current", "104857600\n" );
            fx.write_file( "cgroup/core/memory.events", "oom 0\noom_kill 0\n" );
            fx.write_file( "cgroup/core/cgroup.procs", "1234\n" );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 501ULL, 1ULL, 2u );
            const GuardDecision d1 = daemon.step_once();
            CHECK( t, d1.state == GuardState::Run );
            CHECK_EQ( t, daemon.tracked_core_pid(), 1234 );
        }

        // Test 2: cgroup dir absent for 60 s -> Arming timeout Stop (TelemetryStale, code 6).
        {
            GuardTestFixture fx( "cg_60s" );
            fx.seed_healthy_env();
            std::filesystem::remove_all( fx.root / "cgroup/core" );
            CHECK( t, fx.create_telem_shm() );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );

            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 502ULL, 1ULL, 1u );
            CHECK( t, daemon.step_once().state == GuardState::Arming );
            const uint64_t offset_61s = 61000ULL * 1000000ULL;
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns() + offset_61s, 502ULL, 1ULL, 2u );
            const GuardDecision d_to = daemon.step_once( nullptr, offset_61s );
            CHECK( t, d_to.state == GuardState::Stop );
            CHECK( t, d_to.latched );
            CHECK( t, d_to.reason == GuardStopReason::TelemetryStale );
        }
    }

    void test_cgroup_corrupt_and_disappear_after_run( TestRun& t )
    {
        // Test 3: cgroup dir exists with corrupt memory.events -> immediate code 14 (SensorUnavailable).
        {
            const GuardTestFixture fx( "cg_corrupt" );
            fx.seed_healthy_env();
            fx.write_file( "cgroup/core/memory.events", "broken_not_events\n" );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( fx.make_config( false ), log ).ok() );
            const GuardDecision d = daemon.step_once();
            CHECK( t, d.state == GuardState::Stop );
            CHECK( t, d.latched );
            CHECK( t, d.reason == GuardStopReason::SensorUnavailable );
            CHECK_EQ( t, daemon.finalize_stop( d, log, nullptr ), 24 );
        }

        // Test 4: cgroup dir disappears after Run -> immediate code 14 (SensorUnavailable).
        {
            GuardTestFixture fx( "cg_gone" );
            fx.seed_healthy_env();
            CHECK( t, fx.create_telem_shm() );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );
            GuardDaemonConfig cfg = fx.make_config( false );
            cfg.sensor_poll_period_ms = 10u;
            GuardDaemon daemon {};
            CHECK( t, daemon.init( cfg, log ).ok() );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 504ULL, 1ULL, 1u );
            CHECK( t, daemon.step_once().state == GuardState::Run );

            std::filesystem::remove_all( fx.root / "cgroup/core" );
            const uint64_t offset_50ms = 50ULL * 1000000ULL;
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns() + offset_50ms, 504ULL, 1ULL, 2u );
            const GuardDecision d_gone = daemon.step_once( nullptr, offset_50ms );
            CHECK( t, d_gone.state == GuardState::Stop );
            CHECK( t, d_gone.latched );
            CHECK( t, d_gone.reason == GuardStopReason::SensorUnavailable );
        }
    }

    void test_cgroup_short_helper_then_core_and_comm( TestRun& t )
    {
        // Test 5: short-lived ExecStartPre process exits during Arming, then core enters Run and gets pinned.
        {
            GuardTestFixture fx( "cg_helper" );
            fx.seed_healthy_env();
            CHECK( t, fx.create_telem_shm() );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );

            const pid_t helper = spawn_paused_child();
            CHECK( t, helper > 0 );
            fx.write_file( "cgroup/core/cgroup.procs", std::to_string( helper ) + "\n" );
            GuardDaemonConfig cfg = fx.make_config( false );
            cfg.proc_root = "/proc";
            GuardDaemon daemon {};
            CHECK( t, daemon.init( cfg, log ).ok() );

            // Helper runs and exits before core telemetry arrives: guard stays Arming (no false code 7).
            CHECK( t, daemon.step_once().state == GuardState::Arming );
            CHECK( t, kill_and_reap( helper ) );
            fx.write_file( "cgroup/core/cgroup.procs", "" );
            CHECK( t, daemon.step_once().state == GuardState::Arming );

            // Two simultaneous live PIDs in cgroup.procs must not pin ambiguously.
            const pid_t extra = spawn_paused_child();
            const pid_t core = spawn_paused_child();
            CHECK( t, extra > 0 && core > 0 );
            fx.write_file( "cgroup/core/cgroup.procs",
                           std::to_string( extra ) + "\n" + std::to_string( core ) + "\n" );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 505ULL, 1ULL, 1u );
            CHECK( t, daemon.step_once().state == GuardState::Arming );

            // Once only core remains, Run pins core's PID; kill -9 core -> code 7 (exit 17).
            CHECK( t, kill_and_reap( extra ) );
            fx.write_file( "cgroup/core/cgroup.procs", std::to_string( core ) + "\n" );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 505ULL, 1ULL, 2u );
            CHECK( t, daemon.step_once().state == GuardState::Run );
            CHECK_EQ( t, daemon.tracked_core_pid(), static_cast<int32_t>( core ) );

            CHECK( t, kill_and_reap( core ) );
            const GuardDecision d_dead = daemon.step_once();
            CHECK( t, d_dead.state == GuardState::Stop );
            CHECK( t, d_dead.reason == GuardStopReason::ProcessExited );
            CHECK_EQ( t, daemon.finalize_stop( d_dead, log, nullptr ), 17 );
        }

        // --core-comm filters out helper process name (e.g. sha256sum) and accepts only matching core comm.
        {
            GuardTestFixture fx( "cg_comm" );
            fx.seed_healthy_env();
            CHECK( t, fx.create_telem_shm() );
            fx.write_file( "proc/2001/stat", "2001 (sha256sum) S 1 2001 2001 0\n" );
            fx.write_file( "cgroup/core/cgroup.procs", "2001\n" );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );

            GuardDaemonConfig cfg = fx.make_config( false );
            cfg.core_comm = "light_ai";
            GuardDaemon daemon {};
            CHECK( t, daemon.init( cfg, log ).ok() );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 506ULL, 1ULL, 1u );
            CHECK( t, daemon.step_once().state == GuardState::Arming );

            fx.write_file( "cgroup/core/cgroup.procs", "2001\n1234\n" );
            fx.publish_healthy_telem( light_ai::guard::guard_monotonic_ns(), 506ULL, 1ULL, 2u );
            CHECK( t, daemon.step_once().state == GuardState::Run );
            CHECK_EQ( t, daemon.tracked_core_pid(), 1234 );
        }

        // CLI rejects empty or >15-char --core-comm (Linux TASK_COMM_LEN - 1 == 15).
        {
            GuardDaemonConfig parsed {};
            bool help = false;
            CHECK( t, !light_ai::guard::parse_guard_cli( { "aurora-guard", "--core-comm", "" }, parsed, help ).ok() );
            CHECK( t, !light_ai::guard::parse_guard_cli(
                          { "aurora-guard", "--core-comm", "sixteen_char_nm!" }, parsed, help )
                          .ok() );
            CHECK( t, light_ai::guard::parse_guard_cli( { "aurora-guard", "--core-comm", "light_ai" }, parsed, help )
                          .ok() );
            CHECK_EQ( t, parsed.core_comm, std::string( "light_ai" ) );
        }
    }

    void test_extra_cgroup_fault_and_oom_not_masked_during_core_wait( TestRun& t )
    {
        // Blocking #2a: core cgroup ENOENT + extra cgroup missing/corrupt -> immediate Stop 14 (never masked).
        {
            const GuardTestFixture fx( "cg_ex_fault" );
            fx.seed_healthy_env();
            std::filesystem::remove_all( fx.root / "cgroup/core" );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );

            GuardDaemonConfig cfg = fx.make_config( false );
            cfg.extra_cgroup_dirs.push_back( ( fx.root / "cgroup/voice_missing" ).string() );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( cfg, log ).ok() );
            const GuardDecision d = daemon.step_once();
            CHECK( t, d.state == GuardState::Stop );
            CHECK( t, d.latched );
            CHECK( t, d.reason == GuardStopReason::SensorUnavailable );
        }

        // Blocking #2b: core cgroup ENOENT + healthy extra cgroup OOM during Arming -> Stop 11 (OOM never lost).
        {
            const GuardTestFixture fx( "cg_ex_oom" );
            fx.seed_healthy_env();
            std::filesystem::remove_all( fx.root / "cgroup/core" );
            fx.write_file( "cgroup/voice/memory.current", "67108864\n" );
            fx.write_file( "cgroup/voice/memory.events", "oom 0\noom_kill 0\n" );
            std::ostringstream sink_out {};
            std::ostringstream sink_err {};
            const Log log( sink_out, sink_err, Log::Level::Error );

            GuardDaemonConfig cfg = fx.make_config( false );
            cfg.sensor_poll_period_ms = 10u;
            cfg.extra_cgroup_dirs.push_back( ( fx.root / "cgroup/voice" ).string() );
            GuardDaemon daemon {};
            CHECK( t, daemon.init( cfg, log ).ok() );
            CHECK( t, daemon.step_once().state == GuardState::Arming );

            fx.write_file( "cgroup/voice/memory.events", "oom 1\noom_kill 0\n" );
            const uint64_t offset_50ms = 50ULL * 1000000ULL;
            const GuardDecision d_oom = daemon.step_once( nullptr, offset_50ms );
            CHECK( t, d_oom.state == GuardState::Stop );
            CHECK( t, d_oom.latched );
            CHECK( t, d_oom.reason == GuardStopReason::MemoryOrOom );
        }
    }
}  // namespace

void test_guard_main( TestRun& t )
{
    test_cli_parser_and_stale_shm_arming( t );
    test_arming_before_hb_mid_tick_hb_and_timeout( t );
    test_socket_peercred_malformed_and_oversized( t );
    test_kill9_core_and_incident_failure_still_exits( t );
    test_run_loop_sd_notify_and_81c_overheat( t );
    test_early_init_failure_never_leaves_stale_run( t );
    test_missing_or_corrupt_pid_file_never_runs( t );
    test_pid_file_core_stays_tracked_in_run( t );
    test_arming_timeout_without_telemetry_stops( t );
    test_cgroup_procs_discovery_and_kill9( t );
    test_core_exit_during_arming_stops( t );
    test_stop_flag_exit_26_and_periodic_watchdog( t );
    test_unread_stop_survives_new_connection( t );
    test_train_state_done_and_aborted( t );
    test_cgroup_late_appear_and_timeout( t );
    test_cgroup_corrupt_and_disappear_after_run( t );
    test_cgroup_short_helper_then_core_and_comm( t );
    test_extra_cgroup_fault_and_oom_not_masked_during_core_wait( t );
}
