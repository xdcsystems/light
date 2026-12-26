// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

#include "guard_daemon.hpp"
#include "sys/core_ipc_shm.hpp"

namespace light_ai::guard
{
    namespace
    {
        constexpr uint64_t kNsPerMs = 1000000ULL;
        constexpr uint32_t kGuardShmMode = 0640u;
        constexpr std::size_t kPidFileMaxBytes = 32u;
        constexpr std::size_t kCgroupProcsHeadBytes = 1024u;
        constexpr std::size_t kProcStatHeadBytes = 128u;
        constexpr std::size_t kProcStatPathBytes = 256u;
        constexpr std::size_t kLinuxTaskCommMaxLen = 15u;
        constexpr uint32_t kTrainStateDone = 3u;
        constexpr uint32_t kTrainStateAborted = 4u;

        bool parse_u32_flag( const std::string_view sv, uint32_t& out ) noexcept
        {
            if ( sv.empty() || sv.front() < '0' || sv.front() > '9' )
            {
                return false;
            }
            uint32_t val = 0u;
            const std::from_chars_result res = std::from_chars( sv.data(), sv.data() + sv.size(), val, 10 );
            if ( res.ec != std::errc() || res.ptr != sv.data() + sv.size() )
            {
                return false;
            }
            out = val;
            return true;
        }

        bool parse_i32_positive( const std::string_view sv, int32_t& out ) noexcept
        {
            uint32_t uval = 0u;
            if ( !parse_u32_flag( sv, uval ) || uval == 0u || uval > 2147483647u )
            {
                return false;
            }
            out = static_cast<int32_t>( uval );
            return true;
        }

        // One bounded read of a small regular file; out views into buf.
        bool read_file_head( const std::string& path, char* const buf, const std::size_t cap, std::string_view& out ) noexcept
        {
            if ( path.empty() )
            {
                return false;
            }
            const platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK ) );
            if ( !fd.valid() )
            {
                return false;
            }
            struct stat st {};
            if ( ::fstat( fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) )
            {
                return false;
            }
            const ssize_t n = ::read( fd.get(), buf, cap );
            if ( n <= 0 )
            {
                return false;
            }
            out = std::string_view( buf, static_cast<std::size_t>( n ) );
            return true;
        }

        bool read_pid_from_file( const std::string& path, int32_t& out_pid ) noexcept
        {
            std::array<char, kPidFileMaxBytes> buf {};
            std::string_view sv;
            if ( !read_file_head( path, buf.data(), buf.size() - 1u, sv ) )
            {
                return false;
            }
            while ( !sv.empty() && ( sv.back() == '\n' || sv.back() == '\r' || sv.back() == ' ' || sv.back() == '\t' ) )
            {
                sv.remove_suffix( 1u );
            }
            return parse_i32_positive( sv, out_pid );
        }

        bool is_path_absent_enoent( const std::string& path ) noexcept
        {
            if ( path.empty() )
            {
                return false;
            }
            struct stat st {};
            if ( ::lstat( path.c_str(), &st ) == 0 )
            {
                return false;
            }
            return errno == ENOENT;
        }

        bool proc_comm_matches( const std::string& proc_root,
                                const int32_t pid,
                                const std::string& expected_comm ) noexcept
        {
            if ( expected_comm.empty() )
            {
                return true;
            }
            if ( proc_root.empty() || pid <= 0 )
            {
                return false;
            }
            std::array<char, 24u> num_buf {};
            const std::to_chars_result res = std::to_chars( num_buf.data(), num_buf.data() + num_buf.size(), pid, 10 );
            if ( res.ec != std::errc() )
            {
                return false;
            }
            const std::string_view pid_sv( num_buf.data(), static_cast<std::size_t>( res.ptr - num_buf.data() ) );
            constexpr std::string_view stat_tail = "/stat";
            const std::size_t need = proc_root.size() + 1u + pid_sv.size() + stat_tail.size();
            if ( need >= kProcStatPathBytes )
            {
                return false;
            }
            std::array<char, kProcStatPathBytes> path_buf {};
            char* dst = std::copy( proc_root.begin(), proc_root.end(), path_buf.begin() );
            *dst = '/';
            ++dst;
            dst = std::copy( pid_sv.begin(), pid_sv.end(), dst );
            dst = std::copy( stat_tail.begin(), stat_tail.end(), dst );
            *dst = '\0';

            const platform::UniqueFd fd( ::open( path_buf.data(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC ) );
            if ( !fd.valid() )
            {
                return false;
            }
            std::array<char, kProcStatHeadBytes> stat_buf {};
            const ssize_t n = ::read( fd.get(), stat_buf.data(), stat_buf.size() );
            if ( n <= 0 )
            {
                return false;
            }
            const std::string_view sv( stat_buf.data(), static_cast<std::size_t>( n ) );
            const std::size_t open_paren = sv.find( '(' );
            const std::size_t close_paren = sv.rfind( ')' );
            if ( open_paren == std::string_view::npos || close_paren == std::string_view::npos ||
                 close_paren <= open_paren + 1u )
            {
                return false;
            }
            return sv.substr( open_paren + 1u, close_paren - open_paren - 1u ) == expected_comm;
        }

        GuardDaemonConfig make_default_board_config() noexcept
        {
            GuardDaemonConfig cfg {};
            try
            {
                cfg.config_path = std::string( kDefaultLimitsIniPath );
                cfg.telem_shm_name = std::string( kDefaultTelemShmName );
                cfg.guard_shm_name = std::string( ipc::kDefaultGuardShmName );
                cfg.socket_path = std::string( kDefaultGuardSocketPath );
                cfg.incident_dir = std::string( kDefaultIncidentDir );
                cfg.sysfs_root = std::string( kDefaultSysfsRoot );
                cfg.proc_root = std::string( kDefaultProcRoot );
                cfg.meminfo_path = std::string( kDefaultMeminfoPath );
                cfg.cgroup_dir = std::string( kDefaultCoreCgroupDir );
                cfg.state_dir = std::string( kDefaultStateDir );
            }
            catch ( const std::exception& )
            {
                return GuardDaemonConfig {};
            }
            return cfg;
        }

        bool apply_string_cli_flag( const std::string_view flag,
                                    const std::string_view val,
                                    GuardDaemonConfig& cfg )
        {
            if ( flag == "--config" )
            {
                cfg.config_path.assign( val );
                return true;
            }
            if ( flag == "--shm-name" )
            {
                cfg.telem_shm_name.assign( val );
                return true;
            }
            if ( flag == "--guard-shm-name" )
            {
                cfg.guard_shm_name.assign( val );
                return true;
            }
            if ( flag == "--socket-path" )
            {
                cfg.socket_path.assign( val );
                return true;
            }
            if ( flag == "--incident-dir" )
            {
                cfg.incident_dir.assign( val );
                return true;
            }
            if ( flag == "--sysfs-root" )
            {
                cfg.sysfs_root.assign( val );
                return true;
            }
            if ( flag == "--proc-root" )
            {
                cfg.proc_root.assign( val );
                return true;
            }
            if ( flag == "--meminfo-path" )
            {
                cfg.meminfo_path.assign( val );
                return true;
            }
            if ( flag == "--cgroup-dir" )
            {
                cfg.cgroup_dir.assign( val );
                return true;
            }
            if ( flag == "--state-dir" )
            {
                cfg.state_dir.assign( val );
                return true;
            }
            if ( flag == "--core-pid-file" )
            {
                cfg.core_pid_file.assign( val );
                return true;
            }
            if ( flag == "--core-comm" )
            {
                if ( val.empty() || val.size() > kLinuxTaskCommMaxLen )
                {
                    return false;
                }
                cfg.core_comm.assign( val );
                return true;
            }
            return false;
        }

        bool apply_list_or_num_cli_flag( const std::string_view flag,
                                         const std::string_view val,
                                         GuardDaemonConfig& cfg )
        {
            if ( flag == "--extra-cgroup-dir" )
            {
                if ( cfg.extra_cgroup_dirs.size() >= ( kGuardMaxCgroupServices - 1u ) )
                {
                    return false;
                }
                cfg.extra_cgroup_dirs.emplace_back( val );
                return true;
            }
            if ( flag == "--slot-file" )
            {
                if ( cfg.slot_files.size() >= kGuardMaxSlotFiles )
                {
                    return false;
                }
                cfg.slot_files.emplace_back( val );
                return true;
            }
            if ( flag == "--thermal-temp-path" )
            {
                if ( cfg.thermal_temp_paths.size() >= kGuardMaxThermalPaths )
                {
                    return false;
                }
                cfg.thermal_temp_paths.emplace_back( val );
                return true;
            }
            if ( flag == "--core-pid" )
            {
                return parse_i32_positive( val, cfg.core_pid );
            }
            if ( flag == "--allowed-uid" )
            {
                if ( !parse_u32_flag( val, cfg.allowed_peer_uid ) )
                {
                    return false;
                }
                cfg.has_allowed_peer_uid = true;
                return true;
            }
            return false;
        }

        bool apply_bool_cli_flag( const std::string_view flag, GuardDaemonConfig& cfg ) noexcept
        {
            if ( flag == "--no-host-hb" )
            {
                cfg.host_hb_required = false;
                return true;
            }
            if ( flag == "--post-300k" )
            {
                cfg.post_300k_profile = true;
                return true;
            }
            if ( flag == "--no-cma-required" )
            {
                cfg.require_cma_free = false;
                return true;
            }
            return false;
        }

        void log_info_safe( const Log& log, const char* const msg ) noexcept
        {
            try
            {
                log.info() << msg << "\n";
            }
            catch ( const std::exception& )
            {
                return;
            }
        }

        void log_warn_safe( const Log& log, const char* const msg ) noexcept
        {
            try
            {
                log.warn() << msg << "\n";
            }
            catch ( const std::exception& )
            {
                return;
            }
        }

        void warn_disabled_features( const GuardDaemonConfig& cfg, const Log& log ) noexcept
        {
            if ( !cfg.host_hb_required )
            {
                log_warn_safe( log, "aurora-guard: --no-host-hb: host heartbeat check is DISABLED" );
            }
            if ( cfg.socket_path.empty() )
            {
                log_warn_safe( log, "aurora-guard: empty --socket-path: link socket (heartbeat, STOP) is DISABLED" );
            }
            if ( cfg.incident_dir.empty() )
            {
                log_warn_safe( log, "aurora-guard: empty --incident-dir: incident reports are DISABLED" );
            }
        }

        void log_error_status_safe( const Log& log, const char* const prefix, const Status& st ) noexcept
        {
            try
            {
                log.error() << prefix << ": " << st << "\n";
            }
            catch ( const std::exception& )
            {
                return;
            }
        }

        void log_stop_safe( const Log& log, const GuardDecision& dec ) noexcept
        {
            try
            {
                log.error() << "aurora-guard STOP latched: reason=" << static_cast<uint32_t>( dec.reason )
                            << " (" << guard_stop_reason_name( dec.reason )
                            << ") observed=" << dec.observed_value
                            << " limit=" << dec.limit_value << "\n";
            }
            catch ( const std::exception& )
            {
                return;
            }
        }
    }  // namespace

    uint64_t guard_monotonic_ns() noexcept
    {
        struct timespec ts {};
        if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
        {
            return 0ULL;
        }
        return ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000ULL ) + static_cast<uint64_t>( ts.tv_nsec );
    }

    Status parse_guard_cli( const std::vector<std::string_view>& args,
                            GuardDaemonConfig& out_cfg,
                            bool& out_help ) noexcept
    {
        out_help = false;
        try
        {
            GuardDaemonConfig cfg = make_default_board_config();
            for ( std::size_t i = 1u; i < args.size(); ++i )
            {
                const std::string_view arg = args[i];
                if ( arg == "--help" || arg == "-h" )
                {
                    out_help = true;
                    return {};
                }
                if ( apply_bool_cli_flag( arg, cfg ) )
                {
                    continue;
                }
                if ( i + 1u >= args.size() )
                {
                    return make_status( Errc::Invalid, "aurora-guard: missing value for CLI option" );
                }
                ++i;
                const std::string_view val = args[i];
                if ( apply_string_cli_flag( arg, val, cfg ) || apply_list_or_num_cli_flag( arg, val, cfg ) )
                {
                    continue;
                }
                return make_status( Errc::Invalid, "aurora-guard: unknown or invalid CLI option" );
            }
            out_cfg = std::move( cfg );
            return {};
        }
        catch ( const std::exception& )
        {
            return make_status( Errc::NoMemory, "aurora-guard: CLI parse allocation failed" );
        }
    }

    Status GuardControlShmWriter::open_and_arm( const std::string& shm_name,
                                                const uint32_t limits_crc32c,
                                                const uint64_t session_id,
                                                const uint64_t now_mono_ns,
                                                const bool unlink_on_close,
                                                const Log* const log ) noexcept
    {
        close();
        void* ptr = nullptr;
        platform::UniqueFd fd {};
        bool created = false;
        const Status st = sys::open_or_create_shm_rw( shm_name,
                                                      sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ),
                                                      kGuardShmMode,
                                                      ptr,
                                                      fd,
                                                      created,
                                                      log );
        if ( !st.ok() )
        {
            return st;
        }
        auto* const mapped = static_cast<ipc::SeqlockBox<ipc::GuardControlShm>*>( ptr );
        // B.7: immediately overwrite any stale Run/Stop state from a previous run with Arming.
        ipc::GuardControlShm arm_rec {};
        arm_rec.magic = ipc::kGuardMagic;
        arm_rec.version = ipc::kGuardAbiVersion;
        arm_rec.state = static_cast<uint32_t>( ipc::GuardState::Arming );
        arm_rec.guard_beat_mono_ns = now_mono_ns;
        arm_rec.host_beat_mono_ns = 0ULL;
        arm_rec.session_id = session_id;
        arm_rec.limits_crc32c = limits_crc32c;
        arm_rec.latch = 0u;
        arm_rec.reason = static_cast<uint32_t>( ipc::GuardStopReason::None );
        ipc::seqlock_write( *mapped, arm_rec );

        try
        {
            shm_name_ = shm_name;
        }
        catch ( const std::exception& )
        {
            std::size_t bytes = sizeof( ipc::SeqlockBox<ipc::GuardControlShm> );
            sys::close_shm_mapping( ptr, bytes, fd, shm_name, created );
            return make_status( Errc::NoMemory, "guard_shm: shm_name copy failed" );
        }
        box_ = mapped;
        shm_fd_ = std::move( fd );
        unlink_on_close_ = unlink_on_close;
        return {};
    }

    void GuardControlShmWriter::publish_decision( const GuardDecision& dec,
                                                  const uint32_t limits_crc32c,
                                                  const uint64_t session_id,
                                                  const uint64_t guard_beat_mono_ns,
                                                  const uint64_t host_beat_mono_ns ) noexcept
    {
        if ( box_ == nullptr )
        {
            return;
        }
        ipc::GuardControlShm rec {};
        rec.magic = ipc::kGuardMagic;
        rec.version = ipc::kGuardAbiVersion;
        rec.state = static_cast<uint32_t>( dec.state );
        rec.guard_beat_mono_ns = guard_beat_mono_ns;
        rec.host_beat_mono_ns = host_beat_mono_ns;
        rec.session_id = session_id;
        rec.limits_crc32c = limits_crc32c;
        rec.latch = dec.latched ? 1u : 0u;
        rec.reason = static_cast<uint32_t>( dec.reason );
        rec.observed_value = dec.observed_value;
        rec.limit_value = dec.limit_value;
        rec.stop_mono_ns = dec.stop_mono_ns;
        ipc::seqlock_write( *box_, rec );
    }

    void GuardControlShmWriter::close() noexcept
    {
        if ( box_ == nullptr )
        {
            return;
        }
        void* ptr = box_;
        std::size_t bytes = sizeof( ipc::SeqlockBox<ipc::GuardControlShm> );
        sys::close_shm_mapping( ptr, bytes, shm_fd_, shm_name_, unlink_on_close_ );
        box_ = nullptr;
        unlink_on_close_ = false;
    }

    Status GuardDaemon::build_sensors_config( GuardSensorsConfig& out_scfg ) const noexcept
    {
        out_scfg = GuardSensorsConfig {};
        out_scfg.sysfs_root = cfg_.sysfs_root;
        out_scfg.proc_root = cfg_.proc_root;
        out_scfg.meminfo_path = cfg_.meminfo_path;
        out_scfg.cgroup_dir = cfg_.cgroup_dir;
        out_scfg.state_dir = cfg_.state_dir;
        out_scfg.require_cma_free = cfg_.require_cma_free;
        for ( const std::string& p : cfg_.thermal_temp_paths )
        {
            if ( !out_scfg.add_thermal_temp_path( p ) )
            {
                return make_status( Errc::Invalid, "aurora-guard: too many thermal_temp_paths" );
            }
        }
        for ( const std::string& s : cfg_.slot_files )
        {
            if ( !out_scfg.add_slot_file( s ) )
            {
                return make_status( Errc::Invalid, "aurora-guard: too many slot_files" );
            }
        }
        return {};
    }

    Status GuardDaemon::build_extra_sensors_config( GuardSensorsConfig& out_scfg ) const noexcept
    {
        out_scfg = GuardSensorsConfig {};
        out_scfg.sysfs_root = cfg_.sysfs_root;
        out_scfg.proc_root = cfg_.proc_root;
        out_scfg.meminfo_path = cfg_.meminfo_path;
        out_scfg.cgroup_dir = cfg_.extra_cgroup_dirs[0u];
        out_scfg.state_dir = cfg_.state_dir;
        out_scfg.require_cma_free = cfg_.require_cma_free;
        for ( const std::string& p : cfg_.thermal_temp_paths )
        {
            if ( !out_scfg.add_thermal_temp_path( p ) )
            {
                return make_status( Errc::Invalid, "aurora-guard: too many thermal_temp_paths" );
            }
        }
        for ( std::size_t i = 1u; i < cfg_.extra_cgroup_dirs.size(); ++i )
        {
            if ( !out_scfg.add_extra_cgroup_dir( cfg_.extra_cgroup_dirs[i] ) )
            {
                return make_status( Errc::Invalid, "aurora-guard: too many extra_cgroup_dirs" );
            }
        }
        return {};
    }

    Status GuardDaemon::init_sensors_and_ring( const Log& log ) noexcept
    {
        extra_sensors_.reset();
        GuardSensorsConfig scfg {};
        const Status sc_st = build_sensors_config( scfg );
        if ( !sc_st.ok() )
        {
            return sc_st;
        }
        const Status sen_st = sensors_.init( scfg );
        if ( !sen_st.ok() )
        {
            log_error_status_safe( log, "aurora-guard sensors init failed", sen_st );
            return sen_st;
        }
        const Status slot_st = sensors_.capture_slot_baseline();
        if ( !slot_st.ok() )
        {
            log_error_status_safe( log, "aurora-guard B10 slot baseline failed", slot_st );
            return slot_st;
        }
        if ( !cfg_.extra_cgroup_dirs.empty() )
        {
            GuardSensorsConfig ecfg {};
            const Status ec_st = build_extra_sensors_config( ecfg );
            if ( !ec_st.ok() )
            {
                return ec_st;
            }
            extra_sensors_.emplace();
            const Status es_st = extra_sensors_->init( ecfg );
            if ( !es_st.ok() )
            {
                log_error_status_safe( log, "aurora-guard extra cgroup sensors init failed", es_st );
                extra_sensors_.reset();
                return es_st;
            }
        }
        return snapshot_ring_.init( kGuardIncidentRingCapacity );
    }

    void GuardDaemon::reset_runtime_state() noexcept
    {
        tracked_core_pid_ = cfg_.core_pid;
        core_ever_observed_ = false;
        eval_state_ = GuardEvalState {};
        wire_session_ = HostWireSession {};
        host_hb_seen_ = false;
        last_host_rx_mono_ns_ = 0ULL;
        sensors_polled_once_ = false;
        core_cgroup_absent_at_last_poll_ = false;
        last_extra_cgroup_ok_ = true;
        have_last_snap_ = false;
        last_snap_seq_ = 0u;
        latest_lesson_seq_ = 0ULL;
        latest_trial_idx_ = 0u;
        session_done_ = false;
        session_aborted_ = false;
        last_incident_path_.clear();
    }

    Status GuardDaemon::init( const GuardDaemonConfig& cfg, const Log& log ) noexcept
    {
        shutdown();
        try
        {
            cfg_ = cfg;
            cgroup_procs_path_ = cfg_.cgroup_dir.empty() ? std::string() : cfg_.cgroup_dir + "/cgroup.procs";
        }
        catch ( const std::exception& )
        {
            return make_status( Errc::NoMemory, "aurora-guard: config copy failed" );
        }
        if ( cfg_.guard_shm_name.empty() || cfg_.telem_shm_name.empty() )
        {
            return make_status( Errc::Invalid, "aurora-guard: shm names must be non-empty" );
        }

        // Arm before anything else can fail: a stale Run record must never survive a failed start.
        limits_crc32c_ = 0u;
        active_session_id_ = cfg_.initial_session_id;
        const uint64_t arm_ns = guard_monotonic_ns();
        const Status shm_st = shm_writer_.open_and_arm(
            cfg_.guard_shm_name, limits_crc32c_, active_session_id_, arm_ns, cfg_.unlink_guard_shm_on_close, &log );
        if ( !shm_st.ok() )
        {
            log_error_status_safe( log, "aurora-guard GuardControlShm open failed", shm_st );
            return shm_st;
        }
        last_beat_mono_ns_ = arm_ns;

        const Status st = init_armed( log );
        if ( !st.ok() )
        {
            shutdown();
        }
        return st;
    }

    Status GuardDaemon::init_armed( const Log& log ) noexcept
    {
        if ( cfg_.core_pid <= 0 && cfg_.core_pid_file.empty() && cfg_.cgroup_dir.empty() )
        {
            const Status pid_st = make_status( Errc::Invalid, "aurora-guard: no core PID source (pid, pid file or cgroup dir)" );
            log_error_status_safe( log, "aurora-guard init failed", pid_st );
            return pid_st;
        }

        const Status lim_st = load_guard_limits_ini_file( cfg_.config_path.c_str(), limits_ );
        if ( !lim_st.ok() )
        {
            log_error_status_safe( log, "aurora-guard limits load failed", lim_st );
            return lim_st;
        }
        limits_crc32c_ = compute_guard_limits_crc32c( limits_ );
        shm_writer_.publish_decision( GuardDecision {}, limits_crc32c_, active_session_id_, guard_monotonic_ns(), 0ULL );

        const Status sr_st = init_sensors_and_ring( log );
        if ( !sr_st.ok() )
        {
            return sr_st;
        }

        if ( !cfg_.socket_path.empty() )
        {
            GuardLinkConfig lcfg {};
            lcfg.socket_path = cfg_.socket_path;
            lcfg.allowed_uid = cfg_.has_allowed_peer_uid ? cfg_.allowed_peer_uid : static_cast<uint32_t>( ::geteuid() );
            lcfg.enforce_uid = cfg_.enforce_peer_uid;
            const Status sock_st = link_socket_.start( lcfg );
            if ( !sock_st.ok() )
            {
                log_error_status_safe( log, "aurora-guard link socket start failed", sock_st );
                return sock_st;
            }
        }

        try
        {
            telem_reader_.emplace( cfg_.telem_shm_name );
        }
        catch ( const std::exception& )
        {
            return make_status( Errc::NoMemory, "aurora-guard: telemetry reader init failed" );
        }
        warn_disabled_features( cfg_, log );
        reset_runtime_state();
        initialized_ = true;
        return {};
    }

    void GuardDaemon::shutdown() noexcept
    {
        initialized_ = false;
        link_socket_.stop();
        telem_reader_.reset();
        extra_sensors_.reset();
        shm_writer_.close();
    }

    bool GuardDaemon::read_telemetry_with_retry( const uint64_t pre_mono_ns,
                                                 ipc::TelemetrySnapshotShm& out_snap,
                                                 bool& out_attached ) noexcept
    {
        out_attached = false;
        if ( !telem_reader_.has_value() )
        {
            return false;
        }
        for ( uint32_t attempt = 0u; attempt < 2u; ++attempt )
        {
            const Status st = telem_reader_->read_snapshot( pre_mono_ns, out_snap, out_attached );
            if ( st.ok() )
            {
                return true;
            }
            if ( st.code() != Errc::Busy )
            {
                return false;
            }
        }
        return false;
    }

    void GuardDaemon::discover_core_pid() noexcept
    {
        if ( tracked_core_pid_ > 0 || cfg_.core_pid_file.empty() )
        {
            return;
        }
        int32_t pid = 0;
        // A stale pid file naming a dead process does not count as an observed core.
        if ( read_pid_from_file( cfg_.core_pid_file, pid ) && sensors_.is_core_alive( pid ) )
        {
            tracked_core_pid_ = pid;
        }
    }

    int32_t GuardDaemon::find_unique_cgroup_core_pid() const noexcept
    {
        std::array<char, kCgroupProcsHeadBytes> buf {};
        std::string_view rest;
        if ( !read_file_head( cgroup_procs_path_, buf.data(), buf.size(), rest ) )
        {
            return 0;
        }
        int32_t matched_pid = 0;
        uint32_t match_count = 0u;
        // Newline-terminated lines only: the last line of a bounded read may be cut short.
        for ( std::size_t eol = rest.find( '\n' ); eol != std::string_view::npos; eol = rest.find( '\n' ) )
        {
            int32_t pid = 0;
            if ( parse_i32_positive( rest.substr( 0u, eol ), pid ) && sensors_.is_core_alive( pid ) &&
                 proc_comm_matches( cfg_.proc_root, pid, cfg_.core_comm ) && pid != matched_pid )
            {
                matched_pid = pid;
                ++match_count;
                if ( match_count > 1u )
                {
                    return 0;
                }
            }
            rest.remove_prefix( eol + 1u );
        }
        return ( match_count == 1u ) ? matched_pid : 0;
    }

    bool GuardDaemon::check_core_alive( int32_t& out_effective_pid ) noexcept
    {
        if ( eval_state_.state == ipc::GuardState::Run )
        {
            out_effective_pid = tracked_core_pid_;
            return ( tracked_core_pid_ > 0 ) && sensors_.is_core_alive( tracked_core_pid_ );
        }
        if ( using_cgroup_pid_discovery() )
        {
            // During Arming, ExecStartPre helpers may start and exit in the cgroup: re-scan until Run pins the core.
            out_effective_pid = find_unique_cgroup_core_pid();
            return true;
        }
        discover_core_pid();
        out_effective_pid = tracked_core_pid_;
        if ( tracked_core_pid_ <= 0 )
        {
            return eval_state_.state == ipc::GuardState::Arming;
        }
        const bool alive = sensors_.is_core_alive( tracked_core_pid_ );
        if ( alive )
        {
            core_ever_observed_ = true;
        }
        return alive;
    }

    void GuardDaemon::maybe_poll_sensors( const uint64_t pre_mono_ns ) noexcept
    {
        const uint64_t period_ns = static_cast<uint64_t>( cfg_.sensor_poll_period_ms ) * kNsPerMs;
        const bool period_due = !sensors_polled_once_ || ( pre_mono_ns >= last_sensor_poll_mono_ns_ &&
                                                           ( pre_mono_ns - last_sensor_poll_mono_ns_ ) >= period_ns );
        const bool cgroup_appeared = ( eval_state_.state == ipc::GuardState::Arming ) &&
                                     core_cgroup_absent_at_last_poll_ && !is_path_absent_enoent( cfg_.cgroup_dir );
        if ( !period_due && !cgroup_appeared )
        {
            return;
        }
        // Snapshot ENOENT BEFORE poll() so dir creation mid-tick cannot create a TOCTOU false Stop 14.
        const bool absent_before_poll = is_path_absent_enoent( cfg_.cgroup_dir );
        GuardSensorSample sample = sensors_.poll( pre_mono_ns, true );
        core_cgroup_absent_at_last_poll_ = !sample.cgroup_ok && absent_before_poll;

        last_extra_cgroup_ok_ = true;
        if ( extra_sensors_.has_value() )
        {
            const GuardSensorSample extra = extra_sensors_->poll( pre_mono_ns, false );
            last_extra_cgroup_ok_ = extra.cgroup_ok;
            sample.cgroup_ok = sample.cgroup_ok && extra.cgroup_ok;
            sample.cgroup_oom_delta += extra.cgroup_oom_delta;
            sample.cgroup_oom_kill_delta += extra.cgroup_oom_kill_delta;
        }

        last_sensor_sample_ = sample;
        last_sensor_poll_mono_ns_ = pre_mono_ns;
        sensors_polled_once_ = true;
    }

    void GuardDaemon::record_snapshot_if_new( const uint64_t now_mono_ns,
                                              const ipc::TelemetrySnapshotShm& snap ) noexcept
    {
        if ( snap.train_session_id != 0ULL )
        {
            active_session_id_ = snap.train_session_id;
        }
        latest_lesson_seq_ = snap.train_lesson_seq;
        latest_trial_idx_ = snap.train_trial_idx;
        if ( have_last_snap_ && snap.seq == last_snap_seq_ )
        {
            return;
        }
        have_last_snap_ = true;
        last_snap_seq_ = snap.seq;
        snapshot_ring_.push( make_incident_snapshot( now_mono_ns, snap, last_sensor_sample_ ) );
    }

    GuardDecision GuardDaemon::handle_terminal_train_state( const GuardDecision& dec,
                                                            const uint32_t train_state,
                                                            const uint64_t now_mono_ns ) noexcept
    {
        if ( train_state == kTrainStateDone )
        {
            session_done_ = true;
            return GuardDecision {};
        }
        if ( train_state == kTrainStateAborted )
        {
            session_aborted_ = true;
            GuardTickInput abort_in {};
            abort_in.now_mono_ns = now_mono_ns;
            abort_in.external_stop = true;
            abort_in.external_reason = ipc::GuardStopReason::CorridorOther;
            abort_in.external_observed = static_cast<double>( kTrainStateAborted );
            abort_in.external_limit = 1.0;
            return evaluate_guard_tick( limits_, abort_in, eval_state_ );
        }
        return dec;
    }

    GuardDecision GuardDaemon::step_once( uint64_t* const out_now_mono_ns,
                                          const uint64_t extra_mono_offset_ns ) noexcept
    {
        const uint64_t pre_mono_ns = guard_monotonic_ns() + extra_mono_offset_ns;

        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        const bool telem_read_ok = read_telemetry_with_retry( pre_mono_ns, snap, attached );

        GuardLinkPollResult link_res {};
        if ( link_socket_.is_listening() )
        {
            link_socket_.poll_io( wire_session_, link_res );
            if ( link_res.hb_received )
            {
                host_hb_seen_ = true;
                last_host_rx_mono_ns_ = link_res.hb_rx_mono_ns;
            }
        }

        maybe_poll_sensors( pre_mono_ns );
        int32_t effective_pid = 0;
        const bool core_alive = check_core_alive( effective_pid );
        // Use the pre-poll ENOENT snapshot (no second lstat TOCTOU) and never mask extra-cgroup faults.
        const bool waiting_for_core_cgroup = ( eval_state_.state == ipc::GuardState::Arming ) && !core_ever_observed_ &&
                                             core_cgroup_absent_at_last_poll_ && last_extra_cgroup_ok_;

        // Pravka 1 #3: capture now_mono_ns strictly AFTER snapshot read AND socket receive.
        const uint64_t now_mono_ns = guard_monotonic_ns() + extra_mono_offset_ns;
        if ( out_now_mono_ns != nullptr )
        {
            *out_now_mono_ns = now_mono_ns;
        }

        if ( telem_read_ok )
        {
            record_snapshot_if_new( now_mono_ns, snap );
        }

        GuardTickInput in {};
        in.now_mono_ns = now_mono_ns;
        in.post_300k_profile = cfg_.post_300k_profile;
        in.core_alive = core_alive;
        in.telem_attached = attached;
        // Run requires a live core PID AND genuine memory.current/memory.events reads (never mask into Run).
        in.telem_read_ok = telem_read_ok && ( effective_pid > 0 ) && last_sensor_sample_.cgroup_ok;
        in.snap = snap;
        in.host_hb_required = cfg_.host_hb_required;
        in.host_hb_seen = host_hb_seen_;
        in.last_host_rx_mono_ns = last_host_rx_mono_ns_;
        in.external_stop = link_res.stop_requested;
        in.external_reason = link_res.stop_reason;
        in.sensors = last_sensor_sample_;
        if ( waiting_for_core_cgroup )
        {
            in.sensors.cgroup_ok = true;
        }

        GuardDecision dec = evaluate_guard_tick( limits_, in, eval_state_ );
        if ( !dec.latched && dec.state == ipc::GuardState::Run )
        {
            if ( tracked_core_pid_ <= 0 )
            {
                tracked_core_pid_ = effective_pid;
            }
            core_ever_observed_ = true;
        }
        if ( !dec.latched && dec.state == ipc::GuardState::Run && in.telem_read_ok )
        {
            dec = handle_terminal_train_state( dec, snap.train_state, now_mono_ns );
        }

        // B.3: guard_beat_mono_ns is written ONLY AFTER rules evaluation completes (no beat thread).
        const uint64_t beat_ns = guard_monotonic_ns() + extra_mono_offset_ns;
        last_beat_mono_ns_ = beat_ns;
        shm_writer_.publish_decision( dec, limits_crc32c_, active_session_id_, beat_ns, last_host_rx_mono_ns_ );
        return dec;
    }

    int GuardDaemon::finalize_stop( const GuardDecision& dec,
                                    const Log& log,
                                    SdWatchdog* const watchdog ) noexcept
    {
        const uint64_t beat_ns = guard_monotonic_ns();
        last_beat_mono_ns_ = beat_ns;
        // B.5 step 1: publish Stop reason into GuardControlShm FIRST.
        shm_writer_.publish_decision( dec, limits_crc32c_, active_session_id_, beat_ns, last_host_rx_mono_ns_ );
        log_stop_safe( log, dec );
        if ( tracked_core_pid_ <= 0 )
        {
            log_warn_safe( log, "aurora-guard: no live core PID was ever observed" );
        }

        // B.5 step 2: write B8 incident JSON; failure must never hang or skip non-zero exit.
        if ( !cfg_.incident_dir.empty() )
        {
            GuardIncidentMeta meta {};
            meta.reason = dec.reason;
            meta.observed_value = dec.observed_value;
            meta.limit_value = dec.limit_value;
            meta.stop_mono_ns = ( dec.stop_mono_ns != 0ULL ) ? dec.stop_mono_ns : beat_ns;
            meta.limits_crc32c = limits_crc32c_;
            meta.session_id = active_session_id_;
            meta.lesson_seq = latest_lesson_seq_;
            meta.trial_idx = latest_trial_idx_;
            meta.wire_session_id = wire_session_.session_locked() ? wire_session_.locked_session_id() : std::string_view();

            const Status inc_st = write_guard_incident_json( cfg_.incident_dir, meta, snapshot_ring_, &last_incident_path_ );
            if ( !inc_st.ok() )
            {
                log_error_status_safe( log, "aurora-guard incident write failed (exiting anyway)", inc_st );
            }
        }

        // B.5 step 3: notify systemd and return non-zero exit code immediately.
        if ( watchdog != nullptr )
        {
            watchdog->notify_stopping();
        }
        const uint32_t code = static_cast<uint32_t>( dec.reason );
        return ( code >= 1u && code <= 17u ) ? static_cast<int>( 10u + code ) : 1;
    }

    void GuardDaemon::sleep_tick_interruptible( const int wake_fd, const uint64_t tick_start_ns ) const noexcept
    {
        const uint64_t period_ns = static_cast<uint64_t>( std::max( cfg_.tick_period_ms, 1u ) ) * kNsPerMs;
        const uint64_t now_ns = guard_monotonic_ns();
        if ( now_ns >= tick_start_ns && ( now_ns - tick_start_ns ) >= period_ns )
        {
            return;
        }
        const uint64_t rem_ns = ( now_ns >= tick_start_ns ) ? ( period_ns - ( now_ns - tick_start_ns ) ) : period_ns;
        const int rem_ms = static_cast<int>( std::max<uint64_t>( 1ULL, ( rem_ns + kNsPerMs - 1ULL ) / kNsPerMs ) );
        if ( wake_fd >= 0 )
        {
            struct pollfd pfd {};
            pfd.fd = wake_fd;
            pfd.events = POLLIN;
            static_cast<void>( ::poll( &pfd, 1u, rem_ms ) );
            return;
        }
        struct timespec req {};
        req.tv_sec = static_cast<time_t>( rem_ns / 1000000000ULL );
        req.tv_nsec = static_cast<long>( rem_ns % 1000000000ULL );
        // Sleep: fallback for a caller without a wake fd; the daemon waits in poll() above.
        static_cast<void>( ::nanosleep( &req, nullptr ) );
    }

    int GuardDaemon::run( StopFlag& stop, SdWatchdog& watchdog, const Log& log ) noexcept
    {
        if ( !initialized_ )
        {
            return 3;
        }
        watchdog.notify_ready();
        PerfClock::time_point last_wd_ping = PerfClock::now();
        watchdog.ping_now( last_wd_ping );
        log_info_safe( log, "aurora-guard armed and running" );

        const double wd_period_ms = std::min( static_cast<double>( cfg_.watchdog_ping_period_ms ),
                                              watchdog.ping_interval_ms() );
        while ( !stop.requested() )
        {
            const uint64_t tick_start_ns = guard_monotonic_ns();
            const GuardDecision dec = step_once();
            if ( dec.latched || dec.state == ipc::GuardState::Stop )
            {
                return finalize_stop( dec, log, &watchdog );
            }
            if ( session_done_ )
            {
                log_info_safe( log, "aurora-guard: training session finished cleanly (train_state=3)" );
                watchdog.notify_stopping();
                return 0;
            }
            const PerfClock::time_point now_tp = PerfClock::now();
            if ( ms_between( last_wd_ping, now_tp ) >= wd_period_ms )
            {
                watchdog.ping_now( now_tp );
                last_wd_ping = now_tp;
            }
            sleep_tick_interruptible( stop.wake_fd(), tick_start_ns );
        }

        // SIGINT/SIGTERM: latch OperatorCommand (code 16) into GuardControlShm and exit non-zero.
        GuardTickInput stop_in {};
        stop_in.now_mono_ns = guard_monotonic_ns();
        stop_in.external_stop = true;
        stop_in.external_reason = ipc::GuardStopReason::OperatorCommand;
        const GuardDecision sig_dec = evaluate_guard_tick( limits_, stop_in, eval_state_ );
        return finalize_stop( sig_dec, log, &watchdog );
    }
}  // namespace light_ai::guard
