// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "guard_incident.hpp"
#include "guard_limits.hpp"
#include "guard_link_socket.hpp"
#include "guard_protocol.hpp"
#include "guard_rules.hpp"
#include "guard_sensors.hpp"
#include "platform/unique_fd.hpp"
#include "shm_reader.hpp"
#include "sys/sd_watchdog.hpp"

namespace light_ai::guard
{
    inline constexpr std::string_view kDefaultLimitsIniPath = "/etc/light_ai/guard_limits.ini";
    inline constexpr std::string_view kDefaultTelemShmName = "/light_ai_telemetry_v1";
    inline constexpr std::string_view kDefaultGuardSocketPath = "/run/light_ai_guard/link.sock";
    inline constexpr std::string_view kDefaultIncidentDir = "/var/lib/light_ai/incidents";
    inline constexpr std::string_view kDefaultStateDir = "/var/lib/light_ai/bion";

    inline constexpr uint32_t kDefaultTickPeriodMs = 10u;
    inline constexpr uint32_t kDefaultSensorPollPeriodMs = 1000u;
    inline constexpr uint32_t kDefaultWatchdogPingPeriodMs = 500u;

    uint64_t guard_monotonic_ns() noexcept;

    struct GuardDaemonConfig
    {
        std::string config_path {};
        std::string telem_shm_name {};
        std::string guard_shm_name {};
        std::string socket_path {};
        std::string incident_dir {};

        std::string sysfs_root {};
        std::string proc_root {};
        std::string meminfo_path {};
        std::string cgroup_dir {};
        std::vector<std::string> extra_cgroup_dirs {};
        std::string state_dir {};
        std::vector<std::string> slot_files {};
        std::vector<std::string> thermal_temp_paths {};

        std::string core_pid_file {};
        std::string core_comm {};
        int32_t core_pid = 0;

        uint32_t allowed_peer_uid = 0u;
        bool has_allowed_peer_uid = false;
        bool enforce_peer_uid = true;
        bool host_hb_required = true;
        bool post_300k_profile = false;
        bool require_cma_free = true;
        bool unlink_guard_shm_on_close = false;

        uint64_t initial_session_id = 0ULL;
        uint32_t tick_period_ms = kDefaultTickPeriodMs;
        uint32_t sensor_poll_period_ms = kDefaultSensorPollPeriodMs;
        uint32_t watchdog_ping_period_ms = kDefaultWatchdogPingPeriodMs;
    };

    // Populates board defaults and parses CLI flags into out_cfg (atomic on error).
    Status parse_guard_cli( const std::vector<std::string_view>& args,
                            GuardDaemonConfig& out_cfg,
                            bool& out_help ) noexcept;

    // Sole writer of /light_ai_guard_v1 (0640, SeqlockBox<GuardControlShm>).
    // At startup, overwrites any stale segment immediately with GuardState::Arming (B.7).
    class GuardControlShmWriter : private NonMovable<GuardControlShmWriter>
    {
    public:
        GuardControlShmWriter() noexcept = default;
        ~GuardControlShmWriter() { close(); }

        Status open_and_arm( const std::string& shm_name,
                             uint32_t limits_crc32c,
                             uint64_t session_id,
                             uint64_t now_mono_ns,
                             bool unlink_on_close,
                             const Log* log = nullptr ) noexcept;

        void publish_decision( const GuardDecision& dec,
                               uint32_t limits_crc32c,
                               uint64_t session_id,
                               uint64_t guard_beat_mono_ns,
                               uint64_t host_beat_mono_ns ) noexcept;

        void close() noexcept;
        bool is_open() const noexcept { return box_ != nullptr; }

    private:
        std::string shm_name_ {};
        ipc::SeqlockBox<ipc::GuardControlShm>* box_ = nullptr;
        platform::UniqueFd shm_fd_ {};
        bool unlink_on_close_ = false;
    };

    // On-board aurora-guard daemon (PR-GUARD-01b Part 2).
    // Strictly single-threaded tick loop: guard_beat_mono_ns updates ONLY after rules evaluation.
    // B9 invariant: contains zero code to start or resume training.
    class GuardDaemon : private NonMovable<GuardDaemon>
    {
    public:
        GuardDaemon() noexcept = default;
        ~GuardDaemon() { shutdown(); }

        Status init( const GuardDaemonConfig& cfg, const Log& log ) noexcept;
        void shutdown() noexcept;

        // Executes one complete 10 ms guard tick:
        // 1) Read TelemetrySnapshotShm (with retry on concurrent seqlock write),
        // 2) Non-blocking Unix link socket poll,
        // 3) 1 Hz GuardSensors poll + core PID liveness check,
        // 4) Capture now_mono_ns AFTER snapshot read and socket receive (pravka_1 #3),
        // 5) Evaluate GuardRules,
        // 6) Publish GuardControlShm with fresh guard_beat_mono_ns ONLY AFTER rules finish (B.3).
        GuardDecision step_once( uint64_t* out_now_mono_ns = nullptr,
                                 uint64_t extra_mono_offset_ns = 0ULL ) noexcept;

        // Stop sequence (B.5): 1) publish Stop to GuardControlShm, 2) write B8 incident JSON
        // (log error and continue on failure; never hang), 3) notify STOPPING=1 and return non-zero code.
        int finalize_stop( const GuardDecision& dec,
                           const Log& log,
                           SdWatchdog* watchdog = nullptr ) noexcept;

        // Sends READY=1, runs the 10 ms tick loop with <1 s WATCHDOG=1 pings, and exits
        // immediately with non-zero code upon any latched Stop or SIGINT/SIGTERM.
        int run( StopFlag& stop, SdWatchdog& watchdog, const Log& log ) noexcept;

        const GuardLimits& limits() const noexcept { return limits_; }
        uint32_t limits_crc32c() const noexcept { return limits_crc32c_; }
        const GuardEvalState& eval_state() const noexcept { return eval_state_; }
        const GuardSensorSample& last_sensor_sample() const noexcept { return last_sensor_sample_; }
        uint64_t last_beat_mono_ns() const noexcept { return last_beat_mono_ns_; }
        uint64_t last_host_rx_mono_ns() const noexcept { return last_host_rx_mono_ns_; }
        bool host_hb_seen() const noexcept { return host_hb_seen_; }
        const GuardSnapshotRing& snapshot_ring() const noexcept { return snapshot_ring_; }
        const GuardLinkSocket& link_socket() const noexcept { return link_socket_; }
        const std::string& last_incident_path() const noexcept { return last_incident_path_; }
        int32_t tracked_core_pid() const noexcept { return tracked_core_pid_; }
        bool session_done() const noexcept { return session_done_; }
        bool session_aborted() const noexcept { return session_aborted_; }

    private:
        Status build_sensors_config( GuardSensorsConfig& out_scfg ) const noexcept;
        Status build_extra_sensors_config( GuardSensorsConfig& out_scfg ) const noexcept;
        Status init_armed( const Log& log ) noexcept;
        Status init_sensors_and_ring( const Log& log ) noexcept;
        void reset_runtime_state() noexcept;
        bool using_cgroup_pid_discovery() const noexcept { return cfg_.core_pid <= 0 && cfg_.core_pid_file.empty(); }
        bool read_telemetry_with_retry( uint64_t pre_mono_ns,
                                        ipc::TelemetrySnapshotShm& out_snap,
                                        bool& out_attached ) noexcept;
        void discover_core_pid() noexcept;
        int32_t find_unique_cgroup_core_pid() const noexcept;
        bool check_core_alive( int32_t& out_effective_pid ) noexcept;
        void maybe_poll_sensors( uint64_t pre_mono_ns ) noexcept;
        void record_snapshot_if_new( uint64_t now_mono_ns, const ipc::TelemetrySnapshotShm& snap ) noexcept;
        GuardDecision handle_terminal_train_state( const GuardDecision& dec,
                                                   uint32_t train_state,
                                                   uint64_t now_mono_ns ) noexcept;
        void sleep_tick_interruptible( int wake_fd, uint64_t tick_start_ns ) const noexcept;

    private:
        GuardDaemonConfig cfg_ {};
        GuardLimits limits_ {};
        uint32_t limits_crc32c_ = 0u;
        GuardEvalState eval_state_ {};
        HostWireSession wire_session_ {};
        GuardSensors sensors_ {};
        std::optional<GuardSensors> extra_sensors_ {};
        GuardLinkSocket link_socket_ {};
        GuardControlShmWriter shm_writer_ {};
        std::optional<telemetry::TelemetryShmReader> telem_reader_ {};
        GuardSnapshotRing snapshot_ring_ {};

        GuardSensorSample last_sensor_sample_ {};
        uint64_t last_sensor_poll_mono_ns_ = 0ULL;
        bool sensors_polled_once_ = false;
        bool core_cgroup_absent_at_last_poll_ = false;
        bool last_extra_cgroup_ok_ = true;

        bool host_hb_seen_ = false;
        uint64_t last_host_rx_mono_ns_ = 0ULL;
        uint64_t last_beat_mono_ns_ = 0ULL;

        bool have_last_snap_ = false;
        uint32_t last_snap_seq_ = 0u;
        uint64_t active_session_id_ = 0ULL;
        uint64_t latest_lesson_seq_ = 0ULL;
        uint32_t latest_trial_idx_ = 0u;

        std::string cgroup_procs_path_ {};
        int32_t tracked_core_pid_ = 0;
        bool core_ever_observed_ = false;
        std::string last_incident_path_ {};
        bool session_done_ = false;
        bool session_aborted_ = false;
        bool initialized_ = false;
    };
}  // namespace light_ai::guard
