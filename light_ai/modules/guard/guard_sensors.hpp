// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "guard_rules.hpp"

namespace light_ai::guard
{
    inline constexpr std::size_t kGuardSensorPathMaxBytes = 512u;
    inline constexpr std::size_t kGuardMaxThermalPaths = 8u;
    inline constexpr std::size_t kGuardMaxCgroupServices = 8u;
    inline constexpr std::size_t kGuardMaxSlotFiles = 4u;
    inline constexpr std::size_t kGuardSensorReadBufBytes = 16384u;

    // Reference RK3588 paths (callers pass explicit paths; never hardcoded as defaults).
    inline constexpr std::string_view kDefaultSysfsRoot = "/sys";
    inline constexpr std::string_view kDefaultProcRoot = "/proc";
    inline constexpr std::string_view kDefaultMeminfoPath = "/proc/meminfo";
    inline constexpr std::string_view kDefaultCoreCgroupDir =
        "/sys/fs/cgroup/light.slice/light-ai.slice/light-ai-rt.slice/light_ai.service";

    struct GuardSensorsConfig
    {
        bool add_thermal_temp_path( std::string_view path ) noexcept;
        bool add_extra_cgroup_dir( std::string_view dir_path ) noexcept;
        bool add_slot_file( std::string_view path ) noexcept;

    public:
        // Thermal: if thermal_temp_count > 0, polls those exact temp files;
        // otherwise discovers the 5 RK3588 thermal zones under sysfs_root.
        std::string_view sysfs_root {};
        std::array<std::string_view, kGuardMaxThermalPaths> thermal_temp_paths {};
        std::size_t thermal_temp_count = 0u;

        std::string_view proc_root {};
        std::string_view meminfo_path {};

        // Cgroup v2: cgroup_dir is the core service (feeds cgroup_mem_kib);
        // extra_cgroup_dirs are additional monitored services whose memory.current
        // and memory.events (oom, oom_kill) are also checked every poll.
        std::string_view cgroup_dir {};
        std::array<std::string_view, kGuardMaxCgroupServices - 1u> extra_cgroup_dirs {};
        std::size_t extra_cgroup_count = 0u;

        // Approved slots (B10): if slot_file_count > 0, pins those exact files;
        // otherwise pins state_dir/slot_A.bion and state_dir/slot_B.bion (at least one must exist).
        std::string_view state_dir {};
        std::array<std::string_view, kGuardMaxSlotFiles> slot_files {};
        std::size_t slot_file_count = 0u;

        bool require_cma_free = true;
    };

    struct SlotFileStat
    {
        bool equals( const SlotFileStat& other ) const noexcept
        {
            return exists == other.exists && dev == other.dev && ino == other.ino && size == other.size &&
                   mtim_sec == other.mtim_sec && mtim_nsec == other.mtim_nsec;
        }

    public:
        bool exists = false;
        uint64_t dev = 0ULL;
        uint64_t ino = 0ULL;
        int64_t size = 0;
        int64_t mtim_sec = 0;
        int64_t mtim_nsec = 0;
    };

    struct CgroupServiceState
    {
        std::array<char, kGuardSensorPathMaxBytes> current_path {};
        std::array<char, kGuardSensorPathMaxBytes> events_path {};
        bool baseline_valid = false;
        uint64_t events_dev = 0ULL;
        uint64_t events_ino = 0ULL;
        uint64_t prev_oom = 0ULL;
        uint64_t prev_oom_kill = 0ULL;
        uint32_t last_mem_kib = 0u;
    };

    // Pure zero-heap parsers for unit testing and fuzzing.
    bool parse_cgroup_memory_current_kib( std::string_view text, uint32_t& out_kib ) noexcept;
    bool parse_cgroup_memory_events( std::string_view text, uint64_t& out_oom, uint64_t& out_oom_kill ) noexcept;
    bool parse_proc_stat_alive( std::string_view text ) noexcept;

    class GuardSensors : private NonMovable<GuardSensors>
    {
    public:
        GuardSensors() noexcept = default;
        ~GuardSensors() = default;

        // Validates and stores injectable paths into fixed buffers, discovers RK3588 thermal zones
        // (when explicit thermal_temp_paths are not supplied), and seeds cgroup memory.events baselines.
        // Never throws and performs zero heap allocations.
        Status init( const GuardSensorsConfig& cfg ) noexcept;

        // B10: Captures baseline metadata (lstat + O_NOFOLLOW open + fstat) for approved slot file(s).
        // Rejects symlinks, non-regular files, missing required slots, and stat/open errors.
        Status capture_slot_baseline() noexcept;

        // Polls thermal sysfs, /proc/meminfo, all configured cgroup v2 services, and optional B10 slots.
        // Fails closed (ok=false) on any unreadable, missing, symlinked, malformed, decreased-OOM,
        // or recreated-events-inode sensor file. Zero heap allocations.
        GuardSensorSample poll( uint64_t now_mono_ns, bool do_check_slots = true ) noexcept;

        // Checks proc_root/<pid>/stat liveness; pid <= 0, missing, malformed, or 'Z'/'X'/'x' => false.
        bool is_core_alive( int32_t pid ) const noexcept;

        bool initialized() const noexcept { return initialized_; }
        bool slot_baseline_valid() const noexcept { return slot_baseline_valid_; }
        bool cgroup_baseline_valid() const noexcept;
        std::size_t cgroup_service_count() const noexcept { return cgroup_count_; }
        uint32_t last_service_mem_kib( std::size_t service_idx ) const noexcept;

    private:
        using PathBuf = std::array<char, kGuardSensorPathMaxBytes>;

        Status init_thermal( const GuardSensorsConfig& cfg ) noexcept;
        Status init_cgroups( const GuardSensorsConfig& cfg ) noexcept;
        Status init_slots( const GuardSensorsConfig& cfg ) noexcept;
        void seed_cgroup_baseline( std::size_t idx ) noexcept;

        bool read_thermal( float& out_max_temp_c ) noexcept;
        bool read_meminfo( uint32_t& out_avail_kib, uint32_t& out_cma_kib ) noexcept;
        bool read_single_cgroup( std::size_t idx,
                                 uint32_t& out_mem_kib,
                                 uint64_t& out_oom_delta,
                                 uint64_t& out_oom_kill_delta ) noexcept;
        bool read_cgroups( uint32_t& out_core_mem_kib,
                           uint64_t& out_oom_delta,
                           uint64_t& out_oom_kill_delta ) noexcept;
        void check_slots( bool& out_check_ok, bool& out_tampered ) const noexcept;

    private:
        std::array<PathBuf, kGuardMaxThermalPaths> thermal_paths_ {};
        std::size_t thermal_count_ = 0u;
        bool thermal_discovery_ok_ = false;

        PathBuf proc_root_ {};
        PathBuf meminfo_path_ {};

        std::array<CgroupServiceState, kGuardMaxCgroupServices> cgroups_ {};
        std::size_t cgroup_count_ = 0u;

        std::array<PathBuf, kGuardMaxSlotFiles> slot_paths_ {};
        std::array<SlotFileStat, kGuardMaxSlotFiles> slot_baseline_ {};
        std::size_t slot_count_ = 0u;
        bool slot_all_must_exist_ = false;

        std::array<char, kGuardSensorReadBufBytes> read_buf_ {};
        bool require_cma_free_ = true;
        uint64_t next_sample_seq_ = 1ULL;
        bool slot_baseline_valid_ = false;
        bool initialized_ = false;
    };

    static_assert( sizeof( GuardSensors ) < 65536u, "GuardSensors must stay under 64 KiB budget" );
}  // namespace light_ai::guard
