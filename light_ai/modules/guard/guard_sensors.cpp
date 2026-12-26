// SPDX-License-Identifier: MIT
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

#include "guard_sensors.hpp"
#include "platform/unique_fd.hpp"
#include "sys/meminfo_preflight.hpp"
#include "sys/thermal_sysfs.hpp"

namespace light_ai::guard
{
    namespace
    {
        constexpr std::size_t kThermalReadBufBytes = 64u;
        constexpr std::size_t kCgroupCurrentBufBytes = 64u;
        constexpr std::size_t kCgroupEventsBufBytes = 4096u;
        constexpr std::size_t kProcStatBufBytes = 1024u;
        constexpr std::size_t kMaxScannedThermalZones = 32u;
        constexpr int kMaxReadSteps = 64;
        constexpr std::string_view kThermalZoneRelPrefix = "class/thermal/thermal_zone";
        constexpr std::string_view kProcStatTail = "/stat";

        constexpr std::array<std::string_view, sys::kThermalZoneCount> kRk3588ZoneTypes = { {
            "soc-thermal",
            "bigcore0-thermal",
            "bigcore1-thermal",
            "gpu-thermal",
            "npu-thermal",
        } };

        enum class SlotProbeKind : uint8_t
        {
            Ok = 0u,
            Missing = 1u,
            TamperedOrNonRegular = 2u,
            IoError = 3u,
        };

        bool has_embedded_nul( const std::string_view text ) noexcept
        {
            return text.find( '\0' ) != std::string_view::npos;
        }

        std::string_view strip_trailing_slashes( std::string_view dir ) noexcept
        {
            while ( dir.size() > 1u && dir.back() == '/' )
            {
                dir.remove_suffix( 1u );
            }
            return dir;
        }

        std::string_view trim_ascii_ws( std::string_view text ) noexcept
        {
            while ( !text.empty() &&
                    ( text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n' ) )
            {
                text.remove_prefix( 1u );
            }
            while ( !text.empty() &&
                    ( text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n' ) )
            {
                text.remove_suffix( 1u );
            }
            return text;
        }

        bool copy_path_buf( const std::string_view src, std::array<char, kGuardSensorPathMaxBytes>& dst ) noexcept
        {
            dst.fill( '\0' );
            if ( src.empty() || has_embedded_nul( src ) || src.size() >= dst.size() )
            {
                return false;
            }
            std::memcpy( dst.data(), src.data(), src.size() );
            dst[src.size()] = '\0';
            return true;
        }

        bool join_path_buf( const std::string_view dir_in,
                            const std::string_view suffix,
                            std::array<char, kGuardSensorPathMaxBytes>& dst ) noexcept
        {
            dst.fill( '\0' );
            const std::string_view dir = strip_trailing_slashes( dir_in );
            if ( dir.empty() || suffix.empty() || has_embedded_nul( dir ) || has_embedded_nul( suffix ) )
            {
                return false;
            }
            const bool need_slash = dir.back() != '/';
            const std::size_t total = dir.size() + ( need_slash ? 1u : 0u ) + suffix.size();
            if ( total >= dst.size() )
            {
                return false;
            }
            std::memcpy( dst.data(), dir.data(), dir.size() );
            std::size_t pos = dir.size();
            if ( need_slash )
            {
                dst[pos] = '/';
                ++pos;
            }
            std::memcpy( dst.data() + pos, suffix.data(), suffix.size() );
            dst[pos + suffix.size()] = '\0';
            return true;
        }

        bool format_thermal_zone_path( const std::string_view root,
                                       const std::size_t zone_idx,
                                       const std::string_view leaf,
                                       std::array<char, kGuardSensorPathMaxBytes>& dst ) noexcept
        {
            std::array<char, 48> rel {};
            std::memcpy( rel.data(), kThermalZoneRelPrefix.data(), kThermalZoneRelPrefix.size() );
            const std::to_chars_result res =
                std::to_chars( rel.data() + kThermalZoneRelPrefix.size(), rel.data() + rel.size() - leaf.size(), zone_idx, 10 );
            if ( res.ec != std::errc() )
            {
                return false;
            }
            const std::size_t num_end = static_cast<std::size_t>( res.ptr - rel.data() );
            if ( num_end + leaf.size() > rel.size() )
            {
                return false;
            }
            std::memcpy( rel.data() + num_end, leaf.data(), leaf.size() );
            return join_path_buf( root, std::string_view( rel.data(), num_end + leaf.size() ), dst );
        }

        std::size_t match_rk3588_zone( const std::string_view ztype ) noexcept
        {
            for ( std::size_t i = 0u; i < kRk3588ZoneTypes.size(); ++i )
            {
                if ( ztype == kRk3588ZoneTypes[i] )
                {
                    return i;
                }
            }
            return sys::kThermalZoneCount;
        }

        bool parse_u64_strict( const std::string_view text, uint64_t& out_val ) noexcept
        {
            if ( text.empty() || text.front() < '0' || text.front() > '9' )
            {
                return false;
            }
            uint64_t val = 0ULL;
            const char* const begin = text.data();
            const char* const end = begin + text.size();
            const std::from_chars_result res = std::from_chars( begin, end, val, 10 );
            if ( res.ec != std::errc() || res.ptr != end )
            {
                return false;
            }
            out_val = val;
            return true;
        }

        uint64_t saturating_add_u64( const uint64_t a, const uint64_t b ) noexcept
        {
            const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
            return ( max_u64 - a < b ) ? max_u64 : ( a + b );
        }

        // Reads fd to EOF into buf; out_total is written only on success.
        // False on a read error, an empty file, a filled buffer (possible truncation) or no EOF within kMaxReadSteps.
        bool read_fd_to_eof_bounded( const int fd, char* const buf, const std::size_t buf_cap, std::size_t& out_total ) noexcept
        {
            std::size_t total = 0u;
            for ( int step = 0; step < kMaxReadSteps; ++step )
            {
                const std::size_t avail = buf_cap - total;
                const ssize_t n = ::read( fd, buf + total, avail );
                if ( n == 0 )
                {
                    if ( total == 0u )
                    {
                        return false;
                    }
                    out_total = total;
                    return true;
                }
                if ( n < 0 )
                {
                    if ( errno == EINTR )
                    {
                        continue;
                    }
                    return false;
                }
                total += static_cast<std::size_t>( n );
                if ( total >= buf_cap )
                {
                    return false;
                }
            }
            return false;
        }

        // Reads a regular or virtual (procfs/sysfs/cgroupfs) file into a bounded buffer.
        // Rejects symlinks (O_NOFOLLOW), non-regular files, empty files, and truncated files.
        bool read_virtual_file_bounded( const char* const path,
                                        char* const buf,
                                        const std::size_t buf_cap,
                                        std::size_t& out_len,
                                        struct stat* const out_stat ) noexcept
        {
            out_len = 0u;
            if ( path == nullptr || path[0] == '\0' || buf == nullptr || buf_cap < 2u )
            {
                return false;
            }
            const platform::UniqueFd fd( ::open( path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK ) );
            if ( !fd.valid() )
            {
                return false;
            }
            struct stat st {};
            if ( ::fstat( fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) )
            {
                return false;
            }
            if ( !read_fd_to_eof_bounded( fd.get(), buf, buf_cap, out_len ) )
            {
                return false;
            }
            if ( out_stat != nullptr )
            {
                *out_stat = st;
            }
            return true;
        }

        bool parse_event_line( const std::string_view raw_line,
                               bool& has_oom,
                               uint64_t& oom_val,
                               bool& has_oom_kill,
                               uint64_t& oom_kill_val ) noexcept
        {
            const std::string_view line = trim_ascii_ws( raw_line );
            if ( line.empty() )
            {
                return true;
            }
            const std::size_t sp = line.find_first_of( " \t" );
            if ( sp == std::string_view::npos )
            {
                return false;
            }
            const std::string_view key = line.substr( 0u, sp );
            const std::string_view val_sv = trim_ascii_ws( line.substr( sp + 1u ) );
            if ( key == "oom" )
            {
                if ( has_oom || !parse_u64_strict( val_sv, oom_val ) )
                {
                    return false;
                }
                has_oom = true;
                return true;
            }
            if ( key == "oom_kill" )
            {
                if ( has_oom_kill || !parse_u64_strict( val_sv, oom_kill_val ) )
                {
                    return false;
                }
                has_oom_kill = true;
                return true;
            }
            return true;
        }

        // B10 hardened slot probe: lstat + open(O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK) + fstat.
        // Rejects symlinks, non-regular files, and lstat/fstat dev/ino TOCTOU swaps.
        SlotProbeKind probe_slot_secure( const char* const path, SlotFileStat& out_stat ) noexcept
        {
            out_stat = SlotFileStat {};
            struct stat lst {};
            if ( ::lstat( path, &lst ) != 0 )
            {
                if ( errno == ENOENT || errno == ENOTDIR )
                {
                    return SlotProbeKind::Missing;
                }
                return SlotProbeKind::IoError;
            }
            if ( S_ISLNK( lst.st_mode ) || !S_ISREG( lst.st_mode ) )
            {
                return SlotProbeKind::TamperedOrNonRegular;
            }
            const platform::UniqueFd fd( ::open( path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK ) );
            if ( !fd.valid() )
            {
                if ( errno == ELOOP )
                {
                    return SlotProbeKind::TamperedOrNonRegular;
                }
                if ( errno == ENOENT || errno == ENOTDIR )
                {
                    return SlotProbeKind::Missing;
                }
                return SlotProbeKind::IoError;
            }
            struct stat fst {};
            if ( ::fstat( fd.get(), &fst ) != 0 )
            {
                return SlotProbeKind::IoError;
            }
            if ( !S_ISREG( fst.st_mode ) || fst.st_dev != lst.st_dev || fst.st_ino != lst.st_ino )
            {
                return SlotProbeKind::TamperedOrNonRegular;
            }
            out_stat.exists = true;
            out_stat.dev = static_cast<uint64_t>( fst.st_dev );
            out_stat.ino = static_cast<uint64_t>( fst.st_ino );
            out_stat.size = static_cast<int64_t>( fst.st_size );
            out_stat.mtim_sec = static_cast<int64_t>( fst.st_mtim.tv_sec );
            out_stat.mtim_nsec = static_cast<int64_t>( fst.st_mtim.tv_nsec );
            return SlotProbeKind::Ok;
        }
    }  // namespace

    bool GuardSensorsConfig::add_thermal_temp_path( const std::string_view path ) noexcept
    {
        if ( path.empty() || thermal_temp_count >= kGuardMaxThermalPaths )
        {
            return false;
        }
        thermal_temp_paths[thermal_temp_count] = path;
        ++thermal_temp_count;
        return true;
    }

    bool GuardSensorsConfig::add_extra_cgroup_dir( const std::string_view dir_path ) noexcept
    {
        if ( dir_path.empty() || extra_cgroup_count >= extra_cgroup_dirs.size() )
        {
            return false;
        }
        extra_cgroup_dirs[extra_cgroup_count] = dir_path;
        ++extra_cgroup_count;
        return true;
    }

    bool GuardSensorsConfig::add_slot_file( const std::string_view path ) noexcept
    {
        if ( path.empty() || slot_file_count >= kGuardMaxSlotFiles )
        {
            return false;
        }
        slot_files[slot_file_count] = path;
        ++slot_file_count;
        return true;
    }

    bool parse_cgroup_memory_current_kib( const std::string_view text, uint32_t& out_kib ) noexcept
    {
        const std::string_view trimmed = trim_ascii_ws( text );
        uint64_t bytes = 0ULL;
        if ( !parse_u64_strict( trimmed, bytes ) )
        {
            return false;
        }
        const uint64_t kib = ( bytes / 1024ULL ) + ( ( bytes % 1024ULL ) != 0ULL ? 1ULL : 0ULL );
        if ( kib > static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() ) )
        {
            return false;
        }
        out_kib = static_cast<uint32_t>( kib );
        return true;
    }

    bool parse_cgroup_memory_events( const std::string_view text,
                                     uint64_t& out_oom,
                                     uint64_t& out_oom_kill ) noexcept
    {
        if ( text.empty() || has_embedded_nul( text ) )
        {
            return false;
        }
        bool has_oom = false;
        bool has_oom_kill = false;
        uint64_t oom_val = 0ULL;
        uint64_t oom_kill_val = 0ULL;
        std::size_t pos = 0u;
        while ( pos < text.size() )
        {
            const std::size_t nl = text.find( '\n', pos );
            const std::size_t end = ( nl == std::string_view::npos ) ? text.size() : nl;
            const std::string_view line = text.substr( pos, end - pos );
            if ( !parse_event_line( line, has_oom, oom_val, has_oom_kill, oom_kill_val ) )
            {
                return false;
            }
            pos = ( nl == std::string_view::npos ) ? text.size() : ( nl + 1u );
        }
        if ( !has_oom || !has_oom_kill )
        {
            return false;
        }
        out_oom = oom_val;
        out_oom_kill = oom_kill_val;
        return true;
    }

    bool parse_proc_stat_alive( const std::string_view text ) noexcept
    {
        if ( text.empty() || has_embedded_nul( text ) )
        {
            return false;
        }
        const std::size_t lparen = text.find( '(' );
        const std::size_t rparen = text.rfind( ')' );
        if ( lparen == std::string_view::npos || rparen == std::string_view::npos || lparen >= rparen ||
             rparen + 2u >= text.size() || text[rparen + 1u] != ' ' )
        {
            return false;
        }
        const char state = text[rparen + 2u];
        if ( state == 'Z' || state == 'X' || state == 'x' )
        {
            return false;
        }
        return state >= 'A' && state <= 'Z';
    }

    Status GuardSensors::init_thermal( const GuardSensorsConfig& cfg ) noexcept
    {
        thermal_count_ = 0u;
        thermal_discovery_ok_ = false;
        if ( cfg.thermal_temp_count > kGuardMaxThermalPaths )
        {
            return make_status( Errc::Invalid, "guard_sensors: too many thermal_temp_paths" );
        }
        if ( cfg.thermal_temp_count > 0u )
        {
            for ( std::size_t i = 0u; i < cfg.thermal_temp_count; ++i )
            {
                if ( !copy_path_buf( cfg.thermal_temp_paths[i], thermal_paths_[i] ) )
                {
                    return make_status( Errc::Invalid, "guard_sensors: invalid thermal temp path" );
                }
            }
            thermal_count_ = cfg.thermal_temp_count;
            thermal_discovery_ok_ = true;
            return {};
        }
        const std::string_view root = strip_trailing_slashes( cfg.sysfs_root );
        if ( root.empty() || has_embedded_nul( root ) )
        {
            return make_status( Errc::Invalid, "guard_sensors: empty sysfs_root and thermal_temp_paths" );
        }
        std::array<bool, sys::kThermalZoneCount> found {};
        std::size_t found_count = 0u;
        for ( std::size_t z = 0u; z < kMaxScannedThermalZones; ++z )
        {
            PathBuf type_path {};
            if ( !format_thermal_zone_path( root, z, "/type", type_path ) )
            {
                continue;
            }
            std::size_t len = 0u;
            if ( !read_virtual_file_bounded( type_path.data(), read_buf_.data(), kThermalReadBufBytes, len, nullptr ) )
            {
                continue;
            }
            const std::string_view ztype = trim_ascii_ws( std::string_view( read_buf_.data(), len ) );
            const std::size_t slot = match_rk3588_zone( ztype );
            if ( slot >= sys::kThermalZoneCount || found[slot] )
            {
                continue;
            }
            if ( format_thermal_zone_path( root, z, "/temp", thermal_paths_[slot] ) )
            {
                found[slot] = true;
                ++found_count;
            }
        }
        thermal_count_ = sys::kThermalZoneCount;
        thermal_discovery_ok_ = ( found_count == sys::kThermalZoneCount );
        return {};
    }

    Status GuardSensors::init_cgroups( const GuardSensorsConfig& cfg ) noexcept
    {
        cgroup_count_ = 0u;
        if ( cfg.extra_cgroup_count > cfg.extra_cgroup_dirs.size() )
        {
            return make_status( Errc::Invalid, "guard_sensors: too many extra_cgroup_dirs" );
        }
        if ( cfg.cgroup_dir.empty() )
        {
            if ( cfg.extra_cgroup_count > 0u )
            {
                return make_status( Errc::Invalid, "guard_sensors: extra_cgroup_dirs set without core cgroup_dir" );
            }
            return {};
        }
        cgroups_[0] = CgroupServiceState {};
        if ( !join_path_buf( cfg.cgroup_dir, "memory.current", cgroups_[0].current_path ) ||
             !join_path_buf( cfg.cgroup_dir, "memory.events", cgroups_[0].events_path ) )
        {
            return make_status( Errc::Invalid, "guard_sensors: core cgroup_dir path invalid or too long" );
        }
        for ( std::size_t i = 0u; i < cfg.extra_cgroup_count; ++i )
        {
            const std::size_t idx = i + 1u;
            cgroups_[idx] = CgroupServiceState {};
            if ( !join_path_buf( cfg.extra_cgroup_dirs[i], "memory.current", cgroups_[idx].current_path ) ||
                 !join_path_buf( cfg.extra_cgroup_dirs[i], "memory.events", cgroups_[idx].events_path ) )
            {
                return make_status( Errc::Invalid, "guard_sensors: extra cgroup_dir path invalid or too long" );
            }
        }
        cgroup_count_ = 1u + cfg.extra_cgroup_count;
        for ( std::size_t i = 0u; i < cgroup_count_; ++i )
        {
            seed_cgroup_baseline( i );
        }
        return {};
    }

    void GuardSensors::seed_cgroup_baseline( const std::size_t idx ) noexcept
    {
        CgroupServiceState& st = cgroups_[idx];
        std::size_t ev_len = 0u;
        struct stat ev_stat {};
        if ( !read_virtual_file_bounded( st.events_path.data(), read_buf_.data(), kCgroupEventsBufBytes, ev_len,
                                         &ev_stat ) )
        {
            return;
        }
        uint64_t oom = 0ULL;
        uint64_t oom_kill = 0ULL;
        if ( !parse_cgroup_memory_events( std::string_view( read_buf_.data(), ev_len ), oom, oom_kill ) )
        {
            return;
        }
        st.baseline_valid = true;
        st.events_dev = static_cast<uint64_t>( ev_stat.st_dev );
        st.events_ino = static_cast<uint64_t>( ev_stat.st_ino );
        st.prev_oom = oom;
        st.prev_oom_kill = oom_kill;
    }

    Status GuardSensors::init_slots( const GuardSensorsConfig& cfg ) noexcept
    {
        slot_count_ = 0u;
        slot_all_must_exist_ = false;
        slot_baseline_valid_ = false;
        if ( cfg.slot_file_count > kGuardMaxSlotFiles )
        {
            return make_status( Errc::Invalid, "guard_sensors: too many slot_files" );
        }
        if ( cfg.slot_file_count > 0u )
        {
            for ( std::size_t i = 0u; i < cfg.slot_file_count; ++i )
            {
                if ( !copy_path_buf( cfg.slot_files[i], slot_paths_[i] ) )
                {
                    return make_status( Errc::Invalid, "guard_sensors: invalid slot file path" );
                }
            }
            slot_count_ = cfg.slot_file_count;
            slot_all_must_exist_ = true;
            return {};
        }
        if ( !cfg.state_dir.empty() )
        {
            if ( !join_path_buf( cfg.state_dir, "slot_A.bion", slot_paths_[0] ) ||
                 !join_path_buf( cfg.state_dir, "slot_B.bion", slot_paths_[1] ) )
            {
                return make_status( Errc::Invalid, "guard_sensors: state_dir path too long" );
            }
            slot_count_ = 2u;
            slot_all_must_exist_ = false;
        }
        return {};
    }

    Status GuardSensors::init( const GuardSensorsConfig& cfg ) noexcept
    {
        initialized_ = false;
        thermal_count_ = 0u;
        thermal_discovery_ok_ = false;
        cgroup_count_ = 0u;
        slot_count_ = 0u;
        slot_all_must_exist_ = false;
        next_sample_seq_ = 1ULL;
        slot_baseline_valid_ = false;
        require_cma_free_ = cfg.require_cma_free;

        if ( !copy_path_buf( strip_trailing_slashes( cfg.proc_root ), proc_root_ ) ||
             !copy_path_buf( cfg.meminfo_path, meminfo_path_ ) )
        {
            return make_status( Errc::Invalid, "guard_sensors: invalid proc_root or meminfo_path" );
        }
        const Status th_st = init_thermal( cfg );
        if ( !th_st.ok() )
        {
            return th_st;
        }
        const Status cg_st = init_cgroups( cfg );
        if ( !cg_st.ok() )
        {
            return cg_st;
        }
        const Status sl_st = init_slots( cfg );
        if ( !sl_st.ok() )
        {
            return sl_st;
        }
        initialized_ = true;
        return {};
    }

    Status GuardSensors::capture_slot_baseline() noexcept
    {
        slot_baseline_valid_ = false;
        if ( !initialized_ || slot_count_ == 0u )
        {
            return make_status( Errc::Invalid, "guard_sensors: approved slot paths not configured" );
        }
        std::array<SlotFileStat, kGuardMaxSlotFiles> next_base {};
        bool any_exists = false;
        for ( std::size_t i = 0u; i < slot_count_; ++i )
        {
            const SlotProbeKind kind = probe_slot_secure( slot_paths_[i].data(), next_base[i] );
            if ( kind == SlotProbeKind::TamperedOrNonRegular )
            {
                return make_status( Errc::Invalid, "guard_sensors: symlink or non-regular slot file" );
            }
            if ( kind == SlotProbeKind::IoError )
            {
                return make_status( Errc::Failed, "guard_sensors: slot stat/open failed" );
            }
            if ( kind == SlotProbeKind::Missing && slot_all_must_exist_ )
            {
                return make_status( Errc::Absent, "guard_sensors: required approved slot file missing" );
            }
            if ( kind == SlotProbeKind::Ok )
            {
                any_exists = true;
            }
        }
        if ( !any_exists )
        {
            return make_status( Errc::Absent, "guard_sensors: no approved slot file exists in state_dir" );
        }
        slot_baseline_ = next_base;
        slot_baseline_valid_ = true;
        return {};
    }

    bool GuardSensors::read_thermal( float& out_max_temp_c ) noexcept
    {
        out_max_temp_c = 0.0f;
        if ( !thermal_discovery_ok_ || thermal_count_ == 0u )
        {
            return false;
        }
        float max_c = -std::numeric_limits<float>::infinity();
        for ( std::size_t i = 0u; i < thermal_count_; ++i )
        {
            std::size_t len = 0u;
            if ( !read_virtual_file_bounded( thermal_paths_[i].data(), read_buf_.data(), kThermalReadBufBytes, len,
                                             nullptr ) )
            {
                return false;
            }
            float temp_c = 0.0f;
            if ( !sys::parse_millidegrees_c( std::string_view( read_buf_.data(), len ), temp_c ) ||
                 !std::isfinite( temp_c ) )
            {
                return false;
            }
            if ( temp_c > max_c )
            {
                max_c = temp_c;
            }
        }
        if ( !std::isfinite( max_c ) )
        {
            return false;
        }
        out_max_temp_c = max_c;
        return true;
    }

    bool GuardSensors::read_meminfo( uint32_t& out_avail_kib, uint32_t& out_cma_kib ) noexcept
    {
        out_avail_kib = 0u;
        out_cma_kib = 0u;
        std::size_t len = 0u;
        if ( !read_virtual_file_bounded( meminfo_path_.data(), read_buf_.data(), read_buf_.size(), len, nullptr ) )
        {
            return false;
        }
        sys::MeminfoSnapshot snap {};
        const Status st = sys::parse_meminfo( std::string_view( read_buf_.data(), len ), snap );
        if ( !st.ok() || !snap.has_mem_available )
        {
            return false;
        }
        if ( require_cma_free_ && !snap.has_cma_free )
        {
            return false;
        }
        const uint64_t u32_max = static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
        if ( snap.mem_available_kib > u32_max || snap.cma_free_kib > u32_max )
        {
            return false;
        }
        out_avail_kib = static_cast<uint32_t>( snap.mem_available_kib );
        out_cma_kib = snap.has_cma_free ? static_cast<uint32_t>( snap.cma_free_kib ) : 0u;
        return true;
    }

    bool GuardSensors::read_single_cgroup( const std::size_t idx,
                                           uint32_t& out_mem_kib,
                                           uint64_t& out_oom_delta,
                                           uint64_t& out_oom_kill_delta ) noexcept
    {
        out_mem_kib = 0u;
        out_oom_delta = 0ULL;
        out_oom_kill_delta = 0ULL;
        CgroupServiceState& st = cgroups_[idx];

        std::size_t cur_len = 0u;
        if ( !read_virtual_file_bounded( st.current_path.data(), read_buf_.data(), kCgroupCurrentBufBytes, cur_len,
                                         nullptr ) )
        {
            return false;
        }
        uint32_t mem_kib = 0u;
        if ( !parse_cgroup_memory_current_kib( std::string_view( read_buf_.data(), cur_len ), mem_kib ) )
        {
            return false;
        }
        std::size_t ev_len = 0u;
        struct stat ev_stat {};
        if ( !read_virtual_file_bounded( st.events_path.data(), read_buf_.data(), kCgroupEventsBufBytes, ev_len,
                                         &ev_stat ) )
        {
            return false;
        }
        uint64_t oom = 0ULL;
        uint64_t oom_kill = 0ULL;
        if ( !parse_cgroup_memory_events( std::string_view( read_buf_.data(), ev_len ), oom, oom_kill ) )
        {
            return false;
        }

        const uint64_t cur_dev = static_cast<uint64_t>( ev_stat.st_dev );
        const uint64_t cur_ino = static_cast<uint64_t>( ev_stat.st_ino );
        if ( !st.baseline_valid )
        {
            st.baseline_valid = true;
            st.events_dev = cur_dev;
            st.events_ino = cur_ino;
            st.prev_oom = oom;
            st.prev_oom_kill = oom_kill;
            st.last_mem_kib = mem_kib;
            out_mem_kib = mem_kib;
            out_oom_delta = oom;
            out_oom_kill_delta = oom_kill;
            return true;
        }
        // Item 6: OOM counter decrease or recreated memory.events inode indicates service restart -> sensor fault.
        if ( cur_dev != st.events_dev || cur_ino != st.events_ino || oom < st.prev_oom ||
             oom_kill < st.prev_oom_kill )
        {
            return false;
        }
        out_oom_delta = oom - st.prev_oom;
        out_oom_kill_delta = oom_kill - st.prev_oom_kill;
        st.prev_oom = oom;
        st.prev_oom_kill = oom_kill;
        st.last_mem_kib = mem_kib;
        out_mem_kib = mem_kib;
        return true;
    }

    bool GuardSensors::read_cgroups( uint32_t& out_core_mem_kib,
                                     uint64_t& out_oom_delta,
                                     uint64_t& out_oom_kill_delta ) noexcept
    {
        out_core_mem_kib = 0u;
        out_oom_delta = 0ULL;
        out_oom_kill_delta = 0ULL;
        if ( cgroup_count_ == 0u )
        {
            return false;
        }
        bool all_ok = true;
        uint32_t core_mem_kib = 0u;
        uint64_t sum_oom_delta = 0ULL;
        uint64_t sum_oom_kill_delta = 0ULL;
        for ( std::size_t i = 0u; i < cgroup_count_; ++i )
        {
            uint32_t svc_mem_kib = 0u;
            uint64_t svc_oom_delta = 0ULL;
            uint64_t svc_oom_kill_delta = 0ULL;
            if ( !read_single_cgroup( i, svc_mem_kib, svc_oom_delta, svc_oom_kill_delta ) )
            {
                all_ok = false;
                continue;
            }
            if ( i == 0u )
            {
                core_mem_kib = svc_mem_kib;
            }
            sum_oom_delta = saturating_add_u64( sum_oom_delta, svc_oom_delta );
            sum_oom_kill_delta = saturating_add_u64( sum_oom_kill_delta, svc_oom_kill_delta );
        }
        if ( !all_ok )
        {
            return false;
        }
        out_core_mem_kib = core_mem_kib;
        out_oom_delta = sum_oom_delta;
        out_oom_kill_delta = sum_oom_kill_delta;
        return true;
    }

    void GuardSensors::check_slots( bool& out_check_ok, bool& out_tampered ) const noexcept
    {
        out_check_ok = false;
        out_tampered = false;
        if ( slot_count_ == 0u || !slot_baseline_valid_ )
        {
            return;
        }
        for ( std::size_t i = 0u; i < slot_count_; ++i )
        {
            SlotFileStat cur {};
            const SlotProbeKind kind = probe_slot_secure( slot_paths_[i].data(), cur );
            if ( kind == SlotProbeKind::IoError )
            {
                return;
            }
            if ( kind == SlotProbeKind::TamperedOrNonRegular || !cur.equals( slot_baseline_[i] ) )
            {
                out_check_ok = true;
                out_tampered = true;
                return;
            }
        }
        out_check_ok = true;
        out_tampered = false;
    }

    GuardSensorSample GuardSensors::poll( const uint64_t /*now_mono_ns*/, const bool do_check_slots ) noexcept
    {
        GuardSensorSample out {};
        if ( !initialized_ )
        {
            return out;
        }
        out.sample_seq = next_sample_seq_;
        next_sample_seq_ =
            ( next_sample_seq_ == std::numeric_limits<uint64_t>::max() ) ? 1ULL : ( next_sample_seq_ + 1ULL );
        out.thermal_ok = read_thermal( out.max_temp_c );
        out.meminfo_ok = read_meminfo( out.mem_available_kib, out.cma_free_kib );
        out.cgroup_ok = read_cgroups( out.cgroup_mem_kib, out.cgroup_oom_delta, out.cgroup_oom_kill_delta );
        if ( do_check_slots )
        {
            check_slots( out.slot_check_ok, out.slot_tampered );
        }
        else
        {
            out.slot_check_ok = slot_baseline_valid_;
        }
        return out;
    }

    bool GuardSensors::is_core_alive( const int32_t pid ) const noexcept
    {
        if ( !initialized_ || pid <= 0 )
        {
            return false;
        }
        std::array<char, 24u> suffix {};
        const std::to_chars_result res = std::to_chars( suffix.data(), suffix.data() + 14u, pid, 10 );
        if ( res.ec != std::errc() )
        {
            return false;
        }
        const std::size_t num_len = static_cast<std::size_t>( res.ptr - suffix.data() );
        std::memcpy( suffix.data() + num_len, kProcStatTail.data(), kProcStatTail.size() );
        PathBuf stat_path {};
        if ( !join_path_buf( proc_root_.data(), std::string_view( suffix.data(), num_len + kProcStatTail.size() ),
                             stat_path ) )
        {
            return false;
        }
        std::array<char, kProcStatBufBytes> buf {};
        std::size_t len = 0u;
        if ( !read_virtual_file_bounded( stat_path.data(), buf.data(), buf.size(), len, nullptr ) )
        {
            return false;
        }
        return parse_proc_stat_alive( std::string_view( buf.data(), len ) );
    }

    bool GuardSensors::cgroup_baseline_valid() const noexcept
    {
        if ( cgroup_count_ == 0u )
        {
            return false;
        }
        for ( std::size_t i = 0u; i < cgroup_count_; ++i )
        {
            if ( !cgroups_[i].baseline_valid )
            {
                return false;
            }
        }
        return true;
    }

    uint32_t GuardSensors::last_service_mem_kib( const std::size_t service_idx ) const noexcept
    {
        if ( service_idx >= cgroup_count_ )
        {
            return 0u;
        }
        return cgroups_[service_idx].last_mem_kib;
    }
}  // namespace light_ai::guard
