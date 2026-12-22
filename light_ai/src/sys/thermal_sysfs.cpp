// SPDX-License-Identifier: MIT
// src/sys/thermal_sysfs.cpp
// RK3588 sysfs thermal governor driver (zero heap, std::from_chars/to_chars, UniqueFd, fail-closed).

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

#include "platform/unique_fd.hpp"
#include "sys/thermal_sysfs.hpp"

namespace
{
    constexpr std::array<std::string_view, light_ai::sys::kThermalZoneCount> kZoneTypeNames = { {
            "soc-thermal",
            "bigcore0-thermal",
            "bigcore1-thermal",
            "gpu-thermal",
            "npu-thermal",
    } };

    constexpr std::array<std::string_view, light_ai::sys::kA76PolicyCount> kA76PolicyRelDirs = { {
            "/devices/system/cpu/cpufreq/policy4",
            "/devices/system/cpu/cpufreq/policy6",
    } };

    constexpr int64_t kMinValidMilliC = -60000;
    constexpr int64_t kMaxValidMilliC = 200000;
    constexpr std::size_t kReadBufBytes = 64u;

    std::string_view trim_ascii( std::string_view sv ) noexcept
    {
        while ( !sv.empty() && ( sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n' ) )
        {
            sv.remove_prefix( 1u );
        }
        while ( !sv.empty() && ( sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n' ) )
        {
            sv.remove_suffix( 1u );
        }
        return sv;
    }

    bool append_sv( char* const dst, const std::size_t cap, std::size_t& pos, const std::string_view part ) noexcept
    {
        if ( part.size() >= cap - pos )
            return false;
        if ( !part.empty() )
            std::memcpy( dst + pos, part.data(), part.size() );
        pos += part.size();
        dst[pos] = '\0';
        return true;
    }

    bool format_path( std::array<char, light_ai::sys::kSysfsPathMaxBytes>& dst,
                      const std::string_view p1,
                      const std::string_view p2,
                      const std::string_view p3 = "" ) noexcept
    {
        std::size_t pos = 0u;
        dst[0] = '\0';
        const bool ok = append_sv( dst.data(), dst.size(), pos, p1 ) && append_sv( dst.data(), dst.size(), pos, p2 ) &&
                        append_sv( dst.data(), dst.size(), pos, p3 );
        if ( !ok )
            dst[0] = '\0';
        return ok;
    }

    bool format_zone_path( std::array<char, light_ai::sys::kSysfsPathMaxBytes>& dst,
                           const std::string_view root,
                           const std::size_t idx,
                           const std::string_view leaf ) noexcept
    {
        std::array<char, 16> num_buf {};
        const auto res = std::to_chars( num_buf.data(), num_buf.data() + num_buf.size(), idx );
        if ( res.ec != std::errc {} )
            return false;
        const std::string_view idx_sv( num_buf.data(), static_cast<std::size_t>( res.ptr - num_buf.data() ) );
        std::size_t pos = 0u;
        dst[0] = '\0';
        const bool ok = append_sv( dst.data(), dst.size(), pos, root ) &&
                        append_sv( dst.data(), dst.size(), pos, "/class/thermal/thermal_zone" ) &&
                        append_sv( dst.data(), dst.size(), pos, idx_sv ) && append_sv( dst.data(), dst.size(), pos, leaf );
        if ( !ok )
            dst[0] = '\0';
        return ok;
    }

    bool read_sysfs_small( const char* const path, std::array<char, kReadBufBytes>& buf, std::size_t& out_len ) noexcept
    {
        out_len = 0u;
        if ( path == nullptr || path[0] == '\0' )
            return false;
        const light_ai::platform::UniqueFd fd( ::open( path, O_RDONLY | O_CLOEXEC | O_NONBLOCK ) );
        if ( !fd.valid() )
            return false;
        std::size_t total = 0u;
        while ( total < buf.size() - 1u )
        {
            const ssize_t n = ::read( fd.get(), buf.data() + total, ( buf.size() - 1u ) - total );
            if ( n > 0 )
            {
                total += static_cast<std::size_t>( n );
                continue;
            }
            if ( n == 0 )
                break;
            if ( errno == EINTR )
                continue;
            return false;
        }
        buf[total] = '\0';
        out_len = total;
        return total > 0u;
    }

    Status write_sysfs_ascii( const char* const path, const std::string_view payload ) noexcept
    {
        if ( path == nullptr || path[0] == '\0' )
            return make_status( Errc::Invalid, "thermal_sysfs: empty sysfs write path" );
        const light_ai::platform::UniqueFd fd( ::open( path, O_WRONLY | O_CLOEXEC | O_NONBLOCK ) );
        if ( !fd.valid() )
            return errno_status( Errc::Failed, "thermal_sysfs: open for write failed", errno );
        std::size_t written = 0u;
        while ( written < payload.size() )
        {
            const ssize_t n = ::write( fd.get(), payload.data() + written, payload.size() - written );
            if ( n > 0 )
            {
                written += static_cast<std::size_t>( n );
                continue;
            }
            if ( n < 0 && errno == EINTR )
                continue;
            return errno_status( Errc::Failed, "thermal_sysfs: write failed", errno );
        }
        return {};
    }

    Status write_u32_sysfs( const char* const path, const uint32_t value ) noexcept
    {
        std::array<char, 24> buf {};
        const auto res = std::to_chars( buf.data(), buf.data() + buf.size() - 1u, value );
        if ( res.ec != std::errc {} )
            return make_status( Errc::Invalid, "thermal_sysfs: uint32 format failed" );
        *res.ptr = '\n';
        const std::size_t len = static_cast<std::size_t>( ( res.ptr - buf.data() ) + 1 );
        return write_sysfs_ascii( path, std::string_view( buf.data(), len ) );
    }

    std::size_t match_zone_slot( const std::string_view zone_type ) noexcept
    {
        for ( std::size_t i = 0u; i < kZoneTypeNames.size(); ++i )
        {
            if ( zone_type == kZoneTypeNames[i] )
                return i;
        }
        return light_ai::sys::kThermalZoneCount;
    }

    float& sample_field( core::ThermalSample& sample, const std::size_t slot ) noexcept
    {
        switch ( slot )
        {
            case 0u:
                return sample.soc_c;
            case 1u:
                return sample.bigcore0_c;
            case 2u:
                return sample.bigcore1_c;
            case 3u:
                return sample.gpu_c;
            default:
                return sample.npu_c;
        }
    }
}  // namespace

namespace light_ai::sys
{
    bool parse_millidegrees_c( const std::string_view text, float& out_c ) noexcept
    {
        const std::string_view trimmed = trim_ascii( text );
        if ( trimmed.empty() )
            return false;
        int64_t milli_c = 0;
        const auto res = std::from_chars( trimmed.data(), trimmed.data() + trimmed.size(), milli_c, 10 );
        if ( res.ec != std::errc {} || res.ptr != trimmed.data() + trimmed.size() )
            return false;
        if ( milli_c < kMinValidMilliC || milli_c > kMaxValidMilliC )
            return false;
        out_c = static_cast<float>( milli_c ) / 1000.0f;
        return true;
    }

    bool parse_khz_value( const std::string_view text, uint32_t& out_khz ) noexcept
    {
        const std::string_view trimmed = trim_ascii( text );
        if ( trimmed.empty() )
            return false;
        uint32_t khz = 0u;
        const auto res = std::from_chars( trimmed.data(), trimmed.data() + trimmed.size(), khz, 10 );
        if ( res.ec != std::errc {} || res.ptr != trimmed.data() + trimmed.size() || khz == 0u )
            return false;
        out_khz = khz;
        return true;
    }

    void ThermalSysfs::discover_zones( const std::string_view sysfs_root ) noexcept
    {
        zone_found_.fill( false );
        for ( std::size_t z = 0u; z < kMaxScannedThermalZones; ++z )
        {
            PathBuf type_path {};
            if ( !format_zone_path( type_path, sysfs_root, z, "/type" ) )
                continue;
            std::array<char, kReadBufBytes> buf {};
            std::size_t len = 0u;
            if ( !read_sysfs_small( type_path.data(), buf, len ) )
                continue;
            const std::string_view ztype = trim_ascii( std::string_view( buf.data(), len ) );
            const std::size_t slot = match_zone_slot( ztype );
            if ( slot >= kThermalZoneCount || zone_found_[slot] )
                continue;
            if ( format_zone_path( zone_temp_paths_[slot], sysfs_root, z, "/temp" ) )
                zone_found_[slot] = true;
        }
    }

    void ThermalSysfs::setup_cpufreq_paths( const std::string_view sysfs_root ) noexcept
    {
        initial_a76_max_khz_.fill( 0u );
        last_applied_khz_.fill( 0u );
        for ( std::size_t i = 0u; i < kA76PolicyCount; ++i )
        {
            if ( !format_path( a76_max_freq_paths_[i], sysfs_root, kA76PolicyRelDirs[i], "/scaling_max_freq" ) )
                continue;
            PathBuf info_max_path {};
            const bool has_info_path = format_path( info_max_path, sysfs_root, kA76PolicyRelDirs[i], "/cpuinfo_max_freq" );

            std::array<char, kReadBufBytes> buf {};
            std::size_t len = 0u;
            uint32_t cur_khz = 0u;
            if ( read_sysfs_small( a76_max_freq_paths_[i].data(), buf, len ) &&
                 parse_khz_value( std::string_view( buf.data(), len ), cur_khz ) )
            {
                // Seed last_applied_khz_ with live scaling_max_freq so Normal state performs zero spurious writes.
                last_applied_khz_[i] = cur_khz;
                initial_a76_max_khz_[i] = cur_khz;
            }
            uint32_t hw_max_khz = 0u;
            if ( has_info_path && read_sysfs_small( info_max_path.data(), buf, len ) &&
                 parse_khz_value( std::string_view( buf.data(), len ), hw_max_khz ) )
            {
                initial_a76_max_khz_[i] = hw_max_khz;
            }
        }
    }

    void ThermalSysfs::setup_pwm_path( const std::string_view sysfs_root ) noexcept
    {
        pwm_path_[0] = '\0';
        if ( !policy_.config().has_pwm_fan )
            return;
        (void)format_path( pwm_path_, sysfs_root, "/class/hwmon/hwmon0/pwm1" );
    }

    Status ThermalSysfs::init( const std::string_view sysfs_root, const core::ThermalPolicyConfig& policy_cfg ) noexcept
    {
        if ( sysfs_root.empty() )
            return make_status( Errc::Invalid, "thermal_sysfs: empty sysfs_root" );
        std::string_view root = sysfs_root;
        while ( root.size() > 1u && root.back() == '/' )
            root.remove_suffix( 1u );

        policy_ = core::ThermalPolicy( policy_cfg );
        discover_zones( root );
        setup_cpufreq_paths( root );
        setup_pwm_path( root );
        initialized_ = true;
        return {};
    }

    bool ThermalSysfs::read_sample( const uint64_t ts_mono_ns, core::ThermalSample& out ) const noexcept
    {
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        out = core::ThermalSample { ts_mono_ns, nan_val, nan_val, nan_val, nan_val, nan_val };
        if ( !initialized_ )
            return false;

        bool all_ok = true;
        for ( std::size_t i = 0u; i < kThermalZoneCount; ++i )
        {
            if ( !zone_found_[i] )
            {
                all_ok = false;
                continue;
            }
            std::array<char, kReadBufBytes> buf {};
            std::size_t len = 0u;
            float temp_c = nan_val;
            if ( !read_sysfs_small( zone_temp_paths_[i].data(), buf, len ) ||
                 !parse_millidegrees_c( std::string_view( buf.data(), len ), temp_c ) )
            {
                all_ok = false;
                continue;
            }
            sample_field( out, i ) = temp_c;
        }
        return all_ok;
    }

    Status ThermalSysfs::apply_action( const core::ThermalAction& action ) noexcept
    {
        if ( !initialized_ )
            return make_status( Errc::Failed, "thermal_sysfs: apply_action called before init()" );

        Status first_err {};
        for ( std::size_t i = 0u; i < kA76PolicyCount; ++i )
        {
            const uint32_t target_khz = ( action.a76_max_freq_khz > 0u ) ? action.a76_max_freq_khz : initial_a76_max_khz_[i];
            if ( target_khz == 0u || target_khz == last_applied_khz_[i] || a76_max_freq_paths_[i][0] == '\0' )
                continue;
            const Status wr = write_u32_sysfs( a76_max_freq_paths_[i].data(), target_khz );
            if ( wr.ok() )
            {
                last_applied_khz_[i] = target_khz;
                continue;
            }
            if ( first_err.ok() )
                first_err = wr;
        }

        if ( policy_.config().has_pwm_fan && pwm_path_[0] != '\0' )
        {
            const uint32_t pwm_val = action.set_pwm_full ? 255u : 0u;
            const Status pwm_st = write_u32_sysfs( pwm_path_.data(), pwm_val );
            if ( !pwm_st.ok() && first_err.ok() )
                first_err = pwm_st;
        }
        return first_err;
    }

    core::ThermalAction ThermalSysfs::poll_once( const uint64_t ts_mono_ns, Status* const apply_st ) noexcept
    {
        core::ThermalSample sample {};
        (void)read_sample( ts_mono_ns, sample );
        last_sample_ = sample;
        const core::ThermalAction action = policy_.update( sample );
        const Status st = apply_action( action );
        if ( apply_st != nullptr )
            *apply_st = st;
        return action;
    }

    bool ThermalSysfs::zone_discovered( const ThermalZoneSlot slot ) const noexcept
    {
        const std::size_t idx = static_cast<std::size_t>( slot );
        return idx < kThermalZoneCount && zone_found_[idx];
    }

    uint32_t ThermalSysfs::cached_policy_max_khz( const std::size_t policy_idx ) const noexcept
    {
        return policy_idx < kA76PolicyCount ? initial_a76_max_khz_[policy_idx] : 0u;
    }
}  // namespace light_ai::sys
