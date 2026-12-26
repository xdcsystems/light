// SPDX-License-Identifier: MIT

#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

#include "core/bit_cast.hpp"
#include "core/crc32c.hpp"
#include "guard_limits.hpp"
#include "ini.h"
#include "platform/unique_fd.hpp"

namespace light_ai::guard
{
    namespace
    {
        struct IniParseState
        {
            GuardLimits limits {};
            uint32_t seen_keys = 0u;
            bool has_error = false;
            Errc errc = Errc::Ok;
            const char* err_msg = "";
        };

        // Every accepted key, one bit each in IniParseState::seen_keys (names are unique across sections).
        constexpr std::array<std::string_view, 22u> kKnownKeys = {
            "arming_timeout_ms",      "telemetry_stale_ms",   "host_heartbeat_timeout_ms",
            "ion_drift_max",          "silence_bio_sec_max",  "high_hz_bio_sec_max",
            "rate_hz_max",            "w_min_floor",          "w_max_ceil",
            "w_sat_frac_max",         "dw_max_abs_max",       "w_hot_max_bytes",
            "da_delta_abs_max",       "rt_p99_jitter_max_ms", "temp_max_c",
            "mem_available_min_kib",  "cma_free_min_kib",     "cgroup_mem_max_kib",
            "cgroup_mem_max_300k_kib", "temp_confirm_samples", "mem_confirm_samples",
            "jitter_confirm_samples",
        };
        static_assert( kKnownKeys.size() <= 32u, "seen_keys bitmask overflow" );

        // Returns false for an unknown key or one already seen. inih re-invokes the handler with the same
        // key for indented continuation lines, so those are rejected here as duplicates too.
        bool mark_key_first_use( const std::string_view key, uint32_t& seen_keys ) noexcept
        {
            for ( size_t i = 0u; i < kKnownKeys.size(); ++i )
            {
                if ( kKnownKeys[i] == key )
                {
                    const uint32_t bit = 1u << static_cast<uint32_t>( i );
                    const bool first_use = ( seen_keys & bit ) == 0u;
                    seen_keys |= bit;
                    return first_use;
                }
            }
            return false;
        }

        bool parse_u64_exact( const std::string_view text, uint64_t& out ) noexcept
        {
            if ( text.empty() )
            {
                return false;
            }
            if ( text.front() < '0' || text.front() > '9' )
            {
                return false;
            }
            uint64_t val = 0ULL;
            const char* const begin = text.data();
            const char* const end = begin + text.size();
            const std::from_chars_result res = std::from_chars( begin, end, val );
            if ( res.ec != std::errc() || res.ptr != end )
            {
                return false;
            }
            out = val;
            return true;
        }

        bool parse_u32_exact( const std::string_view text, uint32_t& out ) noexcept
        {
            uint64_t val = 0ULL;
            if ( !parse_u64_exact( text, val ) || val > 0xFFFFFFFFULL )
            {
                return false;
            }
            out = static_cast<uint32_t>( val );
            return true;
        }

        bool parse_double_exact( const std::string_view text, double& out ) noexcept
        {
            if ( text.empty() || text.size() >= 64u )
            {
                return false;
            }
            if ( text.front() < '0' || text.front() > '9' )
            {
                return false;
            }
            // Decimal grammar only: strtod alone would also accept hex floats such as 0x50.
            if ( text.find_first_not_of( "0123456789.eE+-" ) != std::string_view::npos )
            {
                return false;
            }
            std::array<char, 64> buf {};
            std::memcpy( buf.data(), text.data(), text.size() );
            buf[text.size()] = '\0';

            errno = 0;
            char* end_ptr = nullptr;
            const double val = std::strtod( buf.data(), &end_ptr );
            if ( errno != 0 || end_ptr != buf.data() + text.size() || !std::isfinite( val ) )
            {
                return false;
            }
            out = val;
            return true;
        }

        bool parse_float_exact( const std::string_view text, float& out ) noexcept
        {
            double val = 0.0;
            if ( !parse_double_exact( text, val ) )
            {
                return false;
            }
            // Range check before narrowing: an out-of-range double -> float conversion is undefined.
            if ( std::fabs( val ) > static_cast<double>( std::numeric_limits<float>::max() ) )
            {
                return false;
            }
            const float fval = static_cast<float>( val );
            out = fval;
            return true;
        }

        bool apply_timers_key( const std::string_view key, const std::string_view val, GuardLimits& lim ) noexcept
        {
            if ( key == "arming_timeout_ms" )
            {
                return parse_u64_exact( val, lim.arming_timeout_ms );
            }
            if ( key == "telemetry_stale_ms" )
            {
                return parse_u64_exact( val, lim.telemetry_stale_ms );
            }
            if ( key == "host_heartbeat_timeout_ms" )
            {
                return parse_u64_exact( val, lim.host_heartbeat_timeout_ms );
            }
            return false;
        }

        bool apply_biocore_rate_weight_key( const std::string_view key,
                                            const std::string_view val,
                                            GuardLimits& lim ) noexcept
        {
            if ( key == "ion_drift_max" )
            {
                return parse_double_exact( val, lim.ion_drift_max );
            }
            if ( key == "silence_bio_sec_max" )
            {
                return parse_float_exact( val, lim.silence_bio_sec_max );
            }
            if ( key == "high_hz_bio_sec_max" )
            {
                return parse_float_exact( val, lim.high_hz_bio_sec_max );
            }
            if ( key == "rate_hz_max" )
            {
                return parse_float_exact( val, lim.rate_hz_max );
            }
            if ( key == "w_min_floor" )
            {
                return parse_float_exact( val, lim.w_min_floor );
            }
            if ( key == "w_max_ceil" )
            {
                return parse_float_exact( val, lim.w_max_ceil );
            }
            return false;
        }

        bool apply_biocore_extra_key( const std::string_view key, const std::string_view val, GuardLimits& lim ) noexcept
        {
            if ( key == "w_sat_frac_max" )
            {
                return parse_float_exact( val, lim.w_sat_frac_max );
            }
            if ( key == "dw_max_abs_max" )
            {
                return parse_float_exact( val, lim.dw_max_abs_max );
            }
            if ( key == "w_hot_max_bytes" )
            {
                return parse_u32_exact( val, lim.w_hot_max_bytes );
            }
            if ( key == "da_delta_abs_max" )
            {
                return parse_float_exact( val, lim.da_delta_abs_max );
            }
            if ( key == "rt_p99_jitter_max_ms" )
            {
                return parse_float_exact( val, lim.rt_p99_jitter_max_ms );
            }
            return false;
        }

        bool apply_system_key( const std::string_view key, const std::string_view val, GuardLimits& lim ) noexcept
        {
            if ( key == "temp_max_c" )
            {
                return parse_float_exact( val, lim.temp_max_c );
            }
            if ( key == "mem_available_min_kib" )
            {
                return parse_u32_exact( val, lim.mem_available_min_kib );
            }
            if ( key == "cma_free_min_kib" )
            {
                return parse_u32_exact( val, lim.cma_free_min_kib );
            }
            if ( key == "cgroup_mem_max_kib" )
            {
                return parse_u32_exact( val, lim.cgroup_mem_max_kib );
            }
            if ( key == "cgroup_mem_max_300k_kib" )
            {
                return parse_u32_exact( val, lim.cgroup_mem_max_300k_kib );
            }
            return false;
        }

        bool apply_confirm_key( const std::string_view key, const std::string_view val, GuardLimits& lim ) noexcept
        {
            if ( key == "temp_confirm_samples" )
            {
                return parse_u32_exact( val, lim.temp_confirm_samples );
            }
            if ( key == "mem_confirm_samples" )
            {
                return parse_u32_exact( val, lim.mem_confirm_samples );
            }
            if ( key == "jitter_confirm_samples" )
            {
                return parse_u32_exact( val, lim.jitter_confirm_samples );
            }
            return false;
        }

        bool is_known_section( const std::string_view sec ) noexcept
        {
            return sec == "timers" || sec == "biocore" || sec == "system" || sec == "confirm";
        }

        int ini_entry_handler( void* const user,
                               const char* const section,
                               const char* const name,
                               const char* const value ) noexcept
        {
            IniParseState* const state = static_cast<IniParseState*>( user );
            if ( state == nullptr || state->has_error )
            {
                return 0;
            }
            const std::string_view sec = ( section != nullptr ) ? std::string_view( section ) : std::string_view();
            if ( name == nullptr && value == nullptr )
            {
                if ( !is_known_section( sec ) )
                {
                    state->has_error = true;
                    state->errc = Errc::Invalid;
                    state->err_msg = "guard_limits: unknown INI section";
                    return 0;
                }
                return 1;
            }
            if ( name == nullptr || value == nullptr )
            {
                state->has_error = true;
                state->errc = Errc::Invalid;
                state->err_msg = "guard_limits: malformed INI entry";
                return 0;
            }
            const std::string_view key( name );
            const std::string_view val( value );
            if ( !mark_key_first_use( key, state->seen_keys ) )
            {
                state->has_error = true;
                state->errc = Errc::Invalid;
                state->err_msg = "guard_limits: duplicate or unknown key";
                return 0;
            }
            bool ok = false;
            if ( sec == "timers" )
            {
                ok = apply_timers_key( key, val, state->limits );
            }
            if ( sec == "biocore" )
            {
                ok = apply_biocore_rate_weight_key( key, val, state->limits ) ||
                     apply_biocore_extra_key( key, val, state->limits );
            }
            if ( sec == "system" )
            {
                ok = apply_system_key( key, val, state->limits );
            }
            if ( sec == "confirm" )
            {
                ok = apply_confirm_key( key, val, state->limits );
            }
            if ( !ok )
            {
                state->has_error = true;
                state->errc = Errc::Invalid;
                state->err_msg = "guard_limits: invalid or unknown key/value";
                return 0;
            }
            return 1;
        }

        bool valid_timers_and_confirm( const GuardLimits& lim ) noexcept
        {
            if ( lim.arming_timeout_ms == 0ULL || lim.arming_timeout_ms > kCodeArmingTimeoutMs )
            {
                return false;
            }
            if ( lim.telemetry_stale_ms == 0ULL || lim.telemetry_stale_ms > kCodeTelemetryStaleMs )
            {
                return false;
            }
            if ( lim.host_heartbeat_timeout_ms == 0ULL ||
                 lim.host_heartbeat_timeout_ms > kCodeHostHeartbeatTimeoutMs )
            {
                return false;
            }
            if ( lim.temp_confirm_samples == 0u || lim.temp_confirm_samples > kCodeMaxConfirmSamples )
            {
                return false;
            }
            if ( lim.mem_confirm_samples == 0u || lim.mem_confirm_samples > kCodeMaxConfirmSamples )
            {
                return false;
            }
            if ( lim.jitter_confirm_samples == 0u || lim.jitter_confirm_samples > kCodeMaxConfirmSamples )
            {
                return false;
            }
            return true;
        }

        bool valid_biocore_limits( const GuardLimits& lim ) noexcept
        {
            if ( !std::isfinite( lim.ion_drift_max ) || lim.ion_drift_max <= 0.0 ||
                 lim.ion_drift_max > kCodeIonDriftMax )
            {
                return false;
            }
            if ( !std::isfinite( lim.silence_bio_sec_max ) || lim.silence_bio_sec_max <= 0.0f ||
                 lim.silence_bio_sec_max > kCodeSilenceBioSecMax )
            {
                return false;
            }
            if ( !std::isfinite( lim.high_hz_bio_sec_max ) || lim.high_hz_bio_sec_max <= 0.0f ||
                 lim.high_hz_bio_sec_max > kCodeHighHzBioSecMax )
            {
                return false;
            }
            if ( !std::isfinite( lim.rate_hz_max ) || lim.rate_hz_max <= 0.0f || lim.rate_hz_max > kCodeRateHzMax )
            {
                return false;
            }
            if ( !std::isfinite( lim.w_min_floor ) || lim.w_min_floor < kCodeWMinFloor )
            {
                return false;
            }
            if ( !std::isfinite( lim.w_max_ceil ) || lim.w_max_ceil > kCodeWMaxCeil ||
                 lim.w_min_floor >= lim.w_max_ceil )
            {
                return false;
            }
            return true;
        }

        bool valid_biocore_extra_and_system( const GuardLimits& lim ) noexcept
        {
            if ( !std::isfinite( lim.w_sat_frac_max ) || lim.w_sat_frac_max <= 0.0f ||
                 lim.w_sat_frac_max > kCodeWSatFracMax )
            {
                return false;
            }
            if ( !std::isfinite( lim.dw_max_abs_max ) || lim.dw_max_abs_max <= 0.0f ||
                 lim.dw_max_abs_max > kCodeDwMaxAbsMax )
            {
                return false;
            }
            if ( lim.w_hot_max_bytes == 0u || lim.w_hot_max_bytes > kCodeWHotMaxBytes )
            {
                return false;
            }
            if ( !std::isfinite( lim.da_delta_abs_max ) || lim.da_delta_abs_max <= 0.0f ||
                 lim.da_delta_abs_max > kCodeDaDeltaAbsMax )
            {
                return false;
            }
            if ( !std::isfinite( lim.rt_p99_jitter_max_ms ) || lim.rt_p99_jitter_max_ms <= 0.0f ||
                 lim.rt_p99_jitter_max_ms > kCodeRtP99JitterMaxMs )
            {
                return false;
            }
            if ( !std::isfinite( lim.temp_max_c ) || lim.temp_max_c <= 0.0f || lim.temp_max_c > kCodeTempMaxC )
            {
                return false;
            }
            if ( lim.mem_available_min_kib < kCodeMemAvailableMinKiB || lim.cma_free_min_kib < kCodeCmaFreeMinKiB )
            {
                return false;
            }
            if ( lim.cgroup_mem_max_kib == 0u || lim.cgroup_mem_max_kib > kCodeCgroupMemMaxKiB ||
                 lim.cgroup_mem_max_300k_kib == 0u || lim.cgroup_mem_max_300k_kib > kCodeCgroupMemMax300kKiB )
            {
                return false;
            }
            return true;
        }

        uint32_t crc_u64( const uint32_t crc, const uint64_t v ) noexcept
        {
            return core::crc32c_update( crc, &v, sizeof( v ) );
        }

        uint32_t crc_u32( const uint32_t crc, const uint32_t v ) noexcept
        {
            return core::crc32c_update( crc, &v, sizeof( v ) );
        }

        uint32_t crc_f64( const uint32_t crc, const double v ) noexcept
        {
            const double norm = ( v == 0.0 ) ? 0.0 : v;
            const uint64_t bits = core::bit_cast<uint64_t>( norm );
            return core::crc32c_update( crc, &bits, sizeof( bits ) );
        }

        uint32_t crc_f32( const uint32_t crc, const float v ) noexcept
        {
            const float norm = ( v == 0.0f ) ? 0.0f : v;
            const uint32_t bits = core::bit_cast<uint32_t>( norm );
            return core::crc32c_update( crc, &bits, sizeof( bits ) );
        }
    }  // namespace

    Status validate_guard_limits( const GuardLimits& limits ) noexcept
    {
        if ( !valid_timers_and_confirm( limits ) )
        {
            return make_status( Errc::Invalid, "guard_limits: timer or confirm value violates B3 bound" );
        }
        if ( !valid_biocore_limits( limits ) )
        {
            return make_status( Errc::Invalid, "guard_limits: biocore limit violates B3 bound" );
        }
        if ( !valid_biocore_extra_and_system( limits ) )
        {
            return make_status( Errc::Invalid, "guard_limits: extra/system limit violates B3 bound" );
        }
        return Status {};
    }

    uint32_t compute_guard_limits_crc32c( const GuardLimits& limits ) noexcept
    {
        uint32_t crc = 0u;
        crc = crc_u64( crc, limits.arming_timeout_ms );
        crc = crc_u64( crc, limits.telemetry_stale_ms );
        crc = crc_u64( crc, limits.host_heartbeat_timeout_ms );
        crc = crc_f64( crc, limits.ion_drift_max );
        crc = crc_f32( crc, limits.silence_bio_sec_max );
        crc = crc_f32( crc, limits.high_hz_bio_sec_max );
        crc = crc_f32( crc, limits.rate_hz_max );
        crc = crc_f32( crc, limits.w_min_floor );
        crc = crc_f32( crc, limits.w_max_ceil );
        crc = crc_f32( crc, limits.w_sat_frac_max );
        crc = crc_f32( crc, limits.dw_max_abs_max );
        crc = crc_u32( crc, limits.w_hot_max_bytes );
        crc = crc_f32( crc, limits.da_delta_abs_max );
        crc = crc_f32( crc, limits.rt_p99_jitter_max_ms );
        crc = crc_f32( crc, limits.temp_max_c );
        crc = crc_u32( crc, limits.mem_available_min_kib );
        crc = crc_u32( crc, limits.cma_free_min_kib );
        crc = crc_u32( crc, limits.cgroup_mem_max_kib );
        crc = crc_u32( crc, limits.cgroup_mem_max_300k_kib );
        crc = crc_u32( crc, limits.temp_confirm_samples );
        crc = crc_u32( crc, limits.mem_confirm_samples );
        crc = crc_u32( crc, limits.jitter_confirm_samples );
        return crc;
    }

    Status parse_guard_limits_ini_text( const std::string_view ini_text, GuardLimits& out_limits ) noexcept
    {
        if ( ini_text.size() > kGuardLimitsIniMaxBytes )
        {
            return make_status( Errc::Invalid, "guard_limits: INI text exceeds 64 KiB cap" );
        }
        if ( ini_text.find( '\0' ) != std::string_view::npos )
        {
            return make_status( Errc::Invalid, "guard_limits: NUL byte in INI text" );
        }

        IniParseState state {};
        const int rc = ::ini_parse_string_length( ini_text.data(), ini_text.size(), &ini_entry_handler, &state );
        if ( state.has_error )
        {
            return make_status( state.errc, state.err_msg );
        }
        if ( rc != 0 )
        {
            return make_status( Errc::Invalid, "guard_limits: INI syntax error" );
        }
        const Status st = validate_guard_limits( state.limits );
        if ( !st.ok() )
        {
            return st;
        }
        out_limits = state.limits;
        return Status {};
    }

    Status load_guard_limits_ini_file( const char* const path, GuardLimits& out_limits ) noexcept
    {
        if ( path == nullptr || path[0] == '\0' )
        {
            return make_status( Errc::Invalid, "guard_limits: empty file path" );
        }
        const platform::UniqueFd fd( ::open( path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK ) );
        if ( !fd.valid() )
        {
            // Only a missing file is Absent: a caller may fall back to defaults on Absent, never on EACCES/ELOOP.
            const Errc code = ( errno == ENOENT ) ? Errc::Absent : Errc::Failed;
            return make_status( code, "guard_limits: failed to open INI file" );
        }
        struct stat st {};
        if ( ::fstat( fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) )
        {
            return make_status( Errc::Invalid, "guard_limits: INI path is not a regular file" );
        }
        if ( st.st_size < 0 || static_cast<size_t>( st.st_size ) > kGuardLimitsIniMaxBytes )
        {
            return make_status( Errc::Invalid, "guard_limits: INI file exceeds 64 KiB cap" );
        }

        std::array<char, kGuardLimitsIniMaxBytes + 1u> buf {};
        size_t total = 0u;
        uint32_t retries = 0u;
        while ( total < buf.size() )
        {
            const ssize_t n = ::read( fd.get(), buf.data() + total, buf.size() - total );
            if ( n < 0 )
            {
                if ( errno == EINTR && retries < 16u )
                {
                    ++retries;
                    continue;
                }
                return make_status( Errc::Failed, "guard_limits: read failed" );
            }
            if ( n == 0 )
            {
                break;
            }
            total += static_cast<size_t>( n );
        }
        if ( total > kGuardLimitsIniMaxBytes )
        {
            return make_status( Errc::Invalid, "guard_limits: INI file grew beyond 64 KiB cap" );
        }
        return parse_guard_limits_ini_text( std::string_view( buf.data(), total ), out_limits );
    }
}  // namespace light_ai::guard
