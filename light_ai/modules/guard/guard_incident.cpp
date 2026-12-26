// SPDX-License-Identifier: MIT
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

#include "fixed_buf.hpp"
#include "guard_incident.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::guard
{
    namespace
    {
        constexpr std::size_t kChunkBufBytes = 8192u;
        constexpr std::size_t kFlushReserveBytes = 2048u;
        constexpr uint32_t kMaxWriteRetries = 64u;
        constexpr std::size_t kIncidentPathMaxBytes = 512u;

        using JsonChunk = telemetry::FixedBuf<kChunkBufBytes>;

        bool write_all_fd( const int fd, const char* const data, const std::size_t len ) noexcept
        {
            std::size_t written = 0u;
            uint32_t retries = 0u;
            while ( written < len && retries < kMaxWriteRetries )
            {
                const ssize_t n = ::write( fd, data + written, len - written );
                if ( n > 0 )
                {
                    written += static_cast<std::size_t>( n );
                    continue;
                }
                if ( n < 0 && errno == EINTR )
                {
                    ++retries;
                    continue;
                }
                return false;
            }
            return written == len;
        }

        bool flush_chunk( const int fd, JsonChunk& buf ) noexcept
        {
            if ( buf.overflow )
            {
                return false;
            }
            if ( buf.empty() )
            {
                return true;
            }
            const bool ok = write_all_fd( fd, buf.data.data(), buf.size() );
            buf.clear();
            return ok;
        }

        bool flush_if_needed( const int fd, JsonChunk& buf ) noexcept
        {
            if ( buf.remaining() >= kFlushReserveBytes )
            {
                return !buf.overflow;
            }
            return flush_chunk( fd, buf );
        }

        bool append_digits_u64( JsonChunk& buf, uint64_t frac, const std::size_t width ) noexcept
        {
            std::array<char, 8u> digits {};
            for ( std::size_t i = width; i > 0u; --i )
            {
                digits[i - 1u] = static_cast<char>( '0' + static_cast<char>( frac % 10ULL ) );
                frac /= 10ULL;
            }
            return buf.append( std::string_view( digits.data(), width ) );
        }

        bool append_double_sci6( JsonChunk& buf, const double abs_v ) noexcept
        {
            int exp10 = static_cast<int>( std::floor( std::log10( abs_v ) ) );
            double mant = abs_v / std::pow( 10.0, static_cast<double>( exp10 ) );
            if ( mant >= 10.0 )
            {
                mant /= 10.0;
                ++exp10;
            }
            if ( mant < 1.0 )
            {
                mant *= 10.0;
                --exp10;
            }
            uint64_t scaled = static_cast<uint64_t>( std::llrint( mant * 1000000.0 ) );
            if ( scaled >= 10000000ULL )
            {
                scaled /= 10ULL;
                ++exp10;
            }
            if ( !buf.append_char( static_cast<char>( '0' + static_cast<char>( scaled / 1000000ULL ) ) ) ||
                 !buf.append_char( '.' ) || !append_digits_u64( buf, scaled % 1000000ULL, 6u ) ||
                 !buf.append_char( 'e' ) || !buf.append_char( ( exp10 < 0 ) ? '-' : '+' ) )
            {
                return false;
            }
            const uint32_t abs_exp = static_cast<uint32_t>( ( exp10 < 0 ) ? -exp10 : exp10 );
            if ( abs_exp < 10u && !buf.append_char( '0' ) )
            {
                return false;
            }
            return buf.append_uint( abs_exp );
        }

        bool append_double_json( JsonChunk& buf, const double val ) noexcept
        {
            if ( !std::isfinite( val ) )
            {
                return buf.append( "null" );
            }
            if ( val == 0.0 )
            {
                return buf.append( "0" );
            }
            if ( val < 0.0 && !buf.append_char( '-' ) )
            {
                return false;
            }
            const double x = std::fabs( val );
            if ( x < 1.0e-3 || x >= 1.0e7 )
            {
                return append_double_sci6( buf, x );
            }
            const uint64_t scaled = static_cast<uint64_t>( std::llrint( x * 1000000.0 ) );
            return buf.append_uint( scaled / 1000000ULL ) && buf.append_char( '.' ) &&
                   append_digits_u64( buf, scaled % 1000000ULL, 6u );
        }

        bool append_hex8_str( JsonChunk& buf, const uint32_t val ) noexcept
        {
            constexpr std::string_view hex_digits = "0123456789abcdef";
            std::array<char, 10u> out {};
            out[0] = '"';
            out[9] = '"';
            for ( std::size_t i = 0u; i < 8u; ++i )
            {
                const unsigned shift = static_cast<unsigned>( ( 7u - i ) * 4u );
                out[1u + i] = hex_digits[static_cast<std::size_t>( ( val >> shift ) & 0xFu )];
            }
            return buf.append( std::string_view( out.data(), out.size() ) );
        }

        bool append_safe_ascii_str( JsonChunk& buf, const std::string_view text ) noexcept
        {
            if ( !buf.append_char( '"' ) )
            {
                return false;
            }
            for ( const char ch : text )
            {
                const unsigned char uch = static_cast<unsigned char>( ch );
                const bool safe = ( uch >= 0x20u && uch <= 0x7Eu && ch != '"' && ch != '\\' );
                if ( !buf.append_char( safe ? ch : '_' ) )
                {
                    return false;
                }
            }
            return buf.append_char( '"' );
        }

        bool append_snapshot_fields_a( JsonChunk& buf, const GuardIncidentSnapshot& s ) noexcept
        {
            return buf.append( "{\"captured_mono_ns\":" ) && buf.append_uint( s.captured_mono_ns ) &&
                   buf.append( ",\"seq\":" ) && buf.append_uint( s.seq ) &&
                   buf.append( ",\"ts_mono_ns\":" ) && buf.append_uint( s.ts_mono_ns ) &&
                   buf.append( ",\"ext_flags\":" ) && buf.append_uint( s.ext_flags ) &&
                   buf.append( ",\"inv_flags\":" ) && buf.append_uint( s.inv_flags ) &&
                   buf.append( ",\"nonfinite_mask\":" ) && buf.append_uint( s.nonfinite_mask ) &&
                   buf.append( ",\"train_session_id\":" ) && buf.append_uint( s.train_session_id ) &&
                   buf.append( ",\"train_lesson_seq\":" ) && buf.append_uint( s.train_lesson_seq ) &&
                   buf.append( ",\"train_state\":" ) && buf.append_uint( s.train_state ) &&
                   buf.append( ",\"train_trial_idx\":" ) && buf.append_uint( s.train_trial_idx ) &&
                   buf.append( ",\"w_curr_fnv1a\":" ) && buf.append_hex16_str( s.w_curr_fnv1a ) &&
                   buf.append( ",\"slow_stdp_passes\":" ) && buf.append_uint( s.slow_stdp_passes ) &&
                   buf.append( ",\"rewards_applied\":" ) && buf.append_uint( s.rewards_applied ) &&
                   buf.append( ",\"rewards_rejected\":" ) && buf.append_uint( s.rewards_rejected );
        }

        bool append_snapshot_fields_b( JsonChunk& buf, const GuardIncidentSnapshot& s ) noexcept
        {
            return buf.append( ",\"w_min\":" ) && append_double_json( buf, static_cast<double>( s.w_min ) ) &&
                   buf.append( ",\"w_p50\":" ) && append_double_json( buf, static_cast<double>( s.w_p50 ) ) &&
                   buf.append( ",\"w_max\":" ) && append_double_json( buf, static_cast<double>( s.w_max ) ) &&
                   buf.append( ",\"w_sat_frac\":" ) && append_double_json( buf, static_cast<double>( s.w_sat_frac ) ) &&
                   buf.append( ",\"dw_mean_rel\":" ) && append_double_json( buf, static_cast<double>( s.dw_mean_rel ) ) &&
                   buf.append( ",\"dw_max_abs\":" ) && append_double_json( buf, static_cast<double>( s.dw_max_abs ) ) &&
                   buf.append( ",\"w_hot_bytes\":" ) && buf.append_uint( s.w_hot_bytes ) &&
                   buf.append( ",\"ion_drift_max\":" ) && append_double_json( buf, static_cast<double>( s.ion_drift_max ) ) &&
                   buf.append( ",\"rate_hz_win\":" ) && append_double_json( buf, static_cast<double>( s.rate_hz_win ) ) &&
                   buf.append( ",\"silence_bio_sec\":" ) &&
                   append_double_json( buf, static_cast<double>( s.silence_bio_sec ) ) &&
                   buf.append( ",\"high_hz_bio_sec\":" ) &&
                   append_double_json( buf, static_cast<double>( s.high_hz_bio_sec ) ) &&
                   buf.append( ",\"last_da_applied\":" ) &&
                   append_double_json( buf, static_cast<double>( s.last_da_applied ) ) &&
                   buf.append( ",\"rt_p99_jitter_ms\":" ) &&
                   append_double_json( buf, static_cast<double>( s.rt_p99_jitter_ms ) ) &&
                   buf.append( ",\"safe_hold_reason\":" ) && buf.append_uint( s.safe_hold_reason ) &&
                   buf.append( ",\"max_temp_c\":" ) && append_double_json( buf, static_cast<double>( s.max_temp_c ) ) &&
                   buf.append( ",\"mem_available_kib\":" ) && buf.append_uint( s.mem_available_kib ) &&
                   buf.append( ",\"cma_free_kib\":" ) && buf.append_uint( s.cma_free_kib ) &&
                   buf.append( ",\"cgroup_mem_kib\":" ) && buf.append_uint( s.cgroup_mem_kib );
        }

        bool append_snapshot_health( JsonChunk& buf, const GuardIncidentSnapshot& s ) noexcept
        {
            return buf.append( ",\"thermal_ok\":" ) && buf.append( s.thermal_ok ? "true" : "false" ) &&
                   buf.append( ",\"meminfo_ok\":" ) && buf.append( s.meminfo_ok ? "true" : "false" ) &&
                   buf.append( ",\"cgroup_ok\":" ) && buf.append( s.cgroup_ok ? "true" : "false" ) &&
                   buf.append_char( '}' );
        }

        bool snapshot_in_window( const GuardIncidentSnapshot& s, const uint64_t stop_mono_ns ) noexcept
        {
            if ( stop_mono_ns == 0ULL )
            {
                return true;
            }
            if ( s.captured_mono_ns > stop_mono_ns )
            {
                return false;
            }
            return ( stop_mono_ns - s.captured_mono_ns ) <= kGuardIncidentWindowNs;
        }

        std::size_t count_window_snapshots( const GuardSnapshotRing& ring, const uint64_t stop_mono_ns ) noexcept
        {
            std::size_t total = 0u;
            for ( std::size_t i = 0u; i < ring.size(); ++i )
            {
                if ( snapshot_in_window( ring.at_chronological( i ), stop_mono_ns ) )
                {
                    ++total;
                }
            }
            return total;
        }

        bool write_incident_body( const int fd, const GuardIncidentMeta& meta, const GuardSnapshotRing& ring ) noexcept
        {
            JsonChunk buf {};
            const std::size_t snap_count = count_window_snapshots( ring, meta.stop_mono_ns );
            const bool hdr_ok =
                buf.append( R"({"format_version":1,"reason_code":)" ) &&
                buf.append_uint( static_cast<uint32_t>( meta.reason ) ) &&
                buf.append( ",\"reason_name\":" ) &&
                append_safe_ascii_str( buf, guard_stop_reason_name( meta.reason ) ) &&
                buf.append( ",\"observed_value\":" ) && append_double_json( buf, meta.observed_value ) &&
                buf.append( ",\"limit_value\":" ) && append_double_json( buf, meta.limit_value ) &&
                buf.append( ",\"stop_mono_ns\":" ) && buf.append_uint( meta.stop_mono_ns ) &&
                buf.append( ",\"limits_crc32c\":" ) && append_hex8_str( buf, meta.limits_crc32c ) &&
                buf.append( ",\"session_id\":" ) && buf.append_uint( meta.session_id ) &&
                buf.append( ",\"wire_session_id\":" ) && append_safe_ascii_str( buf, meta.wire_session_id ) &&
                buf.append( ",\"lesson_seq\":" ) && buf.append_uint( meta.lesson_seq ) &&
                buf.append( ",\"trial_idx\":" ) && buf.append_uint( meta.trial_idx ) &&
                buf.append( R"(,"snapshot_window_sec":10,"snapshot_count":)" ) && buf.append_uint( snap_count ) &&
                buf.append( ",\"snapshots\":[" );
            if ( !hdr_ok )
            {
                return false;
            }
            bool first = true;
            for ( std::size_t i = 0u; i < ring.size(); ++i )
            {
                const GuardIncidentSnapshot& snap = ring.at_chronological( i );
                if ( !snapshot_in_window( snap, meta.stop_mono_ns ) )
                {
                    continue;
                }
                if ( !flush_if_needed( fd, buf ) )
                {
                    return false;
                }
                if ( !first && !buf.append_char( ',' ) )
                {
                    return false;
                }
                first = false;
                if ( !append_snapshot_fields_a( buf, snap ) || !append_snapshot_fields_b( buf, snap ) ||
                     !append_snapshot_health( buf, snap ) )
                {
                    return false;
                }
            }
            if ( !buf.append( "]}\n" ) )
            {
                return false;
            }
            return flush_chunk( fd, buf );
        }

        bool format_incident_paths( std::string_view dir,
                                    const uint64_t stop_mono_ns,
                                    const uint32_t attempt,
                                    std::array<char, kIncidentPathMaxBytes>& out_final,
                                    std::array<char, kIncidentPathMaxBytes>& out_tmp ) noexcept
        {
            while ( dir.size() > 1u && dir.back() == '/' )
            {
                dir.remove_suffix( 1u );
            }
            if ( dir.empty() || dir.find( '\0' ) != std::string_view::npos )
            {
                return false;
            }
            telemetry::FixedBuf<kIncidentPathMaxBytes - 1u> fb {};
            const int64_t pid = static_cast<int64_t>( ::getpid() );
            const bool base_ok = fb.append( dir ) && fb.append( "/incident_" ) && fb.append_uint( stop_mono_ns ) &&
                                 fb.append_char( '_' ) && fb.append_int( pid ) && fb.append_char( '_' ) &&
                                 fb.append_uint( attempt ) && fb.append( ".json" );
            if ( !base_ok )
            {
                return false;
            }
            out_final.fill( '\0' );
            std::memcpy( out_final.data(), fb.data.data(), fb.size() );
            if ( !fb.append( ".tmp" ) )
            {
                return false;
            }
            out_tmp.fill( '\0' );
            std::memcpy( out_tmp.data(), fb.data.data(), fb.size() );
            return true;
        }

        Status validate_incident_dir( const std::string_view dir ) noexcept
        {
            if ( dir.empty() || dir.size() >= kIncidentPathMaxBytes || dir.find( '\0' ) != std::string_view::npos )
            {
                return make_status( Errc::Invalid, "guard_incident: invalid incident_dir path" );
            }
            std::array<char, kIncidentPathMaxBytes> dir_z {};
            std::memcpy( dir_z.data(), dir.data(), dir.size() );
            struct stat st {};
            if ( ::lstat( dir_z.data(), &st ) != 0 )
            {
                return errno_status( Errc::Absent, "guard_incident: incident_dir lstat failed", errno );
            }
            if ( S_ISLNK( st.st_mode ) || !S_ISDIR( st.st_mode ) )
            {
                return make_status( Errc::Invalid, "guard_incident: incident_dir is not a real directory" );
            }
            return {};
        }

        Status open_unique_tmp( const std::string_view dir,
                                const uint64_t stop_mono_ns,
                                std::array<char, kIncidentPathMaxBytes>& out_final,
                                std::array<char, kIncidentPathMaxBytes>& out_tmp,
                                platform::UniqueFd& out_fd ) noexcept
        {
            for ( uint32_t attempt = 0u; attempt < 16u; ++attempt )
            {
                if ( !format_incident_paths( dir, stop_mono_ns, attempt, out_final, out_tmp ) )
                {
                    return make_status( Errc::Invalid, "guard_incident: path exceeds buffer" );
                }
                const int raw_fd = ::open( out_tmp.data(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0640 );
                if ( raw_fd >= 0 )
                {
                    out_fd.reset( raw_fd );
                    return {};
                }
                const int err = errno;
                if ( err == EEXIST )
                {
                    continue;
                }
                return errno_status( Errc::Failed, "guard_incident: open tmp file failed", err );
            }
            return make_status( Errc::Busy, "guard_incident: unable to allocate unique tmp filename" );
        }
    }  // namespace

    GuardIncidentSnapshot make_incident_snapshot( const uint64_t captured_mono_ns,
                                                  const ipc::TelemetrySnapshotShm& snap,
                                                  const GuardSensorSample& sensors ) noexcept
    {
        GuardIncidentSnapshot out {};
        out.captured_mono_ns = captured_mono_ns;
        out.seq = snap.seq;
        out.ext_flags = snap.ext_flags;
        out.ts_mono_ns = snap.ts_mono_ns;
        out.inv_flags = snap.inv_flags;
        out.nonfinite_mask = snap.nonfinite_mask;
        out.train_session_id = snap.train_session_id;
        out.train_lesson_seq = snap.train_lesson_seq;
        out.w_curr_fnv1a = snap.w_curr_fnv1a;
        out.train_state = snap.train_state;
        out.train_trial_idx = snap.train_trial_idx;
        out.slow_stdp_passes = snap.slow_stdp_passes;
        out.rewards_applied = snap.rewards_applied;
        out.rewards_rejected = snap.rewards_rejected;
        out.w_hot_bytes = snap.w_hot_bytes;
        out.safe_hold_reason = snap.safe_hold_reason;
        out.mem_available_kib = sensors.meminfo_ok ? sensors.mem_available_kib : snap.mem_available_kib;
        out.cma_free_kib = sensors.meminfo_ok ? sensors.cma_free_kib : snap.cma_free_kib;
        out.cgroup_mem_kib = sensors.cgroup_ok ? sensors.cgroup_mem_kib : snap.cgroup_mem_kib;
        out.ion_drift_max = snap.ion_drift_max;
        out.w_min = snap.w_min;
        out.w_p50 = snap.w_p50;
        out.w_max = snap.w_max;
        out.w_sat_frac = snap.w_sat_frac;
        out.dw_mean_rel = snap.dw_mean_rel;
        out.dw_max_abs = snap.dw_max_abs;
        out.rate_hz_win = snap.rate_hz_win;
        out.silence_bio_sec = snap.silence_bio_sec;
        out.high_hz_bio_sec = snap.high_hz_bio_sec;
        out.last_da_applied = snap.last_da_applied;
        out.rt_p99_jitter_ms = snap.rt_p99_jitter_ms;
        // NaN is serialized as JSON null: an unreadable sensor must not look like 0 C.
        out.max_temp_c = sensors.thermal_ok ? sensors.max_temp_c : std::numeric_limits<float>::quiet_NaN();
        out.thermal_ok = sensors.thermal_ok;
        out.meminfo_ok = sensors.meminfo_ok;
        out.cgroup_ok = sensors.cgroup_ok;
        return out;
    }

    const char* guard_stop_reason_name( const ipc::GuardStopReason reason ) noexcept
    {
        switch ( reason )
        {
            case ipc::GuardStopReason::None: return "none";
            case ipc::GuardStopReason::NonFiniteOrInvariant: return "nonfinite_or_invariant";
            case ipc::GuardStopReason::IonDrift: return "ion_drift";
            case ipc::GuardStopReason::Silence: return "silence";
            case ipc::GuardStopReason::OverExcitation: return "over_excitation";
            case ipc::GuardStopReason::Weights: return "weights";
            case ipc::GuardStopReason::TelemetryStale: return "telemetry_stale";
            case ipc::GuardStopReason::ProcessExited: return "process_exited";
            case ipc::GuardStopReason::HostHeartbeatLost: return "host_heartbeat_lost";
            case ipc::GuardStopReason::GuardHeartbeatLost: return "guard_heartbeat_lost";
            case ipc::GuardStopReason::Temperature: return "temperature";
            case ipc::GuardStopReason::MemoryOrOom: return "memory_or_oom";
            case ipc::GuardStopReason::DiskWriteOrHash: return "disk_write_or_hash";
            case ipc::GuardStopReason::DoseMismatch: return "dose_mismatch";
            case ipc::GuardStopReason::SensorUnavailable: return "sensor_unavailable";
            case ipc::GuardStopReason::Jitter: return "jitter";
            case ipc::GuardStopReason::OperatorCommand: return "operator_command";
            case ipc::GuardStopReason::CorridorOther: return "corridor_other";
            default: return "unknown";
        }
    }

    Status GuardSnapshotRing::init( const std::size_t cap ) noexcept
    {
        if ( cap == 0u || cap > kGuardIncidentRingCapacity )
        {
            return make_status( Errc::Invalid, "guard_incident: invalid ring capacity" );
        }
        try
        {
            buf_.assign( cap, GuardIncidentSnapshot {} );
        }
        catch ( const std::exception& )
        {
            buf_.clear();
            head_ = 0u;
            count_ = 0u;
            return make_status( Errc::NoMemory, "guard_incident: ring preallocation failed" );
        }
        head_ = 0u;
        count_ = 0u;
        return {};
    }

    void GuardSnapshotRing::push( const GuardIncidentSnapshot& entry ) noexcept
    {
        const std::size_t cap = buf_.size();
        if ( cap == 0u )
        {
            return;
        }
        if ( count_ < cap )
        {
            buf_[( head_ + count_ ) % cap] = entry;
            ++count_;
            return;
        }
        buf_[head_] = entry;
        head_ = ( head_ + 1u ) % cap;
    }

    void GuardSnapshotRing::clear() noexcept
    {
        head_ = 0u;
        count_ = 0u;
    }

    const GuardIncidentSnapshot& GuardSnapshotRing::at_chronological( const std::size_t idx ) const noexcept
    {
        return buf_[( head_ + idx ) % buf_.size()];
    }

    Status write_guard_incident_json( const std::string_view incident_dir,
                                      const GuardIncidentMeta& meta,
                                      const GuardSnapshotRing& ring,
                                      std::string* const out_written_path ) noexcept
    {
        const Status dir_st = validate_incident_dir( incident_dir );
        if ( !dir_st.ok() )
        {
            return dir_st;
        }
        std::array<char, kIncidentPathMaxBytes> final_path {};
        std::array<char, kIncidentPathMaxBytes> tmp_path {};
        platform::UniqueFd fd {};
        const Status open_st = open_unique_tmp( incident_dir, meta.stop_mono_ns, final_path, tmp_path, fd );
        if ( !open_st.ok() )
        {
            return open_st;
        }
        if ( !write_incident_body( fd.get(), meta, ring ) )
        {
            fd.reset();
            static_cast<void>( ::unlink( tmp_path.data() ) );
            return make_status( Errc::Failed, "guard_incident: failed writing incident JSON" );
        }
        const int sync_rc = ::fsync( fd.get() );
        const int close_rc = fd.close_checked();
        if ( sync_rc != 0 || close_rc != 0 )
        {
            static_cast<void>( ::unlink( tmp_path.data() ) );
            return make_status( Errc::Failed, "guard_incident: fsync or close failed" );
        }
        if ( ::rename( tmp_path.data(), final_path.data() ) != 0 )
        {
            const int err = errno;
            static_cast<void>( ::unlink( tmp_path.data() ) );
            return errno_status( Errc::Failed, "guard_incident: rename failed", err );
        }
        if ( out_written_path != nullptr )
        {
            try
            {
                out_written_path->assign( final_path.data() );
            }
            catch ( const std::exception& )
            {
                return Status {};
            }
        }
        return {};
    }
}  // namespace light_ai::guard
