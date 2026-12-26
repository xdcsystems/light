// SPDX-License-Identifier: MIT
// tools/training_harness_io.hpp
// PR-TRAIN-00 Part 3: secure lesson file reader, --check-lesson formatter, T3 active-synapse
// connectivity extractor, base genome CRC-32C/SHA-256 verification, per-trial audit flushing,
// atomic no-replace candidate writer (temp -> fsync -> link + unlink -> fsync parent dir), and lesson harness runner.
#pragma once

#include <fcntl.h>
#include <poll.h>
#include <sys/signalfd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/bio_engine.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "core/perf_clock.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "platform/audit_file_sink.hpp"
#include "platform/unique_fd.hpp"
#include "training/lesson_format.hpp"
#include "training_harness_lib.hpp"
#include "training_session_card.hpp"
#include "training_trial.hpp"

namespace training
{
    inline constexpr uint32_t kMaxPosixIoRetries = 16u;

    namespace io_detail
    {
        inline Status make_errno( const Errc code, const char* const what, const int err ) noexcept
        {
            return Status( code, what, Status::Sys::Errno, err );
        }

        inline bool is_lower_hex_char( const char ch ) noexcept
        {
            return ( ( ch >= '0' ) && ( ch <= '9' ) ) || ( ( ch >= 'a' ) && ( ch <= 'f' ) );
        }

        inline int hex_nibble_value( const char ch ) noexcept
        {
            if ( ( ch >= '0' ) && ( ch <= '9' ) )
            {
                return static_cast<int>( ch - '0' );
            }
            if ( ( ch >= 'a' ) && ( ch <= 'f' ) )
            {
                return 10 + static_cast<int>( ch - 'a' );
            }
            if ( ( ch >= 'A' ) && ( ch <= 'F' ) )
            {
                return 10 + static_cast<int>( ch - 'A' );
            }
            return -1;
        }

        inline uint64_t pack_hex_u64_be( const std::string_view hex16 ) noexcept
        {
            uint64_t acc = 0uLL;
            for ( std::size_t i = 0u; i < 16u; ++i )
            {
                const int nib = hex_nibble_value( hex16[i] );
                acc = ( acc << 4u ) | static_cast<uint64_t>( ( nib >= 0 ) ? nib : 0 );
            }
            return acc;
        }

        inline Status write_all_fd( const int fd, const uint8_t* const data, const std::size_t len ) noexcept
        {
            std::size_t written = 0u;
            uint32_t retries = 0u;
            while ( written < len )
            {
                const ssize_t n = ::write( fd, data + written, len - written );
                if ( n > 0 )
                {
                    written += static_cast<std::size_t>( n );
                    retries = 0u;
                    continue;
                }
                if ( ( n < 0 ) && ( errno == EINTR ) && ( retries < kMaxPosixIoRetries ) )
                {
                    ++retries;
                    continue;
                }
                return io_detail::make_errno( Errc::Failed, "write failed", ( n < 0 ) ? errno : EIO );
            }
            return {};
        }

        inline Status fsync_fd_retry( const int fd ) noexcept
        {
            for ( uint32_t i = 0u; i < kMaxPosixIoRetries; ++i )
            {
                if ( ::fsync( fd ) == 0 )
                {
                    return {};
                }
                if ( errno != EINTR )
                {
                    return io_detail::make_errno( Errc::Failed, "fsync failed", errno );
                }
            }
            return io_detail::make_errno( Errc::Failed, "fsync interrupted", EINTR );
        }

        inline Status fsync_dir_path( const std::string& dir_path ) noexcept
        {
            const light_ai::platform::UniqueFd dfd( ::open( dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC ) );
            if ( !dfd.valid() )
            {
                return io_detail::make_errno( Errc::Failed, "open parent dir for fsync failed", errno );
            }
            return fsync_fd_retry( dfd.get() );
        }

        inline std::string join_dir_file( const std::string& dir, const std::string& name )
        {
            if ( dir.empty() )
            {
                return name;
            }
            if ( dir.back() == '/' )
            {
                return dir + name;
            }
            return dir + "/" + name;
        }

        inline bool validate_path_string( const std::string& path ) noexcept
        {
            return !path.empty() && ( path.size() < static_cast<std::size_t>( PATH_MAX ) ) &&
                   ( path.find( '\0' ) == std::string::npos );
        }
    }  // namespace io_detail

    // Linux signalfd guard for SIGTERM/SIGINT: zero global vars, zero threads, async-signal-safe.
    class SignalStopGuard
    {
    public:
        SignalStopGuard() noexcept = default;
        SignalStopGuard( const SignalStopGuard& ) = delete;
        SignalStopGuard& operator=( const SignalStopGuard& ) = delete;

        ~SignalStopGuard() noexcept
        {
            if ( sig_fd_.valid() )
            {
                struct signalfd_siginfo si {};
                for ( uint32_t i = 0u; i < 16u; ++i )
                {
                    if ( ::read( sig_fd_.get(), &si, sizeof( si ) ) != static_cast<ssize_t>( sizeof( si ) ) )
                    {
                        break;
                    }
                }
                sig_fd_.reset();
            }
            if ( masked_ )
            {
                ::sigprocmask( SIG_SETMASK, &old_mask_, nullptr );
                masked_ = false;
            }
        }

        Status arm() noexcept
        {
            if ( sig_fd_.valid() )
            {
                return {};
            }
            sigset_t set {};
            sigemptyset( &set );
            sigaddset( &set, SIGINT );
            sigaddset( &set, SIGTERM );
            if ( ::sigprocmask( SIG_BLOCK, &set, &old_mask_ ) != 0 )
            {
                return io_detail::make_errno( Errc::Failed, "sigprocmask failed", errno );
            }
            masked_ = true;
            sig_fd_.reset( ::signalfd( -1, &set, SFD_NONBLOCK | SFD_CLOEXEC ) );
            if ( !sig_fd_.valid() )
            {
                const int err = errno;
                ::sigprocmask( SIG_SETMASK, &old_mask_, nullptr );
                masked_ = false;
                return io_detail::make_errno( Errc::Failed, "signalfd failed", err );
            }
            return {};
        }

        bool stop_requested() const noexcept
        {
            if ( !sig_fd_.valid() )
            {
                return false;
            }
            struct pollfd pfd { sig_fd_.get(), POLLIN, 0 };
            const int rc = ::poll( &pfd, 1, 0 );
            return ( rc > 0 ) && ( ( pfd.revents & POLLIN ) != 0 );
        }

        int fd() const noexcept { return sig_fd_.get(); }

    private:
        light_ai::platform::UniqueFd sig_fd_;
        bool masked_ = false;
        sigset_t old_mask_ {};
    };

    inline bool check_signal_stop_hook( const void* const ctx ) noexcept
    {
        const auto* const guard = static_cast<const SignalStopGuard*>( ctx );
        return ( guard != nullptr ) && guard->stop_requested();
    }

    inline TrialStepHook make_signal_stop_hook( const SignalStopGuard& guard ) noexcept
    {
        return TrialStepHook { &check_signal_stop_hook, &guard };
    }

    inline bool is_valid_sha256_hex( const std::string_view sv ) noexcept
    {
        if ( sv.size() != kSha256HexLen )
        {
            return false;
        }
        return std::all_of( sv.begin(), sv.end(), io_detail::is_lower_hex_char );
    }

    inline bool parse_hex_u32_exact( const std::string_view sv, uint32_t& out ) noexcept
    {
        if ( sv.size() != kCrc32cHexLen )
        {
            return false;
        }
        uint32_t val = 0u;
        for ( const char ch : sv )
        {
            const int nib = io_detail::hex_nibble_value( ch );
            if ( nib < 0 )
            {
                return false;
            }
            val = ( val << 4u ) | static_cast<uint32_t>( nib );
        }
        out = val;
        return true;
    }

    inline bool parse_trial_mode( const std::string_view sv, TrialMode& out ) noexcept
    {
        if ( sv == "lesson" )
        {
            out = TrialMode::Lesson;
            return true;
        }
        if ( sv == "shuffled" )
        {
            out = TrialMode::Shuffled;
            return true;
        }
        if ( sv == "zero" )
        {
            out = TrialMode::Zero;
            return true;
        }
        if ( sv == "gate0" )
        {
            out = TrialMode::Gate0;
            return true;
        }
        if ( sv == "eval" )
        {
            out = TrialMode::Eval;
            return true;
        }
        return false;
    }

    inline const char* trial_mode_name( const TrialMode mode ) noexcept
    {
        switch ( mode )
        {
            case TrialMode::Lesson: return "lesson";
            case TrialMode::Shuffled: return "shuffled";
            case TrialMode::Zero: return "zero";
            case TrialMode::Gate0: return "gate0";
            case TrialMode::Eval: return "eval";
        }
        return "unknown";
    }

    inline Status read_regular_fd_bounded( const int fd, const std::size_t expected_size, std::string& out_text )
    {
        std::string buf;
        buf.reserve( expected_size );
        std::array<char, 4096> chunk {};
        uint32_t retries = 0u;
        bool saw_eof = false;
        for ( std::size_t iter = 0u; iter < 512u; ++iter )
        {
            const ssize_t n = ::read( fd, chunk.data(), chunk.size() );
            if ( n == 0 )
            {
                saw_eof = true;
                break;
            }
            if ( n < 0 )
            {
                if ( ( errno == EINTR ) && ( retries < kMaxPosixIoRetries ) )
                {
                    ++retries;
                    continue;
                }
                return io_detail::make_errno( Errc::Failed, "lesson file read failed", errno );
            }
            retries = 0u;
            const auto got = static_cast<std::size_t>( n );
            if ( ( buf.size() + got ) > kMaxLessonBytes )
            {
                return make_status( Errc::Invalid, "lesson file exceeds 256 KiB limit" );
            }
            buf.append( chunk.data(), got );
        }
        if ( !saw_eof )
        {
            return make_status( Errc::Failed, "lesson file read did not reach EOF" );
        }
        if ( buf.empty() )
        {
            return make_status( Errc::Invalid, "lesson file is empty" );
        }
        out_text = std::move( buf );
        return {};
    }

    // Reads a lesson file safely: O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, S_ISREG, <= 256 KiB.
    // Leaves `out_text` untouched on any error.
    inline Status read_lesson_file_secure( const std::string& path, std::string& out_text )
    {
        if ( !io_detail::validate_path_string( path ) )
        {
            return make_status( Errc::Invalid, "lesson path invalid" );
        }
        const light_ai::platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK ) );
        if ( !fd.valid() )
        {
            const int err = errno;
            const Errc code = ( ( err == ELOOP ) || ( err == EISDIR ) ) ? Errc::Invalid : Errc::Absent;
            return io_detail::make_errno( code, "lesson file open failed", err );
        }
        struct stat st {};
        if ( ::fstat( fd.get(), &st ) != 0 )
        {
            return io_detail::make_errno( Errc::Failed, "lesson file fstat failed", errno );
        }
        if ( !S_ISREG( st.st_mode ) )
        {
            return make_status( Errc::Invalid, "lesson file must be a regular file" );
        }
        if ( ( st.st_size <= 0 ) || ( static_cast<uint64_t>( st.st_size ) > kMaxLessonBytes ) )
        {
            return make_status( Errc::Invalid, "lesson file size out of bounds (must be 1..262144 bytes)" );
        }
        return read_regular_fd_bounded( fd.get(), static_cast<std::size_t>( st.st_size ), out_text );
    }

    // Exact single-line contract for lesson_gate.sh (Entry 027 & Entry 058):
    //   LESSON_OK seq=<n> phase=<n> base_generation=<n> base_sha256=<64 hex> base_crc32c=<8 hex> trials=<n>
    inline std::string format_check_lesson_ok( const Lesson& lesson )
    {
        std::string out = "LESSON_OK seq=";
        out += std::to_string( lesson.header.lesson_seq );
        out += " phase=";
        out += std::to_string( lesson.header.phase );
        out += " base_generation=";
        out += std::to_string( lesson.header.base_generation );
        out += " base_sha256=";
        out.append( lesson.header.base_sha256.data(), kSha256HexLen );
        out += " base_crc32c=";
        out.append( lesson.header.base_crc32c_hex.data(), kCrc32cHexLen );
        out += " trials=";
        out += std::to_string( lesson.trials.size() );
        return out;
    }

    inline Status check_lesson_file( const std::string& path, std::string& out_line )
    {
        std::string text;
        const Status rst = read_lesson_file_secure( path, text );
        if ( !rst.ok() )
        {
            return rst;
        }
        Lesson lesson {};
        const Status pst = parse_lesson_v1( text, lesson );
        if ( !pst.ok() )
        {
            return pst;
        }
        out_line = format_check_lesson_ok( lesson );
        return {};
    }

    // Extracts active synapses only from the loaded backend for T3 readout connectivity verification.
    inline void extract_active_synapse_edges( const biocore::CpuNeonFp64Backend& backend,
                                              std::vector<LessonEdge>& out_edges )
    {
        out_edges.clear();
        const uint32_t total = backend.active_synapses();
        out_edges.reserve( total );
        for ( uint32_t s = 0u; s < total; ++s )
        {
            if ( !backend.synapse_active( s ) )
            {
                continue;
            }
            out_edges.push_back( LessonEdge { backend.synapse_pre_neuron( s ), backend.synapse_post_neuron( s ) } );
        }
    }

    inline Status extract_bion_generation_id( const std::vector<uint8_t>& input_bytes, uint64_t& out_gen ) noexcept
    {
        if ( input_bytes.size() < sizeof( bion::HeaderV15 ) )
        {
            return make_status( Errc::Invalid, "input genome too small for HeaderV15" );
        }
        bion::HeaderV15 hdr {};
        std::memcpy( &hdr, input_bytes.data(), sizeof( hdr ) );
        out_gen = hdr.generation_id;
        return {};
    }

    inline Status verify_base_genome_phase0( const std::vector<uint8_t>& input_bytes,
                                             const bool has_base_crc32c,
                                             const uint32_t expected_crc32c,
                                             const std::string_view expected_sha256 = {} )
    {
        if ( input_bytes.size() < bion::kHeaderBytes )
        {
            return make_status( Errc::Invalid, "base genome too small" );
        }
        if ( !has_base_crc32c )
        {
            return make_status( Errc::Invalid, "Phase 0 requires --base-crc32c" );
        }
        const uint32_t actual_crc = core::crc32c( input_bytes.data(), input_bytes.size() );
        if ( actual_crc != expected_crc32c )
        {
            return make_status( Errc::Invalid, "base genome CRC-32C mismatch" );
        }
        if ( !expected_sha256.empty() )
        {
            if ( !is_valid_sha256_hex( expected_sha256 ) )
            {
                return make_status( Errc::Invalid, "invalid --base-sha256 hex" );
            }
            const std::string actual_sha = core::sha256_bytes_hex( input_bytes.data(), input_bytes.size() );
            if ( actual_sha != expected_sha256 )
            {
                return make_status( Errc::Invalid, "base genome byte-level SHA-256 mismatch" );
            }
        }
        return {};
    }

    inline Status verify_base_genome_lesson( const std::vector<uint8_t>& input_bytes,
                                             const Lesson& lesson,
                                             const std::string_view cli_base_sha256,
                                             const bool has_cli_crc32c,
                                             const uint32_t cli_crc32c )
    {
        if ( input_bytes.size() < bion::kHeaderBytes )
        {
            return make_status( Errc::Invalid, "base genome too small" );
        }
        const uint32_t actual_crc = core::crc32c( input_bytes.data(), input_bytes.size() );
        if ( actual_crc != lesson.header.base_crc32c )
        {
            return make_status( Errc::Invalid, "base genome CRC-32C does not match lesson base_crc32c" );
        }
        if ( has_cli_crc32c && ( cli_crc32c != lesson.header.base_crc32c ) )
        {
            return make_status( Errc::Invalid, "--base-crc32c does not match lesson base_crc32c" );
        }
        if ( !is_valid_sha256_hex( cli_base_sha256 ) )
        {
            return make_status( Errc::Invalid, "valid 64-hex --base-sha256 is required for lesson sessions" );
        }
        const std::string_view lesson_sha( lesson.header.base_sha256.data(), kSha256HexLen );
        if ( cli_base_sha256 != lesson_sha )
        {
            return make_status( Errc::Invalid, "--base-sha256 does not match lesson base_sha256" );
        }
        const std::string actual_sha = core::sha256_bytes_hex( input_bytes.data(), input_bytes.size() );
        if ( actual_sha != lesson_sha )
        {
            return make_status( Errc::Invalid, "base genome byte-level SHA-256 does not match lesson base_sha256" );
        }
        return {};
    }

    inline Status flush_audit_sink_checked( core::AuditLog* const audit_log,
                                            light_ai::platform::AuditFileSink* const audit_sink )
    {
        if ( ( audit_log == nullptr ) || ( audit_sink == nullptr ) )
        {
            return {};
        }
        return audit_sink->flush_ring( *audit_log );
    }

    // Records LessonAccepted + lossless 256-bit base_sha256 across 3 chained audit records and flushes.
    inline Status record_session_start_audit( core::AuditLog* const audit_log,
                                              light_ai::platform::AuditFileSink* const audit_sink,
                                              const uint64_t lesson_seq,
                                              const uint32_t phase,
                                              const uint32_t mode_id,
                                              const uint32_t base_crc32c,
                                              const std::string_view base_sha256 )
    {
        if ( audit_log == nullptr )
        {
            return {};
        }
        const uint64_t ts_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
        const uint64_t phase_mode = ( static_cast<uint64_t>( phase ) << 32u ) | static_cast<uint64_t>( mode_id );
        if ( !audit_log->record( core::AuditEventKind::LessonAccepted, ts_ns, lesson_seq, phase_mode, 0LL, base_crc32c, 0u ) )
        {
            return make_status( Errc::Failed, "audit ring full on session start" );
        }
        if ( is_valid_sha256_hex( base_sha256 ) )
        {
            const uint64_t w0 = io_detail::pack_hex_u64_be( base_sha256.substr( 0u, 16u ) );
            const uint64_t w1 = io_detail::pack_hex_u64_be( base_sha256.substr( 16u, 16u ) );
            const uint64_t w2 = io_detail::pack_hex_u64_be( base_sha256.substr( 32u, 16u ) );
            const uint64_t w3 = io_detail::pack_hex_u64_be( base_sha256.substr( 48u, 16u ) );
            const bool ok1 = audit_log->record( core::AuditEventKind::LessonAccepted, ts_ns, w0, w1, 0LL, base_crc32c, 1u );
            const bool ok2 = audit_log->record( core::AuditEventKind::LessonAccepted, ts_ns, w2, w3, 0LL, base_crc32c, 2u );
            if ( !ok1 || !ok2 )
            {
                return make_status( Errc::Failed, "audit ring full recording base_sha256" );
            }
        }
        return flush_audit_sink_checked( audit_log, audit_sink );
    }

    inline Status record_abort_audit( core::AuditLog* const audit_log,
                                      light_ai::platform::AuditFileSink* const audit_sink,
                                      const uint64_t lesson_seq,
                                      const int exit_code,
                                      const uint32_t trials_done )
    {
        if ( audit_log == nullptr )
        {
            return {};
        }
        const uint64_t ts_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
        if ( !audit_log->record( core::AuditEventKind::TrainingAbort, ts_ns, lesson_seq,
                                 static_cast<uint64_t>( trials_done ), static_cast<int64_t>( exit_code ), 0u ) )
        {
            return make_status( Errc::Failed, "audit ring full on training abort" );
        }
        return flush_audit_sink_checked( audit_log, audit_sink );
    }

    inline Status record_checkpoint_saved_audit( core::AuditLog* const audit_log,
                                                 light_ai::platform::AuditFileSink* const audit_sink,
                                                 const uint64_t now_ns,
                                                 const uint64_t next_gen,
                                                 const uint64_t lesson_seq,
                                                 const uint32_t out_crc )
    {
        if ( audit_log != nullptr )
        {
            if ( !audit_log->record( core::AuditEventKind::CheckpointSaved, now_ns, next_gen, lesson_seq, 0LL, out_crc ) )
            {
                return make_status( Errc::Failed, "audit ring full on candidate checkpoint" );
            }
        }
        return flush_audit_sink_checked( audit_log, audit_sink );
    }

    using RssReaderFn = bool ( * )( uint64_t& ) noexcept;
    using ThermalReaderFn = core::ThermalSample ( * )() noexcept;

    struct PerTrialAuditCtx
    {
        const TrainingConfig* cfg = nullptr;
        const biocore::CpuNeonFp64Backend* backend = nullptr;
        core::ThermalPolicy* thermal_policy = nullptr;
        core::AuditLog* audit_log = nullptr;
        light_ai::platform::AuditFileSink* audit_sink = nullptr;
        RssReaderFn rss_reader = nullptr;
        ThermalReaderFn thermal_reader = nullptr;
        uint64_t lesson_seq = 0uLL;
        uint64_t records_written = 0uLL;
        AbortReason abort_reason = AbortReason::None;
    };

    namespace io_detail
    {
        inline Status evaluate_lesson_trial_hard_abort( const TrialResult& tr, PerTrialAuditCtx& ctx ) noexcept
        {
            if ( ( ctx.cfg == nullptr ) || ( ctx.backend == nullptr ) || ( ctx.thermal_policy == nullptr ) )
            {
                return {};
            }
            uint64_t rss = 0uLL;
            const bool rss_ok = ( ctx.rss_reader != nullptr )
                                    ? ctx.rss_reader( rss )
                                    : call_effective_memory_reader( ctx.cfg->memory_reader, ctx.cfg->memory_reader_ctx, rss );
            if ( !rss_ok )
            {
                ctx.abort_reason = AbortReason::RssLimit;
                return make_status( Errc::BlowUpDetected, "lesson hard abort: failed to read RSS/cgroup memory" );
            }
            const ThermalReaderFn th_fn = ( ctx.thermal_reader != nullptr ) ? ctx.thermal_reader : &read_soc_thermal_sample;
            const core::ThermalAction tact = ctx.thermal_policy->update( th_fn() );
            const double sat_frac = compute_saturated_synapse_fraction( *ctx.backend );
            const bool non_ion_inv = tr.invariant_aborted && !tr.ion_drift_aborted;
            const HardAbortSample sample { non_ion_inv,
                                           !non_ion_inv,
                                           tr.max_ion_drift,
                                           0.0,
                                           0.0,
                                           sat_frac,
                                           tr.max_w_hot_bytes,
                                           tr.rt_p99_jitter_ms,
                                           tact.level,
                                           rss };
            const AbortReason reason = evaluate_hard_abort( sample, *ctx.cfg );
            if ( reason != AbortReason::None )
            {
                ctx.abort_reason = reason;
                return make_status( Errc::BlowUpDetected, abort_reason_name( reason ) );
            }
            return {};
        }
        inline AbortReason abort_reason_from_trial_outcome( const TrialSessionStatus outcome ) noexcept
        {
            switch ( outcome )
            {
                case TrialSessionStatus::IonDriftAbort:
                    return AbortReason::IonDrift;
                case TrialSessionStatus::NanOrInvariantAbort:
                    return AbortReason::NanOrInvariant;
                case TrialSessionStatus::GovernorZeroHzAbort:
                    return AbortReason::ZeroHzTimeout;
                case TrialSessionStatus::GovernorHighHzAbort:
                    return AbortReason::HighHzTimeout;
                case TrialSessionStatus::GuardSafeHoldAbort:
                    return AbortReason::GuardSafeHold;
                default:
                    return AbortReason::None;
            }
        }
    }  // namespace io_detail

    inline Status per_trial_audit_callback( const TrialResult& tr, void* const ctx_void )
    {
        auto* const ctx = static_cast<PerTrialAuditCtx*>( ctx_void );
        if ( ctx == nullptr )
        {
            return {};
        }
        if ( ctx->audit_log != nullptr )
        {
            const uint64_t ts_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
            const uint64_t entity = ( ctx->lesson_seq << 32u ) | static_cast<uint64_t>( tr.trial_index );
            const uint64_t pat_target =
                ( static_cast<uint64_t>( tr.pattern_id ) << 32u ) | static_cast<uint64_t>( tr.target_class );
            const auto da_q16 = static_cast<int64_t>( std::llround( static_cast<double>( tr.reward_da ) * kDaQ16Scale ) );
            // Audit payload_c bits [23:8] hold steps_executed saturated at 0xFFFF ("at least 65535"); ABI unchanged.
            const uint32_t steps_sat = std::min<uint32_t>( tr.steps_executed, 0xFFFFu );
            const uint32_t payload_c = static_cast<uint32_t>( tr.response_kind ) | ( steps_sat << 8u );
            const uint32_t flags = ( tr.signal_stopped ? 1u : 0u ) | ( tr.guard_aborted ? 2u : 0u ) |
                                   ( ( tr.rewards_rejected > 0u ) ? 4u : 0u );
            if ( !ctx->audit_log->record( core::AuditEventKind::TrainingReward, ts_ns, entity, pat_target, da_q16,
                                          payload_c, flags ) )
            {
                return make_status( Errc::Failed, "audit record dropped: ring full" );
            }
            ++ctx->records_written;
            if ( ctx->audit_sink != nullptr )
            {
                const Status fst = ctx->audit_sink->flush_ring( *ctx->audit_log );
                if ( !fst.ok() )
                {
                    return fst;
                }
            }
        }
        if ( tr.invariant_aborted || tr.governor_aborted || tr.signal_stopped || tr.guard_aborted )
        {
            return {};
        }
        return io_detail::evaluate_lesson_trial_hard_abort( tr, *ctx );
    }

    inline std::string build_phase0_candidate_filename( const uint64_t next_gen )
    {
        return "candidate_phase0_gen" + std::to_string( next_gen ) + ".bion";
    }

    inline std::string build_lesson_candidate_filename( const uint32_t phase,
                                                        const TrialMode mode,
                                                        const uint64_t lesson_seq,
                                                        const uint64_t next_gen )
    {
        std::string name = "candidate_phase";
        name += std::to_string( phase );
        name += "_";
        name += trial_mode_name( mode );
        name += "_seq";
        name += std::to_string( lesson_seq );
        name += "_gen";
        name += std::to_string( next_gen );
        name += ".bion";
        return name;
    }

    using DirFsyncFn = Status ( * )( const std::string& dir_path ) noexcept;
    using UnlinkFn = int ( * )( const char* path ) noexcept;

    // Atomic no-replace candidate write: temp file -> fsync -> link + unlink -> fsync parent directory.
    // Fails closed with Errc::Invalid (EEXIST) if the target candidate already exists.
    // Removes dst_path if parent-directory fsync fails; if cleanup unlink also fails, sets out_path = dst_path
    // and returns an error explicitly stating that the file remains on disk at out_path.
    inline Status write_candidate_atomic( const std::string& candidate_dir,
                                          const std::string& filename,
                                          const uint8_t* const data,
                                          const std::size_t len,
                                          std::string& out_path,
                                          const DirFsyncFn dir_fsync = nullptr,
                                          const UnlinkFn unlink_fn = nullptr )
    {
        const bool bad_name = filename.empty() || ( filename == "." ) || ( filename == ".." ) ||
                              ( filename.find( '/' ) != std::string::npos ) ||
                              ( filename.find( '\0' ) != std::string::npos );
        if ( !io_detail::validate_path_string( candidate_dir ) || bad_name || ( data == nullptr ) || ( len == 0u ) )
        {
            return make_status( Errc::Invalid, "candidate write: invalid arguments" );
        }
        const std::string dst_path = io_detail::join_dir_file( candidate_dir, filename );
        const std::string tmp_name = "." + filename + ".tmp." + std::to_string( static_cast<long>( ::getpid() ) );
        const std::string tmp_path = io_detail::join_dir_file( candidate_dir, tmp_name );

        light_ai::platform::UniqueFd fd(
            ::open( tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0640 ) );
        if ( !fd.valid() )
        {
            return io_detail::make_errno( Errc::Failed, "candidate temp open failed", errno );
        }
        const Status wst = io_detail::write_all_fd( fd.get(), data, len );
        if ( !wst.ok() )
        {
            ::unlink( tmp_path.c_str() );
            return wst;
        }
        const Status fst = io_detail::fsync_fd_retry( fd.get() );
        if ( !fst.ok() )
        {
            ::unlink( tmp_path.c_str() );
            return fst;
        }
        if ( fd.close_checked() != 0 )
        {
            const int err = errno;
            ::unlink( tmp_path.c_str() );
            return io_detail::make_errno( Errc::Failed, "candidate temp close failed", err );
        }
        const int link_rc = ::link( tmp_path.c_str(), dst_path.c_str() );
        const int link_err = ( link_rc != 0 ) ? errno : 0;
        ::unlink( tmp_path.c_str() );
        if ( link_rc != 0 )
        {
            const Errc code = ( link_err == EEXIST ) ? Errc::Invalid : Errc::Failed;
            return io_detail::make_errno( code, "candidate link failed", link_err );
        }
        const Status dst =
            ( dir_fsync != nullptr ) ? dir_fsync( candidate_dir ) : io_detail::fsync_dir_path( candidate_dir );
        if ( !dst.ok() )
        {
            const int rm_rc = ( unlink_fn != nullptr ) ? unlink_fn( dst_path.c_str() ) : ::unlink( dst_path.c_str() );
            if ( rm_rc != 0 && errno != ENOENT )
            {
                const int rm_err = errno;
                out_path = dst_path;
                return io_detail::make_errno(
                    Errc::Failed, "candidate dir fsync failed; cleanup unlink failed (file remains at out_path)",
                    rm_err );
            }
            return dst;
        }
        out_path = dst_path;
        return {};
    }

    // Formats operator-facing stderr warning lines for any leftover candidate/card files remaining on disk after error.
    inline std::string format_leftover_artifact_warnings( const std::string& candidate_path,
                                                          const std::string& card_path )
    {
        std::string out;
        if ( !candidate_path.empty() )
        {
            out += "training_harness: WARNING: leftover candidate file remains at: ";
            out += candidate_path;
            out += " (do not use as a candidate)\n";
        }
        if ( !card_path.empty() )
        {
            out += "training_harness: WARNING: leftover session card remains at: ";
            out += card_path;
            out += " (do not use as a candidate)\n";
        }
        return out;
    }

    struct LessonHarnessRequest
    {
        TrainingConfig cfg {};
        TrialMode mode = TrialMode::Eval;
        uint64_t base_generation_id = 0uLL;
        std::string base_sha256;
        std::string base_card_path;
        bool require_base_card = false;
        std::string lesson_sha256;
        std::string candidate_dir;
        bool has_cli_crc32c = false;
        uint32_t cli_crc32c = 0u;
        RssReaderFn rss_reader = nullptr;
        ThermalReaderFn thermal_reader = nullptr;
    };

    struct LessonHarnessResult
    {
        TrialSessionSummary trial_summary {};
        uint32_t sleep_cycles_completed = 0u;
        bool candidate_written = false;
        std::string candidate_path;
        std::string session_card_path;
        std::string result_sha256;
        AbortReason abort_reason = AbortReason::None;
        int exit_code = kTrialExitOk;
    };

    namespace io_detail
    {
        inline Status poll_lesson_post_loop_guard( const TrialStepHook* const step_hook,
                                                   bool& out_signal_stopped,
                                                   bool& out_guard_aborted,
                                                   const char* const stop_msg ) noexcept
        {
            if ( invoke_step_stop_hook( step_hook ) )
            {
                out_signal_stopped = true;
                return make_status( Errc::Lost, stop_msg );
            }
            uint32_t guard_reason = 0u;
            const TrialGuardAction gact = invoke_pre_step_guard_hook( step_hook, guard_reason );
            if ( gact == TrialGuardAction::SignalStop )
            {
                out_signal_stopped = true;
                return make_status( Errc::Lost, stop_msg );
            }
            if ( gact == TrialGuardAction::HoldAbort )
            {
                out_guard_aborted = true;
                return make_status( Errc::BlowUpDetected, abort_reason_name( AbortReason::GuardSafeHold ) );
            }
            return {};
        }

        inline Status run_lesson_post_sleep( const TrainingConfig& cfg,
                                             biocore::CpuNeonFp64Backend& backend,
                                             core::AuditLog* const audit_log,
                                             const TrialStepHook* const step_hook,
                                             uint32_t& out_sleep_cycles,
                                             bool& out_signal_stopped,
                                             bool& out_guard_aborted )
        {
            out_sleep_cycles = 0u;
            out_signal_stopped = false;
            out_guard_aborted = false;
            const Status pre_g =
                poll_lesson_post_loop_guard( step_hook, out_signal_stopped, out_guard_aborted, "signal stop before sleep" );
            if ( !pre_g.ok() )
            {
                return pre_g;
            }
            invoke_post_step_hook( step_hook );
            biocore::BioEngine engine;
            const Status est = engine.init( backend, backend.active_neurons(), backend.active_compartments(),
                                            backend.active_synapses() );
            if ( !est.ok() )
            {
                return est;
            }
            engine.set_audit_log( audit_log );
            for ( uint32_t sc = 0u; sc < cfg.run_sleep_cycles; ++sc )
            {
                const Status cyc_pre = poll_lesson_post_loop_guard(
                    step_hook, out_signal_stopped, out_guard_aborted, "signal stop during sleep" );
                if ( !cyc_pre.ok() )
                {
                    return cyc_pre;
                }
                invoke_post_step_hook( step_hook );
                const Status slst =
                    engine.run_sleep_consolidation( nullptr, nullptr, &sleep_progress_post_step_cb, step_hook );
                if ( !slst.ok() )
                {
                    return slst;
                }
                ++out_sleep_cycles;
                invoke_post_step_hook( step_hook );
                const Status cyc_post = poll_lesson_post_loop_guard(
                    step_hook, out_signal_stopped, out_guard_aborted, "signal stop after sleep cycle" );
                if ( !cyc_post.ok() )
                {
                    return cyc_post;
                }
            }
            if ( !backend.motor_slice_locked() )
            {
                return make_status( Errc::BlowUpDetected, "post-sleep motor slice lock check failed" );
            }
            if ( !verify_grn_matrix_bounds( backend ) )
            {
                return make_status( Errc::BlowUpDetected, "post-sleep GRN matrix bounds check failed" );
            }
            const double drift = backend.compute_live_ion_drift_max();
            if ( !std::isfinite( drift ) || ( drift > cfg.ion_drift_limit ) )
            {
                return make_status( Errc::BlowUpDetected, "post-sleep ion drift exceeded limit" );
            }
            invoke_post_step_hook( step_hook );
            return poll_lesson_post_loop_guard(
                step_hook, out_signal_stopped, out_guard_aborted, "signal stop after sleep" );
        }

        inline Status validate_lesson_header_and_windows( const TrainingConfig& cfg, const Lesson& lesson )
        {
            const Status cst = validate_training_config( cfg );
            if ( !cst.ok() )
            {
                return cst;
            }
            if ( ( cfg.phase != 1u ) && ( cfg.phase != 2u ) )
            {
                return make_status( Errc::Invalid, "lesson harness requires phase 1 or 2" );
            }
            if ( lesson.header.phase != cfg.phase )
            {
                return make_status( Errc::Invalid, "lesson phase does not match INI phase" );
            }
            if ( lesson.header.lesson_seq >= ( 1uLL << 32u ) )
            {
                return make_status( Errc::Invalid, "lesson_seq exceeds 32-bit audit encoding limit" );
            }
            const double lesson_bio_sec = static_cast<double>( lesson.trials.size() ) *
                                          static_cast<double>( lesson.header.trial_ticks ) * cfg.dt_ms * 1.0e-3;
            return validate_abort_windows_vs_session( cfg, lesson_bio_sec );
        }

        inline Status validate_lesson_mode_and_backend( const LessonHarnessRequest& req,
                                                        const biocore::CpuNeonFp64Backend& backend,
                                                        const core::AuditLog* const audit_log,
                                                        const light_ai::platform::AuditFileSink* const audit_sink )
        {
            if ( ( req.cfg.phase == 2u ) && ( req.mode != TrialMode::Eval ) )
            {
                return make_status( Errc::Invalid, "Phase 2 allows only eval mode (T17)" );
            }
            if ( mode_allows_learning( req.mode ) && req.candidate_dir.empty() )
            {
                return make_status( Errc::Invalid, "learning modes require --candidate-dir" );
            }
            if ( mode_allows_learning( req.mode ) && ( ( audit_log == nullptr ) || ( audit_sink == nullptr ) ) )
            {
                return make_status( Errc::Invalid, "learning modes require both audit_log and audit_sink (T10)" );
            }
            if ( !is_deterministic_production_backend( backend ) )
            {
                return make_status( Errc::Invalid, "lesson training requires deterministic production state" );
            }
            return {};
        }

        inline Status validate_lesson_harness_preconditions( const LessonHarnessRequest& req,
                                                             const Lesson& lesson,
                                                             const std::vector<uint8_t>& input_bytes,
                                                             const biocore::CpuNeonFp64Backend& backend,
                                                             const core::AuditLog* const audit_log,
                                                             const light_ai::platform::AuditFileSink* const audit_sink )
        {
            const Status hst = validate_lesson_header_and_windows( req.cfg, lesson );
            if ( !hst.ok() )
            {
                return hst;
            }
            const Status mst = validate_lesson_mode_and_backend( req, backend, audit_log, audit_sink );
            if ( !mst.ok() )
            {
                return mst;
            }
            const Status bst =
                verify_base_genome_lesson( input_bytes, lesson, req.base_sha256, req.has_cli_crc32c, req.cli_crc32c );
            if ( !bst.ok() )
            {
                return bst;
            }
            if ( req.require_base_card || !req.base_card_path.empty() )
            {
                SessionCard base_card {};
                const Status card_st = verify_genome_bytes_against_card( req.base_card_path, input_bytes, base_card );
                if ( !card_st.ok() )
                {
                    return card_st;
                }
            }
            std::vector<LessonEdge> active_edges;
            extract_active_synapse_edges( backend, active_edges );
            return validate_lesson_readout_connectivity( lesson, active_edges );
        }

        inline Status check_post_sleep_session_weight_drift( const biocore::CpuNeonFp64Backend& backend,
                                                             const std::vector<double>& session_start_w_curr,
                                                             const uint64_t lesson_seq,
                                                             core::AuditLog* const audit_log,
                                                             light_ai::platform::AuditFileSink* const audit_sink,
                                                             LessonHarnessResult& out )
        {
            ++out.trial_summary.drift_checks_run;
            const double post_sleep_drift = compute_max_abs_weight_drift( backend, session_start_w_curr );
            if ( std::isfinite( post_sleep_drift ) )
            {
                out.trial_summary.max_abs_weight_drift =
                    std::max( out.trial_summary.max_abs_weight_drift, post_sleep_drift );
            }
            if ( !std::isfinite( post_sleep_drift ) || ( post_sleep_drift > kHardSessionWeightDriftCap ) )
            {
                out.trial_summary.outcome = TrialSessionStatus::WeightDriftExceeded;
                out.trial_summary.exit_code = kTrialExitWeightDriftExceeded;
                out.abort_reason = AbortReason::AcceptanceGate;
                out.exit_code = kTrialExitWeightDriftExceeded;
                (void) record_abort_audit( audit_log, audit_sink, lesson_seq, out.exit_code,
                                           out.trial_summary.trials_executed );
                return make_status( Errc::BlowUpDetected, "post-sleep session weight drift exceeded 0.05 limit (T15)" );
            }
            return {};
        }

        inline Status write_lesson_session_card_atomic( const LessonHarnessRequest& req,
                                                        const Lesson& lesson,
                                                        const uint64_t next_gen,
                                                        const std::string& result_sha256,
                                                        const uint32_t result_crc32c,
                                                        const std::string& card_filename,
                                                        std::string& out_card_path )
        {
            SessionCard card {};
            card.format = kSessionCardFormatVersion;
            card.kind = SessionCardKind::Session;
            card.phase = req.cfg.phase;
            card.mode = trial_mode_name( req.mode );
            card.seed = lesson.header.seed;
            card.base_generation = req.base_generation_id;
            card.result_generation = next_gen;
            card.base_sha256 = req.base_sha256;
            card.base_crc32c = lesson.header.base_crc32c;
            if ( !is_valid_sha256_hex( req.lesson_sha256 ) )
            {
                return make_status( Errc::Invalid, "lesson session card requires valid lesson_sha256" );
            }
            card.lesson_sha256 = req.lesson_sha256;
            card.result_sha256 = result_sha256;
            card.result_crc32c = result_crc32c;
            const std::string card_text = format_session_card( card );
            return write_candidate_atomic( req.candidate_dir, card_filename,
                                           reinterpret_cast<const uint8_t*>( card_text.data() ), card_text.size(),
                                           out_card_path );
        }

        inline Status verify_phase2_channels_if_applicable( const uint32_t phase,
                                                            const BgChannels34Snapshot& before,
                                                            const biocore::CpuNeonFp64Backend& backend ) noexcept
        {
            if ( phase != 2u )
            {
                return {};
            }
            return verify_bg_channels_3_4_unchanged( before, backend.bg_state() );
        }

        inline Status validate_phase2_curator_trials( const uint32_t phase, const Lesson& lesson ) noexcept
        {
            if ( phase != 2u )
            {
                return {};
            }
            for ( const LessonTrial& trial : lesson.trials )
            {
                CuratorFeedbackKind kind = CuratorFeedbackKind::Ignored;
                const Status st = resolve_phase2_curator_feedback( trial, kind );
                if ( !st.ok() )
                {
                    return st;
                }
            }
            return {};
        }

        inline Status finalize_lesson_control_session( const uint64_t lesson_seq,
                                                       const biocore::CpuNeonFp64Backend& backend,
                                                       core::AuditLog* const audit_log,
                                                       light_ai::platform::AuditFileSink* const audit_sink,
                                                       const TrialStepHook* const step_hook,
                                                       LessonHarnessResult& out )
        {
            invoke_post_step_hook( step_hook );
            if ( !backend.motor_slice_locked() )
            {
                out.abort_reason = AbortReason::AcceptanceGate;
                out.exit_code = kTrialExitError;
                static_cast<void>( record_abort_audit( audit_log, audit_sink, lesson_seq, out.exit_code,
                                           out.trial_summary.trials_executed ) );
                return make_status( Errc::BlowUpDetected, "post-session motor slice lock check failed" );
            }
            const Status fl_st = flush_audit_sink_checked( audit_log, audit_sink );
            if ( !fl_st.ok() )
            {
                out.trial_summary.outcome = TrialSessionStatus::AuditWriteFailed;
                out.trial_summary.exit_code = kTrialExitError;
                return fl_st;
            }
            invoke_post_step_hook( step_hook );
            bool ctrl_sig = false;
            bool ctrl_guard = false;
            const Status cg = poll_lesson_post_loop_guard(
                step_hook, ctrl_sig, ctrl_guard, "signal stop before control session completion" );
            if ( !cg.ok() )
            {
                out.exit_code = ctrl_guard ? kTrialExitGuardAbort : kTrialExitSignalStop;
                if ( ctrl_guard )
                {
                    out.abort_reason = AbortReason::GuardSafeHold;
                    out.trial_summary.outcome = TrialSessionStatus::GuardSafeHoldAbort;
                    out.trial_summary.exit_code = kTrialExitGuardAbort;
                }
                static_cast<void>( record_abort_audit( audit_log, audit_sink, lesson_seq, out.exit_code,
                                                       out.trial_summary.trials_executed ) );
                return cg;
            }
            out.exit_code = kTrialExitOk;
            return {};
        }

        inline bool cleanup_candidate_after_card_error( std::string& candidate_path,
                                                        const UnlinkFn unlink_fn = nullptr ) noexcept
        {
            if ( candidate_path.empty() )
            {
                return true;
            }
            errno = 0;
            const int rm_rc = ( unlink_fn != nullptr ) ? unlink_fn( candidate_path.c_str() )
                                                       : ::unlink( candidate_path.c_str() );
            if ( ( rm_rc == 0 ) || ( errno == ENOENT ) )
            {
                candidate_path.clear();
                return true;
            }
            return false;
        }

        inline Status check_lesson_export_guard( const TrialStepHook* const step_hook,
                                                 const uint64_t lesson_seq,
                                                 core::AuditLog* const audit_log,
                                                 light_ai::platform::AuditFileSink* const audit_sink,
                                                 LessonHarnessResult& out,
                                                 const char* const stop_msg )
        {
            bool sig_stopped = false;
            bool guard_aborted = false;
            const Status gst = poll_lesson_post_loop_guard( step_hook, sig_stopped, guard_aborted, stop_msg );
            if ( gst.ok() )
            {
                return {};
            }
            if ( guard_aborted )
            {
                out.abort_reason = AbortReason::GuardSafeHold;
                out.trial_summary.outcome = TrialSessionStatus::GuardSafeHoldAbort;
                out.trial_summary.exit_code = kTrialExitGuardAbort;
                out.exit_code = kTrialExitGuardAbort;
            }
            if ( !guard_aborted )
            {
                out.exit_code = kTrialExitSignalStop;
            }
            static_cast<void>( record_abort_audit( audit_log, audit_sink, lesson_seq, out.exit_code,
                                                   out.trial_summary.trials_executed ) );
            return gst;
        }

        inline Status record_lesson_abort_status( core::AuditLog* const audit_log,
                                                  light_ai::platform::AuditFileSink* const audit_sink,
                                                  const uint64_t lesson_seq,
                                                  const int exit_code,
                                                  LessonHarnessResult& out,
                                                  const Status err_status )
        {
            out.exit_code = exit_code;
            const Status audit_st =
                record_abort_audit( audit_log, audit_sink, lesson_seq, out.exit_code, out.trial_summary.trials_executed );
            return err_status.ok() ? audit_st : err_status;
        }

        inline Status run_lesson_post_sleep_and_drift_check( const LessonHarnessRequest& req,
                                                             const Lesson& lesson,
                                                             const std::vector<double>& session_start_w_curr,
                                                             biocore::CpuNeonFp64Backend& backend,
                                                             core::AuditLog* const audit_log,
                                                             light_ai::platform::AuditFileSink* const audit_sink,
                                                             const TrialStepHook* const step_hook,
                                                             LessonHarnessResult& out )
        {
            bool sig_stopped = false;
            bool guard_aborted = false;
            const Status sl_st = run_lesson_post_sleep( req.cfg, backend, audit_log, step_hook,
                                                        out.sleep_cycles_completed, sig_stopped, guard_aborted );
            if ( !sl_st.ok() )
            {
                if ( guard_aborted )
                {
                    out.abort_reason = AbortReason::GuardSafeHold;
                    out.trial_summary.outcome = TrialSessionStatus::GuardSafeHoldAbort;
                    out.trial_summary.exit_code = kTrialExitGuardAbort;
                }
                const int code =
                    guard_aborted ? kTrialExitGuardAbort : ( sig_stopped ? kTrialExitSignalStop : kTrialExitError );
                return record_lesson_abort_status( audit_log, audit_sink, lesson.header.lesson_seq, code, out, sl_st );
            }
            return check_post_sleep_session_weight_drift(
                backend, session_start_w_curr, lesson.header.lesson_seq, audit_log, audit_sink, out );
        }

        inline Status write_lesson_candidate_and_card( const LessonHarnessRequest& req,
                                                       const Lesson& lesson,
                                                       const uint64_t next_gen,
                                                       const std::vector<uint8_t>& out_bytes,
                                                       const uint32_t out_crc,
                                                       core::AuditLog* const audit_log,
                                                       light_ai::platform::AuditFileSink* const audit_sink,
                                                       const TrialStepHook* const step_hook,
                                                       LessonHarnessResult& out,
                                                       const UnlinkFn unlink_fn )
        {
            const std::string fname =
                build_lesson_candidate_filename( req.cfg.phase, req.mode, lesson.header.lesson_seq, next_gen );
            const Status wr_st =
                write_candidate_atomic( req.candidate_dir, fname, out_bytes.data(), out_bytes.size(), out.candidate_path );
            if ( !wr_st.ok() )
            {
                return record_lesson_abort_status(
                    audit_log, audit_sink, lesson.header.lesson_seq, kTrialExitError, out, wr_st );
            }
            out.result_sha256 = core::sha256_bytes_hex( out_bytes.data(), out_bytes.size() );
            const Status card_st = write_lesson_session_card_atomic(
                req, lesson, next_gen, out.result_sha256, out_crc, fname + ".card", out.session_card_path );
            if ( !card_st.ok() )
            {
                cleanup_candidate_after_card_error( out.candidate_path, unlink_fn );
                return record_lesson_abort_status(
                    audit_log, audit_sink, lesson.header.lesson_seq, kTrialExitError, out, card_st );
            }
            invoke_post_step_hook( step_hook );
            out.candidate_written = true;
            out.exit_code = kTrialExitOk;
            return {};
        }

        inline Status finalize_lesson_learning_session( const LessonHarnessRequest& req,
                                                        const Lesson& lesson,
                                                        const std::vector<double>& session_start_w_curr,
                                                        biocore::CpuNeonFp64Backend& backend,
                                                        core::AuditLog* const audit_log,
                                                        light_ai::platform::AuditFileSink* const audit_sink,
                                                        const TrialStepHook* const step_hook,
                                                        LessonHarnessResult& out,
                                                        const UnlinkFn unlink_fn = nullptr )
        {
            const Status prep_st = run_lesson_post_sleep_and_drift_check(
                req, lesson, session_start_w_curr, backend, audit_log, audit_sink, step_hook, out );
            if ( !prep_st.ok() )
            {
                return prep_st;
            }
            const Status g_pre = check_lesson_export_guard(
                step_hook, lesson.header.lesson_seq, audit_log, audit_sink, out, "signal stop before candidate export" );
            if ( !g_pre.ok() )
            {
                return g_pre;
            }
            if ( req.base_generation_id == std::numeric_limits<uint64_t>::max() )
            {
                return record_lesson_abort_status( audit_log, audit_sink, lesson.header.lesson_seq, kTrialExitError, out,
                                                   make_status( Errc::Invalid, "generation_id overflow" ) );
            }
            const uint64_t next_gen = req.base_generation_id + 1uLL;
            const uint64_t now_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
            std::vector<uint8_t> out_bytes;
            const Status exp_st = export_bion_v15_checked( backend, req.cfg.ion_drift_limit, next_gen, now_ns, out_bytes );
            if ( !exp_st.ok() )
            {
                return record_lesson_abort_status(
                    audit_log, audit_sink, lesson.header.lesson_seq, kTrialExitError, out, exp_st );
            }
            invoke_post_step_hook( step_hook );
            const Status g_ck = check_lesson_export_guard(
                step_hook, lesson.header.lesson_seq, audit_log, audit_sink, out, "signal stop before CheckpointSaved" );
            if ( !g_ck.ok() )
            {
                return g_ck;
            }
            const uint32_t out_crc = core::crc32c( out_bytes.data(), out_bytes.size() );
            const Status ck_st =
                record_checkpoint_saved_audit( audit_log, audit_sink, now_ns, next_gen, lesson.header.lesson_seq, out_crc );
            if ( !ck_st.ok() )
            {
                out.trial_summary.outcome = TrialSessionStatus::AuditWriteFailed;
                out.trial_summary.exit_code = kTrialExitError;
                out.exit_code = kTrialExitError;
                return ck_st;
            }
            invoke_post_step_hook( step_hook );
            const Status g_wr = check_lesson_export_guard(
                step_hook, lesson.header.lesson_seq, audit_log, audit_sink, out, "signal stop before write_candidate_atomic" );
            if ( !g_wr.ok() )
            {
                return g_wr;
            }
            return write_lesson_candidate_and_card(
                req, lesson, next_gen, out_bytes, out_crc, audit_log, audit_sink, step_hook, out, unlink_fn );
        }
        inline TrialSessionConfig make_lesson_trial_config( const LessonHarnessRequest& req ) noexcept
        {
            TrialSessionConfig tcfg {};
            tcfg.mode = req.mode;
            tcfg.dt_ms = req.cfg.dt_ms;
            tcfg.governor.enabled = true;
            tcfg.governor.max_hz = req.cfg.max_hz;
            tcfg.governor.zero_hz_abort_sec = req.cfg.zero_hz_abort_sec;
            tcfg.governor.high_hz_abort_sec = req.cfg.high_hz_abort_sec;
            tcfg.governor.window_bio_sec =
                ( static_cast<double>( req.cfg.window_steps ) * static_cast<double>( req.cfg.fused_k ) * req.cfg.dt_ms ) * 1.0e-3;
            tcfg.step_duration_ms_fn = req.cfg.step_duration_ms_fn;
            tcfg.step_duration_ms_ctx = req.cfg.step_duration_ms_ctx;
            return tcfg;
        }
    }  // namespace io_detail

    // Full Phase 1 / Phase 2 lesson session runner (T3, T5, T6, T9, T10, T13, T16, T17, T20).
    // Runs T13 weight checks BEFORE sleep; skips sleep and candidate write for zero/gate0/eval;
    // writes candidate atomically ONLY on success of lesson/shuffled.
    inline Status run_lesson_harness_session( const LessonHarnessRequest& req,
                                              const Lesson& lesson,
                                              const std::vector<uint8_t>& input_bytes,
                                              biocore::CpuNeonFp64Backend& backend,
                                              core::AuditLog* const audit_log,
                                              light_ai::platform::AuditFileSink* const audit_sink,
                                              LessonHarnessResult& out,
                                              const TrialStepHook* const step_hook = nullptr )
    {
        out = {};
        out.exit_code = kTrialExitError;
        const Status pre_st =
            io_detail::validate_lesson_harness_preconditions( req, lesson, input_bytes, backend, audit_log, audit_sink );
        if ( !pre_st.ok() )
        {
            return pre_st;
        }
        const Status p2_t17_st = io_detail::validate_phase2_curator_trials( req.cfg.phase, lesson );
        if ( !p2_t17_st.ok() )
        {
            out.exit_code = kTrialExitError;
            return p2_t17_st;
        }
        const Status start_aud = record_session_start_audit(
            audit_log, audit_sink, lesson.header.lesson_seq, req.cfg.phase, static_cast<uint32_t>( req.mode ),
            lesson.header.base_crc32c, req.base_sha256 );
        if ( !start_aud.ok() )
        {
            out.trial_summary.outcome = TrialSessionStatus::AuditWriteFailed;
            out.trial_summary.exit_code = kTrialExitError;
            return start_aud;
        }

        const TrialSessionConfig tcfg = io_detail::make_lesson_trial_config( req );

        core::ThermalPolicy thermal_policy( core::ThermalPolicyConfig {} );
        PerTrialAuditCtx aud_ctx { &req.cfg,        &backend,           &thermal_policy,
                                   audit_log,       audit_sink,         req.rss_reader,
                                   req.thermal_reader, lesson.header.lesson_seq, 0uLL,
                                   AbortReason::None };
        std::vector<double> session_start_w_curr;
        snapshot_active_w_curr( backend, session_start_w_curr );

        const BgChannels34Snapshot bg34_before = capture_bg_channels_3_4( backend.bg_state() );
        const TrialAuditHook aud_hook { &per_trial_audit_callback, &aud_ctx };
        const Status tst = run_lesson_trials( backend, lesson, tcfg, out.trial_summary, step_hook, &aud_hook );
        if ( !tst.ok() )
        {
            out.abort_reason = aud_ctx.abort_reason;
            out.exit_code = kTrialExitError;
            (void) record_abort_audit( audit_log, audit_sink, lesson.header.lesson_seq, out.exit_code,
                                       out.trial_summary.trials_executed );
            return tst;
        }
        if ( out.trial_summary.outcome != TrialSessionStatus::Ok )
        {
            out.exit_code = out.trial_summary.exit_code;
            out.abort_reason = io_detail::abort_reason_from_trial_outcome( out.trial_summary.outcome );
            const Status abt_st = record_abort_audit( audit_log, audit_sink, lesson.header.lesson_seq, out.exit_code,
                                                      out.trial_summary.trials_executed );
            if ( !abt_st.ok() )
            {
                return abt_st;
            }
            if ( out.trial_summary.outcome == TrialSessionStatus::SignalStop )
            {
                return make_status( Errc::Lost, "signal stop" );
            }
            return make_status( Errc::BlowUpDetected, "lesson session aborted before sleep" );
        }

        const Status bg34_st = io_detail::verify_phase2_channels_if_applicable( req.cfg.phase, bg34_before, backend );
        if ( !bg34_st.ok() )
        {
            out.abort_reason = AbortReason::AcceptanceGate;
            out.exit_code = kTrialExitError;
            static_cast<void>( record_abort_audit( audit_log, audit_sink, lesson.header.lesson_seq, out.exit_code,
                                       out.trial_summary.trials_executed ) );
            return bg34_st;
        }
        if ( mode_forbids_weight_change( req.mode ) )
        {
            return io_detail::finalize_lesson_control_session(
                lesson.header.lesson_seq, backend, audit_log, audit_sink, step_hook, out );
        }

        return io_detail::finalize_lesson_learning_session(
            req, lesson, session_start_w_curr, backend, audit_log, audit_sink, step_hook, out );
    }
}  // namespace training
