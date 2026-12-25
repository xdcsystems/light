// SPDX-License-Identifier: MIT
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "core/audit_log.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "platform/audit_file_sink.hpp"
#include "platform/unique_fd.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    struct MockWriterCtx
    {
        std::vector<core::AuditRecord> records {};
        int fail_at { -1 };
        int calls { 0 };
    };

    Status mock_write_fn( void* const ctx, const core::AuditRecord& rec ) noexcept
    {
        auto* const st = static_cast<MockWriterCtx*>( ctx );
        if ( st == nullptr )
        {
            return make_status( Errc::Invalid, "null ctx" );
        }
        const int idx = st->calls;
        ++st->calls;
        if ( ( st->fail_at >= 0 ) && ( idx == st->fail_at ) )
        {
            return errno_status( Errc::Failed, "injected ENOSPC", ENOSPC );
        }
        st->records.push_back( rec );
        return {};
    }

    void check_layout_and_crc( TestRun& t )
    {
        static_assert( sizeof( core::AuditRecord ) == 64u, "AuditRecord size" );
        static_assert( alignof( core::AuditRecord ) == 8u, "AuditRecord align" );
        static_assert( std::is_trivially_copyable_v<core::AuditRecord>, "AuditRecord POD" );
        CHECK_EQ( t, offsetof( core::AuditRecord, prev_crc32c ), 56u );
        CHECK_EQ( t, offsetof( core::AuditRecord, crc32c ), 60u );

        core::AuditLog log {};
        CHECK( t, !log.record( core::AuditEventKind::None, 100uLL, 1uLL, 0uLL, 0, 0u ) );
        CHECK( t, log.record( core::AuditEventKind::Gen0SeedWrite, 100uLL, 42uLL, 1024uLL, 7, 256u ) );
        CHECK( t, log.record( core::AuditEventKind::SocialRewardApplied, 200uLL, 99uLL, 5uLL, 16384, 0u,
                              core::kAuditFlagClamped ) );
        CHECK_EQ( t, log.pending(), 2 );

        MockWriterCtx mock {};
        CHECK( t, log.flush( &mock_write_fn, &mock, 16u ).ok() );
        CHECK_EQ( t, mock.records.size(), 2u );
        CHECK( t, core::verify_audit_chain( mock.records.data(), mock.records.size(), 1uLL, 0u ) );

        // Bit-flip corruption must fail closed.
        core::AuditRecord bad = mock.records[0];
        bad.payload_b ^= 1;
        CHECK( t, !core::verify_audit_record( bad ) );

        // Swapped order must fail chain verification.
        const core::AuditRecord swapped[2] = { mock.records[1], mock.records[0] };
        CHECK( t, !core::verify_audit_chain( swapped, 2u, 1uLL, 0u ) );

        // UINT64_MAX sequence saturation must fail closed without wrapping to 0.
        core::AuditLog max_log {};
        CHECK( t, max_log.seed_chain( std::numeric_limits<uint64_t>::max(), 0x12345678u ) );
        CHECK( t, !max_log.record( core::AuditEventKind::Gen0SeedWrite, 1uLL, 1uLL, 0uLL, 0, 0u ) );
        CHECK( t, max_log.empty() );
    }

    void check_capacity_drop_and_fail_closed_flush( TestRun& t )
    {
        core::AuditLog log {};
        for ( int i = 0; i < core::kAuditDefaultCap; ++i )
        {
            CHECK( t, log.record( core::AuditEventKind::CheckpointSaved, static_cast<uint64_t>( i ),
                                  static_cast<uint64_t>( i ), 0uLL, 0, 0u ) );
        }
        CHECK( t, log.full() );
        CHECK( t, !log.record( core::AuditEventKind::CheckpointSaved, 999uLL, 999uLL, 0uLL, 0, 0u ) );
        CHECK_EQ( t, log.stats().accepted, static_cast<uint64_t>( core::kAuditDefaultCap ) );
        CHECK_EQ( t, log.stats().dropped_full, 1uLL );

        // Fail on record index 3: record 3 must stay at front() and drain cleanly on retry.
        MockWriterCtx mock {};
        mock.fail_at = 3;
        const Status fail_st = log.flush( &mock_write_fn, &mock, 10u );
        CHECK( t, !fail_st.ok() );
        CHECK_EQ( t, mock.records.size(), 3u );
        CHECK_EQ( t, log.stats().io_errors, 1uLL );
        CHECK_EQ( t, log.pending(), core::kAuditDefaultCap - 3 );

        mock.fail_at = -1;
        CHECK( t, log.flush( &mock_write_fn, &mock, 256u ).ok() );
        CHECK( t, log.empty() );
        CHECK_EQ( t, mock.records.size(), static_cast<std::size_t>( core::kAuditDefaultCap ) );
        CHECK( t, core::verify_audit_chain( mock.records.data(), mock.records.size(), 1uLL, 0u ) );
    }

    void check_file_sink_roundtrip_and_corruption( TestRun& t )
    {
        const std::string path =
            "/tmp/light_ai_test_audit_" + std::to_string( static_cast<long>( ::getpid() ) ) + ".aud";
        (void)::unlink( path.c_str() );

        {
            light_ai::platform::AuditFileSink sink {};
            uint64_t seq = 99uLL;
            uint32_t crc = 99u;
            CHECK( t, sink.open( path, seq, crc ).ok() );
            CHECK_EQ( t, seq, 0uLL );
            CHECK_EQ( t, crc, 0u );

            core::AuditLog log {};
            CHECK( t, log.seed_chain( seq, crc ) );
            CHECK( t, log.record( core::AuditEventKind::Gen0SeedWrite, 10uLL, 1uLL, 2uLL, 3, 4u ) );
            CHECK( t, log.record( core::AuditEventKind::InvariantAbort, 20uLL, 5uLL, 6uLL, 7, 8u ) );
            CHECK( t, sink.flush_ring( log, 16u ).ok() );
            CHECK( t, sink.close().ok() );
        }

        // Reopen and append a third record continuing the chain seamlessly.
        {
            light_ai::platform::AuditFileSink sink {};
            uint64_t seq = 0uLL;
            uint32_t crc = 0u;
            CHECK( t, sink.open( path, seq, crc ).ok() );
            CHECK_EQ( t, seq, 2uLL );
            CHECK( t, crc != 0u );

            core::AuditLog log {};
            CHECK( t, log.seed_chain( seq, crc ) );
            CHECK( t, log.record( core::AuditEventKind::SocialRewardApplied, 30uLL, 9uLL, 10uLL, 16384, 0u ) );
            CHECK( t, sink.flush_ring( log, 16u ).ok() );
            CHECK( t, sink.close().ok() );
        }

        std::vector<uint8_t> raw;
        CHECK( t, core::read_file_bytes( path, raw, 64u, 4096u ).ok() );
        CHECK_EQ( t, raw.size(), 3u * sizeof( core::AuditRecord ) );
        core::AuditRecord recs[3] {};
        std::memcpy( recs, raw.data(), sizeof( recs ) );
        CHECK( t, core::verify_audit_chain( recs, 3u, 1uLL, 0u ) );

        // Truncated file (not 64 B aligned) must fail closed on open().
        CHECK_EQ( t, ::truncate( path.c_str(), 100 ), 0 );
        {
            light_ai::platform::AuditFileSink bad_sink {};
            uint64_t seq = 0uLL;
            uint32_t crc = 0u;
            CHECK( t, !bad_sink.open( path, seq, crc ).ok() );
            CHECK( t, !bad_sink.is_open() );
        }
        (void)::unlink( path.c_str() );
    }

    void check_file_sink_aligned_corruption_and_fifo( TestRun& t )
    {
        const std::string base =
            "/tmp/light_ai_test_audit_edge_" + std::to_string( static_cast<long>( ::getpid() ) );
        const std::string bad_crc_path = base + "_badcrc.aud";
        const std::string zero_seq_path = base + "_seq0.aud";
        const std::string fifo_path = base + ".fifo";
        (void)::unlink( bad_crc_path.c_str() );
        (void)::unlink( zero_seq_path.c_str() );
        (void)::unlink( fifo_path.c_str() );

        // 64-byte aligned record with bad CRC32C must fail closed.
        core::AuditRecord rec {};
        rec.magic = core::kAuditMagic;
        rec.version = core::kAuditVersion;
        rec.kind = static_cast<uint16_t>( core::AuditEventKind::Gen0SeedWrite );
        rec.seq = 1uLL;
        rec.crc32c = core::compute_audit_record_crc32c( rec ) ^ 0xFFu;
        {
            const light_ai::platform::UniqueFd fd(
                ::open( bad_crc_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600 ) );
            CHECK( t, static_cast<bool>( fd ) );
            CHECK_EQ( t, ::write( fd.get(), &rec, sizeof( rec ) ), static_cast<ssize_t>( sizeof( rec ) ) );
        }
        {
            light_ai::platform::AuditFileSink sink {};
            uint64_t seq = 0uLL;
            uint32_t crc = 0u;
            CHECK( t, !sink.open( bad_crc_path, seq, crc ).ok() );
            CHECK( t, !sink.is_open() );
        }

        // 64-byte aligned record with seq == 0 (even with matching CRC32C) must fail closed.
        rec.seq = 0uLL;
        rec.crc32c = core::compute_audit_record_crc32c( rec );
        {
            const light_ai::platform::UniqueFd fd(
                ::open( zero_seq_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600 ) );
            CHECK( t, static_cast<bool>( fd ) );
            CHECK_EQ( t, ::write( fd.get(), &rec, sizeof( rec ) ), static_cast<ssize_t>( sizeof( rec ) ) );
        }
        {
            light_ai::platform::AuditFileSink sink {};
            uint64_t seq = 0uLL;
            uint32_t crc = 0u;
            CHECK( t, !sink.open( zero_seq_path, seq, crc ).ok() );
            CHECK( t, !sink.is_open() );
        }

        // Pre-existing FIFO must fail closed immediately without blocking.
        CHECK_EQ( t, ::mkfifo( fifo_path.c_str(), 0600 ), 0 );
        {
            light_ai::platform::AuditFileSink sink {};
            uint64_t seq = 0uLL;
            uint32_t crc = 0u;
            CHECK( t, !sink.open( fifo_path, seq, crc ).ok() );
            CHECK( t, !sink.is_open() );
        }

        (void)::unlink( bad_crc_path.c_str() );
        (void)::unlink( zero_seq_path.c_str() );
        (void)::unlink( fifo_path.c_str() );
    }

    int run_partial_write_phase( light_ai::platform::AuditFileSink& sink, const std::string& path,
                                 const core::AuditRecord& rec2 ) noexcept
    {
        struct rlimit old_lim {};
        if ( ::getrlimit( RLIMIT_FSIZE, &old_lim ) != 0 )
        {
            return 10;
        }
        struct sigaction ign {};
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast): SIG_IGN is a C-style cast in glibc
        ign.sa_handler = SIG_IGN;
        (void)::sigemptyset( &ign.sa_mask );
        if ( ::sigaction( SIGXFSZ, &ign, nullptr ) != 0 )
        {
            return 11;
        }
        struct rlimit lim = old_lim;
        lim.rlim_cur = 96u;
        if ( ::setrlimit( RLIMIT_FSIZE, &lim ) != 0 )
        {
            return 12;
        }
        const Status fail_st = sink.write_record( rec2 );
        struct stat st_buf {};
        const int stat_rc = ::stat( path.c_str(), &st_buf );
        (void)::setrlimit( RLIMIT_FSIZE, &old_lim );
        if ( fail_st.ok() || !sink.degraded() || sink.poisoned() )
        {
            return 13;
        }
        if ( ( stat_rc != 0 ) || ( st_buf.st_size != 64 ) || ( sink.committed_size() != 64uLL ) )
        {
            return 14;
        }
        if ( ( sink.bytes_written() != 64uLL ) || ( sink.io_errors() != 1uLL ) )
        {
            return 15;
        }
        if ( !sink.write_record( rec2 ).ok() || ( sink.committed_size() != 128uLL ) )
        {
            return 16;
        }
        return 0;
    }

    int run_partial_write_child( const std::string& path ) noexcept
    {
        light_ai::platform::AuditFileSink sink {};
        uint64_t seq = 0uLL;
        uint32_t crc = 0u;
        if ( !sink.open( path, seq, crc ).ok() )
        {
            return 1;
        }
        core::AuditLog log {};
        log.seed_chain( seq, crc );
        if ( !log.record( core::AuditEventKind::Gen0SeedWrite, 100uLL, 1uLL, 0u, 11uLL, 22uLL ) ||
             !log.record( core::AuditEventKind::SocialRewardApplied, 200uLL, 2uLL, 0u, 33uLL, 44uLL ) )
        {
            return 2;
        }
        MockWriterCtx cap {};
        if ( !log.flush( &mock_write_fn, &cap, 2u ).ok() || ( cap.records.size() != 2u ) )
        {
            return 3;
        }
        if ( !sink.write_record( cap.records[0] ).ok() || ( sink.committed_size() != 64uLL ) )
        {
            return 4;
        }
        const int phase_rc = run_partial_write_phase( sink, path, cap.records[1] );
        if ( phase_rc != 0 )
        {
            return phase_rc;
        }
        if ( !sink.close().ok() )
        {
            return 17;
        }
        return 0;
    }

    void check_file_sink_partial_write_rollback( TestRun& t )
    {
        const std::string path =
            "/tmp/light_ai_test_audit_rollback_" + std::to_string( static_cast<long long>( ::getpid() ) ) + ".aud";
        (void)::unlink( path.c_str() );

        const pid_t pid = ::fork();
        CHECK( t, pid >= 0 );
        if ( pid == 0 )
        {
            ::_exit( run_partial_write_child( path ) );
        }
        int wstatus = 0;
        pid_t w = -1;
        do
        {
            w = ::waitpid( pid, &wstatus, 0 );
        } while ( ( w < 0 ) && ( errno == EINTR ) );
        CHECK_EQ( t, w, pid );
        CHECK( t, WIFEXITED( wstatus ) );
        CHECK_EQ( t, WEXITSTATUS( wstatus ), 0 );

        // Verify file has exact 2 records (128 B), valid chain, and re-opens cleanly for a 3rd record.
        std::vector<uint8_t> raw;
        CHECK( t, core::read_file_bytes( path, raw, 64u, 4096u ).ok() );
        CHECK_EQ( t, raw.size(), 2u * sizeof( core::AuditRecord ) );
        core::AuditRecord recs[2] {};
        std::memcpy( recs, raw.data(), raw.size() );
        CHECK( t, core::verify_audit_chain( recs, 2u, 1uLL, 0u ) );

        light_ai::platform::AuditFileSink reopen_sink {};
        uint64_t seq = 0uLL;
        uint32_t crc = 0u;
        CHECK( t, reopen_sink.open( path, seq, crc ).ok() );
        CHECK_EQ( t, seq, 2uLL );
        CHECK( t, crc != 0u );
        CHECK_EQ( t, reopen_sink.committed_size(), 128uLL );
        core::AuditLog log3 {};
        log3.seed_chain( seq, crc );
        CHECK( t, log3.record( core::AuditEventKind::CheckpointSaved, 300uLL, 3uLL, 0u, 55uLL, 66uLL ) );
        CHECK( t, reopen_sink.flush_ring( log3 ).ok() );
        CHECK_EQ( t, reopen_sink.committed_size(), 192uLL );
        CHECK( t, reopen_sink.close().ok() );

        std::vector<uint8_t> raw3;
        CHECK( t, core::read_file_bytes( path, raw3, 64u, 4096u ).ok() );
        CHECK_EQ( t, raw3.size(), 3u * sizeof( core::AuditRecord ) );
        core::AuditRecord recs3[3] {};
        std::memcpy( recs3, raw3.data(), raw3.size() );
        CHECK( t, core::verify_audit_chain( recs3, 3u, 1uLL, 0u ) );

        (void)::unlink( path.c_str() );
    }

    // PR-GUARD-01a: AuditEventKind 11..15 (SafeHold..LessonRejected) must verify and chain cleanly; kind 16 rejected.
    void test_audit_guard_event_kinds( TestRun& t )
    {
        CHECK_EQ( t, static_cast<uint16_t>( core::AuditEventKind::SafeHold ), 11u );
        CHECK_EQ( t, static_cast<uint16_t>( core::AuditEventKind::TrainingReward ), 12u );
        CHECK_EQ( t, static_cast<uint16_t>( core::AuditEventKind::TrainingAbort ), 13u );
        CHECK_EQ( t, static_cast<uint16_t>( core::AuditEventKind::LessonAccepted ), 14u );
        CHECK_EQ( t, static_cast<uint16_t>( core::AuditEventKind::LessonRejected ), 15u );

        core::AuditLog log;
        const core::AuditEventKind kinds[5] = {
                core::AuditEventKind::SafeHold,
                core::AuditEventKind::TrainingReward,
                core::AuditEventKind::TrainingAbort,
                core::AuditEventKind::LessonAccepted,
                core::AuditEventKind::LessonRejected,
        };
        for ( size_t i = 0u; i < 5u; ++i )
        {
            CHECK( t, log.record( kinds[i], 1000uLL + i, i + 1uLL, i, static_cast<int64_t>( i ), 0u ) );
        }
        std::vector<core::AuditRecord> recs;
        const auto sink = []( void* const ctx, const core::AuditRecord& rec ) noexcept -> Status {
            auto* const out = static_cast<std::vector<core::AuditRecord>*>( ctx );
            out->push_back( rec );
            return Status();
        };
        CHECK( t, log.flush( sink, &recs, 16u ).ok() );
        CHECK_EQ( t, recs.size(), 5u );
        CHECK( t, core::verify_audit_chain( recs.data(), recs.size() ) );

        core::AuditRecord bad_kind = recs[0];
        bad_kind.kind = 16u;
        bad_kind.crc32c = core::compute_audit_record_crc32c( bad_kind );
        CHECK( t, !core::verify_audit_record( bad_kind ) );
    }
}  // namespace

void test_audit_log( TestRun& t )
{
    test_audit_guard_event_kinds( t );
    check_layout_and_crc( t );
    check_capacity_drop_and_fail_closed_flush( t );
    check_file_sink_roundtrip_and_corruption( t );
    check_file_sink_aligned_corruption_and_fifo( t );
    check_file_sink_partial_write_rollback( t );
}
