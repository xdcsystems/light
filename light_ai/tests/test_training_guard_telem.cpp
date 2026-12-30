// SPDX-License-Identifier: MIT
// tests/test_training_guard_telem.cpp
// Deterministic unit tests for PR-TRAIN-00 Part 4:
// T7 (TelemetrySnapshotShm 20 ms publisher, BioRateMonitor & compute_bio_weight_stats reuse, biocore_time_scale),
// T8 (GuardShmReader G2/G3 arming wait, hold before reward suppresses reward, stale heartbeat fail-closed),
// T11 (INI reject when zero_hz_abort_sec/high_hz_abort_sec >= session_bio_sec; phase0..2 set to 0.5 s),
// T12 (own cgroup memory.current + RSS fail-closed reader, 1000 MiB all phase INIs, ceiling < 1150 MiB).

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/gen0_seed.hpp"
#include "check.hpp"
#include "core/audit_log.hpp"
#include "core/crc32c.hpp"
#include "core/ipc_contracts.hpp"
#include "platform/audit_file_sink.hpp"
#include "suites.hpp"
#include "sys/guard_shm_reader.hpp"
#include "training/lesson_format.hpp"
#include "training_guard_telem.hpp"
#include "training_harness_cli.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"
#include "training_rss_probe.hpp"
#include "training_trial.hpp"

namespace
{
    std::string hex_u32_p4( const uint32_t v )
    {
        constexpr std::string_view hex_digits = "0123456789abcdef";
        std::string out( 8u, '0' );
        for ( std::size_t i = 0u; i < 8u; ++i )
        {
            out[7u - i] = hex_digits[( v >> ( i * 4u ) ) & 0xFu];
        }
        return out;
    }

    training::Lesson build_p4_lesson( TestRun& t, const uint32_t base_crc, const std::string& sha )
    {
        std::string body = "H,format,1\nH,lesson_seq,42\nH,phase,1\nH,base_generation,0\n";
        body += "H,base_sha256," + sha + "\n";
        body += "H,base_crc32c," + hex_u32_p4( base_crc ) + "\n";
        body += "H,seed,54321\nH,da_abs_q16,16384\nH,margin_spikes,1\n";
        body += "H,stim_ticks,1000\nH,resp_begin,0\nH,resp_end,1000\nH,trial_ticks,1020\n";
        body += "R,0,4\nR,1,20\nB,4,7.9\nB,20,7.9\n";
        for ( uint32_t n = 0u; n < 4u; ++n )
        {
            body += "P,0," + std::to_string( n ) + ",14\n";
        }
        for ( uint32_t n = 16u; n < 20u; ++n )
        {
            body += "P,1," + std::to_string( n ) + ",14\n";
        }
        body += "T,0,0,0\nT,1,1,1\n";
        const uint32_t crc = core::crc32c( body.data(), body.size() );
        body += "E,27," + hex_u32_p4( crc ) + "\n";
        training::Lesson out {};
        CHECK( t, training::parse_lesson_v1( body, out ).ok() );
        return out;
    }

    bool fake_p4_mem_ok( uint64_t& out_bytes, const void* /*ctx*/ ) noexcept
    {
        out_bytes = 64uLL * 1024uLL * 1024uLL;
        return true;
    }

    double fake_p4_step_ms_steady( const uint32_t /*step_idx*/, const void* /*ctx*/ ) noexcept
    {
        return 0.1;
    }

    training::TrainingConfig make_p4_lesson_cfg() noexcept
    {
        training::TrainingConfig cfg {};
        cfg.memory_reader = &fake_p4_mem_ok;
        cfg.step_duration_ms_fn = &fake_p4_step_ms_steady;
        cfg.phase = 1u;
        cfg.da_stdp_gate = 1u;
        cfg.target_ticks = 4000u;
        cfg.window_steps = 10u;
        cfg.zero_hz_abort_sec = 0.02;
        cfg.high_hz_abort_sec = 0.02;
        cfg.run_sleep_cycles = 1u;
        return cfg;
    }

    // RAII test writer for GuardControlShm (mode 0640, unlinked on dtor).
    class TestGuardShmWriter
    {
    public:
        explicit TestGuardShmWriter( std::string name ) : name_( std::move( name ) ) {}
        ~TestGuardShmWriter() { close(); }

        bool create()
        {
            constexpr std::size_t box_bytes = sizeof( ipc::SeqlockBox<ipc::GuardControlShm> );
            (void) ::shm_unlink( name_.c_str() );
            fd_ = ::shm_open( name_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0640 );
            if ( fd_ < 0 )
            {
                return false;
            }
            if ( ( ::fchmod( fd_, 0640 ) != 0 ) || ( ::ftruncate( fd_, static_cast<off_t>( box_bytes ) ) != 0 ) )
            {
                close();
                return false;
            }
            void* const p = ::mmap( nullptr, box_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0 );
            if ( p == reinterpret_cast<void*>( -1 ) )
            {
                close();
                return false;
            }
            box_ = static_cast<ipc::SeqlockBox<ipc::GuardControlShm>*>( p );
            return true;
        }

        void write_state( const ipc::GuardState state,
                          const uint32_t reason,
                          const uint64_t session_id,
                          const uint64_t now_ns )
        {
            if ( box_ == nullptr )
            {
                return;
            }
            ipc::GuardControlShm snap {};
            snap.magic = ipc::kGuardMagic;
            snap.version = ipc::kGuardAbiVersion;
            snap.state = static_cast<uint32_t>( state );
            snap.guard_beat_mono_ns = now_ns;
            snap.session_id = session_id;
            snap.latch = ( state == ipc::GuardState::Stop ) ? 1u : 0u;
            snap.reason = reason;
            ipc::seqlock_write( *box_, snap );
        }

        void close()
        {
            if ( box_ != nullptr )
            {
                (void) ::munmap( box_, sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) );
                box_ = nullptr;
            }
            if ( fd_ >= 0 )
            {
                (void) ::close( fd_ );
                fd_ = -1;
            }
            if ( !name_.empty() )
            {
                (void) ::shm_unlink( name_.c_str() );
            }
        }

        const std::string& name() const noexcept { return name_; }

    private:
        std::string name_;
        int fd_ = -1;
        ipc::SeqlockBox<ipc::GuardControlShm>* box_ = nullptr;
    };

    bool read_telem_shm_snapshot( const std::string& name, ipc::TelemetrySnapshotShm& out )
    {
        const int fd = ::shm_open( name.c_str(), O_RDONLY | O_CLOEXEC, 0 );
        if ( fd < 0 )
        {
            return false;
        }
        void* const p = ::mmap( nullptr, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ), PROT_READ, MAP_SHARED, fd, 0 );
        (void) ::close( fd );
        if ( p == reinterpret_cast<void*>( -1 ) )
        {
            return false;
        }
        const auto* const box = static_cast<const ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( p );
        const bool ok = ipc::seqlock_read( *box, out );
        (void) ::munmap( p, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ) );
        return ok;
    }

    struct FlipHoldBeforeRewardCtx
    {
        training::SessionGuardContext* guard_ctx = nullptr;
        TestGuardShmWriter* writer = nullptr;
        uint32_t calls = 0u;
        uint32_t flip_at_step = 0u;
        uint32_t observe_calls = 0u;
    };

    training::TrialGuardAction flip_hold_pre_step_cb( void* const ctx_void, uint32_t& out_reason ) noexcept
    {
        auto* const fc = static_cast<FlipHoldBeforeRewardCtx*>( ctx_void );
        if ( ( fc == nullptr ) || ( fc->guard_ctx == nullptr ) )
        {
            return training::TrialGuardAction::Continue;
        }
        if ( fc->writer != nullptr )
        {
            const uint64_t now_ns = training::guard_detail::read_monotonic_ns();
            if ( fc->calls < fc->flip_at_step )
            {
                fc->writer->write_state( ipc::GuardState::Run, 0u, 777uLL, now_ns );
            }
            if ( fc->calls == fc->flip_at_step )
            {
                fc->writer->write_state( ipc::GuardState::Stop,
                                         static_cast<uint32_t>( ipc::GuardStopReason::OperatorCommand ),
                                         777uLL, now_ns );
            }
        }
        ++fc->calls;
        return training::session_pre_step_guard_cb( fc->guard_ctx, out_reason );
    }

    void flip_hold_observe_cb( const training::TrialStepTelemetry& obs, void* const ctx_void ) noexcept
    {
        auto* const fc = static_cast<FlipHoldBeforeRewardCtx*>( ctx_void );
        if ( ( fc != nullptr ) && ( fc->guard_ctx != nullptr ) )
        {
            ++fc->observe_calls;
            training::session_step_observe_cb( obs, fc->guard_ctx );
        }
    }

    void check_t7_publish_cadence( TestRun& t,
                                   const biocore::CpuNeonFp64Backend& backend,
                                   const training::TrainingConfig& cfg,
                                   training::TelemetryShmPublisher& pub )
    {
        training::SessionGuardContext ctx {};
        training::init_session_guard_context( nullptr, nullptr, &pub, backend, cfg, 0uLL, 42uLL, false, ctx );
        ctx.has_clock_override = true;
        ctx.session_start_ns = 1000000000uLL;
        ctx.override_now_ns = 1000000000uLL;
        training::publish_training_telemetry( ctx, true );
        CHECK_EQ( t, ctx.publish_count, 1uLL );
        ctx.override_now_ns = 1015000000uLL;  // +15 ms (< 20 ms) -> skipped
        training::publish_training_telemetry( ctx, false );
        CHECK_EQ( t, ctx.publish_count, 1uLL );
        ctx.override_now_ns = 1020000000uLL;  // +20 ms -> published
        training::publish_training_telemetry( ctx, false );
        CHECK_EQ( t, ctx.publish_count, 2uLL );
    }

    void check_t7_live_lesson_telemetry( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const training::Lesson lesson = build_p4_lesson( t, seed_crc, sha );
        const training::TrainingConfig cfg = make_p4_lesson_cfg();

        const std::string telem_name = "/light_ai_p4_telem_" + std::to_string( static_cast<long>( ::getpid() ) );
        training::TelemetryShmPublisher pub;
        CHECK( t, pub.open( telem_name, true ).ok() );
        check_t7_publish_cadence( t, backend, cfg, pub );

        // Fresh context with publish_count == 0 guarantees immediate first-step publish regardless of speed.
        training::SessionGuardContext ctx {};
        training::init_session_guard_context( nullptr, nullptr, &pub, backend, cfg, 0uLL, lesson.header.lesson_seq,
                                              false, ctx );
        ctx.session_id = 9001uLL;
        const training::TrialStepHook hook = training::make_session_step_hook( ctx, ctx );

        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.mode = training::TrialMode::Eval;
        req.base_sha256 = sha;
        training::LessonHarnessResult res {};
        CHECK( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, nullptr, nullptr, res, &hook ).ok() );

        ipc::TelemetrySnapshotShm mid_snap {};
        CHECK( t, read_telem_shm_snapshot( telem_name, mid_snap ) );
        CHECK_EQ( t, mid_snap.abi_magic, ipc::kTelemetryMagic );
        CHECK_EQ( t, mid_snap.abi_version, ipc::kTelemetryAbiVersion );
        const uint32_t req_flags = ipc::kTelemExtTraining | ipc::kTelemExtInvariants;
        CHECK_EQ( t, ( mid_snap.ext_flags & req_flags ), req_flags );
        CHECK_EQ( t, mid_snap.train_session_id, 9001uLL );
        CHECK_EQ( t, mid_snap.train_lesson_seq, 42uLL );
        CHECK( t, mid_snap.w_hot_bytes > 0u );
        CHECK( t, mid_snap.w_curr_fnv1a != 0uLL );
        CHECK( t, mid_snap.w_min <= mid_snap.w_p50 );
        CHECK( t, mid_snap.w_p50 <= mid_snap.w_max );
        CHECK( t, mid_snap.rss_core_kib > 0u );
        CHECK( t, mid_snap.cgroup_mem_kib > 0u );
        CHECK( t, mid_snap.mem_available_kib > 0u );
        CHECK( t, ctx.total_bio_sec > 0.0 );
        CHECK( t, training::compute_real_sec_per_bio_sec( ctx ) > 0.0 );
        CHECK( t, training::compute_session_biocore_time_scale( ctx ) > 0.0 );

        training::finalize_session_telemetry( ctx, true );
        ipc::TelemetrySnapshotShm end_snap {};
        CHECK( t, read_telem_shm_snapshot( telem_name, end_snap ) );
        CHECK_EQ( t, end_snap.train_state, training::kTrainStateDone );
        CHECK_EQ( t, end_snap.biocore_time_scale, 0.0f );
    }

    void check_t8_arming_wait( TestRun& t,
                               TestGuardShmWriter& writer,
                               ::sys::GuardShmReader& reader,
                               const biocore::CpuNeonFp64Backend& backend,
                               const training::TrainingConfig& cfg,
                               training::SessionGuardContext& ctx )
    {
        writer.write_state( ipc::GuardState::Arming, 0u, 777uLL, training::guard_detail::read_monotonic_ns() );
        training::init_session_guard_context( nullptr, &reader, nullptr, backend, cfg, 0uLL, 42uLL, true, ctx );
        ctx.arming_max_wait_ms = 2000u;
        ctx.arming_poll_ms = 5u;

        std::atomic<bool> transitioned { false };
        std::thread arm_thr( [&writer, &transitioned]() {
            std::this_thread::sleep_for( std::chrono::milliseconds( 25 ) );
            writer.write_state( ipc::GuardState::Run, 0u, 777uLL, training::guard_detail::read_monotonic_ns() );
            transitioned.store( true, std::memory_order_release );
        } );
        const Status arm_st = training::wait_for_guard_armed( ctx );
        arm_thr.join();
        CHECK( t, arm_st.ok() );
        CHECK( t, transitioned.load( std::memory_order_acquire ) );
        CHECK_EQ( t, ctx.session_id, 777uLL );
        CHECK_EQ( t, ctx.total_bio_sec, 0.0 );
    }

    void check_t8_hold_before_reward( TestRun& t,
                                      TestGuardShmWriter& writer,
                                      const std::vector<uint8_t>& seed_bytes,
                                      const training::Lesson& lesson,
                                      const std::string& sha,
                                      const training::TrainingConfig& cfg,
                                      biocore::CpuNeonFp64Backend& backend,
                                      training::SessionGuardContext& ctx )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_p4_t8_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink sink;
        uint64_t lseq = 0uLL;
        uint32_t lcrc = 0u;
        CHECK( t, sink.open( ( tmp_dir / "t8_audit.bin" ).string(), lseq, lcrc ).ok() );

        FlipHoldBeforeRewardCtx fctx { &ctx, &writer, 0u, 100u, 0u };
        const training::TrialStepHook hold_hook { nullptr, nullptr, &flip_hold_pre_step_cb, &flip_hold_observe_cb, &fctx };

        training::LessonHarnessRequest req {};
        req.cfg = cfg;
        req.mode = training::TrialMode::Lesson;
        req.base_sha256 = sha;
        req.lesson_sha256 = sha;
        req.candidate_dir = tmp_dir.string();
        training::LessonHarnessResult res {};
        const Status hst =
            training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &sink, res, &hold_hook );
        CHECK( t, !hst.ok() );
        CHECK_EQ( t, res.trial_summary.outcome, training::TrialSessionStatus::GuardSafeHoldAbort );
        CHECK_EQ( t, res.exit_code, training::kTrialExitGuardAbort );
        CHECK_EQ( t, res.abort_reason, training::AbortReason::GuardSafeHold );
        CHECK_EQ( t, res.trial_summary.nonzero_rewards, 0uLL );
        CHECK_EQ( t, res.trial_summary.slow_stdp_passes, 0uLL );
        CHECK( t, res.trial_summary.rewards_rejected >= 1uLL );
        CHECK( t, fctx.observe_calls >= 1u );
        CHECK_EQ( t, res.trial_summary.w_curr_hash_after, res.trial_summary.w_curr_hash_before );
        CHECK_EQ( t, res.trial_summary.w_late_hash_after, res.trial_summary.w_late_hash_before );
        CHECK( t, !res.candidate_written );
        CHECK( t, ctx.guard_latched );
        CHECK_EQ( t, ctx.safe_hold_reason, static_cast<uint32_t>( ipc::GuardStopReason::OperatorCommand ) );
        CHECK_EQ( t, ctx.last_snapshot.train_state, training::kTrainStateHold );
        CHECK_EQ( t, ctx.last_snapshot.biocore_time_scale, 0.0f );

        // Positive case: unshifted start_w_curr with 1 sleep cycle passes post-sleep T15 drift check.
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        std::vector<double> clean_start_w_curr;
        training::snapshot_active_w_curr( backend, clean_start_w_curr );
        training::LessonHarnessResult ok_res {};
        const Status ok_st = training::io_detail::finalize_lesson_learning_session(
            req, lesson, clean_start_w_curr, backend, &audit_log, &sink, nullptr, ok_res );
        CHECK( t, ok_st.ok() );
        CHECK( t, ok_res.candidate_written );
        CHECK( t, ok_res.trial_summary.max_abs_weight_drift <= training::kHardSessionWeightDriftCap );
        (void) sink.close();
        std::filesystem::remove_all( tmp_dir, ec );
    }

    void check_t8_stale_heartbeat( TestRun& t,
                                   TestGuardShmWriter& writer,
                                   ::sys::GuardShmReader& reader,
                                   const biocore::CpuNeonFp64Backend& backend,
                                   const training::TrainingConfig& cfg )
    {
        const uint64_t stale_ns = training::guard_detail::read_monotonic_ns() - 600000000uLL;
        writer.write_state( ipc::GuardState::Run, 0u, 777uLL, stale_ns );
        training::SessionGuardContext stale_ctx {};
        training::init_session_guard_context( nullptr, &reader, nullptr, backend, cfg, 0uLL, 42uLL, true, stale_ctx );
        uint32_t stale_reason = 0u;
        const training::TrialGuardAction sact = training::session_pre_step_guard_cb( &stale_ctx, stale_reason );
        CHECK_EQ( t, sact, training::TrialGuardAction::HoldAbort );
        CHECK_EQ( t, stale_reason, static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
    }

    void check_t8_guard_suite( TestRun& t )
    {
        const biocore::Gen0SeedConfig gcfg {};
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( gcfg, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        const training::Lesson lesson = build_p4_lesson( t, seed_crc, sha );

        const std::string gname = "/light_ai_p4_guard_" + std::to_string( static_cast<long>( ::getpid() ) );
        TestGuardShmWriter writer( gname );
        CHECK( t, writer.create() );
        ::sys::GuardShmReader reader;
        CHECK( t, reader.open_ro( gname.c_str() ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const training::TrainingConfig cfg = make_p4_lesson_cfg();
        training::SessionGuardContext ctx {};

        check_t8_arming_wait( t, writer, reader, backend, cfg, ctx );
        check_t8_hold_before_reward( t, writer, seed_bytes, lesson, sha, cfg, backend, ctx );
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        check_t8_stale_heartbeat( t, writer, reader, backend, cfg );
    }

    void check_t11_ini_abort_windows( TestRun& t )
    {
        constexpr uint64_t limit_1000_mib = 1000uLL * 1024uLL * 1024uLL;
        constexpr uint64_t ceiling_1150_mib = 1150uLL * 1024uLL * 1024uLL;
        CHECK_EQ( t, training::kDefaultRssLimitBytes, limit_1000_mib );
        CHECK( t, training::kHardRssCeilingBytes < ceiling_1150_mib );

        const std::string cfg_dir = std::string( LIGHT_AI_TEST_DATA_DIR ) + "/../../config/training/";
        const std::array<const char*, 3> p02_inis { {
            "phase0_homeostasis.ini",
            "phase1_retina.ini",
            "phase2_curator.ini",
        } };
        for ( const char* const name : p02_inis )
        {
            training::TrainingConfig cfg {};
            CHECK( t, training::load_training_ini_file( cfg_dir + name, cfg ).ok() );
            CHECK_EQ( t, cfg.zero_hz_abort_sec, 0.5 );
            CHECK_EQ( t, cfg.high_hz_abort_sec, 0.5 );
            CHECK_EQ( t, cfg.rss_limit_bytes, limit_1000_mib );
        }

        const std::array<const char*, 9> all_inis { {
            "phase0_homeostasis.ini",
            "phase1_retina.ini",
            "phase2_curator.ini",
            "phase3a_ei_settle.ini",
            "phase3b_unimodal_sdr.ini",
            "phase4_crossmodal_sts_atl.ini",
            "phase5_pbwm_attention.ini",
            "phase6_voice_dialogue_curiosity.ini",
            "phase7_sleep_retention.ini",
        } };
        for ( const char* const name : all_inis )
        {
            std::ifstream ifs( cfg_dir + name );
            CHECK( t, ifs.good() );
            const std::string content( ( std::istreambuf_iterator<char>( ifs ) ), std::istreambuf_iterator<char>() );
            CHECK( t, content.find( "rss_limit_bytes = 1048576000" ) != std::string::npos );
        }

        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 20000u;  // 1.0 s bio-time
        cfg.zero_hz_abort_sec = 0.5;
        cfg.high_hz_abort_sec = 0.5;
        CHECK( t, training::validate_training_config( cfg ).ok() );

        training::TrainingConfig bad = cfg;
        bad.zero_hz_abort_sec = 1.0;
        CHECK_EQ( t, training::validate_training_config( bad ).code(), Errc::Invalid );
        bad = cfg;
        bad.high_hz_abort_sec = 1.5;
        CHECK_EQ( t, training::validate_training_config( bad ).code(), Errc::Invalid );
        bad = cfg;
        bad.rss_limit_bytes = ceiling_1150_mib;
        CHECK_EQ( t, training::validate_training_config( bad ).code(), Errc::Invalid );
    }

    void check_t12_cgroup_parser( TestRun& t )
    {
        const std::filesystem::path cg_dir =
            std::filesystem::temp_directory_path() / ( "aurora_p4_cg_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( cg_dir, ec );
        std::filesystem::create_directories( cg_dir / "fs/aurora/train.service", ec );
        std::filesystem::create_directories( cg_dir / "fs/badval", ec );
        std::ofstream( cg_dir / "proc_ok" ) << "0::/aurora/train.service\n";
        std::ofstream( cg_dir / "fs/aurora/train.service/memory.current" ) << "123456789\n";
        std::ofstream( cg_dir / "proc_root" ) << "0::/\n";
        std::ofstream( cg_dir / "fs/memory.current" ) << "42000\n";
        std::ofstream( cg_dir / "proc_trav" ) << "0::/../etc\n";
        std::ofstream( cg_dir / "proc_bad_val" ) << "0::/badval\n";
        std::ofstream( cg_dir / "fs/badval/memory.current" ) << "max\n";

        const std::string fs_root = ( cg_dir / "fs" ).string();
        uint64_t val = 0uLL;
        CHECK( t, training::read_cgroup_memory_bytes_from( ( cg_dir / "proc_ok" ).c_str(), fs_root.c_str(), val ) );
        CHECK_EQ( t, val, 123456789uLL );
        CHECK( t, training::read_cgroup_memory_bytes_from( ( cg_dir / "proc_root" ).c_str(), fs_root.c_str(), val ) );
        CHECK_EQ( t, val, 42000uLL );
        CHECK( t, !training::read_cgroup_memory_bytes_from( ( cg_dir / "proc_trav" ).c_str(), fs_root.c_str(), val ) );
        CHECK( t, !training::read_cgroup_memory_bytes_from( ( cg_dir / "proc_bad_val" ).c_str(), fs_root.c_str(), val ) );
        CHECK( t, !training::read_cgroup_memory_bytes_from( ( cg_dir / "missing" ).c_str(), fs_root.c_str(), val ) );

        uint64_t rss_bytes = 0uLL;
        CHECK( t, training::read_process_rss_bytes( rss_bytes ) );
        CHECK( t, rss_bytes > 0uLL );
        uint64_t injected = 0uLL;
        CHECK( t, training::call_effective_memory_reader( &fake_p4_mem_ok, nullptr, injected ) );
        CHECK_EQ( t, injected, 64uLL * 1024uLL * 1024uLL );

        std::filesystem::remove_all( cg_dir, ec );
    }

    struct ArmingObserver
    {
        bool seen_arming_snap = false;
        bool seen_bad_state_during_arming = false;
        bool seen_running_snap = false;
        std::atomic<bool>* transitioned = nullptr;
    };

    void b1_arming_publish_hook( const ipc::TelemetrySnapshotShm& snap, void* const ctx_void ) noexcept
    {
        auto* const obs = static_cast<ArmingObserver*>( ctx_void );
        if ( obs == nullptr )
        {
            return;
        }
        if ( ( obs->transitioned != nullptr ) && !obs->transitioned->load( std::memory_order_acquire ) )
        {
            obs->seen_arming_snap = true;
            if ( ( snap.train_state != training::kTrainStateNone ) || ( snap.safe_hold_reason != 0u ) )
            {
                obs->seen_bad_state_during_arming = true;
            }
        }
        if ( snap.train_state == training::kTrainStateRunning )
        {
            obs->seen_running_snap = true;
        }
    }

    // B1 regression: during GuardState::Arming and in initial snapshot before arming completes,
    // harness MUST publish train_state == 0 (None) and safe_hold_reason == 0, never Hold (2).
    void check_b1_arming_state_none( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const std::string guard_name = "/light_ai_test_b1_guard_" + std::to_string( ::getpid() );
        TestGuardShmWriter writer( guard_name );
        CHECK( t, writer.create() );
        writer.write_state( ipc::GuardState::Arming, 0u, 901uLL, training::guard_detail::read_monotonic_ns() );

        ::sys::GuardShmReader reader;
        CHECK( t, reader.open_ro( guard_name.c_str() ).ok() );
        const training::TrainingConfig cfg = make_p4_lesson_cfg();
        training::SessionGuardContext ctx {};
        training::init_session_guard_context( nullptr, &reader, nullptr, backend, cfg, 0uLL, 1uLL, true, ctx );
        ctx.arming_max_wait_ms = 2000u;
        ctx.arming_poll_ms = 5u;

        std::atomic<bool> transitioned { false };
        ArmingObserver obs { false, false, false, &transitioned };
        ctx.on_publish = &b1_arming_publish_hook;
        ctx.on_publish_ctx = &obs;

        training::publish_training_telemetry( ctx, true );
        CHECK_EQ( t, ctx.last_snapshot.train_state, training::kTrainStateNone );
        CHECK_EQ( t, ctx.last_snapshot.safe_hold_reason, 0u );

        std::thread arm_thr( [&writer, &transitioned]() {
            std::this_thread::sleep_for( std::chrono::milliseconds( 35 ) );
            transitioned.store( true, std::memory_order_release );
            writer.write_state( ipc::GuardState::Run, 0u, 901uLL, training::guard_detail::read_monotonic_ns() );
        } );
        CHECK( t, training::wait_for_guard_armed( ctx ).ok() );
        arm_thr.join();

        CHECK( t, obs.seen_arming_snap );
        CHECK( t, !obs.seen_bad_state_during_arming );
        CHECK( t, obs.seen_running_snap );
        CHECK_EQ( t, ctx.last_snapshot.train_state, training::kTrainStateRunning );
        CHECK_EQ( t, ctx.last_snapshot.safe_hold_reason, 0u );
    }

    struct DoneOrderObserver
    {
        std::filesystem::path expected_candidate;
        bool seen_done = false;
        bool candidate_existed_at_done = false;
        uint32_t post_step_running_snaps = 0u;
    };

    void b2_done_order_hook( const ipc::TelemetrySnapshotShm& snap, void* const ctx_void ) noexcept
    {
        auto* const obs = static_cast<DoneOrderObserver*>( ctx_void );
        if ( obs == nullptr )
        {
            return;
        }
        if ( snap.train_state == training::kTrainStateRunning )
        {
            ++obs->post_step_running_snaps;
        }
        if ( snap.train_state == training::kTrainStateDone )
        {
            obs->seen_done = true;
            std::error_code ec;
            obs->candidate_existed_at_done = std::filesystem::exists( obs->expected_candidate, ec );
        }
    }

    // B2 & B3 regression: train_state == 3 (Done) MUST be published strictly AFTER candidate file
    // exists on disk and audit sink is closed; bounded finalize wait runs ONLY when guard is open.
    void check_b2_b3_done_order_and_post_step( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / ( "aurora_p4_b2_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        std::filesystem::create_directories( tmp_dir, ec );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 3200u;
        cfg.window_steps = 80u;
        cfg.zero_hz_abort_sec = 0.12;
        cfg.high_hz_abort_sec = 0.12;
        cfg.run_sleep_cycles = 1u;
        cfg.memory_reader = &fake_p4_mem_ok;
        cfg.step_duration_ms_fn = &fake_p4_step_ms_steady;

        training::SessionGuardContext ctx {};
        training::init_session_guard_context( nullptr, nullptr, nullptr, backend, cfg, 0uLL, 0uLL, false, ctx );
        ctx.finalize_guard_wait_ms = 40u;

        const std::filesystem::path exp_cand = tmp_dir / training::build_phase0_candidate_filename( 1uLL );
        DoneOrderObserver obs { exp_cand, false, false, 0u };
        ctx.on_publish = &b2_done_order_hook;
        ctx.on_publish_ctx = &obs;

        const training::TrialStepHook hook = training::make_session_step_hook( ctx, ctx );
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink audit_sink;
        const std::string aud_path = ( tmp_dir / "b2_audit.bin" ).string();
        uint64_t lseq = 0uLL;
        uint32_t lcrc = 0u;
        CHECK( t, audit_sink.open( aud_path, lseq, lcrc ).ok() );

        training::TrainingSummary summary {};
        CHECK( t, training::run_training_session( cfg, backend, &audit_log, summary, 0uLL, &hook ).ok() );
        CHECK( t, ctx.in_post_step );
        const uint64_t pubs_before_export = ctx.publish_count;

        std::string cand_path;
        const std::string seed_sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const Status fst = training::export_phase0_candidate_and_finalize(
            tmp_dir.string(), aud_path, cfg, 0uLL, backend, &audit_log, &audit_sink, audit_log, audit_sink,
            ctx, &hook, cand_path, seed_sha, seed_crc );
        CHECK( t, fst.ok() );
        CHECK( t, obs.seen_done );
        CHECK( t, obs.candidate_existed_at_done );
        CHECK( t, ctx.publish_count > ( pubs_before_export + 3uLL ) );
        CHECK( t, obs.post_step_running_snaps >= 4u );
        const uint64_t nw0_ns = training::guard_detail::read_monotonic_ns();
        training::finalize_session_telemetry( ctx, true );
        const uint64_t nw1_ns = training::guard_detail::read_monotonic_ns();
        CHECK( t, ( nw1_ns - nw0_ns ) < 25000000uLL );

        const std::string guard_name = "/light_ai_test_b2_guard_" + std::to_string( ::getpid() );
        TestGuardShmWriter writer( guard_name );
        CHECK( t, writer.create() );
        writer.write_state( ipc::GuardState::Run, 0u, 902uLL, training::guard_detail::read_monotonic_ns() );
        ::sys::GuardShmReader reader;
        CHECK( t, reader.open_ro( guard_name.c_str() ).ok() );
        ctx.guard_reader = &reader;
        ctx.finalize_guard_wait_ms = 30u;
        const uint64_t w0_ns = training::guard_detail::read_monotonic_ns();
        training::finalize_session_telemetry( ctx, true );
        const uint64_t w1_ns = training::guard_detail::read_monotonic_ns();
        CHECK( t, ( w1_ns - w0_ns ) >= 25000000uLL );

        std::filesystem::remove_all( tmp_dir, ec );
    }

    // B4 regression: guard is mandatory for ALL Phase 1 & 2 modes (lesson, shuffled, zero, gate0, eval).
    void check_b4_guard_required_all_modes( TestRun& t )
    {
        CHECK( t, training::mode_requires_guard( training::TrialMode::Lesson ) );
        CHECK( t, training::mode_requires_guard( training::TrialMode::Shuffled ) );
        CHECK( t, training::mode_requires_guard( training::TrialMode::Zero ) );
        CHECK( t, training::mode_requires_guard( training::TrialMode::Gate0 ) );
        CHECK( t, training::mode_requires_guard( training::TrialMode::Eval ) );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const training::TrainingConfig cfg = make_p4_lesson_cfg();

        const std::array<training::TrialMode, 3> ctrl_modes {
            training::TrialMode::Zero,
            training::TrialMode::Gate0,
            training::TrialMode::Eval,
        };
        for ( const training::TrialMode mode : ctrl_modes )
        {
            training::SessionGuardContext ctx {};
            training::init_session_guard_context(
                nullptr, nullptr, nullptr, backend, cfg, 0uLL, 1uLL, training::mode_requires_guard( mode ), ctx );
            const Status wst = training::wait_for_guard_armed( ctx );
            CHECK_EQ( t, wst.code(), Errc::BlowUpDetected );
            CHECK( t, ctx.guard_latched );
            CHECK_EQ( t, ctx.safe_hold_reason, static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
        }
    }

    struct CountingMemReaderCtx
    {
        uint64_t bytes_to_return = 0uLL;
        bool should_succeed = true;
        mutable uint32_t calls = 0u;
    };

    bool counting_mem_reader_fn( uint64_t& out_bytes, const void* const ctx_void ) noexcept
    {
        const auto* const ctx = static_cast<const CountingMemReaderCtx*>( ctx_void );
        if ( ctx == nullptr )
        {
            return false;
        }
        ++ctx->calls;
        if ( !ctx->should_succeed )
        {
            return false;
        }
        out_bytes = ctx->bytes_to_return;
        return true;
    }

    // B5 regression: injectable memory_reader decouples tests from host cgroup while preserving
    // fail-closed RssLimit abort on read error in both Phase 0 and Lesson sessions.
    void check_b5_injectable_memory_reader( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const CountingMemReaderCtx ok_ctx { 98765432uLL, true, 0u };
        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 3200u;
        cfg.window_steps = 80u;
        cfg.zero_hz_abort_sec = 0.12;
        cfg.high_hz_abort_sec = 0.12;
        cfg.run_sleep_cycles = 1u;
        cfg.memory_reader = &counting_mem_reader_fn;
        cfg.memory_reader_ctx = &ok_ctx;
        cfg.step_duration_ms_fn = &fake_p4_step_ms_steady;

        training::SessionGuardContext gctx {};
        training::init_session_guard_context( nullptr, nullptr, nullptr, backend, cfg, 0uLL, 0uLL, false, gctx );
        training::publish_training_telemetry( gctx, true );
        CHECK_EQ( t, gctx.last_snapshot.cgroup_mem_kib, static_cast<uint32_t>( 98765432uLL / 1024uLL ) );

        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        CHECK( t, training::run_training_session( cfg, backend, &audit_log, summary, 0uLL ).ok() );
        CHECK( t, ok_ctx.calls >= 2u );

        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );
        const CountingMemReaderCtx fail_ctx { 0uLL, false, 0u };
        cfg.memory_reader_ctx = &fail_ctx;
        training::TrainingSummary fail_sum {};
        const Status fst = training::run_training_session( cfg, backend, &audit_log, fail_sum, 0uLL );
        CHECK_EQ( t, fst.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, fail_sum.abort_reason, training::AbortReason::RssLimit );
        CHECK( t, fail_ctx.calls >= 1u );
    }

    struct Phase0SleepStopCtx
    {
        uint32_t post_step_calls = 0u;
        uint32_t trigger_after_post_steps = 0u;
        bool stop_now = false;
    };

    bool phase0_sleep_should_stop( const void* const ctx_void ) noexcept
    {
        const auto* const ctx = static_cast<const Phase0SleepStopCtx*>( ctx_void );
        return ( ctx != nullptr ) && ctx->stop_now;
    }

    void phase0_sleep_post_step( void* const ctx_void ) noexcept
    {
        auto* const ctx = static_cast<Phase0SleepStopCtx*>( ctx_void );
        if ( ctx == nullptr )
        {
            return;
        }
        ++ctx->post_step_calls;
        if ( ctx->post_step_calls >= ctx->trigger_after_post_steps )
        {
            ctx->stop_now = true;
        }
    }

    // Entry 067 #1: signal stop during Phase 0 sleep and before candidate export must not be lost.
    void check_entry067_phase0_sleep_and_export_signal_stop( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const CountingMemReaderCtx ok_ctx { 64uLL * 1024uLL * 1024uLL, true, 0u };
        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 3200u;
        cfg.window_steps = 80u;
        cfg.zero_hz_abort_sec = 0.12;
        cfg.high_hz_abort_sec = 0.12;
        cfg.run_sleep_cycles = 2u;
        cfg.memory_reader = &counting_mem_reader_fn;
        cfg.memory_reader_ctx = &ok_ctx;
        cfg.step_duration_ms_fn = &fake_p4_step_ms_steady;

        // Post-step hook fires: after step loop (1), before sleep loop (2), start of cycle 0 (3),
        // end of cycle 0 (4). Triggering stop at post-step 4 stops during sleep cycle 0.
        Phase0SleepStopCtx stop_ctx { 0u, 4u, false };
        const training::TrialStepHook hook { &phase0_sleep_should_stop, &stop_ctx, nullptr, nullptr,
                                             &stop_ctx, &phase0_sleep_post_step };
        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        const Status rst = training::run_training_session( cfg, backend, &audit_log, summary, 0uLL, &hook );
        CHECK_EQ( t, rst.code(), Errc::Lost );
        CHECK( t, summary.signal_stopped );
        CHECK_EQ( t, summary.sleep_cycles_completed, 1u );
    }

    // Entry 067 #1b: signal stop raised right before Phase 0 candidate export refuses to write candidate.
    void check_entry067_phase0_pre_export_signal_stop( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const training::TrainingConfig cfg {};
        core::AuditLog audit_log;
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e067_p0sig_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        const std::string audit_path = ( tmp_dir / "audit.bin" ).string();
        light_ai::platform::AuditFileSink sink;
        uint64_t last_seq = 0uLL;
        uint32_t last_crc = 0u;
        CHECK( t, sink.open( audit_path, last_seq, last_crc ).ok() );
        training::SessionGuardContext gctx {};
        training::init_session_guard_context( nullptr, nullptr, nullptr, backend, cfg, 0uLL, 0uLL, false, gctx );
        Phase0SleepStopCtx pre_exp_ctx { 0u, 0u, true };
        const training::TrialStepHook pre_exp_hook { &phase0_sleep_should_stop, &pre_exp_ctx, nullptr, nullptr,
                                                     nullptr, nullptr };
        std::string cand_path;
        const std::string seed_sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const Status est = training::export_phase0_candidate_and_finalize(
            tmp_dir.string(), audit_path, cfg, 0uLL, backend, &audit_log, &sink, audit_log, sink, gctx,
            &pre_exp_hook, cand_path, seed_sha, seed_crc );
        CHECK_EQ( t, est.code(), Errc::Lost );
        CHECK( t, cand_path.empty() );
        CHECK( t, !std::filesystem::exists( tmp_dir / training::build_phase0_candidate_filename( 1uLL ) ) );
        std::filesystem::remove_all( tmp_dir, ec );
    }

    Status failing_dir_fsync_fn( const std::string& ) noexcept
    {
        return make_status( Errc::Failed, "injected parent dir fsync failure" );
    }

    // Entry 067 #2: candidate file must be unlinked from disk if parent directory fsync fails.
    void check_entry067_candidate_unlinked_on_dir_fsync_fail( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e067_fsync_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        const std::array<uint8_t, 16> payload { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u };
        const std::string fname = "candidate_phase1_lesson_seq1_gen2.bion";
        std::string out_path;
        const Status st = training::write_candidate_atomic(
            tmp_dir.string(), fname, payload.data(), payload.size(), out_path, &failing_dir_fsync_fn );
        CHECK( t, !st.ok() );
        CHECK( t, out_path.empty() );
        CHECK( t, !std::filesystem::exists( tmp_dir / fname ) );
        std::filesystem::remove_all( tmp_dir, ec );
    }

    // Entry 067 #3: post-sleep lesson weight drift exceeding 0.05 (T15) aborts with exit 15 and no candidate.
    void check_entry067_post_sleep_lesson_weight_drift_cap( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e067_drift_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        training::LessonHarnessRequest req {};
        req.cfg.phase = 1u;
        req.cfg.da_stdp_gate = 1u;
        req.cfg.run_sleep_cycles = 1u;
        req.cfg.target_ticks = 2000u;
        req.cfg.window_steps = 200u;
        req.cfg.zero_hz_abort_sec = 0.5;
        req.cfg.high_hz_abort_sec = 0.5;
        req.mode = training::TrialMode::Lesson;
        req.base_generation_id = 5uLL;
        req.candidate_dir = tmp_dir.string();

        training::Lesson lesson {};
        lesson.header.lesson_seq = 9uLL;
        lesson.header.phase = 1u;

        std::vector<double> shifted_start_w_curr;
        training::snapshot_active_w_curr( backend, shifted_start_w_curr );
        CHECK( t, !shifted_start_w_curr.empty() );
        shifted_start_w_curr[0u] += 0.06;

        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink sink;
        uint64_t last_seq = 0uLL;
        uint32_t last_crc = 0u;
        CHECK( t, sink.open( ( tmp_dir / "audit.bin" ).string(), last_seq, last_crc ).ok() );
        training::LessonHarnessResult res {};
        const Status st = training::io_detail::finalize_lesson_learning_session(
            req, lesson, shifted_start_w_curr, backend, &audit_log, &sink, nullptr, res );
        CHECK_EQ( t, st.code(), Errc::BlowUpDetected );
        CHECK_EQ( t, res.exit_code, training::kTrialExitWeightDriftExceeded );
        CHECK_EQ( t, res.trial_summary.outcome, training::TrialSessionStatus::WeightDriftExceeded );
        CHECK( t, !res.candidate_written );
        CHECK( t, res.trial_summary.max_abs_weight_drift > training::kHardSessionWeightDriftCap );
        const std::string expected_name =
            training::build_lesson_candidate_filename( 1u, training::TrialMode::Lesson, 9uLL, 6uLL );
        CHECK( t, !std::filesystem::exists( tmp_dir / expected_name ) );
        (void) sink.close();
        std::filesystem::remove_all( tmp_dir, ec );
    }

    int failing_unlink_fn( const char* ) noexcept
    {
        errno = EACCES;
        return -1;
    }

    // Entry 075 N4: if unlink(dst_path) fails after dir fsync failure, status reports leftover path in out_path.
    void check_entry075_n4_candidate_leftover_reported( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e075_n4_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        const std::array<uint8_t, 8> payload { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u };
        const std::string fname = "candidate_phase1_lesson_seq1_gen9.bion";
        const std::string expected_dst = ( tmp_dir / fname ).string();
        std::string out_path;
        const Status st = training::write_candidate_atomic( tmp_dir.string(), fname, payload.data(), payload.size(),
                                                            out_path, &failing_dir_fsync_fn, &failing_unlink_fn );
        CHECK( t, !st.ok() );
        CHECK( t, std::filesystem::exists( tmp_dir / fname ) );
        CHECK_EQ( t, out_path, expected_dst );
        CHECK( t, std::string_view( st.what() ).find( "remains" ) != std::string_view::npos );
        ::unlink( expected_dst.c_str() );
        std::filesystem::remove_all( tmp_dir, ec );
    }

    // Entry 075 N5: --check-lesson must not emit LESSON_OK when stim_ticks > resp_end.
    void check_entry075_n5_check_lesson_rejects_stim_gt_resp_end( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e075_n5_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        std::string body;
        body += "H,format,1\nH,lesson_seq,1\nH,phase,1\nH,base_generation,0\n";
        body += "H,base_sha256,0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n";
        body += "H,base_crc32c,e3069283\nH,seed,7\nH,da_abs_q16,3276\nH,margin_spikes,3\n";
        body += "H,stim_ticks,3010\nH,resp_begin,1000\nH,resp_end,3000\nH,trial_ticks,10500\n";
        body += "R,0,4\nR,0,5\nR,1,20\nR,1,21\nP,0,0,12\nT,0,0,0\n";
        const uint32_t crc = core::crc32c( body.data(), body.size() );
        std::size_t lines = 0u;
        for ( const char c : body )
        {
            if ( c == '\n' )
            {
                ++lines;
            }
        }
        std::array<char, 32> foot {};
        std::snprintf( foot.data(), foot.size(), "E,%zu,%08x\n", lines, crc );
        const std::string full = body + std::string( foot.data() );

        const std::filesystem::path lpath = tmp_dir / "bad_stim.lesson";
        {
            std::ofstream ofs( lpath, std::ios::binary | std::ios::trunc );
            ofs.write( full.data(), static_cast<std::streamsize>( full.size() ) );
        }
        std::string out_line;
        const Status st = training::check_lesson_file( lpath.string(), out_line );
        CHECK( t, !st.ok() );
        CHECK( t, out_line.rfind( "LESSON_OK", 0u ) != 0u );
        std::filesystem::remove_all( tmp_dir, ec );
    }

    // Entry 075 N6: audit journal saturates steps_executed to 0xFFFF instead of wrapping via & 0xFFFF.
    void check_entry075_n6_audit_steps_saturate( TestRun& t )
    {
        core::AuditLog audit_log;
        training::PerTrialAuditCtx ctx {};
        ctx.audit_log = &audit_log;
        ctx.lesson_seq = 7uLL;

        const std::array<uint32_t, 4> inputs { 42u, 65535u, 65536u, 70000u };
        const std::array<uint32_t, 4> expected { 42u, 65535u, 65535u, 65535u };
        for ( std::size_t i = 0u; i < inputs.size(); ++i )
        {
            training::TrialResult tr {};
            tr.trial_index = static_cast<uint32_t>( i );
            tr.response_kind = training::TrialResponseKind::Correct;
            tr.steps_executed = inputs[i];
            CHECK( t, training::per_trial_audit_callback( tr, &ctx ).ok() );
        }
        std::vector<core::AuditRecord> recs;
        const auto collect_fn = []( void* const vctx, const core::AuditRecord& rec ) noexcept -> Status
        {
            static_cast<std::vector<core::AuditRecord>*>( vctx )->push_back( rec );
            return {};
        };
        CHECK( t, audit_log.flush( collect_fn, &recs ).ok() );
        CHECK_EQ( t, recs.size(), 4u );
        for ( std::size_t i = 0u; i < 4u; ++i )
        {
            CHECK_EQ( t, recs[i].payload_c & 0xFFu, static_cast<uint32_t>( training::TrialResponseKind::Correct ) );
            CHECK_EQ( t, ( recs[i].payload_c >> 8u ) & 0xFFFFu, expected[i] );
        }
    }
    // Entry 077 N4 fix1 (a): warning formatter includes exact leftover candidate/card paths and do-not-use text.
    void check_entry077_n4_leftover_warning_formatter( TestRun& t )
    {
        CHECK( t, training::format_leftover_artifact_warnings( "", "" ).empty() );
        const std::string cand_only = training::format_leftover_artifact_warnings( "/tmp/c1.bion", "" );
        CHECK( t, cand_only.find( "/tmp/c1.bion" ) != std::string::npos );
        CHECK( t, cand_only.find( "do not use as a candidate" ) != std::string::npos );
        const std::string card_only = training::format_leftover_artifact_warnings( "", "/tmp/c1.bion.card" );
        CHECK( t, card_only.find( "/tmp/c1.bion.card" ) != std::string::npos );
        CHECK( t, card_only.find( "do not use as a candidate" ) != std::string::npos );
        const std::string both = training::format_leftover_artifact_warnings( "/tmp/c1.bion", "/tmp/c1.bion.card" );
        CHECK( t, both.find( "/tmp/c1.bion" ) != std::string::npos );
        CHECK( t, both.find( "/tmp/c1.bion.card" ) != std::string::npos );
    }

    // Entry 077 N4 fix1 (b): Phase 0 card error + failed candidate unlink preserves cand_path for stderr warning.
    void check_entry077_n4_phase0_card_error_unlink( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e077_p0_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        training::TrainingConfig p0_cfg {};
        p0_cfg.phase = 0u;
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink audit_sink;
        training::SessionGuardContext guard_ctx {};
        std::string cand_path;
        std::string card_path;
        const Status st = training::export_phase0_candidate_and_finalize(
            tmp_dir.string(), "", p0_cfg, 0uLL, backend, nullptr, nullptr, audit_log, audit_sink, guard_ctx, nullptr,
            cand_path, "bad_sha", 0u, &card_path, &failing_unlink_fn );
        CHECK( t, !st.ok() );
        CHECK( t, !cand_path.empty() );
        CHECK( t, std::filesystem::exists( cand_path ) );
        const std::string warn = training::format_leftover_artifact_warnings( cand_path, card_path );
        CHECK( t, warn.find( cand_path ) != std::string::npos );
        CHECK( t, warn.find( "do not use as a candidate" ) != std::string::npos );
        ::unlink( cand_path.c_str() );
        std::filesystem::remove_all( tmp_dir, ec );
    }

    // Entry 077 N4 fix1 (c): Lesson card error + failed candidate unlink preserves res.candidate_path.
    void check_entry077_n4_lesson_card_error_unlink( TestRun& t )
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() /
            ( "light_ai_e077_les_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( tmp_dir, ec );
        CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg.phase = 1u;
        req.cfg.da_stdp_gate = 1u;
        req.cfg.run_sleep_cycles = 0u;
        req.cfg.target_ticks = 2000u;
        req.cfg.window_steps = 200u;
        req.cfg.zero_hz_abort_sec = 0.5;
        req.cfg.high_hz_abort_sec = 0.5;
        req.mode = training::TrialMode::Lesson;
        req.base_generation_id = 3uLL;
        req.candidate_dir = tmp_dir.string();
        req.lesson_sha256 = "not_valid_hex";
        training::Lesson lesson {};
        lesson.header.lesson_seq = 2uLL;
        lesson.header.phase = 1u;
        std::vector<double> start_w;
        training::snapshot_active_w_curr( backend, start_w );
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink audit_sink;
        uint64_t last_seq = 0uLL;
        uint32_t last_crc = 0u;
        CHECK( t, audit_sink.open( ( tmp_dir / "audit_e077.bin" ).string(), last_seq, last_crc ).ok() );
        training::LessonHarnessResult lres {};
        const Status lst = training::io_detail::finalize_lesson_learning_session(
            req, lesson, start_w, backend, &audit_log, &audit_sink, nullptr, lres, &failing_unlink_fn );
        CHECK( t, !lst.ok() );
        CHECK( t, !lres.candidate_written );
        CHECK( t, !lres.candidate_path.empty() );
        CHECK( t, std::filesystem::exists( lres.candidate_path ) );
        const std::string warn =
            training::format_leftover_artifact_warnings( lres.candidate_path, lres.session_card_path );
        CHECK( t, warn.find( lres.candidate_path ) != std::string::npos );
        CHECK( t, warn.find( "do not use as a candidate" ) != std::string::npos );
        ::unlink( lres.candidate_path.c_str() );
        static_cast<void>( audit_sink.close() );
        std::filesystem::remove_all( tmp_dir, ec );
    }

    struct PostStepFlipGuardCtx
    {
        training::SessionGuardContext* guard_ctx = nullptr;
        TestGuardShmWriter* writer = nullptr;
        uint32_t post_calls = 0u;
        uint32_t flip_on_post_call = 1u;
        bool flip_to_stale = false;
        uint32_t guard_calls = 0u;
        uint32_t observe_calls = 0u;
    };

    bool post_flip_stop_cb( const void* const ctx_void ) noexcept
    {
        const auto* const fc = static_cast<const PostStepFlipGuardCtx*>( ctx_void );
        return ( fc != nullptr ) && ( fc->guard_ctx != nullptr ) &&
               training::session_guard_stop_cb( fc->guard_ctx );
    }

    training::TrialGuardAction post_flip_guard_cb( void* const ctx_void, uint32_t& out_reason ) noexcept
    {
        auto* const fc = static_cast<PostStepFlipGuardCtx*>( ctx_void );
        if ( ( fc == nullptr ) || ( fc->guard_ctx == nullptr ) )
        {
            out_reason = 0u;
            return training::TrialGuardAction::Continue;
        }
        ++fc->guard_calls;
        return training::session_pre_step_guard_cb( fc->guard_ctx, out_reason );
    }

    void post_flip_observe_cb( const training::TrialStepTelemetry& obs, void* const ctx_void ) noexcept
    {
        auto* const fc = static_cast<PostStepFlipGuardCtx*>( ctx_void );
        if ( ( fc != nullptr ) && ( fc->guard_ctx != nullptr ) )
        {
            ++fc->observe_calls;
            training::session_step_observe_cb( obs, fc->guard_ctx );
        }
    }

    void post_flip_post_step_cb( void* const ctx_void ) noexcept
    {
        auto* const fc = static_cast<PostStepFlipGuardCtx*>( ctx_void );
        if ( ( fc == nullptr ) || ( fc->guard_ctx == nullptr ) )
        {
            return;
        }
        ++fc->post_calls;
        if ( ( fc->writer != nullptr ) && ( fc->post_calls == fc->flip_on_post_call ) )
        {
            const uint64_t now_ns = training::guard_detail::read_monotonic_ns();
            if ( fc->flip_to_stale )
            {
                const uint64_t stale_ns = ( now_ns > 5000000000uLL ) ? ( now_ns - 5000000000uLL ) : 1uLL;
                fc->writer->write_state( ipc::GuardState::Run, 0u, 101uLL, stale_ns );
            }
            if ( !fc->flip_to_stale )
            {
                fc->writer->write_state( ipc::GuardState::Stop,
                                         static_cast<uint32_t>( ipc::GuardStopReason::OperatorCommand ), 101uLL, now_ns );
            }
        }
        training::session_post_step_cb( fc->guard_ctx );
    }

    // B1 (job 233): Phase 0 Stop during sleep must abort, roll back, publish Hold (never Done), and not write candidate.
    void check_b1_phase0_stop_during_sleep( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const std::string gname = "/aurora_b1_p0_slp_" + std::to_string( static_cast<long>( ::getpid() ) );
        TestGuardShmWriter writer( gname );
        CHECK( t, writer.create() );
        writer.write_state( ipc::GuardState::Run, 0u, 101uLL, training::guard_detail::read_monotonic_ns() );
        ::sys::GuardShmReader reader;
        CHECK( t, reader.open_ro( gname.c_str() ).ok() );

        const CountingMemReaderCtx ok_ctx { 64uLL * 1024uLL * 1024uLL, true, 0u };
        training::TrainingConfig cfg {};
        cfg.phase = 0u;
        cfg.target_ticks = 3200u;
        cfg.window_steps = 80u;
        cfg.zero_hz_abort_sec = 0.12;
        cfg.high_hz_abort_sec = 0.12;
        cfg.run_sleep_cycles = 2u;
        cfg.memory_reader = &counting_mem_reader_fn;
        cfg.memory_reader_ctx = &ok_ctx;
        cfg.step_duration_ms_fn = &fake_p4_step_ms_steady;
        training::SessionGuardContext guard_ctx {};
        training::init_session_guard_context( nullptr, &reader, nullptr, backend, cfg, 1uLL, 0uLL, true, guard_ctx );
        guard_ctx.finalize_guard_wait_ms = 0u;

        // Flip guard to Stop inside sleep cycle 0 (post_step fires after loop, after gates, and during sleep phases).
        PostStepFlipGuardCtx fctx { &guard_ctx, &writer, 0u, 3u, false, 0u, 0u };
        const training::TrialStepHook hook {
            &post_flip_stop_cb, &fctx, &post_flip_guard_cb, &post_flip_observe_cb, &fctx, &post_flip_post_step_cb,
        };

        core::AuditLog audit_log;
        training::TrainingSummary summary {};
        const Status st = training::run_training_session( cfg, backend, &audit_log, summary, 1uLL, &hook );
        training::finalize_session_telemetry( guard_ctx, st.ok() );
        CHECK( t, !st.ok() );
        CHECK( t, fctx.guard_calls >= 1u );
        CHECK( t, fctx.observe_calls >= 1u );
        CHECK_EQ( t, summary.abort_reason, training::AbortReason::GuardSafeHold );
        CHECK( t, summary.rolled_back );
        CHECK( t, guard_ctx.guard_latched );
        CHECK_EQ( t, guard_ctx.last_snapshot.train_state, training::kTrainStateHold );
        CHECK( t, guard_ctx.last_snapshot.train_state != training::kTrainStateDone );
    }

    // B1 (job 233): Phase 0 Stop and stale heartbeat before export must refuse candidate and publish Hold (never Done).
    void check_b1_phase0_stop_and_stale_before_export( TestRun& t )
    {
        for ( int mode_idx = 0; mode_idx < 2; ++mode_idx )
        {
            const bool stale_mode = ( mode_idx == 1 );
            const std::filesystem::path tmp_dir =
                std::filesystem::temp_directory_path() /
                ( "light_ai_b1_p0_exp_" + std::to_string( mode_idx ) + "_" + std::to_string( static_cast<long>( ::getpid() ) ) );
            std::error_code ec;
            std::filesystem::remove_all( tmp_dir, ec );
            CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

            std::vector<uint8_t> seed_bytes;
            biocore::Gen0SeedResult gres {};
            CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
            biocore::CpuNeonFp64Backend backend;
            CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

            const std::string gname =
                "/aurora_b1_p0_exp_" + std::to_string( mode_idx ) + "_" + std::to_string( static_cast<long>( ::getpid() ) );
            TestGuardShmWriter writer( gname );
            CHECK( t, writer.create() );
            const uint64_t now_ns = training::guard_detail::read_monotonic_ns();
            if ( stale_mode )
            {
                const uint64_t stale_ns = ( now_ns > 5000000000uLL ) ? ( now_ns - 5000000000uLL ) : 1uLL;
                writer.write_state( ipc::GuardState::Run, 0u, 102uLL, stale_ns );
            }
            if ( !stale_mode )
            {
                writer.write_state( ipc::GuardState::Stop,
                                    static_cast<uint32_t>( ipc::GuardStopReason::OperatorCommand ), 102uLL, now_ns );
            }
            ::sys::GuardShmReader reader;
            CHECK( t, reader.open_ro( gname.c_str() ).ok() );

            training::TrainingConfig cfg {};
            cfg.phase = 0u;
            training::SessionGuardContext guard_ctx {};
            training::init_session_guard_context( nullptr, &reader, nullptr, backend, cfg, 1uLL, 0uLL, true, guard_ctx );
            guard_ctx.finalize_guard_wait_ms = 0u;
            const training::TrialStepHook hook = training::make_session_step_hook( guard_ctx, guard_ctx );

            core::AuditLog audit_log;
            light_ai::platform::AuditFileSink audit_sink;
            uint64_t lseq = 0uLL;
            uint32_t lcrc = 0u;
            const std::string audit_path = ( tmp_dir / "audit.bin" ).string();
            CHECK( t, audit_sink.open( audit_path, lseq, lcrc ).ok() );

            std::string cand_path;
            std::string card_path;
            const std::string base_sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
            const Status st = training::export_phase0_candidate_and_finalize(
                tmp_dir.string(), audit_path, cfg, 1uLL, backend, &audit_log, &audit_sink, audit_log, audit_sink,
                guard_ctx, &hook, cand_path, base_sha, 0u, &card_path );
            CHECK( t, !st.ok() );
            CHECK( t, cand_path.empty() );
            CHECK( t, card_path.empty() );
            CHECK( t, !std::filesystem::exists( tmp_dir / training::build_phase0_candidate_filename( 2uLL ) ) );
            CHECK( t, guard_ctx.guard_latched );
            CHECK_EQ( t, guard_ctx.last_snapshot.train_state, training::kTrainStateHold );
            CHECK( t, guard_ctx.last_snapshot.train_state != training::kTrainStateDone );
            std::filesystem::remove_all( tmp_dir, ec );
        }
    }

    // B1 (job 233): Lesson Stop during sleep & Stop/stale before export must refuse candidate, return exit 12, and never publish Done.
    void check_b1_lesson_stop_during_sleep_and_export( TestRun& t )
    {
        for ( int case_idx = 0; case_idx < 3; ++case_idx )
        {
            // case 0: Stop during sleep (run_sleep_cycles=2, flip on post_step #2)
            // case 1: Stop right before export (run_sleep_cycles=0, flip before finalize)
            // case 2: Stale heartbeat right before export (run_sleep_cycles=0)
            const std::filesystem::path tmp_dir =
                std::filesystem::temp_directory_path() /
                ( "light_ai_b1_les_" + std::to_string( case_idx ) + "_" + std::to_string( static_cast<long>( ::getpid() ) ) );
            std::error_code ec;
            std::filesystem::remove_all( tmp_dir, ec );
            CHECK( t, std::filesystem::create_directories( tmp_dir, ec ) );

            std::vector<uint8_t> seed_bytes;
            biocore::Gen0SeedResult gres {};
            CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
            biocore::CpuNeonFp64Backend backend;
            CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

            const std::string gname =
                "/aurora_b1_les_" + std::to_string( case_idx ) + "_" + std::to_string( static_cast<long>( ::getpid() ) );
            TestGuardShmWriter writer( gname );
            CHECK( t, writer.create() );
            const uint64_t now_ns = training::guard_detail::read_monotonic_ns();
            if ( case_idx == 0 )
            {
                writer.write_state( ipc::GuardState::Run, 0u, 103uLL, now_ns );
            }
            if ( case_idx == 1 )
            {
                writer.write_state( ipc::GuardState::Stop,
                                    static_cast<uint32_t>( ipc::GuardStopReason::OperatorCommand ), 103uLL, now_ns );
            }
            if ( case_idx == 2 )
            {
                const uint64_t stale_ns = ( now_ns > 5000000000uLL ) ? ( now_ns - 5000000000uLL ) : 1uLL;
                writer.write_state( ipc::GuardState::Run, 0u, 103uLL, stale_ns );
            }
            ::sys::GuardShmReader reader;
            CHECK( t, reader.open_ro( gname.c_str() ).ok() );

            training::LessonHarnessRequest req {};
            req.cfg.phase = 1u;
            req.cfg.da_stdp_gate = 1u;
            req.cfg.run_sleep_cycles = ( case_idx == 0 ) ? 2u : 0u;
            req.cfg.target_ticks = 2000u;
            req.cfg.window_steps = 200u;
            req.cfg.zero_hz_abort_sec = 0.5;
            req.cfg.high_hz_abort_sec = 0.5;
            req.mode = training::TrialMode::Lesson;
            req.base_generation_id = 3uLL;
            req.candidate_dir = tmp_dir.string();
            req.base_sha256 = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
            req.lesson_sha256 = req.base_sha256;
            training::Lesson lesson {};
            lesson.header.lesson_seq = 5uLL;
            lesson.header.phase = 1u;

            training::SessionGuardContext guard_ctx {};
            training::init_session_guard_context( nullptr, &reader, nullptr, backend, req.cfg, 3uLL, 5uLL, true, guard_ctx );
            guard_ctx.finalize_guard_wait_ms = 0u;

            PostStepFlipGuardCtx fctx { &guard_ctx, &writer, 0u, ( case_idx == 0 ) ? 2u : 999u, false, 0u, 0u };
            const training::TrialStepHook hook {
                &post_flip_stop_cb, &fctx, &post_flip_guard_cb, &post_flip_observe_cb, &fctx, &post_flip_post_step_cb,
            };

            std::vector<double> start_w;
            training::snapshot_active_w_curr( backend, start_w );
            core::AuditLog audit_log;
            light_ai::platform::AuditFileSink audit_sink;
            uint64_t lseq = 0uLL;
            uint32_t lcrc = 0u;
            CHECK( t, audit_sink.open( ( tmp_dir / "audit.bin" ).string(), lseq, lcrc ).ok() );

            training::LessonHarnessResult lres {};
            const Status lst = training::io_detail::finalize_lesson_learning_session(
                req, lesson, start_w, backend, &audit_log, &audit_sink, &hook, lres );
            static_cast<void>( audit_sink.close() );
            training::finalize_session_telemetry( guard_ctx, lst.ok() );

            CHECK( t, !lst.ok() );
            CHECK( t, fctx.guard_calls >= 1u );
            CHECK_EQ( t, lres.exit_code, training::kTrialExitGuardAbort );
            CHECK_EQ( t, lres.abort_reason, training::AbortReason::GuardSafeHold );
            CHECK( t, !lres.candidate_written );
            CHECK( t, lres.candidate_path.empty() );
            CHECK( t, guard_ctx.guard_latched );
            CHECK_EQ( t, guard_ctx.last_snapshot.train_state, training::kTrainStateHold );
            CHECK( t, guard_ctx.last_snapshot.train_state != training::kTrainStateDone );
            std::filesystem::remove_all( tmp_dir, ec );
        }
    }

    void check_k6_rss_probe_cli_and_parsers( TestRun& t )
    {
        const std::array<const char*, 2> ok_a1 = { "training_harness", "--measure-rss-a1" };
        training::TrainingCliArgs cli_a1 {};
        CHECK( t, training::parse_training_cli( static_cast<int>( ok_a1.size() ), ok_a1.data(), cli_a1 ) );
        CHECK( t, cli_a1.measure_rss_a1 && !cli_a1.measure_rss_b1d );

        const std::array<const char*, 2> ok_b1d = { "training_harness", "--measure-rss-b1d" };
        training::TrainingCliArgs cli_b1d {};
        CHECK( t, training::parse_training_cli( static_cast<int>( ok_b1d.size() ), ok_b1d.data(), cli_b1d ) );
        CHECK( t, cli_b1d.measure_rss_b1d && !cli_b1d.measure_rss_a1 );

        const std::array<const char*, 3> ok_prof = { "training_harness", "--rss-profile", "b1d" };
        training::TrainingCliArgs cli_prof {};
        CHECK( t, training::parse_training_cli( static_cast<int>( ok_prof.size() ), ok_prof.data(), cli_prof ) );
        CHECK( t, cli_prof.measure_rss_b1d && !cli_prof.measure_rss_a1 );

        const std::array<const char*, 3> bad_conflict = { "training_harness", "--measure-rss-a1", "--measure-rss-b1d" };
        training::TrainingCliArgs cli_bad1 {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_conflict.size() ), bad_conflict.data(), cli_bad1 ) );

        const std::array<const char*, 4> bad_mix = {
            "training_harness", "--measure-rss-a1", "--rss-profile", "b1d"
        };
        training::TrainingCliArgs cli_bad2 {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_mix.size() ), bad_mix.data(), cli_bad2 ) );

        const std::array<const char*, 3> bad_prof = { "training_harness", "--rss-profile", "fp32" };
        training::TrainingCliArgs cli_bad3 {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_prof.size() ), bad_prof.data(), cli_bad3 ) );

        const std::array<const char*, 4> bad_combo = {
            "training_harness", "--measure-rss-a1", "--check-lesson", "x.lesson"
        };
        training::TrainingCliArgs cli_bad4 {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_combo.size() ), bad_combo.data(), cli_bad4 ) );

        uint64_t val = 0uLL;
        const std::string_view sample =
            "Name:\ttraining_harness\nVmPeak:\t   200000 kB\nVmHWM:\t   123456 kB\nVmRSS:\t   100000 kB\n";
        CHECK( t, training::rss_probe_detail::parse_proc_kib_field( sample, "VmPeak:", val ) );
        CHECK_EQ( t, val, 200000uLL * 1024uLL );
        CHECK( t, training::rss_probe_detail::parse_proc_kib_field( sample, "VmRSS:", val ) );
        CHECK_EQ( t, val, 100000uLL * 1024uLL );
        CHECK( t, training::rss_probe_detail::parse_proc_kib_field( sample, "VmHWM:", val ) );
        CHECK_EQ( t, val, 123456uLL * 1024uLL );
        CHECK( t, !training::rss_probe_detail::parse_proc_kib_field( sample, "Pss:", val ) );
    }

    void check_k1_measure_rss_a1_probe( TestRun& t )
    {
        check_k6_rss_probe_cli_and_parsers( t );

        constexpr uint64_t limit_1000_mib = 1000uLL * 1024uLL * 1024uLL;
        CHECK_EQ( t, training::kDefaultRssLimitBytes, limit_1000_mib );

        biocore::AreaRegistry reg_a1;
        CHECK( t, reg_a1.init_profile_a1().ok() );
        CHECK_EQ( t, reg_a1.budgets().total_neurons, 300000u );
        CHECK_EQ( t, reg_a1.budgets().cold_budget.total_edges, 300000000uLL );

        biocore::AreaRegistry reg_b1d;
        const auto b1d_specs = training::rss_probe_detail::make_profile_specs( training::RssProbeProfile::ProfileB1d );
        CHECK( t, reg_b1d.init_custom( b1d_specs, biocore::kModularDefaultFanout, biocore::kEcScaleDefaultModules,
                                       biocore::kEcScaleDefaultFanout )
                      .ok() );
        CHECK_EQ( t, reg_b1d.budgets().total_neurons, 300000u );
        CHECK( t, reg_b1d.budgets().cold_budget.total_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        training::A1RssProbeOptions bad_opts {};
        bad_opts.scale_divisor = 0u;
        training::A1RssProbeReport bad_rep {};
        CHECK( t, !training::run_profile_a1_rss_probe( bad_opts, bad_rep ).ok() );

        const std::array<training::RssProbeProfile, 2> profiles = {
            training::RssProbeProfile::ProfileA1,
            training::RssProbeProfile::ProfileB1d,
        };
        for ( const training::RssProbeProfile prof : profiles )
        {
            training::A1RssProbeOptions opts {};
            opts.profile = prof;
            opts.scale_divisor = 100u;
            training::A1RssProbeReport rep {};
            CHECK( t, training::run_profile_a1_rss_probe( opts, rep ).ok() );
            CHECK_EQ( t, rep.scale_divisor, 100u );
            const bool is_b1d = ( prof == training::RssProbeProfile::ProfileB1d );
            CHECK_EQ( t, rep.int4_columns, is_b1d ? 0u : 6u );
            CHECK_EQ( t, rep.int8_columns, is_b1d ? 6u : 0u );
            CHECK_EQ( t, rep.bin1b_columns, 10u );
            CHECK_EQ( t, rep.rss_limit_bytes, training::kDefaultRssLimitBytes );
            CHECK( t, rep.cortex_memory_bytes > 0uLL );
            CHECK( t, rep.csr_allocated_bytes > 0uLL );
            CHECK( t, rep.ec_allocated_bytes > 0uLL );
            CHECK( t, rep.delay_ring_allocated_bytes > 0uLL );
            CHECK( t, rep.ping_pong_allocated_bytes >= 4096uLL );
            CHECK( t, rep.after_a1_touch.vm_peak_bytes >= rep.after_a1_touch.vm_hwm_bytes );
            CHECK( t, rep.after_a1_touch.vm_rss_bytes > 0uLL );
            CHECK( t, rep.within_1000mib_limit == rep.fits_1000_mib_limit );
            const std::string json = training::format_a1_rss_probe_json( rep );
            CHECK( t, json.find( is_b1d ? "\"profile\":\"b1d\"" : "\"profile\":\"a1\"" ) != std::string::npos );
            CHECK( t, json.find( "\"VmPeak\":" ) != std::string::npos );
            CHECK( t, json.find( "\"VmHWM\":" ) != std::string::npos );
            CHECK( t, json.find( "\"VmRSS\":" ) != std::string::npos );
            CHECK( t, json.find( "\"cortex_memory_bytes\":" ) != std::string::npos );
            CHECK( t, json.find( "\"within_1000mib_limit\":" ) != std::string::npos );
            CHECK( t, json.find( "\"after_a1_touch\":" ) != std::string::npos );
            CHECK( t, json.find( "\"after_deltas_traces_touch\":" ) != std::string::npos );
        }
    }

    void check_k11_rss_probe_deltas_and_traces( TestRun& t )
    {
        const std::array<const char*, 6> ok_dt = {
            "training_harness", "--measure-rss-a1", "--trace-format", "int16", "--trainable-synapses", "21000000"
        };
        training::TrainingCliArgs cli_dt {};
        CHECK( t, training::parse_training_cli( static_cast<int>( ok_dt.size() ), ok_dt.data(), cli_dt ) );
        CHECK( t, cli_dt.measure_rss_a1 && ( cli_dt.trace_format_str == "int16" ) );
        CHECK_EQ( t, cli_dt.trainable_synapses, 21000000uLL );

        const std::array<const char*, 4> bad_tf = {
            "training_harness", "--measure-rss-a1", "--trace-format", "fp64"
        };
        training::TrainingCliArgs cli_bad_tf {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_tf.size() ), bad_tf.data(), cli_bad_tf ) );

        const std::array<const char*, 4> bad_ts = {
            "training_harness", "--measure-rss-a1", "--trainable-synapses", "21000001"
        };
        training::TrainingCliArgs cli_bad_ts {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_ts.size() ), bad_ts.data(), cli_bad_ts ) );

        const std::array<const char*, 3> bad_orphan = { "training_harness", "--trace-format", "int16" };
        training::TrainingCliArgs cli_bad_orphan {};
        CHECK( t,
               !training::parse_training_cli( static_cast<int>( bad_orphan.size() ), bad_orphan.data(), cli_bad_orphan ) );

        const std::array<const char*, 5> bad_dup_prof = {
            "training_harness", "--rss-profile", "a1", "--rss-profile", "b1d"
        };
        training::TrainingCliArgs cli_bad_dup {};
        CHECK( t,
               !training::parse_training_cli( static_cast<int>( bad_dup_prof.size() ), bad_dup_prof.data(), cli_bad_dup ) );

        const std::array<const char*, 4> bad_ts_zero = {
            "training_harness", "--measure-rss-a1", "--trainable-synapses", "0"
        };
        training::TrainingCliArgs cli_bad_zero {};
        CHECK( t,
               !training::parse_training_cli( static_cast<int>( bad_ts_zero.size() ), bad_ts_zero.data(), cli_bad_zero ) );

        const std::array<const char*, 3> bad_orphan_ts = { "training_harness", "--trainable-synapses", "1000" };
        training::TrainingCliArgs cli_bad_ots {};
        CHECK( t,
               !training::parse_training_cli( static_cast<int>( bad_orphan_ts.size() ), bad_orphan_ts.data(), cli_bad_ots ) );

        const std::array<const char*, 4> bad_b1d_a1 = {
            "training_harness", "--measure-rss-b1d", "--rss-profile", "a1"
        };
        training::TrainingCliArgs cli_bad_b1d {};
        CHECK( t,
               !training::parse_training_cli( static_cast<int>( bad_b1d_a1.size() ), bad_b1d_a1.data(), cli_bad_b1d ) );

        const std::array<const char*, 4> bad_mix_cfg = {
            "training_harness", "--measure-rss-a1", "--config", "dummy.ini"
        };
        training::TrainingCliArgs cli_bad_mix {};
        CHECK( t,
               !training::parse_training_cli( static_cast<int>( bad_mix_cfg.size() ), bad_mix_cfg.data(), cli_bad_mix ) );

        const std::array<training::RssProbeTraceFormat, 2> trace_fmts = {
            training::RssProbeTraceFormat::Int16,
            training::RssProbeTraceFormat::Fp32,
        };
        for ( const training::RssProbeTraceFormat tf : trace_fmts )
        {
            training::A1RssProbeOptions opts {};
            opts.profile = training::RssProbeProfile::ProfileA1;
            opts.scale_divisor = 100u;
            opts.trace_format = tf;
            training::A1RssProbeReport rep {};
            CHECK( t, training::run_profile_a1_rss_probe( opts, rep ).ok() );
            CHECK_EQ( t, rep.trainable_synapses, 210000uLL );
            CHECK_EQ( t, rep.delta_int16_allocated_bytes, 210000uLL * 2uLL );
            const uint64_t expected_trace_bytes =
                ( tf == training::RssProbeTraceFormat::Fp32 ) ? ( 210000uLL * 8uLL ) : ( 210000uLL * 4uLL );
            CHECK_EQ( t, rep.traces_allocated_bytes, expected_trace_bytes );
            const std::string json = training::format_a1_rss_probe_json( rep );
            CHECK( t, json.find( "\"delta_int16_allocated_bytes\":420000" ) != std::string::npos );
            CHECK( t, json.find( "\"after_deltas_traces_touch\":" ) != std::string::npos );
        }
    }
}  // namespace

void test_training_guard_telem( TestRun& t )
{
    check_t7_live_lesson_telemetry( t );
    check_t8_guard_suite( t );
    check_t11_ini_abort_windows( t );
    check_t12_cgroup_parser( t );
    check_b1_arming_state_none( t );
    check_b2_b3_done_order_and_post_step( t );
    check_b4_guard_required_all_modes( t );
    check_b5_injectable_memory_reader( t );
    check_entry067_phase0_sleep_and_export_signal_stop( t );
    check_entry067_phase0_pre_export_signal_stop( t );
    check_entry067_candidate_unlinked_on_dir_fsync_fail( t );
    check_entry067_post_sleep_lesson_weight_drift_cap( t );
    check_entry075_n4_candidate_leftover_reported( t );
    check_entry075_n5_check_lesson_rejects_stim_gt_resp_end( t );
    check_entry075_n6_audit_steps_saturate( t );
    check_entry077_n4_leftover_warning_formatter( t );
    check_entry077_n4_phase0_card_error_unlink( t );
    check_entry077_n4_lesson_card_error_unlink( t );
    check_b1_phase0_stop_during_sleep( t );
    check_b1_phase0_stop_and_stale_before_export( t );
    check_b1_lesson_stop_during_sleep_and_export( t );
    check_k1_measure_rss_a1_probe( t );
    check_k11_rss_probe_deltas_and_traces( t );
}
