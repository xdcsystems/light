// SPDX-License-Identifier: MIT
// tests/test_bion_checkpoint_worker.cpp
// PR-FIX-06b unit & TSan tests: off-RT .bion checkpoint worker, zero-alloc RT export,
// failure retry & confirmation ordering, remap_prep_seq guard, shutdown ordering,
// v15/v16 byte-for-byte parity, thermal maintenance decoupling, and sleep activity detection.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "app/bio_runtime_stage.hpp"
#include "app/bion_checkpoint_worker.hpp"
#include "app/maintenance_scheduler.hpp"
#include "app/sleep_activity_detector.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "core/bion_format_v16.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "platform/pi_mutex.hpp"
#include "suites.hpp"
#include "sys/core_ipc_shm.hpp"

namespace
{
    uint64_t mono_now_ns() noexcept
    {
        struct timespec ts {};
        if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
        {
            return 0uLL;
        }
        return static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL + static_cast<uint64_t>( ts.tv_nsec );
    }

    std::string make_temp_dir( const char* const tag )
    {
        const std::filesystem::path base = std::filesystem::temp_directory_path();
        const std::string name = std::string( "light_ai_06b_" ) + tag + "_" + std::to_string( ::getpid() ) + "_" +
                                 std::to_string( mono_now_ns() );
        const std::filesystem::path dir = base / name;
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
        std::filesystem::create_directories( dir, ec );
        return dir.string();
    }

    std::string make_shm_name( const char* const prefix, const char* const tag )
    {
        return std::string( "/" ) + prefix + "_" + tag + "_" + std::to_string( ::getpid() ) + "_" +
               std::to_string( mono_now_ns() % 1000000uLL );
    }

    BioConfig make_test_bio_cfg( const std::string& state_dir,
                                 const std::string& shm_name,
                                 const std::string& ipc_name )
    {
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name = ipc_name;
        cfg.rt_prio = 0;
        cfg.step_ms = 20;
        cfg.unlink_shm_on_exit = true;
        cfg.checkpoint_interval_sec = 3600u;
        cfg.sleep_scheduler_enabled = true;
        cfg.sleep_min_inactivity_sec = 1u;
        cfg.sleep_window_start_hour_utc = 0;
        cfg.sleep_window_end_hour_utc = 23;
        return cfg;
    }

    template <typename Pred>
    bool wait_until( const Pred& pred, const int timeout_ms )
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( timeout_ms );
        bool ok = pred();
        while ( !ok && std::chrono::steady_clock::now() < deadline )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
            ok = pred();
        }
        return ok;
    }

    // -------------------------------------------------------------------------
    // Shared test hooks (no static locals, explicit context structs)
    // -------------------------------------------------------------------------
    struct DelayHookCtx
    {
        int sleep_ms = 500;
        std::atomic<uint32_t> calls { 0u };
        std::atomic<uint64_t> last_len { 0uLL };
    };

    Status delay_write_hook( const uint8_t* /*data*/,
                             const std::size_t len,
                             biocore::BionSlotId& out_slot,
                             void* const user_ctx ) noexcept
    {
        auto* const ctx = static_cast<DelayHookCtx*>( user_ctx );
        const uint32_t n = ctx->calls.fetch_add( 1u, std::memory_order_acq_rel ) + 1u;
        ctx->last_len.store( static_cast<uint64_t>( len ), std::memory_order_release );
        if ( n == 1u )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( ctx->sleep_ms ) );
        }
        out_slot = ( ( n & 1u ) != 0u ) ? biocore::BionSlotId::SlotA : biocore::BionSlotId::SlotB;
        return {};
    }

    struct FailOnceHookCtx
    {
        std::atomic<uint32_t> fail_remaining { 1u };
        std::atomic<uint32_t> attempts { 0u };
        std::atomic<uint32_t> successes { 0u };
    };

    Status fail_once_write_hook( const uint8_t* /*data*/,
                                 const std::size_t /*len*/,
                                 biocore::BionSlotId& out_slot,
                                 void* const user_ctx ) noexcept
    {
        auto* const ctx = static_cast<FailOnceHookCtx*>( user_ctx );
        const uint32_t attempt = ctx->attempts.fetch_add( 1u, std::memory_order_acq_rel ) + 1u;
        uint32_t rem = ctx->fail_remaining.load( std::memory_order_acquire );
        while ( rem > 0u )
        {
            if ( ctx->fail_remaining.compare_exchange_weak( rem, rem - 1u, std::memory_order_acq_rel ) )
            {
                return make_status( Errc::Failed, "injected_disk_io_error" );
            }
        }
        const uint32_t ok_n = ctx->successes.fetch_add( 1u, std::memory_order_acq_rel ) + 1u;
        out_slot = ( ( ( attempt + ok_n ) & 1u ) != 0u ) ? biocore::BionSlotId::SlotA : biocore::BionSlotId::SlotB;
        return {};
    }

    struct GateHookCtx
    {
        light_ai::platform::PiMutex mu {};
        light_ai::platform::PiCondVar entered_cv {};
        light_ai::platform::PiCondVar release_cv {};
        bool gate_first_call = true;
        bool first_entered = false;
        bool release_first = false;
        uint32_t calls = 0u;
        std::vector<uint64_t> observed_gens {};
        biocore::BionAbWriter* delegate_writer = nullptr;
    };

    Status gate_write_hook( const uint8_t* const data,
                            const std::size_t len,
                            biocore::BionSlotId& out_slot,
                            void* const user_ctx ) noexcept
    {
        auto* const ctx = static_cast<GateHookCtx*>( user_ctx );
        uint64_t gen = 0uLL;
        if ( data != nullptr && len >= sizeof( bion::HeaderV15 ) )
        {
            bion::HeaderV15 hdr {};
            std::memcpy( &hdr, data, sizeof( hdr ) );
            gen = hdr.generation_id;
        }
        bool should_wait = false;
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( ctx->mu );
            ++ctx->calls;
            ctx->observed_gens.push_back( gen );
            if ( ctx->gate_first_call && ctx->calls == 1u )
            {
                ctx->first_entered = true;
                ctx->entered_cv.notify_all();
                should_wait = true;
            }
        }
        if ( should_wait )
        {
            std::unique_lock<light_ai::platform::PiMutex> lk( ctx->mu );
            while ( !ctx->release_first )
            {
                ctx->release_cv.wait( lk );
            }
        }
        if ( ctx->delegate_writer != nullptr )
        {
            return ctx->delegate_writer->write_next_slot( data, len, out_slot );
        }
        out_slot = biocore::BionSlotId::SlotB;
        return {};
    }

    // -------------------------------------------------------------------------
    // Test 1: 500 ms delayed write does NOT block 20 ms RT ticks
    // -------------------------------------------------------------------------
    void check_delayed_write_does_not_block_rt( TestRun& t )
    {
        const std::string dir = make_temp_dir( "delay_rt" );
        const std::string shm = make_shm_name( "lai_t06b_d", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_d", "i" );
        const BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        DelayHookCtx hook_ctx {};
        hook_ctx.sleep_ms = 500;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        stage.set_checkpoint_write_hook_for_test( &delay_write_hook, &hook_ctx, 50000000uLL );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );
        CHECK( t, wait_until( [&]() { return stage.ticks_completed() >= 3uLL; }, 2000 ) );

        const uint64_t ticks_before = stage.ticks_completed();
        stage.request_periodic_checkpoint( false );

        // Wait until worker is actively inside the 500 ms write, then measure RT progress over 250 ms.
        CHECK( t, wait_until( [&]() { return hook_ctx.calls.load( std::memory_order_acquire ) >= 1u; }, 2000 ) );
        const uint64_t ticks_mid_start = stage.ticks_completed();
        std::this_thread::sleep_for( std::chrono::milliseconds( 250 ) );
        const uint64_t ticks_mid_end = stage.ticks_completed();
        CHECK( t, ticks_mid_end >= ticks_mid_start + 5uLL );
        CHECK( t, ticks_mid_end > ticks_before );

        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 1uLL; }, 3000 ) );
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 2: Zero heap reallocation in RT export_bion_v15
    // -------------------------------------------------------------------------
    void check_zero_heap_alloc_rt_export( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioBackendInitConfig ncfg {};
        ncfg.active_neurons = 16u;
        ncfg.active_compartments = 48u;
        ncfg.active_synapses = 64u;
        CHECK( t, backend.init( ncfg ).ok() );

        std::vector<uint8_t> buf {};
        buf.reserve( 256u * 1024u );
        CHECK( t, backend.export_bion_v15( 1uLL, 1000uLL, buf ).ok() );
        CHECK( t, !buf.empty() );

        const uint8_t* const initial_ptr = buf.data();
        const std::size_t initial_cap = buf.capacity();
        CHECK( t, initial_cap >= buf.size() );

        for ( uint64_t g = 2uLL; g <= 10uLL; ++g )
        {
            CHECK( t, backend.export_bion_v15( g, g * 1000uLL, buf ).ok() );
            CHECK_EQ( t, buf.data(), initial_ptr );
            CHECK_EQ( t, buf.capacity(), initial_cap );
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: Write failure blocks commit/CmdConsolidateEpisodes/emergency ack,
    //         preserves request + backup flag, and next retry succeeds
    // -------------------------------------------------------------------------
    void check_write_failure_defers_commit_and_retries( TestRun& t )
    {
        const std::string dir = make_temp_dir( "fail_retry" );
        const std::string shm = make_shm_name( "lai_t06b_f", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_f", "i" );
        const BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        FailOnceHookCtx hook_ctx {};
        hook_ctx.fail_remaining.store( 2u, std::memory_order_release );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        // 500 ms retry window gives plenty of time to verify blocked side effects after failures.
        stage.set_checkpoint_write_hook_for_test( &fail_once_write_hook, &hook_ctx, 500000000uLL );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( ipc ) );

        light_ai::app::MemoryBridgeEntry ep {};
        ep.tier0_key = 0x11223344uLL;
        ep.tier1_attr_id = 10u;
        ep.sqlite_rowid = 501LL;
        ep.context_modality = light_ai::app::kMemoryModalityVoice;
        ep.source_trust = 0u;
        light_ai::app::MemoryBridgeEntry evicted {};
        bool did_evict = false;
        CHECK( t, stage.register_memory_episode( ep, evicted, did_evict ).ok() );
        const light_ai::app::Tier1RemapPair pair { 10u, 20u };
        const uint64_t next_gen = stage.active_bion_generation() + 1uLL;
        CHECK( t, stage.stage_memory_tier1_remap( &pair, 1u, next_gen, 0.95, true ).ok() );

        // Request emergency + periodic (with backup). First 2 writes fail!
        stage.request_emergency_checkpoint();
        stage.request_periodic_checkpoint( true );

        CHECK( t, wait_until( [&]() { return stage.checkpoint_writes_failed() >= 1uLL; }, 2000 ) );
        CHECK_EQ( t, stage.periodic_checkpoints_completed(), 0uLL );
        CHECK_EQ( t, stage.memory_remap_commits(), 0uLL );
        CHECK( t, !stage.consume_emergency_checkpoint_ack() );
        uint32_t bio_phase = 0u;
        uint32_t thermal_level = 0u;
        bool pause_curio = false;
        bool pause_voice = false;
        client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );
        ipc::CmdConsolidateEpisodes cmd {};
        CHECK( t, !client.take_consolidate_episodes( cmd ) );

        // After retry intervals, emergency & periodic retries succeed.
        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 1uLL; }, 4000 ) );
        CHECK( t, stage.consume_emergency_checkpoint_ack() );
        client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );
        CHECK( t, client.take_consolidate_episodes( cmd ) );
        CHECK_EQ( t, static_cast<unsigned>( cmd.run_emmc_backup ), 1u );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 4: Request arriving during in-flight write produces a 2nd snapshot
    //         with strictly higher generation (not satisfied by in-flight write)
    // -------------------------------------------------------------------------
    void check_request_during_inflight_produces_second_snapshot( TestRun& t )
    {
        const std::string dir = make_temp_dir( "inflight_req" );
        const std::string shm = make_shm_name( "lai_t06b_r", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_r", "i" );
        const BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        GateHookCtx gate {};

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        stage.set_checkpoint_write_hook_for_test( &gate_write_hook, &gate, 50000000uLL );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        stage.request_periodic_checkpoint( false );
        {
            std::unique_lock<light_ai::platform::PiMutex> lk( gate.mu );
            while ( !gate.first_entered )
            {
                gate.entered_cv.wait( lk );
            }
        }
        // Issue second request while write #1 is blocked in flight.
        stage.request_periodic_checkpoint( true );
        std::this_thread::sleep_for( std::chrono::milliseconds( 60 ) );
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( gate.mu );
            gate.release_first = true;
            gate.release_cv.notify_all();
        }

        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 2uLL; }, 3000 ) );
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( gate.mu );
            CHECK( t, gate.observed_gens.size() >= 2u );
            CHECK( t, gate.observed_gens[1] > gate.observed_gens[0] );
        }
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 5: Remap staged AFTER snapshot capture is NOT confirmed by that
    //         earlier snapshot even when generation matches
    // -------------------------------------------------------------------------
    void check_remap_staged_after_capture_not_confirmed( TestRun& t )
    {
        const std::string dir = make_temp_dir( "remap_seq" );
        const std::string shm = make_shm_name( "lai_t06b_m", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_m", "i" );
        const BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        GateHookCtx gate {};

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        stage.set_checkpoint_write_hook_for_test( &gate_write_hook, &gate, 50000000uLL );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::app::MemoryBridgeEntry ep {};
        ep.tier0_key = 0xAABBCCDDuLL;
        ep.tier1_attr_id = 5u;
        ep.sqlite_rowid = 502LL;
        ep.context_modality = light_ai::app::kMemoryModalityVoice;
        ep.source_trust = 0u;
        light_ai::app::MemoryBridgeEntry evicted {};
        bool did_evict = false;
        CHECK( t, stage.register_memory_episode( ep, evicted, did_evict ).ok() );

        // Start checkpoint #1 (captured BEFORE remap is staged).
        stage.request_periodic_checkpoint( false );
        uint64_t snap1_gen = 0uLL;
        {
            std::unique_lock<light_ai::platform::PiMutex> lk( gate.mu );
            while ( !gate.first_entered )
            {
                gate.entered_cv.wait( lk );
            }
            snap1_gen = gate.observed_gens[0];
        }

        // Stage remap targeting the EXACT same generation as snap1 while snap1 is still in flight.
        const light_ai::app::Tier1RemapPair pair { 5u, 77u };
        CHECK( t, stage.stage_memory_tier1_remap( &pair, 1u, snap1_gen, 0.95, true ).ok() );

        // Release snap1 -> must NOT commit the remap because snap1 was captured before staging.
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( gate.mu );
            gate.release_first = true;
            gate.release_cv.notify_all();
        }
        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 1uLL; }, 3000 ) );
        CHECK_EQ( t, stage.memory_remap_commits(), 0uLL );

        // Re-stage for snap2_gen = snap1_gen + 1 and trigger checkpoint #2 -> must commit cleanly.
        stage.discard_memory_tier1_remap();
        CHECK( t, stage.stage_memory_tier1_remap( &pair, 1u, snap1_gen + 1uLL, 0.95, true ).ok() );
        stage.request_periodic_checkpoint( false );
        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 2uLL; }, 3000 ) );
        CHECK_EQ( t, stage.memory_remap_commits(), 1uLL );

        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 6: shutdown() during in-flight write leaves both A/B slots readable
    //         with final generation latest
    // -------------------------------------------------------------------------
    void check_shutdown_during_inflight_write( TestRun& t )
    {
        const std::string dir = make_temp_dir( "shutdown_ab" );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = dir;
        {
        biocore::BionAbWriter ab_writer( ab_cfg );
        CHECK( t, ab_writer.arm_fresh_state().ok() );

        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig ncfg {};
        CHECK( t, backend.init( ncfg ).ok() );

        GateHookCtx gate {};
        gate.delegate_writer = &ab_writer;

        light_ai::app::BionCheckpointWorkerConfig wcfg {};
        wcfg.initial_buf_reserve_bytes = 256u * 1024u;
        wcfg.lower_thread_priority = false;
        wcfg.write_fn = &gate_write_hook;
        wcfg.write_ctx = &gate;

        light_ai::app::BionCheckpointWorker worker {};
        CHECK( t, worker.start( ab_writer, wcfg, log ).ok() );

        // Submit write #1 (gen 1) asynchronously; worker blocks inside gate_write_hook.
        std::vector<uint8_t>* stage_buf = nullptr;
        CHECK( t, wait_until( [&]() {
                   stage_buf = worker.try_acquire_stage_buffer();
                   return stage_buf != nullptr;
               }, 2000 ) );
        if ( stage_buf == nullptr )
        {
            worker.stop();
            return;
        }
        CHECK( t, backend.export_bion_v15( 1uLL, 1000uLL, *stage_buf ).ok() );
        light_ai::app::BionCheckpointRequestMeta m1 {};
        m1.generation_id = 1uLL;
        m1.kind = light_ai::app::BionCheckpointKind::Periodic;
        worker.publish_staged( m1 );

        {
            std::unique_lock<light_ai::platform::PiMutex> lk( gate.mu );
            while ( !gate.first_entered )
            {
                gate.entered_cv.wait( lk );
            }
        }

        // Release write #1 from a helper thread while executing shutdown sequence:
        // wait_idle() -> submit_and_wait(Final, gen 2) -> stop().
        std::thread releaser( [&]() {
            std::this_thread::sleep_for( std::chrono::milliseconds( 50 ) );
            const std::lock_guard<light_ai::platform::PiMutex> lk( gate.mu );
            gate.release_first = true;
            gate.release_cv.notify_all();
        } );
        worker.wait_idle();
        releaser.join();

        std::vector<uint8_t> final_buf {};
        CHECK( t, backend.export_bion_v15( 2uLL, 2000uLL, final_buf ).ok() );
        light_ai::app::BionCheckpointRequestMeta m2 {};
        m2.generation_id = 2uLL;
        m2.kind = light_ai::app::BionCheckpointKind::Final;
        CHECK( t, worker.submit_and_wait( m2, final_buf ).ok() );
        worker.stop();
        }

        const std::string slot_a = dir + "/slot_A.bion";
        const std::string slot_b = dir + "/slot_B.bion";
        CHECK( t, std::filesystem::exists( slot_a ) );
        CHECK( t, std::filesystem::exists( slot_b ) );

        biocore::BionAbWriter verify_writer( ab_cfg );
        biocore::BionRecoveryResult verify_rec {};
        CHECK( t, verify_writer.recover_latest( verify_rec ).ok() );
        CHECK( t, verify_rec.active_slot == biocore::BionSlotId::SlotA ||
                      verify_rec.active_slot == biocore::BionSlotId::SlotB );
        CHECK_EQ( t, verify_rec.generation_id, 2uLL );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 7: Byte-for-byte parity for v15 and v16 + recovery verification
    // -------------------------------------------------------------------------
    void check_v15_and_v16_byte_parity_and_recovery( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig ncfg {};
        CHECK( t, backend.init( ncfg ).ok() );

        const uint64_t gen = 7uLL;
        const uint64_t ts = 1770000000000000000uLL;
        std::vector<uint8_t> ref_v15 {};
        CHECK( t, backend.export_bion_v15( gen, ts, ref_v15 ).ok() );

        // 7a. v15 parity through BionCheckpointWorker
        const std::string dir15 = make_temp_dir( "parity_v15" );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        biocore::BionAbConfig ab15 {};
        ab15.state_dir = dir15;
        light_ai::app::BionCheckpointRequestMeta meta15 {};
        meta15.generation_id = gen;
        meta15.kind = light_ai::app::BionCheckpointKind::Final;
        {
        biocore::BionAbWriter w15( ab15 );
        CHECK( t, w15.arm_fresh_state().ok() );
        light_ai::app::BionCheckpointWorkerConfig cfg15 {};
        cfg15.lower_thread_priority = false;
        light_ai::app::BionCheckpointWorker worker15 {};
        CHECK( t, worker15.start( w15, cfg15, log ).ok() );

        std::vector<uint8_t> send15 = ref_v15;
        CHECK( t, worker15.submit_and_wait( meta15, send15 ).ok() );
        worker15.stop();
        }

        biocore::BionAbWriter v15_chk( ab15 );
        biocore::BionRecoveryResult v15_rec {};
        CHECK( t, v15_chk.recover_latest( v15_rec ).ok() );
        CHECK_EQ( t, v15_rec.bytes.size(), ref_v15.size() );
        CHECK( t, std::memcmp( v15_rec.bytes.data(), ref_v15.data(), ref_v15.size() ) == 0 );

        // 7b. v16 parity through BionCheckpointWorker
        const std::array<std::vector<uint8_t>, 3> raw_secs { {
            { 1u, 2u, 3u, 4u },
            { 5u, 6u, 7u, 8u },
            { 9u, 10u, 11u, 12u },
        } };
        const std::array<uint32_t, 3> flags { { 0u, 0u, 0u } };
        bion::Tier1SectionBlobs blobs {};
        blobs.csr_data = raw_secs[0].data();
        blobs.csr_bytes = raw_secs[0].size();
        blobs.adex_data = raw_secs[1].data();
        blobs.adex_bytes = raw_secs[1].size();
        blobs.shadow_data = raw_secs[2].data();
        blobs.shadow_bytes = raw_secs[2].size();
        std::vector<uint8_t> ref_v16 {};
        CHECK( t, bion::rewrap_v15_to_v16_preserving_flags( ref_v15.data(), ref_v15.size(), blobs, flags, ref_v16 ).ok() );

        const std::string dir16 = make_temp_dir( "parity_v16" );
        biocore::BionAbConfig ab16 {};
        ab16.state_dir = dir16;
        {
        biocore::BionAbWriter w16( ab16 );
        CHECK( t, w16.arm_fresh_state().ok() );
        light_ai::app::BionCheckpointWorkerConfig cfg16 {};
        cfg16.lower_thread_priority = false;
        cfg16.v16_wrap.enabled = true;
        cfg16.v16_wrap.tier1_raw_sections = &raw_secs;
        cfg16.v16_wrap.tier1_section_flags = flags;
        cfg16.v16_wrap.v16_reserve_bytes = ref_v16.size();
        light_ai::app::BionCheckpointWorker worker16 {};
        CHECK( t, worker16.start( w16, cfg16, log ).ok() );

        std::vector<uint8_t> send16 = ref_v15;
        CHECK( t, worker16.submit_and_wait( meta15, send16 ).ok() );
        worker16.stop();
        }

        biocore::BionAbWriter v16_chk( ab16 );
        biocore::BionRecoveryResult v16_rec {};
        CHECK( t, v16_chk.recover_latest( v16_rec ).ok() );
        CHECK_EQ( t, v16_rec.bytes.size(), ref_v16.size() );
        CHECK( t, std::memcmp( v16_rec.bytes.data(), ref_v16.data(), ref_v16.size() ) == 0 );
        CHECK( t, v16_rec.format_tag == bion::BionFormatTag::V16 );

        std::error_code ec;
        std::filesystem::remove_all( dir15, ec );
        std::filesystem::remove_all( dir16, ec );
    }

    // -------------------------------------------------------------------------
    // Test 8: Thermal decoupling — without thermal init, bio maintenance runs
    //         on 1 s cadence; with thermal init + freeze, non-emergency ops stop
    // -------------------------------------------------------------------------
    void check_thermal_decoupling_scheduler( TestRun& t )
    {
        light_ai::app::MaintenanceScheduler sched {};
        light_ai::app::MaintenanceInputs in {};
        in.now_mono_ns = 1000000000uLL;
        in.thermal_initialized = false;
        in.thermal_frozen = false;
        in.bio_enabled = true;

        const light_ai::app::MaintenanceActions a0 = sched.poll_if_due( in );
        CHECK( t, !a0.run_thermal_poll );
        CHECK( t, a0.run_bio_maintenance );
        CHECK( t, light_ai::app::can_run_non_emergency_bio_ops( in ) );

        // Within 1 s period -> suppressed.
        in.now_mono_ns = 1500000000uLL;
        const light_ai::app::MaintenanceActions a1 = sched.poll_if_due( in );
        CHECK( t, !a1.run_thermal_poll );
        CHECK( t, !a1.run_bio_maintenance );

        // After 1 s -> bio maintenance fires again even without thermal init.
        in.now_mono_ns = 2000000000uLL;
        const light_ai::app::MaintenanceActions a2 = sched.poll_if_due( in );
        CHECK( t, !a2.run_thermal_poll );
        CHECK( t, a2.run_bio_maintenance );
        CHECK( t, light_ai::app::can_run_non_emergency_bio_ops( in ) );

        // When thermal IS initialized and frozen -> thermal & RSS still poll,
        // but periodic checkpoint & nightly sleep are blocked.
        in.now_mono_ns = 3000000000uLL;
        in.thermal_initialized = true;
        in.thermal_frozen = true;
        const light_ai::app::MaintenanceActions a3 = sched.poll_if_due( in );
        CHECK( t, a3.run_thermal_poll );
        CHECK( t, a3.run_bio_maintenance );
        CHECK( t, !light_ai::app::can_run_non_emergency_bio_ops( in ) );
    }

    // Two cameras in turn, one with a person and one empty: the scene must not flip with every frame.
    void check_scene_aggregator_two_sources( TestRun& t )
    {
        light_ai::app::SceneAggregator scene {};
        CHECK( t, scene.observe( 0u, 1u, true ).task_switch );
        for ( int i = 0; i < 3; ++i )
        {
            const light_ai::app::SceneSummary empty_cam = scene.observe( 1u, 0u, false );
            CHECK_EQ( t, empty_cam.tracks, static_cast<std::size_t>( 1u ) );
            CHECK( t, empty_cam.active );
            CHECK( t, !empty_cam.task_switch );
            CHECK( t, !scene.observe( 0u, 1u, true ).task_switch );
        }
        CHECK_EQ( t, scene.observe( 1u, 2u, false ).tracks, static_cast<std::size_t>( 3u ) );
        // Two cameras: resetting source 0 keeps source 1 and sets task_switch = true (source 0 had tracks).
        const light_ai::app::SceneSummary after_reset_0 = scene.reset_source( 0u );
        CHECK_EQ( t, after_reset_0.tracks, static_cast<std::size_t>( 2u ) );
        CHECK( t, !after_reset_0.active );
        CHECK( t, after_reset_0.task_switch );
        // Repeated reset on already-cleared source 0: task_switch = false, source 1 stays.
        const light_ai::app::SceneSummary repeat_reset_0 = scene.reset_source( 0u );
        CHECK_EQ( t, repeat_reset_0.tracks, static_cast<std::size_t>( 2u ) );
        CHECK( t, !repeat_reset_0.task_switch );
        // Invalid source index changes nothing and sets task_switch = false.
        const light_ai::app::SceneSummary bad_reset = scene.reset_source( light_ai::app::kMaxSleepActivitySources );
        CHECK_EQ( t, bad_reset.tracks, static_cast<std::size_t>( 2u ) );
        CHECK( t, !bad_reset.task_switch );
        const light_ai::app::SceneSummary rest = scene.observe( 1u, 2u, false );
        CHECK_EQ( t, rest.tracks, static_cast<std::size_t>( 2u ) );
        CHECK( t, !rest.active );
        // An unknown source changes nothing.
        CHECK_EQ( t, scene.observe( light_ai::app::kMaxSleepActivitySources, 5u, true ).tracks,
                  static_cast<std::size_t>( 2u ) );

        // Single camera with person: reset clears sum and sets task_switch = true; repeat reset has task_switch = false.
        light_ai::app::SceneAggregator single {};
        CHECK( t, single.observe( 0u, 1u, true ).task_switch );
        const light_ai::app::SceneSummary cleared = single.reset_source( 0u );
        CHECK_EQ( t, cleared.tracks, static_cast<std::size_t>( 0u ) );
        CHECK( t, !cleared.active );
        CHECK( t, cleared.task_switch );
        const light_ai::app::SceneSummary cleared_again = single.reset_source( 0u );
        CHECK_EQ( t, cleared_again.tracks, static_cast<std::size_t>( 0u ) );
        CHECK( t, !cleared_again.active );
        CHECK( t, !cleared_again.task_switch );
    }

    // -------------------------------------------------------------------------
    // Test 9: Sleep visual activity — stationary jitter allows sleep;
    //         motion, track appear/disappear, scene luma change, and KWS defer it;
    //         note_sensory_spikes no longer updates activity
    // -------------------------------------------------------------------------
    void check_sleep_visual_activity_and_kws( TestRun& t )
    {
        light_ai::app::VisualActivityDetector vis {};
        TrackState stationary {};
        stationary.id = 1;
        stationary.state = TRACK_CONF;
        stationary.vx = 12.0f;
        stationary.vy = -10.0f;

        // First observation seeds track id set and luma without false scene change.
        const auto r0 = vis.observe( 0u, &stationary, 1u, 1280, 960, 0.40f, true );
        CHECK( t, !r0.active );

        // Second observation with stationary jitter (~17.8 px/s < 40 px/s) & tiny luma drift -> inactive.
        stationary.vx = -14.0f;
        stationary.vy = 11.0f;
        const auto r1 = vis.observe( 0u, &stationary, 1u, 1280, 960, 0.42f, true );
        CHECK( t, !r1.active );

        // Real motion (>= 40 px/s at 1280x960) -> active.
        TrackState moving = stationary;
        moving.vx = 55.0f;
        moving.vy = 0.0f;
        const auto r2 = vis.observe( 0u, &moving, 1u, 1280, 960, 0.42f, true );
        CHECK( t, r2.active );
        CHECK( t, r2.motion_detected );

        // Confirmed track appears -> active.
        std::array<TrackState, 2> two_tracks { stationary, stationary };
        two_tracks[1].id = 2;
        const auto r3 = vis.observe( 0u, two_tracks.data(), 2u, 1280, 960, 0.42f, true );
        CHECK( t, r3.active );
        CHECK( t, r3.track_set_changed );

        // Confirmed track disappears -> active.
        const auto r4 = vis.observe( 0u, &stationary, 1u, 1280, 960, 0.42f, true );
        CHECK( t, r4.active );
        CHECK( t, r4.track_set_changed );

        // Scene brightness change (>= 0.06f) -> active.
        const auto r5 = vis.observe( 0u, &stationary, 1u, 1280, 960, 0.52f, true );
        CHECK( t, r5.active );
        CHECK( t, r5.luma_changed );

        // KWS wake while voice alive -> both defers and interrupts sleep.
        light_ai::app::VoiceActivityDetector voice {};
        light_ai::app::VoiceActivityInput vin {};
        vin.voice_alive = true;
        vin.dialog_fsm = static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve );
        vin.kws_wake_seq = 1u;
        CHECK( t, !voice.observe( vin ).update_last_activity );
        vin.kws_wake_seq = 2u;
        const auto kws_res = voice.observe( vin );
        CHECK( t, kws_res.update_last_activity );
        CHECK( t, kws_res.interrupt_sleep );

        // Verify note_sensory_spikes on BioRuntimeStage does NOT advance last_activity_mono_ns.
        const std::string dir = make_temp_dir( "no_spike_act" );
        const std::string shm = make_shm_name( "lai_t06b_s", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_s", "i" );
        const BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        const uint64_t before_act = stage.last_activity_mono_ns();
        const uint16_t idx = 1u;
        const float cur = 0.5f;
        stage.note_sensory_spikes( before_act + 5000000000uLL, &idx, &cur, 1u );
        CHECK_EQ( t, stage.last_activity_mono_ns(), before_act );
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 10: Voice dialog defers sleep, then allows sleep after dialog ends
    //          + sleep_min_inactivity_sec
    // -------------------------------------------------------------------------
    void check_sleep_dialog_defers_then_allows( TestRun& t )
    {
        const std::string dir = make_temp_dir( "dialog_sleep" );
        const std::string shm = make_shm_name( "lai_t06b_v", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_v", "i" );
        BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        cfg.sleep_min_inactivity_sec = 2u;
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( ipc ) );

        // Publish live Speaking state -> must update last_activity_mono_ns and defer sleep.
        const uint64_t t_speak = mono_now_ns();
        client.publish_voice_state( t_speak, static_cast<uint32_t>( ipc::DialogFsmState::Speaking ), false, false );
        CHECK( t, wait_until( [&]() { return stage.last_activity_mono_ns() >= t_speak; }, 2000 ) );

        const int64_t epoch_2026_03h = 1770001200LL;
        CHECK( t, !stage.poll_nightly_sleep_if_due( epoch_2026_03h, mono_now_ns() ) );

        // Return to IdleObserve; wait until RT thread observes idle, then advance clock past inactivity window.
        client.publish_voice_state( mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false,
                                    false );
        const uint64_t ticks_idle = stage.ticks_completed();
        CHECK( t, wait_until( [&]() { return stage.ticks_completed() >= ticks_idle + 3uLL; }, 2000 ) );

        const uint64_t now_after_inact = stage.last_activity_mono_ns() + 3000000000uLL;
        CHECK( t, stage.poll_nightly_sleep_if_due( epoch_2026_03h, now_after_inact ) );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 11: Stale voice heartbeat with Speaking does NOT block sleep
    // -------------------------------------------------------------------------
    void check_sleep_stale_voice_does_not_block( TestRun& t )
    {
        light_ai::app::VoiceActivityDetector det {};
        light_ai::app::VoiceActivityInput vin {};
        vin.voice_alive = false;
        vin.dialog_fsm = static_cast<uint32_t>( ipc::DialogFsmState::Speaking );
        vin.barge_in_seq = 5u;
        const auto res = det.observe( vin );
        CHECK( t, !res.update_last_activity );
        CHECK( t, !res.interrupt_sleep );

        const std::string dir = make_temp_dir( "stale_voice" );
        const std::string shm = make_shm_name( "lai_t06b_st", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_st", "i" );
        const BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( ipc ) );

        const uint64_t init_act = stage.last_activity_mono_ns();
        const uint64_t now = mono_now_ns();
        const uint64_t stale_hb = ( now > 10000000000uLL ) ? ( now - 10000000000uLL ) : 1uLL;
        client.publish_voice_state( stale_hb, static_cast<uint32_t>( ipc::DialogFsmState::Speaking ), false, false );
        const uint64_t ticks0 = stage.ticks_completed();
        CHECK( t, wait_until( [&]() { return stage.ticks_completed() >= ticks0 + 4uLL; }, 2000 ) );
        CHECK_EQ( t, stage.last_activity_mono_ns(), init_act );

        const int64_t epoch_2026_03h = 1770001200LL;
        CHECK( t, stage.poll_nightly_sleep_if_due( epoch_2026_03h, init_act + 5000000000uLL ) );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 12: Dialog starting during sleep does NOT interrupt sleep
    //          (first observed barge_in_seq is also ignored as seed)
    // -------------------------------------------------------------------------
    void check_sleep_dialog_does_not_interrupt( TestRun& t )
    {
        light_ai::app::VoiceActivityDetector det {};
        light_ai::app::VoiceActivityInput vin {};
        vin.voice_alive = true;
        vin.dialog_fsm = static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve );
        vin.barge_in_seq = 7u;  // Non-zero first observed value -> must be ignored as seed.
        vin.kws_wake_seq = 3u;
        const auto seed = det.observe( vin );
        CHECK( t, !seed.update_last_activity );
        CHECK( t, !seed.interrupt_sleep );

        // Dialog enters Speaking -> defers future sleep start, does NOT interrupt active sleep.
        vin.dialog_fsm = static_cast<uint32_t>( ipc::DialogFsmState::Speaking );
        const auto speak = det.observe( vin );
        CHECK( t, speak.update_last_activity );
        CHECK( t, !speak.interrupt_sleep );

        // Barge-in increments while IdleObserve -> defers future sleep start, does NOT interrupt active sleep.
        vin.dialog_fsm = static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve );
        vin.barge_in_seq = 8u;
        const auto barge = det.observe( vin );
        CHECK( t, barge.update_last_activity );
        CHECK( t, !barge.interrupt_sleep );
    }

    struct ExportFailHookCtx
    {
        std::atomic<bool> fail_active { true };
        std::atomic<uint32_t> attempts { 0u };
        biocore::CpuNeonFp64Backend* fallback_backend = nullptr;
    };

    Status export_fail_hook( const uint64_t gen_id,
                             const uint64_t ts_utc_ns,
                             std::vector<uint8_t>& out_bytes,
                             void* const ctx ) noexcept
    {
        auto* const st = static_cast<ExportFailHookCtx*>( ctx );
        st->attempts.fetch_add( 1u, std::memory_order_acq_rel );
        if ( st->fail_active.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Invalid, "injected export invariant failure" );
        }
        return st->fallback_backend->export_bion_v15_noalloc( gen_id, ts_utc_ns, out_bytes );
    }

    // -------------------------------------------------------------------------
    // Test 13a: Full-scale 384n/1152c/4096s dynamic reserve -> zero heap alloc
    //           from the very first RT export
    // -------------------------------------------------------------------------
    void check_full_scale_384_zero_alloc_from_first_export( TestRun& t )
    {
        const std::string dir = make_temp_dir( "full384" );
        const std::string shm = make_shm_name( "lai_t06b_384", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_384", "i" );
        BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        cfg.neurons = 384;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 4096;
        cfg.step_ms = 20;

        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        const std::size_t cap0 = stage.checkpoint_stage_buffer_capacity( 0u );
        const std::size_t cap1 = stage.checkpoint_stage_buffer_capacity( 1u );
        const uint8_t* const ptr0 = stage.checkpoint_stage_buffer_data( 0u );
        const uint8_t* const ptr1 = stage.checkpoint_stage_buffer_data( 1u );
        CHECK( t, cap0 >= 556800u );
        CHECK( t, cap1 >= 556800u );
        CHECK( t, ptr0 != nullptr );
        CHECK( t, ptr1 != nullptr );

        stage.request_periodic_checkpoint( false );
        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 1uLL; }, 4000 ) );
        CHECK_EQ( t, stage.checkpoint_stage_buffer_data( 0u ), ptr0 );
        CHECK_EQ( t, stage.checkpoint_stage_buffer_capacity( 0u ), cap0 );
        CHECK_EQ( t, stage.checkpoint_stage_buffer_data( 1u ), ptr1 );
        CHECK_EQ( t, stage.checkpoint_stage_buffer_capacity( 1u ), cap1 );

        stage.request_emergency_checkpoint();
        CHECK( t, wait_until( [&]() { return stage.consume_emergency_checkpoint_ack(); }, 4000 ) );
        CHECK_EQ( t, stage.checkpoint_stage_buffer_data( 0u ), ptr0 );
        CHECK_EQ( t, stage.checkpoint_stage_buffer_capacity( 0u ), cap0 );
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 13b: Undersized buffer fails closed with Errc::NoMemory (no realloc)
    // -------------------------------------------------------------------------
    void check_full_scale_384_undersized_noalloc_fails_closed( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioBackendInitConfig ncfg {};
        ncfg.active_neurons = 384u;
        ncfg.active_compartments = 1152u;
        ncfg.active_synapses = 4096u;
        CHECK( t, backend.init( ncfg ).ok() );
        CHECK_EQ( t, backend.estimate_bion_v15_bytes( false ), std::size_t { 556800u } );
        CHECK_EQ( t, backend.estimate_bion_v15_bytes( true ), std::size_t { 556864u } );

        std::vector<uint8_t> tiny;
        tiny.reserve( 64u );
        const uint8_t* const tiny_ptr = tiny.data();
        const std::size_t tiny_cap = tiny.capacity();
        const Status st = backend.export_bion_v15_noalloc( 1uLL, 1000uLL, tiny );
        CHECK_EQ( t, st.code(), Errc::NoMemory );
        CHECK_EQ( t, tiny.data(), tiny_ptr );
        CHECK_EQ( t, tiny.capacity(), tiny_cap );
        CHECK( t, tiny.empty() );
    }

    // -------------------------------------------------------------------------
    // Test 14: Persistent export error is rate-limited, logs off-RT, recovers
    // -------------------------------------------------------------------------
    void check_persistent_export_error_rate_limited_and_recovers( TestRun& t )
    {
        const std::string dir = make_temp_dir( "expfail" );
        const std::string shm = make_shm_name( "lai_t06b_ef", "t" );
        const std::string ipc = make_shm_name( "lai_i06b_ef", "i" );
        BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        cfg.step_ms = 20;

        biocore::CpuNeonFp64Backend fallback {};
        biocore::BioBackendInitConfig fcfg {};
        fcfg.active_neurons = 16u;
        fcfg.active_compartments = 48u;
        fcfg.active_synapses = 64u;
        CHECK( t, fallback.init( fcfg ).ok() );

        ExportFailHookCtx hook_ctx {};
        hook_ctx.fallback_backend = &fallback;

        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        stage.set_checkpoint_write_hook_for_test( nullptr, nullptr, 120000000uLL );
        stage.set_checkpoint_export_hook_for_test( &export_fail_hook, &hook_ctx );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( ipc ) );

        stage.request_periodic_checkpoint( true );
        std::this_thread::sleep_for( std::chrono::milliseconds( 360 ) );
        const uint32_t attempts_during_fail = hook_ctx.attempts.load( std::memory_order_acquire );
        CHECK( t, attempts_during_fail >= 1u );
        CHECK( t, attempts_during_fail <= 5u );
        CHECK_EQ( t, stage.periodic_checkpoints_completed(), 0uLL );
        CHECK( t, stage.checkpoint_exports_failed() >= 1uLL );

        hook_ctx.fail_active.store( false, std::memory_order_release );
        CHECK( t, wait_until( [&]() { return stage.periodic_checkpoints_completed() >= 1uLL; }, 4000 ) );
        uint32_t bio_phase = 0u;
        uint32_t thermal_level = 0u;
        bool pause_curio = false;
        bool pause_voice = false;
        client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );
        ipc::CmdConsolidateEpisodes cmd {};
        CHECK( t, client.take_consolidate_episodes( cmd ) );
        CHECK_EQ( t, static_cast<unsigned>( cmd.run_emmc_backup ), 1u );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        CHECK( t, err.str().find( "async periodic .bion export failed" ) != std::string::npos );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // -------------------------------------------------------------------------
    // Test 15: B1 — Emergency + Periodic back-to-back in both orders with
    //          delayed worker both complete without dropping either request
    // -------------------------------------------------------------------------
    void check_b1_single_order( TestRun& t, const bool emergency_first )
    {
        const char* const tag = emergency_first ? "b1_em_per" : "b1_per_em";
        const std::string dir = make_temp_dir( tag );
        const std::string shm = make_shm_name( tag, "t" );
        const std::string ipc = make_shm_name( tag, "i" );
        BioConfig cfg = make_test_bio_cfg( dir, shm, ipc );
        cfg.step_ms = 10;

        GateHookCtx gate {};
        const StopFlag stop {};
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        stage.set_checkpoint_write_hook_for_test( &gate_write_hook, &gate, 20000000uLL );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( ipc ) );

        if ( emergency_first )
        {
            stage.request_emergency_checkpoint();
            stage.request_periodic_checkpoint( true );
        }
        else
        {
            stage.request_periodic_checkpoint( true );
            stage.request_emergency_checkpoint();
        }

        {
            std::unique_lock<light_ai::platform::PiMutex> lk( gate.mu );
            while ( !gate.first_entered )
            {
                gate.entered_cv.wait( lk );
            }
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 40 ) );
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( gate.mu );
            gate.release_first = true;
            gate.release_cv.notify_all();
        }

        bool got_em_ack = false;
        CHECK( t, wait_until(
                      [&]() {
                          if ( !got_em_ack && stage.consume_emergency_checkpoint_ack() )
                          {
                              got_em_ack = true;
                          }
                          return got_em_ack && ( stage.periodic_checkpoints_completed() >= 1uLL );
                      },
                      4000 ) );
        CHECK( t, got_em_ack );
        CHECK( t, stage.periodic_checkpoints_completed() >= 1uLL );
        uint32_t total_calls = 0u;
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( gate.mu );
            total_calls = gate.calls;
        }
        CHECK( t, total_calls >= 2u );

        uint32_t bio_phase = 0u;
        uint32_t thermal_level = 0u;
        bool pause_curio = false;
        bool pause_voice = false;
        client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );
        ipc::CmdConsolidateEpisodes cmd {};
        CHECK( t, client.take_consolidate_episodes( cmd ) );
        CHECK_EQ( t, static_cast<unsigned>( cmd.run_emmc_backup ), 1u );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_b1_emergency_and_periodic_both_orders( TestRun& t )
    {
        check_b1_single_order( t, true );
        check_b1_single_order( t, false );
    }

    // -------------------------------------------------------------------------
    // Test 16: N5 — cancel_staging() wakes a thread blocked in submit_and_wait()
    // -------------------------------------------------------------------------
    void check_n5_cancel_staging_wakes_submit_and_wait( TestRun& t )
    {
        const std::string dir = make_temp_dir( "n5_cancel" );
        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = dir;
        biocore::BionAbWriter ab( ab_cfg );
        CHECK( t, ab.arm_fresh_state().ok() );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::app::BionCheckpointWorker worker {};
        light_ai::app::BionCheckpointWorkerConfig wcfg {};
        wcfg.initial_buf_reserve_bytes = 4096u;
        wcfg.lower_thread_priority = false;
        CHECK( t, worker.start( ab, wcfg, log ).ok() );

        std::vector<uint8_t>* stage_buf = nullptr;
        CHECK( t, wait_until(
                      [&]() {
                          stage_buf = worker.try_acquire_stage_buffer();
                          return stage_buf != nullptr;
                      },
                      2000 ) );
        CHECK( t, worker.try_acquire_stage_buffer() == nullptr );

        biocore::CpuNeonFp64Backend backend {};
        biocore::BioBackendInitConfig ncfg {};
        ncfg.active_neurons = 16u;
        ncfg.active_compartments = 48u;
        ncfg.active_synapses = 64u;
        CHECK( t, backend.init( ncfg ).ok() );
        std::vector<uint8_t> sync_buf;
        CHECK( t, backend.export_bion_v15( 1uLL, 1000uLL, sync_buf ).ok() );

        std::atomic<bool> done { false };
        Status sync_st = make_status( Errc::Failed, "not run" );
        std::thread waiter( [&]() {
            light_ai::app::BionCheckpointRequestMeta meta {};
            meta.generation_id = 1uLL;
            meta.kind = light_ai::app::BionCheckpointKind::Periodic;
            sync_st = worker.submit_and_wait( meta, sync_buf );
            done.store( true, std::memory_order_release );
        } );

        std::this_thread::sleep_for( std::chrono::milliseconds( 30 ) );
        CHECK( t, !done.load( std::memory_order_acquire ) );
        worker.cancel_staging();
        CHECK( t, wait_until( [&]() { return done.load( std::memory_order_acquire ); }, 3000 ) );
        waiter.join();
        CHECK( t, sync_st.ok() );
        worker.stop();
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }
}  // namespace

void test_bion_checkpoint_worker( TestRun& t )
{
    check_delayed_write_does_not_block_rt( t );
    check_zero_heap_alloc_rt_export( t );
    check_write_failure_defers_commit_and_retries( t );
    check_request_during_inflight_produces_second_snapshot( t );
    check_remap_staged_after_capture_not_confirmed( t );
    check_shutdown_during_inflight_write( t );
    check_v15_and_v16_byte_parity_and_recovery( t );
    check_thermal_decoupling_scheduler( t );
    check_scene_aggregator_two_sources( t );
    check_sleep_visual_activity_and_kws( t );
    check_sleep_dialog_defers_then_allows( t );
    check_sleep_stale_voice_does_not_block( t );
    check_sleep_dialog_does_not_interrupt( t );
    check_full_scale_384_zero_alloc_from_first_export( t );
    check_full_scale_384_undersized_noalloc_fails_closed( t );
    check_persistent_export_error_rate_limited_and_recovers( t );
    check_b1_emergency_and_periodic_both_orders( t );
    check_n5_cancel_staging_wakes_submit_and_wait( t );
}
