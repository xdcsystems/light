// SPDX-License-Identifier: MIT
// tests/test_bio_runtime_stage.cpp
// Unit tests for BioRuntimeStage: opt-in disabled no-op, fail-closed validation, A76 RT loop,
// POSIX SHM ABI v3 publication (verified through TelemetryShmReader + JSON), lock-free vision
// telemetry monotonicity, and deterministic shutdown .bion A/B checkpoint + recovery round-trip.

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

#include "app/bio_runtime_stage.hpp"
#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "shm_reader.hpp"
#include "suites.hpp"
#include "telemetry_json.hpp"

namespace
{
    std::string make_temp_state_dir( const char* tag )
    {
        const std::filesystem::path base = std::filesystem::temp_directory_path();
        const std::string name = std::string( "light_ai_bio_rt_" ) + tag + "_" + std::to_string( ::getpid() );
        const std::filesystem::path dir = base / name;
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
        return dir.string();
    }

    bool wait_for_ticks( const light_ai::app::BioRuntimeStage& stage, const uint64_t target, const int max_ms )
    {
        int waited = 0;
        while ( stage.ticks_completed() < target && waited < max_ms )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
            waited += 5;
        }
        return stage.ticks_completed() >= target;
    }

    void check_disabled_and_validation( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;

        // Disabled stage is a strict no-op.
        {
            BioConfig cfg {};
            cfg.enabled = false;
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, !stage.initialized() );
            CHECK( t, stage.start().ok() );
            CHECK( t, !stage.running() );
            CHECK( t, stage.shutdown().ok() );
        }

        // Enabled stage rejects invalid SHM names and start-before-init fail-closed.
        {
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = make_temp_state_dir( "invalid_shm" );
            cfg.shm_name = "no_leading_slash";
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK_EQ( t, stage.start().code(), Errc::Failed );
            CHECK_EQ( t, stage.init().code(), Errc::Invalid );
            std::error_code ec;
            std::filesystem::remove_all( cfg.state_dir, ec );
        }
    }

    void check_rt_lifecycle_shm_and_ab_recovery( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;

        const std::string state_dir = make_temp_state_dir( "lifecycle" );
        const std::string shm_name = "/light_ai_bio_rt_test_" + std::to_string( ::getpid() );

        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.cpu = 5;
        cfg.rt_prio = 0;  // SCHED_OTHER in host unit tests
        cfg.step_ms = 5;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;

        // Run 1: fresh state -> RT ticks -> SHM reader & JSON -> clean shutdown -> slot_A.bion gen 1.
        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.initialized() );
            CHECK( t, stage.snapshots_published() >= 1uLL );
            CHECK_EQ( t, stage.init().code(), Errc::Busy );

            CHECK( t, stage.start().ok() );
            stage.note_vision_frame( 1000000000uLL, 3u, 1u, 4.25f, 2u, 29.5f );
            // Non-monotonic timestamp must increment stale_frames and preserve monotonic capture_mono_ns.
            stage.note_vision_frame( 500000000uLL, 3u, 1u, 4.25f, 2u, 29.5f );
            const uint64_t base_ticks = stage.ticks_completed();
            CHECK( t, wait_for_ticks( stage, base_ticks + 2uLL, 2000 ) );

            telemetry::TelemetryShmReader reader( shm_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, reader.read_snapshot( 2000000000uLL, snap, attached ).ok() );
            CHECK( t, attached );
            CHECK_EQ( t, snap.abi_magic, ipc::kTelemetryMagic );
            CHECK_EQ( t, snap.abi_version, ipc::kTelemetryAbiVersion );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtInvariants ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtBionSlot ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtVision ) != 0u );
            CHECK_EQ( t, snap.active_neurons, static_cast<uint16_t>( 16u ) );
            CHECK_EQ( t, snap.vision_dropped_frames, 3u );
            CHECK_EQ( t, snap.vision_stale_frames, 2u );
            CHECK_NEAR( t, snap.vision_to_brain_p99_ms, 4.25f, 1e-4f );
            CHECK_EQ( t, snap.foa_clamp_events, 2u );
            CHECK_EQ( t, snap.vision_capture_mono_ns, 1000000000uLL );
            CHECK( t, snap.vision_brain_inject_mono_ns >= 1000000000uLL );

            std::string json;
            telemetry::format_telemetry_json( snap, json );
            CHECK( t, json.find( R"("vision":{"dropped_frames":3,"stale_frames":2)" ) != std::string::npos );
            CHECK( t, json.find( R"("foa_clamp_events":2)" ) != std::string::npos );

            CHECK( t, stage.shutdown().ok() );
            CHECK( t, stage.shutdown_completed() );
            CHECK( t, !stage.running() );
            CHECK_EQ( t, static_cast<unsigned>( stage.active_bion_slot() ),
                      static_cast<unsigned>( biocore::BionSlotId::SlotA ) );
            CHECK_EQ( t, stage.active_bion_generation(), 1uLL );
            CHECK( t, std::filesystem::exists( std::filesystem::path( state_dir ) / "slot_A.bion" ) );
            // Idempotent second shutdown.
            CHECK( t, stage.shutdown().ok() );
        }

        // Run 2: Recovery Ladder loads slot_A.bion gen 1 -> clean shutdown writes slot_B.bion gen 2.
        {
            light_ai::app::BioRuntimeStage stage2( cfg, stop, log );
            CHECK( t, stage2.init().ok() );
            CHECK_EQ( t, stage2.active_bion_generation(), 1uLL );
            CHECK( t, stage2.start().ok() );
            CHECK( t, wait_for_ticks( stage2, 2uLL, 2000 ) );
            CHECK( t, stage2.shutdown().ok() );
            CHECK_EQ( t, static_cast<unsigned>( stage2.active_bion_slot() ),
                      static_cast<unsigned>( biocore::BionSlotId::SlotB ) );
            CHECK_EQ( t, stage2.active_bion_generation(), 2uLL );
            CHECK( t, std::filesystem::exists( std::filesystem::path( state_dir ) / "slot_B.bion" ) );
        }

        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }
}  // namespace

void test_bio_runtime_stage( TestRun& t )
{
    check_disabled_and_validation( t );
    check_rt_lifecycle_shm_and_ab_recovery( t );
}
