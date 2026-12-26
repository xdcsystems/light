// SPDX-License-Identifier: MIT
// tests/test_bio_runtime_stage.cpp
// Unit tests for BioRuntimeStage, .bion v16 non-downgrade recovery/export, live ABI v3 telemetry,
// sensory spike BG-mask isolation, thermal L3 freeze, CoreIpcShm host/client, and CuriosityClient.

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "app/bio_runtime_stage.hpp"
#include "audio/curiosity_client.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "core/bion_format_v16.hpp"
#include "core/crc32c.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "core/thermal_policy.hpp"
#include "shm_reader.hpp"
#include "suites.hpp"
#include "sys/core_ipc_shm.hpp"
#include "sys/guard_shm_reader.hpp"
#include "telemetry_json.hpp"

namespace light_ai::app
{
    struct BioRuntimeStageTestPeer
    {
        void pause_arbiter() noexcept { stage.pause_bg_arbiter_state(); }
        void step_arbiter() noexcept { stage.step_bg_arbiter_tick(); }
        biocore::FastStepConfig make_step_cfg( const uint64_t mono_ns, bool& out_slow_due ) const noexcept
        {
            return stage.make_tick_step_config( mono_ns, out_slow_due );
        }
        float step_once( const biocore::FastStepConfig& step_cfg,
                         std::array<uint16_t, kMaxSensorySpikes>& idx_buf,
                         std::array<float, kMaxSensorySpikes>& cur_buf,
                         bool& out_step_ok ) noexcept
        {
            return stage.step_bio_once( step_cfg, idx_buf, cur_buf, out_step_ok );
        }
        biocore::BioEngine& engine() noexcept { return stage.engine_; }
        biocore::CpuNeonFp64Backend& backend() noexcept { return stage.backend_; }
        bool last_arbiter_paused() const noexcept { return stage.last_arbiter_paused_; }

        BioRuntimeStage& stage;
    };
}  // namespace light_ai::app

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

    bool wait_for_snapshots( const light_ai::app::BioRuntimeStage& stage, const uint64_t target, const int max_ms )
    {
        int waited = 0;
        while ( stage.snapshots_published() < target && waited < max_ms )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
            waited += 5;
        }
        return stage.snapshots_published() >= target;
    }

    Status read_snapshot_retry( telemetry::TelemetryShmReader& reader,
                                const uint64_t now_mono_ns,
                                ipc::TelemetrySnapshotShm& snap,
                                bool& attached ) noexcept
    {
        Status st {};
        for ( int attempt = 0; attempt < 25; ++attempt )
        {
            st = reader.read_snapshot( now_mono_ns, snap, attached );
            if ( st.ok() || st.code() != Errc::Busy )
                return st;
            std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
        }
        return st;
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
            cfg.core_ipc_shm_name.clear();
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
        const std::string core_ipc_name = "/light_ai_core_ipc_test_" + std::to_string( ::getpid() );

        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name = core_ipc_name;
        cfg.cpu = 5;
        cfg.rt_prio = 0;  // SCHED_OTHER in host unit tests
        cfg.step_ms = 5;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;

        // Run 1: fresh state -> sensory spikes + thermal L1/L3 -> SHM reader & JSON -> clean shutdown -> slot_A.bion gen 1.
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

            // Sensory spikes including out-of-range BG indices (>= 208) and NaN must be sanitized safely.
            const std::array<uint16_t, 5u> sp_idx = { { 0u, 17u, 207u, 208u, 255u } };
            const std::array<float, 5u> sp_cur = { { 0.5f, 0.25f, std::numeric_limits<float>::quiet_NaN(), 9.0f, 9.0f } };
            stage.note_sensory_spikes( 1000000000uLL, sp_idx.data(), sp_cur.data(), sp_idx.size() );

            core::ThermalAction act1 {};
            act1.level = core::ThermalLevel::Throttle1;
            act1.target_vision_fps = 18u;
            act1.t_policy_c = 71.5f;
            act1.ipc_update.thermal_level = 1u;
            act1.ipc_update.pause_curiosity = 1u;
            core::ThermalSample samp1 {};
            samp1.soc_c = 71.5f;
            samp1.gpu_c = 68.0f;
            stage.set_rss_kib( 24576u );
            stage.note_thermal_action( act1, samp1 );

            const uint64_t base_ticks = stage.ticks_completed();
            CHECK( t, wait_for_ticks( stage, base_ticks + 4uLL, 2000 ) );
            CHECK( t, !stage.faulted() );

            telemetry::TelemetryShmReader reader( shm_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, read_snapshot_retry( reader, 2000000000uLL, snap, attached ).ok() );
            CHECK( t, attached );
            CHECK_EQ( t, snap.abi_magic, ipc::kTelemetryMagic );
            CHECK_EQ( t, snap.abi_version, ipc::kTelemetryAbiVersion );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtInvariants ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtBg ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtCurator ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtSocialReward ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtBionSlot ) != 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtVision ) != 0u );
            CHECK_EQ( t, snap.ext_flags & ipc::kTelemExtTier1, 0u );
            CHECK_EQ( t, snap.ext_flags & ipc::kTelemExtVoice, 0u );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtTraining ) != 0u );
            CHECK_EQ( t, snap.train_session_id, 0uLL );
            CHECK_EQ( t, snap.train_state, 0u );
            CHECK_EQ( t, snap.nonfinite_mask, 0u );
            CHECK_EQ( t, snap.safe_hold_reason, 0u );
            CHECK_EQ( t, snap.active_neurons, static_cast<uint16_t>( 16u ) );
            CHECK_EQ( t, static_cast<unsigned>( snap.thermal_level ), 1u );
            CHECK_EQ( t, static_cast<unsigned>( snap.gov_state ), 1u );
            CHECK_NEAR( t, snap.temp_soc_c, 71.5f, 1e-3f );
            CHECK_NEAR( t, snap.temp_gpu_c, 68.0f, 1e-3f );
            CHECK( t, std::isfinite( snap.rt_p99_jitter_ms ) && snap.rt_p99_jitter_ms >= 0.0f );
            CHECK_NEAR( t, snap.biocore_time_scale, 0.1f, 1e-6f );
            CHECK_EQ( t, snap.rss_core_kib, 24576u );
            CHECK( t, snap.bg_theta_go > 0.0f );
            CHECK( t, snap.curator_voice_energy > 0.0f );
            CHECK_EQ( t, snap.da_stdp_gate_active, 1u );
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
            CHECK( t, json.find( R"("biocore_time_scale":0.1000)" ) != std::string::npos );

            // Thermal L3 Emergency freeze: ticks stop advancing while snapshots keep publishing with time_scale=0.
            core::ThermalAction act3 {};
            act3.level = core::ThermalLevel::Emergency;
            act3.freeze_biocore_idle = true;
            act3.target_vision_fps = 0u;
            act3.t_policy_c = 86.0f;
            act3.ipc_update.thermal_level = 3u;
            act3.ipc_update.pause_curiosity = 1u;
            act3.ipc_update.pause_voice = 1u;
            core::ThermalSample samp3 {};
            samp3.soc_c = 86.0f;
            samp3.gpu_c = 82.0f;
            stage.note_thermal_action( act3, samp3 );
            CHECK( t, stage.thermal_frozen() );
            const uint64_t snap_before = stage.snapshots_published();
            CHECK( t, wait_for_snapshots( stage, snap_before + 3uLL, 2000 ) );
            const uint64_t ticks_frozen_a = stage.ticks_completed();
            CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 2uLL, 2000 ) );
            CHECK_EQ( t, stage.ticks_completed(), ticks_frozen_a );
            CHECK( t, read_snapshot_retry( reader, 3000000000uLL, snap, attached ).ok() );
            CHECK_EQ( t, static_cast<unsigned>( snap.thermal_level ), 3u );
            CHECK_EQ( t, static_cast<unsigned>( snap.bio_phase ),
                      static_cast<unsigned>( ipc::BioPhase::DegradedFreeze ) );
            CHECK_NEAR( t, snap.biocore_time_scale, 0.0f, 1e-6f );
            CHECK_EQ( t, snap.da_stdp_gate_active, 0u );
            CHECK( t, stage.slow_stdp_runs() > 0uLL );

            CHECK( t, stage.shutdown().ok() );
            CHECK( t, stage.shutdown_completed() );
            CHECK( t, !stage.running() );
            CHECK_EQ( t, static_cast<unsigned>( stage.active_bion_slot() ),
                      static_cast<unsigned>( biocore::BionSlotId::SlotA ) );
            CHECK_EQ( t, stage.active_bion_generation(), 1uLL );
            CHECK( t, std::filesystem::exists( std::filesystem::path( state_dir ) / "slot_A.bion" ) );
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

    void check_bion_v16_recovery_and_no_downgrade( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;

        const std::string state_dir = make_temp_state_dir( "v16_roundtrip" );
        std::filesystem::create_directories( state_dir );
        const std::string shm_name = "/light_ai_bio_v16_test_" + std::to_string( ::getpid() );

        biocore::CpuNeonFp64Backend backend {};
        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 16u;
        bcfg.active_compartments = 48u;
        bcfg.active_synapses = 64u;
        CHECK( t, backend.init( bcfg ).ok() );

        bion::BionHorizonContract hc_in {};
        hc_in.certified_step_start = 0uLL;
        hc_in.valid_horizon_steps = 12000uLL;
        hc_in.current_step_idx = 0uLL;
        hc_in.dt_sec = 0.00005;
        hc_in.max_ion_drift_certified = 1.0e-12;
        hc_in.snapshot_reason = bion::kSnapshotNormal;
        hc_in.backend_pair_mask = bion::kBackendPairCpuA55VsA76;
        CHECK( t, bion::validate_horizon_contract( hc_in ).ok() );

        std::vector<uint8_t> v15_bytes;
        CHECK( t, backend.export_bion_v15_with_horizon( 5uLL, 1700000000000000000uLL, hc_in, v15_bytes ).ok() );

        const std::array<uint8_t, 16u> csr_blob = { { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 } };
        std::array<uint8_t, 4u * bion::kTier1SoaStateBytesPerNeuron + bion::kTier1MetaR2Bytes> adex_blob {};
        adex_blob.fill( 0x5Au );
        bion::Tier1SchemaMetaV16R2 meta {};
        meta.tier1_neurons = 4u;
        meta.tier1_synapses = 8u;
        bion::serialize_tier1_meta_r2_le( meta, adex_blob.data() + ( adex_blob.size() - bion::kTier1MetaR2Bytes ) );
        std::array<uint8_t, 8u * bion::kTier1SoaSynBytesPerEdge> shadow_blob {};
        shadow_blob.fill( 0xA5u );

        bion::Tier1SectionBlobs blobs {};
        blobs.csr_data = csr_blob.data();
        blobs.csr_bytes = csr_blob.size();
        blobs.adex_data = adex_blob.data();
        blobs.adex_bytes = adex_blob.size();
        blobs.shadow_data = shadow_blob.data();
        blobs.shadow_bytes = shadow_blob.size();

        const std::array<uint32_t, 3u> flags = { { 0u, bion::kSecFlagTier1SoaInt16R2, 0u } };
        // Verify zero error-path mutation and aliasing rejection on rewrap_v15_to_v16_preserving_flags.
        std::vector<uint8_t> sentinel = { 0xDEu, 0xADu, 0xBEu, 0xEFu };
        bion::Tier1SectionBlobs bad_blobs = blobs;
        bad_blobs.adex_bytes = 3u;
        CHECK( t, !bion::rewrap_v15_to_v16_preserving_flags( v15_bytes.data(), v15_bytes.size(), bad_blobs, flags, sentinel ).ok() );
        CHECK_EQ( t, sentinel.size(), 4u );
        CHECK_EQ( t, sentinel[0], 0xDEu );
        CHECK( t, !bion::rewrap_v15_to_v16_preserving_flags( v15_bytes.data(), v15_bytes.size(), blobs, flags, v15_bytes ).ok() );

        std::vector<uint8_t> v16_bytes;
        CHECK( t, bion::rewrap_v15_to_v16_preserving_flags( v15_bytes.data(), v15_bytes.size(), blobs, flags, v16_bytes ).ok() );
        CHECK( t, bion::validate_file_v16( v16_bytes.data(), v16_bytes.size() ).ok() );

        const std::filesystem::path slot_a = std::filesystem::path( state_dir ) / "slot_A.bion";
        {
            std::ofstream ofs( slot_a, std::ios::binary );
            ofs.write( reinterpret_cast<const char*>( v16_bytes.data() ), static_cast<std::streamsize>( v16_bytes.size() ) );
        }

        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name.clear();
        cfg.cpu = 5;
        cfg.rt_prio = 0;
        cfg.step_ms = 5;
        cfg.unlink_shm_on_exit = true;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK_EQ( t, static_cast<unsigned>( stage.active_bion_format() ),
                      static_cast<unsigned>( bion::BionFormatTag::V16 ) );
            CHECK_EQ( t, stage.active_bion_generation(), 5uLL );
            CHECK( t, stage.start().ok() );
            CHECK( t, wait_for_ticks( stage, 2uLL, 2000 ) );
            CHECK( t, stage.shutdown().ok() );
            CHECK_EQ( t, stage.active_bion_generation(), 6uLL );
        }

        const std::filesystem::path slot_b = std::filesystem::path( state_dir ) / "slot_B.bion";
        CHECK( t, std::filesystem::exists( slot_b ) );
        std::ifstream ifs( slot_b, std::ios::binary | std::ios::ate );
        const std::streamsize sz = ifs.tellg();
        ifs.seekg( 0 );
        std::vector<uint8_t> out_bytes( static_cast<std::size_t>( sz > 0 ? sz : 0 ) );
        if ( sz > 0 )
            ifs.read( reinterpret_cast<char*>( out_bytes.data() ), sz );

        CHECK_EQ( t, static_cast<unsigned>( bion::detect_bion_version( out_bytes.data(), out_bytes.size() ) ),
                  static_cast<unsigned>( bion::BionFormatTag::V16 ) );
        CHECK( t, bion::validate_file_v16( out_bytes.data(), out_bytes.size() ).ok() );
        bool meta_present = false;
        bion::Tier1SchemaMetaV16R2 meta_out {};
        CHECK( t, bion::extract_tier1_meta_v16( out_bytes.data(), out_bytes.size(), meta_present, meta_out ).ok() );
        CHECK( t, meta_present );
        CHECK_EQ( t, meta_out.tier1_neurons, 4u );
        CHECK_EQ( t, meta_out.tier1_synapses, 8u );
        bool hc_present = false;
        bion::BionHorizonContract hc_out {};
        CHECK( t, bion::extract_horizon_contract_v16( out_bytes.data(), out_bytes.size(), hc_present, hc_out ).ok() );
        CHECK( t, hc_present );
        CHECK_EQ( t, hc_out.valid_horizon_steps, 12000uLL );

        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }

    void check_core_ipc_shm_and_curiosity_client( TestRun& t )
    {
        const std::string shm_name = "/light_ai_core_ipc_unit_" + std::to_string( ::getpid() );
        light_ai::sys::CoreIpcShmClient client;
        CHECK( t, !client.try_attach( shm_name ) );

        light_ai::sys::CoreIpcShmHost host;
        CHECK( t, host.open( shm_name, true ).ok() );
        CHECK( t, client.try_attach( shm_name ) );

        host.publish_core_state( 12345uLL, static_cast<uint32_t>( ipc::BioPhase::SleepConsolidation ), 0u, 1u );
        ipc::ThermalPolicyUpdate upd {};
        upd.ts_mono_ns = 12345uLL;
        upd.thermal_level = 1u;
        upd.pause_curiosity = 1u;
        upd.pause_voice = 0u;
        CHECK( t, host.push_thermal_policy( upd ) );

        uint32_t bio_phase = 0u;
        uint32_t thermal_level = 0u;
        bool pause_curiosity = false;
        bool pause_voice = false;
        client.poll_core_state( bio_phase, thermal_level, pause_curiosity, pause_voice );
        CHECK_EQ( t, bio_phase, static_cast<uint32_t>( ipc::BioPhase::SleepConsolidation ) );
        CHECK_EQ( t, thermal_level, 1u );
        CHECK( t, pause_curiosity );
        CHECK( t, !pause_voice );

        client.publish_voice_state( 54321uLL, static_cast<uint32_t>( ipc::DialogFsmState::Speaking ), true, true );
        uint32_t dialog_fsm = 0u;
        uint32_t curio_en = 0u;
        uint32_t curio_facts = 0u;
        uint32_t barge_seq = 0u;
        uint32_t kws_seq = 0u;
        host.read_voice_state( dialog_fsm, curio_en, curio_facts, barge_seq, kws_seq );
        CHECK_EQ( t, dialog_fsm, static_cast<uint32_t>( ipc::DialogFsmState::Speaking ) );
        CHECK_EQ( t, barge_seq, 1u );
        CHECK_EQ( t, kws_seq, 1u );

        // Verify host restart (unlink + recreate new inode) is detected by verify_or_reattach().
        host.close();
        CHECK( t, !client.verify_or_reattach( 2000000000uLL ) );
        CHECK( t, !client.is_attached() );
        CHECK( t, host.open( shm_name, true ).ok() );
        CHECK( t, client.try_attach( shm_name ) );
        host.publish_core_state( 2000000100uLL, static_cast<uint32_t>( ipc::BioPhase::Awake ), 0u, 3u );
        client.poll_core_state( bio_phase, thermal_level, pause_curiosity, pause_voice );
        CHECK_EQ( t, thermal_level, 3u );
        CHECK( t, pause_curiosity );
        CHECK( t, pause_voice );

        // Verify same_inode == false auto-reattach (host unlink + recreate before verify_or_reattach).
        host.close();
        CHECK( t, host.open( shm_name, true ).ok() );
        CHECK( t, client.verify_or_reattach( 4000000000uLL ) );
        CHECK( t, client.is_attached() );
        host.publish_core_state( 4000000100uLL, static_cast<uint32_t>( ipc::BioPhase::Awake ), 0u, 0u );
        client.poll_core_state( bio_phase, thermal_level, pause_curiosity, pause_voice );
        CHECK_EQ( t, thermal_level, 0u );
        CHECK( t, !pause_curiosity );
        CHECK( t, !pause_voice );

        client.detach();
        host.close();

        // CuriosityClient AF_UNIX SOCK_SEQPACKET abort framing test.
        const std::string sock_path = "/tmp/light_ai_curio_client_" + std::to_string( ::getpid() ) + ".sock";
        ::unlink( sock_path.c_str() );
        const int lfd = ::socket( AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0 );
        CHECK( t, lfd >= 0 );
        sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::strncpy( addr.sun_path, sock_path.c_str(), sizeof( addr.sun_path ) - 1u );
        CHECK( t, ::bind( lfd, reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) == 0 );
        CHECK( t, ::listen( lfd, 4 ) == 0 );

        light_ai::audio::CuriosityClient cclient;
        CHECK( t, cclient.configure( sock_path ) );
        CHECK( t, cclient.send_abort_all( 999999uLL, light_ai::audio::CurioAbortReason::BargeIn ) );
        CHECK_EQ( t, cclient.aborts_sent(), 1uLL );

        const int cfd = ::accept4( lfd, nullptr, nullptr, SOCK_CLOEXEC );
        CHECK( t, cfd >= 0 );
        std::array<uint8_t, 64u> rx {};
        const ssize_t n = ::recv( cfd, rx.data(), rx.size(), 0 );
        ::close( cfd );

        CHECK_EQ( t, n, static_cast<ssize_t>( sizeof( ipc::CurioHeader ) + sizeof( ipc::CurioCmdAbortAll ) ) );
        ipc::CurioHeader hdr {};
        ipc::CurioCmdAbortAll cmd {};
        std::memcpy( &hdr, rx.data(), sizeof( hdr ) );
        std::memcpy( &cmd, rx.data() + sizeof( hdr ), sizeof( cmd ) );
        CHECK_EQ( t, hdr.magic, ipc::kCurioMagic );
        CHECK_EQ( t, hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::CmdAbortAll ) );
        CHECK_EQ( t, hdr.crc32c, ipc::curio_header_crc32c( hdr, &cmd, sizeof( cmd ) ) );
        CHECK_EQ( t, cmd.reason_code, static_cast<uint32_t>( light_ai::audio::CurioAbortReason::BargeIn ) );

        // CuriosityClient::ping() round-trip via background responder thread.
        std::thread pong_srv( [lfd]() {
            const int pfd = ::accept4( lfd, nullptr, nullptr, SOCK_CLOEXEC );
            if ( pfd < 0 )
                return;
            std::array<uint8_t, 64u> req_buf {};
            const ssize_t rn = ::recv( pfd, req_buf.data(), req_buf.size(), 0 );
            if ( rn == static_cast<ssize_t>( sizeof( ipc::CurioHeader ) + sizeof( ipc::CurioPingPong ) ) )
            {
                ipc::CurioHeader rhdr {};
                std::memcpy( &rhdr, req_buf.data(), sizeof( rhdr ) );
                ipc::CurioPingPong pong {};
                pong.ts_mono_ns = 777777uLL;
                pong.worker_rss_kib = 4096u;
                pong.active_requests = 2u;
                rhdr.msg_type = static_cast<uint16_t>( ipc::CurioMsgType::RespPong );
                rhdr.payload_len = sizeof( pong );
                rhdr.crc32c = ipc::curio_header_crc32c( rhdr, &pong, sizeof( pong ) );
                std::array<uint8_t, sizeof( ipc::CurioHeader ) + sizeof( ipc::CurioPingPong )> out_buf {};
                std::memcpy( out_buf.data(), &rhdr, sizeof( rhdr ) );
                std::memcpy( out_buf.data() + sizeof( rhdr ), &pong, sizeof( pong ) );
                static_cast<void>( ::send( pfd, out_buf.data(), out_buf.size(), MSG_NOSIGNAL ) );
            }
            ::close( pfd );
        } );
        ipc::CurioPingPong pong_out {};
        CHECK( t, cclient.ping( 555555uLL, pong_out, 500 ) );
        pong_srv.join();
        CHECK_EQ( t, pong_out.worker_rss_kib, 4096u );
        CHECK_EQ( t, pong_out.active_requests, 2u );

        ::close( lfd );
        ::unlink( sock_path.c_str() );
    }

    void check_noalloc_rewrap_and_client_hardening( TestRun& t )
    {
        // CuriosityClient::configure() must reject embedded NUL and preserve prior valid state on error.
        light_ai::audio::CuriosityClient client;
        CHECK( t, client.configure( "/tmp/valid_curio.sock" ) );
        CHECK( t, client.configured() );
        const std::string nul_path( "/tmp/bad\0sock", 13u );
        CHECK( t, !client.configure( nul_path ) );
        CHECK( t, !client.configure( "" ) );
        CHECK( t, client.configured() );

        // Zero-allocation rewrap_v15_to_v16_preserving_flags_noalloc: fails with NoSpace when undersized,
        // succeeds with zero reallocation when scratch is pre-reserved.
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 16u;
        bcfg.active_compartments = 32u;
        bcfg.active_synapses = 32u;
        CHECK( t, backend.init( bcfg ).ok() );
        std::vector<uint8_t> v15_buf;
        CHECK( t, backend.export_bion_v15( 1uLL, 1000000uLL, v15_buf ).ok() );

        const std::array<uint8_t, 64u> csr_blob { 0x11u, 0x22u, 0x33u };
        bion::Tier1SectionBlobs blobs {};
        blobs.csr_data = csr_blob.data();
        blobs.csr_bytes = csr_blob.size();
        const std::array<uint32_t, 3u> flags { 0x00u, 0x00u, 0x00u };

        std::vector<uint8_t> tiny_scratch;
        std::vector<uint8_t> out_v16 { 0xAAu, 0xBBu };
        const Status no_space_st = bion::rewrap_v15_to_v16_preserving_flags_noalloc(
            v15_buf.data(), v15_buf.size(), blobs, flags, tiny_scratch, out_v16 );
        CHECK_EQ( t, static_cast<int>( no_space_st.code() ), static_cast<int>( Errc::NoMemory ) );
        CHECK_EQ( t, out_v16.size(), 2u );
        CHECK_EQ( t, out_v16[0], static_cast<uint8_t>( 0xAAu ) );

        std::vector<uint8_t> prealloc_scratch;
        prealloc_scratch.reserve( v15_buf.size() + 65536u );
        const std::size_t cap_before = prealloc_scratch.capacity();
        const Status ok_st = bion::rewrap_v15_to_v16_preserving_flags_noalloc(
            v15_buf.data(), v15_buf.size(), blobs, flags, prealloc_scratch, out_v16 );
        CHECK( t, ok_st.ok() );
        CHECK_EQ( t, out_v16.capacity(), cap_before );
        CHECK( t, bion::validate_file_v16( out_v16.data(), out_v16.size() ).ok() );
    }

    void precreate_raw_shm( TestRun& t, const std::string& name, const std::size_t bytes, const uint8_t fill )
    {
        static_cast<void>( ::shm_unlink( name.c_str() ) );
        const int fd = ::shm_open( name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600 );
        CHECK( t, fd >= 0 );
        if ( fd < 0 )
            return;
        CHECK_EQ( t, ::ftruncate( fd, static_cast<off_t>( bytes ) ), 0 );
        void* const ptr = ::mmap( nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
        ::close( fd );
        CHECK( t, ptr != reinterpret_cast<void*>( -1 ) && ptr != nullptr );
        if ( ptr != reinterpret_cast<void*>( -1 ) && ptr != nullptr )
        {
            std::memset( ptr, fill, bytes );
            static_cast<void>( ::munmap( ptr, bytes ) );
        }
    }

    void verify_raw_shm_intact( TestRun& t,
                                const std::string& name,
                                const std::size_t expected_bytes,
                                const std::size_t check_offset,
                                const uint8_t expected_byte )
    {
        const int fd = ::shm_open( name.c_str(), O_RDONLY | O_CLOEXEC, 0 );
        CHECK( t, fd >= 0 );
        if ( fd < 0 )
            return;
        struct stat st {};
        CHECK_EQ( t, ::fstat( fd, &st ), 0 );
        CHECK_EQ( t, static_cast<std::size_t>( st.st_size ), expected_bytes );
        void* const ptr = ::mmap( nullptr, expected_bytes, PROT_READ, MAP_SHARED, fd, 0 );
        ::close( fd );
        CHECK( t, ptr != reinterpret_cast<void*>( -1 ) && ptr != nullptr );
        if ( ptr != reinterpret_cast<void*>( -1 ) && ptr != nullptr )
        {
            const auto* const bytes_ptr = static_cast<const uint8_t*>( ptr );
            CHECK_EQ( t, bytes_ptr[check_offset], expected_byte );
            static_cast<void>( ::munmap( ptr, expected_bytes ) );
        }
    }

    void check_shm_size_and_safety( TestRun& t )
    {
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( "" ) );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( "no_slash" ) );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( "/" ) );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( "/a/b" ) );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( "/." ) );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( "/.." ) );
        const std::string nul_name( "/bad\0x", 6u );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( nul_name ) );
        const std::string too_long = "/" + std::string( static_cast<std::size_t>( NAME_MAX ) + 1u, 'a' );
        CHECK( t, !light_ai::sys::is_valid_posix_shm_name( too_long ) );

        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string over_name = "/light_ai_test_over_" + std::to_string( pid );
        const std::string fresh_name = "/light_ai_test_fresh_" + std::to_string( pid );

        // Client attach never unlinks or resizes mismatched SHM segments.
        const std::size_t over_bytes = sizeof( ipc::CoreIpcShm ) * 2u;
        precreate_raw_shm( t, over_name, over_bytes, 0xA5u );
        {
            light_ai::sys::CoreIpcShmClient client;
            CHECK( t, !client.try_attach( over_name ) );
        }
        verify_raw_shm_intact( t, over_name, over_bytes, sizeof( ipc::CoreIpcShm ), 0xA5u );
        static_cast<void>( ::shm_unlink( over_name.c_str() ) );

        static_cast<void>( ::shm_unlink( fresh_name.c_str() ) );
        {
            light_ai::sys::CoreIpcShmHost host;
            CHECK( t, host.open( fresh_name, false ).ok() );
            CHECK( t, host.is_open() );
            host.close();
            CHECK( t, host.open( fresh_name, true ).ok() );
            CHECK( t, host.is_open() );
            host.close();
        }
        const int after_unlink_fd = ::shm_open( fresh_name.c_str(), O_RDONLY | O_CLOEXEC, 0 );
        CHECK( t, after_unlink_fd < 0 );
        if ( after_unlink_fd >= 0 )
            ::close( after_unlink_fd );
    }
    void check_cold_boot_rtc_and_voice_stale_guard( TestRun& t )
    {
        // Risk #25b: Cold-boot year < 2026 defers nightly SWS/REM fail-closed.
        CHECK( t, !light_ai::app::is_wall_clock_synced( 0LL ) );
        CHECK( t, !light_ai::app::allow_nightly_sleep_consolidation( 0LL ) );
        CHECK_EQ( t, light_ai::app::validated_wall_clock_ns( 0LL, 0LL ), 0uLL );

        CHECK( t, !light_ai::app::is_wall_clock_synced( -1LL ) );
        CHECK( t, !light_ai::app::is_wall_clock_synced( 1767225599LL ) );
        CHECK( t, !light_ai::app::allow_nightly_sleep_consolidation( 1767225599LL ) );
        CHECK_EQ( t, light_ai::app::validated_wall_clock_ns( 1767225599LL, 999999999LL ), 0uLL );

        // Invalid tv_nsec and int64 overflow rejected even when tv_sec >= 2026-01-01T00:00:00Z.
        CHECK_EQ( t, light_ai::app::validated_wall_clock_ns( 1767225600LL, -1LL ), 0uLL );
        CHECK_EQ( t, light_ai::app::validated_wall_clock_ns( 1767225600LL, 1000000000LL ), 0uLL );
        CHECK_EQ( t, light_ai::app::validated_wall_clock_ns( std::numeric_limits<int64_t>::max(), 0LL ), 0uLL );

        // Exact threshold 2026-01-01T00:00:00Z and valid 2026+ timestamp accepted.
        CHECK( t, light_ai::app::is_wall_clock_synced( 1767225600LL ) );
        CHECK( t, light_ai::app::allow_nightly_sleep_consolidation( 1767225600LL ) );
        CHECK_EQ( t, light_ai::app::validated_wall_clock_ns( 1767225600LL, 123LL ),
                  1767225600000000123uLL );
        CHECK( t, light_ai::app::is_wall_clock_synced( 1798033485LL ) );
        CHECK( t, light_ai::app::allow_nightly_sleep_consolidation( 1798033485LL ) );

        // Risk #25c(a): light-ai-voice OOM-kill / stale heartbeat degrades safely to zeros.
        const std::string shm_name = "/light_ai_ipc_stale_" + std::to_string( ::getpid() );
        light_ai::sys::CoreIpcShmHost host;
        light_ai::sys::CoreIpcShmClient client;
        CHECK( t, host.open( shm_name, true ).ok() );
        CHECK( t, client.try_attach( shm_name ) );
        CHECK( t, !host.is_voice_alive( 2000000000uLL, light_ai::app::kVoiceHeartbeatStaleNs ) );

        client.publish_voice_state( 1000000000uLL, 2u, false, true );
        CHECK( t, host.is_voice_alive( 2500000000uLL, light_ai::app::kVoiceHeartbeatStaleNs ) );
        CHECK( t, host.is_voice_alive( 4000000000uLL, light_ai::app::kVoiceHeartbeatStaleNs ) );
        CHECK( t, !host.is_voice_alive( 4000000001uLL, light_ai::app::kVoiceHeartbeatStaleNs ) );

        client.detach();
        host.close();

        // Stage-level nightly SWS/REM RTC/NTP gate: deferred for year < 2026, allowed once synced >= 2026.
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = make_temp_state_dir( "rtc_gate" );
        cfg.shm_name = "/light_ai_bio_rtc_gate_" + std::to_string( ::getpid() );
        cfg.core_ipc_shm_name.clear();
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        const Status deferred = stage.run_nightly_sleep_consolidation_at( 0LL );
        CHECK_EQ( t, static_cast<int>( deferred.code() ), static_cast<int>( Errc::Busy ) );
        CHECK( t, stage.sleep_deferred_rtc() );
        CHECK( t, !stage.wall_clock_synced() );
        const Status synced = stage.run_nightly_sleep_consolidation_at( 1767225600LL );
        CHECK( t, synced.ok() );
        CHECK( t, !stage.sleep_deferred_rtc() );
        CHECK( t, stage.wall_clock_synced() );
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( cfg.state_dir, ec );
    }
    void check_da_gate_self_voice_sleep_scheduler_and_periodic_ckpt( TestRun& t )
    {
        // 1. Pure nocturnal window & sleep trigger policy checks.
        const int64_t t_2026_03h = 1767225600LL + ( 3LL * 3600LL );  // 2026-01-01 03:00 UTC
        const int64_t t_2026_12h = 1767225600LL + ( 12LL * 3600LL );  // 2026-01-01 12:00 UTC
        const int64_t t_2026_23h = 1767225600LL + ( 23LL * 3600LL );  // 2026-01-01 23:00 UTC
        CHECK( t, !light_ai::app::is_in_nocturnal_window( 0LL, 2, 5 ) );
        CHECK( t, light_ai::app::is_in_nocturnal_window( t_2026_03h, 2, 5 ) );
        CHECK( t, !light_ai::app::is_in_nocturnal_window( t_2026_12h, 2, 5 ) );
        CHECK( t, light_ai::app::is_in_nocturnal_window( t_2026_23h, 23, 4 ) );
        CHECK( t, light_ai::app::is_in_nocturnal_window( t_2026_03h, 23, 4 ) );
        CHECK( t, !light_ai::app::is_in_nocturnal_window( t_2026_12h, 23, 4 ) );
        CHECK( t, !light_ai::app::is_in_nocturnal_window( t_2026_03h, -1, 5 ) );
        CHECK( t, !light_ai::app::is_in_nocturnal_window( t_2026_03h, 2, 24 ) );

        BioConfig scfg {};
        scfg.sleep_scheduler_enabled = false;
        scfg.sleep_window_start_hour_utc = 2;
        scfg.sleep_window_end_hour_utc = 5;
        scfg.sleep_min_inactivity_sec = 60u;
        const uint64_t act_ns = 1000000000uLL;
        const uint64_t idle_ok_ns = act_ns + 61000000000uLL;
        const uint64_t idle_short_ns = act_ns + 10000000000uLL;
        CHECK( t, !light_ai::app::should_trigger_nightly_sleep( t_2026_03h, idle_ok_ns, act_ns, -1LL, scfg ) );
        scfg.sleep_scheduler_enabled = true;
        CHECK( t, !light_ai::app::should_trigger_nightly_sleep( t_2026_03h, idle_short_ns, act_ns, -1LL, scfg ) );
        CHECK( t, light_ai::app::should_trigger_nightly_sleep( t_2026_03h, idle_ok_ns, act_ns, -1LL, scfg ) );
        CHECK( t, !light_ai::app::should_trigger_nightly_sleep(
                      t_2026_03h, idle_ok_ns, act_ns, t_2026_03h / 86400LL, scfg ) );

        // 2. Live BioRuntimeStage: self-voice closes da_stdp_gate, periodic checkpoint + sleep emit CmdConsolidateEpisodes.
        const std::string state_dir = make_temp_state_dir( "fix04a" );
        const std::string shm_name = "/light_ai_bio_fix04a_" + std::to_string( ::getpid() );
        const std::string ipc_name = "/light_ai_ipc_fix04a_" + std::to_string( ::getpid() );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name = ipc_name;
        cfg.cpu = 5;
        cfg.rt_prio = 0;
        cfg.step_ms = 5;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;
        cfg.sleep_scheduler_enabled = true;
        cfg.sleep_min_inactivity_sec = 0u;
        cfg.checkpoint_interval_sec = 1u;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( ipc_name ) );
        telemetry::TelemetryShmReader reader( shm_name );

        // Publish fresh voice heartbeat in Speaking state -> da_stdp_gate_active must drop to 0.
        const auto mono_now_ns = []() noexcept -> uint64_t {
            struct timespec ts {};
            return ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) == 0 )
                       ? ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL + static_cast<uint64_t>( ts.tv_nsec ) )
                       : 0uLL;
        };
        client.publish_voice_state( mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::Speaking ), false, false );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        CHECK( t, read_snapshot_retry( reader, mono_now_ns(), snap, attached ).ok() );
        CHECK_EQ( t, snap.da_stdp_gate_active, 0u );

        // Switch voice back to Idle -> da_stdp_gate_active re-opens to 1.
        client.publish_voice_state( mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, read_snapshot_retry( reader, mono_now_ns(), snap, attached ).ok() );
        CHECK_EQ( t, snap.da_stdp_gate_active, 1u );

        // Trigger nocturnal sleep via poll_nightly_sleep_if_due (runs once per day and requests paired checkpoint).
        const uint64_t now_far = mono_now_ns() + 10000000000uLL;
        CHECK( t, stage.poll_nightly_sleep_if_due( t_2026_03h, now_far ) );
        CHECK_EQ( t, stage.last_sleep_day_id(), t_2026_03h / 86400LL );
        CHECK( t, !stage.poll_nightly_sleep_if_due( t_2026_03h, now_far ) );

        // Wait for background checkpoint worker to complete the requested periodic checkpoint and push CmdConsolidateEpisodes.
        const auto ckpt_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 5000 );
        while ( stage.periodic_checkpoints_completed() < 1uLL && std::chrono::steady_clock::now() < ckpt_deadline )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        }
        CHECK( t, stage.periodic_checkpoints_completed() >= 1uLL );
        uint32_t bio_phase = 0u;
        uint32_t thermal_level = 0u;
        bool pause_curio = false;
        bool pause_voice = false;
        client.poll_core_state( bio_phase, thermal_level, pause_curio, pause_voice );
        ipc::CmdConsolidateEpisodes cmd {};
        CHECK( t, client.take_consolidate_episodes( cmd ) );
        CHECK_EQ( t, static_cast<unsigned>( cmd.run_emmc_backup ), 1u );
        CHECK( t, cmd.bion_generation_id >= 1uLL );
        CHECK( t, !client.take_consolidate_episodes( cmd ) );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }

    void check_biocore_time_scale( TestRun& t )
    {
        const biocore::FastStepConfig def_cfg {};
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, 20, false ), 0.025f, 1e-6f );
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, 10, false ), 0.05f, 1e-6f );
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, 1, false ), 0.5f, 1e-6f );
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, 1000, false ), 0.0005f, 1e-6f );
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, 0, false ), 0.5f, 1e-6f );
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, -5, false ), 0.5f, 1e-6f );
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( def_cfg, 20, true ), 0.0f, 1e-6f );

        biocore::FastStepConfig bad_k {};
        bad_k.fused_k = 0u;
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( bad_k, 20, false ), 0.0f, 1e-6f );
        biocore::FastStepConfig bad_dt {};
        bad_dt.dt_ms = std::numeric_limits<double>::quiet_NaN();
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( bad_dt, 20, false ), 0.0f, 1e-6f );
        bad_dt.dt_ms = -0.05;
        CHECK_NEAR( t, light_ai::app::compute_biocore_time_scale( bad_dt, 20, false ), 0.0f, 1e-6f );

        // Live BioRuntimeStage at default step_ms = 20 publishes 0.025f (0.0250 in telemetry JSON).
        const std::string state_dir = make_temp_state_dir( "tscale" );
        const std::string shm_name = "/light_ai_bio_tscale_test_" + std::to_string( ::getpid() );
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name.clear();
        cfg.cpu = 4;
        cfg.rt_prio = 0;
        cfg.step_ms = 20;
        cfg.neurons = 16;
        cfg.unlink_shm_on_exit = true;

        const StopFlag stop;
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );
        CHECK( t, wait_for_snapshots( stage, 3uLL, 2000 ) );

        telemetry::TelemetryShmReader reader( shm_name );
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        CHECK( t, read_snapshot_retry( reader, 2000000000uLL, snap, attached ).ok() );
        CHECK( t, attached );
        CHECK_NEAR( t, snap.biocore_time_scale, 0.025f, 1e-6f );
        std::string json;
        telemetry::format_telemetry_json( snap, json );
        CHECK( t, json.find( R"("biocore_time_scale":0.0250)" ) != std::string::npos );

        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }

    void check_bg_arbiter_locked_fail_closed( TestRun& t )
    {
        biocore::BioEngine uninit_eng {};
        biocore::SbfTimingState sbf {};
        biocore::sbf_reset( sbf );
        biocore::BgArbiterStepResult res {};
        const biocore::BgArbiterConfig cfg {};
        const biocore::BgArbiterInput in {};
        CHECK_EQ( t, uninit_eng.step_bg_arbiter_locked( cfg, in, sbf, res ).code(), Errc::Failed );

        biocore::CpuNeonFp64Backend backend {};
        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 16u;
        bcfg.active_compartments = 48u;
        bcfg.active_synapses = 64u;
        CHECK( t, backend.init( bcfg ).ok() );
        biocore::BioEngine eng {};
        CHECK( t, eng.init( backend, 16u, 48u, 64u ).ok() );

        // Corrupt BgState with NaN -> step_bg_arbiter_locked must fail closed with zero mutation.
        backend.bg_state().go[0] = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, biocore::sbf_arm( sbf, 10.0, 0.85 ).ok() );
        res.stn_brake_fired = true;
        const Status bad_st = eng.step_bg_arbiter_locked( cfg, in, sbf, res, true );
        CHECK_EQ( t, bad_st.code(), Errc::Invalid );
        CHECK_NEAR( t, sbf.elapsed_ms, 0.0, 1e-12 );
        CHECK( t, res.stn_brake_fired );

        // Verify Errc::Busy without mutation when sleep consolidation is active (non-kIdle phase).
        backend.bg_state().go[0] = 0.0;
        struct BusyHookCtx
        {
            biocore::BioEngine* eng;
            const biocore::BgArbiterConfig* cfg;
            const biocore::BgArbiterInput* in;
            biocore::SbfTimingState* sbf;
            Errc observed_code;
            bool called;
            bool sentinel_preserved;
        };
        BusyHookCtx ctx { &eng, &cfg, &in, &sbf, Errc::Ok, false, false };
        eng.set_phase_hook(
            []( const biocore::SleepPhase ph, void* const raw ) noexcept {
                auto* const c = static_cast<BusyHookCtx*>( raw );
                if ( ph == biocore::SleepPhase::kRebuilding && !c->called )
                {
                    c->called = true;
                    biocore::BgArbiterStepResult hook_res {};
                    hook_res.stn_brake_fired = true;
                    c->observed_code = c->eng->step_bg_arbiter_locked( *c->cfg, *c->in, *c->sbf, hook_res, true ).code();
                    c->sentinel_preserved = hook_res.stn_brake_fired;
                }
            },
            &ctx );
        CHECK( t, eng.run_sleep_consolidation().ok() );
        eng.set_phase_hook( nullptr, nullptr );
        CHECK( t, ctx.called );
        CHECK( t, ctx.sentinel_preserved );
        CHECK_EQ( t, ctx.observed_code, Errc::Busy );
        CHECK_NEAR( t, sbf.elapsed_ms, 0.0, 1e-12 );
    }

    void check_bg_cognitive_arbiter_wiring( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        const std::array<double, biocore::kBgChannelCount> zero_elig {};

        // Disabled stage rejects arbiter & SBF commands fail-closed.
        {
            BioConfig dis_cfg {};
            dis_cfg.enabled = false;
            light_ai::app::BioRuntimeStage dis_stage( dis_cfg, stop, log );
            CHECK( t, !dis_stage.note_bg_arbiter_input( zero_elig, 0.0, 0.0, false, false ) );
            CHECK( t, !dis_stage.request_sbf_arm( 10.0, 0.85 ) );
            CHECK( t, !dis_stage.request_sbf_reset() );
        }

        const std::string state_dir = make_temp_state_dir( "bg_arbiter" );
        const std::string shm_name = "/light_ai_bio_arb_test_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_core_ipc_arb_test_" + std::to_string( ::getpid() );

        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name = core_ipc_name;
        cfg.cpu = 4;
        cfg.rt_prio = 0;
        cfg.step_ms = 5;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        // Pre-init calls must fail closed.
        CHECK( t, !stage.note_bg_arbiter_input( zero_elig, 0.0, 0.0, false, false ) );
        CHECK( t, !stage.request_sbf_arm( 10.0, 0.85 ) );
        CHECK( t, stage.init().ok() );
        CHECK_EQ( t, stage.bg_arbiter_steps(), 0uLL );
        CHECK( t, !stage.last_stn_brake() );
        CHECK( t, stage.start().ok() );
        CHECK( t, wait_for_ticks( stage, 3uLL, 2000 ) );
        CHECK( t, stage.bg_arbiter_steps() >= 3uLL );
        CHECK( t, !stage.last_stn_brake() );

        telemetry::TelemetryShmReader reader( shm_name );
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        CHECK( t, read_snapshot_retry( reader, 2000000000uLL, snap, attached ).ok() );
        CHECK( t, attached );
        CHECK_EQ( t, static_cast<unsigned>( snap.bg_conflict_brake ), 0u );
        CHECK_EQ( t, snap.da_stdp_gate_active, 1u );

        // Post ACC hyperdirect conflict >= 0.70 -> STN brake fires, kQuietWatch, da_stdp_gate closes.
        CHECK( t, stage.note_bg_arbiter_input( zero_elig, 0.85, 0.0, false, false ) );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, stage.last_stn_brake() );
        CHECK_EQ( t, static_cast<unsigned>( stage.last_bg_directive() ),
                  static_cast<unsigned>( core::BgActionDirective::kQuietWatch ) );
        CHECK( t, !stage.last_speech_disinhibited() );
        CHECK( t, read_snapshot_retry( reader, 2500000000uLL, snap, attached ).ok() );
        CHECK_EQ( t, static_cast<unsigned>( snap.bg_conflict_brake ), 1u );
        CHECK_EQ( t, snap.da_stdp_gate_active, 0u );

        // Invalid/non-finite arbiter inputs must fail closed without mutating active conflict brake.
        const double nan_val = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !stage.note_bg_arbiter_input( zero_elig, nan_val, 0.0, false, false ) );
        CHECK( t, !stage.note_bg_arbiter_input( zero_elig, 1.2, 0.0, false, false ) );
        CHECK( t, !stage.note_bg_arbiter_input( zero_elig, 0.0, -0.1, false, false ) );
        std::array<double, biocore::kBgChannelCount> bad_elig {};
        bad_elig[0] = -0.5;
        CHECK( t, !stage.note_bg_arbiter_input( bad_elig, 0.0, 0.0, false, false ) );
        bad_elig[0] = 1.5;
        CHECK( t, !stage.note_bg_arbiter_input( bad_elig, 0.0, 0.0, false, false ) );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 2uLL, 2000 ) );
        CHECK( t, stage.last_stn_brake() );

        // Clear ACC conflict -> STN brake releases and da_stdp_gate re-opens.
        CHECK( t, stage.note_bg_arbiter_input( zero_elig, 0.0, 0.0, false, false ) );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, !stage.last_stn_brake() );
        CHECK( t, read_snapshot_retry( reader, 3000000000uLL, snap, attached ).ok() );
        CHECK_EQ( t, static_cast<unsigned>( snap.bg_conflict_brake ), 0u );
        CHECK_EQ( t, snap.da_stdp_gate_active, 1u );

        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }

    void check_bg_arbiter_speech_sbf_and_freeze( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;

        const std::string state_dir = make_temp_state_dir( "bg_arbiter_sbf" );
        const std::string shm_name = "/light_ai_bio_arb_sbf_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_core_ipc_sbf_" + std::to_string( ::getpid() );

        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name = core_ipc_name;
        cfg.cpu = 4;
        cfg.rt_prio = 0;
        cfg.step_ms = 5;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );
        CHECK( t, wait_for_ticks( stage, 3uLL, 2000 ) );

        // Non-tautological speech disinhibition: drive Ch 2 via positive social reward + eligibility,
        // then verify Speaking and speech_inhibit both transition last_speech_disinhibited true -> false.
        const double nan_val = std::numeric_limits<double>::quiet_NaN();
        light_ai::sys::CoreIpcShmClient client;
        CHECK( t, client.try_attach( core_ipc_name ) );
        const auto mono_now_ns = []() noexcept -> uint64_t {
            struct timespec ts {};
            return ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) == 0 )
                       ? ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL + static_cast<uint64_t>( ts.tv_nsec ) )
                       : 0uLL;
        };
        std::array<double, biocore::kBgChannelCount> speech_elig {};
        speech_elig[biocore::kBgChSpeechGate] = 1.0;
        CHECK( t, stage.note_bg_arbiter_input( speech_elig, 0.0, 0.0, false, false ) );
        client.publish_voice_state( mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );
        for ( uint64_t k = 0uLL; k < 35uLL && !stage.last_speech_disinhibited(); ++k )
        {
            ipc::EventSocialReward ev {};
            ev.ts_mono_ns = mono_now_ns();
            ev.episode_id = k + 1uLL;
            ev.da_social_q16 = 16384;  // +0.25 in Q16.16
            ev.knowledge_id = 1u;
            static_cast<void>( ipc::ring_try_push(
                client.shm()->voice_to_core, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), ev ) );
            CHECK( t, wait_for_ticks( stage, stage.ticks_completed() + 1uLL, 2000 ) );
        }
        CHECK( t, stage.last_speech_disinhibited() );
        CHECK( t, stage.last_bg_directive() != core::BgActionDirective::kQuietWatch );

        client.publish_voice_state( mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::Speaking ), false, false );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, !stage.last_speech_disinhibited() );

        client.publish_voice_state( mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, stage.last_speech_disinhibited() );

        CHECK( t, stage.note_bg_arbiter_input( speech_elig, 0.0, 0.0, true, false ) );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, !stage.last_speech_disinhibited() );

        // Armed SBF interval timing advances across RT ticks and fires interval_ready; invalid arm fails closed.
        CHECK( t, !stage.request_sbf_arm( 1.0, 0.85 ) );
        CHECK( t, !stage.request_sbf_arm( nan_val, 0.85 ) );
        CHECK( t, !stage.request_sbf_arm( 10.0, 0.0 ) );
        CHECK( t, stage.request_sbf_arm( 10.0, 0.85 ) );
        CHECK( t, wait_for_ticks( stage, stage.ticks_completed() + 25uLL, 3000 ) );
        CHECK( t, stage.last_sbf_interval_ready() );
        CHECK( t, stage.last_sbf_coincidence() >= 0.85f );
        CHECK( t, stage.request_sbf_reset() );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        CHECK( t, !stage.last_sbf_interval_ready() );

        // Thermal L3 freeze pauses arbiter steps and clears last_speech_disinhibited while snapshots keep publishing.
        CHECK( t, stage.note_bg_arbiter_input( speech_elig, 0.0, 0.0, false, false ) );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 2uLL, 2000 ) );
        CHECK( t, stage.last_speech_disinhibited() );
        telemetry::TelemetryShmReader reader( shm_name );
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        CHECK( t, read_snapshot_retry( reader, mono_now_ns(), snap, attached ).ok() );
        CHECK( t, attached );
        CHECK( t, snap.bg_action != static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ) );
        core::ThermalAction act3 {};
        act3.level = core::ThermalLevel::Emergency;
        act3.freeze_biocore_idle = true;
        act3.t_policy_c = 86.0f;
        core::ThermalSample samp3 {};
        samp3.soc_c = 86.0f;
        stage.note_thermal_action( act3, samp3 );
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
        const uint64_t steps_frozen = stage.bg_arbiter_steps();
        CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 2uLL, 2000 ) );
        CHECK_EQ( t, stage.bg_arbiter_steps(), steps_frozen );
        CHECK( t, !stage.last_speech_disinhibited() );
        CHECK_EQ( t, static_cast<unsigned>( stage.last_bg_directive() ),
                  static_cast<unsigned>( core::BgActionDirective::kQuietWatch ) );
        CHECK( t, read_snapshot_retry( reader, mono_now_ns(), snap, attached ).ok() );
        CHECK( t, attached );
        CHECK_EQ( t, static_cast<unsigned>( snap.bg_action ),
                  static_cast<unsigned>( core::BgActionDirective::kQuietWatch ) );

        client.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }

    light_ai::app::MemoryBridgeEntry make_test_bridge_entry( const uint64_t t0_key,
                                                             const uint32_t t1_attr,
                                                             const int64_t rowid,
                                                             const uint8_t trust,
                                                             const uint8_t modality,
                                                             const bool quarantined ) noexcept
    {
        light_ai::app::MemoryBridgeEntry e {};
        e.tier0_key = t0_key;
        e.tier1_attr_id = t1_attr;
        e.sqlite_rowid = rowid;
        e.source_trust = trust;
        e.context_modality = modality;
        e.quarantined = quarantined;
        return e;
    }

    uint64_t test_mono_now_ns() noexcept
    {
        struct timespec ts {};
        return ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) == 0 )
                   ? ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL + static_cast<uint64_t>( ts.tv_nsec ) )
                   : 0uLL;
    }

    BioConfig make_small_mem_bridge_cfg( const std::string& state_dir,
                                         const std::string& shm_name,
                                         const std::string& core_ipc_name )
    {
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = shm_name;
        cfg.core_ipc_shm_name = core_ipc_name;
        cfg.cpu = 4;
        cfg.rt_prio = 0;
        cfg.step_ms = 5;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;
        return cfg;
    }

    void check_memory_bridge_lifecycle_and_trust( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string state_dir = make_temp_state_dir( "mem_trust" );
        const std::string shm_name = "/light_ai_mem_trust_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( state_dir, shm_name, "" );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        light_ai::app::MemoryBridgeEntry evicted {};
        bool did_evict = true;
        const light_ai::app::MemoryBridgeEntry e_trusted =
            make_test_bridge_entry( 1001uLL, 10u, 501LL, 0u, light_ai::app::kMemoryModalityVoice, false );
        CHECK( t, !stage.register_memory_episode( e_trusted, evicted, did_evict ).ok() );
        CHECK( t, !did_evict );
        CHECK_EQ( t, stage.memory_bridge_size(), static_cast<std::size_t>( 0u ) );

        CHECK( t, stage.init().ok() );
        CHECK_EQ( t, stage.memory_bridge_size(), static_cast<std::size_t>( 0u ) );
        CHECK( t, stage.register_memory_episode( e_trusted, evicted, did_evict ).ok() );
        CHECK( t, !did_evict );

        const light_ai::app::MemoryBridgeEntry e_web = make_test_bridge_entry(
            1002uLL, 20u, 502LL, light_ai::app::kMemoryTrustUntrustedWeb, light_ai::app::kMemoryModalityFused, false );
        CHECK( t, stage.register_memory_episode( e_web, evicted, did_evict ).ok() );
        CHECK_EQ( t, stage.memory_bridge_size(), static_cast<std::size_t>( 2u ) );

        light_ai::app::MemoryBridgeEntry out {};
        CHECK( t, stage.find_memory_episode_by_tier0_key( 1001uLL, out ).ok() );
        CHECK_EQ( t, out.tier1_attr_id, 10u );
        CHECK_EQ( t, out.sqlite_rowid, 501LL );
        CHECK( t, stage.find_trusted_memory_episode_for_modality( 1001uLL, light_ai::app::kMemoryModalityVoice, out ).ok() );
        CHECK_EQ( t, out.tier0_key, 1001uLL );

        // Wrong modality and untrusted web quarantine must fail closed without mutating out.
        out.tier1_attr_id = 777u;
        CHECK( t, !stage.find_trusted_memory_episode_for_modality( 1001uLL, light_ai::app::kMemoryModalityVision, out ).ok() );
        CHECK_EQ( t, out.tier1_attr_id, 777u );
        CHECK( t, !stage.find_trusted_memory_episode( 1002uLL, out ).ok() );
        CHECK_EQ( t, out.tier1_attr_id, 777u );
        CHECK( t, stage.find_memory_episode_by_tier0_key( 1002uLL, out ).ok() );
        CHECK( t, out.quarantined );

        CHECK( t, stage.shutdown().ok() );
        CHECK_EQ( t, stage.memory_bridge_size(), static_cast<std::size_t>( 0u ) );
        std::error_code ec1;
        std::filesystem::remove_all( state_dir, ec1 );
    }

    void check_memory_bridge_two_phase_remap_and_ipc( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string state_dir = make_temp_state_dir( "mem_remap" );
        const std::string shm_name = "/light_ai_mem_remap_" + std::to_string( ::getpid() );
        const std::string ipc_name = "/light_ai_mem_ipc_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( state_dir, shm_name, ipc_name );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );

        light_ai::sys::CoreIpcShmClient client;
        CHECK( t, client.try_attach( ipc_name ) );
        client.publish_voice_state( test_mono_now_ns(), 0u, false, false );

        light_ai::app::MemoryBridgeEntry evicted {};
        bool did_evict = false;
        CHECK( t, stage.register_memory_episode(
                      make_test_bridge_entry( 2001uLL, 10u, 601LL, 0u, light_ai::app::kMemoryModalityVoice, false ),
                      evicted,
                      did_evict )
                      .ok() );
        CHECK( t, stage.register_memory_episode(
                      make_test_bridge_entry( 2002uLL, 20u, 602LL, 0u, light_ai::app::kMemoryModalityFused, false ),
                      evicted,
                      did_evict )
                      .ok() );

        const uint64_t next_gen = stage.active_bion_generation() + 1uLL;
        const std::array<light_ai::app::Tier1RemapPair, 2u> pairs { { { 10u, 101u }, { 20u, 202u } } };
        CHECK( t, stage.stage_memory_tier1_remap( pairs.data(), pairs.size(), next_gen, 0.98, true ).ok() );

        // Pre-commit: live index must still resolve old attr_ids (no premature mutation).
        light_ai::app::MemoryBridgeEntry out {};
        CHECK( t, stage.find_memory_episode_by_tier1_attr( 10u, out ).ok() );
        CHECK_EQ( t, out.tier0_key, 2001uLL );
        CHECK( t, !stage.find_memory_episode_by_tier1_attr( 101u, out ).ok() );

        CHECK( t, stage.start().ok() );
        const uint64_t ckpt_before = stage.periodic_checkpoints_completed();
        stage.request_periodic_checkpoint( false );
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 2000 );
        while ( stage.periodic_checkpoints_completed() == ckpt_before && std::chrono::steady_clock::now() < deadline )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        CHECK( t, stage.periodic_checkpoints_completed() > ckpt_before );
        CHECK_EQ( t, stage.memory_remap_commits(), 1uLL );
        CHECK_EQ( t, stage.memory_bridge_last_committed_gen(), next_gen );
        CHECK( t, stage.memory_remap_publishes() >= 1uLL );

        // Post-commit: live index resolves new attr_ids and CoreIpcShmClient receives the batch.
        CHECK( t, stage.find_memory_episode_by_tier1_attr( 101u, out ).ok() );
        CHECK_EQ( t, out.tier0_key, 2001uLL );
        CHECK( t, stage.find_memory_episode_by_tier1_attr( 202u, out ).ok() );
        CHECK_EQ( t, out.tier0_key, 2002uLL );
        CHECK( t, !stage.find_memory_episode_by_tier1_attr( 10u, out ).ok() );

        ipc::MemoryRemapMailbox batch {};
        bool resync = false;
        CHECK( t, client.try_poll_remap_batch( batch, resync ) );
        CHECK_EQ( t, batch.bion_generation_id, next_gen );
        CHECK_EQ( t, batch.entry_count, 2u );
        CHECK_EQ( t, batch.entries[0].old_attr_id, 10u );
        CHECK_EQ( t, batch.entries[0].new_attr_id, 101u );
        CHECK_EQ( t, batch.entries[1].old_attr_id, 20u );
        CHECK_EQ( t, batch.entries[1].new_attr_id, 202u );
        CHECK( t, client.ack_remap_batch( test_mono_now_ns(), next_gen, 0u ).ok() );

        // Voice restart resync: detach and re-attach (bumps voice_epoch), verify automatic re-publish.
        const uint64_t pubs_before_restart = stage.memory_remap_publishes();
        client.detach();
        light_ai::sys::CoreIpcShmClient client2;
        CHECK( t, client2.try_attach( ipc_name ) );
        client2.publish_voice_state( test_mono_now_ns(), 0u, false, false );
        const auto resync_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds( 2000 );
        while ( stage.memory_remap_publishes() == pubs_before_restart && std::chrono::steady_clock::now() < resync_dl )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        CHECK( t, stage.memory_remap_publishes() > pubs_before_restart );
        ipc::MemoryRemapMailbox batch2 {};
        bool resync2 = false;
        CHECK( t, client2.try_poll_remap_batch( batch2, resync2 ) );
        CHECK_EQ( t, batch2.bion_generation_id, next_gen );
        CHECK_EQ( t, batch2.entry_count, 2u );
        client2.detach();
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec1;
        std::filesystem::remove_all( state_dir, ec1 );
    }

    void check_memory_bridge_remap_fail_closed_and_discard( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string state_dir = make_temp_state_dir( "mem_fail" );
        const std::string shm_name = "/light_ai_mem_fail_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( state_dir, shm_name, "" );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );

        light_ai::app::MemoryBridgeEntry evicted {};
        bool did_evict = false;
        CHECK( t, stage.register_memory_episode(
                      make_test_bridge_entry( 3001uLL, 30u, 701LL, 0u, light_ai::app::kMemoryModalityVoice, false ),
                      evicted,
                      did_evict )
                      .ok() );

        const uint64_t next_gen = stage.active_bion_generation() + 1uLL;
        const std::array<light_ai::app::Tier1RemapPair, 1u> pairs { { { 30u, 303u } } };
        CHECK( t, !stage.stage_memory_tier1_remap( pairs.data(), pairs.size(), next_gen, 0.90, true ).ok() );
        CHECK( t, !stage.stage_memory_tier1_remap( pairs.data(), pairs.size(), next_gen, 0.99, false ).ok() );

        // Stage for a mismatched generation, trigger checkpoint: must discard fail-closed without mutating index.
        CHECK( t, stage.stage_memory_tier1_remap( pairs.data(), pairs.size(), next_gen + 99uLL, 0.99, true ).ok() );
        CHECK( t, stage.start().ok() );
        const uint64_t ckpt_before = stage.periodic_checkpoints_completed();
        stage.request_periodic_checkpoint( false );
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 2000 );
        while ( stage.periodic_checkpoints_completed() == ckpt_before && std::chrono::steady_clock::now() < deadline )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        CHECK( t, stage.periodic_checkpoints_completed() > ckpt_before );
        CHECK_EQ( t, stage.memory_remap_commits(), 0uLL );
        light_ai::app::MemoryBridgeEntry out {};
        CHECK( t, stage.find_memory_episode_by_tier1_attr( 30u, out ).ok() );
        CHECK_EQ( t, out.tier0_key, 3001uLL );
        CHECK( t, !stage.find_memory_episode_by_tier1_attr( 303u, out ).ok() );

        // Explicit discard before a matching-generation checkpoint must prevent commit.
        const uint64_t match_gen = stage.active_bion_generation() + 1uLL;
        CHECK( t, stage.stage_memory_tier1_remap( pairs.data(), pairs.size(), match_gen, 0.99, true ).ok() );
        // Rejected stage (low jaccard) must fail closed without mutating the already-staged remap.
        CHECK( t, !stage.stage_memory_tier1_remap( pairs.data(), pairs.size(), match_gen, 0.50, true ).ok() );
        stage.discard_memory_tier1_remap();
        const uint64_t ckpt_before2 = stage.periodic_checkpoints_completed();
        stage.request_periodic_checkpoint( false );
        const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::milliseconds( 2000 );
        while ( stage.periodic_checkpoints_completed() == ckpt_before2 && std::chrono::steady_clock::now() < deadline2 )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        CHECK( t, stage.periodic_checkpoints_completed() > ckpt_before2 );
        CHECK_EQ( t, stage.memory_remap_commits(), 0uLL );
        CHECK( t, stage.find_memory_episode_by_tier1_attr( 30u, out ).ok() );
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec1;
        std::filesystem::remove_all( state_dir, ec1 );
    }

    biocore::BgArbiterInput make_pr_fix_06c_bg_input() noexcept
    {
        biocore::BgArbiterInput in {};
        in.eligibility[biocore::kBgChSpeechGate] = 1.0;
        in.dt_ms = 20.0;
        return in;
    }

    bool backend_has_nonzero_elig( const biocore::CpuNeonFp64Backend& backend ) noexcept
    {
        const auto& elig = backend.e_ij_view();
        for ( std::size_t idx = 0u; idx < backend.active_synapses(); ++idx )
        {
            if ( std::abs( elig[idx] ) > 1e-12 )
                return true;
        }
        return false;
    }

    void prime_engine_eligibility( TestRun& t, biocore::BioEngine& engine )
    {
        const uint16_t drive_idx[4] = { 0u, 1u, 2u, 3u };
        const float drive_cur[4] = { 45.0f, 45.0f, 45.0f, 45.0f };
        const biocore::SensorySpikeBatch drive { drive_idx, 4u, drive_cur, 4u };
        const biocore::FastStepConfig build_elig { 0.05, 10u, 0.0f, 1u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        for ( int step = 0; step < 8; ++step )
            CHECK( t, engine.step_fused( build_elig, drive, metrics ).ok() );
    }

    void prime_backend_eligibility( TestRun& t, biocore::CpuNeonFp64Backend& backend )
    {
        const uint16_t drive_idx[4] = { 0u, 1u, 2u, 3u };
        const float drive_cur[4] = { 45.0f, 45.0f, 45.0f, 45.0f };
        const biocore::SensorySpikeBatch drive { drive_idx, 4u, drive_cur, 4u };
        const biocore::FastStepConfig build_elig { 0.05, 10u, 0.0f, 1u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        for ( int step = 0; step < 8; ++step )
            CHECK( t, backend.step_fused( build_elig, drive, -1, -1, metrics ).ok() );
    }

    ipc::EventSocialReward make_social_reward_event( const uint64_t episode_id, const int32_t da_q16 ) noexcept
    {
        ipc::EventSocialReward ev {};
        ev.ts_mono_ns = episode_id * 1000uLL;
        ev.episode_id = episode_id;
        ev.da_social_q16 = da_q16;
        ev.knowledge_id = 1u;
        return ev;
    }

    void verify_steady_zero_da_ticks_and_bion_rpe( TestRun& t,
                                                   biocore::BioEngine& engine,
                                                   const biocore::CpuNeonFp64Backend& backend )
    {
        std::vector<double> w_locked( backend.active_synapses(), 0.0 );
        for ( std::size_t idx = 0u; idx < w_locked.size(); ++idx )
            w_locked[idx] = backend.synapse_weight( idx );
        const auto go_locked = backend.bg_state().go;
        const auto no_go_locked = backend.bg_state().no_go;

        const biocore::BgArbiterConfig bg_cfg {};
        const biocore::BgArbiterInput bg_in = make_pr_fix_06c_bg_input();
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const biocore::FastStepConfig slow_zero { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        for ( int tick = 0; tick < 55; ++tick )
        {
            CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
            CHECK( t, engine.step_fused( slow_zero, biocore::SensorySpikeBatch {}, metrics ).ok() );
        }
        for ( std::size_t idx = 0u; idx < w_locked.size(); ++idx )
            CHECK_EQ( t, backend.synapse_weight( idx ), w_locked[idx] );
        for ( std::size_t ch = 0u; ch < biocore::kBgChannelCount; ++ch )
        {
            CHECK_EQ( t, backend.bg_state().go[ch], go_locked[ch] );
            CHECK_EQ( t, backend.bg_state().no_go[ch], no_go_locked[ch] );
        }

        std::vector<uint8_t> bion_bytes;
        CHECK( t, engine.export_bion_v15_locked( 1uLL, 1767225600000000000uLL, bion_bytes ).ok() );
        biocore::CpuNeonFp64Backend reloaded {};
        CHECK( t, reloaded.import_bion_v15( bion_bytes.data(), bion_bytes.size() ).ok() );
        CHECK_EQ( t, reloaded.bg_state().rpe, 0.0 );
    }

    void check_pr_fix_06c_single_reward_and_bion_rpe( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::CpuNeonFp64Backend ref_backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr };
        CHECK( t, backend.init( icfg ).ok() );
        CHECK( t, ref_backend.init( icfg ).ok() );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );

        prime_engine_eligibility( t, engine );
        prime_backend_eligibility( t, ref_backend );
        CHECK( t, backend_has_nonzero_elig( backend ) );

        CHECK( t, engine.queue_social_reward( make_social_reward_event( 1uLL, 6554 ) ).ok() );
        const float exact_da = engine.pending_social_reward_da();
        CHECK_NEAR( t, exact_da, 0.10f, 1e-4f );

        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const double go_before = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, engine.step_bg_arbiter_locked( biocore::BgArbiterConfig {}, make_pr_fix_06c_bg_input(), sbf, bg_res, true ).ok() );
        CHECK( t, backend.bg_state().go[biocore::kBgChSpeechGate] > go_before );
        CHECK_EQ( t, backend.bg_state().rpe, 0.0 );

        const biocore::FastStepConfig slow_zero { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        const biocore::FastStepConfig slow_ref { 0.05, 10u, exact_da, 1u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics m_eng {};
        biocore::FastStepMetrics m_ref {};
        CHECK( t, engine.step_fused( slow_zero, biocore::SensorySpikeBatch {}, m_eng ).ok() );
        CHECK( t, ref_backend.step_fused( slow_ref, biocore::SensorySpikeBatch {}, -1, -1, m_ref ).ok() );
        CHECK( t, !engine.has_pending_social_reward() );
        CHECK_EQ( t, backend.bg_state().rpe, 0.0 );

        for ( std::size_t idx = 0u; idx < backend.active_synapses(); ++idx )
        {
            CHECK_EQ( t, backend.synapse_weight( idx ), ref_backend.synapse_weight( idx ) );
            CHECK_EQ( t, backend.e_ij_view()[idx], 0.0 );
        }
        verify_steady_zero_da_ticks_and_bion_rpe( t, engine, backend );
    }

    void check_pr_fix_06c_legacy_bion_rpe_ignored( TestRun& t )
    {
        biocore::CpuNeonFp64Backend src {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr };
        CHECK( t, src.init( icfg ).ok() );
        src.bg_state().rpe = 0.25;
        std::vector<uint8_t> legacy_bytes;
        CHECK( t, src.export_bion_v15( 2uLL, 1767225600000000000uLL, legacy_bytes ).ok() );

        biocore::CpuNeonFp64Backend loaded {};
        CHECK( t, loaded.import_bion_v15( legacy_bytes.data(), legacy_bytes.size() ).ok() );
        CHECK_EQ( t, loaded.bg_state().rpe, 0.25 );

        biocore::BioEngine engine {};
        CHECK( t, engine.init( loaded, 16u, 48u, 64u ).ok() );
        prime_engine_eligibility( t, engine );
        CHECK( t, backend_has_nonzero_elig( loaded ) );

        std::vector<double> w_before( loaded.active_synapses(), 0.0 );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            w_before[idx] = loaded.synapse_weight( idx );
        const auto go_before = loaded.bg_state().go;
        const auto no_go_before = loaded.bg_state().no_go;

        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        CHECK( t, engine.step_bg_arbiter_locked( biocore::BgArbiterConfig {}, make_pr_fix_06c_bg_input(), sbf, bg_res, true ).ok() );
        CHECK_EQ( t, loaded.bg_state().rpe, 0.0 );

        const biocore::FastStepConfig slow_zero { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        CHECK( t, engine.step_fused( slow_zero, biocore::SensorySpikeBatch {}, metrics ).ok() );

        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            CHECK_EQ( t, loaded.synapse_weight( idx ), w_before[idx] );
        for ( std::size_t ch = 0u; ch < biocore::kBgChannelCount; ++ch )
        {
            CHECK_EQ( t, loaded.bg_state().go[ch], go_before[ch] );
            CHECK_EQ( t, loaded.bg_state().no_go[ch], no_go_before[ch] );
        }
    }

    void check_pr_fix_06c_closed_gate_wait( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr };
        CHECK( t, backend.init( icfg ).ok() );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        prime_engine_eligibility( t, engine );
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 2uLL, 6554 ) ).ok() );

        std::vector<double> w_before( backend.active_synapses(), 0.0 );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            w_before[idx] = backend.synapse_weight( idx );
        const double go_initial = backend.bg_state().go[biocore::kBgChSpeechGate];

        const biocore::BgArbiterConfig bg_cfg {};
        const biocore::BgArbiterInput bg_in = make_pr_fix_06c_bg_input();
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const biocore::FastStepConfig closed_gate { 0.05, 10u, 0.0f, 0u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        double go_after_first = 0.0;
        for ( int tick = 0; tick < 5; ++tick )
        {
            CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
            if ( tick == 0 )
                go_after_first = backend.bg_state().go[biocore::kBgChSpeechGate];
            CHECK_EQ( t, backend.bg_state().go[biocore::kBgChSpeechGate], go_after_first );
            CHECK( t, engine.step_fused( closed_gate, biocore::SensorySpikeBatch {}, metrics ).ok() );
            CHECK( t, engine.has_pending_social_reward() );
        }
        CHECK( t, go_after_first > go_initial );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            CHECK_EQ( t, backend.synapse_weight( idx ), w_before[idx] );

        const biocore::FastStepConfig open_gate { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        CHECK_EQ( t, backend.bg_state().go[biocore::kBgChSpeechGate], go_after_first );
        CHECK( t, engine.step_fused( open_gate, biocore::SensorySpikeBatch {}, metrics ).ok() );
        CHECK( t, !engine.has_pending_social_reward() );
        bool any_w_changed = false;
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            any_w_changed = any_w_changed || ( backend.synapse_weight( idx ) != w_before[idx] );
        CHECK( t, any_w_changed );
    }

    void check_pr_fix_06c_invalid_step_retry( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr };
        CHECK( t, backend.init( icfg ).ok() );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        prime_engine_eligibility( t, engine );
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 3uLL, 6554 ) ).ok() );

        const biocore::BgArbiterConfig bg_cfg {};
        const biocore::BgArbiterInput bg_in = make_pr_fix_06c_bg_input();
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const double go_before = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        const double go_after_first = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, go_after_first > go_before );

        const biocore::FastStepConfig open_gate { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        const biocore::SensorySpikeBatch bad_spikes { nullptr, 1u, nullptr, 1u };
        biocore::FastStepMetrics metrics {};
        const Status bad_st = engine.step_fused( open_gate, bad_spikes, metrics );
        CHECK_EQ( t, static_cast<int>( bad_st.code() ), static_cast<int>( Errc::Invalid ) );
        CHECK( t, engine.has_pending_social_reward() );

        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        CHECK_EQ( t, backend.bg_state().go[biocore::kBgChSpeechGate], go_after_first );
        CHECK( t, engine.step_fused( open_gate, biocore::SensorySpikeBatch {}, metrics ).ok() );
        CHECK( t, !engine.has_pending_social_reward() );
    }

    void check_pr_fix_06c_arbiter_paused_gate_closed( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        const std::string state_dir = make_temp_state_dir( "fix06c_paused_gate" );

        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = state_dir;
        cfg.shm_name = "/light_ai_bio_rt_fix06c_" + std::to_string( ::getpid() );
        cfg.core_ipc_shm_name.clear();
        cfg.cpu = 5;
        cfg.rt_prio = 0;
        cfg.step_ms = 20;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        light_ai::app::BioRuntimeStageTestPeer peer { stage };
        std::array<double, biocore::kBgChannelCount> elig {};
        elig[biocore::kBgChSpeechGate] = 1.0;
        CHECK( t, stage.note_bg_arbiter_input( elig, 0.0, 0.0, false, false ) );
        prime_engine_eligibility( t, peer.engine() );
        CHECK( t, peer.engine().queue_social_reward( make_social_reward_event( 4uLL, 6554 ) ).ok() );

        std::vector<double> w_before( 64u, 0.0 );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            w_before[idx] = peer.backend().synapse_weight( idx );
        const double go_before = peer.backend().bg_state().go[biocore::kBgChSpeechGate];
        const uint64_t steps_before = stage.bg_arbiter_steps();

        // Tick 1: arbiter paused earlier in this tick, while phase is already kIdle and not frozen.
        peer.pause_arbiter();
        CHECK( t, peer.last_arbiter_paused() );
        CHECK_EQ( t, static_cast<int>( peer.engine().phase() ), static_cast<int>( biocore::SleepPhase::kIdle ) );

        bool slow_due = true;
        const biocore::FastStepConfig paused_cfg = peer.make_step_cfg( 100'000'000uLL, slow_due );
        CHECK_EQ( t, paused_cfg.da_stdp_gate, 0u );
        CHECK_EQ( t, paused_cfg.da_delta, 0.0f );
        CHECK_EQ( t, paused_cfg.run_slow_stdp, 0u );
        CHECK( t, !slow_due );

        std::array<uint16_t, light_ai::app::kMaxSensorySpikes> idx_buf {};
        std::array<float, light_ai::app::kMaxSensorySpikes> cur_buf {};
        bool step_ok = false;
        (void)peer.step_once( paused_cfg, idx_buf, cur_buf, step_ok );
        CHECK( t, step_ok );
        CHECK( t, peer.engine().has_pending_social_reward() );
        CHECK_EQ( t, peer.backend().bg_state().go[biocore::kBgChSpeechGate], go_before );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            CHECK_EQ( t, peer.backend().synapse_weight( idx ), w_before[idx] );

        // Tick 2: arbiter runs, clears last_arbiter_paused_, updates go/no_go once, then gate opens for 1 pass.
        peer.step_arbiter();
        CHECK( t, !peer.last_arbiter_paused() );
        CHECK_EQ( t, stage.bg_arbiter_steps(), steps_before + 1uLL );
        const double go_after = peer.backend().bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, go_after > go_before );

        const biocore::FastStepConfig open_cfg = peer.make_step_cfg( 120'000'000uLL, slow_due );
        CHECK_EQ( t, open_cfg.da_stdp_gate, 1u );
        CHECK_EQ( t, open_cfg.run_slow_stdp, 1u );
        CHECK( t, slow_due );

        step_ok = false;
        (void)peer.step_once( open_cfg, idx_buf, cur_buf, step_ok );
        CHECK( t, step_ok );
        CHECK( t, !peer.engine().has_pending_social_reward() );
        bool any_w_changed = false;
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            any_w_changed = any_w_changed || ( peer.backend().synapse_weight( idx ) != w_before[idx] );
        CHECK( t, any_w_changed );

        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( state_dir, ec );
    }

    void check_pr_fix_06c_timeout_step_retry( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr, 64u, 64u, 64u, false };
        CHECK( t, backend.init( icfg ).ok() );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        prime_engine_eligibility( t, engine );
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 5uLL, 6554 ) ).ok() );

        std::vector<double> w_before( 64u, 0.0 );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            w_before[idx] = backend.synapse_weight( idx );

        const biocore::BgArbiterConfig bg_cfg {};
        const biocore::BgArbiterInput bg_in = make_pr_fix_06c_bg_input();
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const double go_before = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        const double go_after_first = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, go_after_first > go_before );

        const int efd = ::eventfd( 0u, EFD_CLOEXEC );
        CHECK( t, efd >= 0 );
        const biocore::FastStepConfig open_gate { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        const Status timeout_st =
            engine.step_fused( open_gate, biocore::SensorySpikeBatch {}, efd, efd, metrics );
        if ( efd >= 0 )
            ::close( efd );

        CHECK_EQ( t, static_cast<int>( timeout_st.code() ), static_cast<int>( Errc::Timeout ) );
        CHECK( t, engine.has_pending_social_reward() );
        CHECK( t, engine.pending_social_reward_da() > 0.0f );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            CHECK_EQ( t, backend.synapse_weight( idx ), w_before[idx] );

        // Next tick: arbiter must not re-apply to go/no_go; successful step consumes reward once.
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        CHECK_EQ( t, backend.bg_state().go[biocore::kBgChSpeechGate], go_after_first );
        CHECK( t, engine.step_fused( open_gate, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        CHECK( t, !engine.has_pending_social_reward() );
        bool any_w_changed = false;
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            any_w_changed = any_w_changed || ( backend.synapse_weight( idx ) != w_before[idx] );
        CHECK( t, any_w_changed );
    }

    void check_pr_fix_06c_blowup_clears_arbiter_applied( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr };
        CHECK( t, backend.init( icfg ).ok() );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        prime_engine_eligibility( t, engine );

        const biocore::BgArbiterConfig bg_cfg {};
        const biocore::BgArbiterInput bg_in = make_pr_fix_06c_bg_input();
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const double go_initial = backend.bg_state().go[biocore::kBgChSpeechGate];

        // Queue r1 and apply to BG arbiter so pending_social_bg_applied_da_ == r1.
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 6uLL, 6554 ) ).ok() );
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        const double go_after_r1 = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, go_after_r1 > go_initial );

        // Trigger pre-NaN stiff blow-up sentinel.
        const std::array<uint16_t, 1u> stiff_idx { 2u };
        const std::array<float, 1u> stiff_cur { 2000.0f };
        const biocore::SensorySpikeBatch stiff_spikes { stiff_idx.data(), 1u, stiff_cur.data(), 1u };
        const biocore::FastStepConfig open_gate { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        const Status blowup_st = engine.step_fused( open_gate, stiff_spikes, metrics );
        CHECK_EQ( t, static_cast<int>( blowup_st.code() ), static_cast<int>( Errc::BlowUpDetected ) );
        CHECK( t, engine.faulted() );
        CHECK( t, !engine.has_pending_social_reward() );
        CHECK_EQ( t, engine.pending_social_reward_da(), 0.0f );

        // Drain postmortem and reset fault latch; queueing the same r2 must apply full delta to go/no_go.
        const std::string pm_dir = make_temp_state_dir( "fix06c_blowup_pm" );
        std::error_code ec;
        std::filesystem::create_directories( pm_dir, ec );
        std::string pm_path {};
        CHECK( t, engine.drain_postmortem( pm_dir, pm_path ).ok() );
        std::filesystem::remove_all( pm_dir, ec );
        CHECK( t, engine.reset_fault_latch().ok() );

        const double go_before_r2 = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 7uLL, 6554 ) ).ok() );
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        const double go_after_r2 = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK_NEAR( t, ( go_after_r2 - go_before_r2 ), ( go_after_r1 - go_initial ), 1.0e-12 );
    }

    void check_pr_fix_06c_second_reward_while_gate_closed( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::CpuNeonFp64Backend ref_backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 20u, nullptr };
        CHECK( t, backend.init( icfg ).ok() );
        CHECK( t, ref_backend.init( icfg ).ok() );
        biocore::BioEngine engine {};
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        prime_engine_eligibility( t, engine );
        prime_backend_eligibility( t, ref_backend );

        const biocore::BgArbiterConfig bg_cfg {};
        const biocore::BgArbiterInput bg_in = make_pr_fix_06c_bg_input();
        biocore::SbfTimingState sbf {};
        biocore::BgArbiterStepResult bg_res {};
        const biocore::FastStepConfig closed_gate { 0.05, 10u, 0.0f, 0u, 0u, { 0u, 0u } };
        const biocore::FastStepConfig open_gate { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};

        // Tick 1 (closed gate): r1 (+0.10) applied to go/no_go once, not yet to weights.
        const double go_initial = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 8uLL, 6554 ) ).ok() );
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        const double go_after_r1 = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, go_after_r1 > go_initial );
        CHECK( t, engine.step_fused( closed_gate, biocore::SensorySpikeBatch {}, metrics ).ok() );
        CHECK( t, engine.has_pending_social_reward() );

        // Tick 2 (closed gate): r2 (+0.05) arrives; arbiter applies only r2 delta (no double-apply of r1).
        CHECK( t, engine.queue_social_reward( make_social_reward_event( 9uLL, 3277 ) ).ok() );
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        const double go_after_r2 = backend.bg_state().go[biocore::kBgChSpeechGate];
        CHECK( t, go_after_r2 > go_after_r1 );
        CHECK_NEAR( t, ( go_after_r2 - go_after_r1 ), 0.5 * ( go_after_r1 - go_initial ), 1.0e-9 );
        CHECK( t, engine.step_fused( closed_gate, biocore::SensorySpikeBatch {}, metrics ).ok() );
        CHECK( t, engine.has_pending_social_reward() );

        // Reference backend steps through the same 2 closed-gate ticks and receives r1+r2 on Tick 3.
        CHECK( t, ref_backend.step_fused( closed_gate, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        CHECK( t, ref_backend.step_fused( closed_gate, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        const float expected_sum_da = engine.pending_social_reward_da();

        // Tick 3 (open gate): arbiter sees zero remaining delta; weights receive combined r1 + r2 once.
        CHECK( t, engine.step_bg_arbiter_locked( bg_cfg, bg_in, sbf, bg_res, true ).ok() );
        CHECK_EQ( t, backend.bg_state().go[biocore::kBgChSpeechGate], go_after_r2 );
        CHECK( t, engine.step_fused( open_gate, biocore::SensorySpikeBatch {}, metrics ).ok() );
        CHECK( t, !engine.has_pending_social_reward() );

        const biocore::FastStepConfig ref_open { 0.05, 10u, expected_sum_da, 1u, 1u, { 0u, 0u } };
        CHECK( t, ref_backend.step_fused( ref_open, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        for ( std::size_t idx = 0u; idx < 64u; ++idx )
            CHECK_EQ( t, backend.synapse_weight( idx ), ref_backend.synapse_weight( idx ) );
    }

    std::size_t count_lines( const std::string& text )
    {
        std::size_t count = 0u;
        for ( const char ch : text )
        {
            if ( ch == '\n' )
                ++count;
        }
        return count;
    }

    void check_pr_fix_06d_shm_stale_replaced_case( TestRun& t,
                                                   const std::string& shm_name,
                                                   const std::size_t old_bytes,
                                                   const uint8_t fill )
    {
        const std::size_t expected_bytes = sizeof( ipc::CoreIpcShm );
        precreate_raw_shm( t, shm_name, old_bytes, fill );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::sys::CoreIpcShmHost host;
        CHECK( t, host.open( shm_name, true, &log ).ok() );
        CHECK( t, host.is_open() );
        CHECK_EQ( t, ipc::atomic_load_acquire( host.shm()->ctrl.abi_magic ), ipc::kIpcMagic );
        CHECK_EQ( t, ipc::atomic_load_relaxed( host.shm()->ctrl.shm_bytes ), static_cast<uint32_t>( expected_bytes ) );
        const std::string warn_text = err.str();
        CHECK_EQ( t, count_lines( warn_text ), 1u );
        CHECK( t, warn_text.find( std::to_string( old_bytes ) ) != std::string::npos );
        CHECK( t, warn_text.find( std::to_string( expected_bytes ) ) != std::string::npos );
        host.close();
    }

    void check_pr_fix_06d_shm_stale_smaller_and_larger_replaced( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        check_pr_fix_06d_shm_stale_replaced_case( t, "/light_ai_06d_small_" + std::to_string( pid ), 64u, 0x5Au );
        check_pr_fix_06d_shm_stale_replaced_case(
            t, "/light_ai_06d_large_" + std::to_string( pid ), sizeof( ipc::CoreIpcShm ) * 2u, 0xA5u );
    }

    void check_pr_fix_06d_shm_live_holder_refused( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string live_name = "/light_ai_06d_live_" + std::to_string( pid );

        precreate_raw_shm( t, live_name, 64u, 0x5Au );
        const int lock_fd = ::shm_open( live_name.c_str(), O_RDWR | O_CLOEXEC, 0 );
        CHECK( t, lock_fd >= 0 );
        if ( lock_fd >= 0 )
        {
            CHECK_EQ( t, ::flock( lock_fd, LOCK_EX | LOCK_NB ), 0 );
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            light_ai::sys::CoreIpcShmHost host;
            const Status st = host.open( live_name, true, &log );
            CHECK( t, !st.ok() );
            CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Busy ) );
            CHECK( t, !host.is_open() );
            CHECK_EQ( t, count_lines( err.str() ), 0u );
            ::close( lock_fd );
        }
        verify_raw_shm_intact( t, live_name, 64u, 0u, 0x5Au );
        static_cast<void>( ::shm_unlink( live_name.c_str() ) );

        light_ai::sys::CoreIpcShmHost host1;
        light_ai::sys::CoreIpcShmHost host2;
        CHECK( t, host1.open( live_name, true ).ok() );
        const Status st2 = host2.open( live_name, true );
        CHECK( t, !st2.ok() );
        CHECK_EQ( t, static_cast<int>( st2.code() ), static_cast<int>( Errc::Busy ) );
        CHECK( t, !host2.is_open() );
        host1.close();
    }

    void check_pr_fix_06d_shm_world_writable_refused( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string world_name = "/light_ai_06d_world_" + std::to_string( pid );

        precreate_raw_shm( t, world_name, 64u, 0x3Cu );
        const int chmod_fd = ::shm_open( world_name.c_str(), O_RDWR | O_CLOEXEC, 0 );
        CHECK( t, chmod_fd >= 0 );
        if ( chmod_fd >= 0 )
        {
            CHECK_EQ( t, ::fchmod( chmod_fd, 0666 ), 0 );
            ::close( chmod_fd );
        }
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::sys::CoreIpcShmHost host;
        const Status st = host.open( world_name, true, &log );
        CHECK( t, !st.ok() );
        CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Invalid ) );
        CHECK( t, !host.is_open() );
        CHECK_EQ( t, count_lines( err.str() ), 0u );
        verify_raw_shm_intact( t, world_name, 64u, 0u, 0x3Cu );
        static_cast<void>( ::shm_unlink( world_name.c_str() ) );
    }

    void check_pr_fix_06d_telemetry_shm_replaced( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string tel_name = "/light_ai_06d_tel_" + std::to_string( pid );
        const std::size_t tel_bytes = sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> );
        const std::string tmp_dir = make_temp_state_dir( "06d_tel_rep" );

        precreate_raw_shm( t, tel_name, 64u, 0x77u );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.shm_name = tel_name;
        cfg.core_ipc_shm_name.clear();
        cfg.unlink_shm_on_exit = true;
        cfg.state_dir = tmp_dir;
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.initialized() );
        const std::string warn_text = err.str();
        CHECK_EQ( t, count_lines( warn_text ), 1u );
        CHECK( t, warn_text.find( "64" ) != std::string::npos );
        CHECK( t, warn_text.find( std::to_string( tel_bytes ) ) != std::string::npos );
        CHECK( t, stage.shutdown().ok() );
        std::filesystem::remove_all( tmp_dir );
    }

    void check_pr_fix_06d_telemetry_shm_live_guard( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string tel_name = "/light_ai_06d_tel_lv_" + std::to_string( pid );
        const std::string tmp_dir = make_temp_state_dir( "06d_tel_lv" );

        precreate_raw_shm( t, tel_name, 64u, 0x77u );
        const int lock_fd = ::shm_open( tel_name.c_str(), O_RDWR | O_CLOEXEC, 0 );
        CHECK( t, lock_fd >= 0 );
        if ( lock_fd >= 0 )
        {
            CHECK_EQ( t, ::flock( lock_fd, LOCK_EX | LOCK_NB ), 0 );
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.shm_name = tel_name;
            cfg.core_ipc_shm_name.clear();
            cfg.unlink_shm_on_exit = true;
            cfg.state_dir = tmp_dir;
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            const Status st = stage.init();
            CHECK( t, !st.ok() );
            CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Busy ) );
            ::close( lock_fd );
        }
        verify_raw_shm_intact( t, tel_name, 64u, 0u, 0x77u );
        static_cast<void>( ::shm_unlink( tel_name.c_str() ) );
        std::filesystem::remove_all( tmp_dir );
    }

    void check_pr_fix_06d_client_reconnect_after_shm_replace( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string shm_name = "/light_ai_06d_reconn_" + std::to_string( pid );

        light_ai::sys::CoreIpcShmHost host1;
        light_ai::sys::CoreIpcShmClient client;
        CHECK( t, host1.open( shm_name, false ).ok() );
        CHECK( t, client.try_attach( shm_name ) );
        host1.publish_core_state( 1000uLL, 1u, 2u, 0u );

        uint32_t bio_phase = 0u;
        uint32_t thermal = 0u;
        bool pause_cur = false;
        bool pause_voice = false;
        client.poll_core_state( bio_phase, thermal, pause_cur, pause_voice );
        CHECK_EQ( t, bio_phase, 1u );
        CHECK( t, client.verify_or_reattach( 1000000000uLL ) );
        host1.close();

        // Replace on-disk SHM with a mismatched stale file while client stays mapped to old inode.
        precreate_raw_shm( t, shm_name, sizeof( ipc::CoreIpcShm ) * 2u, 0xCCu );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        light_ai::sys::CoreIpcShmHost host2;
        CHECK( t, host2.open( shm_name, true, &log ).ok() );
        CHECK_EQ( t, count_lines( err.str() ), 1u );
        host2.publish_core_state( 2000uLL, 3u, 1u, 0u );

        CHECK( t, client.verify_or_reattach( 2000000000uLL ) );
        CHECK( t, client.is_attached() );
        client.poll_core_state( bio_phase, thermal, pause_cur, pause_voice );
        CHECK_EQ( t, bio_phase, 3u );

        client.detach();
        host2.close();
    }

    void check_pr_fix_06d_seed_genome_absent_fail_closed( TestRun& t )
    {
        const std::string tmp_dir = make_temp_state_dir( "06d_seed_absent" );
        const std::string missing_seed = tmp_dir + "/missing_gen0_seed.bion";
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = tmp_dir;
        cfg.seed_genome_path = missing_seed;
        cfg.shm_name = "/light_ai_06d_seed_abs_" + std::to_string( ::getpid() );
        cfg.core_ipc_shm_name.clear();
        cfg.unlink_shm_on_exit = true;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        const Status st = stage.init();
        CHECK( t, !st.ok() );
        CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Absent ) );
        CHECK( t, !stage.initialized() );
        CHECK( t, err.str().find( missing_seed ) != std::string::npos );
        CHECK( t, !std::filesystem::exists( std::filesystem::path( tmp_dir ) / "slot_A.bion" ) );
        CHECK( t, !std::filesystem::exists( std::filesystem::path( tmp_dir ) / "slot_B.bion" ) );
        std::filesystem::remove_all( tmp_dir );
    }

    void check_pr_fix_06d_seed_genome_empty_starts_fresh( TestRun& t )
    {
        const std::string tmp_dir = make_temp_state_dir( "06d_seed_empty" );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = tmp_dir;
        cfg.seed_genome_path.clear();
        cfg.shm_name = "/light_ai_06d_seed_emp_" + std::to_string( ::getpid() );
        cfg.core_ipc_shm_name.clear();
        cfg.unlink_shm_on_exit = true;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.initialized() );
        CHECK( t, stage.shutdown().ok() );
        std::filesystem::remove_all( tmp_dir );
    }

    void check_pr_fix_06d_seed_genome_absent_with_valid_slot( TestRun& t )
    {
        const std::string tmp_dir = make_temp_state_dir( "06d_seed_slot" );
        const std::string shm_name = "/light_ai_06d_seed_sl_" + std::to_string( ::getpid() );
        {
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.shm_name = shm_name;
            cfg.core_ipc_shm_name.clear();
            cfg.unlink_shm_on_exit = true;
            light_ai::app::BioRuntimeStage stage1( cfg, stop, log );
            CHECK( t, stage1.init().ok() );
            CHECK( t, stage1.shutdown().ok() );
        }
        {
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.seed_genome_path = tmp_dir + "/nonexistent_seed.bion";
            cfg.shm_name = shm_name;
            cfg.core_ipc_shm_name.clear();
            cfg.unlink_shm_on_exit = true;
            light_ai::app::BioRuntimeStage stage2( cfg, stop, log );
            CHECK( t, stage2.init().ok() );
            CHECK( t, stage2.initialized() );
            CHECK( t, stage2.active_bion_generation() >= 1uLL );
            CHECK( t, stage2.shutdown().ok() );
        }
        std::filesystem::remove_all( tmp_dir );
    }

    void check_pr_fix_06d_seed_genome_absent_with_valid_backup( TestRun& t )
    {
        const std::string tmp_dir = make_temp_state_dir( "06d_seed_bak" );
        const std::string bak_dir = make_temp_state_dir( "06d_seed_bak_emmc" );
        const std::string shm_name = "/light_ai_06d_seed_bk_" + std::to_string( ::getpid() );
        {
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.shm_name = shm_name;
            cfg.core_ipc_shm_name.clear();
            cfg.unlink_shm_on_exit = true;
            light_ai::app::BioRuntimeStage stage1( cfg, stop, log );
            CHECK( t, stage1.init().ok() );
            CHECK( t, stage1.shutdown().ok() );
        }
        const std::filesystem::path slot_a = std::filesystem::path( tmp_dir ) / "slot_A.bion";
        CHECK( t, std::filesystem::exists( slot_a ) );
        std::filesystem::create_directories( bak_dir );
        std::filesystem::copy_file( slot_a, std::filesystem::path( bak_dir ) / "backup_gen1.bion" );
        std::filesystem::remove( slot_a );
        CHECK( t, !std::filesystem::exists( std::filesystem::path( tmp_dir ) / "slot_A.bion" ) );
        CHECK( t, !std::filesystem::exists( std::filesystem::path( tmp_dir ) / "slot_B.bion" ) );

        {
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.emmc_backup_dir = bak_dir;
            cfg.seed_genome_path = tmp_dir + "/nonexistent_seed.bion";
            cfg.shm_name = shm_name;
            cfg.core_ipc_shm_name.clear();
            cfg.unlink_shm_on_exit = true;
            light_ai::app::BioRuntimeStage stage2( cfg, stop, log );
            CHECK( t, stage2.init().ok() );
            CHECK( t, stage2.initialized() );
            CHECK( t, stage2.active_bion_generation() >= 1uLL );
            CHECK( t, stage2.shutdown().ok() );
        }
        std::filesystem::remove_all( tmp_dir );
        std::filesystem::remove_all( bak_dir );
    }

    struct ShmRaceStartGate
    {
        void wait_and_go() noexcept
        {
            static_cast<void>( ready.fetch_add( 1u, std::memory_order_acq_rel ) );
            for ( int spin = 0; spin < 200000; ++spin )
            {
                if ( go.load( std::memory_order_acquire ) )
                    return;
                std::this_thread::yield();
            }
        }

        void release_when_ready( const uint32_t expected ) noexcept
        {
            for ( int spin = 0; spin < 200000; ++spin )
            {
                if ( ready.load( std::memory_order_acquire ) >= expected )
                    break;
                std::this_thread::yield();
            }
            go.store( true, std::memory_order_release );
        }

        std::atomic<uint32_t> ready { 0u };
        std::atomic<bool> go { false };
    };

    struct ShmRawRaceSlot
    {
        Status st {};
        void* ptr = nullptr;
        light_ai::platform::UniqueFd fd {};
        bool created = false;
    };

    void verify_winner_inode_matches_dev_shm( TestRun& t,
                                              const int fd,
                                              const std::string& shm_name,
                                              const std::size_t expected_bytes )
    {
        struct stat fd_st {};
        CHECK_EQ( t, ::fstat( fd, &fd_st ), 0 );
        CHECK( t, fd_st.st_nlink > 0u );
        CHECK( t, S_ISREG( fd_st.st_mode ) );
        CHECK_EQ( t, static_cast<std::size_t>( fd_st.st_size ), expected_bytes );

        const std::string dev_path = "/dev/shm" + shm_name;
        struct stat path_st {};
        CHECK_EQ( t, ::lstat( dev_path.c_str(), &path_st ), 0 );
        CHECK( t, S_ISREG( path_st.st_mode ) );
        CHECK_EQ( t, path_st.st_dev, fd_st.st_dev );
        CHECK_EQ( t, path_st.st_ino, fd_st.st_ino );
    }

    void run_shm_raw_race_round( TestRun& t,
                                 const std::string& shm_name,
                                 const std::size_t expected_bytes,
                                 const bool with_stale )
    {
        static_cast<void>( ::shm_unlink( shm_name.c_str() ) );
        if ( with_stale )
            precreate_raw_shm( t, shm_name, 64u, 0x5Au );

        ShmRaceStartGate gate {};
        ShmRawRaceSlot slot_a {};
        ShmRawRaceSlot slot_b {};
        std::thread th_a( [&]() {
            gate.wait_and_go();
            slot_a.st = light_ai::sys::open_or_create_shm_rw(
                shm_name, expected_bytes, 0660u, slot_a.ptr, slot_a.fd, slot_a.created, nullptr );
        } );
        std::thread th_b( [&]() {
            gate.wait_and_go();
            slot_b.st = light_ai::sys::open_or_create_shm_rw(
                shm_name, expected_bytes, 0660u, slot_b.ptr, slot_b.fd, slot_b.created, nullptr );
        } );
        gate.release_when_ready( 2u );
        th_a.join();
        th_b.join();

        const int ok_count = ( slot_a.st.ok() ? 1 : 0 ) + ( slot_b.st.ok() ? 1 : 0 );
        CHECK_EQ( t, ok_count, 1 );
        if ( ok_count == 1 )
        {
            const ShmRawRaceSlot& winner = slot_a.st.ok() ? slot_a : slot_b;
            const ShmRawRaceSlot& loser = slot_a.st.ok() ? slot_b : slot_a;
            CHECK_EQ( t, static_cast<int>( loser.st.code() ), static_cast<int>( Errc::Busy ) );
            CHECK( t, winner.ptr != nullptr );
            CHECK( t, winner.fd.valid() );
            CHECK( t, loser.ptr == nullptr );
            CHECK( t, !loser.fd.valid() );
            if ( winner.fd.valid() )
                verify_winner_inode_matches_dev_shm( t, winner.fd.get(), shm_name, expected_bytes );
        }

        std::size_t bytes_a = expected_bytes;
        std::size_t bytes_b = expected_bytes;
        light_ai::sys::close_shm_mapping( slot_a.ptr, bytes_a, slot_a.fd, shm_name, true );
        light_ai::sys::close_shm_mapping( slot_b.ptr, bytes_b, slot_b.fd, shm_name, true );
        static_cast<void>( ::shm_unlink( shm_name.c_str() ) );
    }

    void check_pr_fix_06d_shm_concurrent_launch_race( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string clean_name = "/light_ai_06d_race_cln_" + std::to_string( pid );
        const std::string stale_name = "/light_ai_06d_race_stl_" + std::to_string( pid );
        const std::size_t expected_bytes = sizeof( ipc::CoreIpcShm );

        for ( int iter = 0; iter < 200; ++iter )
            run_shm_raw_race_round( t, clean_name, expected_bytes, false );
        for ( int iter = 0; iter < 200; ++iter )
            run_shm_raw_race_round( t, stale_name, expected_bytes, true );
    }

    void run_host_race_round( TestRun& t, const std::string& shm_name, const bool with_stale )
    {
        static_cast<void>( ::shm_unlink( shm_name.c_str() ) );
        if ( with_stale )
            precreate_raw_shm( t, shm_name, 64u, 0x3Au );

        ShmRaceStartGate gate {};
        light_ai::sys::CoreIpcShmHost host_a;
        light_ai::sys::CoreIpcShmHost host_b;
        Status st_a {};
        Status st_b {};
        std::thread th_a( [&]() {
            gate.wait_and_go();
            st_a = host_a.open( shm_name, true );
        } );
        std::thread th_b( [&]() {
            gate.wait_and_go();
            st_b = host_b.open( shm_name, true );
        } );
        gate.release_when_ready( 2u );
        th_a.join();
        th_b.join();

        const int ok_count = ( st_a.ok() ? 1 : 0 ) + ( st_b.ok() ? 1 : 0 );
        CHECK_EQ( t, ok_count, 1 );
        if ( ok_count == 1 )
        {
            const Status& loser_st = st_a.ok() ? st_b : st_a;
            CHECK_EQ( t, static_cast<int>( loser_st.code() ), static_cast<int>( Errc::Busy ) );
            light_ai::sys::CoreIpcShmHost& winner = st_a.ok() ? host_a : host_b;
            const light_ai::sys::CoreIpcShmHost& loser = st_a.ok() ? host_b : host_a;
            CHECK( t, winner.is_open() );
            CHECK( t, !loser.is_open() );

            winner.publish_core_state( 1234uLL, 2u, 1u, 0u );
            light_ai::sys::CoreIpcShmClient client;
            CHECK( t, client.try_attach( shm_name ) );
            uint32_t bio_phase = 0u;
            uint32_t thermal = 0u;
            bool pause_cur = false;
            bool pause_voice = false;
            client.poll_core_state( bio_phase, thermal, pause_cur, pause_voice );
            CHECK_EQ( t, bio_phase, 2u );
            client.detach();
        }
        host_a.close();
        host_b.close();
        static_cast<void>( ::shm_unlink( shm_name.c_str() ) );
    }

    void check_pr_fix_06d_host_concurrent_launch_race( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string clean_name = "/light_ai_06d_hrace_cln_" + std::to_string( pid );
        const std::string stale_name = "/light_ai_06d_hrace_stl_" + std::to_string( pid );

        for ( int iter = 0; iter < 50; ++iter )
            run_host_race_round( t, clean_name, false );
        for ( int iter = 0; iter < 50; ++iter )
            run_host_race_round( t, stale_name, true );
    }

    struct GuardTestShm
    {
        std::string name;
        int fd = -1;
        void* map = nullptr;

        explicit GuardTestShm( std::string shm_name ) : name( std::move( shm_name ) )
        {
            static_cast<void>( ::shm_unlink( name.c_str() ) );
            fd = ::shm_open( name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0640 );
            if ( fd >= 0 && ::ftruncate( fd, static_cast<off_t>( sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) ) ) == 0 )
            {
                void* const addr = ::mmap( nullptr, sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ),
                                           PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
                if ( addr != reinterpret_cast<void*>( -1 ) )
                {
                    map = addr;
                    std::memset( map, 0, sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) );
                }
            }
        }

        ~GuardTestShm()
        {
            if ( map != nullptr )
                static_cast<void>( ::munmap( map, sizeof( ipc::SeqlockBox<ipc::GuardControlShm> ) ) );
            if ( fd >= 0 )
                static_cast<void>( ::close( fd ) );
            static_cast<void>( ::shm_unlink( name.c_str() ) );
        }

        void write( const ipc::GuardControlShm& snap ) const noexcept
        {
            if ( map == nullptr )
                return;
            auto* const box = static_cast<ipc::SeqlockBox<ipc::GuardControlShm>*>( map );
            ipc::seqlock_write( *box, snap );
        }

        void set_raw_seq( const uint32_t seq_val ) const noexcept
        {
            if ( map == nullptr )
                return;
            auto* const box = static_cast<ipc::SeqlockBox<ipc::GuardControlShm>*>( map );
            ipc::atomic_store_release( box->words[0], seq_val );
        }

        void unlink_now() const noexcept
        {
            static_cast<void>( ::shm_unlink( name.c_str() ) );
        }
    };

    uint64_t test_now_mono_ns() noexcept
    {
        timespec ts {};
        static_cast<void>( ::clock_gettime( CLOCK_MONOTONIC, &ts ) );
        return ( static_cast<uint64_t>( ts.tv_sec ) * 1000000000uLL ) + static_cast<uint64_t>( ts.tv_nsec );
    }

    ipc::GuardControlShm make_guard_snap( const uint32_t state, const uint32_t latch, const uint32_t reason,
                                          const uint64_t session_id, const uint64_t beat_ns ) noexcept
    {
        ipc::GuardControlShm snap {};
        snap.magic = ipc::kGuardMagic;
        snap.version = ipc::kGuardAbiVersion;
        snap.state = state;
        snap.latch = latch;
        snap.reason = reason;
        snap.session_id = session_id;
        snap.guard_beat_mono_ns = beat_ns;
        return snap;
    }

    std::vector<uint8_t> read_file_bytes( const std::filesystem::path& path )
    {
        std::ifstream ifs( path, std::ios::binary );
        return std::vector<uint8_t>( std::istreambuf_iterator<char>( ifs ), std::istreambuf_iterator<char>() );
    }

    uint32_t seed_temp_slots_and_crc( TestRun& t, const std::string& tmp_dir, const std::string& telem_name )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = tmp_dir;
        cfg.shm_name = telem_name;
        cfg.core_ipc_shm_name.clear();
        cfg.neurons = 16;
        cfg.step_ms = 5;
        cfg.rt_prio = 0;
        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.shutdown().ok() );
        }
        {
            light_ai::app::BioRuntimeStage stage2( cfg, stop, log );
            CHECK( t, stage2.init().ok() );
            CHECK( t, stage2.shutdown().ok() );
        }
        const std::vector<uint8_t> b_bytes = read_file_bytes( std::filesystem::path( tmp_dir ) / "slot_B.bion" );
        CHECK( t, !b_bytes.empty() );
        return core::crc32c( b_bytes.data(), b_bytes.size() );
    }

    ipc::GuardControlShm make_fuzzed_guard_snap( const uint64_t r0,
                                                 const uint64_t r1,
                                                 const uint64_t r2,
                                                 const uint64_t now_ns ) noexcept
    {
        ipc::GuardControlShm snap {};
        snap.magic = ( ( r0 & 0x100uLL ) != 0uLL ) ? ipc::kGuardMagic : static_cast<uint32_t>( r1 );
        snap.version = ( ( r0 & 0x200uLL ) != 0uLL ) ? ipc::kGuardAbiVersion : static_cast<uint32_t>( r1 >> 32u );
        snap.state = static_cast<uint32_t>( ( r0 >> 10u ) & 3uLL );
        snap.latch = ( ( r0 & 0x1000uLL ) != 0uLL ) ? static_cast<uint32_t>( ( r2 & 3uLL ) + 1uLL ) : 0u;
        snap.reason = static_cast<uint32_t>( r2 >> 4u ) % 24u;
        snap.session_id = r2;
        const uint64_t beat_mode = ( r0 >> 13u ) & 3uLL;
        if ( beat_mode == 0uLL )
            snap.guard_beat_mono_ns = now_ns - ( r1 % sys::kGuardHeartbeatTimeoutNs );
        if ( beat_mode == 1uLL )
            snap.guard_beat_mono_ns = now_ns - sys::kGuardHeartbeatTimeoutNs - 1uLL - ( r1 % 1000000uLL );
        if ( beat_mode == 2uLL )
            snap.guard_beat_mono_ns = now_ns + 1uLL + ( r1 % 1000000uLL );
        if ( beat_mode == 3uLL )
            snap.guard_beat_mono_ns = 0uLL;
        return snap;
    }

    bool expected_guard_must_latch( const ipc::GuardControlShm& snap,
                                    const bool read_ok,
                                    const bool seg_present,
                                    const uint64_t now_ns ) noexcept
    {
        const bool bad_state =
            snap.state != static_cast<uint32_t>( ipc::GuardState::Arming ) &&
            snap.state != static_cast<uint32_t>( ipc::GuardState::Run );
        const bool bad_beat =
            snap.guard_beat_mono_ns == 0uLL || snap.guard_beat_mono_ns > now_ns ||
            ( now_ns - snap.guard_beat_mono_ns ) > sys::kGuardHeartbeatTimeoutNs;
        return !seg_present || !read_ok || snap.magic != ipc::kGuardMagic ||
               snap.version != ipc::kGuardAbiVersion || snap.latch != 0u || bad_state || bad_beat;
    }

    // Entry 036: 60k deterministic fuzzer over sys::evaluate_guard_control (fail-closed invariants).
    void check_guard_control_fuzzer_60k( TestRun& t )
    {
        uint64_t rng = 0x9E3779B97F4A7C15uLL;
        const auto next_u64 = [&rng]() noexcept -> uint64_t
        {
            rng ^= rng << 13u;
            rng ^= rng >> 7u;
            rng ^= rng << 17u;
            return rng;
        };

        const uint32_t min_r = static_cast<uint32_t>( ipc::GuardStopReason::NonFiniteOrInvariant );
        const uint32_t max_r = static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther );
        uint64_t valid_runs = 0uLL;
        uint64_t latched_count = 0uLL;

        for ( uint32_t iter = 0u; iter < 60000u; ++iter )
        {
            const uint64_t r0 = next_u64();
            const uint64_t r1 = next_u64();
            const uint64_t r2 = next_u64();
            const bool seg_present = ( ( r0 & 0xFuLL ) != 0uLL );
            const bool read_ok = ( ( r0 & 0xF0uLL ) != 0uLL );
            const uint64_t now_ns = 100000000000uLL + ( r1 & 0xFFFFFFFFuLL );
            const ipc::GuardControlShm snap = make_fuzzed_guard_snap( r0, r1, r2, now_ns );

            const ::sys::GuardPollOutcome out = ::sys::evaluate_guard_control( snap, read_ok, seg_present, now_ns );
            const bool must_latch = expected_guard_must_latch( snap, read_ok, seg_present, now_ns );

            CHECK_EQ( t, out.latch_safe_hold, must_latch );
            if ( out.latch_safe_hold )
            {
                CHECK( t, out.reason >= min_r && out.reason <= max_r );
                ++latched_count;
            }
            if ( !out.latch_safe_hold )
                ++valid_runs;
        }
        CHECK( t, valid_runs > 100uLL );
        CHECK( t, latched_count > 1000uLL );
    }

    // Entry 036 G11 & G12: guard_required=1 forbids fresh state and checks genome CRC32C fail-closed.
    void check_guard_g11_g12_fail_closed( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string g_name = "/light_ai_guard_g11_" + std::to_string( pid );
        const std::string t_name = "/light_ai_telem_g11_" + std::to_string( pid );
        const std::string empty_dir = make_temp_state_dir( "guard_g11_empty" );
        const std::string seeded_dir = make_temp_state_dir( "guard_g12_seeded" );

        // G11: empty state_dir + empty seed_genome_path + guard_required=1 -> Errc::Absent, zero slots created.
        {
            const GuardTestShm gshm( g_name );
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 11uLL,
                                         test_now_mono_ns() ) );
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = empty_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = 0x12345678u;
            cfg.rt_prio = 0;

            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            const Status st = stage.init();
            CHECK( t, !st.ok() );
            CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Absent ) );
            CHECK( t, !std::filesystem::exists( std::filesystem::path( empty_dir ) / "slot_A.bion" ) );
            CHECK( t, !std::filesystem::exists( std::filesystem::path( empty_dir ) / "slot_B.bion" ) );
        }

        // G12: mismatch CRC32C and 0u fail-closed; exact CRC32C succeeds; missing guard SHM fails closed.
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, seeded_dir, t_name );
        {
            const GuardTestShm gshm( g_name );
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 12uLL,
                                         test_now_mono_ns() ) );
            for ( const uint32_t bad_crc : { 0u, expected_crc ^ 1u } )
            {
                std::ostringstream out;
                std::ostringstream err;
                const Log log( out, err );
                const StopFlag stop;
                BioConfig cfg {};
                cfg.enabled = true;
                cfg.state_dir = seeded_dir;
                cfg.shm_name = t_name;
                cfg.core_ipc_shm_name.clear();
                cfg.guard_required = true;
                cfg.guard_shm_name = g_name;
                cfg.expected_genome_crc32c = bad_crc;
                cfg.rt_prio = 0;

                light_ai::app::BioRuntimeStage stage( cfg, stop, log );
                const Status st = stage.init();
                CHECK( t, !st.ok() );
                CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Failed ) );
            }
            // Exact CRC succeeds.
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = seeded_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = expected_crc;
            cfg.rt_prio = 0;
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.shutdown().ok() );
        }
        // Missing guard SHM at startup -> Errc::Absent.
        {
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = seeded_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = expected_crc;
            cfg.rt_prio = 0;
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            const Status st = stage.init();
            CHECK( t, !st.ok() );
            CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Absent ) );
        }

        std::filesystem::remove_all( empty_dir );
        std::filesystem::remove_all( seeded_dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    // Entry 036 G2 & G3: latch latency <= 100 ms, restart-only clear, safe-hold blocks sleep/plasticity while
    // telemetry continues publishing; also covers heartbeat timeout (> 500 ms) and mid-run shm_unlink.
    void check_guard_g2_g3_latch_heartbeat_and_unlink( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string g_name = "/light_ai_guard_g2_" + std::to_string( pid );
        const std::string t_name = "/light_ai_telem_g2_" + std::to_string( pid );
        const std::string tmp_dir = make_temp_state_dir( "guard_g2_g3" );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, tmp_dir, t_name );

        // Part A: latch=1 -> safe hold < 100 ms, stays latched after latch=0, G3 blocks sleep, telemetry continues.
        {
            const GuardTestShm gshm( g_name );
            const uint32_t stop_reason = static_cast<uint32_t>( ipc::GuardStopReason::DoseMismatch );
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 77uLL,
                                         test_now_mono_ns() ) );

            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.step_ms = 5;
            cfg.rt_prio = 0;
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = expected_crc;

            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, !stage.safe_hold_latched() );
            CHECK( t, stage.start().ok() );

            std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
            CHECK( t, !stage.safe_hold_latched() );

            const uint64_t t0_ns = test_now_mono_ns();
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Stop ), 1u, stop_reason, 77uLL,
                                         t0_ns ) );
            uint64_t latched_ns = 0uLL;
            for ( int i = 0; i < 50; ++i )
            {
                if ( stage.safe_hold_latched() )
                {
                    latched_ns = test_now_mono_ns();
                    break;
                }
                std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
            }
            CHECK( t, stage.safe_hold_latched() );
            const uint64_t latency_ms = ( latched_ns >= t0_ns ) ? ( ( latched_ns - t0_ns ) / 1000000uLL ) : 999uLL;
            CHECK( t, latency_ms <= 100uLL );
            CHECK_EQ( t, stage.safe_hold_reason(), stop_reason );

            // Flip latch back to 0 -> must stay latched (restart-only clear).
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 77uLL,
                                         test_now_mono_ns() ) );
            const uint64_t pubs_before = stage.snapshots_published();
            std::this_thread::sleep_for( std::chrono::milliseconds( 25 ) );
            CHECK( t, stage.safe_hold_latched() );
            CHECK( t, stage.snapshots_published() > pubs_before );

            // G3: nightly sleep refused in safe hold.
            const Status slp = stage.run_nightly_sleep_consolidation_at( 1770000000LL );
            CHECK( t, !slp.ok() );

            // Verify telemetry SHM reports train_state == 2, safe_hold_reason, train_session_id == 77.
            telemetry::TelemetryShmReader reader( t_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, reader.read_snapshot( test_now_mono_ns(), snap, attached ).ok() );
            CHECK( t, attached );
            CHECK_EQ( t, snap.train_state, 2u );
            CHECK_EQ( t, snap.safe_hold_reason, stop_reason );
            CHECK_EQ( t, snap.train_session_id, 77uLL );
            CHECK( t, stage.shutdown().ok() );
        }

        std::filesystem::remove_all( tmp_dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    // Entry 036 G2: mid-run shm_unlink and startup stale heartbeat (> 500 ms) latch safe hold.
    void check_guard_g2_unlink_and_stale_heartbeat( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string g_name = "/light_ai_guard_g2b_" + std::to_string( pid );
        const std::string t_name = "/light_ai_telem_g2b_" + std::to_string( pid );
        const std::string tmp_dir = make_temp_state_dir( "guard_g2_unlink" );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, tmp_dir, t_name );

        // Part B: mid-run shm_unlink -> safe hold (GuardHeartbeatLost), telemetry keeps publishing, no crash.
        {
            const GuardTestShm gshm( g_name );
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 88uLL,
                                         test_now_mono_ns() ) );
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.step_ms = 5;
            cfg.rt_prio = 0;
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = expected_crc;

            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.start().ok() );
            std::this_thread::sleep_for( std::chrono::milliseconds( 15 ) );
            CHECK( t, !stage.safe_hold_latched() );

            gshm.unlink_now();
            for ( int i = 0; i < 40 && !stage.safe_hold_latched(); ++i )
                std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
            CHECK( t, stage.safe_hold_latched() );
            CHECK_EQ( t, stage.safe_hold_reason(), static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
            const uint64_t pubs_before = stage.snapshots_published();
            std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
            CHECK( t, stage.snapshots_published() > pubs_before );
            CHECK( t, stage.shutdown().ok() );
        }

        // Part C: stale heartbeat (> 500 ms) at startup -> immediate safe hold (GuardHeartbeatLost).
        {
            const GuardTestShm gshm( g_name );
            const uint64_t stale_beat = test_now_mono_ns() - 700000000uLL;
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 99uLL, stale_beat ) );
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.step_ms = 5;
            cfg.rt_prio = 0;
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = expected_crc;

            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.safe_hold_latched() );
            CHECK_EQ( t, stage.safe_hold_reason(), static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
            CHECK( t, stage.shutdown().ok() );
        }

        std::filesystem::remove_all( tmp_dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    // Entry 036 G4: under guard_required=1, slot_A and slot_B bytes remain 100% identical across periodic timer,
    // emergency checkpoint, sleep poll, and shutdown; diagnostic post-mortem still writes to quarantine.
    void check_guard_g4_slots_immutable( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string g_name = "/light_ai_guard_g4_" + std::to_string( pid );
        const std::string t_name = "/light_ai_telem_g4_" + std::to_string( pid );
        const std::string tmp_dir = make_temp_state_dir( "guard_g4_ro" );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, tmp_dir, t_name );

        const std::filesystem::path path_a = std::filesystem::path( tmp_dir ) / "slot_A.bion";
        const std::filesystem::path path_b = std::filesystem::path( tmp_dir ) / "slot_B.bion";
        const std::vector<uint8_t> slot_a_before = read_file_bytes( path_a );
        const std::vector<uint8_t> slot_b_before = read_file_bytes( path_b );
        CHECK( t, !slot_a_before.empty() && !slot_b_before.empty() );

        {
            const GuardTestShm gshm( g_name );
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 44uLL,
                                         test_now_mono_ns() ) );
            std::ostringstream out;
            std::ostringstream err;
            const Log log( out, err );
            const StopFlag stop;
            BioConfig cfg {};
            cfg.enabled = true;
            cfg.state_dir = tmp_dir;
            cfg.shm_name = t_name;
            cfg.core_ipc_shm_name.clear();
            cfg.step_ms = 5;
            cfg.rt_prio = 0;
            cfg.checkpoint_interval_sec = 1u;
            cfg.guard_required = true;
            cfg.guard_shm_name = g_name;
            cfg.expected_genome_crc32c = expected_crc;

            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, !stage.poll_periodic_checkpoint_if_due( test_now_mono_ns() + 10000000000uLL ) );
            stage.request_emergency_checkpoint();
            CHECK( t, stage.start().ok() );
            std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
            CHECK( t, stage.shutdown().ok() );
        }

        CHECK( t, read_file_bytes( path_a ) == slot_a_before );
        CHECK( t, read_file_bytes( path_b ) == slot_b_before );

        // BionAbWriter with read_only_slots refuses write_next_slot but allows write_quarantined_postmortem.
        biocore::BionAbConfig ab {};
        ab.state_dir = tmp_dir;
        ab.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
        ab.read_only_slots = true;
        biocore::BionAbWriter writer( ab );
        biocore::BionRecoveryResult rec {};
        CHECK( t, writer.recover_latest( rec ).ok() );
        biocore::BionSlotId out_slot = biocore::BionSlotId::None;
        CHECK_EQ( t, static_cast<int>( writer.write_next_slot( slot_b_before.data(), slot_b_before.size(), out_slot ).code() ),
                  static_cast<int>( Errc::Failed ) );
        // Export a valid quarantined post-mortem v15 buffer (snapshot_reason = kSnapshotCanaryMismatch).
        biocore::CpuNeonFp64Backend pm_backend {};
        CHECK( t, pm_backend.import_bion_v15( slot_b_before.data(), slot_b_before.size() ).ok() );
        bion::BionHorizonContract hc {};
        hc.valid_horizon_steps = 1uLL;
        hc.dt_sec = 0.001;
        hc.max_ion_drift_certified = 1.0e-12;
        hc.snapshot_reason = bion::kSnapshotCanaryMismatch;
        hc.backend_pair_mask = bion::kBackendPairCpuA55VsA76;
        std::vector<uint8_t> pm_bytes;
        CHECK( t, pm_backend.export_bion_v15_quarantined( 99uLL, 1770000000000000000uLL, hc, pm_bytes ).ok() );
        std::string pm_path;
        CHECK( t, biocore::write_quarantined_postmortem( tmp_dir, 42uLL, pm_bytes.data(), pm_bytes.size(), pm_path )
                      .ok() );
        CHECK( t, !pm_path.empty() && std::filesystem::exists( pm_path ) );
        CHECK( t, read_file_bytes( path_a ) == slot_a_before );
        CHECK( t, read_file_bytes( path_b ) == slot_b_before );

        std::filesystem::remove_all( tmp_dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    void check_guard_fix3_b1_concurrent_writer_no_false_hold( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "fix3_b1" );
        const std::string t_name = "/light_ai_telem_f3b1_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_f3b1_" + std::to_string( pid );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, dir, t_name );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 301uLL, test_now_mono_ns() ) );

        std::atomic<bool> stop_writer { false };
        std::thread writer( [&gshm, &stop_writer]() noexcept
        {
            while ( !stop_writer.load( std::memory_order_acquire ) )
            {
                gshm.write( make_guard_snap(
                    static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 301uLL, test_now_mono_ns() ) );
                std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
            }
        } );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name.clear();
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 1;
        cfg.guard_required = true;
        cfg.guard_shm_name = g_name;
        cfg.expected_genome_crc32c = expected_crc;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.start().ok() );
            std::this_thread::sleep_for( std::chrono::milliseconds( 120 ) );
            CHECK( t, !stage.safe_hold_latched() );
            CHECK_EQ( t, stage.safe_hold_reason(), 0u );
            CHECK( t, stage.ticks_completed() >= 10uLL );
            CHECK( t, stage.shutdown().ok() );
        }

        stop_writer.store( true, std::memory_order_release );
        writer.join();
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    void check_guard_fix3_b2_odd_seq_grace_and_timeout( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string g_name = "/light_ai_guard_f3b2_" + std::to_string( pid );
        const GuardTestShm gshm( g_name );
        const uint64_t t0 = 5000000000uLL;

        // Odd seq before any valid snapshot -> immediate latch (GuardHeartbeatLost = 9).
        gshm.set_raw_seq( 1u );
        ::sys::GuardShmReader r_first {};
        CHECK( t, r_first.open_ro( g_name.c_str() ).ok() );
        const ::sys::GuardPollOutcome o_first = r_first.poll( t0 );
        CHECK( t, o_first.latch_safe_hold );
        CHECK_EQ( t, o_first.reason, static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
        r_first.close();

        // Valid Arming snapshot, then odd seq: <500ms keeps arming without latch; >500ms latches code 9.
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Arming ), 0u, 0u, 402uLL, t0 ) );
        ::sys::GuardShmReader r_mid {};
        CHECK( t, r_mid.open_ro( g_name.c_str() ).ok() );
        const ::sys::GuardPollOutcome o_arm = r_mid.poll( t0 + 1000000uLL );
        CHECK( t, !o_arm.latch_safe_hold );
        CHECK( t, o_arm.arming );

        gshm.set_raw_seq( 5u );
        const ::sys::GuardPollOutcome o_grace = r_mid.poll( t0 + 250000000uLL );
        CHECK( t, !o_grace.latch_safe_hold );
        CHECK( t, o_grace.arming );
        CHECK_EQ( t, o_grace.session_id, 402uLL );

        const ::sys::GuardPollOutcome o_exp = r_mid.poll( t0 + 501000000uLL );
        CHECK( t, o_exp.latch_safe_hold );
        CHECK_EQ( t, o_exp.reason, static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
        r_mid.close();
    }

    void check_guard_fix3_n1_reward_discarded_in_arming( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "fix3_n1" );
        const std::string t_name = "/light_ai_telem_f3n1_" + std::to_string( pid );
        const std::string c_name = "/light_ai_cipc_f3n1_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_f3n1_" + std::to_string( pid );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, dir, t_name );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Arming ), 0u, 0u, 503uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name = c_name;
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 2;
        cfg.guard_required = true;
        cfg.guard_shm_name = g_name;
        cfg.expected_genome_crc32c = expected_crc;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.guard_arming() );

            // Attach voice-side client to CoreIpcShm and push a valid EventSocialReward during Arming.
            light_ai::sys::CoreIpcShmClient vclient {};
            CHECK( t, vclient.try_attach( c_name ) );
            vclient.publish_voice_state(
                test_now_mono_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );
            const ipc::EventSocialReward rew = make_social_reward_event( 77uLL, 32768 );
            CHECK( t, ipc::ring_try_push( vclient.shm()->voice_to_core,
                                          static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ),
                                          rew ) );

            CHECK( t, stage.start().ok() );
            std::this_thread::sleep_for( std::chrono::milliseconds( 30 ) );
            // Transition to Run with fresh beat: discarded reward must NOT apply later.
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 503uLL, test_now_mono_ns() ) );
            std::this_thread::sleep_for( std::chrono::milliseconds( 30 ) );

            telemetry::TelemetryShmReader reader( t_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, reader.read_snapshot( test_now_mono_ns(), snap, attached ).ok() );
            CHECK( t, attached );
            CHECK( t, snap.rewards_rejected >= 1u );
            CHECK_EQ( t, snap.rewards_applied, 0u );
            CHECK( t, !stage.safe_hold_latched() );
            vclient.detach();
            CHECK( t, stage.shutdown().ok() );
        }
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
        static_cast<void>( ::shm_unlink( c_name.c_str() ) );
    }

    void check_guard_fix3_n2_sleep_refused_in_arming( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "fix3_n2" );
        const std::string t_name = "/light_ai_telem_f3n2_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_f3n2_" + std::to_string( pid );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, dir, t_name );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Arming ), 0u, 0u, 604uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name.clear();
        cfg.unlink_shm_on_exit = false;
        cfg.sleep_scheduler_enabled = true;
        cfg.sleep_window_start_hour_utc = 0;
        cfg.sleep_window_end_hour_utc = 23;
        cfg.sleep_min_inactivity_sec = 0u;
        cfg.guard_required = true;
        cfg.guard_shm_name = g_name;
        cfg.expected_genome_crc32c = expected_crc;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.guard_arming() );
            const Status slp_st = stage.run_nightly_sleep_consolidation_at( 1770000000LL );
            CHECK_EQ( t, static_cast<int>( slp_st.code() ), static_cast<int>( Errc::Failed ) );
            CHECK( t, !stage.poll_nightly_sleep_if_due( 1770000000LL, test_now_mono_ns() + 10000000000uLL ) );
            CHECK( t, stage.shutdown().ok() );
        }
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }
}  // namespace

void test_bio_runtime_stage( TestRun& t )
{
    check_memory_bridge_lifecycle_and_trust( t );
    check_memory_bridge_two_phase_remap_and_ipc( t );
    check_memory_bridge_remap_fail_closed_and_discard( t );
    check_bg_arbiter_locked_fail_closed( t );
    check_bg_cognitive_arbiter_wiring( t );
    check_bg_arbiter_speech_sbf_and_freeze( t );
    check_biocore_time_scale( t );
    check_disabled_and_validation( t );
    check_da_gate_self_voice_sleep_scheduler_and_periodic_ckpt( t );
    check_rt_lifecycle_shm_and_ab_recovery( t );
    check_bion_v16_recovery_and_no_downgrade( t );
    check_core_ipc_shm_and_curiosity_client( t );
    check_noalloc_rewrap_and_client_hardening( t );
    check_shm_size_and_safety( t );
    check_cold_boot_rtc_and_voice_stale_guard( t );
    check_pr_fix_06c_single_reward_and_bion_rpe( t );
    check_pr_fix_06c_legacy_bion_rpe_ignored( t );
    check_pr_fix_06c_closed_gate_wait( t );
    check_pr_fix_06c_invalid_step_retry( t );
    check_pr_fix_06c_arbiter_paused_gate_closed( t );
    check_pr_fix_06c_timeout_step_retry( t );
    check_pr_fix_06c_blowup_clears_arbiter_applied( t );
    check_pr_fix_06c_second_reward_while_gate_closed( t );
    check_pr_fix_06d_shm_stale_smaller_and_larger_replaced( t );
    check_pr_fix_06d_shm_live_holder_refused( t );
    check_pr_fix_06d_shm_world_writable_refused( t );
    check_pr_fix_06d_telemetry_shm_replaced( t );
    check_pr_fix_06d_telemetry_shm_live_guard( t );
    check_pr_fix_06d_client_reconnect_after_shm_replace( t );
    check_pr_fix_06d_seed_genome_absent_fail_closed( t );
    check_pr_fix_06d_seed_genome_empty_starts_fresh( t );
    check_pr_fix_06d_seed_genome_absent_with_valid_slot( t );
    check_pr_fix_06d_seed_genome_absent_with_valid_backup( t );
    check_pr_fix_06d_shm_concurrent_launch_race( t );
    check_pr_fix_06d_host_concurrent_launch_race( t );
    check_guard_control_fuzzer_60k( t );
    check_guard_g11_g12_fail_closed( t );
    check_guard_g2_g3_latch_heartbeat_and_unlink( t );
    check_guard_g2_unlink_and_stale_heartbeat( t );
    check_guard_g4_slots_immutable( t );
    check_guard_fix3_b1_concurrent_writer_no_false_hold( t );
    check_guard_fix3_b2_odd_seq_grace_and_timeout( t );
    check_guard_fix3_n1_reward_discarded_in_arming( t );
    check_guard_fix3_n2_sleep_refused_in_arming( t );
}

