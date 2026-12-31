// SPDX-License-Identifier: MIT
// tests/test_bio_runtime_stage.cpp
// Unit tests for BioRuntimeStage, .bion v16 non-downgrade recovery/export, live ABI v3 telemetry,
// sensory spike BG-mask isolation, thermal L3 freeze, CoreIpcShm host/client, and CuriosityClient.

#include <algorithm>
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
#include <iomanip>
#include <iostream>
#include <limits>
#include <sched.h>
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
#include "vision/vision_foa_loop.hpp"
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
#include "sys/bio_rate_monitor.hpp"
#include "sys/guard_shm_reader.hpp"
#include "telemetry_json.hpp"

namespace light_ai::app
{
    struct BioRuntimeStageTestPeer
    {
        void pause_arbiter() noexcept { stage.pause_bg_arbiter_state(); }
        void step_arbiter() noexcept { stage.step_bg_arbiter_tick(); }
        void apply_bg_dir( const core::BgActionDirective dir,
                           bool& out_wants_proactive,
                           bool& out_is_curiosity ) noexcept
        {
            stage.last_arbiter_ok_ = true;
            stage.last_arbiter_failed_ = false;
            stage.last_arbiter_paused_ = false;
            stage.last_arbiter_result_.directive = dir;
            stage.last_arbiter_result_.speech_disinhibited = true;
            stage.apply_bg_arbiter_directive( out_wants_proactive, out_is_curiosity );
        }
        biocore::FastStepConfig make_step_cfg( const uint64_t mono_ns, bool& out_slow_due ) const noexcept
        {
            return stage.make_tick_step_config( mono_ns, out_slow_due );
        }
        float step_once( const biocore::FastStepConfig& step_cfg,
                         std::array<uint16_t, kMaxSensorySpikes>& idx_buf,
                         std::array<float, kMaxSensorySpikes>& cur_buf,
                         bool& out_step_ok ) noexcept
        {
            uint32_t spikes = 0u;
            bool had_stim = false;
            return stage.step_bio_once( step_cfg, idx_buf, cur_buf, out_step_ok, spikes, had_stim );
        }
        biocore::BioEngine& engine() noexcept { return stage.engine_; }
        biocore::CpuNeonFp64Backend& backend() noexcept { return stage.backend_; }
        bool last_arbiter_paused() const noexcept { return stage.last_arbiter_paused_; }
        bool person_present() const noexcept { return stage.person_present_.load( std::memory_order_acquire ); }
        uint64_t last_person_seen_ns() const noexcept
        {
            return stage.last_person_seen_ns_.load( std::memory_order_acquire );
        }
        uint64_t person_return_absence_ns() const noexcept
        {
            return stage.person_return_absence_ns_.load( std::memory_order_acquire );
        }
        void step_curator( const uint64_t mono_ns ) noexcept { stage.step_curator_voice_tick( mono_ns ); }
        void sync_voice( const uint64_t mono_ns ) noexcept { stage.sync_voice_ipc_state( mono_ns ); }
        void set_night_phase( const light_ai::NightlySleepPhase phase ) noexcept
        {
            stage.night_sleep_phase_.store( static_cast<uint8_t>( phase ), std::memory_order_release );
        }
        uint32_t rewards_rejected() const noexcept { return stage.sr_rejected_; }
        void clear_weight_stats_timestamp() noexcept { stage.last_weight_stats_ns_ = 0uLL; }
        void update_weight_stats_now( const uint64_t mono_ns ) noexcept { stage.update_weight_stats_if_due( mono_ns ); }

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
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap, attached ).ok() );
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
        // NB-1: expired 500 ms grace must clear last_valid_snap_, so a subsequent poll still latches with session_id=0.
        const ::sys::GuardPollOutcome o_cleared = r_mid.poll( t0 + 100000000uLL );
        CHECK( t, o_cleared.latch_safe_hold );
        CHECK_EQ( t, o_cleared.reason, static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
        CHECK_EQ( t, o_cleared.session_id, 0uLL );
        r_mid.close();
    }

    void check_guard_k60_init_survives_transient_odd_seq( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "k60_transient" );
        const std::string t_name = "/light_ai_telem_k60t_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_k60t_" + std::to_string( pid );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, dir, t_name );

        const GuardTestShm gshm( g_name );
        gshm.set_raw_seq( 1u );

        std::atomic<bool> stop_writer { false };
        std::thread writer( [&gshm, &stop_writer]() noexcept
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 8 ) );
            while ( !stop_writer.load( std::memory_order_acquire ) )
            {
                gshm.write( make_guard_snap(
                    static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 601uLL, test_now_mono_ns() ) );
                std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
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
            CHECK( t, !stage.safe_hold_latched() );
            CHECK_EQ( t, stage.safe_hold_reason(), 0u );
            CHECK_EQ( t, stage.guard_session_id(), 601uLL );
            CHECK( t, stage.shutdown().ok() );
        }

        stop_writer.store( true, std::memory_order_release );
        writer.join();
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    void check_guard_k60_init_latches_stuck_odd_seq( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "k60_stuck" );
        const std::string t_name = "/light_ai_telem_k60s_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_k60s_" + std::to_string( pid );
        const uint32_t expected_crc = seed_temp_slots_and_crc( t, dir, t_name );

        const GuardTestShm gshm( g_name );
        gshm.set_raw_seq( 1u );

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
            const uint64_t t_before = test_now_mono_ns();
            const Status init_st = stage.init();
            const uint64_t t_after = test_now_mono_ns();
            CHECK( t, init_st.ok() );
            CHECK( t, stage.safe_hold_latched() );
            CHECK_EQ( t, stage.safe_hold_reason(),
                      static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ) );
            CHECK( t, ( t_after >= t_before ) && ( ( t_after - t_before ) >= 40000000uLL ) );
            CHECK( t, ( t_after - t_before ) < 450000000uLL );
            CHECK( t, stage.shutdown().ok() );
        }

        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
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
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap, attached ).ok() );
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

    // Entry 045 #2 & #3: G5 rate-monitor silence-window rule (no-stim/no-spike preserves counter,
    // any spike resets) and G6 recoverable gate when latch_on_trigger=false (5 clean windows with spikes).
    void check_guard_g5_rate_monitor_windows( TestRun& t )
    {
        ::sys::BioRateMonitorConfig cfg_latch {};
        cfg_latch.latch_on_trigger = true;
        ::sys::BioRateMonitor mon( cfg_latch );

        const ::sys::BioRateSample sil_stim { 100.0, 0u, 16u, true };
        const ::sys::BioRateSample sil_nostim { 100.0, 0u, 16u, false };
        const ::sys::BioRateSample normal_spike { 100.0, 8u, 16u, true };   // 5 Hz
        const ::sys::BioRateSample high_spike { 100.0, 200u, 16u, true };   // 125 Hz > 80 Hz

        ::sys::BioRateOutcome out {};
        for ( uint32_t i = 0u; i < 3u; ++i )
            out = mon.observe( sil_stim );
        CHECK( t, !out.triggered );
        CHECK( t, std::fabs( out.silence_bio_sec - 0.3f ) < 1.0e-4f );

        // Window with 0 spikes & no stimulus leaves silence counter UNCHANGED.
        for ( uint32_t i = 0u; i < 3u; ++i )
            out = mon.observe( sil_nostim );
        CHECK( t, !out.triggered );
        CHECK( t, std::fabs( out.silence_bio_sec - 0.3f ) < 1.0e-4f );

        // Any spike (even without stimulus) resets silence counter to 0.
        out = mon.observe( ::sys::BioRateSample { 100.0, 1u, 16u, false } );
        CHECK( t, !out.triggered );
        CHECK( t, out.silence_bio_sec == 0.0f );

        // 3 sil_stim + 2 sil_nostim + 2 sil_stim -> reaches 5 silence windows and triggers Silence.
        for ( uint32_t i = 0u; i < 3u; ++i )
            out = mon.observe( sil_stim );
        for ( uint32_t i = 0u; i < 2u; ++i )
            out = mon.observe( sil_nostim );
        CHECK( t, !out.triggered );
        out = mon.observe( sil_stim );
        CHECK( t, !out.triggered );
        out = mon.observe( sil_stim );
        CHECK( t, out.triggered );
        CHECK_EQ( t, out.reason, static_cast<uint32_t>( ipc::GuardStopReason::Silence ) );

        // OverExcitation (> 80 Hz for 5 consecutive windows).
        mon.reset();
        for ( uint32_t i = 0u; i < 4u; ++i )
            out = mon.observe( high_spike );
        CHECK( t, !out.triggered );
        out = mon.observe( high_spike );
        CHECK( t, out.triggered );
        CHECK_EQ( t, out.reason, static_cast<uint32_t>( ipc::GuardStopReason::OverExcitation ) );

        // Recoverable mode (guard_required == 0): reopens after 5 consecutive clean windows WITH spikes.
        ::sys::BioRateMonitorConfig cfg_rec {};
        cfg_rec.latch_on_trigger = false;
        cfg_rec.recover_windows = 5u;
        ::sys::BioRateMonitor rec( cfg_rec );
        for ( uint32_t i = 0u; i < 5u; ++i )
            out = rec.observe( sil_stim );
        CHECK( t, out.triggered );
        for ( uint32_t i = 0u; i < 4u; ++i )
            out = rec.observe( normal_spike );
        CHECK( t, out.triggered );
        out = rec.observe( sil_nostim );
        CHECK( t, out.triggered );
        for ( uint32_t i = 0u; i < 4u; ++i )
            out = rec.observe( normal_spike );
        CHECK( t, out.triggered );
        out = rec.observe( normal_spike );
        CHECK( t, !out.triggered );
        CHECK_EQ( t, out.reason, 0u );
    }

    // Entry 045 #3: guard_required=0 closes rate-stop gate during silence, logs 1 line outside RT,
    // mirrors kTelemExtRateStop in telemetry SHM, and reopens after 5 clean windows with spikes.
    void check_guard_g5_g6_runtime_wiring( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "guard_g6_rec" );
        const std::string t_name = "/light_ai_telem_g6rec_" + std::to_string( pid );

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
        cfg.neurons = 16u;
        cfg.guard_required = false;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            CHECK( t, stage.start().ok() );

            // Inject sub-threshold stimulus (0.01 nA) to produce 0 spikes with had_stimulus=true -> Silence.
            const std::array<uint16_t, 2> sub_idx { 0u, 1u };
            const std::array<float, 2> sub_cur { 0.01f, 0.01f };
            for ( uint32_t i = 0u; i < 600u && !stage.rate_stop_active(); ++i )
            {
                stage.note_sensory_spikes( test_now_mono_ns(), sub_idx.data(), sub_cur.data(), sub_idx.size() );
                std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
            }
            CHECK( t, stage.rate_stop_active() );
            CHECK( t, !stage.safe_hold_latched() );

            telemetry::TelemetryShmReader reader( t_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap, attached ).ok() );
            CHECK( t, attached );
            CHECK( t, ( snap.ext_flags & ipc::kTelemExtRateStop ) != 0u );

            // Inject supra-threshold current on 1 neuron to elicit clean spikes (<= 80 Hz) -> reopens after 5 windows.
            const std::array<uint16_t, 1> fire_idx { 0u };
            const std::array<float, 1> fire_cur { 80.0f };
            for ( uint32_t i = 0u; i < 1200u && stage.rate_stop_active(); ++i )
            {
                stage.note_sensory_spikes( test_now_mono_ns(), fire_idx.data(), fire_cur.data(), fire_idx.size() );
                std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
            }
            CHECK( t, !stage.rate_stop_active() );
            CHECK( t, !stage.safe_hold_latched() );

            ipc::TelemetrySnapshotShm snap2 {};
            bool attached2 = false;
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap2, attached2 ).ok() );
            CHECK( t, ( snap2.ext_flags & ipc::kTelemExtRateStop ) == 0u );
            CHECK( t, stage.shutdown().ok() );
        }
        CHECK( t, err.str().find( "rate-stop gate closed" ) != std::string::npos );

        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    // Helper: create a valid seeded .bion file in `dir` with given topology and return its CRC32C.
    uint32_t seed_bion_for_guard_test( TestRun& t, const std::string& dir, const std::string& telem_name,
                                       const uint16_t neurons, const uint16_t synapses )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = telem_name;
        cfg.core_ipc_shm_name.clear();
        cfg.neurons = neurons;
        cfg.synapses = synapses;
        cfg.step_ms = 5;
        cfg.rt_prio = 0;
        {
            light_ai::app::BioRuntimeStage s1( cfg, stop, log );
            CHECK( t, s1.init().ok() );
            CHECK( t, s1.shutdown().ok() );
        }
        {
            light_ai::app::BioRuntimeStage s2( cfg, stop, log );
            CHECK( t, s2.init().ok() );
            CHECK( t, s2.shutdown().ok() );
        }
        const std::vector<uint8_t> b_bytes = read_file_bytes( std::filesystem::path( dir ) / "slot_B.bion" );
        CHECK( t, !b_bytes.empty() );
        return b_bytes.empty() ? 0u : core::crc32c( b_bytes.data(), b_bytes.size() );
    }

    // Entry 045 #1: verify all 5 fields (ion_drift_max, last_da_applied, cma_free_kib, mem_available_kib,
    // cgroup_mem_kib) are non-zero on a live snapshot, perturbed ion balance is visible, and read failures stay 0.
    void check_guard_live_5_fields_and_ion_perturb( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "guard_5fields" );
        const std::string t_name = "/light_ai_telem_5f_" + std::to_string( pid );
        const std::string ipc_name = "/light_ai_ipc_5f_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_5f_" + std::to_string( pid );
        const uint32_t crc = seed_bion_for_guard_test( t, dir, t_name, 16u, 64u );
        CHECK( t, crc != 0u );

        const std::string mem_path = dir + "/mock_meminfo";
        const std::string cg_path = dir + "/mock_cgroup_mem";
        {
            std::ofstream mf( mem_path );
            mf << "MemTotal:        3984384 kB\nMemAvailable:    2048000 kB\nCmaFree:          300000 kB\n";
            std::ofstream cf( cg_path );
            cf << "134217728\n";  // 131072 KiB
        }

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 77uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name = ipc_name;
        cfg.guard_shm_name = g_name;
        cfg.guard_required = true;
        cfg.expected_genome_crc32c = crc;
        cfg.meminfo_path = mem_path;
        cfg.cgroup_mem_path = cg_path;
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 2;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            // Perturb ion balance slightly (< 1e-9 so step_fused succeeds, but clearly > 0 in float).
            stage.debug_perturb_ion_for_test( 0u, 0u, 1.0e-11 );
            CHECK( t, stage.start().ok() );

            light_ai::sys::CoreIpcShmClient vclient {};
            CHECK( t, vclient.try_attach( ipc_name ) );
            vclient.publish_voice_state(
                test_now_mono_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );
            const ipc::EventSocialReward rew = make_social_reward_event( 77uLL, 32768 );  // ~0.10..0.25 DA
            CHECK( t, ipc::ring_try_push( vclient.shm()->voice_to_core,
                                          static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ),
                                          rew ) );

            telemetry::TelemetryShmReader reader( t_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            for ( uint32_t i = 0u; i < 80u; ++i )
            {
                gshm.write( make_guard_snap(
                    static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 77uLL, test_now_mono_ns() ) );
                std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
                if ( reader.read_snapshot( test_now_mono_ns(), snap, attached ).ok() && attached &&
                     snap.ion_drift_max > 0.0f && snap.last_da_applied != 0.0f )
                    break;
            }
            CHECK( t, snap.ion_drift_max > 0.0f );
            CHECK( t, snap.last_da_applied != 0.0f );
            CHECK_EQ( t, snap.cma_free_kib, 300000u );
            CHECK_EQ( t, snap.mem_available_kib, 2048000u );
            CHECK_EQ( t, snap.cgroup_mem_kib, 131072u );
            vclient.detach();
            CHECK( t, stage.shutdown().ok() );
        }

        // Fail-closed: unreadable meminfo & cgroup paths leave all 3 memory fields 0.
        cfg.meminfo_path = dir + "/no_such_meminfo";
        cfg.cgroup_mem_path = dir + "/no_such_cgroup";
        {
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 78uLL, test_now_mono_ns() ) );
            light_ai::app::BioRuntimeStage stage_fc( cfg, stop, log );
            CHECK( t, stage_fc.init().ok() );
            telemetry::TelemetryShmReader reader( t_name );
            ipc::TelemetrySnapshotShm snap_fc {};
            bool attached_fc = false;
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap_fc, attached_fc ).ok() );
            CHECK_EQ( t, snap_fc.cma_free_kib, 0u );
            CHECK_EQ( t, snap_fc.mem_available_kib, 0u );
            CHECK_EQ( t, snap_fc.cgroup_mem_kib, 0u );
            CHECK( t, stage_fc.shutdown().ok() );
        }

        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
        static_cast<void>( ::shm_unlink( ipc_name.c_str() ) );
    }

    // Entry 045 #4: G10 full update_weight_stats_if_due latency benchmark on 16,384 synapses.
    // Prints p50, p99, max; enforces <= 0.5 ms on A76 (aarch64 without TSan/ASan).
    void check_guard_g10_weight_stats_and_perf( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "guard_g10_perf" );
        const std::string t_name = "/light_ai_telem_g10p_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_g10p_" + std::to_string( pid );
        const uint32_t crc = seed_bion_for_guard_test( t, dir, t_name, 128u, 16384u );
        CHECK( t, crc != 0u );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 91uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name.clear();
        cfg.guard_shm_name = g_name;
        cfg.guard_required = true;
        cfg.expected_genome_crc32c = crc;
        cfg.unlink_shm_on_exit = false;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );

        constexpr std::size_t iters = 400u;
        cpu_set_t old_mask {};
        const bool have_old_mask = ( ::sched_getaffinity( 0, sizeof( old_mask ), &old_mask ) == 0 );
        cpu_set_t a76_mask {};
        CPU_ZERO( &a76_mask );
        for ( int cpu = 4; cpu <= 7; ++cpu )
            CPU_SET( cpu, &a76_mask );
        const bool pinned_a76 = ( ::sched_setaffinity( 0, sizeof( a76_mask ), &a76_mask ) == 0 );

        std::array<double, iters> times_ms {};
        uint64_t sim_ns = test_now_mono_ns() + 2000000000uLL;
        for ( std::size_t i = 0u; i < iters; ++i )
        {
            const uint64_t t0 = test_now_mono_ns();
            stage.run_weight_stats_for_test( sim_ns );
            const uint64_t t1 = test_now_mono_ns();
            times_ms[i] = static_cast<double>( t1 - t0 ) * 1.0e-6;
            sim_ns += 2000000000uLL;
        }
        if ( have_old_mask )
            static_cast<void>( ::sched_setaffinity( 0, sizeof( old_mask ), &old_mask ) );

        std::sort( times_ms.begin(), times_ms.end() );
        const double p50 = times_ms[iters / 2u];
        const double p99 = times_ms[( iters * 99u ) / 100u];
        const double max_ms = times_ms.back();
        std::cout << std::fixed << std::setprecision( 4 )
                  << "[G10 perf 16384 syn] pinned_a76=" << ( pinned_a76 ? 1 : 0 ) << " iters=" << iters
                  << " p50=" << p50 << " ms, p99=" << p99 << " ms, max=" << max_ms << " ms\n";

#if defined( __aarch64__ ) && !defined( __SANITIZE_THREAD__ ) && !defined( __SANITIZE_ADDRESS__ )
        if ( pinned_a76 )
            CHECK( t, p50 <= 0.5 );
#endif
        CHECK( t, stage.shutdown().ok() );
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    struct AuditCollectCtx
    {
        std::vector<core::AuditRecord> out {};
    };

    Status collect_audit_record( void* const ctx_raw, const core::AuditRecord& rec ) noexcept
    {
        auto* const ctx = static_cast<AuditCollectCtx*>( ctx_raw );
        if ( ctx == nullptr )
            return make_status( Errc::Invalid, "null audit collect ctx" );
        try
        {
            ctx->out.push_back( rec );
        }
        catch ( const std::exception& )
        {
            return make_status( Errc::NoMemory, "audit collect oom" );
        }
        return {};
    }

    struct SleepGuardHookCtx
    {
        const GuardTestShm* gshm = nullptr;
        const light_ai::app::BioRuntimeStage* stage = nullptr;
        uint32_t target_state = 0u;
        uint32_t target_latch = 0u;
        uint32_t target_reason = 0u;
        uint64_t session_id = 0uLL;
        bool wait_for_arming = false;
        std::atomic<int> fired { 0 };
    };

    void sleep_guard_phase_hook( const biocore::SleepPhase ph, void* const ctx_raw ) noexcept
    {
        auto* const ctx = static_cast<SleepGuardHookCtx*>( ctx_raw );
        if ( ctx == nullptr || ph != biocore::SleepPhase::kRebuilding )
            return;
        if ( ctx->fired.fetch_add( 1, std::memory_order_acq_rel ) != 0 )
            return;
        ctx->gshm->write( make_guard_snap(
            ctx->target_state, ctx->target_latch, ctx->target_reason, ctx->session_id, test_now_mono_ns() ) );
        for ( uint32_t i = 0u; i < 300u; ++i )
        {
            const bool done = ctx->wait_for_arming ? ctx->stage->guard_arming() : ctx->stage->safe_hold_latched();
            if ( done )
                break;
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
    }

    std::size_t mark_unlocked_synapses_for_prune( biocore::CpuNeonFp64Backend& backend,
                                                  const std::size_t max_count,
                                                  const uint8_t streak ) noexcept
    {
        const auto& lock = backend.syn_structural_lock_view();
        std::size_t marked = 0u;
        for ( std::size_t s = 0u; s < backend.active_synapses() && marked < max_count; ++s )
        {
            const bool is_locked = ( ( lock[s >> 6u] >> ( s & 63u ) ) & 1uLL ) != 0uLL;
            if ( !is_locked )
            {
                backend.debug_set_synapse( s, 0.001, streak );
                ++marked;
            }
        }
        return marked;
    }

    // ag_037 #4 (NB-2): reward queued while voice heartbeat is stale during Arming must be discarded before Run
    // and logged to AuditLog as SocialRewardRejected.
    void check_guard_nb2_discard_rewards_stale_voice_and_audit( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "nb2_stale" );
        const std::string t_name = "/light_ai_telem_nb2_" + std::to_string( pid );
        const std::string c_name = "/light_ai_cipc_nb2_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_nb2_" + std::to_string( pid );
        const uint32_t crc = seed_bion_for_guard_test( t, dir, t_name, 16u, 64u );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Arming ), 0u, 0u, 701uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name = c_name;
        cfg.guard_shm_name = g_name;
        cfg.guard_required = true;
        cfg.expected_genome_crc32c = crc;
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 2;

        core::AuditLog audit {};
        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            light_ai::app::BioRuntimeStageTestPeer peer { stage };
            peer.engine().set_audit_log( &audit );

            light_ai::sys::CoreIpcShmClient vclient {};
            CHECK( t, vclient.try_attach( c_name ) );
            // Voice heartbeat intentionally left 0 (stale > 3s) while pushing reward during Arming.
            const ipc::EventSocialReward rew = make_social_reward_event( 88uLL, 32768 );
            CHECK( t, ipc::ring_try_push( vclient.shm()->voice_to_core,
                                          static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ),
                                          rew ) );

            CHECK( t, stage.start().ok() );
            std::this_thread::sleep_for( std::chrono::milliseconds( 30 ) );
            // Now transition to Run and bring voice heartbeat alive; stale Arming reward must already be gone.
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 701uLL, test_now_mono_ns() ) );
            vclient.publish_voice_state(
                test_now_mono_ns(), static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );
            std::this_thread::sleep_for( std::chrono::milliseconds( 30 ) );

            telemetry::TelemetryShmReader reader( t_name );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap, attached ).ok() );
            CHECK( t, attached );
            CHECK_EQ( t, snap.rewards_applied, 0u );
            CHECK( t, snap.rewards_rejected >= 1u );
            vclient.detach();
            CHECK( t, stage.shutdown().ok() );
            peer.engine().set_audit_log( nullptr );
        }

        AuditCollectCtx actx {};
        CHECK( t, audit.flush( &collect_audit_record, &actx ).ok() );
        bool saw_rejected = false;
        for ( const core::AuditRecord& r : actx.out )
        {
            if ( r.kind == static_cast<uint16_t>( core::AuditEventKind::SocialRewardRejected ) && r.entity_id == 88uLL )
                saw_rejected = true;
        }
        CHECK( t, saw_rejected );

        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
        static_cast<void>( ::shm_unlink( c_name.c_str() ) );
    }

    // ag_037 #5 (NB-3): sleep started in Run must abort if Guard transitions Run -> Arming during sleep.
    void check_guard_nb3_sleep_aborts_on_run_to_arming( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "nb3_arm" );
        const std::string t_name = "/light_ai_telem_nb3a_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_nb3a_" + std::to_string( pid );
        const uint32_t crc = seed_bion_for_guard_test( t, dir, t_name, 16u, 64u );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 702uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name.clear();
        cfg.guard_shm_name = g_name;
        cfg.guard_required = true;
        cfg.expected_genome_crc32c = crc;
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 2;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            light_ai::app::BioRuntimeStageTestPeer peer { stage };
            CHECK( t, mark_unlocked_synapses_for_prune( peer.backend(), 4u, biocore::kPruneStreakThreshold ) >= 1u );

            SleepGuardHookCtx hctx {};
            hctx.gshm = &gshm;
            hctx.stage = &stage;
            hctx.target_state = static_cast<uint32_t>( ipc::GuardState::Arming );
            hctx.target_latch = 0u;
            hctx.target_reason = 0u;
            hctx.session_id = 702uLL;
            hctx.wait_for_arming = true;
            peer.engine().set_phase_hook( &sleep_guard_phase_hook, &hctx );

            CHECK( t, stage.start().ok() );
            const Status slp_st = stage.run_nightly_sleep_consolidation_at( 1770000000LL );
            peer.engine().set_phase_hook( nullptr, nullptr );
            CHECK_EQ( t, static_cast<int>( slp_st.code() ), static_cast<int>( Errc::Timeout ) );
            CHECK( t, stage.guard_arming() );
            CHECK( t, !peer.engine().last_run_logged_delta() );
            CHECK( t, stage.shutdown().ok() );
        }
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    // ag_037 #6 (NB-4): SafeHold latching during sleep aborts commit and preserves all synapse weights & active flags.
    void check_guard_nb4_safe_hold_during_sleep_preserves_weights( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "nb4_hold" );
        const std::string t_name = "/light_ai_telem_nb4_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_nb4_" + std::to_string( pid );
        const uint32_t crc = seed_bion_for_guard_test( t, dir, t_name, 16u, 64u );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 703uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name.clear();
        cfg.guard_shm_name = g_name;
        cfg.guard_required = true;
        cfg.expected_genome_crc32c = crc;
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 2;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            light_ai::app::BioRuntimeStageTestPeer peer { stage };
            CHECK( t, mark_unlocked_synapses_for_prune( peer.backend(), 8u, biocore::kPruneStreakThreshold ) >= 1u );

            const std::size_t n_syn = peer.backend().active_synapses();
            std::vector<double> w_before( n_syn, 0.0 );
            std::vector<uint8_t> act_before( n_syn, 0u );
            for ( std::size_t s = 0u; s < n_syn; ++s )
            {
                w_before[s] = peer.backend().synapse_weight( s );
                act_before[s] = peer.backend().synapse_active( s ) ? 1u : 0u;
            }
            const biocore::BioEngineCounts counts_before = peer.engine().active_counts();

            SleepGuardHookCtx hctx {};
            hctx.gshm = &gshm;
            hctx.stage = &stage;
            hctx.target_state = static_cast<uint32_t>( ipc::GuardState::Stop );
            hctx.target_latch = 1u;
            hctx.target_reason = static_cast<uint32_t>( ipc::GuardStopReason::Temperature );
            hctx.session_id = 703uLL;
            hctx.wait_for_arming = false;
            peer.engine().set_phase_hook( &sleep_guard_phase_hook, &hctx );

            CHECK( t, stage.start().ok() );
            const Status slp_st = stage.run_nightly_sleep_consolidation_at( 1770000000LL );
            peer.engine().set_phase_hook( nullptr, nullptr );
            CHECK( t, stage.shutdown().ok() );

            CHECK_EQ( t, static_cast<int>( slp_st.code() ), static_cast<int>( Errc::Timeout ) );
            CHECK( t, stage.safe_hold_latched() );
            CHECK( t, !peer.engine().last_run_logged_delta() );
            const biocore::BioEngineCounts counts_after = peer.engine().active_counts();
            CHECK_EQ( t, counts_after.neurons, counts_before.neurons );
            CHECK_EQ( t, counts_after.active_synapses, counts_before.active_synapses );
            for ( std::size_t s = 0u; s < n_syn; ++s )
            {
                CHECK_EQ( t, peer.backend().synapse_weight( s ), w_before[s] );
                CHECK_EQ( t, peer.backend().synapse_active( s ) ? 1u : 0u, act_before[s] );
            }
        }
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    // ag_037 #1: concurrent sleep thread + running RT thread with guard_required=1 (run under TSan).
    void check_guard_p2b_weight_stats_sleep_concurrent_tsan( TestRun& t )
    {
        const uint64_t pid = static_cast<uint64_t>( ::getpid() );
        const std::string dir = make_temp_state_dir( "p2b_tsan" );
        const std::string t_name = "/light_ai_telem_p2bt_" + std::to_string( pid );
        const std::string g_name = "/light_ai_guard_p2bt_" + std::to_string( pid );
        const uint32_t crc = seed_bion_for_guard_test( t, dir, t_name, 32u, 256u );

        const GuardTestShm gshm( g_name );
        gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 704uLL, test_now_mono_ns() ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const StopFlag stop;
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = t_name;
        cfg.core_ipc_shm_name.clear();
        cfg.guard_shm_name = g_name;
        cfg.guard_required = true;
        cfg.expected_genome_crc32c = crc;
        cfg.unlink_shm_on_exit = false;
        cfg.step_ms = 1;

        {
            light_ai::app::BioRuntimeStage stage( cfg, stop, log );
            CHECK( t, stage.init().ok() );
            light_ai::app::BioRuntimeStageTestPeer peer { stage };
            CHECK( t, mark_unlocked_synapses_for_prune( peer.backend(), 32u, biocore::kPruneStreakThreshold ) >= 1u );
            peer.clear_weight_stats_timestamp();

            std::atomic<bool> stop_sleep { false };
            std::atomic<uint32_t> sleep_ok { 0u };
            CHECK( t, stage.start().ok() );
            std::thread sleeper( [&stage, &stop_sleep, &sleep_ok]() noexcept
            {
                while ( !stop_sleep.load( std::memory_order_acquire ) )
                {
                    if ( stage.run_nightly_sleep_consolidation_at( 1770000000LL ).ok() )
                        sleep_ok.fetch_add( 1u, std::memory_order_relaxed );
                    std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
                }
            } );

            for ( uint32_t i = 0u; i < 120u; ++i )
            {
                gshm.write( make_guard_snap(
                    static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 704uLL, test_now_mono_ns() ) );
                std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
            }
            stop_sleep.store( true, std::memory_order_release );
            sleeper.join();

            CHECK( t, !stage.safe_hold_latched() );
            CHECK( t, sleep_ok.load( std::memory_order_relaxed ) >= 2u );
            CHECK( t, stage.shutdown().ok() );
        }

        // Tight overlap: sleep Phase C mutating synapses vs update_weight_stats_if_due (deterministic under TSan).
        {
            gshm.write( make_guard_snap( static_cast<uint32_t>( ipc::GuardState::Run ), 0u, 0u, 705uLL, test_now_mono_ns() ) );
            light_ai::app::BioRuntimeStage stage2( cfg, stop, log );
            CHECK( t, stage2.init().ok() );
            light_ai::app::BioRuntimeStageTestPeer peer2 { stage2 };
            CHECK( t, mark_unlocked_synapses_for_prune( peer2.backend(), 32u, biocore::kPruneStreakThreshold ) >= 1u );

            std::atomic<bool> done { false };
            std::atomic<bool> started { false };
            std::thread reader( [&peer2, &done, &started]() noexcept
            {
                started.store( true, std::memory_order_release );
                uint64_t sim_ns = test_now_mono_ns() + 2000000000uLL;
                while ( !done.load( std::memory_order_acquire ) )
                {
                    peer2.update_weight_stats_now( sim_ns );
                    sim_ns += 2000000000uLL;
                }
            } );
            while ( !started.load( std::memory_order_acquire ) )
                std::this_thread::yield();
            for ( uint32_t c = 0u; c < 6u; ++c )
            {
                CHECK( t, stage2.run_nightly_sleep_consolidation_at( 1770000000LL ).ok() );
            }
            done.store( true, std::memory_order_release );
            reader.join();
            CHECK( t, stage2.shutdown().ok() );
        }
        std::filesystem::remove_all( dir );
        static_cast<void>( ::shm_unlink( t_name.c_str() ) );
    }

    struct SleepRecheckCtx
    {
        const biocore::BioEngine* engine = nullptr;
        bool* saw_pausing = nullptr;
    };

    bool deny_sleep_after_phase_capture( const void* const ctx_raw ) noexcept
    {
        const auto* const ctx = static_cast<const SleepRecheckCtx*>( ctx_raw );
        if ( ctx == nullptr || ctx->engine == nullptr || ctx->saw_pausing == nullptr )
            return false;
        *ctx->saw_pausing = ( ctx->engine->phase() == biocore::SleepPhase::kPausing );
        return false;
    }

    // ag_037 #1 & #5: non-blocking try_snapshot_synapse_weights + post-phase-capture sleep gate re-check.
    void check_guard_p2b_try_snapshot_and_sleep_recheck( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        biocore::BioEngine engine {};
        std::array<double, 64> w_buf {};
        std::array<uint8_t, 64> act_buf {};
        std::size_t out_n = 99u;
        CHECK( t, !engine.try_snapshot_synapse_weights( w_buf.data(), act_buf.data(), w_buf.size(), out_n ) );
        CHECK_EQ( t, out_n, 99u );

        CHECK( t, backend.init( { 16u, 48u, 64u, 10u, nullptr } ).ok() );
        CHECK( t, engine.init( backend, 32u, 96u, 64u ).ok() );
        CHECK( t, !engine.try_snapshot_synapse_weights( nullptr, act_buf.data(), 64u, out_n ) );
        CHECK( t, engine.try_snapshot_synapse_weights( w_buf.data(), act_buf.data(), w_buf.size(), out_n ) );
        CHECK_EQ( t, out_n, 64u );
        for ( std::size_t s = 0u; s < out_n; ++s )
        {
            CHECK_EQ( t, w_buf[s], backend.synapse_weight( s ) );
            CHECK_EQ( t, act_buf[s], static_cast<uint8_t>( backend.synapse_active( s ) ? 1u : 0u ) );
        }

        // NB-3: allow_fn runs AFTER phase_ leaves kIdle; returning false resets phase_ to kIdle with zero commit.
        bool saw_pausing = false;
        const SleepRecheckCtx rctx { &engine, &saw_pausing };
        const Status st = engine.run_sleep_consolidation( &deny_sleep_after_phase_capture, &rctx );
        CHECK_EQ( t, static_cast<int>( st.code() ), static_cast<int>( Errc::Failed ) );
        CHECK( t, saw_pausing );
        CHECK( t, engine.phase() == biocore::SleepPhase::kIdle );
        CHECK( t, !engine.last_run_logged_delta() );
    }

    void check_pr_int_05a_curator_directive_and_bg_consumer( TestRun& t )
    {
        // 1. Direct CoreIpcShmHost::push_curator_directive -> Client take_curator_directive roundtrip.
        const std::string ipc_name = "/light_ai_int05a_ipc_" + std::to_string( ::getpid() );
        light_ai::sys::CoreIpcShmHost host;
        light_ai::sys::CoreIpcShmClient client;
        CHECK( t, host.open( ipc_name, true ).ok() );
        CHECK( t, client.try_attach( ipc_name ) );

        ipc::CuratorDirectivePayload sent {};
        sent.ts_mono_ns = 123456789uLL;
        sent.gen_id = 7u;
        sent.directive = static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond );
        sent.tone_tag = 1u;
        sent.scene_tag = 2u;
        sent.proactive_allowed = 1u;
        sent.topic_hash_hint = 0xCAFEuLL;
        CHECK( t, host.push_curator_directive( sent ) );
        uint32_t bp = 0u;
        uint32_t tl = 0u;
        bool pc = false;
        bool pv = false;
        client.poll_core_state( bp, tl, pc, pv );
        ipc::CuratorDirectivePayload got {};
        CHECK( t, client.take_curator_directive( got ) );
        CHECK_EQ( t, got.ts_mono_ns, sent.ts_mono_ns );
        CHECK_EQ( t, got.gen_id, sent.gen_id );
        CHECK_EQ( t, static_cast<int>( got.directive ), static_cast<int>( sent.directive ) );
        CHECK_EQ( t, static_cast<int>( got.tone_tag ), static_cast<int>( sent.tone_tag ) );
        CHECK_EQ( t, static_cast<int>( got.proactive_allowed ), 1 );
        CHECK( t, !client.take_curator_directive( got ) );
        host.close();

        // 2. Live BioRuntimeStage: CuratorVoice evaluate + telemetry + BG consumer (kChannel3 / kChannel4).
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "int05a_live" );
        const std::string shm_name = "/light_ai_int05a_telem_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_int05a_core_" + std::to_string( ::getpid() );
        BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, core_ipc_name );
        cfg.step_ms = 5;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        const auto wait_until_steady = []( const std::chrono::milliseconds timeout,
                                           const std::chrono::milliseconds poll_interval,
                                           auto&& pred ) noexcept {
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            while ( std::chrono::steady_clock::now() < deadline )
            {
                if ( pred() )
                    return true;
                std::this_thread::sleep_for( poll_interval );
            }
            return pred();
        };
        constexpr std::chrono::milliseconds wait_timeout { 5000 };
        constexpr std::chrono::milliseconds wait_poll { 2 };

        light_ai::sys::CoreIpcShmClient vclient;
        CHECK( t, vclient.try_attach( core_ipc_name ) );
        const uint64_t now_ns = test_mono_now_ns();
        vclient.publish_voice_state( now_ns, static_cast<uint32_t>( ipc::DialogFsmState::Listening ), true, false );

        const std::array<double, biocore::kBgChannelCount> ch3_elig = { 0.05, 0.05, 0.05, 0.95, 0.05 };
        CHECK( t, stage.note_bg_arbiter_input( ch3_elig, 0.0, 0.0, false, true ) );
        stage.note_visual_presence( true, now_ns );

        ipc::CuratorDirectivePayload live_dir {};
        const bool got_directive = wait_until_steady( wait_timeout, wait_poll, [&]() noexcept {
            vclient.publish_voice_state(
                test_mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::Listening ), true, false );
            uint32_t vbp = 0u;
            uint32_t vtl = 0u;
            bool vpc = false;
            bool vpv = false;
            vclient.poll_core_state( vbp, vtl, vpc, vpv );
            return vclient.take_curator_directive( live_dir );
        } );
        CHECK( t, got_directive );
        CHECK( t, stage.curator_directives_pushed() >= 1uLL );
        CHECK_EQ( t, static_cast<int>( live_dir.directive ),
                  static_cast<int>( ipc::ActionDirective::SpeakRespond ) );

        // Verify TelemetrySnapshotShm carries live curator_directive (wait for post-step telemetry publish).
        telemetry::TelemetryShmReader reader( shm_name );
        ipc::TelemetrySnapshotShm snap {};
        bool attached = false;
        const bool telem_saw_directive = wait_until_steady( wait_timeout, wait_poll, [&]() noexcept {
            vclient.publish_voice_state(
                test_mono_now_ns(), static_cast<uint32_t>( ipc::DialogFsmState::Listening ), true, false );
            return read_snapshot_retry( reader, test_mono_now_ns(), snap, attached ).ok() && attached &&
                   ( snap.curator_directive == static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond ) );
        } );
        CHECK( t, attached );
        CHECK( t, telem_saw_directive );
        CHECK_EQ( t, static_cast<int>( snap.curator_directive ),
                  static_cast<int>( ipc::ActionDirective::SpeakRespond ) );

        // Drive live BG arbiter + SBF arm/reset on running RT thread.
        const std::array<double, biocore::kBgChannelCount> ch4_elig = { 0.0, 0.0, 0.0, 0.0, 0.95 };
        CHECK( t, stage.note_bg_arbiter_input( ch4_elig, 0.0, 0.95, false, false ) );
        CHECK( t, stage.request_sbf_arm( 300.0, 0.70 ) );
        CHECK( t, stage.request_sbf_reset() );
        const bool arbiter_stepped = wait_until_steady(
            wait_timeout, wait_poll, [&]() noexcept { return stage.bg_arbiter_steps() >= 1uLL; } );
        CHECK( t, arbiter_stepped );

        CHECK( t, stage.shutdown().ok() );

        // Verify kChannel2 (SpeechGate), kChannel3 (TaskSwitch), and kChannel4 (PaceCuriosity) consumer routing.
        light_ai::app::BioRuntimeStageTestPeer peer { stage };
        bool wants_pro = false;
        bool is_cur = false;
        peer.apply_bg_dir( core::BgActionDirective::kChannel3, wants_pro, is_cur );
        CHECK_EQ( t, stage.bg_task_switch_count(), 1uLL );
        CHECK( t, !wants_pro );
        CHECK( t, !is_cur );
        peer.apply_bg_dir( core::BgActionDirective::kChannel4, wants_pro, is_cur );
        CHECK_EQ( t, stage.bg_pace_curiosity_count(), 1uLL );
        CHECK( t, wants_pro );
        CHECK( t, is_cur );
        peer.apply_bg_dir( core::BgActionDirective::kChannel2, wants_pro, is_cur );
        CHECK( t, wants_pro );
        CHECK( t, !is_cur );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_pr_int_05a_live_sleep_tier1_remap( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "int05a_remap" );
        const std::string shm_name = "/light_ai_int05a_remap_telem_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_int05a_remap_ipc_" + std::to_string( ::getpid() );
        BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, core_ipc_name );
        cfg.step_ms = 5;

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );

        light_ai::app::MemoryBridgeEntry evicted {};
        bool did_evict = false;
        CHECK( t, stage.register_memory_episode(
                      make_test_bridge_entry( 0x105A0001uLL, 42u, 101LL, 1u,
                                              light_ai::app::kMemoryModalityVision, false ),
                      evicted, did_evict ).ok() );
        CHECK_EQ( t, stage.memory_bridge_size(), static_cast<std::size_t>( 1u ) );

        // Nightly sleep consolidation auto-stages Tier-1 remap for live episodes and requests checkpoint.
        CHECK( t, stage.run_nightly_sleep_consolidation_at( 1770000000LL ).ok() );
        const auto remap_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 5000 );
        while ( stage.memory_remap_commits() == 0uLL && std::chrono::steady_clock::now() < remap_deadline )
            std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
        CHECK( t, stage.memory_remap_commits() >= 1uLL );
        CHECK( t, stage.memory_bridge_last_committed_gen() >= 1uLL );

        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_pr_int_05a_reset_presence_and_short_reconnect( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "int05a_reset_presence" );
        const std::string shm_name = "/light_ai_int05a_pres_telem_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_int05a_pres_ipc_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, core_ipc_name );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        const light_ai::app::BioRuntimeStageTestPeer peer { stage };

        constexpr uint64_t t_seen = 100000000000uLL;
        constexpr uint64_t short_outage_ns = 5000000000uLL;  // 5 seconds
        stage.note_visual_presence( true, t_seen );
        CHECK( t, peer.person_present() );
        CHECK_EQ( t, peer.last_person_seen_ns(), t_seen );

        // Camera reset passes mono_ns = 0: clears presence without clobbering last_person_seen_ns_.
        stage.note_visual_presence( false, 0uLL );
        CHECK( t, !peer.person_present() );
        CHECK_EQ( t, peer.last_person_seen_ns(), t_seen );

        // Reconnect after 5s: absence is 5s (< 10 min threshold), so CuratorVoice must NOT greet.
        stage.note_visual_presence( true, t_seen + short_outage_ns );
        CHECK( t, peer.person_present() );
        CHECK_EQ( t, peer.last_person_seen_ns(), t_seen + short_outage_ns );
        CHECK_EQ( t, peer.person_return_absence_ns(), short_outage_ns );

        biocore::CuratorVoice curator {};
        biocore::CuratorInputs cin {};
        cin.now_ns = t_seen + short_outage_ns;
        cin.wants_proactive_speak = true;
        cin.person_present = peer.person_present();
        cin.person_absence_before_return_ns = peer.person_return_absence_ns();
        cin.vad_silence_ns = 10uLL * biocore::kNsPerSec;
        const ipc::CuratorDirectivePayload dir_out = curator.evaluate( cin, 0.01 );
        CHECK_EQ( t, static_cast<int>( dir_out.scene_tag ), 1 );  // person_near, not person_returned
        CHECK_EQ( t, static_cast<int>( dir_out.directive ),
                  static_cast<int>( ipc::ActionDirective::OrientTrack ) );

        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_pr_int_07_retina_tdiff_y8_and_corollary_discharge( TestRun& t )
    {
        const std::string dir = make_temp_state_dir( "pr_int07_retina" );
        BioConfig cfg {};
        cfg.enabled = true;
        cfg.state_dir = dir;
        cfg.shm_name = std::string( "/light_ai_pr_int07_telem_" ) + std::to_string( ::getpid() );
        cfg.core_ipc_shm_name = std::string( "/light_ai_pr_int07_ipc_" ) + std::to_string( ::getpid() );
        cfg.guard_required = false;
        cfg.rt_prio = 0;
        cfg.neurons = 16;
        cfg.comps_per_neuron = 3;
        cfg.synapses = 64;
        cfg.unlink_shm_on_exit = true;
        const StopFlag stop {};
        std::ostringstream out_s {};
        std::ostringstream err_s {};
        const Log log( out_s, err_s );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );

        light_ai::vision::FoaConfig fcfg {};
        fcfg.min_inter_saccade_us = light_ai::vision::kFoaHardInterSaccadeFloorUs;
        fcfg.override_min_interval_us = light_ai::vision::kFoaStrictOverrideIntervalUs;
        light_ai::vision::FoaController foa {};
        CHECK( t, foa.init(
                      fcfg,
                      []( void* const ctx ) noexcept {
                          auto* const bio = static_cast<light_ai::app::BioRuntimeStage*>( ctx );
                          if ( bio != nullptr )
                              bio->notify_foa_corollary_discharge();
                      },
                      &stage )
                      .ok() );

        biocore::RetinaGeometry geo {};
        CHECK( t, biocore::make_retina_geometry( 64u, 64u, 64u, light_ai::app::kMaxSensorySpikes, geo ).ok() );
        const std::vector<uint8_t> y8_a( 64u * 64u, 96u );
        const std::vector<uint8_t> y8_b( 64u * 64u, 180u );

        // Before 3 frames: temporal diff not settled and cross-modal binding suppressed.
        CHECK( t, !stage.retina_temporal_settled() );
        CHECK( t, !stage.crossmodal_binding_allowed() );

        CHECK( t, stage.feed_retina_y8_frame( 1000uLL, y8_a.data(), geo ).ok() );
        CHECK( t, !stage.retina_temporal_settled() );
        CHECK( t, !stage.crossmodal_binding_allowed() );

        CHECK( t, stage.feed_retina_y8_frame( 2000uLL, y8_b.data(), geo ).ok() );
        CHECK( t, !stage.retina_temporal_settled() );
        CHECK( t, !stage.crossmodal_binding_allowed() );

        CHECK( t, stage.feed_retina_y8_frame( 3000uLL, y8_a.data(), geo ).ok() );
        CHECK( t, stage.retina_temporal_settled() );
        CHECK( t, stage.crossmodal_binding_allowed() );
        CHECK_EQ( t, stage.retina_y8_frames_processed(), 3uLL );

        // Trigger FOA saccade -> corollary discharge immediately suppresses cross-modal binding.
        light_ai::vision::FoaStepInput fin {};
        fin.now_us = 200000uLL;
        fin.target_valid = true;
        fin.target_confidence = 0.95f;
        fin.frame_luma = 0.5f;
        fin.target_pose = light_ai::vision::FoaPose { 0.25f, 0.25f, 0.5f };
        light_ai::vision::FoaStepOutput fout {};
        CHECK( t, foa.step( fin, fout ).ok() );
        CHECK( t, fout.saccade_triggered );
        CHECK( t, fout.corollary_discharge_fired );
        CHECK( t, stage.foa_corollary_discharge_events() >= 1uLL );
        CHECK( t, !stage.retina_temporal_settled() );
        CHECK( t, !stage.crossmodal_binding_allowed() );

        // Post-saccade 3-frame suppression window: frames 1 and 2 remain suppressed, frame 3 settles.
        CHECK( t, stage.feed_retina_y8_frame( 4000uLL, y8_b.data(), geo ).ok() );
        CHECK( t, !stage.crossmodal_binding_allowed() );
        CHECK( t, stage.feed_retina_y8_frame( 5000uLL, y8_a.data(), geo ).ok() );
        CHECK( t, !stage.crossmodal_binding_allowed() );
        CHECK( t, stage.feed_retina_y8_frame( 6000uLL, y8_b.data(), geo ).ok() );
        CHECK( t, stage.retina_temporal_settled() );
        CHECK( t, stage.crossmodal_binding_allowed() );

        // Fail-closed on null Y8 pointer: returns Invalid without clearing settled state.
        CHECK( t, stage.feed_retina_y8_frame( 7000uLL, nullptr, geo ).code() == Errc::Invalid );
        CHECK( t, stage.retina_temporal_settled() );
        CHECK( t, stage.shutdown().ok() );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    bool write_int09_text_file( const std::string& path, const char* const text )
    {
        std::error_code ec;
        const std::filesystem::path parent = std::filesystem::path( path ).parent_path();
        if ( !parent.empty() )
        {
            std::filesystem::create_directories( parent, ec );
            if ( ec )
            {
                return false;
            }
        }
        std::ofstream f( path, std::ios::binary | std::ios::trunc );
        if ( !f.is_open() )
        {
            return false;
        }
        f << text;
        f.flush();
        return f.good();
    }

    void check_pr_int_09_preflight_snapshot_deterministic( TestRun& t )
    {
        using light_ai::app::ModularCortexBudgetReport;
        using light_ai::app::ModularCortexRuntimeConfig;
        using light_ai::app::ModularTraceMode;

        ModularCortexRuntimeConfig cfg {};
        cfg.enabled = true;
        cfg.scale_divisor = 1u;
        cfg.enable_int16_delta = true;
        cfg.trace_mode = ModularTraceMode::Int16;
        cfg.require_cma = true;

        light_ai::sys::MeminfoSnapshot ok_snap {};
        ok_snap.mem_available_kib = 1048576uLL;
        ok_snap.cma_free_kib = 262144uLL;
        ok_snap.has_mem_available = true;
        ok_snap.has_cma_free = true;

        ModularCortexBudgetReport rep {};
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, ok_snap, rep ).ok() );
        CHECK( t, rep.preflight_ok );
        CHECK_EQ( t, rep.total_neurons, 300000u );
        CHECK_EQ( t, rep.trainable_synapses, 21000000uLL );
        CHECK( t, rep.cortex_with_ec_bytes <= light_ai::app::kModularCortexMaxBytes );
        CHECK( t, rep.total_with_plastic_bytes <= light_ai::app::kModularTotalWithPlasticMaxBytes );

        // Fail closed on MemAvailable < 600 MiB (no mutation of out_report).
        light_ai::sys::MeminfoSnapshot low_mem = ok_snap;
        low_mem.mem_available_kib = 204800uLL;
        ModularCortexBudgetReport untouched {};
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, low_mem, untouched ).code() ==
                      Errc::NoMemory );
        CHECK( t, !untouched.preflight_ok );

        // Fail closed on CmaFree < 150 MiB and on absent CmaFree when require_cma is true.
        light_ai::sys::MeminfoSnapshot low_cma = ok_snap;
        low_cma.cma_free_kib = 65536uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, low_cma, untouched ).code() ==
                      Errc::NoMemory );
        light_ai::sys::MeminfoSnapshot no_cma = ok_snap;
        no_cma.has_cma_free = false;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, no_cma, untouched ).code() ==
                      Errc::Absent );

        // Fail closed on trainable > 7% / 21M cap and on tight total cap.
        ModularCortexRuntimeConfig bad_tr = cfg;
        bad_tr.trainable_synapses = 21000001uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( bad_tr, ok_snap, untouched ).code() ==
                      Errc::Invalid );
        ModularCortexRuntimeConfig tight_cap = cfg;
        tight_cap.max_total_bytes = rep.cortex_with_ec_bytes + 1024uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( tight_cap, ok_snap, untouched ).code() ==
                      Errc::NoMemory );

        // Exact threshold boundary checks: 614399 vs 614400 KiB, 153599 vs 153600 KiB,
        // has_mem_available = false, and max_cortex_bytes violation.
        light_ai::sys::MeminfoSnapshot exact_ok {};
        exact_ok.mem_available_kib = 614400uLL;
        exact_ok.cma_free_kib = 153600uLL;
        exact_ok.has_mem_available = true;
        exact_ok.has_cma_free = true;
        ModularCortexBudgetReport exact_rep {};
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, exact_ok, exact_rep ).ok() );
        CHECK( t, exact_rep.preflight_ok );

        light_ai::sys::MeminfoSnapshot mem_minus1 = exact_ok;
        mem_minus1.mem_available_kib = 614399uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, mem_minus1, untouched ).code() ==
                      Errc::NoMemory );

        light_ai::sys::MeminfoSnapshot cma_minus1 = exact_ok;
        cma_minus1.cma_free_kib = 153599uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, cma_minus1, untouched ).code() ==
                      Errc::NoMemory );

        light_ai::sys::MeminfoSnapshot no_mem = exact_ok;
        no_mem.has_mem_available = false;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( cfg, no_mem, untouched ).code() ==
                      Errc::Absent );

        ModularCortexRuntimeConfig tight_cortex = cfg;
        tight_cortex.max_cortex_bytes = rep.cortex_with_ec_bytes - 1uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget_from_snapshot( tight_cortex, ok_snap, untouched ).code() ==
                      Errc::NoMemory );
        CHECK( t, !untouched.preflight_ok );
    }

    void check_pr_int_09_preflight_fail_closed( TestRun& t )
    {
        using light_ai::app::ModularCortexBudgetReport;
        using light_ai::app::ModularCortexRuntimeConfig;
        using light_ai::app::ModularTraceMode;

        const std::string dir = make_temp_state_dir( "pr_int09_pre" );
        const std::string ok_mem = dir + "/meminfo_ok";
        const std::string low_mem = dir + "/meminfo_low";
        const std::string low_cma = dir + "/meminfo_cma";
        CHECK( t, write_int09_text_file( ok_mem, "MemAvailable:    1048576 kB\nCmaFree:          262144 kB\n" ) );
        CHECK( t, write_int09_text_file( low_mem, "MemAvailable:     204800 kB\nCmaFree:          262144 kB\n" ) );
        CHECK( t, write_int09_text_file( low_cma, "MemAvailable:    1048576 kB\nCmaFree:           65536 kB\n" ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );

        ModularCortexRuntimeConfig cfg {};
        cfg.enabled = true;
        cfg.scale_divisor = 1u;
        cfg.enable_int16_delta = true;
        cfg.trace_mode = ModularTraceMode::Int16;
        cfg.meminfo_path = ok_mem;
        ModularCortexBudgetReport rep {};
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( cfg, log, rep ).ok() );
        CHECK( t, rep.preflight_ok );
        CHECK_EQ( t, rep.total_neurons, 300000u );
        CHECK_EQ( t, rep.trainable_synapses, 21000000uLL );
        CHECK( t, rep.cortex_with_ec_bytes <= light_ai::app::kModularCortexMaxBytes );
        CHECK( t, rep.total_with_plastic_bytes <= light_ai::app::kModularTotalWithPlasticMaxBytes );

        // Fail closed on MemAvailable < 600 MiB (no mutation of rep).
        ModularCortexRuntimeConfig bad_mem = cfg;
        bad_mem.meminfo_path = low_mem;
        ModularCortexBudgetReport untouched {};
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( bad_mem, log, untouched ).code() == Errc::NoMemory );
        CHECK( t, !untouched.preflight_ok );

        // Fail closed on CmaFree < 150 MiB.
        ModularCortexRuntimeConfig bad_cma = cfg;
        bad_cma.meminfo_path = low_cma;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( bad_cma, log, untouched ).code() == Errc::NoMemory );

        // Fail closed when trainable synapses exceed 7% / 21M cap.
        ModularCortexRuntimeConfig bad_tr = cfg;
        bad_tr.trainable_synapses = 21000001uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( bad_tr, log, untouched ).code() == Errc::Invalid );

        // Fail closed when total_with_plastic_bytes exceeds max_total_bytes.
        ModularCortexRuntimeConfig tight_cap = cfg;
        tight_cap.max_total_bytes = rep.cortex_with_ec_bytes + 1024uLL;
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( tight_cap, log, untouched ).code() == Errc::NoMemory );

        // Fail closed with Errc::Failed when meminfo_path does not exist.
        ModularCortexRuntimeConfig missing_cfg = cfg;
        missing_cfg.meminfo_path = dir + "/meminfo_does_not_exist";
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( missing_cfg, log, untouched ).code() ==
                      Errc::Failed );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_pr_int_09_modular_runtime_determinism( TestRun& t )
    {
        using light_ai::app::ModularCortexRuntime;
        using light_ai::app::ModularCortexRuntimeConfig;
        using light_ai::app::ModularTraceMode;

        const std::string dir = make_temp_state_dir( "pr_int09_det" );
        const std::string mem_path = dir + "/meminfo_ok";
        const std::string sidecar_dir = dir + "/nvme_sidecar";
        const std::string emmc_dir = dir + "/emmc_backup";
        std::filesystem::create_directories( sidecar_dir );
        std::filesystem::create_directories( emmc_dir );
        CHECK( t, write_int09_text_file( mem_path, "MemAvailable:    1048576 kB\nCmaFree:          262144 kB\n" ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );

        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 256u;
        bcfg.active_compartments = 768u;
        bcfg.active_synapses = 1024u;
        biocore::CpuNeonFp64Backend t0_a {};
        biocore::CpuNeonFp64Backend t0_b {};
        CHECK( t, t0_a.init( bcfg ).ok() );
        CHECK( t, t0_b.init( bcfg ).ok() );

        ModularCortexRuntimeConfig mcfg {};
        mcfg.enabled = true;
        mcfg.scale_divisor = 100u;
        mcfg.enable_int16_delta = true;
        mcfg.trace_mode = ModularTraceMode::Int16;
        mcfg.meminfo_path = mem_path;
        mcfg.sidecar_dir = sidecar_dir;
        mcfg.emmc_backup_dir = emmc_dir;

        // Fail-closed when use_opencl is requested on CPU-only init path.
        ModularCortexRuntimeConfig bad_ocl = mcfg;
        bad_ocl.use_opencl = true;
        ModularCortexRuntime rt_ocl_fail;
        CHECK( t, rt_ocl_fail.init( bad_ocl, t0_a, log ).code() == Errc::Invalid );
        CHECK( t, !rt_ocl_fail.ready() );

        // Disjoint sidecar vs eMMC enforcement (fail-closed if equal).
        ModularCortexRuntimeConfig bad_sc = mcfg;
        bad_sc.emmc_backup_dir = sidecar_dir;
        ModularCortexRuntime rt_bad;
        CHECK( t, !rt_bad.init( bad_sc, t0_a, log ).ok() );
        CHECK( t, !rt_bad.ready() );

        ModularCortexRuntime rt_a;
        ModularCortexRuntime rt_b;
        CHECK( t, rt_a.init( mcfg, t0_a, log ).ok() );
        CHECK( t, rt_b.init( mcfg, t0_b, log ).ok() );
        CHECK( t, rt_a.ready() && rt_a.sidecar_ready() );
        CHECK( t, rt_b.ready() && rt_b.sidecar_ready() );

        // 0-ULP bit-exact determinism across two independent runs via ModularOclStepFn.
        const biocore::AdexTier1StepConfig scfg {};
        for ( uint32_t step = 0u; step < 8u; ++step )
        {
            biocore::AdexTier1StepMetrics ma {};
            biocore::AdexTier1StepMetrics mb {};
            CHECK( t, rt_a.step_noalloc( scfg, ma ).ok() );
            CHECK( t, rt_b.step_noalloc( scfg, mb ).ok() );
            CHECK_EQ( t, ma.spike_count, mb.spike_count );
            CHECK_EQ( t, ma.sat_flag, mb.sat_flag );
        }
        CHECK_EQ( t, rt_a.step_count(), 8uLL );
        rt_a.reset();
        rt_b.reset();
        CHECK( t, !rt_a.ready() );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_pr_int_09_q213_sr_mode_and_clamp( TestRun& t )
    {
        using light_ai::app::ModularTraceMode;

        CHECK( t, light_ai::app::is_valid_modular_trace_mode( 0u ) );
        CHECK( t, light_ai::app::is_valid_modular_trace_mode( 1u ) );
        CHECK( t, light_ai::app::is_valid_modular_trace_mode( 2u ) );
        CHECK( t, light_ai::app::is_valid_modular_trace_mode( 3u ) );
        CHECK( t, !light_ai::app::is_valid_modular_trace_mode( 4u ) );
        CHECK_EQ( t, static_cast<unsigned>( light_ai::app::decode_modular_trace_mode( 0u ) ),
                  static_cast<unsigned>( ModularTraceMode::None ) );
        CHECK_EQ( t, static_cast<unsigned>( light_ai::app::decode_modular_trace_mode( 1u ) ),
                  static_cast<unsigned>( ModularTraceMode::Int16 ) );
        CHECK_EQ( t, static_cast<unsigned>( light_ai::app::decode_modular_trace_mode( 2u ) ),
                  static_cast<unsigned>( ModularTraceMode::Fp32 ) );
        CHECK_EQ( t, static_cast<unsigned>( light_ai::app::decode_modular_trace_mode( 3u ) ),
                  static_cast<unsigned>( ModularTraceMode::Int16Q213Sr ) );

        const uint64_t seed = 0x123456789ABCDEF0uLL;
        const int16_t q_neg4 = light_ai::app::quantize_trace_q213_sr( -4.0, seed, 1uLL, 0uLL );
        const int16_t q_neg_oob = light_ai::app::quantize_trace_q213_sr( -100.0, seed, 1uLL, 1uLL );
        const int16_t q_neg_inf =
            light_ai::app::quantize_trace_q213_sr( -std::numeric_limits<double>::infinity(), seed, 1uLL, 2uLL );
        CHECK_EQ( t, static_cast<int>( q_neg4 ), -32768 );
        CHECK_EQ( t, static_cast<int>( q_neg_oob ), -32768 );
        CHECK_EQ( t, static_cast<int>( q_neg_inf ), -32768 );
        CHECK_NEAR( t, light_ai::app::dequantize_trace_q213( q_neg4 ), -4.0, 1e-12 );

        const int16_t q_pos4 = light_ai::app::quantize_trace_q213_sr( 4.0, seed, 1uLL, 3uLL );
        const int16_t q_pos_oob = light_ai::app::quantize_trace_q213_sr( 100.0, seed, 1uLL, 4uLL );
        const int16_t q_pos_inf =
            light_ai::app::quantize_trace_q213_sr( std::numeric_limits<double>::infinity(), seed, 1uLL, 5uLL );
        CHECK_EQ( t, static_cast<int>( q_pos4 ), 32767 );
        CHECK_EQ( t, static_cast<int>( q_pos_oob ), 32767 );
        CHECK_EQ( t, static_cast<int>( q_pos_inf ), 32767 );
        CHECK( t, light_ai::app::dequantize_trace_q213( q_pos4 ) < 4.0 );
        CHECK_NEAR( t, light_ai::app::dequantize_trace_q213( q_pos4 ), light_ai::app::kModularTraceQ213Max, 1e-12 );

        const int16_t q_nan =
            light_ai::app::quantize_trace_q213_sr( std::numeric_limits<double>::quiet_NaN(), seed, 1uLL, 6uLL );
        CHECK_EQ( t, static_cast<int>( q_nan ), 0 );
    }

    void check_pr_int_09_q213_sr_determinism_and_unbiased( TestRun& t )
    {
        const uint64_t seed = 0x123456789ABCDEF0uLL;
        for ( uint64_t idx = 0uLL; idx < 32uLL; ++idx )
        {
            const double val = -1.25 + ( static_cast<double>( idx ) * 0.0812345 );
            const int16_t a = light_ai::app::quantize_trace_q213_sr( val, seed, 7uLL, idx );
            const int16_t b = light_ai::app::quantize_trace_q213_sr( val, seed, 7uLL, idx );
            CHECK_EQ( t, static_cast<int>( a ), static_cast<int>( b ) );
            const double u = light_ai::app::modular_trace_sr_unit_u53( seed, 7uLL, idx );
            CHECK( t, ( u >= 0.0 ) && ( u < 1.0 ) );
        }

        constexpr std::size_t slot_count = 512u;
        constexpr uint64_t step_count = 200uLL;
        const double sub_lsb_pos = 0.25 / light_ai::app::kModularTraceQ213Scale;
        const double sub_lsb_neg = -0.25 / light_ai::app::kModularTraceQ213Scale;
        double sum_pos = 0.0;
        double sum_neg = 0.0;
        for ( std::size_t s = 0u; s < slot_count; ++s )
        {
            int16_t slot_p = 0;
            int16_t slot_n = 0;
            for ( uint64_t step = 0uLL; step < step_count; ++step )
            {
                light_ai::app::update_trace_q213_sr(
                    slot_p, sub_lsb_pos, seed, step, static_cast<uint64_t>( s ) );
                light_ai::app::update_trace_q213_sr(
                    slot_n, sub_lsb_neg, seed ^ 0x55AA55AAuLL, step, static_cast<uint64_t>( s ) );
            }
            sum_pos += light_ai::app::dequantize_trace_q213( slot_p );
            sum_neg += light_ai::app::dequantize_trace_q213( slot_n );
        }
        const double expected_pos = static_cast<double>( step_count ) * sub_lsb_pos;
        const double expected_neg = static_cast<double>( step_count ) * sub_lsb_neg;
        CHECK_NEAR( t, sum_pos / static_cast<double>( slot_count ), expected_pos, 3.0e-4 );
        CHECK_NEAR( t, sum_neg / static_cast<double>( slot_count ), expected_neg, 3.0e-4 );
    }

    void check_pr_int_09_q213_sr_budget_and_compat( TestRun& t, const std::string& mem_path, const Log& log )
    {
        using light_ai::app::ModularCortexBudgetReport;
        using light_ai::app::ModularCortexRuntime;
        using light_ai::app::ModularCortexRuntimeConfig;
        using light_ai::app::ModularTraceMode;

        ModularCortexRuntimeConfig b_i16 {};
        b_i16.enabled = true;
        b_i16.scale_divisor = 1u;
        b_i16.trace_mode = ModularTraceMode::Int16;
        b_i16.meminfo_path = mem_path;
        ModularCortexRuntimeConfig b_sr = b_i16;
        b_sr.trace_mode = ModularTraceMode::Int16Q213Sr;
        ModularCortexBudgetReport rep_i16 {};
        ModularCortexBudgetReport rep_sr {};
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( b_i16, log, rep_i16 ).ok() );
        CHECK( t, light_ai::app::preflight_modular_cortex_budget( b_sr, log, rep_sr ).ok() );
        CHECK_EQ( t, rep_sr.traces_bytes, rep_i16.traces_bytes );
        CHECK( t, rep_sr.total_with_plastic_bytes <= light_ai::app::kModularTotalWithPlasticMaxBytes );

        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 256u;
        bcfg.active_compartments = 768u;
        bcfg.active_synapses = 1024u;
        biocore::CpuNeonFp64Backend t0 {};
        CHECK( t, t0.init( bcfg ).ok() );

        ModularCortexRuntimeConfig rcfg {};
        rcfg.enabled = true;
        rcfg.scale_divisor = 100u;
        rcfg.trace_mode = ModularTraceMode::Int16;
        rcfg.meminfo_path = mem_path;
        ModularCortexRuntime rt;
        CHECK( t, rt.init( rcfg, t0, log ).ok() );
        CHECK( t, rt.delta_capacity() > 0u );
        CHECK( t, rt.traces_i16_capacity() > 0u );
        CHECK_EQ( t, rt.traces_f32_capacity(), 0u );
        CHECK( t, rt.update_trace_noalloc( 0u, 0.5 ).ok() );
        CHECK_NEAR( t, rt.read_trace_noalloc( 0u ), 0.5, 2.0e-4 );

        // Mode switch to Fp32 must release Int16 trace capacity to 0.
        rcfg.trace_mode = ModularTraceMode::Fp32;
        CHECK( t, rt.init( rcfg, t0, log ).ok() );
        CHECK_EQ( t, rt.traces_i16_capacity(), 0u );
        CHECK( t, rt.traces_f32_capacity() > 0u );
        CHECK( t, rt.update_trace_noalloc( 0u, 0.125 ).ok() );
        CHECK_NEAR( t, rt.read_trace_noalloc( 0u ), 0.125, 1.0e-6 );

        // FP32 overflow clamp: large finite deltas stay finite (+/-FLT_MAX), never +/-inf.
        CHECK( t, rt.update_trace_noalloc( 0u, 1.0e300 ).ok() );
        CHECK( t, std::isfinite( rt.read_trace_noalloc( 0u ) ) );
        CHECK( t, rt.update_trace_noalloc( 0u, -1.0e300 ).ok() );
        CHECK( t, std::isfinite( rt.read_trace_noalloc( 0u ) ) );

        // reset() must release all plastic buffer capacities to 0.
        rt.reset();
        CHECK_EQ( t, rt.delta_capacity(), 0u );
        CHECK_EQ( t, rt.traces_i16_capacity(), 0u );
        CHECK_EQ( t, rt.traces_f32_capacity(), 0u );
    }

    void check_pr_int_09_q213_sr_runtime_replay( TestRun& t, const std::string& mem_path, const Log& log )
    {
        using light_ai::app::ModularCortexRuntime;
        using light_ai::app::ModularCortexRuntimeConfig;
        using light_ai::app::ModularTraceMode;

        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 256u;
        bcfg.active_compartments = 768u;
        bcfg.active_synapses = 1024u;
        biocore::CpuNeonFp64Backend t0_a {};
        biocore::CpuNeonFp64Backend t0_b {};
        CHECK( t, t0_a.init( bcfg ).ok() );
        CHECK( t, t0_b.init( bcfg ).ok() );

        ModularCortexRuntimeConfig rcfg {};
        rcfg.enabled = true;
        rcfg.scale_divisor = 100u;
        rcfg.trace_mode = ModularTraceMode::Int16Q213Sr;
        rcfg.trace_sr_seed = 0x123456789ABCDEF0uLL;
        rcfg.meminfo_path = mem_path;
        ModularCortexRuntime rt_a;
        ModularCortexRuntime rt_b;
        CHECK( t, rt_a.init( rcfg, t0_a, log ).ok() );
        CHECK( t, rt_b.init( rcfg, t0_b, log ).ok() );
        CHECK( t, rt_a.trace_count() > 0u );

        const double sub_lsb_pos = 0.25 / light_ai::app::kModularTraceQ213Scale;
        const std::size_t n_check = std::min<std::size_t>( rt_a.trace_count(), 64u );
        for ( uint32_t step = 0u; step < 4u; ++step )
        {
            biocore::AdexTier1StepMetrics ma {};
            biocore::AdexTier1StepMetrics mb {};
            CHECK( t, rt_a.step_noalloc( biocore::AdexTier1StepConfig {}, ma ).ok() );
            CHECK( t, rt_b.step_noalloc( biocore::AdexTier1StepConfig {}, mb ).ok() );
            for ( std::size_t idx = 0u; idx < n_check; ++idx )
            {
                CHECK( t, rt_a.update_trace_noalloc( idx, sub_lsb_pos ).ok() );
                CHECK( t, rt_b.update_trace_noalloc( idx, sub_lsb_pos ).ok() );
                CHECK_NEAR( t, rt_a.read_trace_noalloc( idx ), rt_b.read_trace_noalloc( idx ), 0.0 );
            }
        }
        const double before_nan = rt_a.read_trace_noalloc( 0u );
        CHECK( t, rt_a.update_trace_noalloc( 0u, std::numeric_limits<double>::quiet_NaN() ).code() == Errc::Invalid );
        CHECK_NEAR( t, rt_a.read_trace_noalloc( 0u ), before_nan, 0.0 );
        CHECK( t, rt_a.update_trace_noalloc( rt_a.trace_count(), 0.1 ).code() == Errc::Invalid );
        rt_a.reset();
        rt_b.reset();
    }

    void check_pr_int_09_q213_sr_determinism_unbiased_and_clamp( TestRun& t )
    {
        check_pr_int_09_q213_sr_mode_and_clamp( t );
        check_pr_int_09_q213_sr_determinism_and_unbiased( t );

        const std::string dir = make_temp_state_dir( "pr_int09_q213" );
        const std::string mem_path = dir + "/meminfo_ok";
        CHECK( t, write_int09_text_file( mem_path, "MemAvailable:    1048576 kB\nCmaFree:          262144 kB\n" ) );
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        check_pr_int_09_q213_sr_budget_and_compat( t, mem_path, log );
        check_pr_int_09_q213_sr_runtime_replay( t, mem_path, log );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_pr_int_09_intra_step_sr_unbiased_and_stage_wiring( TestRun& t )
    {
        using light_ai::app::BioRuntimeStage;
        using light_ai::app::ModularCortexRuntime;
        using light_ai::app::ModularCortexRuntimeConfig;
        using light_ai::app::ModularTraceMode;

        const std::string dir = make_temp_state_dir( "pr_int09_stage" );
        const std::string mem_path = dir + "/meminfo_ok";
        const std::string slot_dir = dir + "/slots";
        const std::string emmc_dir = dir + "/emmc";
        std::filesystem::create_directories( slot_dir );
        std::filesystem::create_directories( emmc_dir );
        CHECK( t, write_int09_text_file( mem_path, "MemAvailable:    1048576 kB\nCmaFree:          262144 kB\n" ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );

        // NB3: repeated update_trace_noalloc on the same idx within a single step must draw
        // independent uniforms (via trace_update_seq_) and stay 0-ULP deterministic across runs.
        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = 256u;
        bcfg.active_compartments = 768u;
        bcfg.active_synapses = 1024u;
        biocore::CpuNeonFp64Backend t0_a {};
        biocore::CpuNeonFp64Backend t0_b {};
        CHECK( t, t0_a.init( bcfg ).ok() );
        CHECK( t, t0_b.init( bcfg ).ok() );
        ModularCortexRuntimeConfig rcfg {};
        rcfg.enabled = true;
        rcfg.scale_divisor = 100u;
        rcfg.trace_mode = ModularTraceMode::Int16Q213Sr;
        rcfg.trace_sr_seed = 0xCAFEBABE12345678uLL;
        rcfg.meminfo_path = mem_path;
        ModularCortexRuntime rt_a;
        ModularCortexRuntime rt_b;
        CHECK( t, rt_a.init( rcfg, t0_a, log ).ok() );
        CHECK( t, rt_b.init( rcfg, t0_b, log ).ok() );
        const double sub_lsb = 0.25 / light_ai::app::kModularTraceQ213Scale;
        constexpr uint32_t intra_iters = 200u;
        for ( uint32_t i = 0u; i < intra_iters; ++i )
        {
            CHECK( t, rt_a.update_trace_noalloc( 0u, sub_lsb ).ok() );
            CHECK( t, rt_b.update_trace_noalloc( 0u, sub_lsb ).ok() );
        }
        CHECK_EQ( t, rt_a.step_count(), 0uLL );
        CHECK_EQ( t, rt_a.trace_update_seq(), static_cast<uint64_t>( intra_iters ) );
        CHECK_NEAR( t, rt_a.read_trace_noalloc( 0u ), rt_b.read_trace_noalloc( 0u ), 0.0 );
        CHECK( t, rt_a.read_trace_noalloc( 0u ) > 0.0 );
        rt_a.reset();
        rt_b.reset();

        // NB1: BioRuntimeStage-level wiring (invalid modular_trace_mode fail-closed + valid init & RT steps).
        const StopFlag stop_flag;
        BioConfig bad_stage_cfg {};
        bad_stage_cfg.enabled = true;
        bad_stage_cfg.step_ms = 5;
        bad_stage_cfg.cpu = 5;
        bad_stage_cfg.rt_prio = 0;
        bad_stage_cfg.neurons = 256;
        bad_stage_cfg.comps_per_neuron = 3;
        bad_stage_cfg.synapses = 1024;
        bad_stage_cfg.unlink_shm_on_exit = true;
        bad_stage_cfg.shm_name = "/light_ai_int09_bad_" + std::to_string( ::getpid() );
        bad_stage_cfg.core_ipc_shm_name = "/light_ai_int09_bad_ipc_" + std::to_string( ::getpid() );
        bad_stage_cfg.state_dir = slot_dir;
        bad_stage_cfg.emmc_backup_dir = emmc_dir;
        bad_stage_cfg.meminfo_path = mem_path;
        bad_stage_cfg.modular_cortex_enabled = true;
        bad_stage_cfg.modular_scale_divisor = 100u;
        bad_stage_cfg.modular_trace_mode = 4u;
        {
            BioRuntimeStage bad_stage( bad_stage_cfg, stop_flag, log );
            CHECK( t, bad_stage.init().code() == Errc::Invalid );
            CHECK( t, !bad_stage.initialized() );
            CHECK( t, !bad_stage.modular_cortex_ready() );
        }

        BioConfig ok_stage_cfg = bad_stage_cfg;
        ok_stage_cfg.shm_name = "/light_ai_int09_ok_" + std::to_string( ::getpid() );
        ok_stage_cfg.core_ipc_shm_name = "/light_ai_int09_ok_ipc_" + std::to_string( ::getpid() );
        ok_stage_cfg.modular_trace_mode = 3u;
        BioRuntimeStage ok_stage( ok_stage_cfg, stop_flag, log );
        CHECK( t, ok_stage.init().ok() );
        CHECK( t, ok_stage.initialized() );
        CHECK( t, ok_stage.modular_cortex_ready() );
        CHECK( t, ok_stage.modular_cortex_budget().preflight_ok );
        CHECK( t, ok_stage.start().ok() );
        for ( int wait_ms = 0; ( wait_ms < 500 ) && ( ok_stage.modular_cortex_steps_completed() < 2uLL ); wait_ms += 5 )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        }
        CHECK( t, ok_stage.shutdown().ok() );
        CHECK( t, !ok_stage.faulted() );
        CHECK( t, ok_stage.modular_cortex_steps_completed() >= 2uLL );

#if defined(BIOCORE_ENABLE_OPENCL) && (BIOCORE_ENABLE_OPENCL != 0)
        // B1: OpenCL compile-guarded contract check (symmetric rejection when use_opencl == false).
        ModularCortexRuntimeConfig ocl_bad_cfg = rcfg;
        ocl_bad_cfg.use_opencl = false;
        biocore::MaliOpenCl3Backend ocl_t0 {};
        biocore::ModularOclSlabBuffers empty_slab {};
        ModularCortexRuntime ocl_rt;
        CHECK( t, ocl_rt.init_opencl( ocl_bad_cfg, ocl_t0, empty_slab, log ).code() == Errc::Invalid );
        CHECK( t, !ocl_rt.ready() );
#endif

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    void check_p1a_nightly_sleep_guard_wiring( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "p1a_nightly_sleep_guard" );
        const std::string shm_name = "/light_ai_p1a_guard_telem_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_p1a_guard_ipc_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, core_ipc_name );

        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.bg_autonomy_guard().config_valid() );
        CHECK( t, stage.night_sleep_phase() == light_ai::NightlySleepPhase::kIdle );
        CHECK( t, stage.nightly_sleep_fsm().phase() == light_ai::NightlySleepPhase::kIdle );

        // Invalid RTC epoch (< 2026) refuses sleep without mutating FSM phase.
        const Status bad_rtc = stage.run_nightly_sleep_consolidation_at( 1000000000LL );
        CHECK( t, !bad_rtc.ok() );
        CHECK( t, stage.night_sleep_phase() == light_ai::NightlySleepPhase::kIdle );

        // Valid RTC epoch (>= 2026) runs sleep consolidation and returns FSM cleanly to kIdle.
        const Status ok_sleep = stage.run_nightly_sleep_consolidation_at( 1770000000LL );
        CHECK( t, ok_sleep.ok() );
        CHECK( t, stage.night_sleep_phase() == light_ai::NightlySleepPhase::kIdle );
        CHECK( t, stage.nightly_sleep_fsm().phase() == light_ai::NightlySleepPhase::kIdle );

        // Verify BgAutonomyGuard blocks unaddressed night vocalization during S0..S7.
        core::BgAutonomyGuard guard = stage.bg_autonomy_guard();
        const uint8_t s0_phase = static_cast<uint8_t>( light_ai::NightlySleepPhase::kS0Snapshot );
        CHECK( t, !guard.allow_night_vocalization( s0_phase, false, false ) );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // Hands over one teacher episode and runs the RT curator tick that routes it. Ticks are 20 ms apart.
    void route_episode( TestRun& t,
                        light_ai::app::BioRuntimeStage& stage,
                        const core::TeacherAttentionInput& episode,
                        uint64_t& mono_ns )
    {
        light_ai::app::BioRuntimeStageTestPeer peer { stage };
        CHECK( t, stage.note_teacher_episode( episode ) );
        mono_ns += 20'000'000uLL;
        peer.step_curator( mono_ns );
    }

    bool plasticity_gate_open( light_ai::app::BioRuntimeStage& stage, const uint64_t mono_ns )
    {
        const light_ai::app::BioRuntimeStageTestPeer peer { stage };
        bool slow_due = false;
        const biocore::FastStepConfig step = peer.make_step_cfg( mono_ns, slow_due );
        return ( step.da_stdp_gate != 0u ) && slow_due;
    }

    constexpr core::TeacherAttentionInput kLiveEpisode { 0.90f, 10.0f, 18.0f, false };
    constexpr core::TeacherAttentionInput kTvEpisode { 0.15f, 1.0f, 8.0f, false };

    // P1c: evaluate() + try_admit_episode() on the RT tick; online plasticity follows the last teacher decision.
    void check_p1c_teacher_routing_and_online_plasticity( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "p1c_teacher_routing" );
        const std::string shm_name = "/light_ai_p1c_route_telem_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, "" );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, !stage.note_teacher_episode( kLiveEpisode ) );
        CHECK( t, stage.init().ok() );
        light_ai::app::BioRuntimeStageTestPeer peer { stage };
        uint64_t mono_ns = 1'000'000'000uLL;

        // No teacher signal: nothing is routed or admitted, the awake plasticity gate keeps its own rules.
        peer.step_curator( mono_ns );
        CHECK_EQ( t, stage.teacher_attention_gate().total_admitted(), 0u );
        CHECK( t, plasticity_gate_open( stage, mono_ns ) );

        // One episode is admitted once, however many ticks follow it.
        route_episode( t, stage, kTvEpisode, mono_ns );
        for ( int tick = 0; tick < 5; ++tick )
            peer.step_curator( mono_ns += 20'000'000uLL );
        CHECK_EQ( t, stage.teacher_attention_gate().bg_admitted(), 1u );
        CHECK_EQ( t, stage.teacher_attention_gate().lesson_admitted(), 0u );
        CHECK( t, stage.last_teacher_decision().mode == core::AttentionRoutingMode::kBackgroundMode );
        CHECK_EQ( t, stage.last_teacher_decision().plasticity_scale, 0.0f );
        CHECK( t, stage.last_teacher_decision().passive_nrem_replay );
        CHECK( t, !plasticity_gate_open( stage, mono_ns ) );

        route_episode( t, stage, kLiveEpisode, mono_ns );
        CHECK_EQ( t, stage.teacher_attention_gate().lesson_admitted(), 1u );
        CHECK( t, stage.last_teacher_decision().rpe_channel_enabled );
        CHECK( t, plasticity_gate_open( stage, mono_ns ) );

        // NaN/Inf ends the lesson, even with the explicit marker, and takes no night slot.
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        const float inf_val = std::numeric_limits<float>::infinity();
        const core::TeacherAttentionInput bad_episodes[3] = {
            { nan_val, 10.0f, 18.0f, true },
            { 0.90f, inf_val, 18.0f, true },
            { 0.90f, 10.0f, -inf_val, true },
        };
        for ( const core::TeacherAttentionInput& bad : bad_episodes )
        {
            route_episode( t, stage, kLiveEpisode, mono_ns );
            CHECK( t, plasticity_gate_open( stage, mono_ns ) );
            const uint32_t admitted_before = stage.teacher_attention_gate().total_admitted();
            route_episode( t, stage, bad, mono_ns );
            CHECK( t, stage.last_teacher_decision().fail_closed );
            CHECK( t, !stage.last_teacher_decision().passive_nrem_replay );
            CHECK( t, !plasticity_gate_open( stage, mono_ns ) );
            CHECK_EQ( t, stage.teacher_attention_gate().total_admitted(), admitted_before );
        }

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // P1c: 32 of 256 background slots per night; only a finished night resets them.
    void check_p1c_night_quota_and_reset( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "p1c_night_quota" );
        const std::string shm_name = "/light_ai_p1c_quota_telem_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, "" );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        light_ai::app::BioRuntimeStageTestPeer peer { stage };
        uint64_t mono_ns = 1'000'000'000uLL;

        for ( uint32_t i = 0u; i < 40u; ++i )
        {
            route_episode( t, stage, kTvEpisode, mono_ns );
            CHECK_EQ( t, stage.teacher_attention_gate().bg_admitted(), std::min( i + 1u, 32u ) );
            CHECK( t, !plasticity_gate_open( stage, mono_ns ) );
        }
        for ( uint32_t i = 0u; i < 230u; ++i )
            route_episode( t, stage, kLiveEpisode, mono_ns );
        CHECK_EQ( t, stage.teacher_attention_gate().lesson_admitted(), 224u );
        CHECK_EQ( t, stage.teacher_attention_gate().total_admitted(), 256u );

        // A refused night (RTC before 2026) keeps the quota: its episodes were not replayed.
        CHECK( t, !stage.run_nightly_sleep_consolidation_at( 1000000000LL ).ok() );
        peer.step_curator( mono_ns += 20'000'000uLL );
        CHECK_EQ( t, stage.teacher_attention_gate().total_admitted(), 256u );

        // A finished night resets it, and the reset comes before the next episode is admitted.
        CHECK( t, stage.run_nightly_sleep_consolidation_at( 1770000000LL ).ok() );
        route_episode( t, stage, kTvEpisode, mono_ns );
        CHECK_EQ( t, stage.teacher_attention_gate().total_admitted(), 1u );
        CHECK_EQ( t, stage.teacher_attention_gate().bg_admitted(), 1u );

        // An episode that ends during the night is routed, but takes no slot.
        peer.set_night_phase( light_ai::NightlySleepPhase::kS1NremRem );
        route_episode( t, stage, kLiveEpisode, mono_ns );
        CHECK( t, stage.last_teacher_decision().mode == core::AttentionRoutingMode::kLessonMode );
        CHECK_EQ( t, stage.teacher_attention_gate().total_admitted(), 1u );
        peer.set_night_phase( light_ai::NightlySleepPhase::kIdle );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // P1c: rpe_channel_enabled == false on the live path: a reward that arrives in background is audited and dropped.
    void check_p1c_background_closes_rpe_channel( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "p1c_rpe_channel" );
        const std::string shm_name = "/light_ai_p1c_rpe_telem_" + std::to_string( ::getpid() );
        const std::string core_ipc_name = "/light_ai_p1c_rpe_ipc_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, core_ipc_name );
        core::AuditLog audit {};
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        light_ai::app::BioRuntimeStageTestPeer peer { stage };
        peer.engine().set_audit_log( &audit );
        light_ai::sys::CoreIpcShmClient client {};
        CHECK( t, client.try_attach( core_ipc_name ) );
        const auto push_reward = [&]( const uint64_t episode_id ) {
            const ipc::EventSocialReward rew = make_social_reward_event( episode_id, 6554 );
            return ipc::ring_try_push( client.shm()->voice_to_core,
                                       static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), rew );
        };
        uint64_t mono_ns = test_now_mono_ns();
        client.publish_voice_state( mono_ns, static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ), false, false );

        route_episode( t, stage, kTvEpisode, mono_ns );
        CHECK( t, push_reward( 1uLL ) );
        peer.sync_voice( mono_ns );
        CHECK( t, !peer.engine().has_pending_social_reward() );
        CHECK_EQ( t, peer.rewards_rejected(), 1u );

        route_episode( t, stage, kLiveEpisode, mono_ns );
        CHECK( t, push_reward( 2uLL ) );
        peer.sync_voice( mono_ns );
        CHECK( t, peer.engine().has_pending_social_reward() );
        CHECK_EQ( t, peer.rewards_rejected(), 1u );

        AuditCollectCtx actx {};
        CHECK( t, audit.flush( &collect_audit_record, &actx ).ok() );
        const auto is_background_reject = []( const core::AuditRecord& r ) noexcept {
            return ( r.kind == static_cast<uint16_t>( core::AuditEventKind::SocialRewardRejected ) ) &&
                   ( r.payload_c == static_cast<uint32_t>( biocore::SocialRewardReject::kTeacherBackground ) );
        };
        CHECK_EQ( t, std::count_if( actx.out.begin(), actx.out.end(), is_background_reject ), 1 );
        client.detach();
        peer.engine().set_audit_log( nullptr );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
    }

    // P1c on the live RT thread (also a TSan suite): episodes and the night come from the control thread, the published
    // da_stdp_gate_active follows the routed mode.
    void check_p1c_live_thread_handoff( TestRun& t )
    {
        std::ostringstream out_s;
        std::ostringstream err_s;
        const Log log( out_s, err_s );
        const StopFlag stop;
        const std::string dir = make_temp_state_dir( "p1c_live_thread" );
        const std::string shm_name = "/light_ai_p1c_live_telem_" + std::to_string( ::getpid() );
        const BioConfig cfg = make_small_mem_bridge_cfg( dir, shm_name, "" );
        light_ai::app::BioRuntimeStage stage( cfg, stop, log );
        CHECK( t, stage.init().ok() );
        CHECK( t, stage.start().ok() );
        telemetry::TelemetryShmReader reader( shm_name );
        const auto published_gate = [&]() {
            CHECK( t, wait_for_snapshots( stage, stage.snapshots_published() + 3uLL, 2000 ) );
            ipc::TelemetrySnapshotShm snap {};
            bool attached = false;
            CHECK( t, read_snapshot_retry( reader, test_now_mono_ns(), snap, attached ).ok() );
            return snap.da_stdp_gate_active;
        };

        CHECK_EQ( t, published_gate(), 1u );
        CHECK( t, stage.note_teacher_episode( kTvEpisode ) );
        CHECK_EQ( t, published_gate(), 0u );
        CHECK( t, stage.run_nightly_sleep_consolidation_at( 1770000000LL ).ok() );
        CHECK_EQ( t, published_gate(), 0u );
        CHECK( t, stage.note_teacher_episode( kLiveEpisode ) );
        CHECK_EQ( t, published_gate(), 1u );
        CHECK( t, stage.shutdown().ok() );

        // The night dropped the TV episode from the quota; the lesson belongs to the next one.
        CHECK_EQ( t, stage.teacher_attention_gate().bg_admitted(), 0u );
        CHECK_EQ( t, stage.teacher_attention_gate().lesson_admitted(), 1u );

        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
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
    check_guard_k60_init_survives_transient_odd_seq( t );
    check_guard_k60_init_latches_stuck_odd_seq( t );
    check_guard_fix3_n1_reward_discarded_in_arming( t );
    check_guard_fix3_n2_sleep_refused_in_arming( t );
    check_guard_g5_rate_monitor_windows( t );
    check_guard_g5_g6_runtime_wiring( t );
    check_guard_live_5_fields_and_ion_perturb( t );
    check_guard_g10_weight_stats_and_perf( t );
    check_guard_nb2_discard_rewards_stale_voice_and_audit( t );
    check_guard_nb3_sleep_aborts_on_run_to_arming( t );
    check_guard_nb4_safe_hold_during_sleep_preserves_weights( t );
    check_guard_p2b_weight_stats_sleep_concurrent_tsan( t );
    check_guard_p2b_try_snapshot_and_sleep_recheck( t );
    check_pr_int_05a_curator_directive_and_bg_consumer( t );
    check_pr_int_05a_live_sleep_tier1_remap( t );
    check_pr_int_05a_reset_presence_and_short_reconnect( t );
    check_pr_int_07_retina_tdiff_y8_and_corollary_discharge( t );
    check_pr_int_09_preflight_snapshot_deterministic( t );
    check_pr_int_09_preflight_fail_closed( t );
    check_pr_int_09_modular_runtime_determinism( t );
    check_pr_int_09_q213_sr_determinism_unbiased_and_clamp( t );
    check_pr_int_09_intra_step_sr_unbiased_and_stage_wiring( t );
    check_p1a_nightly_sleep_guard_wiring( t );
    check_p1c_teacher_routing_and_online_plasticity( t );
    check_p1c_night_quota_and_reset( t );
    check_p1c_background_closes_rpe_channel( t );
    check_p1c_live_thread_handoff( t );
}

