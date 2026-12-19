// SPDX-License-Identifier: MIT
// Unit tests for PR-HORIZON-1 Commit 1: BionHorizonContract (.bion v15), BioEngine fail-closed
// finite-horizon gate, and canonical loader / BionAbWriter quarantine rejection.

#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "check.hpp"
#include "core/bion_format.hpp"
#include "suites.hpp"

namespace
{
    bion::BionHorizonContract make_valid_contract( uint64_t start_step, uint64_t horizon_steps, uint64_t current_step ) noexcept
    {
        bion::BionHorizonContract c{};
        c.certified_step_start = start_step;
        c.valid_horizon_steps = horizon_steps;
        c.current_step_idx = current_step;
        c.dt_sec = 0.00005;
        c.max_ion_drift_certified = 1.0e-12;
        c.snapshot_reason = bion::kSnapshotNormal;
        c.backend_pair_mask = bion::kBackendPairCpuA55VsA76;
        c.reserved_zero = 0uLL;
        return c;
    }

    biocore::BioBackendInitConfig make_small_cfg() noexcept
    {
        biocore::BioBackendInitConfig cfg{};
        cfg.active_neurons = 16u;
        cfg.active_compartments = 48u;
        cfg.active_synapses = 64u;
        cfg.min_axonal_delay_ticks = 10u;
        return cfg;
    }

    bool write_bytes_to_path( const std::string& path, const std::vector<uint8_t>& bytes )
    {
        std::ofstream out( path, std::ios::binary | std::ios::trunc );
        if ( !out.is_open() )
        {
            return false;
        }
        out.write( reinterpret_cast<const char*>( bytes.data() ), static_cast<std::streamsize>( bytes.size() ) );
        return out.good();
    }

    void check_contract_codec_and_validation( TestRun& t )
    {
        const bion::BionHorizonContract orig = make_valid_contract( 100uLL, 50uLL, 125uLL );
        CHECK( t, bion::validate_horizon_contract( orig ).ok() );
        CHECK( t, bion::horizon_contract_within_bounds( orig ) );

        std::array<uint8_t, bion::kHorizonContractBytes> wire{};
        bion::serialize_horizon_contract_le( orig, wire.data() );
        bion::BionHorizonContract decoded{};
        bion::deserialize_horizon_contract_le( wire.data(), decoded );

        CHECK_EQ( t, decoded.certified_step_start, orig.certified_step_start );
        CHECK_EQ( t, decoded.valid_horizon_steps, orig.valid_horizon_steps );
        CHECK_EQ( t, decoded.current_step_idx, orig.current_step_idx );
        CHECK_EQ( t, decoded.dt_sec, orig.dt_sec );
        CHECK_EQ( t, decoded.max_ion_drift_certified, orig.max_ion_drift_certified );
        CHECK_EQ( t, decoded.snapshot_reason, orig.snapshot_reason );
        CHECK_EQ( t, decoded.backend_pair_mask, orig.backend_pair_mask );
        CHECK_EQ( t, decoded.reserved_zero, orig.reserved_zero );

        // Exact endpoint is within bounds; endpoint + 1 is outside bounds.
        const bion::BionHorizonContract at_end = make_valid_contract( 100uLL, 50uLL, 150uLL );
        const bion::BionHorizonContract past_end = make_valid_contract( 100uLL, 50uLL, 151uLL );
        CHECK( t, bion::validate_horizon_contract( at_end ).ok() );
        CHECK( t, bion::horizon_contract_within_bounds( at_end ) );
        CHECK( t, bion::validate_horizon_contract( past_end ).ok() );
        CHECK( t, !bion::horizon_contract_within_bounds( past_end ) );
    }

    void check_contract_invalid_fields( TestRun& t )
    {
        const bion::BionHorizonContract base = make_valid_contract( 100uLL, 50uLL, 110uLL );

        bion::BionHorizonContract zero_h = base;
        zero_h.valid_horizon_steps = 0uLL;
        CHECK( t, !bion::validate_horizon_contract( zero_h ).ok() );

        bion::BionHorizonContract wrap = base;
        wrap.certified_step_start = std::numeric_limits<uint64_t>::max() - 5uLL;
        wrap.valid_horizon_steps = 10uLL;
        wrap.current_step_idx = wrap.certified_step_start;
        CHECK( t, !bion::validate_horizon_contract( wrap ).ok() );

        bion::BionHorizonContract underflow = base;
        underflow.current_step_idx = 99uLL;
        CHECK( t, !bion::validate_horizon_contract( underflow ).ok() );

        bion::BionHorizonContract bad_dt = base;
        bad_dt.dt_sec = 0.0;
        CHECK( t, !bion::validate_horizon_contract( bad_dt ).ok() );
        bad_dt.dt_sec = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !bion::validate_horizon_contract( bad_dt ).ok() );

        bion::BionHorizonContract bad_drift = base;
        bad_drift.max_ion_drift_certified = 1.0e-8;
        CHECK( t, !bion::validate_horizon_contract( bad_drift ).ok() );

        bion::BionHorizonContract bad_reason = base;
        bad_reason.snapshot_reason = 4u;
        CHECK( t, !bion::validate_horizon_contract( bad_reason ).ok() );

        bion::BionHorizonContract bad_mask = base;
        bad_mask.backend_pair_mask = 0u;
        CHECK( t, !bion::validate_horizon_contract( bad_mask ).ok() );
        bad_mask.backend_pair_mask = 1u << 2;
        CHECK( t, !bion::validate_horizon_contract( bad_mask ).ok() );

        bion::BionHorizonContract bad_res = base;
        bad_res.reserved_zero = 1uLL;
        CHECK( t, !bion::validate_horizon_contract( bad_res ).ok() );
    }

    void check_bion_v15_export_and_quarantine( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );

        // Legacy export without horizon remains valid and reports present == false.
        std::vector<uint8_t> legacy_bytes;
        CHECK( t, backend.export_bion_v15( 1uLL, 1700000000000000000uLL, legacy_bytes ).ok() );
        CHECK( t, bion::validate_file_v15( legacy_bytes.data(), legacy_bytes.size() ).ok() );
        bool present = true;
        bion::BionHorizonContract extracted{};
        CHECK( t, bion::extract_horizon_contract_v15( legacy_bytes.data(), legacy_bytes.size(), present, extracted ).ok() );
        CHECK( t, !present );

        // Healthy export with horizon contract validates, extracts, and imports cleanly.
        const bion::BionHorizonContract ok_contract = make_valid_contract( 10uLL, 20uLL, 15uLL );
        std::vector<uint8_t> ok_bytes;
        CHECK( t, backend.export_bion_v15_with_horizon( 2uLL, 1700000000000000001uLL, ok_contract, ok_bytes ).ok() );
        CHECK( t, bion::validate_file_v15( ok_bytes.data(), ok_bytes.size() ).ok() );
        CHECK( t, bion::extract_horizon_contract_v15( ok_bytes.data(), ok_bytes.size(), present, extracted ).ok() );
        CHECK( t, present );
        CHECK_EQ( t, extracted.current_step_idx, 15uLL );

        biocore::CpuNeonFp64Backend loader;
        CHECK( t, loader.init( make_small_cfg() ).ok() );
        CHECK( t, loader.import_bion_v15( ok_bytes.data(), ok_bytes.size() ).ok() );

        // Quarantined BlowUpDetected snapshot passes container CRC32C but canonical loader rejects it.
        bion::BionHorizonContract blowup_contract = make_valid_contract( 10uLL, 20uLL, 16uLL );
        blowup_contract.snapshot_reason = bion::kSnapshotBlowUpDetected;
        std::vector<uint8_t> blowup_bytes;
        CHECK( t, !backend.export_bion_v15_with_horizon( 3uLL, 1700000000000000002uLL, blowup_contract, blowup_bytes ).ok() );
        CHECK( t, backend.export_bion_v15_quarantined( 3uLL, 1700000000000000002uLL, blowup_contract, blowup_bytes ).ok() );
        CHECK( t, bion::validate_file_v15( blowup_bytes.data(), blowup_bytes.size() ).ok() );
        CHECK( t, !loader.import_bion_v15( blowup_bytes.data(), blowup_bytes.size() ).ok() );
    }

    void check_bio_engine_horizon_gate( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );

        biocore::BioEngine engine;
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        CHECK( t, !engine.horizon_configured() );

        // Invalid or non-normal contracts fail closed without configuring horizon.
        const bion::BionHorizonContract bad = make_valid_contract( 0uLL, 0uLL, 0uLL );
        CHECK( t, !engine.configure_horizon( bad ).ok() );
        CHECK( t, !engine.horizon_configured() );

        bion::BionHorizonContract quarantined = make_valid_contract( 0uLL, 5uLL, 0uLL );
        quarantined.snapshot_reason = bion::kSnapshotBlowUpDetected;
        CHECK( t, !engine.configure_horizon( quarantined ).ok() );
        CHECK( t, !engine.horizon_configured() );

        // Configure horizon of N = 3 steps starting at 100.
        const bion::BionHorizonContract valid = make_valid_contract( 100uLL, 3uLL, 100uLL );
        CHECK( t, engine.configure_horizon( valid ).ok() );
        CHECK( t, engine.horizon_configured() );

        biocore::FastStepConfig step_cfg{};
        step_cfg.dt_ms = 0.05;
        step_cfg.fused_k = 1u;
        const biocore::SensorySpikeBatch empty_spikes{};
        biocore::FastStepMetrics metrics{};

        for ( uint32_t i = 0u; i < 3u; ++i )
        {
            CHECK( t, engine.step_fused( step_cfg, empty_spikes, metrics ).ok() );
            CHECK_EQ( t, engine.horizon_contract().current_step_idx, 101uLL + i );
        }

        // Snapshot exact canonical bytes at N = 3 before testing expiry.
        std::vector<uint8_t> before_expiry;
        CHECK( t, backend.export_bion_v15( 10uLL, 1700000000000000010uLL, before_expiry ).ok() );

        const Status expired_st = engine.step_fused( step_cfg, empty_spikes, metrics );
        CHECK_EQ( t, expired_st.code(), Errc::HorizonExpired );
        CHECK_EQ( t, engine.horizon_contract().current_step_idx, 103uLL );

        std::vector<uint8_t> after_expiry;
        CHECK( t, backend.export_bion_v15( 10uLL, 1700000000000000010uLL, after_expiry ).ok() );
        CHECK( t, before_expiry == after_expiry );

        // Explicit reset allows further stepping, and batch overshoot fails closed with zero mutation.
        CHECK( t, engine.reset_horizon( 103uLL, 5uLL ).ok() );
        step_cfg.fused_k = 6u;
        const Status batch_over = engine.step_fused( step_cfg, empty_spikes, metrics );
        CHECK_EQ( t, batch_over.code(), Errc::HorizonExpired );
        CHECK_EQ( t, engine.horizon_contract().current_step_idx, 103uLL );

        std::vector<uint8_t> after_batch_over;
        CHECK( t, backend.export_bion_v15( 10uLL, 1700000000000000010uLL, after_batch_over ).ok() );
        CHECK( t, before_expiry == after_batch_over );

        step_cfg.fused_k = 5u;
        CHECK( t, engine.step_fused( step_cfg, empty_spikes, metrics ).ok() );
        CHECK_EQ( t, engine.horizon_contract().current_step_idx, 108uLL );
    }

    void check_ab_writer_rejects_quarantine( TestRun& t, const std::filesystem::path& root )
    {
        const std::filesystem::path dir = root / "ab_quarantine";
        std::error_code ec;
        std::filesystem::create_directories( dir, ec );
        const std::string state_dir = dir.string();

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );

        bion::BionHorizonContract blowup = make_valid_contract( 0uLL, 10uLL, 5uLL );
        blowup.snapshot_reason = bion::kSnapshotBlowUpDetected;
        std::vector<uint8_t> blowup_bytes;
        CHECK( t, backend.export_bion_v15_quarantined( 20uLL, 1700000000000000020uLL, blowup, blowup_bytes ).ok() );

        const bion::BionHorizonContract normal = make_valid_contract( 0uLL, 10uLL, 4uLL );
        std::vector<uint8_t> normal_bytes;
        CHECK( t, backend.export_bion_v15_with_horizon( 15uLL, 1700000000000000015uLL, normal, normal_bytes ).ok() );

        const std::string slot_a = state_dir + "/slot_A.bion";
        const std::string slot_b = state_dir + "/slot_B.bion";
        CHECK( t, write_bytes_to_path( slot_a, blowup_bytes ) );
        CHECK( t, write_bytes_to_path( slot_b, normal_bytes ) );

        biocore::BionAbConfig ab_cfg{};
        ab_cfg.state_dir = state_dir;
        ab_cfg.min_free_margin_bytes = 0uLL;
        biocore::BionAbWriter writer( ab_cfg );

        biocore::BionRecoveryResult rec{};
        CHECK( t, writer.recover_latest( rec ).ok() );
        CHECK( t, rec.active_slot == biocore::BionSlotId::SlotB );
        CHECK_EQ( t, rec.generation_id, 15uLL );

        // Blocking C: armed write_next_slot must refuse a quarantined snapshot fail-closed.
        biocore::BionSlotId rejected_slot = biocore::BionSlotId::SlotA;
        const Status qst = writer.write_next_slot( blowup_bytes.data(), blowup_bytes.size(), rejected_slot );
        CHECK_EQ( t, qst.code(), Errc::Invalid );
        CHECK( t, rejected_slot == biocore::BionSlotId::None );
        CHECK_EQ( t, writer.active_generation_id(), 15uLL );

        // If only a quarantined snapshot exists, recovery fails closed.
        std::remove( slot_b.c_str() );
        biocore::BionAbWriter writer2( ab_cfg );
        biocore::BionRecoveryResult rec2{};
        CHECK( t, !writer2.recover_latest( rec2 ).ok() );
    }
    void check_pre_nan_stiff_blowup_and_latch( TestRun& t, const std::filesystem::path& root )
    {
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );
        biocore::BioEngine engine;
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        bion::BionHorizonContract stiff_h = make_valid_contract( 10uLL, 100uLL, 10uLL );
        stiff_h.dt_sec = 0.000025;
        CHECK( t, engine.configure_horizon( stiff_h ).ok() );

        const biocore::StateDigest before_digest = backend.compute_state_digest();

        // Stiff forcing on neuron 2 (soma compartment 6) trips kInvDvDtStiff BEFORE NaN or |V_m| > 250 mV.
        const std::array<uint16_t, 1u> idx = { { 2u } };
        const std::array<float, 1u> cur = { { 2000.0f } };
        const biocore::SensorySpikeBatch stiff { idx.data(), 1u, cur.data(), 1u };
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        fcfg.run_slow_stdp = 0u;
        biocore::FastStepMetrics metrics {};
        metrics.spike_count = 777u;
        metrics.ion_drift_max = 0.25;

        const Status st = engine.step_fused( fcfg, stiff, metrics );
        CHECK_EQ( t, st.code(), Errc::BlowUpDetected );
        // Blocking A: caller metrics must remain untouched on BlowUpDetected error path.
        CHECK_EQ( t, metrics.spike_count, 777u );
        CHECK_EQ( t, metrics.ion_drift_max, 0.25 );
        CHECK( t, engine.faulted() );
        CHECK_EQ( t, engine.postmortem_slot_state(), biocore::kPmSlotReady );
        CHECK_EQ( t, engine.horizon_contract().current_step_idx, 10uLL );

        const biocore::BioInvariantTelemetry tel = engine.last_invariant_telemetry();
        CHECK( t, ( tel.flags & biocore::kInvDvDtStiff ) != 0u );
        CHECK_EQ( t, tel.flags & ( biocore::kInvNonFinite | biocore::kInvVmBound ), 0u );
        CHECK_EQ( t, tel.first_fault_compartment, 6u );
        CHECK( t, std::isfinite( tel.max_abs_dv_dt ) && ( tel.max_abs_dv_dt > biocore::kMaxDvDtMvPerMs ) );

        // Re-entrant step_fused while latched returns BlowUpDetected immediately with zero state mutation.
        const biocore::SensorySpikeBatch empty_spk {};
        CHECK_EQ( t, engine.step_fused( fcfg, empty_spk, metrics ).code(), Errc::BlowUpDetected );
        // Resetting the fault latch while post-mortem slot is Ready must fail with Busy.
        CHECK_EQ( t, engine.reset_fault_latch().code(), Errc::Busy );
        // Staged post-mortem telemetry preserves the exact triggering fault flags and compartment.
        const biocore::BioInvariantTelemetry pm_tel = engine.last_postmortem_telemetry();
        CHECK_EQ( t, pm_tel.flags, tel.flags );
        CHECK_EQ( t, pm_tel.first_fault_compartment, 6u );
        // Canonical state was rolled back bit-identically.
        const biocore::StateDigest after_digest = backend.compute_state_digest();
        CHECK_EQ( t, before_digest.fnv1a_64, after_digest.fnv1a_64 );
        CHECK_EQ( t, before_digest.crc32c, after_digest.crc32c );
        CHECK_EQ( t, before_digest.tick_count, after_digest.tick_count );
        CHECK_EQ( t, before_digest.soma_v0_mv, after_digest.soma_v0_mv );
        const std::filesystem::path pm_dir = root / "pm_single";
        std::error_code pm_ec;
        std::filesystem::create_directories( pm_dir, pm_ec );
        {
            const std::string state_dir = pm_dir.string();
            std::string pm_path;
            CHECK( t, engine.drain_postmortem( state_dir, pm_path ).ok() );
            CHECK_EQ( t, engine.postmortem_slot_state(), biocore::kPmSlotEmpty );
            CHECK( t, !pm_path.empty() );

            // Quarantined file has valid CRC32C, BlowUpDetected reason, and is rejected by canonical import_bion_v15.
            std::ifstream ifs( pm_path, std::ios::binary );
            CHECK( t, ifs.is_open() );
            const std::vector<uint8_t> pm_bytes( ( std::istreambuf_iterator<char>( ifs ) ),
                                                 std::istreambuf_iterator<char>() );
            CHECK( t, bion::validate_file_v15( pm_bytes.data(), pm_bytes.size() ).ok() );
            bion::BionHorizonContract h_out {};
            bool has_h = false;
            CHECK( t, bion::extract_horizon_contract_v15( pm_bytes.data(), pm_bytes.size(), has_h, h_out ).ok() );
            CHECK( t, has_h && h_out.snapshot_reason == bion::kSnapshotBlowUpDetected );

            biocore::CpuNeonFp64Backend loader;
            CHECK( t, !loader.import_bion_v15( pm_bytes.data(), pm_bytes.size() ).ok() );

        }
        CHECK( t, engine.reset_fault_latch().ok() );
        CHECK( t, !engine.faulted() );
    }

    void check_nernst_floor_and_neg_zero_clamp( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );
        const double delta = -( biocore::kRestIntraMol[biocore::kIonCa] - ( 0.5 * biocore::kMinPositiveIonMm ) );
        backend.debug_perturb_ion_dd( 3u, biocore::kIonCa, delta, 0.0 );
        const biocore::SensorySpikeBatch empty_spk {};
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        biocore::FastStepMetrics metrics {};
        CHECK( t, backend.step_fused( fcfg, empty_spk, -1, -1, metrics ).ok() );
        const biocore::BioInvariantTelemetry tel = backend.last_invariant_telemetry();
        CHECK_EQ( t, tel.flags, biocore::kInvIonMinFloor );
        CHECK_EQ( t, tel.first_fault_compartment, 3u );
        CHECK( t, tel.min_ion_conc > 0.0f && tel.min_ion_conc < biocore::kMinPositiveIonMm );

        // Negative ion concentration clamps min_ion_conc to +0.0f (never negative or -0.0f).
        backend.debug_perturb_ion_dd( 3u, biocore::kIonCa, -1.0, 0.0 );
        CHECK( t, backend.step_fused( fcfg, empty_spk, -1, -1, metrics ).ok() );
        const biocore::BioInvariantTelemetry tel2 = backend.last_invariant_telemetry();
        CHECK( t, ( tel2.flags & biocore::kInvIonNegCa ) != 0u );
        CHECK_EQ( t, tel2.min_ion_conc, 0.0f );
        CHECK( t, !std::signbit( tel2.min_ion_conc ) );
    }

    void check_da_stdp_weight_runaway( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );
        backend.debug_set_synapse_weight_raw( 0u, 5.0 );
        const biocore::SensorySpikeBatch empty_spk {};
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        fcfg.run_slow_stdp = 1u;
        fcfg.da_stdp_gate = 1u;
        fcfg.da_delta = 0.1f;
        biocore::FastStepMetrics metrics {};
        CHECK( t, backend.step_fused( fcfg, empty_spk, -1, -1, metrics ).ok() );
        const biocore::BioInvariantTelemetry tel = backend.last_invariant_telemetry();
        CHECK( t, ( tel.flags & biocore::kInvWeightBound ) != 0u );
        CHECK_EQ( t, tel.flags & biocore::kInvNonFinite, 0u );
        CHECK_EQ( t, tel.fault_count, 0u );
        CHECK_EQ( t, tel.first_fault_compartment, biocore::kNoFaultCompartment );
    }

    void check_concurrent_postmortem_drain( TestRun& t, const std::filesystem::path& root )
    {
        const std::filesystem::path dir = root / "pm_tsan";
        std::error_code ec;
        std::filesystem::create_directories( dir, ec );
        const std::string state_dir = dir.string();

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );
        biocore::BioEngine engine;
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        bion::BionHorizonContract drain_h = make_valid_contract( 0uLL, 50uLL, 0uLL );
        drain_h.dt_sec = 0.000025;
        CHECK( t, engine.configure_horizon( drain_h ).ok() );

        std::atomic<bool> stop { false };
        std::string drained_path;
        std::thread drainer( [&engine, &state_dir, &stop, &drained_path]() {
            while ( !stop.load( std::memory_order_acquire ) )
            {
                std::string path;
                if ( engine.drain_postmortem( state_dir, path ).ok() )
                {
                    drained_path = path;
                    stop.store( true, std::memory_order_release );
                }
                else
                {
                    std::this_thread::yield();
                }
            }
        } );

        const std::array<uint16_t, 1u> idx = { { 1u } };
        const std::array<float, 1u> cur = { { 2000.0f } };
        const biocore::SensorySpikeBatch stiff { idx.data(), 1u, cur.data(), 1u };
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        biocore::FastStepMetrics metrics {};
        CHECK_EQ( t, engine.step_fused( fcfg, stiff, metrics ).code(), Errc::BlowUpDetected );
        // Re-entrant step_fused while drainer runs concurrently must remain TSan-clean.
        for ( int i = 0; i < 16; ++i )
        {
            CHECK_EQ( t, engine.step_fused( fcfg, stiff, metrics ).code(), Errc::BlowUpDetected );
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 500 );
        while ( !stop.load( std::memory_order_acquire ) && ( std::chrono::steady_clock::now() < deadline ) )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        }
        stop.store( true, std::memory_order_release );
        drainer.join();
        CHECK( t, !drained_path.empty() );
        CHECK_EQ( t, engine.postmortem_slot_state(), biocore::kPmSlotEmpty );
    }
    void check_opus_fail_closed_regressions( TestRun& t, const std::filesystem::path& root )
    {
        // F1: dt_ms mismatch vs horizon dt_sec must fail closed with Invalid and zero step advance.
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.init( make_small_cfg() ).ok() );
        biocore::BioEngine engine;
        CHECK( t, engine.init( backend, 16u, 48u, 64u ).ok() );
        bion::BionHorizonContract h = make_valid_contract( 0uLL, 20uLL, 0uLL );
        h.dt_sec = 0.00005;
        CHECK( t, engine.configure_horizon( h ).ok() );

        biocore::FastStepConfig bad_dt {};
        bad_dt.dt_ms = 0.025;
        bad_dt.fused_k = 1u;
        const biocore::SensorySpikeBatch empty_spk {};
        biocore::FastStepMetrics metrics {};
        CHECK_EQ( t, engine.step_fused( bad_dt, empty_spk, metrics ).code(), Errc::Invalid );
        CHECK_EQ( t, engine.horizon_contract().current_step_idx, 0uLL );

        // F3: restore_rollback_state rejects invalid/mismatched snapshot fail-closed.
        const biocore::CpuRollbackState empty_rb {};
        CHECK_EQ( t, backend.restore_rollback_state( empty_rb ).code(), Errc::Failed );

        // Trigger blow-up with matching dt_ms = 0.05 to verify F4, F6, and F9.
        const std::array<uint16_t, 1u> idx = { { 1u } };
        const std::array<float, 1u> cur = { { 2000.0f } };
        const biocore::SensorySpikeBatch stiff { idx.data(), 1u, cur.data(), 1u };
        biocore::FastStepConfig ok_dt {};
        ok_dt.dt_ms = 0.05;
        ok_dt.fused_k = 1u;
        CHECK_EQ( t, engine.step_fused( ok_dt, stiff, metrics ).code(), Errc::BlowUpDetected );

        // F6: run_sleep_consolidation must refuse while faulted.
        CHECK_EQ( t, engine.run_sleep_consolidation().code(), Errc::BlowUpDetected );
        // Horizon reconfiguration/reset must refuse while faulted.
        CHECK_EQ( t, engine.configure_horizon( h ).code(), Errc::BlowUpDetected );
        CHECK_EQ( t, engine.reset_horizon( 0uLL, 20uLL ).code(), Errc::BlowUpDetected );

        // F4: failed drain_postmortem preserves kPmSlotReady so retry succeeds without losing evidence.
        std::string bad_path;
        CHECK( t, !engine.drain_postmortem( "/nonexistent_aurora_dir_f4", bad_path ).ok() );
        CHECK_EQ( t, engine.postmortem_slot_state(), biocore::kPmSlotReady );

        const std::filesystem::path f9_dir = root / "pm_f9";
        std::error_code f9_ec;
        std::filesystem::create_directories( f9_dir, f9_ec );
        {
            const std::string state_dir = f9_dir.string();
            std::string path1;
            CHECK( t, engine.drain_postmortem( state_dir, path1 ).ok() );
            CHECK_EQ( t, engine.postmortem_slot_state(), biocore::kPmSlotEmpty );
            CHECK( t, engine.reset_fault_latch().ok() );

            // Blocking B: simulate power loss before unlink() leaving path1.tmp hard-linked to path1.
            std::ifstream p1_before_ifs( path1, std::ios::binary );
            const std::vector<uint8_t> p1_before( ( std::istreambuf_iterator<char>( p1_before_ifs ) ),
                                                  std::istreambuf_iterator<char>() );
            const std::string stale_tmp = path1 + ".tmp";
            CHECK_EQ( t, ::link( path1.c_str(), stale_tmp.c_str() ), 0 );

            // F9 + Blocking B: second blow-up at same step unlinks stale tmp, preserves path1, writes path2.
            CHECK_EQ( t, engine.step_fused( ok_dt, stiff, metrics ).code(), Errc::BlowUpDetected );
            std::string path2;
            CHECK( t, engine.drain_postmortem( state_dir, path2 ).ok() );
            CHECK( t, !path2.empty() && ( path2 != path1 ) );
            std::ifstream p1_after_ifs( path1, std::ios::binary );
            const std::vector<uint8_t> p1_after( ( std::istreambuf_iterator<char>( p1_after_ifs ) ),
                                                 std::istreambuf_iterator<char>() );
            CHECK( t, p1_before == p1_after );
        }
    }
}  // namespace

void test_bion_horizon( TestRun& t )
{
    const std::filesystem::path root = std::filesystem::path( "build" ) / "test_bion_horizon_tmp";
    std::error_code ec;
    std::filesystem::remove_all( root, ec );
    std::filesystem::create_directories( root, ec );

    check_contract_codec_and_validation( t );
    check_contract_invalid_fields( t );
    check_bion_v15_export_and_quarantine( t );
    check_bio_engine_horizon_gate( t );
    check_ab_writer_rejects_quarantine( t, root );
    check_pre_nan_stiff_blowup_and_latch( t, root );
    check_nernst_floor_and_neg_zero_clamp( t );
    check_da_stdp_weight_runaway( t );
    check_concurrent_postmortem_drain( t, root );
    check_opus_fail_closed_regressions( t, root );

    std::filesystem::remove_all( root, ec );
}
