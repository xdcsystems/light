// SPDX-License-Identifier: MIT
// Unit tests for externals/biocore (AoSoA-16 L2 budget, Hines CN + SG + Rush-Larsen, CuratorVoice,
// CpuNeonFp64Backend, BioBackend variant, 0 ULP .bion v15 round-trip, and --dump-hash A55/A76 determinism).

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/bio_backend.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "biocore/hines_cn_sg.hpp"
#include "check.hpp"
#include "core/bit_cast.hpp"
#include "core/log.hpp"

namespace
{
    void check_aosoa16_and_continuity( TestRun& t )
    {
        // 1-4: Warp padding & AoSoA-16 addressing
        CHECK_EQ( t, biocore::pad_to_warp16( 0u ), 0u );
        CHECK_EQ( t, biocore::pad_to_warp16( 1u ), 16u );
        CHECK_EQ( t, biocore::pad_to_warp16( 16u ), 16u );
        CHECK_EQ( t, biocore::pad_to_warp16( 257u ), 272u );
        CHECK_EQ( t, biocore::aosoa16_offset( 0u, 0u, 5u ), static_cast<size_t>( 0u ) );
        CHECK_EQ( t, biocore::aosoa16_offset( 15u, 2u, 5u ), static_cast<size_t>( 47u ) );
        CHECK_EQ( t, biocore::aosoa16_offset( 16u, 0u, 5u ), static_cast<size_t>( 80u ) );

        // 5-9: Delay ring depth & L2 768 KiB hot budget for 256N and 384N
        CHECK_EQ( t, biocore::compute_delay_ring_depth( 20u, 10u ), 32u );
        const biocore::BucketSpec b256{ 256u, 5u };
        const biocore::LayoutBudgetResult r256 = biocore::compute_l2_budget( &b256, 1u, 12000u, 32u );
        CHECK_EQ( t, r256.n_padded, 256u );
        CHECK_EQ( t, r256.c_padded, 1280u );
        CHECK( t, r256.within_l2_budget );

        const biocore::BucketSpec b384{ 384u, 5u };
        const biocore::LayoutBudgetResult r384 = biocore::compute_l2_budget( &b384, 1u, 14500u, 32u );
        CHECK( t, r384.within_l2_budget );
        CHECK( t, r384.max_synapses_allowed <= biocore::kMaxDynamicSynapses384N );

        const biocore::LayoutBudgetResult r384_over = biocore::compute_l2_budget( &b384, 1u, 16384u, 32u );
        CHECK( t, !r384_over.within_l2_budget );

        // 10-15: Connectome continuity law (forbids truncating 256N to <= 55N)
        CHECK( t, biocore::validate_connectome_continuity( 256u, 256u ).ok() );
        CHECK( t, biocore::validate_connectome_continuity( 256u, 384u ).ok() );
        CHECK( t, !biocore::validate_connectome_continuity( 256u, 55u ).ok() );
        CHECK( t, !biocore::validate_connectome_continuity( 256u, 385u ).ok() );

        float scale = -1.0f;
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_gpu_fault_phase( false, scale ) ),
                  static_cast<uint8_t>( ipc::BioPhase::DegradedFreeze ) );
        CHECK_NEAR( t, scale, 0.0f, 1e-6f );
        CHECK_EQ( t, static_cast<uint8_t>( biocore::select_gpu_fault_phase( true, scale ) ),
                  static_cast<uint8_t>( ipc::BioPhase::DegradedSlowTime ) );
        CHECK( t, scale > 0.0f && scale < 1.0f );
    }

    void check_hines_sg_and_ions( TestRun& t )
    {
        // Bernoulli exact limits, Taylor near 0, asymptotic tails, NaN guard
        CHECK_NEAR( t, biocore::bernoulli_fp64( 0.0 ), 1.0, 1e-15 );
        CHECK_NEAR( t, biocore::bernoulli_fp64( 1.0e-6 ), 1.0 - 0.5e-6, 1e-12 );
        CHECK_NEAR( t, biocore::bernoulli_fp64( -50.0 ), 50.0, 1e-12 );
        CHECK_EQ( t, biocore::bernoulli_fp64( 800.0 ), 0.0 );
        CHECK_EQ( t, biocore::bernoulli_fp64( std::numeric_limits<double>::quiet_NaN() ), 0.0 );

        // Scharfetter-Gummel: exact Fick diffusion at v=0, exact Nernst equilibrium at c_e/c_i = exp(v)
        CHECK_NEAR( t, biocore::sg_flux_fp64( 0.0, 1.0, 3.0, 2.5 ), 5.0, 1e-14 );
        CHECK_NEAR( t, biocore::sg_flux_fp64( 1.5, 2.0, 2.0 * std::exp( 1.5 ), 1.0 ), 0.0, 1e-13 );

        // Rush-Larsen unconditionally bounded in [0, 1]
        const double rl_mid = biocore::rush_larsen_step( 0.2, 2.0, 3.0, 0.05 );
        CHECK( t, rl_mid > 0.2 && rl_mid < 0.4 );
        const double rl_huge = biocore::rush_larsen_step( 0.1, 100.0, 0.0, 100.0 );
        CHECK_NEAR( t, rl_huge, 1.0, 1e-12 );

        // HH gating singularity safety at V = -40 mV and V = -55 mV
        biocore::HhGates gates{};
        const biocore::HhCurrentResult hh40 = biocore::step_hh_gates_and_currents( gates, -40.0, 0.05, 10.0 );
        const biocore::HhCurrentResult hh55 = biocore::step_hh_gates_and_currents( gates, -55.0, 0.05, 0.0 );
        CHECK( t, std::isfinite( hh40.g_total_ms_cm2 ) && std::isfinite( hh55.i_drive_ua_cm2 ) );

        // Hines CN branched tree (soma 0 -> dend1 1, dend2 2; dend1 -> distal 3): zero leak conserves total charge
        const int32_t parent[4] = { -1, 0, 0, 1 };
        const double cm[4] = { 1.0, 1.0, 1.0, 1.0 };
        const double ga[4] = { 0.0, 0.5, 0.4, 0.3 };
        const double g_zero[4] = { 0.0, 0.0, 0.0, 0.0 };
        const double i_zero[4] = { 0.0, 0.0, 0.0, 0.0 };
        double vm[4] = { -20.0, -65.0, -70.0, -80.0 };
        const double q_before = vm[0] + vm[1] + vm[2] + vm[3];
        double diag[4] = {};
        double rhs[4] = {};
        double upper[4] = {};
        for ( int step = 0; step < 50; ++step )
        {
            CHECK( t, biocore::solve_hines_cn_tree( 4u, parent, cm, ga, g_zero, i_zero, 0.05, vm, diag, rhs, upper ) );
        }
        const double q_after = vm[0] + vm[1] + vm[2] + vm[3];
        CHECK_NEAR( t, q_after, q_before, 1e-11 );
        CHECK( t, vm[1] > -65.0 && vm[0] < -20.0 );

        // Conservative ion flux & periodic FP64 renormalization
        biocore::IonMolarPool pool{ { { 0.15, 1.40, 0.001, 0.10 } }, { { 1.45, 0.04, 0.020, 1.20 } } };
        const double ref[4] = { 1.60, 1.44, 0.021, 1.30 };
        biocore::apply_conservative_ion_flux( pool, biocore::kIonNa, 0.05 );
        biocore::apply_conservative_ion_flux( pool, biocore::kIonK, -10.0 );  // clamped safely
        CHECK( t, pool.intra_mol[biocore::kIonK] > 0.0 );
        CHECK( t, biocore::compute_ion_drift_max( &pool, 1u, ref ) <= biocore::kIonConservationMaxRelErr );

        pool.intra_mol[0] += 1.0e-6;  // inject synthetic drift
        double delta_mol[4] = {};
        biocore::renormalize_ion_pools_fp64( &pool, 1u, ref, delta_mol );
        CHECK_NEAR( t, delta_mol[0], -1.0e-6, 1e-12 );
        CHECK( t, biocore::compute_ion_drift_max( &pool, 1u, ref ) <= 1e-14 );
    }

    void check_curator_voice_anti_spam( TestRun& t )
    {
        biocore::CuratorVoice cv{};
        biocore::CuratorInputs in{};
        in.now_ns = 100uLL * biocore::kNsPerMin;
        in.person_present = true;
        in.wants_proactive_speak = true;
        in.person_absence_before_return_ns = 15uLL * biocore::kNsPerMin;
        in.vad_silence_ns = 5uLL * biocore::kNsPerSec;

        // SleepQuiet hard ban
        in.circadian_phase = ipc::CircadianPhase::SleepQuiet;
        const ipc::CuratorDirectivePayload d_sleep = cv.evaluate( in, 0.0 );
        CHECK_EQ( t, d_sleep.proactive_allowed, 0u );

        // VAD silence gate blocks when < 4 s
        in.circadian_phase = ipc::CircadianPhase::Wake;
        in.vad_silence_ns = 2uLL * biocore::kNsPerSec;
        CHECK_EQ( t, cv.evaluate( in, 0.0 ).proactive_allowed, 0u );

        // Valid proactive initiation succeeds & consumes energy + sets 5m cooldown
        in.vad_silence_ns = 5uLL * biocore::kNsPerSec;
        const ipc::CuratorDirectivePayload d_ok = cv.evaluate( in, 0.0 );
        CHECK_EQ( t, d_ok.proactive_allowed, 1u );
        CHECK_EQ( t, d_ok.directive, static_cast<uint8_t>( ipc::ActionDirective::SpeakInitiate ) );

        // Cooldown blocks immediate retry
        in.now_ns += 2uLL * biocore::kNsPerMin;
        CHECK_EQ( t, cv.evaluate( in, 0.0 ).proactive_allowed, 0u );

        // Exponential backoff 5 -> 15 -> 45 min on ignored proactive speech
        cv.on_proactive_ignored();
        CHECK_EQ( t, cv.state().backoff_stage, 1u );
        CHECK_EQ( t, cv.state().cooldown_remaining_ns, 15uLL * biocore::kNsPerMin );
        cv.on_proactive_ignored();
        CHECK_EQ( t, cv.state().backoff_stage, 2u );
        CHECK_EQ( t, cv.state().cooldown_remaining_ns, 45uLL * biocore::kNsPerMin );

        // Human reply resets backoff & cooldown
        cv.on_human_replied();
        CHECK_EQ( t, cv.state().backoff_stage, 0u );
        CHECK_EQ( t, cv.state().cooldown_remaining_ns, 0uLL );

        // Daily curiosity cap <= 1/day
        in.now_ns += 2uLL * biocore::kNsPerHour;
        in.is_curiosity_candidate = true;
        in.person_absence_before_return_ns = 0uLL;
        CHECK_EQ( t, cv.evaluate( in, 600.0 ).proactive_allowed, 1u );
        in.now_ns += 10uLL * biocore::kNsPerMin;
        CHECK_EQ( t, cv.evaluate( in, 600.0 ).proactive_allowed, 0u );

        // Explicit human address always yields SPEAK_RESPOND
        in.human_addressed = true;
        CHECK_EQ( t, cv.evaluate( in, 0.0 ).directive, static_cast<uint8_t>( ipc::ActionDirective::SpeakRespond ) );
    }

    // The signal-quality fields only feed the teacher gate: safe defaults, and no effect on the directive at NaN/Inf.
    void check_curator_signal_quality_fields( TestRun& t )
    {
        biocore::CuratorInputs in{};
        CHECK_EQ( t, in.av_sync_score, 0.0f );
        CHECK_EQ( t, in.dr_ratio_db, 0.0f );
        CHECK_EQ( t, in.snr_db, 0.0f );
        CHECK( t, !in.explicit_lesson_marker );

        in.now_ns = 100uLL * biocore::kNsPerMin;
        in.person_present = true;
        in.wants_proactive_speak = true;
        in.person_absence_before_return_ns = 15uLL * biocore::kNsPerMin;
        in.vad_silence_ns = 5uLL * biocore::kNsPerSec;
        biocore::CuratorVoice clean{};
        const ipc::CuratorDirectivePayload d_clean = clean.evaluate( in, 0.0 );
        in.av_sync_score = std::numeric_limits<float>::quiet_NaN();
        in.dr_ratio_db = std::numeric_limits<float>::infinity();
        in.snr_db = -std::numeric_limits<float>::infinity();
        biocore::CuratorVoice noisy{};
        const ipc::CuratorDirectivePayload d_noisy = noisy.evaluate( in, 0.0 );
        CHECK_EQ( t, d_noisy.directive, d_clean.directive );
        CHECK_EQ( t, d_noisy.proactive_allowed, d_clean.proactive_allowed );
        CHECK_EQ( t, noisy.state().voice_energy, clean.state().voice_energy );
    }

    constexpr uint64_t kFreshBootNs = 20uLL * biocore::kNsPerSec;  // the monotonic clock soon after a reboot

    biocore::CuratorInputs proactive_inputs( const uint64_t now_ns )
    {
        biocore::CuratorInputs in{};
        in.now_ns = now_ns;
        in.person_present = true;
        in.wants_proactive_speak = true;
        in.person_absence_before_return_ns = 15uLL * biocore::kNsPerMin;
        in.vad_silence_ns = 5uLL * biocore::kNsPerSec;
        return in;
    }

    // Ticks once per simulated second; returns the number of proactive starts.
    uint32_t run_voice( biocore::CuratorVoice& cv, biocore::CuratorInputs& in, const uint32_t seconds )
    {
        uint32_t started = 0u;
        for ( uint32_t s = 0u; s < seconds; ++s )
        {
            in.now_ns += biocore::kNsPerSec;
            started += cv.evaluate( in, 1.0 ).proactive_allowed;
        }
        return started;
    }

    // A reboot: the voice state goes through a .bion file, the monotonic clock starts from a new origin.
    Status reboot_voice( const biocore::CuratorVoice& before, biocore::CpuNeonFp64Backend& after )
    {
        biocore::CpuNeonFp64Backend old_life{};
        const Status st = old_life.init( { 1u, 1u, 0u, 10u, nullptr } );
        if ( !st.ok() )
        {
            return st;
        }
        old_life.curator() = before;
        std::vector<uint8_t> bytes;
        const Status ex = old_life.export_bion_v15( 1uLL, 1700000000000000000uLL, bytes );
        return ex.ok() ? after.import_bion_v15( bytes.data(), bytes.size() ) : ex;
    }

    void check_curator_voice_reboot( TestRun& t )
    {
        // 30 days of uptime against a fresh boot, in both directions of the clock jump.
        constexpr uint64_t uptime_30d = 30uLL * biocore::kNsPerDay;
        const struct
        {
            uint64_t before;
            uint64_t after;
        } jumps[] = { { uptime_30d, kFreshBootNs }, { kFreshBootNs, uptime_30d } };
        for ( const auto& jump : jumps )
        {
            biocore::CuratorVoice cv{};
            biocore::CuratorInputs in = proactive_inputs( jump.before );
            CHECK_EQ( t, run_voice( cv, in, 1u ), 1u );
            cv.on_proactive_ignored();  // 15 min
            CHECK_EQ( t, run_voice( cv, in, 60u ), 0u );
            CHECK_EQ( t, cv.state().cooldown_remaining_ns, 14uLL * biocore::kNsPerMin );

            biocore::CpuNeonFp64Backend booted{};
            CHECK( t, reboot_voice( cv, booted ).ok() );
            biocore::CuratorVoice& after = booted.curator();
            in.now_ns = jump.after;
            CHECK_EQ( t, after.state().cooldown_remaining_ns, 14uLL * biocore::kNsPerMin );
            CHECK_EQ( t, after.state().backoff_stage, 1u );
            CHECK_EQ( t, after.state().hourly_count, 1u );
            CHECK_EQ( t, run_voice( after, in, ( 14u * 60u ) - 1u ), 0u );  // the rest of the cooldown, not a second less
            CHECK_EQ( t, run_voice( after, in, 1u ), 1u );                 // and not 30 days more
        }
    }

    void check_curator_caps_survive_reboot( TestRun& t )
    {
        // Three starts fill the hourly cap (one at second 1, then every 5 min); the curiosity cap is one per day.
        biocore::CuratorVoice cv{};
        biocore::CuratorInputs in = proactive_inputs( 30uLL * biocore::kNsPerDay );
        in.is_curiosity_candidate = true;
        CHECK_EQ( t, run_voice( cv, in, 1u ), 1u );
        CHECK_EQ( t, run_voice( cv, in, 600u ), 0u );
        in.is_curiosity_candidate = false;
        CHECK_EQ( t, run_voice( cv, in, 600u ), 2u );
        CHECK_EQ( t, cv.state().hourly_count, 3u );

        biocore::CpuNeonFp64Backend booted{};
        CHECK( t, reboot_voice( cv, booted ).ok() );
        biocore::CuratorVoice& after = booted.curator();
        in.now_ns = 0uLL;
        // 1201 s of the hour are gone: the reboot hands out no new quota for the other 2399 s.
        CHECK_EQ( t, run_voice( after, in, 3600u - 1201u - 1u ), 0u );
        CHECK_EQ( t, run_voice( after, in, 1u ), 1u );
        in.is_curiosity_candidate = true;
        CHECK_EQ( t, run_voice( after, in, 86400u - 3600u - 1u ), 0u );  // the rest of the day
        CHECK_EQ( t, run_voice( after, in, 1u ), 1u );

        // A restore into a voice that already ran on another clock: the gap between the clocks is not elapsed time.
        biocore::CuratorVoice running{};
        in = proactive_inputs( kFreshBootNs );
        CHECK_EQ( t, run_voice( running, in, 1u ), 1u );
        const biocore::CuratorVoiceState saved = running.state();
        running.load_state( saved );
        in.now_ns = 30uLL * biocore::kNsPerDay;
        CHECK_EQ( t, running.evaluate( in, 1.0 ).proactive_allowed, 0u );
        CHECK_EQ( t, running.state().cooldown_remaining_ns, saved.cooldown_remaining_ns - biocore::kNsPerSec );
        CHECK_EQ( t, running.state().hourly_count, 1u );

        // The clock steps back without a restore: the timers go on by dt, nothing is cleared. A gap of years counts as a day.
        in.now_ns = kFreshBootNs;
        const uint64_t left = running.state().cooldown_remaining_ns;
        CHECK_EQ( t, running.evaluate( in, 1.0 ).proactive_allowed, 0u );
        CHECK_EQ( t, running.state().cooldown_remaining_ns, left - biocore::kNsPerSec );
        in.wants_proactive_speak = false;
        in.now_ns = std::numeric_limits<uint64_t>::max();
        CHECK_EQ( t, running.evaluate( in, 1.0 ).proactive_allowed, 0u );
        CHECK_EQ( t, running.state().cooldown_remaining_ns, 0uLL );
        CHECK_EQ( t, running.state().hourly_count, 0u );

        // Corrupt durations: no overflow, no cap cleared by the load, the cooldown within the ladder.
        biocore::CuratorVoiceState bad = after.state();
        bad.cooldown_remaining_ns = std::numeric_limits<uint64_t>::max();
        bad.hour_elapsed_ns = std::numeric_limits<uint64_t>::max();
        bad.day_elapsed_ns = std::numeric_limits<uint64_t>::max();
        bad.voice_energy = std::numeric_limits<double>::quiet_NaN();
        after.load_state( bad );
        CHECK_EQ( t, after.state().cooldown_remaining_ns, 45uLL * biocore::kNsPerMin );
        CHECK( t, after.state().hour_elapsed_ns < biocore::kNsPerHour );
        CHECK( t, after.state().day_elapsed_ns < biocore::kNsPerDay );
        CHECK_EQ( t, after.state().voice_energy, 0.0 );
    }

    // The digest of a longer run for the A55 / A76 comparison: spikes, plasticity of both signs and ion pumps of 64 neurons,
    // one line per 1000 blocks, so that a first difference is located in time.
    void dump_determinism_run( TestRun& t, std::ostream& os )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.init( { 64u, 192u, 512u, 10u, nullptr } ).ok() );
        uint32_t spikes = 0u;
        for ( uint32_t block = 0u; block < 10000u; ++block )
        {
            const uint16_t idx[2] = { static_cast<uint16_t>( ( block / 4u ) % 64u ), static_cast<uint16_t>( ( block / 7u ) % 64u ) };
            const float cur[2] = { 35.0f, 22.5f };
            const float da = ( ( block / 100u ) % 2u == 0u ) ? 0.7f : -0.4f;
            const biocore::FastStepConfig cfg{ 0.05, 10u, da, 1u, 1u, { 0u, 0u } };
            biocore::FastStepMetrics m{};
            const Status st = cpu.step_fused( cfg, biocore::SensorySpikeBatch{ idx, 2u, cur, 2u }, -1, -1, m );
            spikes += st.ok() ? m.spike_count : 0u;
            if ( ( block % 1000u ) == 999u )
            {
                const biocore::StateDigest d = cpu.compute_state_digest();
                os << "run64 block=" << std::dec << block + 1u << " spikes=" << spikes << " fnv1a_64=" << std::hex << std::setw( 16 )
                   << d.fnv1a_64 << " crc32c=" << std::setw( 8 ) << d.crc32c << " soma_v0_bits=" << std::setw( 16 )
                   << core::bit_cast<uint64_t>( d.soma_v0_mv ) << "\n";
            }
        }
        CHECK( t, spikes > 1000u );
    }

    void check_backend_and_roundtrip( TestRun& t )
    {
        std::ostringstream log_sink;
        const Log log( log_sink, log_sink, Log::Level::Info );
        biocore::BioBackend backend( log, biocore::BioBackendKind::CpuNeonFp64 );
        CHECK_EQ( t, static_cast<uint8_t>( backend.active_kind() ), static_cast<uint8_t>( biocore::BioBackendKind::CpuNeonFp64 ) );
        CHECK_STR_EQ( t, backend.name(), "CpuNeonFp64" );
        CHECK( t, backend.run_canary().ok() );
        CHECK_EQ( t, backend.select_backend( biocore::BioBackendKind::MaliOpenCl3 ).code(), Errc::Unsupported );

        const biocore::BioBackendInitConfig cfg{ 16u, 48u, 64u, 10u, nullptr, 0u, 0u, 0u };
        CHECK( t, backend.init( cfg ).ok() );

        // fused_k > min_axonal_delay_ticks must fail
        biocore::FastStepMetrics m{};
        const biocore::FastStepConfig bad_k{ 0.05, 11u, 0.0f, 1u, 0u, { 0u, 0u } };
        CHECK( t, !backend.step_fused( bad_k, biocore::SensorySpikeBatch{}, -1, -1, m ).ok() );

        // Drive spikes, verify 0 NaN/Inf, ion conservation <= 1e-9, and 0 RT PRNG calls
        const auto rng_before = backend.cpu_backend()->rng_state();
        const uint16_t stim_idx[4] = { 0u, 1u, 2u, 3u };
        const float stim_cur[4] = { 25.0f, 22.0f, 20.0f, 18.0f };
        const biocore::SensorySpikeBatch batch{ stim_idx, 4u, stim_cur, 4u };
        const biocore::FastStepConfig awake_step{ 0.05, 10u, 0.8f, 1u, 1u, { 0u, 0u } };

        uint32_t total_spikes = 0u;
        for ( int block = 0; block < 40; ++block )
        {
            CHECK( t, backend.step_fused( awake_step, batch, -1, -1, m ).ok() );
            total_spikes += m.spike_count;
        }
        CHECK( t, total_spikes > 0u );
        CHECK_EQ( t, m.nan_inf_detected, 0u );
        CHECK( t, m.ion_drift_max <= biocore::kIonConservationMaxRelErr );
        CHECK( t, m.w_hot_bytes <= biocore::kL2HotBudgetBytes );

        const auto rng_after = backend.cpu_backend()->rng_state();
        CHECK_EQ( t, std::memcmp( &rng_before, &rng_after, sizeof( rng_before ) ), 0 );

        // QuietWatch da_stdp_gate == 0 must NOT modify synaptic weights even when da_delta != 0
        const double w0_before = backend.cpu_backend()->synapse_weight( 0u );
        const biocore::FastStepConfig quiet_step{ 0.05, 10u, 1.0f, 0u, 1u, { 0u, 0u } };
        CHECK( t, backend.step_fused( quiet_step, batch, -1, -1, m ).ok() );
        CHECK_EQ( t, core::bit_cast<uint64_t>( backend.cpu_backend()->synapse_weight( 0u ) ), core::bit_cast<uint64_t>( w0_before ) );

        // Sleep pull/push round-trip
        std::array<double, 48> vm_buf{};
        CHECK( t, backend.pull_dirty_for_sleep( vm_buf.data(), vm_buf.size() ).ok() );
        CHECK( t, backend.push_consolidated_topology_sync( vm_buf.data(), vm_buf.size() ).ok() );

        // Bit-exact 0 ULP .bion v15 export -> import -> identical digest & continuation
        const biocore::StateDigest d_orig = backend.cpu_backend()->compute_state_digest();
        std::vector<uint8_t> bion_bytes;
        CHECK( t, backend.cpu_backend()->export_bion_v15( 42uLL, 1700000000000000000uLL, bion_bytes ).ok() );

        biocore::CpuNeonFp64Backend restored{};
        CHECK( t, restored.import_bion_v15( bion_bytes.data(), bion_bytes.size() ).ok() );
        const biocore::StateDigest d_rest = restored.compute_state_digest();
        CHECK_EQ( t, d_rest.fnv1a_64, d_orig.fnv1a_64 );
        CHECK_EQ( t, d_rest.crc32c, d_orig.crc32c );
        CHECK_EQ( t, d_rest.tick_count, d_orig.tick_count );

        // Bit-exact continuation after restore
        biocore::FastStepMetrics m1{};
        biocore::FastStepMetrics m2{};
        CHECK( t, backend.step_fused( awake_step, batch, -1, -1, m1 ).ok() );
        CHECK( t, restored.step_fused( awake_step, batch, -1, -1, m2 ).ok() );
        CHECK_EQ( t, backend.cpu_backend()->compute_state_digest().fnv1a_64, restored.compute_state_digest().fnv1a_64 );

        // Optional --dump-hash for 0 ULP A55 vs A76 verification (Master Plan s3)
        if ( !t.dump_hash_path().empty() )
        {
            const biocore::StateDigest fin = restored.compute_state_digest();
            std::ofstream ofs( std::string( t.dump_hash_path() ), std::ios::binary | std::ios::trunc );
            CHECK( t, ofs.good() );
            ofs << std::hex << std::setfill( '0' )
                << "fnv1a_64=" << std::setw( 16 ) << fin.fnv1a_64 << "\n"
                << "crc32c=" << std::setw( 8 ) << fin.crc32c << "\n"
                << "tick_count=" << std::dec << fin.tick_count << "\n"
                << "soma_v0_bits=" << std::hex << std::setw( 16 ) << core::bit_cast<uint64_t>( fin.soma_v0_mv ) << "\n"
                << "ion_drift_bits=" << std::hex << std::setw( 16 ) << core::bit_cast<uint64_t>( fin.ion_drift_max ) << "\n";
            dump_determinism_run( t, ofs );
            CHECK( t, ofs.good() );
        }
    }
    void check_layout_and_hines_guards( TestRun& t )
    {
        const uint32_t u32_max = std::numeric_limits<uint32_t>::max();
        CHECK_EQ( t, biocore::pad_to_warp16( u32_max - 14u ), 0u );
        CHECK_EQ( t, biocore::pad_to_warp16( u32_max - 15u ), u32_max - 15u );
        CHECK_EQ( t, biocore::compute_delay_ring_depth( 0x80000001u, 0u ), 0u );
        CHECK_EQ( t, biocore::compute_delay_ring_depth( 0x40000000u, 0x40000001u ), 0u );

        const biocore::BucketSpec b16{ 16u, 3u };
        CHECK( t, !biocore::compute_l2_budget( nullptr, 1u, 64u, 32u ).within_l2_budget );
        CHECK( t, !biocore::compute_l2_budget( &b16, 1u, 64u, 0u ).within_l2_budget );
        const biocore::LayoutBudgetResult sat = biocore::compute_l2_budget( &b16, 1u, u32_max, 32u );
        CHECK( t, !sat.within_l2_budget );
        CHECK_EQ( t, sat.w_hot_bytes, u32_max );

        const int32_t p1[1] = { -1 };
        const double cm_zero[1] = { 0.0 };
        const double cm_one[1] = { 1.0 };
        const double z1[1] = { 0.0 };
        double vm1[1] = { -65.0 };
        double d1[1] = {};
        double r1[1] = {};
        double u1[1] = {};
        const double nan = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !biocore::solve_hines_cn_tree( 0u, p1, cm_one, z1, z1, z1, 0.05, vm1, d1, r1, u1 ) );
        CHECK( t, !biocore::solve_hines_cn_tree( 1u, nullptr, cm_one, z1, z1, z1, 0.05, vm1, d1, r1, u1 ) );
        CHECK( t, !biocore::solve_hines_cn_tree( 1u, p1, cm_one, z1, z1, z1, 0.0, vm1, d1, r1, u1 ) );
        CHECK( t, !biocore::solve_hines_cn_tree( 1u, p1, cm_one, z1, z1, z1, nan, vm1, d1, r1, u1 ) );
        CHECK( t, !biocore::solve_hines_cn_tree( 1u, p1, cm_zero, z1, z1, z1, 0.05, vm1, d1, r1, u1 ) );

        const double rl_nan = biocore::rush_larsen_step( nan, 1.0, 1.0, 0.05 );
        const double rl_ovf = biocore::rush_larsen_step( 0.5, 1.0e308, 1.0e308, 0.05 );
        CHECK( t, std::isfinite( rl_nan ) && rl_nan >= 0.0 && rl_nan <= 1.0 );
        CHECK( t, std::isfinite( rl_ovf ) && rl_ovf >= 0.0 && rl_ovf <= 1.0 );

        biocore::IonMolarPool bad_pool{ { { -0.5, nan, 0.001, 0.10 } }, { { 1.45, 0.04, 0.020, 1.20 } } };
        CHECK_EQ( t, biocore::apply_conservative_ion_flux( bad_pool, biocore::kIonNa, 0.05 ), 0.0 );
        CHECK_EQ( t, biocore::apply_conservative_ion_flux( bad_pool, biocore::kIonK, 0.05 ), 0.0 );
        const double bad_ref[4] = { nan, 0.0, 1.0, 1.0 };
        double out_delta[4] = { 1.0, 1.0, 1.0, 1.0 };
        biocore::renormalize_ion_pools_fp64( &bad_pool, 1u, nullptr, out_delta );
        biocore::renormalize_ion_pools_fp64( &bad_pool, 1u, bad_ref, nullptr );
        biocore::renormalize_ion_pools_fp64( &bad_pool, 1u, bad_ref, out_delta );
        CHECK_EQ( t, out_delta[0], 0.0 );
        CHECK_EQ( t, out_delta[1], 0.0 );
    }

    void check_curator_config_and_clock_guards( TestRun& t )
    {
        biocore::CuratorVoiceConfig bad_cfg{};
        bad_cfg.min_voice_energy = -1.0;
        bad_cfg.initiation_energy_cost = std::numeric_limits<double>::quiet_NaN();
        bad_cfg.energy_recovery_per_sec = -5.0;
        const biocore::CuratorVoice cv( bad_cfg );
        CHECK( t, std::isfinite( cv.config().min_voice_energy ) && cv.config().min_voice_energy >= 0.0 );
        CHECK( t, std::isfinite( cv.config().initiation_energy_cost ) && cv.config().initiation_energy_cost >= 0.0 );
        CHECK( t, std::isfinite( cv.config().energy_recovery_per_sec ) && cv.config().energy_recovery_per_sec >= 0.0 );

        biocore::CuratorVoice clock_cv{};
        biocore::CuratorInputs in = proactive_inputs( 100uLL * biocore::kNsPerMin );
        CHECK_EQ( t, clock_cv.evaluate( in, 1.0 ).proactive_allowed, 1u );
        const uint64_t cd_start = clock_cv.state().cooldown_remaining_ns;
        in.now_ns = ( 100uLL * biocore::kNsPerMin ) - ( 10uLL * biocore::kNsPerSec );
        CHECK_EQ( t, clock_cv.evaluate( in, 1.0 ).proactive_allowed, 0u );
        const uint64_t cd_after_back = clock_cv.state().cooldown_remaining_ns;
        CHECK_EQ( t, cd_after_back, cd_start - biocore::kNsPerSec );
        in.now_ns = ( 100uLL * biocore::kNsPerMin ) + biocore::kNsPerSec;
        CHECK_EQ( t, clock_cv.evaluate( in, 1.0 ).proactive_allowed, 0u );
        CHECK_EQ( t, clock_cv.state().cooldown_remaining_ns, cd_after_back - biocore::kNsPerSec );
    }

    bool has_nonzero_elig( const biocore::CpuNeonFp64Backend& backend )
    {
        for ( const double e : backend.e_ij_view() )
        {
            if ( e != 0.0 )
            {
                return true;
            }
        }
        return false;
    }

    void assert_weights_equal_and_elig_zero( TestRun& t,
                                             const biocore::CpuNeonFp64Backend& a,
                                             const biocore::CpuNeonFp64Backend& b )
    {
        const std::size_t n_syn = a.active_synapses();
        for ( std::size_t idx = 0u; idx < n_syn; ++idx )
        {
            CHECK_EQ( t, a.synapse_weight( idx ), b.synapse_weight( idx ) );
            CHECK_EQ( t, a.e_ij_view()[idx], 0.0 );
            CHECK_EQ( t, b.e_ij_view()[idx], 0.0 );
        }
    }

    void check_g5_da_stdp_clamp_and_consume( TestRun& t )
    {
        biocore::CpuNeonFp64Backend clamped_ref {};
        biocore::CpuNeonFp64Backend oversized {};
        const biocore::BioBackendInitConfig icfg { 16u, 80u, 64u, 20u, nullptr };
        CHECK( t, clamped_ref.init( icfg ).ok() );
        CHECK( t, oversized.init( icfg ).ok() );

        const uint16_t drive_idx[4] = { 0u, 1u, 2u, 3u };
        const float drive_cur[4] = { 45.0f, 45.0f, 45.0f, 45.0f };
        const biocore::SensorySpikeBatch drive { drive_idx, 4u, drive_cur, 4u };
        const biocore::FastStepConfig build_elig { 0.05, 10u, 0.0f, 1u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics m_a {};
        biocore::FastStepMetrics m_b {};
        for ( int step = 0; step < 8; ++step )
        {
            CHECK( t, clamped_ref.step_fused( build_elig, drive, -1, -1, m_a ).ok() );
            CHECK( t, oversized.step_fused( build_elig, drive, -1, -1, m_b ).ok() );
        }
        CHECK( t, has_nonzero_elig( clamped_ref ) );

        // QuietWatch (da_stdp_gate == 0) must not mutate w_curr or consume e_ij.
        std::vector<double> w_before( clamped_ref.active_synapses(), 0.0 );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
        {
            w_before[idx] = clamped_ref.synapse_weight( idx );
        }
        const biocore::FastStepConfig gated_off { 0.05, 10u, 5.0f, 0u, 1u, { 0u, 0u } };
        CHECK( t, clamped_ref.step_fused( gated_off, biocore::SensorySpikeBatch {}, -1, -1, m_a ).ok() );
        CHECK( t, oversized.step_fused( gated_off, biocore::SensorySpikeBatch {}, -1, -1, m_b ).ok() );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
        {
            CHECK_EQ( t, clamped_ref.synapse_weight( idx ), w_before[idx] );
        }
        CHECK( t, has_nonzero_elig( clamped_ref ) );

        // da_delta == +10.0 must clamp identically to +0.25 and consume e_ij to 0.0.
        const biocore::FastStepConfig step_clamped { 0.05, 10u, 0.25f, 1u, 1u, { 0u, 0u } };
        const biocore::FastStepConfig step_over { 0.05, 10u, 10.0f, 1u, 1u, { 0u, 0u } };
        CHECK( t, clamped_ref.step_fused( step_clamped, biocore::SensorySpikeBatch {}, -1, -1, m_a ).ok() );
        CHECK( t, oversized.step_fused( step_over, biocore::SensorySpikeBatch {}, -1, -1, m_b ).ok() );
        assert_weights_equal_and_elig_zero( t, clamped_ref, oversized );

        // Negative da_delta == -10.0 must clamp identically to -0.25 and consume e_ij to 0.0.
        for ( int step = 0; step < 8; ++step )
        {
            CHECK( t, clamped_ref.step_fused( build_elig, drive, -1, -1, m_a ).ok() );
            CHECK( t, oversized.step_fused( build_elig, drive, -1, -1, m_b ).ok() );
        }
        const biocore::FastStepConfig step_neg_clamped { 0.05, 10u, -0.25f, 1u, 1u, { 0u, 0u } };
        const biocore::FastStepConfig step_neg_over { 0.05, 10u, -10.0f, 1u, 1u, { 0u, 0u } };
        CHECK( t, clamped_ref.step_fused( step_neg_clamped, biocore::SensorySpikeBatch {}, -1, -1, m_a ).ok() );
        CHECK( t, oversized.step_fused( step_neg_over, biocore::SensorySpikeBatch {}, -1, -1, m_b ).ok() );
        assert_weights_equal_and_elig_zero( t, clamped_ref, oversized );
    }
    void check_da_stdp_preserves_elig_on_zero_rpe( TestRun& t )
    {
        biocore::CpuNeonFp64Backend backend {};
        const biocore::BioBackendInitConfig icfg { 16u, 80u, 64u, 20u, nullptr };
        CHECK( t, backend.init( icfg ).ok() );

        const uint16_t drive_idx[4] = { 0u, 1u, 2u, 3u };
        const float drive_cur[4] = { 45.0f, 45.0f, 45.0f, 45.0f };
        const biocore::SensorySpikeBatch drive { drive_idx, 4u, drive_cur, 4u };
        const biocore::FastStepConfig build_elig { 0.05, 10u, 0.0f, 1u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics metrics {};
        for ( int step = 0; step < 8; ++step )
            CHECK( t, backend.step_fused( build_elig, drive, -1, -1, metrics ).ok() );
        CHECK( t, has_nonzero_elig( backend ) );

        std::vector<double> w_before( backend.active_synapses(), 0.0 );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            w_before[idx] = backend.synapse_weight( idx );

        // 50 x 0.5 ms = 25 ms biotime with run_slow_stdp=1, da_stdp_gate=1, da_delta=0.0f:
        // e_ij must survive (not be zeroed) and w_curr must remain unchanged.
        const biocore::FastStepConfig zero_rpe_slow { 0.05, 10u, 0.0f, 1u, 1u, { 0u, 0u } };
        for ( int step = 0; step < 50; ++step )
            CHECK( t, backend.step_fused( zero_rpe_slow, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        CHECK( t, has_nonzero_elig( backend ) );
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
            CHECK_EQ( t, backend.synapse_weight( idx ), w_before[idx] );

        // Delayed non-zero reward after 25 ms biotime must change weights and then zero e_ij.
        const biocore::FastStepConfig delayed_reward { 0.05, 10u, 0.25f, 1u, 1u, { 0u, 0u } };
        CHECK( t, backend.step_fused( delayed_reward, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        bool any_w_changed = false;
        std::size_t changed_syn = 0u;
        for ( std::size_t idx = 0u; idx < w_before.size(); ++idx )
        {
            CHECK_EQ( t, backend.e_ij_view()[idx], 0.0 );
            if ( !any_w_changed && std::abs( backend.synapse_weight( idx ) - w_before[idx] ) > 1e-12 )
            {
                any_w_changed = true;
                changed_syn = idx;
            }
        }
        CHECK( t, any_w_changed );

        // w_late smoothing must still run unconditionally when da_delta == 0.0f.
        const double w_curr_target = backend.synapse_weight( changed_syn );
        const double w_late_before = backend.w_late_view()[changed_syn];
        const double gap_before = std::abs( w_curr_target - w_late_before );
        CHECK( t, gap_before > 1e-12 );
        for ( int step = 0; step < 20; ++step )
            CHECK( t, backend.step_fused( zero_rpe_slow, biocore::SensorySpikeBatch {}, -1, -1, metrics ).ok() );
        const double gap_after = std::abs( w_curr_target - backend.w_late_view()[changed_syn] );
        CHECK( t, gap_after < gap_before );
    }
}  // namespace

void test_biocore( TestRun& t )
{
    check_aosoa16_and_continuity( t );
    check_hines_sg_and_ions( t );
    check_curator_voice_anti_spam( t );
    check_curator_signal_quality_fields( t );
    check_curator_voice_reboot( t );
    check_curator_caps_survive_reboot( t );
    check_layout_and_hines_guards( t );
    check_curator_config_and_clock_guards( t );
    check_g5_da_stdp_clamp_and_consume( t );
    check_da_stdp_preserves_elig_on_zero_rpe( t );
    check_backend_and_roundtrip( t );
}
