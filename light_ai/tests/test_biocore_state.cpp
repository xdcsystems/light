// SPDX-License-Identifier: MIT
// State-safety and plasticity tests of CpuNeonFp64Backend: DA-STDP signs, Na+/K+ pump and restoring fluxes, firing-rate
// decay, digest coverage, transactional .bion import, live-connectome guards.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

#include "biocore/bio_backend.hpp"
#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/hines_cn_sg.hpp"
#include "bion_patch.hpp"
#include "check.hpp"
#include "core/log.hpp"
#include "suites.hpp"

namespace
{
    constexpr uint32_t kBlockTicks = 10u;  // one step_fused() call: 0.5 ms

    Status run_block( biocore::CpuNeonFp64Backend& cpu, const int stim_neuron, const float da, const bool slow_pass, uint32_t& spikes )
    {
        const uint16_t idx[1] = { static_cast<uint16_t>( stim_neuron < 0 ? 0 : stim_neuron ) };
        const float cur[1] = { stim_neuron < 0 ? 0.0f : 60.0f };
        const biocore::SensorySpikeBatch batch{ idx, 1u, cur, 1u };
        const biocore::FastStepConfig cfg{ 0.05, kBlockTicks, da, 1u, static_cast<uint8_t>( slow_pass ? 1 : 0 ), { 0u, 0u } };
        biocore::FastStepMetrics m{};
        const Status st = cpu.step_fused( cfg, batch, -1, -1, m );
        spikes += m.spike_count;
        return st;
    }

    struct PairingResult
    {
        double dw_0_to_1 = 0.0;  // synapse 0: pre 0 -> post 1
        double dw_1_to_0 = 0.0;  // synapse 1: pre 1 -> post 0
        uint32_t spikes = 0u;
        bool ok = true;
    };

    // Neuron `first` fires, the other one 5 ms later; 2 ms after that one DA-STDP pass reads the eligibility.
    PairingResult run_pairing_on( biocore::CpuNeonFp64Backend& cpu, const int first, const float da )
    {
        PairingResult res{};
        const double w0 = cpu.synapse_weight( 0u );
        const double w1 = cpu.synapse_weight( 1u );
        for ( int block = 0; block < 20 && res.ok; ++block )
        {
            const bool stim_first = block < 2;
            const bool stim_second = block >= 10 && block < 12;
            const int second = stim_second ? 1 - first : -1;
            res.ok = run_block( cpu, stim_first ? first : second, da, block == 19, res.spikes ).ok();
        }
        res.dw_0_to_1 = cpu.synapse_weight( 0u ) - w0;
        res.dw_1_to_0 = cpu.synapse_weight( 1u ) - w1;
        return res;
    }

    PairingResult run_pairing( const int first, const float da )
    {
        biocore::CpuNeonFp64Backend cpu{};
        const bool ok = cpu.init( { 2u, 6u, 2u, 10u, nullptr } ).ok();
        PairingResult res = run_pairing_on( cpu, first, da );
        res.ok = res.ok && ok;
        return res;
    }

    void check_da_stdp_signs( TestRun& t )
    {
        // Neuron 0 before neuron 1: pre->post for synapse 0->1 (LTP), post->pre for synapse 1->0 (LTD).
        const PairingResult reward = run_pairing( 0, 1.0f );
        CHECK( t, reward.ok );
        CHECK_EQ( t, reward.spikes, 2u );
        CHECK( t, reward.dw_0_to_1 > 0.0 );
        CHECK( t, reward.dw_1_to_0 < 0.0 );

        // A negative dopamine error flips both signs, by the same amount.
        const PairingResult punish = run_pairing( 0, -1.0f );
        CHECK( t, punish.ok );
        CHECK( t, punish.dw_0_to_1 < 0.0 );
        CHECK( t, punish.dw_1_to_0 > 0.0 );
        CHECK_NEAR( t, punish.dw_0_to_1, -reward.dw_0_to_1, 1e-15 );
        CHECK_NEAR( t, punish.dw_1_to_0, -reward.dw_1_to_0, 1e-15 );

        // The reversed order swaps the roles of the two synapses: it is the timing that decides, not the index.
        const PairingResult reversed = run_pairing( 1, 1.0f );
        CHECK( t, reversed.ok );
        CHECK( t, reversed.dw_0_to_1 < 0.0 );
        CHECK( t, reversed.dw_1_to_0 > 0.0 );

        // No prediction error: eligibility alone moves nothing.
        const PairingResult neutral = run_pairing( 0, 0.0f );
        CHECK_EQ( t, neutral.dw_0_to_1, 0.0 );
        CHECK_EQ( t, neutral.dw_1_to_0, 0.0 );
    }

    std::vector<uint8_t> snapshot_of( const biocore::CpuNeonFp64Backend& cpu )
    {
        std::vector<uint8_t> bytes;
        if ( !cpu.export_bion_v15( 1uLL, 1700000000000000000uLL, bytes ).ok() )
        {
            bytes.clear();
        }
        return bytes;
    }

    void check_stdp_follows_imported_topology( TestRun& t )
    {
        // Synapse 1 rewired by a snapshot from 1->0 to 0->1: the potentiation must follow the imported wiring.
        biocore::CpuNeonFp64Backend seed{};
        CHECK( t, seed.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
        const std::vector<uint8_t> base = snapshot_of( seed );
        const bion_patch::Layout at( base );
        const bion_patch::Field pre1{ at.syn_pre().section, at.syn_pre().offset + 2u };
        const bion_patch::Field post1{ at.syn_post().section, at.syn_post().offset + 2u };
        const std::vector<uint8_t> rewired =
            bion_patch::with_value( bion_patch::with_value( base, pre1, uint16_t{ 0u } ), post1, uint16_t{ 4u } );
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.import_bion_v15( rewired.data(), rewired.size() ).ok() );
        const PairingResult res = run_pairing_on( cpu, 0, 1.0f );
        CHECK( t, res.ok );
        CHECK( t, res.dw_0_to_1 > 0.0 );
        CHECK( t, res.dw_1_to_0 > 0.0 );
    }

    // One resting compartment whose ion pools are shifted by `delta` mol from outside to inside.
    Status load_shifted_ions( biocore::CpuNeonFp64Backend& cpu, const uint32_t ion, const double delta )
    {
        biocore::CpuNeonFp64Backend seed{};
        const Status st = seed.init( { 1u, 1u, 0u, 10u, nullptr } );
        if ( !st.ok() )
        {
            return st;
        }
        const std::vector<uint8_t> base = snapshot_of( seed );
        const bion_patch::Field pools = bion_patch::Layout( base ).ion_pools();
        auto pool = bion_patch::read<biocore::IonMolarPool>( base, pools );
        pool.intra_mol[ion] += delta;
        pool.extra_mol[ion] -= delta;
        const std::vector<uint8_t> shifted = bion_patch::with_value( base, pools, pool );
        return cpu.import_bion_v15( shifted.data(), shifted.size() );
    }

    void check_exact_transfer( TestRun& t )
    {
        // 1e6 transfers with "ugly" values: the pool total is bit-identical, not merely close.
        biocore::IonMolarPool pool{ { { 0.15, 1.40, 0.001, 0.10 } }, { { 1.45, 0.04, 0.020, 1.20 } } };
        biocore::apply_conservative_ion_flux( pool, biocore::kIonK, 1.0e-3 );  // settles both sides on the quantum grid
        const double total = pool.intra_mol[biocore::kIonK] + pool.extra_mol[biocore::kIonK];
        for ( int i = 0; i < 500000; ++i )
        {
            biocore::apply_conservative_ion_flux( pool, biocore::kIonK, -1.0 / 3.0e7 );
            biocore::apply_conservative_ion_flux( pool, biocore::kIonK, 1.0 / 3.1e7 );
        }
        CHECK_EQ( t, pool.intra_mol[biocore::kIonK] + pool.extra_mol[biocore::kIonK], total );

        // A demand above the pool is clamped: positive on both sides, and still conserved.
        biocore::apply_conservative_ion_flux( pool, biocore::kIonK, -10.0 );
        CHECK( t, pool.intra_mol[biocore::kIonK] > 0.0 );
        CHECK_EQ( t, pool.intra_mol[biocore::kIonK] + pool.extra_mol[biocore::kIonK], total );
        biocore::apply_conservative_ion_flux( pool, biocore::kIonK, 10.0 );
        CHECK( t, pool.extra_mol[biocore::kIonK] > 0.0 );
        CHECK_EQ( t, pool.intra_mol[biocore::kIonK] + pool.extra_mol[biocore::kIonK], total );
    }

    void check_pump_stoichiometry( TestRun& t )
    {
        // An Na+ load against an unloaded twin, one tick: the pump moves 3 Na+ out for 2 K+ in.
        constexpr double load = 0.10;
        biocore::CpuNeonFp64Backend rest{};
        biocore::CpuNeonFp64Backend loaded{};
        CHECK( t, load_shifted_ions( rest, biocore::kIonNa, 0.0 ).ok() );
        CHECK( t, load_shifted_ions( loaded, biocore::kIonNa, load ).ok() );
        const biocore::FastStepConfig one_tick{ 0.05, 1u, 0.0f, 1u, 0u, { 0u, 0u } };
        biocore::FastStepMetrics m{};
        CHECK( t, rest.step_fused( one_tick, biocore::SensorySpikeBatch{}, -1, -1, m ).ok() );
        CHECK( t, loaded.step_fused( one_tick, biocore::SensorySpikeBatch{}, -1, -1, m ).ok() );
        const double na_out = load - ( loaded.ion_levels( biocore::kIonNa ).intra_min - rest.ion_levels( biocore::kIonNa ).intra_min );
        const double k_in = loaded.ion_levels( biocore::kIonK ).intra_min - rest.ion_levels( biocore::kIonK ).intra_min;
        CHECK( t, na_out > 0.0 && k_in > 0.0 );
        CHECK_NEAR( t, na_out / k_in, 1.5, 0.01 );  // the passive Na+ leak differs a little between the twins
    }

    void check_ions_restored( TestRun& t )
    {
        // Every ion pushed half way to exhaustion on one side comes back to the resting level within 10 s.
        for ( uint32_t ion = 0u; ion < biocore::kIonCount; ++ion )
        {
            const double delta = ( ion == biocore::kIonNa ) ? 0.5 * biocore::kRestExtraMol[ion] : -0.5 * biocore::kRestIntraMol[ion];
            biocore::CpuNeonFp64Backend cpu{};
            CHECK( t, load_shifted_ions( cpu, ion, delta ).ok() );
            uint32_t spikes = 0u;
            bool ok = true;
            for ( int block = 0; block < 20000 && ok; ++block )
            {
                ok = run_block( cpu, -1, 0.0f, false, spikes ).ok();
            }
            CHECK( t, ok );
            const biocore::IonLevels levels = cpu.ion_levels( ion );
            CHECK_NEAR( t, levels.intra_min / biocore::kRestIntraMol[ion], 1.0, 0.01 );
            CHECK_NEAR( t, levels.extra_min / biocore::kRestExtraMol[ion], 1.0, 0.01 );
            CHECK( t, cpu.compute_state_digest().ion_drift_max <= biocore::kIonConservationMaxRelErr );
        }
    }

    void check_firing_rate_decay( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
        uint32_t spikes = 0u;
        for ( int block = 0; block < 10; ++block )
        {
            CHECK( t, run_block( cpu, block < 2 ? 0 : -1, 0.0f, false, spikes ).ok() );
        }
        CHECK_EQ( t, spikes, 1u );
        const double peak = cpu.firing_rate_ema( 0u );
        CHECK( t, peak > 0.0 );
        for ( int block = 0; block < 100; ++block )
        {
            CHECK( t, run_block( cpu, -1, 0.0f, false, spikes ).ok() );
        }
        CHECK_EQ( t, spikes, 1u );
        CHECK_NEAR( t, cpu.firing_rate_ema( 0u ) / peak, std::pow( 0.9995, 1000.0 ), 1e-9 );  // decays every silent tick
    }

    // A 16N engine with spikes, traces and weights behind it.
    Status make_active_16n( biocore::CpuNeonFp64Backend& cpu )
    {
        Status st = cpu.init( { 16u, 48u, 64u, 10u, nullptr } );
        uint32_t spikes = 0u;
        for ( int block = 0; block < 60 && st.ok(); ++block )
        {
            st = run_block( cpu, block % 16, 0.5f, true, spikes );
        }
        return ( st.ok() && spikes == 0u ) ? make_status( Errc::Failed, "no spikes" ) : st;
    }

    void check_digest_coverage( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, make_active_16n( cpu ).ok() );
        const std::vector<uint8_t> base = snapshot_of( cpu );
        const bion_patch::Layout at( base );
        const uint64_t ref = cpu.compute_state_digest().fnv1a_64;

        // One changed field at a time, every value still valid: the import passes and the digest must differ.
        const struct
        {
            const char* name;
            std::vector<uint8_t> bytes;
        } cases[] = {
            { "pre_trace", bion_patch::with_value( base, at.pre_trace(), 0.123 ) },
            { "post_trace", bion_patch::with_value( base, at.post_trace(), 0.123 ) },
            { "firing_rate_ema", bion_patch::with_value( base, at.firing_rate(), 0.123 ) },
            { "bg_state", bion_patch::with_value( base, at.bg_state(), 0.25 ) },
            { "e_ij", bion_patch::with_value( base, at.e_ij(), 0.5 ) },
            { "w_init", bion_patch::with_value( base, at.w_init(), 0.5 ) },
            { "ring_cursor", bion_patch::with_value( base, at.ring_cursor(), bion_patch::read<uint32_t>( base, at.ring_cursor() ) ^ 1u ) },
            { "delay_ring", bion_patch::with_value( base, at.delay_ring(), uint64_t{ 0x5555u } ) },
            { "syn_active", bion_patch::with_value( base, at.syn_active(), ~uint64_t{ 1u } ) },
            { "prune_streak", bion_patch::with_value( base, at.prune_streak(), uint8_t{ 3u } ) },
            { "parent", bion_patch::with_value( base, at.parent( 2u ), int32_t{ 0 } ) },
            { "cm", bion_patch::with_value( base, at.cm(), 1.5 ) },
            { "g_axial", bion_patch::with_value( base, at.g_axial( 1u ), 0.5 ) },
            { "syn_pre", bion_patch::with_value( base, at.syn_pre(), uint16_t{ 7u } ) },
            { "syn_post", bion_patch::with_value( base, at.syn_post(), uint16_t{ 7u } ) },
            { "syn_delay", bion_patch::with_value( base, at.syn_delay(), uint16_t{ 17u } ) },
            { "syn_type", bion_patch::with_value( base, at.syn_type(), uint8_t{ 1u } ) },
        };
        for ( const auto& c : cases )
        {
            biocore::CpuNeonFp64Backend other{};
            const bool detected =
                other.import_bion_v15( c.bytes.data(), c.bytes.size() ).ok() && other.compute_state_digest().fnv1a_64 != ref;
            CHECK_STR_EQ( t, std::string( detected ? "" : c.name ), "" );
        }
    }

    std::vector<uint8_t> with_short_fast_section( std::vector<uint8_t> bytes )
    {
        bion::HeaderV15 hdr = bion_patch::header_of( bytes );
        bion::SectionEntry& sec = hdr.sections[bion::kSecFastState];
        sec.length_bytes -= sizeof( uint64_t );
        const uint64_t zero = 0uLL;
        std::memcpy( bytes.data() + sec.offset_bytes + sec.length_bytes, &zero, sizeof( zero ) );
        bion_patch::refinalize( bytes, hdr );
        return bytes;
    }

    void check_failed_import_is_atomic( TestRun& t )
    {
        biocore::CpuNeonFp64Backend live{};
        biocore::CpuNeonFp64Backend twin{};
        CHECK( t, make_active_16n( live ).ok() );
        CHECK( t, make_active_16n( twin ).ok() );
        const uint64_t ref = live.compute_state_digest().fnv1a_64;
        CHECK_EQ( t, twin.compute_state_digest().fnv1a_64, ref );

        const std::vector<uint8_t> base = snapshot_of( live );
        const bion_patch::Layout at( base );
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<uint8_t> bad_ref = base;
        bion::HeaderV15 bad_ref_hdr = bion_patch::header_of( base );
        bad_ref_hdr.m_total_ref_mol[biocore::kIonK] = 0.0;
        bion_patch::refinalize( bad_ref, bad_ref_hdr );
        std::vector<uint8_t> broken_crc = base;
        broken_crc[bion::kHeaderBytes + 100u] ^= 0xFFu;

        const struct
        {
            const char* name;
            std::vector<uint8_t> bytes;
        } cases[] = {
            { "broken crc", broken_crc },
            { "m_total_ref 0", bad_ref },
            { "dt_ms 0", bion_patch::with_value( base, at.dt_ms(), 0.0 ) },
            { "g_axial negative", bion_patch::with_value( base, at.g_axial( 1u ), -1.0 ) },
            { "w_init NaN", bion_patch::with_value( base, at.w_init(), nan ) },
            { "w_late NaN", bion_patch::with_value( base, at.w_late(), nan ) },
            { "pre_trace NaN", bion_patch::with_value( base, at.pre_trace(), nan ) },
            { "homeo_scale NaN", bion_patch::with_value( base, at.homeo_scale(), nan ) },
            { "bg_state rpe NaN", bion_patch::with_value( base, at.bg_state(), nan ) },
            { "bg_state rpe > 1", bion_patch::with_value( base, at.bg_state(), 1.5 ) },
            { "modifier NaN", bion_patch::with_value( base, at.mod_table(), nan ) },
            { "GRN NaN", bion_patch::with_value( base, at.grn(), nan ) },
            { "short section", with_short_fast_section( base ) },
            { "syn_pre == N", bion_patch::with_value( base, at.syn_pre(), uint16_t{ 16u } ) },
            { "syn_pre 65535", bion_patch::with_value( base, at.syn_pre(), uint16_t{ 65535u } ) },
            { "syn_post == C", bion_patch::with_value( base, at.syn_post(), uint16_t{ 48u } ) },
            { "delay 0", bion_patch::with_value( base, at.syn_delay(), uint16_t{ 0u } ) },
            { "delay below min", bion_patch::with_value( base, at.syn_delay(), uint16_t{ 9u } ) },
            { "delay == depth", bion_patch::with_value( base, at.syn_delay(), uint16_t{ 32u } ) },
            { "syn_type 2", bion_patch::with_value( base, at.syn_type(), uint8_t{ 2u } ) },
            { "parent self", bion_patch::with_value( base, at.parent( 1u ), int32_t{ 1 } ) },
            { "parent negative", bion_patch::with_value( base, at.parent( 1u ), int32_t{ -7 } ) },
            { "root with parent", bion_patch::with_value( base, at.parent( 0u ), int32_t{ 0 } ) },
            { "cm 0", bion_patch::with_value( base, at.cm(), 0.0 ) },
            { "ring depth 64", bion_patch::with_value( base, at.ring_depth(), uint32_t{ 64u } ) },
            { "ring depth 2^31", bion_patch::with_value( base, at.ring_depth(), uint32_t{ 0x80000000u } ) },
            { "ring cursor == depth", bion_patch::with_value( base, at.ring_cursor(), uint32_t{ 32u } ) },
            { "fused_k 0", bion_patch::with_value( base, at.fused_k(), uint32_t{ 0u } ) },
            { "v_m NaN", bion_patch::with_value( base, at.v_m(), nan ) },
            { "gate 2.0", bion_patch::with_value( base, at.gates(), 2.0 ) },
            { "ion negative", bion_patch::with_value( base, at.ion_pools(), -0.1 ) },
            { "ion NaN", bion_patch::with_value( base, at.ion_pools(), nan ) },
            { "ion above pool", bion_patch::with_value( base, at.ion_pools(), 4.0 ) },
            { "weight NaN", bion_patch::with_value( base, at.w_curr(), nan ) },
            { "weight 1e9", bion_patch::with_value( base, at.w_curr(), 1.0e9 ) },
            { "e_ij NaN", bion_patch::with_value( base, at.e_ij(), nan ) },
            { "post_trace NaN", bion_patch::with_value( base, at.post_trace(), nan ) },
            { "dopamine NaN", bion_patch::with_value( base, at.mods(), nan ) },
            { "firing rate 2.0", bion_patch::with_value( base, at.firing_rate(), 2.0 ) },
        };
        for ( const auto& c : cases )
        {
            const bool rejected = live.import_bion_v15( c.bytes.data(), c.bytes.size() ).code() == Errc::Invalid;
            const bool intact = live.initialized() && live.compute_state_digest().fnv1a_64 == ref;
            CHECK_STR_EQ( t, std::string( rejected && intact ? "" : c.name ), "" );
        }

        // Another schema is Unsupported, not corrupt.
        std::vector<uint8_t> foreign = base;
        bion::HeaderV15 foreign_hdr = bion_patch::header_of( base );
        foreign_hdr.struct_schema_hash ^= 1uLL;
        bion_patch::refinalize( foreign, foreign_hdr );
        CHECK_EQ( t, live.import_bion_v15( foreign.data(), foreign.size() ).code(), Errc::Unsupported );
        CHECK_EQ( t, live.compute_state_digest().fnv1a_64, ref );

        // The survivor goes on exactly as an engine that never saw a bad file, and still takes the good one.
        uint32_t spikes = 0u;
        for ( int block = 0; block < 20; ++block )
        {
            CHECK( t, run_block( live, block % 16, 0.5f, true, spikes ).ok() );
            CHECK( t, run_block( twin, block % 16, 0.5f, true, spikes ).ok() );
        }
        CHECK_EQ( t, live.compute_state_digest().fnv1a_64, twin.compute_state_digest().fnv1a_64 );
        CHECK( t, live.import_bion_v15( base.data(), base.size() ).ok() );
        CHECK_EQ( t, live.compute_state_digest().fnv1a_64, ref );
    }

    void check_damaged_state_is_not_exported( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.init( { 1u, 1u, 0u, 10u, nullptr } ).ok() );
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double huge = 1.0e40;
        CHECK_EQ( t, cpu.push_consolidated_topology_sync( &nan, 1u ).code(), Errc::Invalid );
        CHECK_EQ( t, cpu.push_consolidated_topology_sync( &huge, 1u ).code(), Errc::Invalid );
        cpu.debug_perturb_ion( 0u, 0u, nan );
        std::vector<uint8_t> bytes( 10u, 1u );
        CHECK_EQ( t, cpu.export_bion_v15( 1uLL, 0uLL, bytes ).code(), Errc::Invalid );
        CHECK( t, bytes == std::vector<uint8_t>( 10u, 1u ) );  // every gate runs before out_bytes is touched
    }

    void check_transactional_init_and_step_guards( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
        uint32_t spikes = 0u;
        CHECK( t, run_block( cpu, 0, 0.5f, true, spikes ).ok() );
        const uint64_t ref = cpu.compute_state_digest().fnv1a_64;

        // Failed init() must leave prior initialized state untouched.
        CHECK_EQ( t, cpu.init( { 0u, 0u, 0u, 0u, nullptr } ).code(), Errc::Invalid );
        CHECK( t, cpu.initialized() );
        CHECK_EQ( t, cpu.compute_state_digest().fnv1a_64, ref );

        // Invalid step_fused() preconditions must leave out metrics untouched.
        biocore::FastStepMetrics m{};
        m.spike_count = 77u;
        const biocore::FastStepConfig bad_cfg{ 0.0, 0u, 0.0f, 1u, 0u, { 0u, 0u } };
        CHECK_EQ( t, cpu.step_fused( bad_cfg, biocore::SensorySpikeBatch{}, -1, -1, m ).code(), Errc::Invalid );
        CHECK_EQ( t, m.spike_count, 77u );

        // Non-finite ion fault fails closed, clears initialized_, and leaves out metrics untouched.
        cpu.debug_perturb_ion( 0u, 0u, std::numeric_limits<double>::quiet_NaN() );
        const biocore::FastStepConfig ok_cfg{ 0.05, 1u, 0.0f, 1u, 0u, { 0u, 0u } };
        CHECK_EQ( t, cpu.step_fused( ok_cfg, biocore::SensorySpikeBatch{}, -1, -1, m ).code(), Errc::Failed );
        CHECK( t, !cpu.initialized() );
        CHECK_EQ( t, m.spike_count, 77u );
        CHECK_EQ( t, cpu.step_fused( ok_cfg, biocore::SensorySpikeBatch{}, -1, -1, m ).code(), Errc::Invalid );
    }

    void check_import_keeps_voice_config( TestRun& t )
    {
        biocore::CuratorVoiceConfig custom{};
        custom.max_initiations_per_hour = 1u;
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.init( { 1u, 1u, 0u, 10u, nullptr } ).ok() );
        const std::vector<uint8_t> file = snapshot_of( cpu );
        cpu.curator() = biocore::CuratorVoice( custom );
        CHECK( t, cpu.import_bion_v15( file.data(), file.size() ).ok() );
        CHECK_EQ( t, cpu.curator().config().max_initiations_per_hour, 1u );
    }

    void check_init_preserves_curator_state( TestRun& t )
    {
        biocore::CuratorVoiceConfig custom{};
        custom.max_initiations_per_hour = 2u;
        custom.max_curiosity_initiations_per_day = 1u;

        biocore::CpuNeonFp64Backend cpu{};
        cpu.curator() = biocore::CuratorVoice( custom );

        biocore::CuratorInputs in{};
        in.now_ns = 100uLL * biocore::kNsPerMin;
        in.person_present = true;
        in.wants_proactive_speak = true;
        in.is_curiosity_candidate = true;
        in.person_absence_before_return_ns = 15uLL * biocore::kNsPerMin;
        in.vad_silence_ns = 5uLL * biocore::kNsPerSec;

        CHECK_EQ( t, cpu.curator().evaluate( in, 1.0 ).proactive_allowed, 1u );
        cpu.curator().on_proactive_ignored();  // backoff_stage 1 -> 15 min cooldown
        const biocore::CuratorVoiceState expected = cpu.curator().state();
        CHECK_EQ( t, expected.backoff_stage, 1u );
        CHECK_EQ( t, expected.cooldown_remaining_ns, 15uLL * biocore::kNsPerMin );
        CHECK_EQ( t, expected.hourly_count, 1u );
        CHECK_EQ( t, expected.daily_curiosity_count, 1u );

        // First init() and a subsequent non-production re-init() must preserve config and backoff state.
        CHECK( t, cpu.init( { 16u, 48u, 64u, 10u, nullptr } ).ok() );
        CHECK_EQ( t, cpu.curator().config().max_initiations_per_hour, 2u );
        CHECK_EQ( t, cpu.curator().state().backoff_stage, expected.backoff_stage );
        CHECK_EQ( t, cpu.curator().state().cooldown_remaining_ns, expected.cooldown_remaining_ns );
        CHECK_EQ( t, cpu.curator().state().hourly_count, expected.hourly_count );
        CHECK_EQ( t, cpu.curator().state().daily_curiosity_count, expected.daily_curiosity_count );
        CHECK_NEAR( t, cpu.curator().state().voice_energy, expected.voice_energy, 1e-12 );

        CHECK( t, cpu.init( { 8u, 24u, 32u, 10u, nullptr } ).ok() );
        in.now_ns += biocore::kNsPerSec;
        CHECK_EQ( t, cpu.curator().evaluate( in, 1.0 ).proactive_allowed, 0u );
        CHECK_EQ( t, cpu.curator().state().cooldown_remaining_ns, ( 15uLL * biocore::kNsPerMin ) - biocore::kNsPerSec );

        // Failed init() leaves CuratorVoice untouched; explicit reset() discards it back to defaults.
        const uint64_t cd_before_err = cpu.curator().state().cooldown_remaining_ns;
        CHECK_EQ( t, cpu.init( { 0u, 0u, 0u, 10u, nullptr } ).code(), Errc::Invalid );
        CHECK_EQ( t, cpu.curator().state().cooldown_remaining_ns, cd_before_err );

        cpu.reset();
        CHECK_EQ( t, cpu.curator().config().max_initiations_per_hour, 3u );
        CHECK_EQ( t, cpu.curator().state().backoff_stage, 0u );
        CHECK_EQ( t, cpu.curator().state().cooldown_remaining_ns, 0uLL );
        CHECK_EQ( t, cpu.curator().state().hourly_count, 0u );
        CHECK_EQ( t, cpu.curator().state().daily_curiosity_count, 0u );
    }

    void check_live_connectome_guard( TestRun& t )
    {
        constexpr biocore::BioBackendInitConfig cfg_384{ 384u, 1152u, 2000u, 10u, nullptr, 0u, 0u, 0u };
        constexpr biocore::BioBackendInitConfig cfg_16{ 16u, 48u, 64u, 10u, nullptr, 0u, 0u, 0u };
        std::ostringstream sink;
        const Log log( sink, sink, Log::Level::Info );
        biocore::BioBackend backend( log, biocore::BioBackendKind::CpuNeonFp64 );
        CHECK( t, backend.init( cfg_384 ).ok() );
        biocore::CpuNeonFp64Backend* const live = backend.cpu_backend();
        CHECK( t, live != nullptr );
        if ( live == nullptr )
        {
            return;
        }
        uint32_t spikes = 0u;
        for ( int block = 0; block < 20; ++block )
        {
            CHECK( t, run_block( *live, 5, 0.5f, true, spikes ).ok() );
        }
        const uint64_t ref = live->compute_state_digest().fnv1a_64;

        // A valid 16N snapshot must not shrink the live 384N engine.
        biocore::CpuNeonFp64Backend small{};
        CHECK( t, small.init( cfg_16 ).ok() );
        const std::vector<uint8_t> small_file = snapshot_of( small );
        CHECK_EQ( t, live->import_bion_v15( small_file.data(), small_file.size() ).code(), Errc::Invalid );
        CHECK_EQ( t, live->active_neurons(), 384u );

        // init() wipes the state whatever the new size, so it needs an explicit reset(); a backend switch too.
        CHECK_EQ( t, backend.init( cfg_16 ).code(), Errc::Busy );
        CHECK_EQ( t, backend.init( cfg_384 ).code(), Errc::Busy );
        CHECK_EQ( t, backend.select_backend( biocore::BioBackendKind::MaliOpenCl3 ).code(), Errc::Busy );
        CHECK( t, backend.select_backend( biocore::BioBackendKind::CpuNeonFp64 ).ok() );  // already active: no-op
        CHECK_EQ( t, live->compute_state_digest().fnv1a_64, ref );

        // A checkpoint of the same size is a legitimate rollback.
        const std::vector<uint8_t> own_file = snapshot_of( *live );
        CHECK( t, live->import_bion_v15( own_file.data(), own_file.size() ).ok() );
        CHECK_EQ( t, live->compute_state_digest().fnv1a_64, ref );

        live->reset();
        CHECK( t, !live->initialized() );
        CHECK( t, backend.init( cfg_16 ).ok() );
        CHECK_EQ( t, live->compute_state_digest().fnv1a_64, small.compute_state_digest().fnv1a_64 );  // nothing left over
    }

    // The flavour is a part of the symbol names, so the two libraries cannot silently share a BioBackend (flavour.hpp).
    void check_flavour_in_symbols( TestRun& t )
    {
        CHECK( t, std::string( typeid( biocore::BioBackend ).name() ).find( "flavour_cpu" ) != std::string::npos );
        CHECK( t, std::string( typeid( biocore::BionAbWriter ).name() ).find( "flavour_cpu" ) != std::string::npos );
    }

    void check_mali_request_is_logged( TestRun& t )
    {
        std::ostringstream sink;
        const Log log( sink, sink, Log::Level::Info );
        const biocore::BioBackend backend( log, biocore::BioBackendKind::MaliOpenCl3 );
        CHECK_EQ( t, static_cast<uint8_t>( backend.active_kind() ), static_cast<uint8_t>( biocore::BioBackendKind::CpuNeonFp64 ) );
        CHECK( t, sink.str().find( "MaliOpenCl3 requested in CPU-only target" ) != std::string::npos );
    }

    // ---- PR-VERIFY-1: inline invariant telemetry ----

    Status step_ticks( biocore::CpuNeonFp64Backend& cpu, const uint32_t ticks, biocore::FastStepMetrics& m )
    {
        const biocore::FastStepConfig cfg{ 0.05, ticks, 0.0f, 1u, 0u, { 0u, 0u } };
        return cpu.step_fused( cfg, biocore::SensorySpikeBatch{}, -1, -1, m );
    }

    void check_invariant_helpers( TestRun& t )
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        CHECK_EQ( t, biocore::vm_invariant_flags( 250.0 ), 0u );
        CHECK_EQ( t, biocore::vm_invariant_flags( -250.0 ), 0u );
        CHECK_EQ( t, biocore::vm_invariant_flags( 250.000001 ), biocore::kInvVmBound );
        CHECK_EQ( t, biocore::vm_invariant_flags( nan ), biocore::kInvNonFinite );
        CHECK_EQ( t, biocore::vm_invariant_flags( -inf ), biocore::kInvNonFinite );
        CHECK_EQ( t, biocore::gate_invariant_flags( -0.01 ), biocore::kInvGateRange );
        CHECK_EQ( t, biocore::gate_invariant_flags( 1.05 ), biocore::kInvGateRange );
        CHECK_EQ( t, biocore::gate_invariant_flags( nan ), biocore::kInvNonFinite );
        CHECK_EQ( t, biocore::gate_invariant_flags( 1.0 ), 0u );
        CHECK_EQ( t, biocore::ion_invariant_flags( biocore::kIonCa, -1.0e-300 ), biocore::kInvIonNegCa );
        CHECK_EQ( t, biocore::ion_invariant_flags( biocore::kIonCl, -0.0 ), 0u );
        CHECK_EQ( t, biocore::ion_invariant_flags( biocore::kIonK, nan ), biocore::kInvNonFinite );
        const double grn[3] = { 0.5, -0.1, 1.2 };
        CHECK_EQ( t, biocore::grn_invariant_flags( grn, 1u ), 0u );
        CHECK_EQ( t, biocore::grn_invariant_flags( grn, 3u ), biocore::kInvGrnNeg );
        const double grn_nan[2] = { -0.1, nan };
        CHECK_EQ( t, biocore::grn_invariant_flags( grn_nan, 2u ), biocore::kInvGrnNeg | biocore::kInvNonFinite );
        CHECK( t, biocore::invariant_telemetry_clean( biocore::BioInvariantTelemetry{} ) );
    }

    void check_healthy_window_is_clean( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, make_active_16n( cpu ).ok() );
        const biocore::BioInvariantTelemetry tel = cpu.last_invariant_telemetry();
        CHECK_EQ( t, tel.flags, 0u );
        CHECK_EQ( t, tel.fault_count, 0u );
        CHECK( t, std::isfinite( tel.max_abs_vm ) && tel.max_abs_vm > 1.0f && tel.max_abs_vm <= biocore::kVmAbsMaxMv );
        std::vector<uint8_t> bytes {};
        CHECK( t, cpu.export_bion_v15( 1uLL, 0uLL, bytes ).ok() );
        CHECK( t, !bytes.empty() );

        biocore::CpuNeonFp64Backend fresh{};
        CHECK( t, fresh.init( { 16u, 48u, 64u, 10u, nullptr } ).ok() );
        CHECK( t, fresh.export_bion_v15( 1uLL, 0uLL, bytes ).ok() );  // telemetry is clean before tick 0
        CHECK( t, !bytes.empty() );
    }

    void check_ion_swap_fires( TestRun& t )
    {
        // Opposite-sign move between two compartments: the pool total (and so the drift metric) stays exact,
        // only the per-pool sign invariant can see it.
        for ( uint32_t ion = 0u; ion < biocore::kIonCount; ++ion )
        {
            biocore::CpuNeonFp64Backend cpu{};
            CHECK( t, cpu.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
            const double move = biocore::kRestIntraMol[ion] + 0.5;  // pool 0 lands at -0.5 mol, pool 1 absorbs it
            cpu.debug_perturb_ion_dd( 0u, ion, -move, 0.0 );
            cpu.debug_perturb_ion_dd( 1u, ion, move, 0.0 );
            biocore::FastStepMetrics m{};
            CHECK( t, step_ticks( cpu, 1u, m ).ok() );
            const biocore::BioInvariantTelemetry tel = cpu.last_invariant_telemetry();
            CHECK_EQ( t, tel.flags, biocore::kInvIonNegFirst << ion );
            CHECK_EQ( t, tel.fault_count, 1u );
            CHECK( t, m.ion_drift_max < 1.0e-12 );  // invisible to the conservation metric
        }
    }

    void check_gate_and_grn_faults( TestRun& t )
    {
        const double gates[2] = { -0.01, 1.05 };
        for ( const double g : gates )
        {
            biocore::CpuNeonFp64Backend cpu{};
            CHECK( t, cpu.init( { 4u, 12u, 4u, 10u, nullptr } ).ok() );
            cpu.debug_set_gate( 0u, 1u, g );
            cpu.debug_set_gate( 2u, 0u, g );
            cpu.debug_set_gate( 3u, 2u, g );
            cpu.debug_set_grn( 0u, g * 2.0 );  // GRN faults raise a flag but never count as a compartment
            biocore::FastStepMetrics m{};
            CHECK( t, step_ticks( cpu, 2u, m ).ok() );
            const biocore::BioInvariantTelemetry tel = cpu.last_invariant_telemetry();
            // m = 1.05 at rest also drives |dV_m/dt| > kMaxDvDtMvPerMs via g_Na * m^3 * h.
            const uint32_t expected_flags =
                ( g > 1.0 ) ? ( biocore::kInvGateRange | biocore::kInvGrnNeg | biocore::kInvDvDtStiff )
                            : ( biocore::kInvGateRange | biocore::kInvGrnNeg );
            CHECK_EQ( t, tel.flags, expected_flags );
            CHECK_EQ( t, tel.fault_count, 3u );
        }
    }

    void check_vm_bound_and_nan( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, cpu.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
        cpu.debug_set_vm( 4u, -300.0 );
        biocore::FastStepMetrics m{};
        CHECK( t, step_ticks( cpu, 1u, m ).ok() );
        biocore::BioInvariantTelemetry tel = cpu.last_invariant_telemetry();
        CHECK_EQ( t, tel.flags, biocore::kInvVmBound );
        CHECK_EQ( t, tel.fault_count, 1u );
        // V_m is scanned after each tick: the injected compartment relaxes towards rest but is still out of bounds.
        CHECK( t, tel.max_abs_vm > biocore::kVmAbsMaxMv && tel.max_abs_vm < 300.5f );

        biocore::CpuNeonFp64Backend sick{};
        CHECK( t, sick.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
        CHECK( t, step_ticks( sick, 1u, m ).ok() );
        const uint64_t ticks_before = sick.tick_count();
        sick.debug_set_vm( 1u, std::numeric_limits<double>::quiet_NaN() );
        m.spike_count = 55u;
        CHECK_EQ( t, step_ticks( sick, 3u, m ).code(), Errc::Failed );
        tel = sick.last_invariant_telemetry();
        CHECK_EQ( t, tel.flags, biocore::kInvNonFinite );  // a NaN raises only the non-finite bit
        CHECK_EQ( t, tel.fault_count, 1u );
        CHECK_EQ( t, tel.max_abs_vm, 0.0f );  // an aborted window reports no V_m maximum
        CHECK_EQ( t, m.spike_count, 55u );
        CHECK_EQ( t, sick.tick_count(), ticks_before );
        CHECK( t, !sick.initialized() );
    }

    std::vector<uint8_t> read_file_bytes( const std::filesystem::path& path )
    {
        std::ifstream ifs( path, std::ios::binary );
        return std::vector<uint8_t>( std::istreambuf_iterator<char>( ifs ), std::istreambuf_iterator<char>() );
    }

    void check_flagged_window_is_not_exported( TestRun& t )
    {
        const std::filesystem::path root = std::filesystem::path( "build" ) / "test_bion_inv_tmp";
        std::error_code ec;
        std::filesystem::remove_all( root, ec );
        std::filesystem::create_directories( root, ec );
        biocore::BionAbWriter writer( { root.string(), "", "", biocore::kBioCoreSchemaHashV15, 1024uLL } );
        CHECK( t, writer.arm_fresh_state().ok() );

        biocore::CpuNeonFp64Backend cpu{};
        CHECK( t, make_active_16n( cpu ).ok() );
        std::vector<uint8_t> good {};
        CHECK( t, cpu.export_bion_v15( 1uLL, 0uLL, good ).ok() );
        biocore::BionSlotId slot = biocore::BionSlotId::None;
        CHECK( t, writer.write_next_slot( good.data(), good.size(), slot ).ok() );
        const std::filesystem::path slot_path = root / ( slot == biocore::BionSlotId::SlotA ? "slot_A.bion" : "slot_B.bion" );
        const std::vector<uint8_t> on_disk = read_file_bytes( slot_path );
        CHECK( t, on_disk == good );

        cpu.debug_set_gate( 5u, 0u, 1.05 );
        biocore::FastStepMetrics m{};
        CHECK( t, step_ticks( cpu, 1u, m ).ok() );
        CHECK_EQ( t, cpu.last_invariant_telemetry().flags, biocore::kInvGateRange | biocore::kInvDvDtStiff );
        std::vector<uint8_t> bytes( 7u, 0xABu );
        CHECK_EQ( t, cpu.export_bion_v15( 2uLL, 0uLL, bytes ).code(), Errc::Invalid );
        CHECK( t, bytes == std::vector<uint8_t>( 7u, 0xABu ) );
        CHECK( t, read_file_bytes( slot_path ) == on_disk );

        // Even before any step_fused(), validate_state() must reject |V_m| > kVmAbsMaxMv without mutating bytes.
        biocore::CpuNeonFp64Backend pre_step{};
        CHECK( t, pre_step.init( { 2u, 6u, 2u, 10u, nullptr } ).ok() );
        pre_step.debug_set_vm( 0u, 300.0 );
        std::vector<uint8_t> pre_bytes( 5u, 0xCDu );
        CHECK_EQ( t, pre_step.export_bion_v15( 1uLL, 0uLL, pre_bytes ).code(), Errc::Invalid );
        CHECK( t, pre_bytes == std::vector<uint8_t>( 5u, 0xCDu ) );

        // The next window starts from in-range state again: telemetry clears and checkpointing resumes.
        CHECK( t, step_ticks( cpu, 1u, m ).ok() );
        CHECK( t, biocore::invariant_telemetry_clean( cpu.last_invariant_telemetry() ) );
        CHECK( t, cpu.export_bion_v15( 2uLL, 0uLL, bytes ).ok() );
        std::filesystem::remove_all( root, ec );
    }

    void check_bg_state_bion_roundtrip_and_rollback( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu {};
        CHECK( t, make_active_16n( cpu ).ok() );
        biocore::bg_update_channel( cpu.bg_state(), 2u, 0.6 );
        biocore::bg_update_channel( cpu.bg_state(), 0u, -0.25 );
        const biocore::BgState expected = cpu.bg_state();
        const uint64_t ref_digest = cpu.compute_state_digest().fnv1a_64;

        std::vector<uint8_t> bytes {};
        CHECK( t, cpu.export_bion_v15( 7uLL, 1700000000000000007uLL, bytes ).ok() );
        biocore::CpuNeonFp64Backend restored {};
        CHECK( t, restored.import_bion_v15( bytes.data(), bytes.size() ).ok() );
        CHECK_EQ( t, restored.compute_state_digest().fnv1a_64, ref_digest );
        CHECK_EQ( t, std::memcmp( &restored.bg_state(), &expected, sizeof( biocore::BgState ) ), 0 );

        biocore::CpuRollbackState rb {};
        CHECK( t, cpu.init_rollback_state( rb ).ok() );
        cpu.capture_rollback_state( rb );
        biocore::bg_update_channel( cpu.bg_state(), 4u, 0.9 );
        CHECK( t, std::memcmp( &cpu.bg_state(), &expected, sizeof( biocore::BgState ) ) != 0 );
        CHECK( t, cpu.restore_rollback_state( rb ).ok() );
        CHECK_EQ( t, std::memcmp( &cpu.bg_state(), &expected, sizeof( biocore::BgState ) ), 0 );

        // Non-finite bg_state must fail closed on export with zero mutation of out_bytes.
        cpu.bg_state().go[1] = std::numeric_limits<double>::quiet_NaN();
        std::vector<uint8_t> guard( 4u, 0x5Au );
        CHECK_EQ( t, cpu.export_bion_v15( 8uLL, 0uLL, guard ).code(), Errc::Invalid );
        CHECK( t, guard == std::vector<uint8_t>( 4u, 0x5Au ) );
    }

    void check_import_syncs_homeo_scale_from_grn( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu {};
        CHECK( t, make_active_16n( cpu ).ok() );
        const std::vector<uint8_t> base = snapshot_of( cpu );
        const bion_patch::Layout at( base );
        const std::vector<double> expected_homeo = cpu.homeo_scale_view();
        const std::vector<uint8_t> stale = bion_patch::with_value( base, at.homeo_scale(), 0.5 );
        biocore::CpuNeonFp64Backend restored {};
        CHECK( t, restored.import_bion_v15( stale.data(), stale.size() ).ok() );
        CHECK( t, restored.homeo_scale_view() == expected_homeo );
    }

    void check_export_from_parity_roundtrip( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu {};
        CHECK( t, make_active_16n( cpu ).ok() );
        biocore::bg_update_channel( cpu.bg_state(), 3u, 0.5 );
        biocore::BiocoreParityState parity {};
        CHECK( t, cpu.export_parity_state( parity ).ok() );
        std::vector<double> v_m( cpu.active_compartments(), 0.0 );
        CHECK( t, cpu.pull_dirty_for_sleep( v_m.data(), v_m.size() ).ok() );
        const std::array<double, biocore::kIonCount> refs {
            cpu.get_m_total_ref_mol( 0u ), cpu.get_m_total_ref_mol( 1u ),
            cpu.get_m_total_ref_mol( 2u ), cpu.get_m_total_ref_mol( 3u ),
        };
        const biocore::BioBackendInitConfig cfg { cpu.active_neurons(), cpu.active_compartments(),
                                                  cpu.active_synapses(), 10u, nullptr };
        const biocore::CanonicalParitySnapshot snap {
            &parity, &v_m, &cpu.grn_matrix_view(), refs, cpu.bg_state(), cpu.tick_count(), 0.05, 10u,
        };
        std::vector<uint8_t> bytes {};
        CHECK( t, biocore::export_bion_v15_from_parity( cfg, snap, 11uLL, 99uLL, bytes ).ok() );
        biocore::CpuNeonFp64Backend imported {};
        CHECK( t, imported.import_bion_v15( bytes.data(), bytes.size() ).ok() );
        CHECK_EQ( t, imported.tick_count(), cpu.tick_count() );
        CHECK_EQ( t, std::memcmp( &imported.bg_state(), &cpu.bg_state(), sizeof( biocore::BgState ) ), 0 );

        // Horizon contract trailing bytes must not disturb BgState roundtrip.
        const bion::BionHorizonContract hc { 0uLL, 1000uLL, 10uLL, 5.0e-5, 1.0e-12, bion::kSnapshotNormal, 1u, 0uLL };
        std::vector<uint8_t> h_bytes {};
        CHECK( t, cpu.export_bion_v15_with_horizon( 12uLL, 100uLL, hc, h_bytes ).ok() );
        biocore::CpuNeonFp64Backend h_imported {};
        CHECK( t, h_imported.import_bion_v15( h_bytes.data(), h_bytes.size() ).ok() );
        CHECK_EQ( t, std::memcmp( &h_imported.bg_state(), &cpu.bg_state(), sizeof( biocore::BgState ) ), 0 );

        // Fail-closed zero mutation on null payload, mismatched dimensions, and non-finite GRN.
        std::vector<uint8_t> guard( 3u, 0xCCu );
        const biocore::CanonicalParitySnapshot null_snap {};
        CHECK_EQ( t, biocore::export_bion_v15_from_parity( cfg, null_snap, 13uLL, 0uLL, guard ).code(), Errc::Invalid );
        std::vector<double> bad_grn = cpu.grn_matrix_view();
        bad_grn[0] = std::numeric_limits<double>::quiet_NaN();
        const biocore::CanonicalParitySnapshot bad_grn_snap {
            &parity, &v_m, &bad_grn, refs, cpu.bg_state(), cpu.tick_count(), 0.05, 10u,
        };
        CHECK_EQ( t, biocore::export_bion_v15_from_parity( cfg, bad_grn_snap, 14uLL, 0uLL, guard ).code(), Errc::Invalid );
        CHECK( t, guard == std::vector<uint8_t>( 3u, 0xCCu ) );
    }
}  // namespace

void test_biocore_state( TestRun& t )
{
    check_da_stdp_signs( t );
    check_stdp_follows_imported_topology( t );
    check_exact_transfer( t );
    check_pump_stoichiometry( t );
    check_ions_restored( t );
    check_firing_rate_decay( t );
    check_digest_coverage( t );
    check_failed_import_is_atomic( t );
    check_damaged_state_is_not_exported( t );
    check_transactional_init_and_step_guards( t );
    check_import_keeps_voice_config( t );
    check_init_preserves_curator_state( t );
    check_live_connectome_guard( t );
    check_mali_request_is_logged( t );
    check_flavour_in_symbols( t );
    check_invariant_helpers( t );
    check_healthy_window_is_clean( t );
    check_ion_swap_fires( t );
    check_gate_and_grn_faults( t );
    check_vm_bound_and_nan( t );
    check_flagged_window_is_not_exported( t );
    check_bg_state_bion_roundtrip_and_rollback( t );
    check_import_syncs_homeo_scale_from_grn( t );
    check_export_from_parity_roundtrip( t );
}
