// SPDX-License-Identifier: MIT
// tests/test_synapse_variant_c.cpp
// PR-SYN-01 unit tests: Variant C synaptic dynamics (tau_syn=5.0 ms, g_axial=1.0, 6.0 nA),
// BioBackend forwarding, comp_i_syn parity export, CanonicalParitySnapshot/.bion v15 round-trip,
// exponential decay accuracy, long-horizon stability, and OpenCL kernel ABI contract.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <vector>

#include "biocore/bio_backend.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/ocl_kernel_abi.hpp"
#include "core/log.hpp"
#include "suites.hpp"
#include "check.hpp"

namespace
{
    double max_abs_value( const std::vector<double>& v ) noexcept
    {
        double m = 0.0;
        for ( const double x : v )
        {
            const double a = std::abs( x );
            if ( a > m )
            {
                m = a;
            }
        }
        return m;
    }

    void check_constants_and_abi( TestRun& t )
    {
        CHECK( t, biocore::kDefaultTauSynMs == 0.0 );
        CHECK( t, biocore::kDefaultAxialConductance == 0.25 );
        CHECK( t, biocore::kVariantCTauSynMs == 5.0 );
        CHECK( t, biocore::kVariantCAxialConductance == 1.0 );
        CHECK( t, biocore::kSynapticCurrentScaleNa == 6.0 );
        CHECK_EQ( t, biocore::kOclTickNeuronKernelArgs, 40u );
    }

    void check_profile_and_bio_backend_forwarding( TestRun& t )
    {
        biocore::CpuNeonFp64Backend uninit {};
        CHECK_EQ( t, uninit.apply_variant_c_synapse_profile().code(), Errc::Invalid );
        CHECK( t, uninit.synaptic_decay_tau_ms() == biocore::kDefaultTauSynMs );
        CHECK( t, uninit.axial_conductance() == biocore::kDefaultAxialConductance );

        std::ostringstream oss {};
        const Log log( oss, oss );
        biocore::BioBackend be( log, biocore::BioBackendKind::CpuNeonFp64 );
        const biocore::BioBackendInitConfig cfg { 16u, 80u, 128u, 10u, nullptr };
        CHECK( t, be.init( cfg ).ok() );
        CHECK( t, be.synaptic_decay_tau_ms() == biocore::kDefaultTauSynMs );
        CHECK( t, be.axial_conductance() == biocore::kDefaultAxialConductance );

        CHECK( t, be.apply_variant_c_synapse_profile().ok() );
        CHECK( t, be.synaptic_decay_tau_ms() == biocore::kVariantCTauSynMs );
        CHECK( t, be.axial_conductance() == biocore::kVariantCAxialConductance );

        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !be.set_synaptic_decay_tau_ms( -0.1 ).ok() );
        CHECK( t, !be.set_synaptic_decay_tau_ms( nan_v ).ok() );
        CHECK( t, !be.set_axial_conductance( 0.0 ).ok() );
        CHECK( t, !be.set_axial_conductance( -1.0 ).ok() );
        CHECK( t, be.synaptic_decay_tau_ms() == biocore::kVariantCTauSynMs );
        CHECK( t, be.axial_conductance() == biocore::kVariantCAxialConductance );
    }

    void check_exponential_decay_and_stability( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu {};
        const biocore::BioBackendInitConfig cfg { 64u, 320u, 1024u, 10u, nullptr };
        CHECK( t, cpu.init( cfg ).ok() );
        CHECK( t, cpu.apply_variant_c_synapse_profile().ok() );

        std::array<uint16_t, 16u> idx {};
        std::array<float, 16u> cur {};
        for ( std::size_t i = 0u; i < idx.size(); ++i )
        {
            idx[i] = static_cast<uint16_t>( i );
            cur[i] = 18.0f;
        }
        const biocore::SensorySpikeBatch drive { idx.data(), idx.size(), cur.data(), cur.size() };
        const biocore::SensorySpikeBatch quiet {};
        const biocore::FastStepConfig fcfg { 0.05, 10u, 0.0f, 1u, 0u };
        const biocore::FastStepConfig qcfg { 0.05, 10u, 0.0f, 0u, 0u };

        uint64_t driven_spikes = 0uLL;
        double max_drift = 0.0;
        for ( int step = 0; step < 80; ++step )
        {
            biocore::FastStepMetrics m {};
            CHECK( t, cpu.step_fused( fcfg, drive, -1, -1, m ).ok() );
            CHECK_EQ( t, m.nan_inf_detected, 0u );
            driven_spikes += m.spike_count;
            max_drift = std::max( max_drift, m.ion_drift_max );
        }
        CHECK( t, driven_spikes > 0uLL );
        CHECK( t, max_drift <= 1.0e-9 );

        biocore::BiocoreParityState driven_state {};
        CHECK( t, cpu.export_parity_state( driven_state ).ok() );
        CHECK_EQ( t, driven_state.comp_i_syn.size(), static_cast<std::size_t>( cfg.active_compartments ) );
        const double peak_isyn = max_abs_value( driven_state.comp_i_syn );
        CHECK( t, peak_isyn > 0.0 );

        // 420 quiescent steps (210 ms bio-time = 42 * tau_syn): verify stability and decay without runaway.
        for ( int step = 0; step < 420; ++step )
        {
            biocore::FastStepMetrics m {};
            CHECK( t, cpu.step_fused( qcfg, quiet, -1, -1, m ).ok() );
            CHECK_EQ( t, m.nan_inf_detected, 0u );
            max_drift = std::max( max_drift, m.ion_drift_max );
        }
        biocore::BiocoreParityState end_state {};
        CHECK( t, cpu.export_parity_state( end_state ).ok() );
        const double end_isyn = max_abs_value( end_state.comp_i_syn );
        CHECK( t, max_drift <= 1.0e-9 );
        CHECK( t, biocore::invariant_telemetry_clean( cpu.last_invariant_telemetry() ) );
        CHECK( t, end_isyn < ( peak_isyn * 1.0e-3 ) );
    }

    void check_parity_snapshot_and_bion_roundtrip( TestRun& t )
    {
        biocore::CpuNeonFp64Backend cpu {};
        const biocore::BioBackendInitConfig cfg { 16u, 80u, 128u, 10u, nullptr };
        CHECK( t, cpu.init( cfg ).ok() );
        CHECK( t, cpu.apply_variant_c_synapse_profile().ok() );

        const std::array<uint16_t, 4u> idx { 0u, 1u, 2u, 3u };
        const std::array<float, 4u> cur { 16.0f, 16.0f, 16.0f, 16.0f };
        const biocore::SensorySpikeBatch drive { idx.data(), idx.size(), cur.data(), cur.size() };
        const biocore::FastStepConfig fcfg { 0.05, 10u, 0.0f, 1u, 0u };
        for ( int step = 0; step < 25; ++step )
        {
            biocore::FastStepMetrics m {};
            CHECK( t, cpu.step_fused( fcfg, drive, -1, -1, m ).ok() );
        }

        biocore::BiocoreParityState parity {};
        CHECK( t, cpu.export_parity_state( parity ).ok() );
        std::vector<double> v_m( cpu.active_compartments(), 0.0 );
        CHECK( t, cpu.pull_dirty_for_sleep( v_m.data(), v_m.size() ).ok() );
        const std::array<double, biocore::kIonCount> refs {
            cpu.get_m_total_ref_mol( 0u ), cpu.get_m_total_ref_mol( 1u ),
            cpu.get_m_total_ref_mol( 2u ), cpu.get_m_total_ref_mol( 3u ),
        };
        const biocore::CanonicalParitySnapshot snap {
            &parity,           &v_m,            &cpu.grn_matrix_view(), refs,
            cpu.bg_state(),    cpu.tick_count(), 0.05,                  10u,
            cpu.synaptic_decay_tau_ms(),        cpu.axial_conductance(),
        };
        std::vector<uint8_t> bytes {};
        CHECK( t, biocore::export_bion_v15_from_parity( cfg, snap, 21uLL, 1000uLL, bytes ).ok() );

        biocore::CpuNeonFp64Backend imported {};
        CHECK( t, imported.import_bion_v15( bytes.data(), bytes.size() ).ok() );
        CHECK( t, imported.axial_conductance() == biocore::kVariantCAxialConductance );

        // Fail-closed on invalid tau_syn_ms or mismatched comp_i_syn length in CanonicalParitySnapshot.
        biocore::CanonicalParitySnapshot bad_tau = snap;
        bad_tau.tau_syn_ms = -1.0;
        std::vector<uint8_t> guard( 2u, 0xAAu );
        CHECK_EQ( t, biocore::export_bion_v15_from_parity( cfg, bad_tau, 22uLL, 0uLL, guard ).code(), Errc::Invalid );
        CHECK( t, guard == std::vector<uint8_t>( 2u, 0xAAu ) );

        biocore::BiocoreParityState bad_parity = parity;
        bad_parity.comp_i_syn.push_back( 0.0 );
        biocore::CanonicalParitySnapshot bad_isyn = snap;
        bad_isyn.parity = &bad_parity;
        CHECK_EQ( t, biocore::export_bion_v15_from_parity( cfg, bad_isyn, 23uLL, 0uLL, guard ).code(), Errc::Invalid );
        CHECK( t, guard == std::vector<uint8_t>( 2u, 0xAAu ) );
    }
}  // namespace

void test_synapse_variant_c( TestRun& t )
{
    check_constants_and_abi( t );
    check_profile_and_bio_backend_forwarding( t );
    check_exponential_decay_and_stability( t );
    check_parity_snapshot_and_bion_roundtrip( t );
}
