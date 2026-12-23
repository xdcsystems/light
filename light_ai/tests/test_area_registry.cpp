// SPDX-License-Identifier: MIT
#include <array>
#include <cstdint>

#include "biocore/area_registry.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "check.hpp"
#include "suite_runner.hpp"
#include "suites.hpp"

namespace
{
    void check_profile_a1_canonical_invariants( TestRun& t )
    {
        // Compile-time & runtime verification that AreaRegistry and HybridBridge coexist cleanly.
        CHECK_EQ( t, biocore::kAreaRegistryT0CorticalCount,
                  static_cast<uint32_t>( biocore::kHybridT0CorticalCount ) );

        biocore::AreaRegistry reg{};
        CHECK( t, !reg.is_initialized() );
        CHECK( t, reg.area_ptr( 0u ) == nullptr );
        CHECK( t, reg.init_profile_a1().ok() );
        CHECK( t, reg.is_initialized() );
        CHECK( t, reg.area_ptr( biocore::kAreaRegistryCount ) == nullptr );

        const biocore::DerivedAreaBudgets& b = reg.budgets();
        CHECK_EQ( t, b.total_neurons, biocore::kAreaRegistryTotalNeurons300k );
        CHECK_EQ( t, b.total_nvme_blocks, biocore::kAreaRegistryTotalNvmeBlocksA1 );
        CHECK_EQ( t, b.p1_neurons, 101344u );
        CHECK_EQ( t, b.p2_neurons, 96256u );
        CHECK_EQ( t, b.p3_neurons, 102400u );
        CHECK_EQ( t, b.p1_neurons + b.p2_neurons + b.p3_neurons, 300000u );
        CHECK_EQ( t, b.rich_club_neurons, 116736u );

        // AC-AREA-01-N1/N2: programmatic W_hot <= 748.5 KiB (< 768 KiB) across all 16 columns.
        CHECK_EQ( t, b.max_col_hot_sdr2_bytes, biocore::kAreaRegistryMaxHotDualSdrBytes );
        CHECK( t, b.max_col_hot_sdr2_bytes <= static_cast<uint64_t>( biocore::kL2HotBudgetBytes ) );
        CHECK( t, b.max_col_hot_sdr1_bytes < b.max_col_hot_sdr2_bytes );

        // VLPFC_E (Col 14) includes +768 B logical 64N intent-readout pool.
        const biocore::AreaSpec* vlpfc = reg.area_ptr(
            static_cast<uint32_t>( biocore::CorticalAreaId::VlpfcE ) );
        CHECK( t, vlpfc != nullptr );
        if ( vlpfc != nullptr )
        {
            CHECK_EQ( t, vlpfc->extra_hot_bytes, biocore::kVlpfcIntentReadoutHotBytes );
        }
        CHECK_EQ( t, b.col_hot_sdr2_bytes[ 14u ],
                  b.col_hot_sdr2_bytes[ 11u ] + biocore::kVlpfcIntentReadoutHotBytes );

        // Cold budget fits CoolPi 4 GB conservative cap (<= 890 MiB).
        CHECK_EQ( t, b.cold_budget.total_neurons, 300000uLL );
        CHECK_EQ( t, b.cold_budget.total_edges, 300000000uLL );
        CHECK( t, b.cold_budget.total_with_ec_bytes <= biocore::kCoolPiConservativeCortexCapBytes );

        // Generated ModularCortexConfig passes CoolPi 4 GB validation with RuntimeMemorySnapshot.
        const biocore::ModularCortexConfig cfg = reg.to_modular_config();
        biocore::RuntimeMemorySnapshot snap{};
        snap.mem_available_bytes = 700uLL * 1024uLL * 1024uLL;
        snap.current_rss_bytes = 1800uLL * 1024uLL * 1024uLL;
        snap.cma_free_bytes = 200uLL * 1024uLL * 1024uLL;
        biocore::ModularCortexMemoryBudget verified{};
        CHECK( t, biocore::validate_modular_cortex_config( cfg, &snap, verified ).ok() );
        CHECK_EQ( t, verified.total_with_ec_bytes, b.cold_budget.total_with_ec_bytes );
    }

    void check_ac06_n2_priority_clamp_sensory_storm( TestRun& t )
    {
        biocore::AreaRegistry reg{};
        CHECK( t, reg.init_profile_a1().ok() );

        // Massive sensory storm on P3 (C0..C3, C5 = 102,400 N) while P1 (VLPFC_E, ACC_CON, DLPFC_W)
        // and P2 (STS_BIND, ATL_SEM, EC_MEM) have active cognitive/speech traffic.
        std::array<uint32_t, biocore::kAreaRegistryCount> req{};
        req[ 0u ] = 24576u;   // V1_RET (P3)
        req[ 1u ] = 20480u;   // V2_IT (P3)
        req[ 2u ] = 20480u;   // A1_AUD (P3)
        req[ 3u ] = 18432u;   // WERN_LX (P3)
        req[ 4u ] = 3000u;    // STS_BIND (P2)
        req[ 5u ] = 18432u;   // PAR_ATT (P3)
        req[ 6u ] = 3500u;    // ATL_SEM (P2)
        req[ 8u ] = 3500u;    // EC_MEM (P2)
        req[ 11u ] = 2500u;   // ACC_CON (P1)
        req[ 13u ] = 3000u;   // DLPFC_W (P1)
        req[ 14u ] = 2500u;   // VLPFC_E (P1)

        // Tight budget = 20,000 active neurons: P1 (8,000) + P2 (10,000) must get 100%, P3 clamped to <= 2,000.
        biocore::PriorityClampResult res{};
        CHECK( t, reg.clamp_active_set_by_priority( req, 20000u, res ).ok() );
        CHECK( t, res.clamped );
        CHECK_EQ( t, res.p1_dropped, 0u );
        CHECK_EQ( t, res.p2_dropped, 0u );
        CHECK( t, res.p3_dropped > 100000u );
        CHECK_EQ( t, res.granted_active[ 11u ], 2500u );  // ACC_CON unstarved
        CHECK_EQ( t, res.granted_active[ 14u ], 2500u );  // VLPFC_E unstarved
        CHECK( t, res.total_granted <= 20000u );
        CHECK_EQ( t, res.total_granted + res.total_dropped, res.total_requested );

        // Extreme non-divisible budget = 4,001 (< P1 request of 8,000): P1 gets proportional share,
        // and floor-division rounding slack MUST NOT leak to P2 or P3.
        biocore::PriorityClampResult extreme{};
        CHECK( t, reg.clamp_active_set_by_priority( req, 4001u, extreme ).ok() );
        CHECK( t, extreme.clamped );
        CHECK( t, extreme.total_granted <= 4001u );
        CHECK( t, extreme.granted_active[ 11u ] > 0u );
        CHECK( t, extreme.granted_active[ 14u ] > 0u );
        CHECK_EQ( t, extreme.granted_active[ 4u ], 0u );
        CHECK_EQ( t, extreme.granted_active[ 6u ], 0u );
        CHECK_EQ( t, extreme.granted_active[ 0u ], 0u );

        // Unclamped budget grants 100% across all columns.
        biocore::PriorityClampResult full{};
        CHECK( t, reg.clamp_active_set_by_priority( req, 150000u, full ).ok() );
        CHECK( t, !full.clamped );
        CHECK_EQ( t, full.total_dropped, 0u );
        CHECK_EQ( t, full.total_granted, full.total_requested );

        // Fail-closed on out-of-range request without mutating out_result.
        std::array<uint32_t, biocore::kAreaRegistryCount> bad_req = req;
        bad_req[ 15u ] = 15329u;  // FPC_MET capacity is 15328
        biocore::PriorityClampResult sentinel{};
        sentinel.total_granted = 777u;
        CHECK( t, reg.clamp_active_set_by_priority( bad_req, 20000u, sentinel ).code() ==
                      Errc::Invalid );
        CHECK_EQ( t, sentinel.total_granted, 777u );
    }

    void check_fail_closed_custom_registry( TestRun& t )
    {
        biocore::AreaRegistry reg{};
        CHECK( t, reg.init_profile_a1().ok() );

        // 1. Intrusion into BG [208, 256) slice MUST fail closed without mutating reg.
        auto bg_intrusion = biocore::make_profile_a1_specs();
        bg_intrusion[ 15u ].t0_slice_end = 209u;
        CHECK( t, reg.init_custom( bg_intrusion, 1000u, 30000u, 400u ).code() == Errc::Invalid );
        CHECK( t, reg.is_initialized() );
        const biocore::AreaSpec* fpc = reg.area_ptr( 15u );
        CHECK( t, fpc != nullptr );
        if ( fpc != nullptr )
        {
            CHECK_EQ( t, fpc->t0_slice_end, 208u );
        }

        // 2. Non-multiple-of-16 neuron count MUST fail closed.
        auto bad_align = biocore::make_profile_a1_specs();
        bad_align[ 0u ].n_neurons = 24577u;
        bad_align[ 0u ].n_exc = 19662u;
        CHECK( t, reg.init_custom( bad_align, 1000u, 30000u, 400u ).code() == Errc::Invalid );

        // 3. uint32_t wrap-around in n_exc + n_inh (mod 2^32 == 24576) MUST fail closed.
        auto wrap_ei = biocore::make_profile_a1_specs();
        wrap_ei[ 0u ].n_exc = 0xFFFFF000u;
        wrap_ei[ 0u ].n_inh = 0x7000u;
        CHECK( t, reg.init_custom( wrap_ei, 1000u, 30000u, 400u ).code() == Errc::Invalid );

        // 4. Exceeding 890 MiB CoolPi cap (F=2000) MUST fail closed with Errc::NoMemory.
        CHECK( t, reg.init_custom( biocore::make_profile_a1_specs(), 2000u, 30000u, 400u ).code() ==
                      Errc::NoMemory );
        CHECK_EQ( t, reg.budgets().total_neurons, 300000u );

        // 5. Exceeding 768 KiB W_hot via huge extra_hot_bytes MUST fail closed with Errc::NoMemory.
        auto bad_hot = biocore::make_profile_a1_specs();
        bad_hot[ 0u ].extra_hot_bytes = 64uLL * 1024uLL;
        CHECK( t, reg.init_custom( bad_hot, 1000u, 30000u, 400u ).code() == Errc::NoMemory );
    }

}  // namespace

void test_area_registry( TestRun& t )
{
    check_profile_a1_canonical_invariants( t );
    check_ac06_n2_priority_clamp_sensory_storm( t );
    check_fail_closed_custom_registry( t );
}
