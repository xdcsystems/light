// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/hines_cn_sg.hpp
// Deterministic IEEE-754 FP64 Hines Crank-Nicolson cable solver, Scharfetter-Gummel Bernoulli flux,
// Rush-Larsen exponential gating, and exact molar ion conservation (Master Plan v3.0 s4.2).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace biocore
{
    inline constexpr uint32_t kIonCount = 4u;  // 0=Na+, 1=K+, 2=Ca2+, 3=Cl-
    inline constexpr uint32_t kIonNa = 0u;
    inline constexpr uint32_t kIonK = 1u;
    inline constexpr uint32_t kIonCa = 2u;
    inline constexpr uint32_t kIonCl = 3u;

    inline constexpr double kIonConservationMaxRelErr = 1.0e-9;

    // Every transfer is a whole number of these quanta (2^-51). With both pools below kIonMaxPoolMol, adding one to a pool
    // is exact in FP64: what leaves one side is bit for bit what enters the other. A pool that starts off this grid is rounded
    // onto it once, by about one quantum, and is exact from then on. Free-form fluxes would round each side
    // on its own with a systematic bias, and the drift would grow linearly (about 6e-11 per simulated minute at 16N).
    inline constexpr double kIonMolQuantum = 4.440892098500626e-16;
    inline constexpr double kIonMaxPoolMol = 4.0;
    static_assert( kIonMolQuantum * 2251799813685248.0 == 1.0 );  // 2^51

    // Resting pools the homeostatic fluxes restore (Na+, K+, Ca2+, Cl-).
    inline constexpr std::array<double, kIonCount> kRestIntraMol = { { 0.15, 1.40, 0.001, 0.10 } };
    inline constexpr std::array<double, kIonCount> kRestExtraMol = { { 1.45, 0.04, 0.020, 1.20 } };

    struct IonMolarPool
    {
        std::array<double, kIonCount> intra_mol = { { 0.0, 0.0, 0.0, 0.0 } };
        std::array<double, kIonCount> extra_mol = { { 0.0, 0.0, 0.0, 0.0 } };
    };
    // The .bion v1.5 FAST_STATE section stores IonMolarPool records byte for byte: the std::array members must keep
    // the exact layout of the former double[kIonCount] pair.
    static_assert( sizeof( std::array<double, kIonCount> ) == sizeof( double ) * kIonCount );
    static_assert( sizeof( IonMolarPool ) == 2u * sizeof( double ) * kIonCount );
    static_assert( alignof( IonMolarPool ) == alignof( double ) );
    static_assert( std::is_standard_layout_v<IonMolarPool> );
    static_assert( std::is_trivially_copyable_v<IonMolarPool> );

    struct HhGates
    {
        double m = 0.0529;
        double h = 0.5961;
        double n = 0.3177;
    };

    struct HhCurrentResult
    {
        double g_total_ms_cm2 = 0.0;
        double i_drive_ua_cm2 = 0.0;
        double i_na_ua_cm2 = 0.0;
        double i_k_ua_cm2 = 0.0;
        double i_ca_ua_cm2 = 0.0;
        double i_cl_ua_cm2 = 0.0;
    };

    // Exact IEEE-754 FP64 Bernoulli function B(x) = x / (exp(x) - 1), NaN/Inf-free across all finite x.
    double bernoulli_fp64( double x ) noexcept;

    // Scharfetter-Gummel exponentially-fitted drift-diffusion flux: P * (c_extra * B(v) - c_intra * B(-v)).
    double sg_flux_fp64( double v_dimless, double c_intra, double c_extra, double permeability ) noexcept;

    // Rush-Larsen exact exponential gate update (unconditionally stays inside [0.0, 1.0]).
    double rush_larsen_step( double gate, double alpha, double beta, double dt_ms ) noexcept;

    // Advances Hodgkin-Huxley m, h, n gates at membrane potential v_mv using Rush-Larsen and returns ionic drives.
    HhCurrentResult step_hh_gates_and_currents( HhGates& gates, double v_mv, double dt_ms, double i_ext_ua_cm2 ) noexcept;

    // Solves one Crank-Nicolson Hines tridiagonal cable step on a tree with parent[0] == -1 and parent[i] < i.
    // All scratch arrays (diag, rhs, upper) must have length >= comp_count; zero heap allocations.
    // Returns false on invalid arguments or singular/non-finite diagonal pivot (fail-closed).
    bool solve_hines_cn_tree( size_t comp_count,
                              const int32_t* parent,
                              const double* cm,
                              const double* g_axial,
                              const double* g_total,
                              const double* i_drive,
                              double dt_ms,
                              double* v_m,
                              double* scratch_diag,
                              double* scratch_rhs,
                              double* scratch_upper ) noexcept;

    // Conservative intra<->extra molar transfer in kIonMolQuantum steps (preserves intra + extra and positivity); returns
    // the transferred amount.
    double apply_conservative_ion_flux( IonMolarPool& pool, uint32_t ion_idx, double delta_intra_mol ) noexcept;

    // Master Plan v3.0 s4.2 metric: max_i |sum_c(M_i(c)) - M_total_ref[i]| / M_total_ref[i].
    double compute_ion_drift_max( const IonMolarPool* pools, size_t comp_count, const double m_total_ref[kIonCount] ) noexcept;

    // SLEEP_CONSOLIDATION periodic FP64 renormalization back to M_total_ref[4]; writes per-ion delta to out_delta_mol.
    void renormalize_ion_pools_fp64( IonMolarPool* pools,
                                     size_t comp_count,
                                     const double m_total_ref[kIonCount],
                                     double out_delta_mol[kIonCount] ) noexcept;
}  // namespace biocore
