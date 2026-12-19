// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/grn68.hpp
// 68-gene cold GRN pool and its slow-tick evolution. Lives in its own 64-byte-aligned arena strictly separate from
// the AoSoA-16 hot working set: the slow outputs (homeo_scale_bus, plasticity_mult_bus) are copied into the hot
// arrays only at slow-tick boundaries by grn68_publish_to_hot(). The two buses are derived from disjoint gene
// subsets: genes [0,34) drive homeostatic scaling; genes [34,68) drive plasticity multiplier.
//
// Regulation model (differential, per gene g of one row): the effective target is
//   x_inf(g) = clamp(basal(g) + kGrnModGain * mod_drive(g) + kGrnCoupling * (x(g-1) - x(g+1)), 0, 1)
// (ring neighbours: g-1 activates, g+1 represses). mod_drive is DA minus adenosine for genes [0,34) and NE plus
// ACh minus melatonin for genes [34,68), each relative to the NeuromodulatorState defaults, so the neutral state
// keeps a uniform 0.5 row at its fixed point and any non-zero neuromodulatory input moves it.
//
// Persisted to .bion v15 section bion::kSecEpigeneticGrnPool (Section 4) -- NEVER to kSecSlowBioCurator (Sec 3).
// Section 4 wire layout is the CpuNeonFp64Backend grn_matrix_ layout: FP64 (IEEE-754, little-endian),
// row-major [neuron][gene], exactly kGrnGeneCount * n_active * 8 bytes, every value finite and in [0, 1].
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/flavour.hpp"
#include "core/bion_format.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // Payload laid out so sizeof(Grn68ColdState) is a multiple of 64 B.
        //   gene_expression[68] + gene_target[68] (FP64) = 1088 B
        //   slow_tick_s + homeo_scale_bus + plasticity_mult_bus = 24 B
        // Total before pad: 1112 B. Next 64-byte multiple is 1152 B; pad = 40 B.
        inline constexpr std::size_t kGrn68PadBytes = 40u;
        inline constexpr double kGrnModGain = 0.5;
        inline constexpr double kGrnCoupling = 0.25;
        // Low-frequency GRN cadence inside CpuNeonFp64Backend::step_fused(): one slow tick per 20000 fast ticks.
        inline constexpr uint64_t kGrnSlowTickPeriodTicks = 20000uLL;

        struct alignas( 64 ) Grn68ColdState
        {
            std::array<double, kGrnGeneCount> gene_expression {};
            std::array<double, kGrnGeneCount> gene_target {};
            double slow_tick_s { 0.0 };
            double homeo_scale_bus { 1.0 };
            double plasticity_mult_bus { 1.0 };
            std::array<uint8_t, kGrn68PadBytes> pad {};
        };
        static_assert( sizeof( Grn68ColdState ) == 1152u, "Grn68ColdState must be a multiple of 64 bytes" );
        static_assert( sizeof( Grn68ColdState ) % 64u == 0u );
        static_assert( alignof( Grn68ColdState ) == 64u );

        // Initializes all 68 gene expressions to 0.5 and gene targets to 0.5 (neutral baseline), the buses to 1.0,
        // slow_tick_s to 0.0. Deterministic, noexcept.
        void grn68_init( Grn68ColdState& s ) noexcept;

        // Evolves the 68 gene expressions on seconds-to-minutes timescale using an exact exponential step:
        //   x(t+dt) = x(t) * exp(-dt/tau) + x_inf * (1 - exp(-dt/tau))
        // where tau is derived from the modulator state (DA / adenosine / melatonin) and x_inf is the regulated target
        // (file header) with basal(g) = gene_target[g]. NaN in any gene is replaced with 0.5 before update.
        // dt_s <= 0 or non-finite is a no-op. After the tick, homeo_scale_bus is derived from the mean expression of
        // genes [0, 34) and plasticity_mult_bus from genes [34, 68), giving two independent slow outputs.
        void grn68_slow_tick( Grn68ColdState& s, double dt_s, const NeuromodulatorState& mods ) noexcept;

        // Same regulation model over a backend grn_matrix_ (n_active rows of kGrnGeneCount, basal 0.5). No-op on a
        // null matrix or an invalid dt_s.
        void grn68_slow_tick_matrix( double* grn_matrix, std::size_t n_active, double dt_s,
                                     const NeuromodulatorState& mods ) noexcept;

        // Derives per-neuron homeostatic synaptic scaling factors in [0.5, 1.5] (1.0 at neutral 0.5 expression)
        // from genes [0, kGrnGeneCount / 2) of each row in grn_matrix (n_active rows of kGrnGeneCount).
        // No-op on null pointers or n_active == 0; non-finite genes fall back to 0.5 (neutral).
        void grn68_compute_homeo_scale_per_neuron( const double* grn_matrix, std::size_t n_active,
                                                   double* homeo_scale_out ) noexcept;

        // Writes the scalar slow outputs (homeo_scale_bus, plasticity_mult_bus) into every slot of the two hot
        // arrays. The gene_expression[] table is NOT published here: only the two scalar buses leave the cold
        // arena. NaN buses are replaced with 1.0 before writing.
        void grn68_publish_to_hot(
                const Grn68ColdState& s, std::vector<double>& homeo_scale_hot,
                std::vector<double>& plasticity_mult_hot ) noexcept;

        // Exact Section 4 payload size for n_active neurons: kGrnGeneCount * n_active * sizeof(double).
        constexpr std::size_t grn68_section4_bytes( const std::size_t n_active ) noexcept
        {
            return static_cast<std::size_t>( kGrnGeneCount ) * n_active * sizeof( double );
        }

        // Section 4 serialization of a grn_matrix_ (file header layout). Returns the number of bytes written, or 0
        // on a null pointer, n_active == 0 or out_cap < grn68_section4_bytes(n_active) (no partial write).
        std::size_t grn68_serialize_section4( const double* grn_matrix, std::size_t n_active, uint8_t* out,
                                              std::size_t out_cap ) noexcept;

        // Reverse of grn68_serialize_section4. len must equal grn68_section4_bytes(n_active) exactly. Every value is
        // validated (finite, in [0, 1]) before the first write: on any error returns false and grn_matrix is untouched.
        bool grn68_deserialize_section4( double* grn_matrix, std::size_t n_active, const uint8_t* bytes,
                                         std::size_t len ) noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in outer namespace: BIOCORE_FLAVOUR_NS-independent mangling.
    void grn68_one_flavour_per_binary() noexcept;
}  // namespace biocore
