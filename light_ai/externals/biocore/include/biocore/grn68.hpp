// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/grn68.hpp
// 68-gene cold GRN pool and its slow-tick evolution. Lives in its own 64-byte-aligned arena strictly separate from
// the AoSoA-16 hot working set: the slow outputs (homeo_scale_bus, plasticity_mult_bus) are copied into the hot
// arrays only at slow-tick boundaries by grn68_publish_to_hot(). Persisted to .bion v15 section
// bion::kSecEpigeneticGrnPool (Section 4) -- NEVER to kSecSlowBioCurator (Section 3).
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
        //   gene_expression[68] + gene_target[68] = 544 B
        //   slow_tick_s + homeo_scale_bus + plasticity_mult_bus = 24 B
        // Total before pad: 568 B. Next 64-byte multiple is 640 B; pad = 72 B.
        inline constexpr std::size_t kGrn68PadBytes = 72u;

        struct alignas( 64 ) Grn68ColdState
        {
            std::array<float, kGrnGeneCount> gene_expression {};
            std::array<float, kGrnGeneCount> gene_target {};
            double slow_tick_s { 0.0 };
            double homeo_scale_bus { 1.0 };
            double plasticity_mult_bus { 1.0 };
            uint8_t pad[kGrn68PadBytes] {};
        };
        static_assert( sizeof( Grn68ColdState ) == 640u, "Grn68ColdState must be a multiple of 64 bytes" );
        static_assert( sizeof( Grn68ColdState ) % 64u == 0u );
        static_assert( alignof( Grn68ColdState ) == 64u );

        // Initializes all 68 gene expressions to 0.5 and gene targets to 0.5 (neutral baseline), the buses to 1.0,
        // slow_tick_s to 0.0. Deterministic, noexcept.
        void grn68_init( Grn68ColdState& s ) noexcept;

        // Evolves the 68 gene expressions on seconds-to-minutes timescale under the current modulator state.
        // Each gene relaxes toward its target with a per-step step of alpha * (target - expression) and is clamped
        // to [0, 1]. alpha is derived from dt_s and a slow time constant inferred from mods (DA / adenosine /
        // melatonin). Publishes nothing to the hot arrays here -- the caller calls grn68_publish_to_hot() at the
        // slow-tick boundary.
        void grn68_slow_tick( Grn68ColdState& s, double dt_s, const NeuromodulatorState& mods ) noexcept;

        // Writes the scalar slow outputs (homeo_scale_bus, plasticity_mult_bus) into every slot of the two hot
        // arrays. The gene_expression[] table is NOT published here: only the two scalar buses leave the cold
        // arena. The caller holds the hot arrays sized to active_neurons; a mismatch is handled by writing the
        // smaller of (array size, hot slot count) -- the two arrays are independent.
        void grn68_publish_to_hot(
                const Grn68ColdState& s, std::vector<double>& homeo_scale_hot, std::vector<double>& plasticity_mult_hot ) noexcept;

        // Section 4 serialization. On success returns the number of bytes written. On insufficient capacity
        // returns 0. Layout (little-endian, FP64):
        //   [ 0 .. 4 )   uint32_t kGrnGeneCount (68)
        //   [ 4 .. 8 )   uint32_t reserved (0)
        //   [ 8 .. 16)   double slow_tick_s
        //   [16 .. 24)   double homeo_scale_bus
        //   [24 .. 32)   double plasticity_mult_bus
        //   [32 .. 32 + 4 * 68)  float gene_expression[68]
        //   [     + 4*68 ..    + 8*68)  float gene_target[68]
        //   Total: 32 + 8 * 68 = 576 bytes.
        std::size_t grn68_serialize_section4( const Grn68ColdState& s, uint8_t* out, std::size_t out_cap ) noexcept;

        // Reverse of grn68_serialize_section4. Returns true on success; on any format or range error returns false
        // and leaves s untouched. Rejects non-finite gene values, non-finite buses, and out-of-range tick_s.
        bool grn68_deserialize_section4( Grn68ColdState& s, const uint8_t* bytes, std::size_t len ) noexcept;

        void grn68_one_flavour_per_binary() noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
