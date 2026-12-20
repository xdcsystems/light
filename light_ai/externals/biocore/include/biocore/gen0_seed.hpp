// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

#include "biocore/flavour.hpp"
#include "core/bion_format.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        inline constexpr uint16_t kGen0DefaultNeurons = 256u;
        inline constexpr uint16_t kGen0DefaultCompsPerNeuron = 3u;
        inline constexpr uint16_t kGen0DefaultSynapses = 1024u;
        inline constexpr uint16_t kGen0DefaultMinDelayTicks = 10u;

        struct Gen0SeedConfig
        {
            uint64_t seed { 0uLL };
            uint64_t timestamp_utc_ns { 0uLL };
            uint16_t active_neurons { kGen0DefaultNeurons };
            uint16_t comps_per_neuron { kGen0DefaultCompsPerNeuron };
            uint16_t active_synapses { kGen0DefaultSynapses };
            uint16_t min_axonal_delay_ticks { kGen0DefaultMinDelayTicks };
        };

        struct Gen0SeedResult
        {
            uint64_t file_bytes { 0uLL };
            uint32_t total_file_crc32c { 0u };
            uint64_t state_digest { 0uLL };
            uint16_t active_neurons { 0u };
            uint16_t active_compartments { 0u };
            uint16_t active_synapses { 0u };
            bion::BioRngState rng_state {};
        };

        // Deterministically derives a non-zero 256-bit xoshiro256** seed via SplitMix64.
        // Runtime stochasticity stays strictly disabled (runtime_stochastic_enabled == 0).
        bion::BioRngState derive_gen0_rng_state( uint64_t seed ) noexcept;

        // Builds and round-trip verifies a generation_id == 0 .bion v15 seed genome.
        // Fail-closed: never mutates out_bytes or out_info on error.
        Status build_gen0_seed_bion( const Gen0SeedConfig& cfg, std::vector<uint8_t>& out_bytes,
                                     Gen0SeedResult& out_info ) noexcept;

        // Validates an in-memory .bion v15 buffer as a canonical gen-0 seed (CRC32C, schema,
        // generation_id == 0, tick_count == 0, runtime_stochastic_enabled == 0, CpuNeonFp64Backend import).
        // Fail-closed: never mutates out_info on error.
        Status verify_gen0_seed_bion( const uint8_t* data, uint64_t len, Gen0SeedResult& out_info ) noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in outer namespace so mangling is BIOCORE_FLAVOUR_NS-independent.
    void gen0_seed_one_flavour_per_binary() noexcept;
}  // namespace biocore
