// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/hybrid_plasticity.hpp
// Opt-in hybrid plasticity profiles of the 300K cortex (PR-HYBRID-PLASTICITY-COMPACT): exact RAM accounting, split
// fail-closed budget checks, and the runtime-only buffers, allocated strictly after the streaming cortex init.
//   deltas:      kHybridDeltaNeurons * slots * 6 B of local intra-column CompactDeltaEntry rows;
//   extra EC:    8 B packed EcRouteFields edges on top of the 12M base edges, speech edges first, then vision;
//   eligibility: one extension shard of 8 B SparseEligEntry slots next to the 2^19 base table.
// Nothing here is written to .bion. The default profile is kDisabled: 0 bytes, no buffer.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/flavour.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "biocore/sparse_elig_table.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    enum class HybridPlasticityProfile : uint8_t
    {
        kDisabled = 0u,
        kCompact = 1u,
        kFull = 2u,
    };

    // One learnable intra-column delta. Three 16-bit fields: a row has a 6-byte stride, so it is never read as uint32_t.
    struct CompactDeltaEntry
    {
        uint16_t dst_local = 0u;   // Postsynaptic neuron inside the same column (every column has <= 65535 N).
        int16_t delta_q = 0;       // Weight delta in Q2.13 (kCompactDeltaScale).
        uint16_t meta_flags = 0u;  // Low byte: the EC tag_flags layout (make_ec_tag_flags); high byte is 0.
    };
    static_assert( sizeof( CompactDeltaEntry ) == 6u, "CompactDeltaEntry must be exactly 6 bytes" );
    static_assert( alignof( CompactDeltaEntry ) == 2u, "CompactDeltaEntry must be 2-byte aligned" );

    // Q2.13 has 13 fraction bits: int16 covers [-4, +4), the weight bound kMaxSynWeight.
    inline constexpr float kCompactDeltaScale = 8192.0f;

    // Columns with local deltas: vision V2_IT, then the six speech / association columns.
    inline constexpr std::array<CorticalAreaId, 7> kHybridDeltaColumns = {
        CorticalAreaId::V2It,    CorticalAreaId::A1Aud,  CorticalAreaId::WernLx, CorticalAreaId::StsBind,
        CorticalAreaId::AtlSem, CorticalAreaId::DlpfcW, CorticalAreaId::VlpfcE,
    };
    inline constexpr uint32_t kHybridDeltaNeurons = 135168u;  // Profile A1: 20480 vision + 114688 speech.

    // Per-profile sizes at full 300K scale.
    struct HybridPlasticitySpec
    {
        uint32_t delta_slots_per_neuron = 0u;
        uint32_t extra_ec_speech_edges = 0u;
        uint32_t extra_ec_vision_edges = 0u;
        uint32_t elig_extension_slots = 0u;
    };

    constexpr bool is_valid_hybrid_profile( const HybridPlasticityProfile profile ) noexcept
    {
        return profile == HybridPlasticityProfile::kDisabled || profile == HybridPlasticityProfile::kCompact ||
               profile == HybridPlasticityProfile::kFull;
    }

    // All zero for kDisabled (and for a value that is_valid_hybrid_profile rejects).
    constexpr HybridPlasticitySpec hybrid_plasticity_spec( const HybridPlasticityProfile profile ) noexcept
    {
        switch ( profile )
        {
        case HybridPlasticityProfile::kCompact:
            return HybridPlasticitySpec{ 32u, 2000000u, 500000u, 262144u };
        case HybridPlasticityProfile::kFull:
            return HybridPlasticitySpec{ 48u, 3600000u, 900000u, 524288u };
        case HybridPlasticityProfile::kDisabled:
            break;
        }
        return HybridPlasticitySpec{};
    }

    // Exact buffer bytes of a neuron count and a spec. 32-bit counts times small entries cannot overflow uint64_t.
    struct HybridPlasticityBytes
    {
        uint64_t delta_bytes = 0uLL;
        uint64_t extra_ec_bytes = 0uLL;
        uint64_t elig_extension_bytes = 0uLL;
        uint64_t total_bytes = 0uLL;
    };

    constexpr HybridPlasticityBytes hybrid_plasticity_bytes( const uint32_t delta_neurons,
                                                             const HybridPlasticitySpec& spec ) noexcept
    {
        HybridPlasticityBytes b{};
        b.delta_bytes = static_cast<uint64_t>( delta_neurons ) * spec.delta_slots_per_neuron * sizeof( CompactDeltaEntry );
        b.extra_ec_bytes = ( static_cast<uint64_t>( spec.extra_ec_speech_edges ) + spec.extra_ec_vision_edges ) *
                           kEcRouteEntryBytes;
        b.elig_extension_bytes = static_cast<uint64_t>( spec.elig_extension_slots ) * sizeof( SparseEligEntry );
        b.total_bytes = b.delta_bytes + b.extra_ec_bytes + b.elig_extension_bytes;
        return b;
    }

    constexpr uint64_t hybrid_plasticity_delta_bytes( const HybridPlasticityProfile profile ) noexcept
    {
        return hybrid_plasticity_bytes( kHybridDeltaNeurons, hybrid_plasticity_spec( profile ) ).total_bytes;
    }
    static_assert( hybrid_plasticity_delta_bytes( HybridPlasticityProfile::kDisabled ) == 0uLL );
    static_assert( hybrid_plasticity_delta_bytes( HybridPlasticityProfile::kCompact ) == 48049408uLL );
    static_assert( hybrid_plasticity_delta_bytes( HybridPlasticityProfile::kFull ) == 79122688uLL );

    // Exactly "disabled", "compact" or "full"; out is untouched on any other text.
    bool parse_hybrid_plasticity_profile( std::string_view text, HybridPlasticityProfile& out ) noexcept;
    const char* hybrid_plasticity_profile_name( HybridPlasticityProfile profile ) noexcept;

    // Round to nearest, saturating at the int16 range; NaN becomes 0.
    int16_t quantize_compact_delta( float weight ) noexcept;
    float dequantize_compact_delta( int16_t delta_q ) noexcept;

    // base_cortex_bytes + profile <= cortex_cap_bytes. NoMemory above the cap, Invalid for an unknown profile.
    Status check_cortex_ram_budget( uint64_t base_cortex_bytes, HybridPlasticityProfile profile,
                                    uint64_t cortex_cap_bytes ) noexcept;

    // base_cortex_bytes + profile + runtime_base_bytes <= process_rss_cap_bytes. runtime_base_bytes is the rest of the
    // process: 0 for training_harness, the light_ai base for light_ai. Same error codes.
    Status check_process_rss_budget( uint64_t base_cortex_bytes, HybridPlasticityProfile profile,
                                     uint64_t runtime_base_bytes, uint64_t process_rss_cap_bytes ) noexcept;

    // The buffers of one profile. init() needs an initialized engine, so they can never overlap the init peak of
    // init_streaming(); no method after it allocates.
    class HybridPlasticityBuffers
    {
    public:
        // Sizes come from the columns of the engine, and from the spec divided by scale_divisor (1 = full scale, more for
        // scaled probes). Checks the budget of the engine plus the buffers against cortex_cap_bytes, then allocates.
        // Any failure leaves this object unchanged. A second init of a non-empty object is refused.
        Status init( const ModularCortexEngine& engine, HybridPlasticityProfile profile, uint32_t scale_divisor,
                     uint64_t cortex_cap_bytes ) noexcept;

        HybridPlasticityProfile profile() const noexcept { return profile_; }
        const HybridPlasticitySpec& spec() const noexcept { return spec_; }

        // Bytes really reserved by the three buffers.
        HybridPlasticityBytes allocated_bytes() const noexcept;

        // Rows of spec().delta_slots_per_neuron entries: columns in kHybridDeltaColumns order, neurons in local order.
        const std::vector<CompactDeltaEntry>& deltas() const noexcept { return deltas_; }

        // The row of one presynaptic neuron; nullptr outside kHybridDeltaColumns.
        const CompactDeltaEntry* delta_row( uint32_t col_id, uint32_t local_neuron ) const noexcept;
        CompactDeltaEntry* delta_row_mut( uint32_t col_id, uint32_t local_neuron ) noexcept;

        // Packed like the EC table of the engine; the size is fixed after init. Zero is an inactive route.
        const std::vector<uint64_t>& extra_ec_entries() const noexcept { return extra_ec_entries_; }
        std::vector<uint64_t>& extra_ec_entries_mut() noexcept { return extra_ec_entries_; }

        // The second shard of ShardedSparseEligTable; not initialized for kDisabled.
        const SparseEligibilityTable& elig_extension() const noexcept { return elig_extension_; }
        SparseEligibilityTable& elig_extension_mut() noexcept { return elig_extension_; }

    private:
        // Index of the first entry of the row, deltas_.size() when there is no such row.
        size_t delta_row_offset( uint32_t col_id, uint32_t local_neuron ) const noexcept;

        HybridPlasticityProfile profile_ = HybridPlasticityProfile::kDisabled;
        HybridPlasticitySpec spec_{};
        std::array<uint32_t, kModularMaxColumns> col_delta_neurons_{};    // 0: the column has no deltas.
        std::array<uint32_t, kModularMaxColumns> col_first_delta_row_{};
        std::vector<CompactDeltaEntry> deltas_;
        std::vector<uint64_t> extra_ec_entries_;
        SparseEligibilityTable elig_extension_;
    };

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
