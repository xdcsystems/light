// SPDX-License-Identifier: MIT
// externals/biocore/src/hybrid_plasticity.cpp
// Budget checks and post-init buffers of the opt-in hybrid plasticity profiles (see the header).
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

#include "biocore/hybrid_plasticity.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        constexpr uint32_t kMaxDeltaColumnNeurons = 65536u;  // CompactDeltaEntry::dst_local is 16-bit.

        constexpr std::array<HybridPlasticityProfile, 3> kAllProfiles = {
            HybridPlasticityProfile::kDisabled,
            HybridPlasticityProfile::kCompact,
            HybridPlasticityProfile::kFull,
        };

        // True when used + extra <= cap; the subtraction form cannot overflow.
        bool fits_cap( const uint64_t used, const uint64_t extra, const uint64_t cap ) noexcept
        {
            return used <= cap && extra <= cap - used;
        }

        uint32_t scale_elig_slots( const uint32_t slots, const uint32_t scale_divisor ) noexcept
        {
            uint32_t scaled = slots;
            while ( scaled > kSparseEligEvictSweep && scaled > slots / scale_divisor )
            {
                scaled /= 2u;
            }
            return scaled;
        }

        HybridPlasticitySpec scale_spec( const HybridPlasticitySpec& full, const uint32_t scale_divisor ) noexcept
        {
            HybridPlasticitySpec spec = full;
            spec.extra_ec_speech_edges = full.extra_ec_speech_edges / scale_divisor;
            spec.extra_ec_vision_edges = full.extra_ec_vision_edges / scale_divisor;
            spec.elig_extension_slots = scale_elig_slots( full.elig_extension_slots, scale_divisor );
            return spec;
        }
    }  // namespace

    bool parse_hybrid_plasticity_profile( const std::string_view text, HybridPlasticityProfile& out ) noexcept
    {
        for ( const HybridPlasticityProfile profile : kAllProfiles )
        {
            if ( text == hybrid_plasticity_profile_name( profile ) )
            {
                out = profile;
                return true;
            }
        }
        return false;
    }

    const char* hybrid_plasticity_profile_name( const HybridPlasticityProfile profile ) noexcept
    {
        switch ( profile )
        {
        case HybridPlasticityProfile::kDisabled:
            return "disabled";
        case HybridPlasticityProfile::kCompact:
            return "compact";
        case HybridPlasticityProfile::kFull:
            return "full";
        }
        return "unknown";
    }

    int16_t quantize_compact_delta( const float weight ) noexcept
    {
        if ( std::isnan( weight ) )
        {
            return 0;
        }
        constexpr float lo = static_cast<float>( std::numeric_limits<int16_t>::min() );
        constexpr float hi = static_cast<float>( std::numeric_limits<int16_t>::max() );
        return static_cast<int16_t>( std::lround( std::clamp( weight * kCompactDeltaScale, lo, hi ) ) );
    }

    float dequantize_compact_delta( const int16_t delta_q ) noexcept
    {
        return static_cast<float>( delta_q ) / kCompactDeltaScale;
    }

    Status check_cortex_ram_budget( const uint64_t base_cortex_bytes, const HybridPlasticityProfile profile,
                                    const uint64_t cortex_cap_bytes ) noexcept
    {
        if ( !is_valid_hybrid_profile( profile ) )
        {
            return Status( Errc::Invalid, "unknown hybrid plasticity profile" );
        }
        if ( !fits_cap( base_cortex_bytes, hybrid_plasticity_delta_bytes( profile ), cortex_cap_bytes ) )
        {
            return Status( Errc::NoMemory, "cortex + hybrid plasticity profile exceeds the cortex RAM cap" );
        }
        return Status{};
    }

    Status check_process_rss_budget( const uint64_t base_cortex_bytes, const HybridPlasticityProfile profile,
                                     const uint64_t runtime_base_bytes, const uint64_t process_rss_cap_bytes ) noexcept
    {
        if ( !is_valid_hybrid_profile( profile ) )
        {
            return Status( Errc::Invalid, "unknown hybrid plasticity profile" );
        }
        const uint64_t profile_bytes = hybrid_plasticity_delta_bytes( profile );
        if ( !fits_cap( base_cortex_bytes, profile_bytes, process_rss_cap_bytes ) ||
             !fits_cap( base_cortex_bytes + profile_bytes, runtime_base_bytes, process_rss_cap_bytes ) )
        {
            return Status( Errc::NoMemory, "cortex + hybrid plasticity profile + runtime exceeds the process RSS cap" );
        }
        return Status{};
    }

    Status HybridPlasticityBuffers::init( const ModularCortexEngine& engine, const HybridPlasticityProfile profile,
                                          const uint32_t scale_divisor, const uint64_t cortex_cap_bytes ) noexcept
    {
        if ( !is_valid_hybrid_profile( profile ) || scale_divisor == 0u )
        {
            return Status( Errc::Invalid, "unknown hybrid plasticity profile or zero scale_divisor" );
        }
        if ( profile_ != HybridPlasticityProfile::kDisabled )
        {
            return Status( Errc::Invalid, "hybrid plasticity buffers are already allocated" );
        }
        if ( profile == HybridPlasticityProfile::kDisabled )
        {
            return Status{};
        }
        if ( !engine.is_initialized() )
        {
            return Status( Errc::Invalid, "hybrid plasticity needs an initialized cortex engine" );
        }

        std::array<uint32_t, kModularMaxColumns> delta_neurons{};
        std::array<uint32_t, kModularMaxColumns> first_row{};
        uint32_t total_rows = 0u;
        for ( const CorticalAreaId area : kHybridDeltaColumns )
        {
            const uint32_t col_id = static_cast<uint32_t>( area );
            const uint32_t col_neurons = ( col_id < engine.num_columns() ) ? engine.column_neurons( col_id ) : 0u;
            if ( col_neurons == 0u || col_neurons > kMaxDeltaColumnNeurons )
            {
                return Status( Errc::Invalid, "cortex engine has no usable column for hybrid plasticity deltas" );
            }
            delta_neurons[ col_id ] = col_neurons;
            first_row[ col_id ] = total_rows;
            total_rows += col_neurons;
        }

        const HybridPlasticitySpec spec = scale_spec( hybrid_plasticity_spec( profile ), scale_divisor );
        const HybridPlasticityBytes bytes = hybrid_plasticity_bytes( total_rows, spec );
        if ( !fits_cap( engine.budget().total_with_ec_bytes, bytes.total_bytes, cortex_cap_bytes ) )
        {
            return Status( Errc::NoMemory, "cortex + hybrid plasticity profile exceeds the cortex RAM cap" );
        }

        std::vector<CompactDeltaEntry> deltas;
        std::vector<uint64_t> extra_ec_entries;
        try
        {
            deltas.assign( static_cast<size_t>( total_rows ) * spec.delta_slots_per_neuron, CompactDeltaEntry{} );
            extra_ec_entries.assign(
                static_cast<size_t>( spec.extra_ec_speech_edges ) + spec.extra_ec_vision_edges, 0uLL );
        }
        catch ( const std::bad_alloc& )
        {
            return Status( Errc::NoMemory, "failed to allocate hybrid plasticity buffers" );
        }
        // The last step that can fail, and atomic itself: below it the members only take over the staged state.
        const Status elig_st = elig_extension_.init( spec.elig_extension_slots );
        if ( !elig_st.ok() )
        {
            return elig_st;
        }
        deltas_.swap( deltas );
        extra_ec_entries_.swap( extra_ec_entries );
        col_delta_neurons_ = delta_neurons;
        col_first_delta_row_ = first_row;
        spec_ = spec;
        profile_ = profile;
        return Status{};
    }

    HybridPlasticityBytes HybridPlasticityBuffers::allocated_bytes() const noexcept
    {
        HybridPlasticityBytes b{};
        b.delta_bytes = static_cast<uint64_t>( deltas_.capacity() ) * sizeof( CompactDeltaEntry );
        b.extra_ec_bytes = static_cast<uint64_t>( extra_ec_entries_.capacity() ) * sizeof( uint64_t );
        b.elig_extension_bytes = elig_extension_.memory_bytes();
        b.total_bytes = b.delta_bytes + b.extra_ec_bytes + b.elig_extension_bytes;
        return b;
    }

    size_t HybridPlasticityBuffers::delta_row_offset( const uint32_t col_id,
                                                      const uint32_t local_neuron ) const noexcept
    {
        if ( col_id >= kModularMaxColumns || local_neuron >= col_delta_neurons_[ col_id ] )
        {
            return deltas_.size();
        }
        return ( static_cast<size_t>( col_first_delta_row_[ col_id ] ) + local_neuron ) * spec_.delta_slots_per_neuron;
    }

    const CompactDeltaEntry* HybridPlasticityBuffers::delta_row( const uint32_t col_id,
                                                                 const uint32_t local_neuron ) const noexcept
    {
        const size_t offset = delta_row_offset( col_id, local_neuron );
        return ( offset < deltas_.size() ) ? &deltas_[ offset ] : nullptr;
    }

    CompactDeltaEntry* HybridPlasticityBuffers::delta_row_mut( const uint32_t col_id,
                                                               const uint32_t local_neuron ) noexcept
    {
        const size_t offset = delta_row_offset( col_id, local_neuron );
        return ( offset < deltas_.size() ) ? &deltas_[ offset ] : nullptr;
    }

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
