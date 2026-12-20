// SPDX-License-Identifier: MIT
// bion_patch.hpp: builds damaged but CRC-valid .bion v15 snapshots for the biocore suites: overwrite one field of one
// section, then recompute every checksum. So a test reaches the range checks behind the CRC layer.
// The section layouts are the ones CpuNeonFp64Backend::write_bion_sections() writes.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/bion_format.hpp"

namespace bion_patch
{
    struct Field
    {
        uint32_t section = 0u;
        std::size_t offset = 0u;  // from the section start
    };

    inline bion::HeaderV15 header_of( const std::vector<uint8_t>& bytes )
    {
        bion::HeaderV15 hdr{};
        std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );
        return hdr;
    }

    inline void refinalize( std::vector<uint8_t>& bytes, bion::HeaderV15 hdr )
    {
        if ( bion::finalize_header_v15( hdr, bytes.data(), bytes.size() ).ok() )
        {
            std::memcpy( bytes.data(), &hdr, sizeof( hdr ) );
        }
    }

    template <typename T>
    T read( const std::vector<uint8_t>& bytes, const Field f )
    {
        T val{};
        std::memcpy( &val, bytes.data() + header_of( bytes ).sections[f.section].offset_bytes + f.offset, sizeof( T ) );
        return val;
    }

    template <typename T>
    std::vector<uint8_t> with_value( std::vector<uint8_t> bytes, const Field f, const T val )
    {
        const bion::HeaderV15 hdr = header_of( bytes );
        std::memcpy( bytes.data() + hdr.sections[f.section].offset_bytes + f.offset, &val, sizeof( T ) );
        refinalize( bytes, hdr );
        return bytes;
    }

    // Field addresses for a snapshot of N neurons, C compartments, S synapses.
    class Layout
    {
    public:
        explicit Layout( const std::vector<uint8_t>& bytes )
          : n_( header_of( bytes ).active_neurons ), c_( header_of( bytes ).active_compartments ), s_( header_of( bytes ).active_synapses )
        {
        }

        Field syn_active() const { return { bion::kSecTopologyHines, kMask }; }
        Field prune_streak() const { return { bion::kSecTopologyHines, kBitmaps }; }
        Field parent( const std::size_t c ) const { return { bion::kSecTopologyHines, kBitmaps + s_ + ( 4u * c ) }; }
        Field cm() const { return { bion::kSecTopologyHines, kBitmaps + s_ + ( 4u * c_ ) }; }
        Field g_axial( const std::size_t c ) const { return { bion::kSecTopologyHines, cm().offset + ( 8u * ( c_ + c ) ) }; }
        Field syn_pre() const { return { bion::kSecTopologyHines, cm().offset + ( 16u * c_ ) }; }
        Field syn_post() const { return { bion::kSecTopologyHines, syn_pre().offset + ( 2u * s_ ) }; }
        Field syn_delay() const { return { bion::kSecTopologyHines, syn_post().offset + ( 2u * s_ ) }; }
        Field syn_type() const { return { bion::kSecTopologyHines, syn_delay().offset + ( 2u * s_ ) }; }
        Field w_init() const { return { bion::kSecTopologyHines, syn_type().offset + s_ }; }

        Field dt_ms() const { return { bion::kSecFastState, offsetof( bion::FastStateHeader, dt_ms ) }; }
        Field fused_k() const { return { bion::kSecFastState, offsetof( bion::FastStateHeader, fused_k ) }; }
        Field ring_depth() const { return { bion::kSecFastState, offsetof( bion::FastStateHeader, delay_ring_depth ) }; }
        Field ring_cursor() const { return { bion::kSecFastState, offsetof( bion::FastStateHeader, delay_ring_cursor ) }; }
        Field v_m() const { return { bion::kSecFastState, sizeof( bion::FastStateHeader ) }; }
        Field gates() const { return { bion::kSecFastState, v_m().offset + ( 8u * c_ ) }; }
        Field ion_pools() const { return { bion::kSecFastState, gates().offset + ( sizeof( biocore::HhGates ) * c_ ) }; }
        Field w_curr() const { return { bion::kSecFastState, ion_pools().offset + ( sizeof( biocore::IonMolarPool ) * c_ ) }; }
        Field w_late() const { return { bion::kSecFastState, w_curr().offset + ( 8u * s_ ) }; }
        Field e_ij() const { return { bion::kSecFastState, w_curr().offset + ( 16u * s_ ) }; }
        Field pre_trace() const { return { bion::kSecFastState, w_curr().offset + ( 24u * s_ ) }; }
        Field post_trace() const { return { bion::kSecFastState, w_curr().offset + ( 32u * s_ ) }; }
        Field delay_ring() const { return { bion::kSecFastState, post_trace().offset + ( 8u * n_ ) }; }

        Field mod_table() const { return { bion::kSecModifiers256Nt, 0u }; }
        Field grn() const { return { bion::kSecEpigeneticGrnPool, 0u }; }
        Field mods() const { return { bion::kSecSlowBioCurator, 0u }; }
        Field firing_rate() const { return { bion::kSecSlowBioCurator, kSlowPrefix }; }
        Field homeo_scale() const { return { bion::kSecSlowBioCurator, kSlowPrefix + ( 8u * n_ ) }; }
        Field bg_state() const { return { bion::kSecSlowBioCurator, kSlowPrefix + ( 16u * n_ ) }; }

    private:
        enum : std::size_t
        {
            kMask = 6u * sizeof( uint64_t ),
            kBitmaps = kMask + ( 512u * sizeof( uint64_t ) ),
            kSlowPrefix = sizeof( biocore::NeuromodulatorState ) + sizeof( biocore::CuratorVoiceState ) + sizeof( bion::BioRngState )
        };

    private:
        std::size_t n_;
        std::size_t c_;
        std::size_t s_;
    };
}  // namespace bion_patch
