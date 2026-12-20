// SPDX-License-Identifier: MIT
#include <cstdint>
#include <cstring>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/curator_voice.hpp"
#include "biocore/gen0_seed.hpp"
#include "core/bion_format.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        namespace
        {
            uint64_t splitmix64_next( uint64_t& state ) noexcept
            {
                state += 0x9E3779B97F4A7C15uLL;
                uint64_t z = state;
                z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
                z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
                return z ^ ( z >> 31u );
            }

            Status validate_gen0_config( const Gen0SeedConfig& cfg ) noexcept
            {
                if ( ( cfg.active_neurons == 0u ) || ( cfg.active_neurons > bion::kMaxNeuronsPool ) )
                {
                    return make_status( Errc::Invalid, "gen0_seed: active_neurons out of [1, 384]" );
                }
                if ( ( cfg.comps_per_neuron == 0u ) || ( cfg.comps_per_neuron > 5u ) )
                {
                    return make_status( Errc::Invalid, "gen0_seed: comps_per_neuron out of [1, 5]" );
                }
                const uint32_t total_comps =
                    static_cast<uint32_t>( cfg.active_neurons ) * static_cast<uint32_t>( cfg.comps_per_neuron );
                if ( total_comps > bion::kMaxCompsPool )
                {
                    return make_status( Errc::Invalid, "gen0_seed: active_compartments exceeds 1920" );
                }
                if ( cfg.active_synapses > bion::kMaxSynapsesPool )
                {
                    return make_status( Errc::Invalid, "gen0_seed: active_synapses exceeds 16384" );
                }
                if ( ( cfg.min_axonal_delay_ticks == 0u ) ||
                     ( cfg.min_axonal_delay_ticks > ( kMaxSynapseDelayTicks - kSynapseDelaySpreadTicks ) ) )
                {
                    return make_status( Errc::Invalid, "gen0_seed: min_axonal_delay_ticks out of range" );
                }
                return {};
            }

            bool compute_rng_offset( const bion::HeaderV15& hdr, const uint64_t file_len, uint64_t& out_off ) noexcept
            {
                const bion::SectionEntry& sec3 = hdr.sections[bion::kSecSlowBioCurator];
                constexpr uint64_t rng_rel = sizeof( NeuromodulatorState ) + sizeof( CuratorVoiceState );
                constexpr uint64_t rng_bytes = sizeof( bion::BioRngState );
                if ( ( sec3.length_bytes < rng_rel ) || ( ( sec3.length_bytes - rng_rel ) < rng_bytes ) )
                {
                    return false;
                }
                if ( ( file_len < sec3.offset_bytes ) || ( ( file_len - sec3.offset_bytes ) < sec3.length_bytes ) )
                {
                    return false;
                }
                out_off = sec3.offset_bytes + rng_rel;
                return true;
            }

            Status patch_rng_and_refinalize( std::vector<uint8_t>& bytes, const bion::BioRngState& rng ) noexcept
            {
                if ( bytes.size() < sizeof( bion::HeaderV15 ) )
                {
                    return make_status( Errc::Invalid, "gen0_seed: exported buffer shorter than HeaderV15" );
                }
                bion::HeaderV15 hdr {};
                std::memcpy( &hdr, bytes.data(), sizeof( hdr ) );
                uint64_t rng_off = 0uLL;
                if ( !compute_rng_offset( hdr, static_cast<uint64_t>( bytes.size() ), rng_off ) )
                {
                    return make_status( Errc::Invalid, "gen0_seed: BioRngState offset out of file bounds" );
                }
                std::memcpy( bytes.data() + rng_off, &rng, sizeof( rng ) );
                const Status fin_st =
                    bion::finalize_header_v15( hdr, bytes.data(), static_cast<uint64_t>( bytes.size() ) );
                if ( !fin_st.ok() )
                {
                    return fin_st;
                }
                std::memcpy( bytes.data(), &hdr, sizeof( hdr ) );
                return {};
            }

            bool extract_rng_state( const uint8_t* const data, const uint64_t len, const bion::HeaderV15& hdr,
                                    bion::BioRngState& out_rng ) noexcept
            {
                uint64_t rng_off = 0uLL;
                if ( !compute_rng_offset( hdr, len, rng_off ) )
                {
                    return false;
                }
                std::memcpy( &out_rng, data + rng_off, sizeof( out_rng ) );
                return true;
            }
        }  // namespace

        bion::BioRngState derive_gen0_rng_state( const uint64_t seed ) noexcept
        {
            uint64_t st = seed;
            bion::BioRngState rng {};
            for ( uint64_t& lane : rng.s )
            {
                lane = splitmix64_next( st );
            }
            if ( ( rng.s[0] | rng.s[1] | rng.s[2] | rng.s[3] ) == 0uLL )
            {
                rng.s[0] = 0x9E3779B97F4A7C15uLL;
            }
            rng.runtime_stochastic_enabled = 0u;
            rng.reserved = 0u;
            return rng;
        }

        Status build_gen0_seed_bion( const Gen0SeedConfig& cfg, std::vector<uint8_t>& out_bytes,
                                     Gen0SeedResult& out_info ) noexcept
        {
            const Status cfg_st = validate_gen0_config( cfg );
            if ( !cfg_st.ok() )
            {
                return cfg_st;
            }
            BioBackendInitConfig init_cfg {};
            init_cfg.active_neurons = cfg.active_neurons;
            init_cfg.active_compartments = static_cast<uint16_t>( cfg.active_neurons * cfg.comps_per_neuron );
            init_cfg.active_synapses = cfg.active_synapses;
            init_cfg.min_axonal_delay_ticks = cfg.min_axonal_delay_ticks;

            CpuNeonFp64Backend backend {};
            const Status init_st = backend.init( init_cfg );
            if ( !init_st.ok() )
            {
                return init_st;
            }
            const Status canary_st = backend.run_canary();
            if ( !canary_st.ok() )
            {
                return canary_st;
            }
            std::vector<uint8_t> local_bytes;
            const Status exp_st = backend.export_bion_v15( 0uLL, cfg.timestamp_utc_ns, local_bytes );
            if ( !exp_st.ok() )
            {
                return exp_st;
            }
            const bion::BioRngState rng = derive_gen0_rng_state( cfg.seed );
            const Status patch_st = patch_rng_and_refinalize( local_bytes, rng );
            if ( !patch_st.ok() )
            {
                return patch_st;
            }
            Gen0SeedResult verified {};
            const Status ver_st =
                verify_gen0_seed_bion( local_bytes.data(), static_cast<uint64_t>( local_bytes.size() ), verified );
            if ( !ver_st.ok() )
            {
                return ver_st;
            }
            out_bytes.swap( local_bytes );
            out_info = verified;
            return {};
        }

        Status verify_gen0_seed_bion( const uint8_t* const data, const uint64_t len, Gen0SeedResult& out_info ) noexcept
        {
            if ( ( data == nullptr ) || ( len < sizeof( bion::HeaderV15 ) ) )
            {
                return make_status( Errc::Invalid, "gen0_seed: null or truncated .bion buffer" );
            }
            const Status file_st = bion::validate_file_v15( data, len );
            if ( !file_st.ok() )
            {
                return file_st;
            }
            bion::HeaderV15 hdr {};
            std::memcpy( &hdr, data, sizeof( hdr ) );
            const Status schema_st = bion::validate_schema_compatibility( hdr, kBioCoreSchemaHashV15 );
            if ( !schema_st.ok() )
            {
                return schema_st;
            }
            if ( hdr.generation_id != 0uLL )
            {
                return make_status( Errc::Invalid, "gen0_seed: generation_id must be 0" );
            }
            bion::BioRngState rng {};
            if ( !extract_rng_state( data, len, hdr, rng ) )
            {
                return make_status( Errc::Invalid, "gen0_seed: failed to extract BioRngState" );
            }
            if ( ( rng.runtime_stochastic_enabled != 0u ) || ( rng.reserved != 0u ) ||
                 ( ( rng.s[0] | rng.s[1] | rng.s[2] | rng.s[3] ) == 0uLL ) )
            {
                return make_status( Errc::Invalid, "gen0_seed: invalid BioRngState flags or all-zero seed" );
            }
            CpuNeonFp64Backend check_backend {};
            const Status imp_st = check_backend.import_bion_v15( data, len );
            if ( !imp_st.ok() )
            {
                return imp_st;
            }
            if ( check_backend.tick_count() != 0uLL )
            {
                return make_status( Errc::Invalid, "gen0_seed: tick_count must be 0" );
            }
            Gen0SeedResult info {};
            info.file_bytes = len;
            info.total_file_crc32c = hdr.total_file_crc32c;
            info.state_digest = check_backend.compute_state_digest().fnv1a_64;
            info.active_neurons = hdr.active_neurons;
            info.active_compartments = hdr.active_compartments;
            info.active_synapses = hdr.active_synapses;
            info.rng_state = rng;
            out_info = info;
            return {};
        }
    }  // namespace BIOCORE_FLAVOUR_NS

    void gen0_seed_one_flavour_per_binary() noexcept {}
}  // namespace biocore
