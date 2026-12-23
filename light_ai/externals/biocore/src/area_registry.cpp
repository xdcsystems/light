// SPDX-License-Identifier: MIT
#include <algorithm>
#include <limits>

#include "biocore/area_registry.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        uint32_t expected_nvme_blocks( const uint32_t n_neurons ) noexcept
        {
            const uint32_t step = kAreaRegistryNvmeBlockMaxNeurons;
            return ( n_neurons + ( step - 1u ) ) / step;
        }

        bool is_valid_priority( const AreaPriorityClass prio ) noexcept
        {
            return prio == AreaPriorityClass::P1PfcSalience ||
                   prio == AreaPriorityClass::P2AssocMemory ||
                   prio == AreaPriorityClass::P3SensoryFoa;
        }

        Status validate_single_area_spec( const uint32_t idx, const AreaSpec& spec,
                                          const uint16_t expected_t0_begin ) noexcept
        {
            if ( spec.col_id != static_cast<uint8_t>( idx ) )
            {
                return Status( Errc::Invalid, "AreaSpec col_id does not match slot index" );
            }
            if ( spec.code == nullptr || spec.code[ 0 ] == '\0' )
            {
                return Status( Errc::Invalid, "AreaSpec code must be non-empty" );
            }
            if ( !is_valid_priority( spec.priority ) )
            {
                return Status( Errc::Invalid, "AreaSpec priority class invalid" );
            }
            if ( spec.n_neurons == 0u || spec.n_neurons > kAdexMaxNeurons ||
                 ( spec.n_neurons % 16u ) != 0u )
            {
                return Status( Errc::Invalid,
                               "AreaSpec n_neurons must be in [16, 65535] and % 16 == 0" );
            }
            if ( spec.n_exc > spec.n_neurons || spec.n_inh != ( spec.n_neurons - spec.n_exc ) )
            {
                return Status( Errc::Invalid, "AreaSpec n_exc + n_inh must equal n_neurons" );
            }
            if ( spec.nvme_blocks != expected_nvme_blocks( spec.n_neurons ) )
            {
                return Status( Errc::Invalid, "AreaSpec nvme_blocks mismatch with ceil(N / 600)" );
            }
            if ( spec.t0_slice_begin != expected_t0_begin ||
                 spec.t0_slice_end < spec.t0_slice_begin ||
                 spec.t0_slice_end > kAreaRegistryT0CorticalCount )
            {
                return Status( Errc::Invalid,
                               "AreaSpec Tier 0 slice must partition [0, 208) without touching BG" );
            }
            return Status{};
        }

        Status derive_column_hot_bytes( const AreaSpec& spec, uint64_t& out_sdr1,
                                        uint64_t& out_sdr2 ) noexcept
        {
            HotActiveBreakdown sdr1{};
            Status st = check_w_hot_active_budget( kDefaultTier0HotBytes, spec.n_neurons,
                                                   spec.n_neurons, kDefaultSdrSingleBankBytes,
                                                   sdr1 );
            if ( !st.ok() )
            {
                return st;
            }
            HotActiveBreakdown sdr2{};
            st = check_w_hot_active_budget( kDefaultTier0HotBytes, spec.n_neurons, spec.n_neurons,
                                            kDefaultSdrDualBankBytes, sdr2 );
            if ( !st.ok() )
            {
                return st;
            }
            const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
            if ( spec.extra_hot_bytes > ( max_u64 - sdr1.total_hot_active_bytes ) ||
                 spec.extra_hot_bytes > ( max_u64 - sdr2.total_hot_active_bytes ) )
            {
                return Status( Errc::NoMemory, "AreaSpec extra_hot_bytes overflow" );
            }
            const uint64_t total_sdr1 = sdr1.total_hot_active_bytes + spec.extra_hot_bytes;
            const uint64_t total_sdr2 = sdr2.total_hot_active_bytes + spec.extra_hot_bytes;
            if ( total_sdr1 > static_cast<uint64_t>( kL2HotBudgetBytes ) ||
                 total_sdr2 > static_cast<uint64_t>( kL2HotBudgetBytes ) )
            {
                return Status( Errc::NoMemory, "AreaSpec W_hot exceeds 768 KiB L2 budget" );
            }
            out_sdr1 = total_sdr1;
            out_sdr2 = total_sdr2;
            return Status{};
        }

        ModularCortexConfig build_modular_config(
            const std::array<AreaSpec, kAreaRegistryCount>& areas, const uint32_t fanout,
            const uint32_t ec_modules, const uint32_t ec_fanout,
            const PlasticityStorageMode plasticity_mode ) noexcept
        {
            ModularCortexConfig cfg{};
            cfg.profile = CortexScaleProfile::CoolPi4GbCompact;
            cfg.syn_format = SynapseStorageFormat::Int4U16Col;
            cfg.plasticity_mode = plasticity_mode;
            cfg.num_columns = kAreaRegistryCount;
            cfg.neurons_per_col = areas[ 0 ].n_neurons;
            cfg.fanout_per_neuron = fanout;
            cfg.ec_modules = ec_modules;
            cfg.ec_fanout = ec_fanout;
            cfg.use_per_column_formats = true;
            for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
            {
                cfg.col_neurons[ c ] = areas[ c ].n_neurons;
                cfg.col_formats[ c ] = areas[ c ].syn_format;
            }
            return cfg;
        }

        void accumulate_priority_totals( const AreaSpec& spec, DerivedAreaBudgets& b ) noexcept
        {
            switch ( spec.priority )
            {
            case AreaPriorityClass::P1PfcSalience:
                b.p1_neurons += spec.n_neurons;
                break;
            case AreaPriorityClass::P2AssocMemory:
                b.p2_neurons += spec.n_neurons;
                break;
            case AreaPriorityClass::P3SensoryFoa:
                b.p3_neurons += spec.n_neurons;
                break;
            }
            if ( spec.is_rich_club )
            {
                b.rich_club_neurons += spec.n_neurons;
            }
        }

        void allocate_priority_tier(
            const std::array<AreaSpec, kAreaRegistryCount>& areas,
            const std::array<uint32_t, kAreaRegistryCount>& requested,
            const AreaPriorityClass tier, uint32_t& remaining_budget,
            PriorityClampResult& res, uint32_t& out_tier_dropped ) noexcept
        {
            uint64_t tier_req = 0uLL;
            for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
            {
                if ( areas[ c ].priority == tier )
                {
                    tier_req += static_cast<uint64_t>( requested[ c ] );
                }
            }
            if ( tier_req == 0uLL )
            {
                return;
            }
            if ( tier_req <= static_cast<uint64_t>( remaining_budget ) )
            {
                for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
                {
                    if ( areas[ c ].priority == tier )
                    {
                        res.granted_active[ c ] = requested[ c ];
                        res.dropped_active[ c ] = 0u;
                        res.total_granted += requested[ c ];
                    }
                }
                remaining_budget -= static_cast<uint32_t>( tier_req );
                return;
            }

            const uint64_t budget_u64 = static_cast<uint64_t>( remaining_budget );
            for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
            {
                if ( areas[ c ].priority != tier )
                {
                    continue;
                }
                const uint32_t req = requested[ c ];
                const uint32_t share = static_cast<uint32_t>(
                    ( static_cast<uint64_t>( req ) * budget_u64 ) / tier_req );
                const uint32_t grant = std::min( req, share );
                res.granted_active[ c ] = grant;
                const uint32_t drop = req - grant;
                res.dropped_active[ c ] = drop;
                res.total_granted += grant;
                res.total_dropped += drop;
                out_tier_dropped += drop;
            }
            // Strict P1 > P2 > P3 priority: rounding slack never leaks into lower tiers.
            remaining_budget = 0u;
        }

        bool map_sdr_modality_columns( const SdrModality modality, uint8_t& out_primary,
                                       uint8_t& out_secondary ) noexcept
        {
            switch ( modality )
            {
            case SdrModality::Vision:
                out_primary = static_cast<uint8_t>( CorticalAreaId::V1Ret );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::V2It );
                return true;
            case SdrModality::Audio:
                out_primary = static_cast<uint8_t>( CorticalAreaId::A1Aud );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::WernLx );
                return true;
            case SdrModality::SpeechLexicon:
                out_primary = static_cast<uint8_t>( CorticalAreaId::WernLx );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::VlpfcE );
                return true;
            case SdrModality::MultimodalBind:
                out_primary = static_cast<uint8_t>( CorticalAreaId::StsBind );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::AtlSem );
                return true;
            case SdrModality::SpatialFoa:
                out_primary = static_cast<uint8_t>( CorticalAreaId::ParAtt );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::V1Ret );
                return true;
            case SdrModality::SalienceControl:
                out_primary = static_cast<uint8_t>( CorticalAreaId::InsSal );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::AccCon );
                return true;
            case SdrModality::ExecutiveWm:
                out_primary = static_cast<uint8_t>( CorticalAreaId::DlpfcW );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::VlpfcE );
                return true;
            case SdrModality::MemoryEpisodic:
                out_primary = static_cast<uint8_t>( CorticalAreaId::EcMem );
                out_secondary = static_cast<uint8_t>( CorticalAreaId::Ca3Ca1 );
                return true;
            }
            return false;
        }

    }  // namespace

    std::array<AreaSpec, kAreaRegistryCount> make_profile_a1_specs() noexcept
    {
        constexpr SynapseStorageFormat bin1b = SynapseStorageFormat::Bin1bU16Col;
        constexpr SynapseStorageFormat int4 = SynapseStorageFormat::Int4U16Col;
        constexpr AreaPriorityClass p1 = AreaPriorityClass::P1PfcSalience;
        constexpr AreaPriorityClass p2 = AreaPriorityClass::P2AssocMemory;
        constexpr AreaPriorityClass p3 = AreaPriorityClass::P3SensoryFoa;

        return { {
            { 0u, "V1_RET", p3, 24576u, 41u, bin1b, 19661u, 4915u, 0u, 24u, 0uLL, false },
            { 1u, "V2_IT", p3, 20480u, 35u, bin1b, 16384u, 4096u, 24u, 44u, 0uLL, false },
            { 2u, "A1_AUD", p3, 20480u, 35u, bin1b, 16384u, 4096u, 44u, 60u, 0uLL, false },
            { 3u, "WERN_LX", p3, 18432u, 31u, bin1b, 14746u, 3686u, 60u, 76u, 0uLL, false },
            { 4u, "STS_BIND", p2, 18432u, 31u, int4, 14746u, 3686u, 76u, 92u, 0uLL, true },
            { 5u, "PAR_ATT", p3, 18432u, 31u, bin1b, 14746u, 3686u, 92u, 108u, 0uLL, false },
            { 6u, "ATL_SEM", p2, 20480u, 35u, int4, 16384u, 4096u, 108u, 124u, 0uLL, true },
            { 7u, "DMN_PCC", p2, 16384u, 28u, bin1b, 13107u, 3277u, 124u, 136u, 0uLL, false },
            { 8u, "EC_MEM", p2, 20480u, 35u, int4, 16794u, 3686u, 136u, 150u, 0uLL, true },
            { 9u, "CA3_CA1", p2, 20480u, 35u, int4, 17408u, 3072u, 150u, 164u, 0uLL, true },
            { 10u, "INS_SAL", p1, 16384u, 28u, bin1b, 13107u, 3277u, 164u, 174u, 0uLL, false },
            { 11u, "ACC_CON", p1, 16384u, 28u, bin1b, 13107u, 3277u, 174u, 184u, 0uLL, false },
            { 12u, "OFC_VAL", p1, 16384u, 28u, bin1b, 13107u, 3277u, 184u, 192u, 0uLL, false },
            { 13u, "DLPFC_W", p1, 20480u, 35u, int4, 16384u, 4096u, 192u, 200u, 0uLL, true },
            { 14u, "VLPFC_E", p1, 16384u, 28u, int4, 13107u, 3277u, 200u, 204u,
              kVlpfcIntentReadoutHotBytes, true },
            { 15u, "FPC_MET", p1, 15328u, 26u, bin1b, 12262u, 3066u, 204u, 208u, 0uLL, false },
        } };
    }

    Status AreaRegistry::init_profile_a1() noexcept
    {
        return init_custom( make_profile_a1_specs(), kModularDefaultFanout, kEcScaleDefaultModules,
                            kEcScaleDefaultFanout );
    }

    Status AreaRegistry::init_custom( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                      const uint32_t fanout_per_neuron, const uint32_t ec_modules,
                                      const uint32_t ec_fanout ) noexcept
    {
        DerivedAreaBudgets derived{};
        uint16_t expected_t0 = 0u;
        size_t running_offset = 0u;

        for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
        {
            const Status spec_st = validate_single_area_spec( c, areas[ c ], expected_t0 );
            if ( !spec_st.ok() )
            {
                return spec_st;
            }
            uint64_t hot_sdr1 = 0uLL;
            uint64_t hot_sdr2 = 0uLL;
            const Status hot_st = derive_column_hot_bytes( areas[ c ], hot_sdr1, hot_sdr2 );
            if ( !hot_st.ok() )
            {
                return hot_st;
            }
            derived.col_hot_sdr1_bytes[ c ] = hot_sdr1;
            derived.col_hot_sdr2_bytes[ c ] = hot_sdr2;
            derived.max_col_hot_sdr1_bytes = std::max( derived.max_col_hot_sdr1_bytes, hot_sdr1 );
            derived.max_col_hot_sdr2_bytes = std::max( derived.max_col_hot_sdr2_bytes, hot_sdr2 );
            derived.col_offsets[ c ] = running_offset;
            running_offset += static_cast<size_t>( areas[ c ].n_neurons );
            derived.total_neurons += areas[ c ].n_neurons;
            derived.total_nvme_blocks += areas[ c ].nvme_blocks;
            accumulate_priority_totals( areas[ c ], derived );
            expected_t0 = areas[ c ].t0_slice_end;
        }
        if ( expected_t0 != kAreaRegistryT0CorticalCount )
        {
            return Status( Errc::Invalid,
                           "AreaRegistry Tier 0 slices must cover [0, 208) completely" );
        }

        const ModularCortexConfig cfg = build_modular_config(
            areas, fanout_per_neuron, ec_modules, ec_fanout,
            PlasticityStorageMode::NvmeDirtyModulePaging );
        const Status budget_st = validate_modular_cortex_config( cfg, nullptr, derived.cold_budget );
        if ( !budget_st.ok() )
        {
            return budget_st;
        }

        initialized_ = true;
        fanout_per_neuron_ = fanout_per_neuron;
        ec_modules_ = ec_modules;
        ec_fanout_ = ec_fanout;
        areas_ = areas;
        budgets_ = derived;
        return Status{};
    }

    const AreaSpec* AreaRegistry::area_ptr( const uint32_t col_id ) const noexcept
    {
        if ( !initialized_ || col_id >= kAreaRegistryCount )
        {
            return nullptr;
        }
        return &areas_[ col_id ];
    }

    ModularCortexConfig AreaRegistry::to_modular_config(
        const PlasticityStorageMode plasticity_mode ) const noexcept
    {
        if ( !initialized_ )
        {
            return ModularCortexConfig{};
        }
        return build_modular_config( areas_, fanout_per_neuron_, ec_modules_, ec_fanout_,
                                     plasticity_mode );
    }

    Status AreaRegistry::clamp_active_set_by_priority(
        const std::array<uint32_t, kAreaRegistryCount>& requested_active,
        const uint32_t max_total_active_neurons, PriorityClampResult& out_result ) const noexcept
    {
        if ( !initialized_ )
        {
            return Status( Errc::Invalid, "AreaRegistry not initialized" );
        }
        uint64_t total_req_u64 = 0uLL;
        for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
        {
            if ( requested_active[ c ] > areas_[ c ].n_neurons )
            {
                return Status( Errc::Invalid,
                               "requested_active exceeds column neuron capacity" );
            }
            total_req_u64 += static_cast<uint64_t>( requested_active[ c ] );
        }

        PriorityClampResult res{};
        res.total_requested = static_cast<uint32_t>( total_req_u64 );
        if ( total_req_u64 <= static_cast<uint64_t>( max_total_active_neurons ) )
        {
            res.granted_active = requested_active;
            res.total_granted = res.total_requested;
            res.clamped = false;
            out_result = res;
            return Status{};
        }

        res.clamped = true;
        uint32_t remaining = max_total_active_neurons;
        allocate_priority_tier( areas_, requested_active, AreaPriorityClass::P1PfcSalience,
                                remaining, res, res.p1_dropped );
        allocate_priority_tier( areas_, requested_active, AreaPriorityClass::P2AssocMemory,
                                remaining, res, res.p2_dropped );
        allocate_priority_tier( areas_, requested_active, AreaPriorityClass::P3SensoryFoa,
                                remaining, res, res.p3_dropped );

        out_result = res;
        return Status{};
    }

    Status AreaRegistry::route_sdr_by_modality( const SdrModality modality,
                                                AreaSdrRoute& out_route ) const noexcept
    {
        if ( !initialized_ )
        {
            return Status( Errc::Invalid, "AreaRegistry not initialized" );
        }
        uint8_t primary_col = 0u;
        uint8_t secondary_col = 0u;
        if ( !map_sdr_modality_columns( modality, primary_col, secondary_col ) )
        {
            return Status( Errc::Invalid, "unknown SdrModality" );
        }
        const AreaSpec& primary = areas_[ primary_col ];
        AreaSdrRoute route{};
        route.primary_col = primary_col;
        route.secondary_col = secondary_col;
        route.t0_slice_begin = primary.t0_slice_begin;
        route.t0_slice_end = primary.t0_slice_end;
        route.priority = primary.priority;
        out_route = route;
        return Status{};
    }

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
